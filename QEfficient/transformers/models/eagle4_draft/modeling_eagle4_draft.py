"""Dense EAGLE-4 with pre-FC target norms and a top-one candidate head.

Target h[t] is paired with token[t + 1] at draft cache position t + 1.
Extend consumes projected target features; subsequent autoregressive steps
consume the preceding draft output. This is not a diffusion model.
"""

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig
from transformers.models.llama.modeling_llama import LlamaMLP, LlamaRMSNorm


def validate_eagle4_config(config):
    """Fail closed for structures outside the dense single-layer path."""
    if "LlamaForCausalLMEagle4" not in (config.architectures or []):
        raise ValueError("Expected LlamaForCausalLMEagle4 checkpoint architecture.")
    if config.num_hidden_layers != 1:
        raise NotImplementedError("EAGLE-4 supports one dense draft layer.")
    for field in ("enable_moe", "attn_norm", "enable_post_mlp_norm", "enable_2hs", "enable_defa"):
        if getattr(config, field, False):
            raise NotImplementedError(f"EAGLE-4 {field}=True is not implemented.")
    if getattr(config, "input_fuse_type", "concat") != "concat":
        raise NotImplementedError("Only concat input fusion is supported.")
    if getattr(config, "attention_bias", False) or getattr(config, "mlp_bias", False):
        raise NotImplementedError("Biased EAGLE-4 projections are not supported.")
    auxiliary = getattr(config, "eagle_config", {})
    layer_ids = auxiliary.get("eagle_aux_hidden_state_layer_ids")
    if not auxiliary.get("use_aux_hidden_state", False) or not layer_ids:
        raise ValueError("Explicit auxiliary target decoder layer IDs are required.")
    count = getattr(config, "num_aux_hidden_states", len(layer_ids))
    if count != len(layer_ids) or len(set(layer_ids)) != count or layer_ids != sorted(layer_ids):
        raise ValueError("Auxiliary layer IDs must be unique, sorted, and match num_aux_hidden_states.")
    if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in layer_ids):
        raise ValueError("Auxiliary layer IDs must be nonnegative integers.")
    head = getattr(config, "efficient_lm_head_config", {})
    if head.get("type") not in {"low_rank", "weighted_low_rank"}:
        raise NotImplementedError("Checkpoint-provided low-rank candidate factors are required.")
    if not 1 <= head.get("num_candidates", 0) <= config.vocab_size:
        raise ValueError("num_candidates must lie within the vocabulary.")
    if not 1 <= head.get("rank", 0) <= config.hidden_size:
        raise ValueError("Candidate head rank must lie within the hidden dimension.")
    if getattr(config, "draft_vocab_size", config.vocab_size) != config.vocab_size:
        raise NotImplementedError("Reduced draft vocabularies require an explicit token mapping.")
    if config.num_attention_heads % config.num_key_value_heads:
        raise ValueError("Query head count must be divisible by KV head count.")
    window = getattr(config, "sliding_window", None)
    layer_types = getattr(config, "layer_types", None)
    enabled = getattr(config, "use_sliding_window", window is not None)
    if layer_types is not None:
        if layer_types not in (["sliding_attention"], ["full_attention"]):
            raise ValueError("Expected one full_attention or sliding_attention layer.")
        enabled = layer_types == ["sliding_attention"]
    if enabled and (isinstance(window, bool) or not isinstance(window, int) or window <= 0):
        raise ValueError("Sliding attention needs a positive sliding_window.")
    return list(layer_ids), window if enabled else None


class Eagle4TargetProjection(nn.Module):
    """Target-owned pre-FC norms followed by the exact, unscaled FC."""

    def __init__(self, config):
        super().__init__()
        layer_ids, _ = validate_eagle4_config(config)
        self.target_hidden_size = getattr(config, "target_hidden_size", config.hidden_size)
        enabled = getattr(config, "fc_norm", False) or getattr(config, "enable_fc_norm", False)
        self.fc_norm = (
            nn.ModuleList(LlamaRMSNorm(self.target_hidden_size, eps=config.rms_norm_eps) for _ in layer_ids)
            if enabled
            else nn.ModuleList()
        )
        self.fc = nn.Linear(len(layer_ids) * self.target_hidden_size, config.hidden_size, bias=False)

    def forward(self, hidden_states):
        if self.fc_norm:
            chunks = hidden_states.split(self.target_hidden_size, dim=-1)
            hidden_states = torch.cat([norm(chunk) for norm, chunk in zip(self.fc_norm, chunks)], dim=-1)
        return self.fc(hidden_states)

    @classmethod
    def from_pretrained(cls, checkpoint_path, dtype=torch.float32):
        from QEfficient.utils.checkpoint_utils import load_checkpoint_weights

        projection = cls(AutoConfig.from_pretrained(checkpoint_path)).to(dtype=dtype)
        projection.load_state_dict(load_checkpoint_weights(checkpoint_path, set(projection.state_dict())), strict=True)
        return projection


class Eagle4RotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        parameters = getattr(config, "rope_parameters", None) or {}
        factor = parameters.get("partial_rotary_factor", getattr(config, "partial_rotary_factor", 1.0))
        self.enabled = not (
            getattr(config, "use_rope", True) is False
            or getattr(config, "position_embedding_type", None) == "none"
            or factor == 0
        )
        if self.enabled and (parameters.get("rope_type", "default") != "default" or factor != 1.0 or head_dim % 2):
            raise NotImplementedError("Only full default RoPE or NoPE is supported.")
        theta = parameters.get("rope_theta", getattr(config, "rope_theta", 10000.0))
        inverse_frequency = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        frequencies = torch.outer(torch.arange(config.max_position_embeddings, dtype=torch.float32), inverse_frequency)
        frequencies = torch.cat([frequencies, frequencies], dim=-1)
        self.register_buffer("cos_cached", frequencies.cos(), persistent=False)
        self.register_buffer("sin_cached", frequencies.sin(), persistent=False)

    def forward(self, query, key, position_ids):
        if not self.enabled:
            return query, key
        cos = self.cos_cached[position_ids.clamp(min=0)].unsqueeze(1).to(query.dtype)
        sin = self.sin_cached[position_ids.clamp(min=0)].unsqueeze(1).to(query.dtype)
        query_first, query_second = query.chunk(2, dim=-1)
        key_first, key_second = key.chunk(2, dim=-1)
        query_rotated = torch.cat([-query_second, query_first], dim=-1)
        key_rotated = torch.cat([-key_second, key_first], dim=-1)
        return query * cos + query_rotated * sin, key * cos + key_rotated * sin


class Eagle4Attention(nn.Module):
    """Chronological retained KV with an explicit window lower bound.

    Position zero is reserved for padding. During a speculative chain the lower
    bound is anchored at the root, retaining W context keys plus chain tokens.
    """

    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // self.num_heads)
        self.groups = self.num_heads // self.num_key_value_heads
        self.q_proj = nn.Linear(2 * config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(2 * config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(2 * config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.rotary_emb = Eagle4RotaryEmbedding(config)

    def forward(self, hidden_states, position_ids, window_start, past_key, past_value, key_positions=None):
        batch_size, sequence_length = hidden_states.shape[:2]
        query = (
            self.q_proj(hidden_states).view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)
        )
        key = (
            self.k_proj(hidden_states)
            .view(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        value = (
            self.v_proj(hidden_states)
            .view(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        query, key = self.rotary_emb(query, key, position_ids)
        write_indices = position_ids.clamp(min=0)[:, None, :, None].expand_as(key)
        retained_key = past_key.scatter(2, write_indices, key)
        retained_value = past_value.scatter(2, write_indices, value)
        if key_positions is None:
            key_positions = torch.arange(past_key.shape[2], device=position_ids.device)[None, None, :]
        attention_key = retained_key[:, :, : key_positions.shape[-1]]
        attention_value = retained_value[:, :, : key_positions.shape[-1]]
        visible = (
            (key_positions >= window_start.unsqueeze(-1))
            & (key_positions <= position_ids.unsqueeze(-1))
            & (key_positions > 0)
            & (position_ids.unsqueeze(-1) >= 0)
        )
        attended_key = attention_key.repeat_interleave(self.groups, dim=1)
        attended_value = attention_value.repeat_interleave(self.groups, dim=1)
        scores = torch.matmul(query.float(), attended_key.float().transpose(-1, -2)) * self.head_dim**-0.5
        scores = scores.masked_fill(~visible.unsqueeze(1), -10000.0)
        probabilities = torch.softmax(scores, dim=-1).to(value.dtype)
        attended = torch.matmul(probabilities, attended_value).transpose(1, 2).reshape(batch_size, sequence_length, -1)
        output = self.o_proj(attended)
        return (
            torch.where(position_ids.unsqueeze(-1) >= 0, output, torch.zeros_like(output)),
            retained_key,
            retained_value,
        )


class Eagle4DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hidden_norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Eagle4Attention(config)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = LlamaMLP(config)

    def forward(self, embeddings, hidden_states, position_ids, window_start, past_key, past_value, key_positions=None):
        attention_input = torch.cat([self.input_layernorm(embeddings), self.hidden_norm(hidden_states)], dim=-1)
        attention_output, retained_key, retained_value = self.self_attn(
            attention_input, position_ids, window_start, past_key, past_value, key_positions
        )
        after_attention = hidden_states + attention_output
        output = after_attention + self.mlp(self.post_attention_layernorm(after_attention))
        return output, retained_key, retained_value


class Eagle4Draft(nn.Module):
    """Checkpoint-faithful body and candidate head, never block diffusion."""

    def __init__(self, config, *, output_mode="all_positions"):
        super().__init__()
        if output_mode not in ("all_positions", "last_valid"):
            raise ValueError("Draft output_mode must be all_positions or last_valid.")
        self.output_mode = output_mode
        self.config = config
        self.target_layer_ids, self.sliding_window = validate_eagle4_config(config)
        projection = Eagle4TargetProjection(config)
        self.fc_norm, self.fc = projection.fc_norm, projection.fc
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Eagle4DecoderLayer(config)])
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        rank = config.efficient_lm_head_config["rank"]
        self.num_candidates = config.efficient_lm_head_config["num_candidates"]
        self.efficient_lm_head_down_proj = nn.Linear(config.hidden_size, rank, bias=False)
        self.efficient_lm_head = nn.Linear(rank, config.vocab_size, bias=False)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def project_target(self, auxiliary_hidden_states):
        if len(auxiliary_hidden_states) != len(self.target_layer_ids):
            raise ValueError("Wrong number of auxiliary target hidden states.")
        if self.fc_norm:
            auxiliary_hidden_states = [norm(hidden) for norm, hidden in zip(self.fc_norm, auxiliary_hidden_states)]
        return self.fc(torch.cat(auxiliary_hidden_states, dim=-1))

    def target_projection(self):
        projection = Eagle4TargetProjection(self.config)
        projection.fc_norm, projection.fc = self.fc_norm, self.fc
        return projection

    def candidate_top_one(self, hidden_states):
        scores = self.efficient_lm_head(self.efficient_lm_head_down_proj(hidden_states))
        candidate_ids = torch.topk(scores.float(), self.num_candidates, dim=-1).indices
        candidate_weights = torch.nn.functional.embedding(candidate_ids, self.lm_head.weight)
        exact_scores = torch.einsum("bskh,bsh->bsk", candidate_weights.float(), hidden_states.float())
        selection = exact_scores.argmax(dim=-1, keepdim=True)
        return candidate_ids.gather(-1, selection).squeeze(-1)

    def forward(self, input_ids, position_ids, target_hidden, window_start, past_key, past_value, key_positions=None):
        hidden, retained_key, retained_value = self.layers[0](
            self.embed_tokens(input_ids), target_hidden, position_ids, window_start, past_key, past_value, key_positions
        )
        if self.output_mode == "last_valid":
            sequence_indices = torch.arange(hidden.shape[1], device=position_ids.device).unsqueeze(0)
            last_valid = torch.where(position_ids >= 0, sequence_indices, 0).max(dim=1).values
            hidden = hidden.gather(1, last_valid[:, None, None].expand(-1, 1, hidden.shape[-1]))
            hidden = hidden.reshape(input_ids.shape[0], 1, self.config.hidden_size)
        normalized = self.norm(hidden)
        recurrent_hidden = normalized if getattr(self.config, "norm_output", False) else hidden
        next_token = self.candidate_top_one(normalized)
        if self.output_mode == "last_valid":
            next_token = next_token.reshape(input_ids.shape[0], 1)
            recurrent_hidden = recurrent_hidden.reshape(input_ids.shape[0], 1, self.config.hidden_size)
        return next_token, recurrent_hidden, retained_key, retained_value

    @classmethod
    def from_pretrained(cls, checkpoint_path, dtype=torch.float32, *, output_mode="all_positions", **download_kwargs):
        path = Path(checkpoint_path)
        if not path.is_dir():
            path = Path(
                snapshot_download(checkpoint_path, allow_patterns=["*.json", "*.safetensors"], **download_kwargs)
            )
        config = AutoConfig.from_pretrained(path)
        config.torch_dtype = dtype
        with torch.device("meta"):
            draft = cls(config, output_mode=output_mode)
        state = {}
        for checkpoint_file in sorted(path.glob("*.safetensors")):
            with safe_open(str(checkpoint_file), framework="pt", device="cpu") as checkpoint:
                tensor_names = checkpoint.keys()
                for name in tensor_names:
                    normalized_name = name.removeprefix("model.")
                    if normalized_name in state:
                        raise ValueError(f"Duplicate checkpoint tensor: {normalized_name}")
                    state[normalized_name] = checkpoint.get_tensor(name).to(dtype=dtype)
        draft.load_state_dict(state, strict=True, assign=True)
        draft.layers[0].self_attn.rotary_emb = Eagle4RotaryEmbedding(config).to(dtype=dtype)
        return draft.eval()

    def empty_cache(self, context_length, batch_size=1):
        attention = self.layers[0].self_attn
        shape = (batch_size, attention.num_key_value_heads, context_length, attention.head_dim)
        return self.embed_tokens.weight.new_zeros(shape), self.embed_tokens.weight.new_zeros(shape)
