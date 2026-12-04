# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""QEfficient export-ready Gemma4 assistant (MTP drafter).

The HF ``Gemma4AssistantForCausalLM`` is a multi-token-prediction drafter with no KV cache of its own:
every attention layer reads the *shared KV* of the target's last full-attention and last sliding-attention
layers. The HF forward builds its attention masks from the (dynamic) length of those tensors, which cannot
be exported to a fixed-shape QPC. The classes here make the drafter exportable:

* the shared KV is passed exactly as the target retains it -- full attention ``(batch, kv_heads, ctx_len,
  head_dim)`` and the sliding-window ring buffer ``(batch, kv_heads, sliding_window, head_dim)`` -- and the
  per-request number of valid positions is an explicit ``shared_kv_valid_len`` input, so batch and context
  length stay configurable and the host never reshuffles KV;
* one forward runs every draft step of a speculation round on the device: each step embeds the previous step's
  greedy token with the *target's* embedding table and feeds it back, so the shared KV crosses PCIe once per round
  and the graph returns only the draft tokens (no vocabulary-wide output);
* the greedy token is found without an ArgMax over the whole vocabulary, which the compiler places on a single core.
"""

import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
from transformers.models.gemma4_assistant.modeling_gemma4_assistant import (
    Gemma4AssistantForCausalLM,
    Gemma4AssistantMaskedEmbedder,
)

from QEfficient.transformers.cache_utils import _remainder_with_symbolic_divisor
from QEfficient.transformers.models.gemma4.modeling_gemma4 import _get_gemma4_config_attr, get_block_window_cache_len
from QEfficient.utils import constants

# Positions in the ONNX example shared-KV buffers; the context and sliding-window axes are dynamic. They differ
# so the export cannot confuse the two axes.
_EXAMPLE_CTX_LEN = 64
_EXAMPLE_SLIDING_LEN = 48

MTP_DRAFT_INPUT_NAMES = [
    "inputs_embeds",
    "position_ids",
    "full_attention_key",
    "full_attention_value",
    "sliding_attention_key",
    "sliding_attention_value",
    "shared_kv_valid_len",
]
MTP_DRAFT_OUTPUT_NAMES = ["draft_tokens"]
# The target's retained KV, passed through unchanged: these inputs must use the target's KV-cache precision.
MTP_SHARED_KV_INPUT_NAMES = [name for name in MTP_DRAFT_INPUT_NAMES if name.endswith(("_key", "_value"))]

# Vocabulary chunk of ``first_argmax``: small enough that the per-chunk maxima spread over all cores.
_ARGMAX_CHUNK = 4096


def first_argmax(logits: torch.Tensor, chunk_size: int = _ARGMAX_CHUNK) -> torch.Tensor:
    """``logits.argmax(-1)`` computed as the maximum of each vocabulary chunk, then the best chunk.

    One ArgMax over Gemma4's 262144-token vocabulary is compiled onto a single core (about 2 ms per call on
    device while the other cores wait). Both stages return the first maximum, so the index is identical, ties
    included; padding the last chunk with -inf never wins.
    """
    vocab_size = logits.shape[-1]
    chunk = min(chunk_size, vocab_size)
    padding = -vocab_size % chunk
    if padding:
        logits = torch.nn.functional.pad(logits, (0, padding), value=constants.MIN_MASKED_ATTENTION_VALUE)
    chunk_max, chunk_argmax = logits.reshape(*logits.shape[:-1], -1, chunk).max(dim=-1)
    best_chunk = chunk_max.argmax(dim=-1, keepdim=True)
    return (best_chunk * chunk + chunk_argmax.gather(-1, best_chunk)).squeeze(-1)


class QEffGemma4AssistantRMSNorm(Gemma4RMSNorm):
    """Gemma4RMSNorm whose sum-of-squares cannot overflow the FP16 range.

    ``Gemma4RMSNorm._norm`` computes ``hidden_states.pow(2).mean(-1)``. The source runs it in FP32, but
    ``-convert-to-fp16`` converts the whole graph, so the reduction accumulates in FP16 on device. The
    drafter's ``pre_projection`` output reaches |x| = 144.7 over 256 channels, giving
    sum(x^2) = 76971 > 65504 (FP16 max): the sum becomes inf, ``inf ** -0.5`` becomes 0 and the norm
    returns all zeros (measured on device: ``layers.0/input_layernorm`` output was exactly 0).

    Fix: fold the 1/N of the mean into the operand before squaring. With s = sqrt(N),
    sum((x/s)^2) == sum(x^2)/N == mean(x^2), so the accumulator never exceeds the mean it computes. The
    result is algebraically identical to the original; only the summation scale changes.
    """

    def _norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # ``shape[-1]`` is static for this export, so this folds to a constant in the traced graph.
        scaled = hidden_states * float(hidden_states.shape[-1]) ** -0.5
        mean_squared = scaled.pow(2).sum(-1, keepdim=True) + self.eps
        # Multiply the unscaled input, exactly as the original does.
        return hidden_states * torch.pow(mean_squared, -0.5)


class QEffGemma4AssistantMaskedEmbedder(Gemma4AssistantMaskedEmbedder):
    """Masked (centroid-routed) output embedding whose fill value is computed in the graph.

    HF fills every vocabulary slot outside the selected centroids with
    ``selected_logits.min().item() - 1.0``. ``.item()`` turns the value into a Python float at trace time, so
    an exported graph would carry whatever the (all-zero) example input produced -- a constant -1.0 --
    instead of a value below the real logits. When every selected logit is below that constant, argmax would
    pick an arbitrary non-selected token.

    The fill is kept as a tensor, and taken per (request, position) row rather than over the whole batch, so
    a request's logits never depend on the other requests in the batch. For batch 1 and one query position
    this is identical to HF.
    """

    def candidate_logits(
        self, hidden_states: torch.Tensor, lm_head_weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits and token ids of the tokens in the top-k centroids, both ``[B, L, top_k * vocab_per_centroid]``."""
        batch, seq_len = hidden_states.shape[:2]
        centroid_logits = self.centroids(hidden_states)

        _, top_k_indices = torch.topk(centroid_logits, k=self.centroid_intermediate_top_k, dim=-1)
        token_ordering = self.token_ordering.long()
        canonical_positions_per_cluster = token_ordering.view(self.num_centroids, self.vocab_size_per_centroid)

        token_ids = canonical_positions_per_cluster[top_k_indices].view(batch, seq_len, -1)
        selected_embeddings = lm_head_weight[token_ids.reshape(-1)].view(
            batch, seq_len, token_ids.shape[-1], self.hidden_size
        )
        logits = (hidden_states.unsqueeze(-2) @ selected_embeddings.transpose(-1, -2)).squeeze(-2)
        return logits, token_ids

    def forward(self, hidden_states: torch.Tensor, lm_head_weight: torch.Tensor) -> torch.Tensor:
        logits, token_ids = self.candidate_logits(hidden_states, lm_head_weight)
        batch, seq_len = hidden_states.shape[:2]
        mask_value = logits.amin(dim=-1, keepdim=True) - 1.0  # [B, L, 1]
        output = mask_value.expand(batch, seq_len, self.vocab_size).contiguous()
        return output.scatter(dim=-1, index=token_ids, src=logits)

    def greedy_tokens(self, hidden_states: torch.Tensor, lm_head_weight: torch.Tensor) -> torch.Tensor:
        """The selected token with the maximum logit, without materializing the vocabulary-wide logits.

        ``forward`` fills every token outside the selected centroids below the selected logits, so this equals
        ``forward(...).argmax(-1)``; only when two selected tokens tie exactly does HF keep the lower token id while
        this keeps the first in candidate order. An exact lowest-id rule costs an integer reduction that the device
        runs out of DDR (about 0.3 ms per draft step, measured), more than the rest of the head.
        """
        logits, token_ids = self.candidate_logits(hidden_states, lm_head_weight)
        return token_ids.gather(-1, logits.argmax(dim=-1, keepdim=True)).squeeze(-1)


def build_static_shared_kv_masks(
    config,
    inputs_embeds: torch.Tensor,
    shared_kv_valid_len: torch.Tensor,
    ctx_len: int,
    sliding_cache_len: int,
) -> dict[str, torch.Tensor]:
    """Additive attention masks for the drafter over the target's retained KV buffers.

    ``shared_kv_valid_len`` (batch, 1) is the number of valid positions of each request, so speculative
    decoding at batch > 1 works with requests of different lengths.

    * Full attention: buffer slot == absolute position, valid below ``shared_kv_valid_len``.
    * Sliding attention: the target retains a ring buffer of ``sliding_cache_len`` slots with position ``p`` in
      slot ``p % sliding_cache_len``. The key of the newest valid position sits in slot ``(L - 1) % C``, so the
      age of slot ``s`` is ``(L - 1 - s) mod C`` and the drafter attends to the ``min(window, L)`` newest
      positions. Slots holding positions at or beyond ``L`` (rejected speculation) are older than any
      in-window slot in this ring, because the protocol keeps ``C >= window + block - 1``.
    """
    device = inputs_embeds.device
    bsz, q_len = inputs_embeds.shape[:2]

    full_valid = torch.arange(ctx_len, device=device)[None, :] < shared_kv_valid_len  # (batch, ctx_len)
    slots = torch.arange(sliding_cache_len, device=device)[None, :]
    age = _remainder_with_symbolic_divisor(shared_kv_valid_len - 1 - slots, sliding_cache_len)  # (batch, C)
    window = torch.clamp(shared_kv_valid_len, max=config.sliding_window)  # (batch, 1)
    sliding_valid = age < window

    # Additive masks (HF eager attention adds them to the scores). A row is never fully masked: the newest valid
    # position is always attended to, so -inf cannot turn a Softmax row into NaN.
    allowed_fill = torch.tensor(0.0, device=device, dtype=inputs_embeds.dtype)
    masked_fill = torch.tensor(constants.MIN_MASKED_ATTENTION_VALUE, device=device, dtype=inputs_embeds.dtype)
    masks = {}
    for layer_type, valid in (("full_attention", full_valid), ("sliding_attention", sliding_valid)):
        allow = valid[:, None, None, :].expand(bsz, 1, q_len, valid.shape[-1])
        masks[layer_type] = torch.where(allow, allowed_fill, masked_fill)
    return masks


class QEffGemma4AssistantForCausalLM(Gemma4AssistantForCausalLM):
    """Gemma4 assistant drafter that reads fixed-shape shared KV buffers (see the module docstring).

    ``target_embed_tokens`` / ``target_embed_scale`` (the target's scaled input embedding) are attached by
    ``MTPDLMTargetEmbeddingTransform`` before export.
    """

    # Draft steps per forward. QEFFAutoModelForMTPDraft sets the target's ``num_speculative_tokens`` before export.
    num_draft_steps = 1

    def __qeff_init__(self):
        # Masks are additive, which is the eager-attention convention.
        self.config.get_text_config()._attn_implementation = "eager"

    def get_target_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Embed ``token_ids`` with the target model's (scaled) input embedding table."""
        if getattr(self, "target_embed_tokens", None) is None:
            raise ValueError(
                "The target model's embedding table is missing; build the drafter with "
                "qaic_config={'mtp_tlm_repo': <target model>}."
            )
        return self.target_embed_tokens(token_ids) * self.target_embed_scale

    def greedy_tokens(self, assistant_hidden: torch.Tensor) -> torch.Tensor:
        """Greedy token of every position, ``[batch, seq_len]``, equal to the argmax of the HF logits."""
        if self.config.use_ordered_embeddings:
            return self.masked_embedding.greedy_tokens(assistant_hidden, self.lm_head.weight)
        return first_argmax(self.lm_head(assistant_hidden))

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        full_attention_key: torch.Tensor,
        full_attention_value: torch.Tensor,
        sliding_attention_key: torch.Tensor,
        sliding_attention_value: torch.Tensor,
        shared_kv_valid_len: torch.Tensor,
    ) -> torch.Tensor:
        """Run ``num_draft_steps`` greedy draft steps from the newest confirmed token.

        As in transformers' ``SinglePositionMultiTokenCandidateGenerator``, every step attends to the same target KV
        from the same position, and a step's input is the target embedding of the previous step's token next to the
        previous step's projected hidden state. Returns the draft tokens, ``[batch, num_draft_steps]``.
        """
        shared_kv_states = {
            "full_attention": (full_attention_key, full_attention_value),
            "sliding_attention": (sliding_attention_key, sliding_attention_value),
        }
        masks = build_static_shared_kv_masks(
            config=self.config.get_text_config(),
            inputs_embeds=inputs_embeds,
            shared_kv_valid_len=shared_kv_valid_len,
            ctx_len=full_attention_key.shape[2],
            sliding_cache_len=sliding_attention_key.shape[2],
        )
        step_embeds = inputs_embeds
        draft_tokens = []
        for step in range(self.num_draft_steps):
            outputs = self.model(
                input_ids=None,
                inputs_embeds=self.pre_projection(step_embeds),
                attention_mask=masks,
                position_ids=position_ids,
                shared_kv_states=shared_kv_states,
                use_cache=False,
            )
            assistant_hidden = outputs.last_hidden_state
            tokens = self.greedy_tokens(assistant_hidden)
            draft_tokens.append(tokens)
            if step + 1 < self.num_draft_steps:
                step_embeds = torch.cat(
                    [self.get_target_embeddings(tokens), self.post_projection(assistant_hidden)], dim=-1
                )
        return torch.cat(draft_tokens, dim=-1)

    # ------------------------------------------------------------------ export / compile contract
    def _shared_kv_shapes(
        self, batch_size: int, ctx_len: int, sliding_cache_len: int
    ) -> dict[str, tuple[int, int, int, int]]:
        """Shapes of the shared-KV inputs, which are the *target's* last KV layers (same config values).

        Gemma4 configs are heterogeneous (``head_dim`` differs between layer types), so the values are read
        per layer rather than from the global config.
        """
        config = self.config.get_text_config()
        shapes = {}
        for layer_type in ("full_attention", "sliding_attention"):
            layer_idx = max(i for i, kind in enumerate(config.layer_types) if kind == layer_type)
            heads = _get_gemma4_config_attr(config, "num_key_value_heads", layer_idx=layer_idx)
            head_dim = _get_gemma4_config_attr(config, "head_dim", layer_idx=layer_idx)
            if layer_type == "full_attention":
                global_heads = _get_gemma4_config_attr(config, "num_global_key_value_heads", None, layer_idx)
                if _get_gemma4_config_attr(config, "attention_k_eq_v", False, layer_idx) and global_heads is not None:
                    heads = global_heads
                head_dim = _get_gemma4_config_attr(config, "global_head_dim", head_dim, layer_idx)
            rows = ctx_len if layer_type == "full_attention" else sliding_cache_len
            shapes[layer_type] = (batch_size, heads, rows, head_dim)
        return shapes

    def get_dummy_inputs(
        self,
        batch_size: int = constants.ONNX_EXPORT_EXAMPLE_BATCH_SIZE,
        ctx_len: int = _EXAMPLE_CTX_LEN,
        sliding_cache_len: int = _EXAMPLE_SLIDING_LEN,
    ) -> dict[str, torch.Tensor]:
        dtype = self.pre_projection.weight.dtype
        shapes = self._shared_kv_shapes(batch_size, ctx_len, sliding_cache_len)
        return {
            "inputs_embeds": torch.zeros((batch_size, 1, 2 * self.backbone_hidden_size), dtype=dtype),
            "position_ids": torch.zeros((batch_size, 1), dtype=torch.int64),
            "full_attention_key": torch.zeros(shapes["full_attention"], dtype=dtype),
            "full_attention_value": torch.zeros(shapes["full_attention"], dtype=dtype),
            "sliding_attention_key": torch.zeros(shapes["sliding_attention"], dtype=dtype),
            "sliding_attention_value": torch.zeros(shapes["sliding_attention"], dtype=dtype),
            "shared_kv_valid_len": torch.full((batch_size, 1), 2, dtype=torch.int64),
        }

    def get_onnx_dynamic_axes(self) -> dict[str, dict[int, str]]:
        dynamic_axes = {name: {0: "batch_size"} for name in MTP_DRAFT_INPUT_NAMES + MTP_DRAFT_OUTPUT_NAMES}
        for name in MTP_SHARED_KV_INPUT_NAMES:
            dynamic_axes[name][2] = "ctx_len" if name.startswith("full_attention") else "sliding_window"
        return dynamic_axes

    def get_custom_io(self, kv_cache_dtype: str) -> dict[str, str]:
        """Compiler custom IO: the shared-KV inputs take the target's retained KV bytes in ``kv_cache_dtype``.

        ``kv_cache_dtype`` must be the precision the target was compiled with for its KV cache (``"mxint8"`` with
        ``mxint8_kv_cache=True``, otherwise its custom-IO float type), so the host can hand the target's retained
        buffers to the drafter without converting them; an ``mxint8`` buffer cannot be converted on the host.
        """
        return dict.fromkeys(MTP_SHARED_KV_INPUT_NAMES, kv_cache_dtype)

    def get_output_names(self) -> list[str]:
        return list(MTP_DRAFT_OUTPUT_NAMES)

    def get_specializations(
        self, batch_size: int, ctx_len: int, prefill_seq_len: int, num_speculative_tokens: int
    ) -> list[dict[str, int]]:
        """One draft-step specialization over the target's KV buffers.

        ``prefill_seq_len`` and ``num_speculative_tokens`` are the target's compile values: they fix the capacity of
        the target's sliding-window ring buffer (the block-window protocol), which the drafter reads as-is.
        """
        sliding_cache_len = get_block_window_cache_len(
            self.config.get_text_config().sliding_window, ctx_len, prefill_seq_len, num_speculative_tokens + 1
        )
        return [{"batch_size": batch_size, "ctx_len": ctx_len, "sliding_window": sliding_cache_len}]


__all__ = [
    "first_argmax",
    "MTP_DRAFT_INPUT_NAMES",
    "MTP_DRAFT_OUTPUT_NAMES",
    "MTP_SHARED_KV_INPUT_NAMES",
    "QEffGemma4AssistantForCausalLM",
    "QEffGemma4AssistantMaskedEmbedder",
    "QEffGemma4AssistantRMSNorm",
    "build_static_shared_kv_masks",
]
