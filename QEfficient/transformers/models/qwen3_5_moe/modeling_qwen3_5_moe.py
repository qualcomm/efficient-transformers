# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

import math
from functools import partial
from typing import List, Optional, Tuple, Type, Union

import torch
import torch.nn.functional as F
from qwen_vl_utils import smart_resize
from torch import nn
from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    BaseModelOutputWithPooling,
    Qwen3_5MoeAttention,
    Qwen3_5MoeCausalLMOutputWithPast,
    Qwen3_5MoeDecoderLayer,
    Qwen3_5MoeExperts,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3_5MoeGatedDeltaNet,
    Qwen3_5MoeModel,
    Qwen3_5MoeModelOutputWithPast,
    Qwen3_5MoeSparseMoeBlock,
    Qwen3_5MoeTextModel,
    Qwen3_5MoeTextRotaryEmbedding,
    Qwen3_5MoeTopKRouter,
    Qwen3_5MoeVisionAttention,
    Qwen3_5MoeVisionModel,
    apply_rotary_pos_emb_vision,
    create_recurrent_attention_mask,
    repeat_kv,
    rotate_half,
)

try:
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import create_recurrent_attention_mask
except ImportError:
    create_recurrent_attention_mask = None

from QEfficient.blocking.attention_blocking import (
    HEADPAR_CPDP_LAYOUT_GQA_V1,
    AttentionBlockingConfig,
    BlockingMode,
    blocked_gdn_decode_forward,
    generic_blocked_attention_interface,
    get_gdn_num_head_blocks,
    recurrent_gdn_decode_forward,
)
from QEfficient.customop import (
    ctx_gather_cb,
    ctx_gather_cb_3d,
    ctx_scatter_cb,
    ctx_scatter_cb_3d,
)
from QEfficient.customop.rms_norm import CustomRMSNormFunc
from QEfficient.customop.utils import select_interface
from QEfficient.transformers.cache_utils import (
    QEffDynamicCache,
    QEffDynamicLayer,
)
from QEfficient.transformers.modeling_attn_mask_utils import _create_causal_mask
from QEfficient.transformers.models._layerwise import (
    is_last_layer_window,
    is_layerwise_active,
    resolve_layer_window,
)
from QEfficient.transformers.moe import (
    MoEFlavour,
    MoEProfile,
    MoEWeights,
    QEffMoEBlockMixin,
    build_canonical_expert_weights,
    delete_module_attrs,
    silu_glu_mlp,
)
from QEfficient.transformers.spd.dflash import compute_dflash_target_hidden_states, dflash_chunk_gated_delta_scan
from QEfficient.transformers.spd.spd_transform_forward import filter_hidden_states
from QEfficient.utils import constants
from QEfficient.utils._utils import IOInfo, get_padding_shape_from_config
from QEfficient.utils.constants import MIN_MASKED_ATTENTION_VALUE
from QEfficient.utils.logging_utils import QEFFLogger

logger = QEFFLogger.get_logger("MODEL")
QWEN3_5_MOE_DFLASH_CHUNK_SIZE = 16


def _expand_mrope_position_ids(position_ids, cache_position, batch_size):
    if position_ids is None:
        return cache_position.view(1, 1, -1).expand(4, batch_size, -1)
    if position_ids.ndim == 1:
        return position_ids.view(1, 1, -1).expand(4, batch_size, -1)
    if position_ids.ndim == 2:
        return position_ids.unsqueeze(0).expand(4, position_ids.shape[0], -1)
    return position_ids


def _batch_index_scatter(tensor: torch.Tensor, batch_index: torch.Tensor, batch_dim: int = 0) -> torch.Tensor:
    """Place logical request rows into their physical batch slots."""
    batch_first = tensor if batch_dim == 0 else tensor.transpose(0, batch_dim)
    slots = batch_index.reshape(-1).long()
    batch_first = torch.zeros_like(batch_first).index_put((slots,), batch_first, accumulate=False)
    return batch_first if batch_dim == 0 else batch_first.transpose(0, batch_dim)


def _batch_index_gather(tensor: torch.Tensor, batch_index: torch.Tensor) -> torch.Tensor:
    """Restore physical-slot rows to logical request order."""
    return tensor.index_select(0, batch_index.reshape(-1).long())


def _qeff_resolve_torch_dtype(dtype, default=torch.float32):
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        normalized = dtype.replace("torch.", "").lower()
        return {
            "float": torch.float32,
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }.get(normalized, default)
    return default


def _qeff_custom_io_precision(dtype, default_dtype="float16"):
    dtype = _qeff_resolve_torch_dtype(dtype, default=None)
    if dtype == torch.float32:
        return "float"
    if dtype == torch.float16:
        return "float16"
    if dtype == torch.bfloat16:
        return "bfloat16"
    return default_dtype


class QEffQwen3_5MoeGatedDeltaNetCustomRMSNormAIC(nn.Module):
    """
    RMSNorm module that works by replacing the current module with compiler known custom-op.
    """

    def forward(self, hidden_states, gate):
        rms_interface = select_interface(CustomRMSNormFunc.apply, torch.ops.qefficient.rms_norm)
        normed = rms_interface(
            hidden_states,
            self.weight.to(hidden_states.dtype),
            self.variance_epsilon if hasattr(self, "variance_epsilon") else self.eps,
        )
        return normed * F.silu(gate.to(torch.float32)).to(normed.dtype)


class QEffQwen3_5MoeDynamicCache(Cache):
    """
    Hybrid cache for Qwen3.5 models.

    Full-attention layers retain KV cache, while linear-attention layers retain
    channel-last convolution state ``[batch, conv_kernel, conv_dim]`` and
    recurrent state ``[batch, value_heads, key_dim, value_dim]``.
    """

    headpar_cpdp_cache_layout = HEADPAR_CPDP_LAYOUT_GQA_V1

    def __init__(self, config):
        super().__init__(layers=[])
        self.config = config
        self.layer_types = list(config.layer_types)
        self.transformer_layers = [i for i, layer_type in enumerate(self.layer_types) if layer_type == "full_attention"]
        self.last_linear_layer = next(
            (i for i in range(len(self.layer_types) - 1, -1, -1) if self.layer_types[i] == "linear_attention"),
            None,
        )
        self.kv_layers = [
            QEffDynamicLayer() if layer_type == "full_attention" else None for layer_type in self.layer_types
        ]
        self.conv_states = [None for _ in self.layer_types]
        self.recurrent_states = [None for _ in self.layer_types]

    @classmethod
    def from_legacy_cache(
        cls,
        config,
        past_key_values: Optional[Tuple[Tuple[torch.FloatTensor, ...], ...]] = None,
    ) -> "QEffQwen3_5MoeDynamicCache":
        cache = cls(config)
        if past_key_values is None:
            return cache

        if not is_layerwise_active():
            # Default path: restore every layer, matching pre-layerwise behavior.
            for layer_idx, layer_state in enumerate(past_key_values):
                if cache.layer_types[layer_idx] == "full_attention":
                    key_states, value_states = layer_state
                    layer = QEffDynamicLayer()
                    layer.keys = key_states
                    layer.values = value_states
                    cache.kv_layers[layer_idx] = layer
                else:
                    conv_state, recurrent_state = layer_state
                    cache.conv_states[layer_idx] = conv_state
                    cache.recurrent_states[layer_idx] = recurrent_state
            return cache

        layer_idx = QEffQwen3_5MoeTextModel._start
        layer_state = past_key_values
        if len(past_key_values) == len(cache.layer_types) and isinstance(past_key_values[layer_idx], (tuple, list)):
            layer_state = past_key_values[layer_idx]
        elif len(past_key_values) == 1 and isinstance(past_key_values[0], (tuple, list)):
            layer_state = past_key_values[0]
        if cache.layer_types[layer_idx] == "full_attention":
            key_states, value_states = layer_state
            layer = QEffDynamicLayer()
            layer.keys = key_states
            layer.values = value_states
            cache.kv_layers[layer_idx] = layer
        else:
            conv_state, recurrent_state = layer_state
            cache.conv_states[layer_idx] = conv_state
            cache.recurrent_states[layer_idx] = recurrent_state
        return cache

    def __len__(self):
        return len(self.layer_types)

    def __getitem__(self, layer_idx) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(layer_idx, slice):
            return tuple(self[idx] for idx in range(*layer_idx.indices(len(self.layer_types))))
        if not isinstance(layer_idx, int):
            raise TypeError(f"Unsupported cache index type: {type(layer_idx)!r}")
        if layer_idx < 0:
            layer_idx += len(self.layer_types)
        if self.layer_types[layer_idx] == "full_attention":
            layer = self.kv_layers[layer_idx]
            return (layer.keys, layer.values)
        return (self.conv_states[layer_idx], self.recurrent_states[layer_idx])

    @property
    def key_cache(self):
        return [None if layer is None else layer.keys for layer in self.kv_layers]

    @property
    def value_cache(self):
        return [None if layer is None else layer.values for layer in self.kv_layers]

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        layer = self.kv_layers[layer_idx]
        if layer is None:
            raise ValueError(f"Layer {layer_idx} is not a full_attention layer")
        return layer.update(key_states, value_states, cache_kwargs)

    def get_seq_length(self, layer_idx: Optional[int] = 0, cache_position: Optional[torch.LongTensor] = None) -> int:
        del cache_position
        if not self.transformer_layers:
            return 0
        if layer_idx not in self.transformer_layers:
            layer_idx = self.transformer_layers[0]
        layer = self.kv_layers[layer_idx]
        return 0 if layer is None or layer.keys is None else layer.keys.shape[-2]

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> Tuple[int, int]:
        kv_offset = 0
        query_length = cache_position.shape[0]
        past_seen_tokens = self.get_seq_length(layer_idx)
        return query_length + past_seen_tokens, kv_offset

    def read_only(self, layer_idx: int, cache_kwargs: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        layer = self.kv_layers[layer_idx]
        if layer is None:
            raise ValueError(f"Layer {layer_idx} is not a full_attention layer")
        return layer.read_only(cache_kwargs)

    def read_only_blocked_kv(self, start_index: int, end_index: int, layer_idx: int, cache_kwargs: dict):
        layer = self.kv_layers[layer_idx]
        if layer is None:
            raise ValueError(f"Layer {layer_idx} is not a full_attention layer")
        return layer.read_only_blocked_kv(start_index, end_index, cache_kwargs)

    def read_only_blockedKV(self, start_index: int, end_index: int, layer_idx: int, cache_kwargs: dict):
        """Compatibility alias for callers using the legacy combined K/V name."""
        return self.read_only_blocked_kv(start_index, end_index, layer_idx, cache_kwargs)

    def read_only_blocked_K(self, start_index: int, end_index: int, layer_idx: int, cache_kwargs: dict):
        layer = self.kv_layers[layer_idx]
        if layer is None:
            raise ValueError(f"Layer {layer_idx} is not a full_attention layer")
        return layer.read_only_blocked_K(start_index, end_index, cache_kwargs)

    def read_only_blocked_V(self, start_index: int, end_index: int, layer_idx: int, cache_kwargs: dict):
        layer = self.kv_layers[layer_idx]
        if layer is None:
            raise ValueError(f"Layer {layer_idx} is not a full_attention layer")
        return layer.read_only_blocked_V(start_index, end_index, cache_kwargs)

    def get_batch_folded_kv(self, layer_idx: int):
        return self.kv_layers[layer_idx].get_batch_folded_kv()

    def read_only_blocked_K_batch(
        self, start_index: int, end_index: int, layer_idx: int, cache_kwargs: dict, folded_cache=None
    ):
        return self.kv_layers[layer_idx].read_only_blocked_K_batch(
            start_index, end_index, cache_kwargs, folded_cache=folded_cache
        )

    def read_only_blocked_V_batch(
        self, start_index: int, end_index: int, layer_idx: int, cache_kwargs: dict, folded_cache=None
    ):
        return self.kv_layers[layer_idx].read_only_blocked_V_batch(
            start_index, end_index, cache_kwargs, folded_cache=folded_cache
        )

    def write_only(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs: dict):
        layer = self.kv_layers[layer_idx]
        if layer is None:
            raise ValueError(f"Layer {layer_idx} is not a full_attention layer")
        return layer.write_only(key_states, value_states, cache_kwargs)

    def write_only_batch(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs: dict
    ):
        layer = self.kv_layers[layer_idx]
        if layer is None:
            raise ValueError(f"Layer {layer_idx} is not a full_attention layer")
        return layer.write_only_batch(key_states, value_states, cache_kwargs)

    def write_only_headpar_cpdp(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs: dict
    ):
        """Write CP/DP head-parallel GQA updates through the selected attention layer."""
        layer = self.kv_layers[layer_idx]
        if layer is None:
            raise ValueError(f"Layer {layer_idx} is not a full_attention layer")
        return layer.write_only_headpar_cpdp(key_states, value_states, cache_kwargs)

    def read_only_headpar_cpdp(self, start_index: int, end_index: int, layer_idx: int, cache_kwargs: dict):
        """Read a local CP context block from the selected compact GQA cache layer."""
        layer = self.kv_layers[layer_idx]
        if layer is None:
            raise ValueError(f"Layer {layer_idx} is not a full_attention layer")
        return layer.read_only_headpar_cpdp(start_index, end_index, cache_kwargs)

    def has_previous_state(self, layer_idx=None) -> bool:
        if layer_idx is not None:
            if layer_idx < 0 or layer_idx >= len(self.layer_types):
                return False
            if self.layer_types[layer_idx] != "linear_attention":
                return False
            return self.conv_states[layer_idx] is not None

        # Layerwise path only materializes the active layer state.
        if is_layerwise_active():
            active_idx = QEffQwen3_5MoeTextModel._start
            if 0 <= active_idx < len(self.layer_types) and self.layer_types[active_idx] == "linear_attention":
                return self.conv_states[active_idx] is not None

        if self.last_linear_layer is None:
            return False
        return self.conv_states[self.last_linear_layer] is not None

    def reorder_cache(self, beam_idx: torch.LongTensor):
        for layer_idx, layer_type in enumerate(self.layer_types):
            if layer_type == "full_attention":
                layer = self.kv_layers[layer_idx]
                if layer is not None and layer.keys is not None:
                    device = layer.keys.device
                    beam_idx_device = beam_idx.to(device)
                    layer.keys = layer.keys.index_select(0, beam_idx_device)
                    layer.values = layer.values.index_select(0, beam_idx_device)
            elif self.conv_states[layer_idx] is not None:
                device = self.conv_states[layer_idx].device
                beam_idx_device = beam_idx.to(device)
                self.conv_states[layer_idx] = self.conv_states[layer_idx].index_select(0, beam_idx_device)
                self.recurrent_states[layer_idx] = self.recurrent_states[layer_idx].index_select(0, beam_idx_device)

    def to_legacy_cache(self) -> Tuple[Tuple[torch.Tensor, ...], ...]:
        legacy_cache = ()
        for layer_idx, layer_type in enumerate(self.layer_types):
            if layer_type == "full_attention":
                layer = self.kv_layers[layer_idx]
                if layer is None or layer.keys is None:
                    legacy_cache += ((torch.empty(0), torch.empty(0)),)
                else:
                    legacy_cache += ((layer.keys, layer.values),)
            else:
                conv_state = self.conv_states[layer_idx]
                recurrent_state = self.recurrent_states[layer_idx]
                legacy_cache += (
                    (
                        torch.empty(0) if conv_state is None else conv_state,
                        torch.empty(0) if recurrent_state is None else recurrent_state,
                    ),
                )
        return legacy_cache


class QEffQwen3_5MoeTextRotaryEmbedding(Qwen3_5MoeTextRotaryEmbedding):
    """
    QEff wrapper for Qwen3.5 text RoPE.

    Similar to Qwen3, this precomputes a reusable base cache and then indexes it
    with the current 3D RoPE position ids before applying the Qwen3.5 MRoPE
    interleaving pattern.
    """

    def __init__(self, config, device=None):
        super().__init__(config=config, device=device)
        self._set_cos_sin_cache(
            seq_len=int(config.max_position_embeddings),
            device=self.inv_freq.device,
            dtype=torch.get_default_dtype(),
        )
        self.mrope_section = config.rope_parameters.get("mrope_section", [11, 11, 10])

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=torch.int64).type_as(self.inv_freq)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)

        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype) * self.attention_scaling,
            self.sin_cached[:seq_len].to(dtype=x.dtype) * self.attention_scaling,
        )


def qeff_apply_interleaved_mrope(freqs, mrope_section):
    """Apply interleaved MRoPE to 3D rotary embeddings.
    Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
    interleaved [THWTHWTHW...TT], preserving frequency continuity.
    args:
        x: (3, bs, seq_len, head_dim // 2)
        mrope_section: (3,)
    returns:
        x_t: (bs, seq_len, head_dim // 2)
    """

    half_shape = freqs[0].shape[-1] // 2
    freqs_t = freqs[0]
    for dim, offset in enumerate((1, 2), start=1):  # H, W
        length = mrope_section[dim] * 3
        idx = slice(offset, length, 3)
        freqs_t[..., idx] = freqs[dim, ..., idx]
        offset += half_shape
        length += half_shape
        idx = slice(offset, length, 3)
        freqs_t[..., idx] = freqs[dim, ..., idx]
    return freqs_t


def qeff_prepare_mrope_cos_sin(cos, sin, position_ids, mrope_section, dtype=None):
    cos = cos.to(device=position_ids.device)
    sin = sin.to(device=position_ids.device)
    invalid_pos_mask = position_ids < 0
    safe_position_ids = torch.where(invalid_pos_mask, torch.zeros_like(position_ids), position_ids)
    flat_pos = safe_position_ids.reshape(-1).to(cos.device)
    cos = cos.index_select(0, flat_pos).reshape(*safe_position_ids.shape, cos.shape[-1])
    sin = sin.index_select(0, flat_pos).reshape(*safe_position_ids.shape, sin.shape[-1])
    cos = qeff_apply_interleaved_mrope(cos, mrope_section).unsqueeze(1)
    sin = qeff_apply_interleaved_mrope(sin, mrope_section).unsqueeze(1)
    if dtype is not None:
        cos = cos.to(dtype=dtype)
        sin = sin.to(dtype=dtype)
    return cos, sin


def qeff_apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, mrope_section=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding with Multimodal Sections to the query and key tensors (https://qwenlm.github.io/blog/qwen2-vl/).

    Explanation:
        Multimodal 3D rotary position embedding is an extension to 1D rotary position embedding. The input embedding
        sequence contains vision (images / videos) embedding and text embedding or just contains text embedding. For
        vision embedding part, we apply rotary position embedding on temporal, height and width dimension seperately.
        Here we split the channel dimension to 3 chunks for the temporal, height and width rotary position embedding.
        For text embedding part, we just apply 1D rotary position embedding. The three rotary position index (temporal,
        height and width) of text embedding is always the same, so the text embedding rotary position embedding has no
        difference with modern LLMs.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`):
            The position indices of the tokens corresponding to the query and key tensors. For example, this can be
            used to pass offsetted position ids when working with a KV-cache.
        mrope_section(`List(int)`):
            Multimodal rope section is for channel dimension of temporal, height and width in rope calculation.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """

    if position_ids is not None:
        cos = cos[position_ids]
        sin = sin[position_ids]
        cos = qeff_apply_interleaved_mrope(cos, mrope_section)
        sin = qeff_apply_interleaved_mrope(sin, mrope_section)
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)

    # Keep half or full tensor for later concatenation
    rotary_dim = cos.shape[-1]
    cos = cos.to(device=q.device)
    sin = sin.to(device=q.device)
    q_rot, q_pass = q[:, :, :, :rotary_dim], q[:, :, :, rotary_dim:]
    k_rot, k_pass = k[:, :, :, :rotary_dim], k[:, :, :, rotary_dim:]

    # Apply rotary embeddings on the first half or full tensor
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    # Concatenate back to full shape
    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)

    return q_embed, k_embed


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    # MIN_MASKED_ATTENTION_VALUE = -10000
    # if attention_mask is not None:
    #     attn_weights = torch.where(
    #         attention_mask, torch.tensor(MIN_MASKED_ATTENTION_VALUE, dtype=torch.float32), attn_weights
    #     )

    mask_value = torch.full_like(attn_weights, MIN_MASKED_ATTENTION_VALUE, dtype=attn_weights.dtype)

    if attention_mask is not None:
        attn_weights = torch.where(attention_mask, mask_value, attn_weights)

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def qeff_torch_causal_conv1d_update(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    position_ids: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    dflash: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _, hidden_size, seq_len = hidden_states.shape
    if conv_state.ndim != 3 or conv_state.shape[-1] != hidden_size:
        raise ValueError(
            "conv_state must use channel-last layout [batch, conv_kernel, conv_dim], "
            f"got shape={tuple(conv_state.shape)} for conv_dim={hidden_size}"
        )

    state_len = conv_state.shape[1]
    conv_state_cf = conv_state.transpose(1, 2)
    pos_ids = position_ids[0] if position_ids.ndim == 3 else position_ids
    hidden_states_new = torch.cat([conv_state_cf, hidden_states], dim=-1).to(weight.dtype)

    position_scalar = pos_ids.reshape(-1)[0]
    seq_len_tensor = torch.full_like(position_scalar, seq_len)
    is_decode = seq_len_tensor == torch.ones_like(seq_len_tensor)

    # Decode is a fixed shift. Keep this branch tensor-only so the compiler can
    # select it for both BS1 and folded decode graphs.
    shifted_conv_state = torch.cat(
        [conv_state[:, 1:, :], hidden_states[:, :, -1:].transpose(1, 2).to(conv_state.dtype)], dim=1
    )
    valid_decode = (pos_ids[:, -1:] >= 0).to(shifted_conv_state.dtype).reshape(-1, 1, 1)
    shifted_conv_state = shifted_conv_state * valid_decode + conv_state * (1 - valid_decode)

    # Prefill and padded chunks retain the general last-valid-position gather.
    if dflash:
        # Distinct chronological keys preserve cached history during padded prefix replay.
        cached_order = torch.arange(state_len, dtype=pos_ids.dtype, device=pos_ids.device)
        cached_order = cached_order.unsqueeze(0).expand(pos_ids.shape[0], -1)
        token_order = torch.where(pos_ids >= 0, pos_ids + state_len, -1)
        order = torch.argsort(torch.cat([cached_order, token_order], dim=1), dim=1)
    else:
        # Derive zeros from an existing state view; torch.zeros emits a dynamic ConstantOfShape in subfunctions.
        zeros = conv_state[:, :, 0].to(pos_ids.dtype) * 0
        order = torch.argsort(torch.cat([zeros, pos_ids], dim=1), dim=1)
    last_positions = order[:, -state_len:]
    ctx_idx = last_positions.to(torch.long).unsqueeze(1).expand(-1, hidden_size, -1)
    gathered_conv_state = torch.gather(hidden_states_new, dim=2, index=ctx_idx).transpose(1, 2)
    updated_conv_state = torch.where(is_decode, shifted_conv_state, gathered_conv_state)
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    out = F.silu(out[:, :, -seq_len:]).to(hidden_states.dtype)
    updated_conv_state = updated_conv_state.clone()
    return out, updated_conv_state


class QEffQwen3_5MoeAttention(Qwen3_5MoeAttention):
    """
    Full-attention path with QEff cache updates for retained-state export.
    """

    def __qeff_init__(self):
        # RoPE tables are prepared once in the text model and passed down.
        return

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[QEffQwen3_5MoeDynamicCache] = None,
        position_ids: Optional[torch.LongTensor] = None,
        comp_ctx_lengths: Optional[torch.LongTensor] = None,
        batch_index: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        dflash_chunk_size: int | None = None,
        dflash_commit_final: torch.Tensor | None = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_and_gate = self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2)
        # Static slicing avoids ONNX SplitToSequence from torch.chunk when
        # layerwise prefill disables canonicalization passes.
        query_states = query_and_gate[..., : self.head_dim]
        gate = query_and_gate[..., self.head_dim :].reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        if position_embeddings is None:
            raise ValueError("`position_embeddings` must be provided for QEffQwen3_5MoeAttention.")
        cos, sin = position_embeddings
        query_states, key_states = qeff_apply_rotary_pos_emb(query_states, key_states, cos, sin)

        past_seen_tokens = past_key_values.get_seq_length(self.layer_idx) if past_key_values is not None else 0
        blocking_config = getattr(self, "attn_blocking_config", AttentionBlockingConfig())
        use_blocking = (
            past_key_values is not None and blocking_config is not None and (blocking_config.mode != BlockingMode.NONE)
        )

        # DFlash proposal KV can stay: causal masking hides the rejected suffix,
        # and the next block overwrites it. Only recurrent state needs prefix commit.
        # Use padding-aware scatter for DFlash even without continuous batching.
        if past_key_values is not None and dflash_commit_final is not None and batch_index is None:
            batch_index = torch.arange(hidden_states.shape[0], device=hidden_states.device).reshape(-1, 1)

        if use_blocking:
            attn_output, attn_weights = generic_blocked_attention_interface(
                module=self,
                query=query_states,
                key=key_states,
                value=value_states,
                attention_mask=attention_mask,
                scaling=self.scaling,
                layer_idx=self.layer_idx,
                past_key_value=past_key_values,
                blocking_config=blocking_config,
                comp_ctx_lengths=comp_ctx_lengths,
                batch_index=batch_index,
                position_ids=position_ids[0],
                past_seen_tokens=past_seen_tokens,
            )
        else:
            if past_key_values is not None:
                # sin and cos are specific to RoPE models; cache_position needed for the static cache
                cache_kwargs = {
                    "sin": sin,
                    "cos": cos,
                    "batch_index": batch_index,
                    "position_ids": position_ids[0],
                }
                if comp_ctx_lengths is not None:
                    attention_mask = attention_mask[:, :, :, : comp_ctx_lengths.shape[-1]]
                    cache_kwargs["CCL"] = attention_mask.shape[-1]
                key_states, value_states = past_key_values.update(
                    key_states, value_states, self.layer_idx, cache_kwargs
                )

            attn_output, attn_weights = eager_attention_forward(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                scaling=self.scaling,
                **kwargs,
            )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class QEffQwen3_5MoeGatedDeltaNet(Qwen3_5MoeGatedDeltaNet):
    """
    Linear-attention path with explicit conv/recurrent retained-state updates.
    """

    def __qeff_init__(self):
        self.chunk_gated_delta_rule = self.torch_chunk_gated_delta_rule_qeff
        self.chunk_gated_delta_solver = "tree"
        self.torch_dtype = self.out_proj.weight.dtype
        self.gdn_full_state_update = bool(getattr(self, "gdn_full_state_update", False))
        chunk_size = int(getattr(self, "gdn_chunk_size", 64) or 64)
        if chunk_size <= 0:
            chunk_size = 64
        self.gdn_chunk_size = chunk_size

        # Precompute all constant masks — no triu/tril with diagonal args at runtime
        # mask_causal: upper triangular including diagonal (diagonal=0)
        # = triu(ones, diagonal=0)
        mask_causal = torch.zeros(chunk_size, chunk_size, dtype=torch.bool)
        for i in range(chunk_size):
            for j in range(i, chunk_size):
                mask_causal[i, j] = True
        self.register_buffer("_mask_causal", mask_causal, persistent=False)
        # shape: (C, C), True above diagonal inclusive

        # mask_strict: strict upper triangular (diagonal=1)
        # = triu(ones, diagonal=1)
        mask_strict = torch.zeros(chunk_size, chunk_size, dtype=torch.bool)
        for i in range(chunk_size):
            for j in range(i + 1, chunk_size):
                mask_strict[i, j] = True
        self.register_buffer("_mask_strict", mask_strict, persistent=False)
        # shape: (C, C), True strictly above diagonal

        # ones_lower: lower triangular all-ones for cumsum replacement
        # = tril(ones, diagonal=0)
        ones_lower = torch.zeros(chunk_size, chunk_size)
        for i in range(chunk_size):
            for j in range(i + 1):
                ones_lower[i, j] = 1.0
        self.register_buffer("_ones_lower", ones_lower, persistent=False)
        # shape: (C, C)

        # eye: identity matrix
        self.register_buffer("_eye", torch.eye(chunk_size), persistent=False)

    # TODO: It would be better to use it directly from HF
    def _solve_chunk_attn_original(self, attn: torch.Tensor, mask: torch.Tensor, eye: torch.Tensor, chunk_size: int):
        for i in range(1, chunk_size):
            row = attn[..., i, :i].clone()
            sub = attn[..., :i, :i].clone()
            attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(dim=-2)
        return attn + eye.to(dtype=attn.dtype)

    def _solve_chunk_attn_forward_sub(self, attn: torch.Tensor, mask: torch.Tensor, eye: torch.Tensor, chunk_size: int):
        del mask
        solved_rows = [attn[..., 0, :]]
        for i in range(1, chunk_size):
            row = attn[..., i, :i]
            sub = torch.stack(solved_rows, dim=-2)[..., :i]
            solved = row + (row.unsqueeze(-1) * sub).sum(dim=-2)
            solved_rows.append(torch.cat((solved, attn[..., i, i:]), dim=-1))
        return torch.stack(solved_rows, dim=-2) + eye.to(device=attn.device, dtype=attn.dtype)

    def _solve_chunk_attn_tree(self, attn: torch.Tensor, mask: torch.Tensor, eye: torch.Tensor, chunk_size: int):
        if chunk_size <= 0 or (chunk_size & (chunk_size - 1)) != 0:
            raise ValueError(f"tree solver requires power-of-two chunk_size, got {chunk_size}")

        source = attn.masked_fill(mask, 0)
        # Build the inverse of (I - source) bottom-up from 1x1 unit blocks.
        # Starting from full chunk_size x chunk_size blocks causes shape mismatches
        # in the first merge (block_size=1).
        unit = torch.ones_like(source[..., :1, :1])
        blocks = [unit for _ in range(chunk_size)]
        block_size = 1

        while len(blocks) > 1:
            merged = []
            for pair in range(0, len(blocks), 2):
                left = blocks[pair]
                right = blocks[pair + 1]
                row0 = pair * block_size
                row1 = row0 + block_size
                lower_left = source[..., row1 : row1 + block_size, row0 : row0 + block_size]
                solved_lower_left = right @ lower_left @ left
                zeros = torch.zeros_like(left)
                merged.append(
                    torch.cat(
                        [
                            torch.cat([left, zeros], dim=-1),
                            torch.cat([solved_lower_left, right], dim=-1),
                        ],
                        dim=-2,
                    )
                )
            blocks = merged
            block_size *= 2

        return blocks[0].to(attn.dtype)

    def _solve_chunk_attn_recursive_sns(
        self, attn: torch.Tensor, mask: torch.Tensor, eye: torch.Tensor, chunk_size: int
    ):
        strict_lower = (~mask).view(1, 1, 1, chunk_size, chunk_size)
        acc_dtype = attn.dtype
        I64 = eye.to(dtype=acc_dtype).view(1, 1, 1, chunk_size, chunk_size)
        A64 = attn.masked_fill(mask, 0).to(acc_dtype)
        ns_iters = int(math.log2(chunk_size)) + 4

        def _ns_solve(L: torch.Tensor) -> torch.Tensor:
            X = I64.clone()
            for _ in range(ns_iters):
                R = I64 - ((I64 - L) @ X)
                ck = X + (X @ R).masked_fill(~strict_lower, 0)
                X = ck.masked_fill(~strict_lower, 0) + I64
            return X

        default_depth = max(1, (math.ceil(math.log2(chunk_size)) - 1) // 2)
        depth = getattr(self, "recursive_sns_depth", None)
        depth = default_depth if depth is None else int(depth)
        depth = max(1, depth)

        X = _ns_solve(A64 * (0.5**depth))
        for _ in range(depth):
            M = (X - I64).masked_fill(~strict_lower, 0)
            Z = _ns_solve(M)
            X = (Z @ X).masked_fill(~strict_lower, 0) + I64
        return X.to(attn.dtype)

    def _solve_chunk_attn_scaled_newton_schulz(
        self, attn: torch.Tensor, mask: torch.Tensor, eye: torch.Tensor, chunk_size: int
    ):
        strict_lower = (~mask).view(1, 1, 1, chunk_size, chunk_size)
        attn_1 = attn.clone()
        acc_dtype = attn.dtype
        I64 = eye.to(dtype=acc_dtype).view(1, 1, 1, chunk_size, chunk_size)
        A64 = attn_1.masked_fill(mask, 0).to(acc_dtype)
        ns_iters = int(math.log2(chunk_size)) + 4
        As = 0.5 * A64

        Xs = I64.clone()
        for _ in range(ns_iters):
            Rs = I64 - ((I64 - As) @ Xs)
            ck = Xs + (Xs @ Rs).masked_fill(~strict_lower, 0)
            Xs = ck.masked_fill(~strict_lower, 0) + I64

        M = (Xs - I64).masked_fill(~strict_lower, 0)
        Z = I64.clone()
        for _ in range(ns_iters):
            Rz = I64 - ((I64 - M) @ Z)
            ck = Z + (Z @ Rz).masked_fill(~strict_lower, 0)
            Z = ck.masked_fill(~strict_lower, 0) + I64

        X = (Z @ Xs).masked_fill(~strict_lower, 0) + I64
        return X.to(attn.dtype)

    def _solve_chunk_attn_factorized(self, attn: torch.Tensor, eye: torch.Tensor):
        eye = eye.to(dtype=attn.dtype)
        L = eye.clone()
        Apow = attn
        K = 32
        for _ in range(int(math.log2(K))):
            L = L @ (eye + Apow)
            Apow = Apow @ Apow
        return L

    def _solve_chunk_attn_horner(self, attn: torch.Tensor, mask: torch.Tensor, eye: torch.Tensor, chunk_size: int):
        A = attn.masked_fill(mask, 0)
        acc_dtype = torch.float32
        A64 = A.to(acc_dtype)
        I64 = eye.to(dtype=acc_dtype).view(1, 1, 1, chunk_size, chunk_size)
        strict_lower = (~mask).view(1, 1, 1, chunk_size, chunk_size)
        K = chunk_size - 1
        S64 = I64.clone()
        for _ in range(K):
            S64 = I64 + (A64 @ S64).masked_fill(~strict_lower, 0)
        return S64.to(A.dtype)

    def _solve_chunk_attn(self, attn: torch.Tensor, mask: torch.Tensor, eye: torch.Tensor, chunk_size: int):
        solver = getattr(self, "chunk_gated_delta_solver", "recursive_sns")
        if solver == "forward_sub":
            return self._solve_chunk_attn_forward_sub(attn, mask, eye, chunk_size)
        if solver == "original":
            return self._solve_chunk_attn_original(attn, mask, eye, chunk_size)
        if solver in ("tree", "forward_sub_tree"):
            return self._solve_chunk_attn_tree(attn, mask, eye, chunk_size)
        if solver == "factorized":
            return self._solve_chunk_attn_factorized(attn, eye)
        if solver == "horner":
            return self._solve_chunk_attn_horner(attn, mask, eye, chunk_size)
        if solver == "scaled_newton_schulz":
            return self._solve_chunk_attn_scaled_newton_schulz(attn, mask, eye, chunk_size)
        return self._solve_chunk_attn_recursive_sns(attn, mask, eye, chunk_size)

    @staticmethod
    def _dflash_triangular_inverse(attn, eye, chunk_size):
        if chunk_size < 2 or chunk_size & (chunk_size - 1):
            raise ValueError("DFlash matrix solve requires a power-of-two chunk size >= 2.")
        # For strictly lower triangular A, A**C = 0. Doubling evaluates
        # I + A + ... + A**(C-1) exactly for power-of-two chunk lengths.
        result = attn + eye
        power = attn
        for _ in range(chunk_size.bit_length() - 2):
            power = power @ power
            result = result + result @ power
        return result

    def torch_chunk_gated_delta_rule_qeff(
        self,
        query,
        key,
        value,
        g,
        beta,
        position_ids=None,
        chunk_size=64,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        use_reciprocal_for_qk_norm=False,
        mask_causal=None,
        mask_strict=None,
        ones_lower=None,
        eye=None,
        use_matrix_solve=False,
        dflash_commit_final=None,
    ):
        tensor_device = query.device
        if mask_causal is not None:
            mask_causal = mask_causal.to(device=tensor_device)
        if mask_strict is not None:
            mask_strict = mask_strict.to(device=tensor_device)
        if ones_lower is not None:
            ones_lower = ones_lower.to(device=tensor_device)
        if eye is not None:
            eye = eye.to(device=tensor_device)
        if ones_lower is not None:
            ones_lower = ones_lower.clone()
        initial_dtype = query.dtype
        # if use_qk_l2norm_in_kernel:
        #     query = l2norm(query, dim=-1, eps=1e-6)
        #     key = l2norm(key, dim=-1, eps=1e-6)
        if use_qk_l2norm_in_kernel:
            query_squared_norm = (query * query).sum(dim=-1, keepdim=True) + 1e-6
            key_squared_norm = (key * key).sum(dim=-1, keepdim=True) + 1e-6
            if use_reciprocal_for_qk_norm:
                query = query * torch.reciprocal(torch.sqrt(query_squared_norm))
                key = key * torch.reciprocal(torch.sqrt(key_squared_norm))
            else:
                query = query / torch.sqrt(query_squared_norm)
                key = key / torch.sqrt(key_squared_norm)
        query, key, value, beta, g = [
            x.transpose(1, 2).contiguous().to(self.torch_dtype) for x in (query, key, value, beta, g)
        ]

        if position_ids is not None:
            mask = (position_ids[0] != -1).unsqueeze(1)
        else:
            batch_size_tmp, seq_len_tmp = query.shape[0], query.shape[2]
            mask = torch.ones(batch_size_tmp, 1, seq_len_tmp, dtype=torch.bool, device=query.device)

        zeros = torch.zeros(g.shape, dtype=g.dtype, device=g.device)

        g = torch.where(mask, g, zeros)
        beta = torch.where(mask, beta, zeros)

        qkv_zeros = torch.zeros(key.shape, dtype=key.dtype, device=key.device)
        key = torch.where(mask.unsqueeze(-1), key, qkv_zeros)
        query = torch.where(mask.unsqueeze(-1), query, qkv_zeros)
        value = torch.where(mask.unsqueeze(-1), value, qkv_zeros)

        batch_size, num_heads, sequence_length, k_head_dim = key.shape
        v_head_dim = value.shape[-1]
        pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
        # QAIC's LoadPad kernel only supports float32/int32/int64 inputs, so bf16/fp16
        # tensors are padded via torch.cat with a zero tensor instead of F.pad.
        query = torch.cat(
            [query, torch.zeros(*query.shape[:2], pad_size, query.shape[3], dtype=query.dtype, device=query.device)],
            dim=2,
        )
        key = torch.cat(
            [key, torch.zeros(*key.shape[:2], pad_size, key.shape[3], dtype=key.dtype, device=key.device)], dim=2
        )
        value = torch.cat(
            [
                value,
                torch.zeros(*value.shape[:2], pad_size, value.shape[3], dtype=value.dtype, device=value.device),
            ],
            dim=2,
        )
        beta = torch.cat([beta, torch.zeros(*beta.shape[:2], pad_size, dtype=beta.dtype, device=beta.device)], dim=2)
        g = torch.cat([g, torch.zeros(*g.shape[:2], pad_size, dtype=g.dtype, device=g.device)], dim=2)
        total_sequence_length = sequence_length + pad_size
        scale = 1 / (self.head_k_dim**0.5)
        query = query * scale

        v_beta = value * beta.unsqueeze(-1)
        k_beta = key * beta.unsqueeze(-1)
        # reshape to chunks
        query, key, value, k_beta, v_beta = [
            x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
        ]
        g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
        mask = mask_causal.to(device=g.device) if mask_causal is not None else None
        mask_strict = mask_strict.to(device=g.device) if mask_strict is not None else None

        # chunk decay
        # Use the precomputed cumsum matrix so strict dynamo subfunctions do not alias a captured buffer.
        if ones_lower is None:
            idx = torch.arange(g.size(-1), device=g.device)
            ones_lower = (idx.unsqueeze(1) >= idx.unsqueeze(0)).to(g.dtype)
        else:
            ones_lower = ones_lower.to(device=g.device, dtype=g.dtype).clone()

        g = g @ ones_lower.T

        # decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril() # original decay_mask

        diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # (B, H, num_chunks, C, C)
        diff = diff * (~mask_strict).float()  # zero upper triangle (strict)
        decay_mask = diff.exp().float()
        decay_mask = (decay_mask * (~mask_strict).float()).to(self.torch_dtype)

        attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
        I_base = eye if eye is not None else torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
        if use_matrix_solve:
            attn = self._dflash_triangular_inverse(attn, I_base.to(dtype=attn.dtype, device=attn.device), chunk_size)
        else:
            attn = self._solve_chunk_attn(attn=attn, mask=mask, eye=I_base, chunk_size=chunk_size)

        value = attn @ v_beta
        k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

        last_recurrent_state = (
            torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
            if initial_state is None
            else initial_state.to(value)
        )
        if dflash_commit_final is not None:
            core_attn_out, last_recurrent_state = dflash_chunk_gated_delta_scan(
                query,
                key,
                value,
                k_cumdecay,
                g,
                decay_mask,
                mask_strict,
                last_recurrent_state,
                dflash_commit_final,
            )
        else:
            chunk_outputs = []
            mask = mask_strict

            for i in range(total_sequence_length // chunk_size):
                q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
                attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
                v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
                v_new = v_i - v_prime
                attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
                chunk_outputs.append(attn_inter + attn @ v_new)
                last_recurrent_state = (
                    last_recurrent_state * g[:, :, i, -1, None, None].exp()
                    + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
                )
            core_attn_out = torch.stack(chunk_outputs, dim=2)

        if not output_final_state:
            last_recurrent_state = None
        core_attn_out = core_attn_out.reshape(
            core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
        )
        core_attn_out = core_attn_out[:, :, :sequence_length]
        core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
        if last_recurrent_state is not None:
            last_recurrent_state = last_recurrent_state.to(initial_dtype)
        return core_attn_out, last_recurrent_state

    def _recurrent_step_batched(self, query, key, value, g, beta, recurrent_state, gdn_num_head_blocks: int = 1):
        if query.shape[1] != 1:
            raise ValueError("_recurrent_step_batched is decode-only and requires sequence_length == 1")
        if gdn_num_head_blocks <= 1:
            return recurrent_gdn_decode_forward(query, key, value, g, beta, recurrent_state)
        return blocked_gdn_decode_forward(
            query,
            key,
            value,
            g,
            beta,
            recurrent_state,
            gdn_num_head_blocks=gdn_num_head_blocks,
        )

    def forward(
        self,
        hidden_states,
        cache_params=None,
        cache_position=None,
        attention_mask=None,
        position_ids=None,
        batch_index: Optional[torch.LongTensor] = None,
        batch_fold: bool = False,
        gdn_num_head_blocks: int = 1,
        dflash_chunk_size: int | None = None,
        return_cache_states: bool = False,
        dflash_commit_final: torch.Tensor | None = None,
    ):
        batch_size, seq_len, _ = hidden_states.shape

        # ── Projections ──────────────────────────────────────
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        beta = self.in_proj_b(hidden_states).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias)

        # ── Conv (unified, handles T=1 and T=N) ──────────────
        if cache_params is not None:
            conv_state_all = cache_params.conv_states[self.layer_idx]
            recurrent_state_all = cache_params.recurrent_states[self.layer_idx]
            # The decoder wrapper clears batch_index only after placing a full
            # compute batch into physical cache-slot order.
            state_batch_index = batch_index

            if conv_state_all is None or recurrent_state_all is None:
                # Eager prefill can create the hybrid cache before GDN state exists.
                conv_state_all = mixed_qkv.new_zeros(batch_size, self.conv_kernel_size, self.conv_dim)
                recurrent_state_all = torch.zeros(
                    batch_size,
                    self.num_v_heads,
                    self.head_k_dim,
                    self.head_v_dim,
                    dtype=self.A_log.dtype,
                    device=hidden_states.device,
                )
                cache_params.conv_states[self.layer_idx] = conv_state_all
                cache_params.recurrent_states[self.layer_idx] = recurrent_state_all

            # Continuous batching path: gather only active rows, then scatter updates back.
            if state_batch_index is not None:
                conv_batch_index = state_batch_index.to(conv_state_all.device)
                conv_ctx_indices = torch.arange(
                    conv_state_all.shape[1], dtype=torch.int64, device=conv_state_all.device
                )[None, :]
                conv_state = ctx_gather_cb_3d(conv_state_all, conv_batch_index, conv_ctx_indices)

                recurrent_batch_index = state_batch_index.to(recurrent_state_all.device)
                recurrent_ctx_indices = torch.arange(
                    recurrent_state_all.shape[2], dtype=torch.int64, device=recurrent_state_all.device
                )[None, None, :]
                recurrent_state = ctx_gather_cb(
                    recurrent_state_all, recurrent_batch_index, recurrent_ctx_indices, recurrent_state_all.shape[2]
                )
            else:
                conv_state = conv_state_all
                recurrent_state = recurrent_state_all

            if position_ids is not None:
                text_position_ids = position_ids[0] if position_ids.ndim == 3 else position_ids
                zero_cumsum = torch.cumsum((text_position_ids == 0).to(torch.int32), dim=1)[:, -1:]
                conv_reset_mask = zero_cumsum.to(dtype=torch.bool, device=conv_state.device).reshape(
                    conv_state.shape[0], *([1] * (conv_state.ndim - 1))
                )
                # Blend the small reset mask instead of broadcasting it through
                # a full Select/Where tensor in the folded decode graph.
                conv_keep = (~conv_reset_mask).to(conv_state.dtype)
                conv_state = conv_state * conv_keep

                recurrent_reset_mask = conv_reset_mask.reshape(
                    recurrent_state.shape[0], *([1] * (recurrent_state.ndim - 1))
                ).to(device=recurrent_state.device)
                recurrent_keep = (~recurrent_reset_mask).to(recurrent_state.dtype)
                recurrent_state = recurrent_state * recurrent_keep

            if dflash_commit_final is not None:
                # Leave retained rows untouched when verification has no prefix to commit.
                commit_rows = (position_ids[0] >= 0).any(dim=1, keepdim=True)
                commit_rows = commit_rows & (
                    dflash_commit_final.bool() | (position_ids[0, :, :-dflash_chunk_size] >= 0).any(dim=1, keepdim=True)
                )
                # Replay padding must not become history for the verification half.
                prefix_qkv, prefix_conv_state = qeff_torch_causal_conv1d_update(
                    mixed_qkv[:, :, :-dflash_chunk_size],
                    conv_state,
                    self.conv1d.weight.squeeze(1),
                    position_ids[:, :, :-dflash_chunk_size],
                    self.conv1d.bias,
                    dflash=True,
                )
                suffix_qkv, final_conv_state = qeff_torch_causal_conv1d_update(
                    mixed_qkv[:, :, -dflash_chunk_size:],
                    prefix_conv_state,
                    self.conv1d.weight.squeeze(1),
                    position_ids[:, :, -dflash_chunk_size:],
                    self.conv1d.bias,
                    dflash=True,
                )
                mixed_qkv = torch.cat([prefix_qkv, suffix_qkv], dim=-1)
                new_conv_state = torch.where(dflash_commit_final.bool(), final_conv_state, prefix_conv_state)
            else:
                mixed_qkv, new_conv_state = qeff_torch_causal_conv1d_update(
                    mixed_qkv,
                    conv_state,
                    self.conv1d.weight.squeeze(1),
                    position_ids,
                    self.conv1d.bias,
                    dflash=dflash_chunk_size is not None,
                )
            if state_batch_index is not None:
                conv_batch_index = state_batch_index.to(conv_state_all.device)
                conv_position_ids = torch.arange(
                    conv_state_all.shape[1], dtype=torch.int64, device=conv_state_all.device
                )[None, :]
                if dflash_commit_final is not None:
                    conv_position_ids = torch.where(commit_rows, conv_position_ids, torch.iinfo(torch.int32).max)
                updated_conv_state = ctx_scatter_cb_3d(
                    conv_state_all, conv_batch_index, conv_position_ids, new_conv_state
                )
            else:
                updated_conv_state = new_conv_state
            if not return_cache_states:
                cache_params.conv_states[self.layer_idx] = updated_conv_state
        else:
            recurrent_state = None
            mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])

        # ── Split Q/K/V ──────────────────────────────────────
        mixed_qkv = mixed_qkv.transpose(1, 2)
        # query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = mixed_qkv[..., : self.key_dim]
        key = mixed_qkv[..., self.key_dim : 2 * self.key_dim]
        value = mixed_qkv[..., 2 * self.key_dim :]
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        # ── Recurrent State ───────────────────────────────────
        if cache_params is not None:
            if dflash_chunk_size is not None:
                # Select chunk execution at export time, including prefix replay.
                # The scripted scan also supports larger prompt specializations.
                if self.gdn_chunk_size < dflash_chunk_size:
                    raise ValueError(f"Qwen3.5-MoE DFlash requires gdn_chunk_size >= {dflash_chunk_size}.")
                core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                    query,
                    key,
                    value,
                    g=g,
                    beta=beta,
                    position_ids=position_ids,
                    chunk_size=dflash_chunk_size,
                    initial_state=recurrent_state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                    mask_causal=self._mask_causal[:dflash_chunk_size, :dflash_chunk_size],
                    mask_strict=self._mask_strict[:dflash_chunk_size, :dflash_chunk_size],
                    ones_lower=self._ones_lower[:dflash_chunk_size, :dflash_chunk_size],
                    eye=self._eye[:dflash_chunk_size, :dflash_chunk_size],
                    use_matrix_solve=getattr(self, "dflash_matrix_solve", True),
                    dflash_commit_final=dflash_commit_final,
                )
            elif batch_fold:
                # Folded decode is exported with a static one-token sequence.
                core_attn_out, last_recurrent_state = self._recurrent_step_batched(
                    query,
                    key,
                    value,
                    g,
                    beta,
                    recurrent_state,
                    gdn_num_head_blocks=gdn_num_head_blocks,
                )
            else:
                # General graphs serve both prefill and decode; select the
                # matching branch at runtime after export.
                recurrent_out, recurrent_state_new = recurrent_gdn_decode_forward(
                    query,
                    key,
                    value,
                    g,
                    beta,
                    recurrent_state,
                )
                chunk_out, chunk_state = self.chunk_gated_delta_rule(
                    query,
                    key,
                    value,
                    g=g,
                    beta=beta,
                    position_ids=position_ids,
                    chunk_size=self.gdn_chunk_size,
                    initial_state=recurrent_state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                    use_reciprocal_for_qk_norm=batch_index is None and not batch_fold,
                    mask_causal=self._mask_causal,
                    mask_strict=self._mask_strict,
                    ones_lower=self._ones_lower,
                    eye=self._eye,
                )
                position_scalar = position_ids.reshape(-1)[0]
                seq_len_tensor = torch.full_like(position_scalar, hidden_states.shape[1])
                is_decode = seq_len_tensor == torch.ones_like(seq_len_tensor)
                core_attn_out = torch.where(is_decode, recurrent_out, chunk_out)
                last_recurrent_state = torch.where(is_decode, recurrent_state_new, chunk_state)

            if state_batch_index is not None:
                recurrent_batch_index = state_batch_index.to(recurrent_state_all.device)
                recurrent_position_ids = torch.arange(
                    recurrent_state_all.shape[2], dtype=torch.int64, device=recurrent_state_all.device
                )[None, :].expand(recurrent_batch_index.shape[0], -1)
                if dflash_commit_final is not None:
                    recurrent_position_ids = torch.where(
                        commit_rows, recurrent_position_ids, torch.iinfo(torch.int32).max
                    )
                updated_recurrent_state = ctx_scatter_cb(
                    recurrent_state_all,
                    recurrent_batch_index,
                    recurrent_position_ids,
                    last_recurrent_state.to(recurrent_state_all.dtype),
                )
            else:
                updated_recurrent_state = last_recurrent_state
            if not return_cache_states:
                cache_params.recurrent_states[self.layer_idx] = updated_recurrent_state

        else:
            # No cache — prefill only, no state needed
            core_attn_out, _ = self.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                position_ids=position_ids,
                chunk_size=self.gdn_chunk_size,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                mask_causal=self._mask_causal,
                mask_strict=self._mask_strict,
                ones_lower=self._ones_lower,
                eye=self._eye,
            )

        # ── Output ────────────────────────────────────────────
        core_attn_out = self.norm(core_attn_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1).to(self.out_proj.weight.dtype)
        output = self.out_proj(core_attn_out)
        if return_cache_states:
            return output, updated_conv_state, updated_recurrent_state
        return output

    @staticmethod
    def apply_mask_to_padding_states(hidden_states, attention_mask):
        if attention_mask is not None and attention_mask.shape[1] > 1:
            dtype = hidden_states.dtype
            hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
        return hidden_states


class QEffQwen3_5MoeDecoderLayer(Qwen3_5MoeDecoderLayer):
    def __qeff_init__(self):
        layer_type = getattr(self, "layer_type", getattr(self, "block_type", None))
        self.layer_type = layer_type
        if layer_type == "linear_attention":
            self.__class__ = QEffQwen3_5MoeLinearAttentionDecoderLayer
            self.linear_attn.__class__ = QEffQwen3_5MoeGatedDeltaNet
            self.linear_attn.__qeff_init__()
        elif layer_type == "full_attention":
            self.__class__ = QEffQwen3_5MoeFullAttentionDecoderLayer
            self.self_attn.__class__ = QEffQwen3_5MoeAttention
            self.self_attn.__qeff_init__()

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[QEffQwen3_5MoeDynamicCache] = None,
        comp_ctx_lengths: Optional[torch.LongTensor] = None,
        batch_index: Optional[torch.LongTensor] = None,
        batch_fold: bool = False,
        gdn_num_head_blocks: int = 1,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        dflash_chunk_size: int | None = None,
        **kwargs,
    ) -> Union[torch.FloatTensor, Tuple[torch.FloatTensor, torch.Tensor, torch.Tensor]]:
        del use_cache
        return_cache_states = kwargs.pop("return_cache_states", False)
        dflash_commit_final = kwargs.pop("dflash_commit_final", None)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states=hidden_states,
                cache_params=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
                position_ids=position_ids,
                batch_index=batch_index,
                batch_fold=batch_fold,
                gdn_num_head_blocks=gdn_num_head_blocks,
                dflash_chunk_size=dflash_chunk_size,
                return_cache_states=return_cache_states,
                dflash_commit_final=dflash_commit_final,
            )
            if return_cache_states:
                hidden_states, conv_state, recurrent_state = hidden_states
        else:
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                comp_ctx_lengths=comp_ctx_lengths,
                batch_index=batch_index,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                dflash_chunk_size=dflash_chunk_size,
                dflash_commit_final=dflash_commit_final,
                **kwargs,
            )
            if return_cache_states:
                conv_state, recurrent_state = past_key_values[self.self_attn.layer_idx]

        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        # For the MoE layers, we need to unpack
        if isinstance(hidden_states, tuple):
            hidden_states, _ = hidden_states
        hidden_states = residual + hidden_states
        if return_cache_states:
            return hidden_states, conv_state, recurrent_state
        return hidden_states


class QEffQwen3_5MoeLinearAttentionDecoderLayer(QEffQwen3_5MoeDecoderLayer):
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[QEffQwen3_5MoeDynamicCache] = None,
        comp_ctx_lengths: Optional[torch.LongTensor] = None,
        batch_index: Optional[torch.LongTensor] = None,
        batch_fold: bool = False,
        gdn_num_head_blocks: int = 1,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> torch.FloatTensor:
        return super().forward(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            comp_ctx_lengths=comp_ctx_lengths,
            batch_index=batch_index,
            batch_fold=batch_fold,
            gdn_num_head_blocks=gdn_num_head_blocks,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )


class QEffQwen3_5MoeFullAttentionDecoderLayer(QEffQwen3_5MoeDecoderLayer):
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[QEffQwen3_5MoeDynamicCache] = None,
        comp_ctx_lengths: Optional[torch.LongTensor] = None,
        batch_index: Optional[torch.LongTensor] = None,
        batch_fold: bool = False,
        gdn_num_head_blocks: int = 1,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> torch.FloatTensor:
        return super().forward(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            comp_ctx_lengths=comp_ctx_lengths,
            batch_index=batch_index,
            batch_fold=batch_fold,
            gdn_num_head_blocks=gdn_num_head_blocks,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )


class QEffQwen3_5MoeTextModel(Qwen3_5MoeTextModel):
    _start = 0
    _end = 0
    _total_layers = None

    def __qeff_init__(self):
        self.rotary_emb = QEffQwen3_5MoeTextRotaryEmbedding(config=self.config)
        self.sin_cached = torch.nn.Parameter(
            (self.rotary_emb.sin_cached * self.rotary_emb.attention_scaling).contiguous()
        )
        self.cos_cached = torch.nn.Parameter(
            (self.rotary_emb.cos_cached * self.rotary_emb.attention_scaling).contiguous()
        )

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[QEffQwen3_5MoeDynamicCache, Tuple[Tuple[torch.FloatTensor, ...], ...]]] = None,
        comp_ctx_lengths: Optional[torch.LongTensor] = None,
        batch_index: Optional[torch.LongTensor] = None,
        batch_fold: bool = False,
        gdn_num_head_blocks: int = 1,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        output_hidden_states: Optional[bool] = None,
        cache_commit: torch.Tensor | None = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_legacy_cache = False

        if past_key_values is not None and not isinstance(past_key_values, QEffQwen3_5MoeDynamicCache):
            return_legacy_cache = True
            past_key_values = QEffQwen3_5MoeDynamicCache.from_legacy_cache(self.config, past_key_values)
        elif use_cache and past_key_values is None:
            past_key_values = QEffQwen3_5MoeDynamicCache(self.config)

        target_layer_ids = getattr(self, "target_layer_ids", None)
        if target_layer_ids:
            if is_layerwise_active() or kwargs.get("layer_indices_to_run") is not None:
                raise ValueError(
                    "Qwen3.5-MoE DFlash requires the full target model; layerwise execution is unsupported."
                )
            if cache_commit is None:
                raise ValueError(
                    "Qwen3.5-MoE DFlash requires cache_commit: 1 commits all valid positions; "
                    "0 commits only the accepted-prefix half of the concatenated decode input."
                )
            if batch_fold:
                raise ValueError("Qwen3.5-MoE DFlash does not support batch-folded attention.")
            if past_key_values is None or any(
                past_key_values.conv_states[i] is None or past_key_values.recurrent_states[i] is None
                for i, kind in enumerate(self.config.layer_types)
                if kind == "linear_attention"
            ):
                raise ValueError("Qwen3.5-MoE DFlash requires preallocated convolution and recurrent states.")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        start, end = resolve_layer_window(QEffQwen3_5MoeTextModel, len(self.layers))
        if cache_position is None or target_layer_ids:
            past_seen_tokens = past_key_values.get_seq_length(layer_idx=start) if past_key_values is not None else 0
        if cache_position is None:
            active_layer_type = self.config.layer_types[start] if start < len(self.config.layer_types) else None
            if is_layerwise_active() and position_ids is not None and active_layer_type == "linear_attention":
                text_position_ids = position_ids[0] if position_ids.ndim == 3 else position_ids
                cache_position = text_position_ids[0].clamp_min(0)
            else:
                cache_position = torch.arange(
                    past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
                )
        position_ids = _expand_mrope_position_ids(position_ids, cache_position, inputs_embeds.shape[0])
        text_position_ids = position_ids[0] if position_ids.ndim == 3 else position_ids
        rotary_position_ids = (
            position_ids[1:] if position_ids.ndim == 3 and position_ids.shape[0] == 4 else position_ids
        )

        if isinstance(attention_mask, torch.Tensor):
            target_length = attention_mask.shape[-1]
        elif past_seen_tokens > 0:
            # QEff caches are preallocated, so this is the cache storage length.
            target_length = past_seen_tokens
        else:
            target_length = text_position_ids.shape[-1]

        causal_mask = _create_causal_mask(
            position_ids=text_position_ids, target_length=target_length, sliding_window=None
        )
        if hasattr(self, "_update_linear_attn_mask"):
            linear_attn_mask = self._update_linear_attn_mask(attention_mask, past_key_values)
        else:
            linear_attn_mask = create_recurrent_attention_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
            )
        hidden_states = inputs_embeds

        rope_parameters = getattr(self.config, "rope_parameters", {}) or {}
        mrope_section = rope_parameters.get("mrope_section", [11, 11, 10])
        cos, sin = qeff_prepare_mrope_cos_sin(
            self.cos_cached, self.sin_cached, rotary_position_ids, mrope_section, dtype=hidden_states.dtype
        )
        position_embeddings = (cos, sin)
        all_hidden_states = () if output_hidden_states else None
        target_hidden_list = []
        layer_indices_to_run = kwargs.get("layer_indices_to_run", None)
        export_cache_states = torch._dynamo.is_compiling() and use_cache
        exported_cache_states = {}

        for layer_idx, decoder_layer in enumerate(self.layers):
            if layer_idx < start or layer_idx >= end:
                continue
            if layer_indices_to_run is not None and layer_idx not in layer_indices_to_run:
                continue
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            if target_layer_ids and layer_idx in target_layer_ids:
                target_hidden_list.append(hidden_states)

            layer_mask = linear_attn_mask if decoder_layer.layer_type == "linear_attention" else causal_mask
            layer_output = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=layer_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                comp_ctx_lengths=comp_ctx_lengths,
                batch_index=batch_index,
                batch_fold=batch_fold,
                gdn_num_head_blocks=gdn_num_head_blocks,
                use_cache=use_cache,
                cache_position=cache_position,
                dflash_chunk_size=getattr(self, "dflash_chunk_size", QWEN3_5_MOE_DFLASH_CHUNK_SIZE)
                if target_layer_ids
                else None,
                return_cache_states=export_cache_states,
                dflash_commit_final=cache_commit if target_layer_ids else None,
                **kwargs,
            )
            if export_cache_states:
                hidden_states, state_0, state_1 = layer_output
                exported_cache_states[layer_idx] = (state_0, state_1)
            else:
                hidden_states = layer_output

        if target_layer_ids and self.config.num_hidden_layers in target_layer_ids:
            target_hidden_list.append(hidden_states)
        if is_last_layer_window(QEffQwen3_5MoeTextModel, len(self.layers)):
            hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if export_cache_states:
            if is_layerwise_active():
                past_key_values = (exported_cache_states[QEffQwen3_5MoeTextModel._start],)
            else:
                past_key_values = tuple(exported_cache_states[idx] for idx in range(len(self.layers)))
        elif return_legacy_cache:
            past_key_values = past_key_values.to_legacy_cache()

        if is_layerwise_active():
            past_key_values = past_key_values[QEffQwen3_5MoeTextModel._start]
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=compute_dflash_target_hidden_states(target_hidden_list, self.fc, self.hidden_norm)
            if target_layer_ids
            else None,
        )


class QEffQwen3_5MoeForCausalLM(Qwen3_5MoeForCausalLM):
    headpar_cpdp_cache_layout = HEADPAR_CPDP_LAYOUT_GQA_V1

    def get_submodules_for_export(self) -> Type[nn.Module]:
        specialized_classes = {
            QEffQwen3_5MoeLinearAttentionDecoderLayer,
            QEffQwen3_5MoeFullAttentionDecoderLayer,
        }
        layers = getattr(getattr(self, "model", None), "layers", ())
        layer_classes = {layer.__class__ for layer in layers}
        specialized_layers = layer_classes & specialized_classes
        return specialized_layers or {QEffQwen3_5MoeDecoderLayer}

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        if hasattr(past_key_values, "reorder_cache"):
            past_key_values.reorder_cache(beam_idx)
        return past_key_values

    def _iter_retained_state_names(self) -> List[str]:
        names = []
        for layer_idx, layer_type in enumerate(self.config.layer_types):
            if layer_type == "full_attention":
                names.extend([f"past_key.{layer_idx}", f"past_value.{layer_idx}"])
            else:
                names.extend([f"conv_state.{layer_idx}", f"recurrent_state.{layer_idx}"])
        return names

    def get_retained_state_names(self) -> List[str]:
        return self._iter_retained_state_names()

    @staticmethod
    def get_onnx_export_seq_len(
        default_seq_len: int,
        prefill_seq_len: Optional[int] = None,
        prefill_only: Optional[bool] = None,
        **kwargs,
    ) -> int:
        del prefill_only, kwargs
        # GDN unrolls its chunk loop during Dynamo export, so prefill must trace
        # the exact fixed specialization length requested for runtime dispatch.
        return prefill_seq_len if prefill_seq_len is not None else default_seq_len

    def prepare_onnx_export_inputs(
        self,
        example_inputs: dict,
        dynamic_axes: dict,
        seq_len: int,
        **kwargs,
    ) -> Tuple[dict, dict]:
        del kwargs
        rope_parameters = getattr(self.config, "rope_parameters", None) or {}
        batch_axis = 0
        if rope_parameters.get("mrope_section") is not None:
            example_inputs["position_ids"] = example_inputs["position_ids"].unsqueeze(0).repeat(4, 1, 1)
            batch_axis = 1
        dynamic_axes["position_ids"] = {batch_axis: "batch_size", batch_axis + 1: "seq_len"}
        if seq_len == 1:
            dynamic_axes["input_ids"] = {0: "batch_size"}
            dynamic_axes["position_ids"] = {batch_axis: "batch_size"}
        return example_inputs, dynamic_axes

    def get_onnx_past_key_value_names(self, layer_idx: int, layer_state=None) -> List[str]:
        if self.config.layer_types[layer_idx] == "full_attention":
            return [f"past_key.{layer_idx}", f"past_value.{layer_idx}"]
        return [f"conv_state.{layer_idx}", f"recurrent_state.{layer_idx}"]

    def _get_compact_headpar_factors(self) -> Tuple[int, int]:
        """Return the shared CP/DP topology for full-attention retained states.

        CP/DP head-parallel decode stores native-GQA KV state as
        ``[B / DP, DP * CP * Hkv, T / CP, D]``. Validate that every
        full-attention layer uses the same topology before exporting retained
        states with the compact cache signature.
        """
        factors = None
        layers = getattr(getattr(self, "model", None), "layers", ())
        for layer_idx, layer_type in enumerate(self.config.layer_types):
            if layer_type != "full_attention" or layer_idx >= len(layers):
                continue
            blocking_config = getattr(getattr(layers[layer_idx], "self_attn", None), "attn_blocking_config", None)
            if blocking_config is None or BlockingMode.resolve(blocking_config.mode) != BlockingMode.KV_HEADPAR:
                continue
            layer_factors = (int(blocking_config.attn_dp or 1), int(blocking_config.attn_cp or 1))
            if layer_factors == (1, 1):
                continue
            if factors is not None and factors != layer_factors:
                raise ValueError("All full-attention layers must use the same CP/DP kv_headpar factors.")
            factors = layer_factors
        return factors or (1, 1)

    def _retained_state_dtypes(self) -> dict:
        kv_dtype = _qeff_resolve_torch_dtype(getattr(self.config, "torch_dtype", torch.float32))
        recurrent_dtype = _qeff_resolve_torch_dtype(getattr(self.config, "mamba_ssm_dtype", None))
        dtypes = {}
        for layer_idx, layer_type in enumerate(self.config.layer_types):
            if layer_type == "full_attention":
                dtypes[f"past_key.{layer_idx}"] = kv_dtype
                dtypes[f"past_value.{layer_idx}"] = kv_dtype
            else:
                dtypes[f"conv_state.{layer_idx}"] = kv_dtype
                dtypes[f"recurrent_state.{layer_idx}"] = recurrent_dtype
        return dtypes

    def get_retained_state_custom_io_dtypes(self, default_dtype: str = "float16") -> dict:
        return {
            name: _qeff_custom_io_precision(dtype, default_dtype=default_dtype)
            for name, dtype in self._retained_state_dtypes().items()
        }

    def get_onnx_retained_state_specs(
        self,
        batch_size: int,
        seq_len: int,
        kv_cache_shape: List[int],
        continuous_batching: bool = False,
        retain_full_kv: bool = False,
    ) -> dict:
        del seq_len, retain_full_kv
        batch_axis_name = "full_batch_size" if continuous_batching else "batch_size"
        attn_dp, attn_cp = self._get_compact_headpar_factors()
        uses_compact_headpar_cache = (attn_dp, attn_cp) != (1, 1)
        if uses_compact_headpar_cache and continuous_batching:
            raise ValueError("CP/DP kv_headpar does not support continuous batching.")
        if uses_compact_headpar_cache:
            if len(kv_cache_shape) != 4:
                raise ValueError("CP/DP kv_headpar requires rank-4 KV retained-state tensors.")
            if batch_size % attn_dp:
                raise ValueError(f"batch_size ({batch_size}) must be divisible by attn_dp ({attn_dp}).")
            compact_kv_cache_shape = (
                batch_size // attn_dp,
                kv_cache_shape[1] * attn_dp * attn_cp,
                -(-kv_cache_shape[2] // attn_cp),
                kv_cache_shape[3],
            )
        specs = {
            "past_key_values": [],
            "input_names": [],
            "output_names": [],
            "dynamic_axes": {},
            "state_dtypes": {},
        }

        state_dtypes = self._retained_state_dtypes()
        for layer_idx, layer_type in enumerate(self.config.layer_types):
            if layer_type == "full_attention":
                layer_names = [f"past_key.{layer_idx}", f"past_value.{layer_idx}"]
                full_attention_cache_shape = compact_kv_cache_shape if uses_compact_headpar_cache else kv_cache_shape
                layer_tensors = [
                    torch.zeros(tuple(full_attention_cache_shape), dtype=state_dtypes[layer_names[0]]),
                    torch.zeros(tuple(full_attention_cache_shape), dtype=state_dtypes[layer_names[1]]),
                ]
                full_attention_ctx_axis = "local_ctx_len" if uses_compact_headpar_cache else "ctx_len"
                full_attention_batch_axis = "local_batch_size" if attn_dp > 1 else batch_axis_name
                layer_axes = [
                    {0: full_attention_batch_axis, 2: full_attention_ctx_axis},
                    {0: full_attention_batch_axis, 2: full_attention_ctx_axis},
                ]
            else:
                layer = self.model.layers[layer_idx].linear_attn
                conv_shape = (batch_size, layer.conv_kernel_size, layer.conv_dim)
                recurrent_shape = (batch_size, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim)
                layer_names = [f"conv_state.{layer_idx}", f"recurrent_state.{layer_idx}"]
                layer_tensors = [
                    torch.zeros(conv_shape, dtype=state_dtypes[layer_names[0]]),
                    torch.zeros(recurrent_shape, dtype=state_dtypes[layer_names[1]]),
                ]
                layer_axes = [{0: batch_axis_name}, {0: batch_axis_name}]

            specs["past_key_values"].append(layer_tensors)
            for name, axes in zip(layer_names, layer_axes):
                specs["input_names"].append(name)
                specs["output_names"].append(f"{name}_RetainedState")
                specs["dynamic_axes"][name] = axes
                specs["state_dtypes"][name] = state_dtypes[name]

        return specs

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[QEffQwen3_5MoeDynamicCache, Tuple[Tuple[torch.FloatTensor, ...], ...]]] = None,
        comp_ctx_lengths: Optional[torch.LongTensor] = None,
        batch_index: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: torch.LongTensor | None = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        del logits_to_keep
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            comp_ctx_lengths=comp_ctx_lengths,
            batch_index=batch_index,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            **kwargs,
        )

        if getattr(self.model, "target_layer_ids", None):
            hidden_states = outputs.last_hidden_state
            if num_logits_to_keep is not None:
                text_position_ids = position_ids[0] if position_ids.ndim == 3 else position_ids
                hidden_states = filter_hidden_states(hidden_states, text_position_ids, num_logits_to_keep)
        elif position_ids is None:
            hidden_states = outputs.last_hidden_state[:, -1:, :]
        else:
            text_position_ids = position_ids[0] if position_ids.ndim == 3 else position_ids
            logit_index = text_position_ids.to(torch.int32).argmax(1, keepdim=True)
            hidden_states = outputs.last_hidden_state[torch.arange(text_position_ids.shape[0]).view(-1, 1), logit_index]

        logits = self.lm_head(hidden_states).float()
        return CausalLMOutputWithPast(
            loss=None,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class QEffQwen3_5MoeModel(Qwen3_5MoeModel):
    _start = 0
    _end = 0
    _total_layers = None

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        comp_ctx_lengths: torch.LongTensor | None = None,
        batch_index: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple | Qwen3_5MoeModelOutputWithPast:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if pixel_values is not None:
            image_outputs: BaseModelOutputWithPooling = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True
            )
            image_embeds = image_outputs.pooler_output
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            comp_ctx_lengths=comp_ctx_lengths,
            batch_index=batch_index,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )

        return Qwen3_5MoeModelOutputWithPast(
            **outputs,
            rope_deltas=self.rope_deltas,
        )


class QEffQwen3_5MoeVisionModel(Qwen3_5MoeVisionModel):
    def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        merge_size = self.spatial_merge_size
        bs, num_frames, height, width = grid_thw.shape
        inv_freq = self.rotary_pos_emb.inv_freq.to(device=grid_thw.device)
        device = inv_freq.device

        merged_h, merged_w = height // merge_size, width // merge_size

        block_rows = torch.arange(merged_h, device=device)
        block_cols = torch.arange(merged_w, device=device)
        intra_row = torch.arange(merge_size, device=device)
        intra_col = torch.arange(merge_size, device=device)

        row_idx = block_rows[:, None, None, None] * merge_size + intra_row[None, None, :, None]
        col_idx = block_cols[None, :, None, None] * merge_size + intra_col[None, None, None, :]

        row_idx = row_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
        col_idx = col_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)

        coords = torch.stack((row_idx, col_idx), dim=-1)

        coords = coords.repeat(bs * num_frames, 1)
        embeddings = coords.to(dtype=inv_freq.dtype).unsqueeze(-1) * inv_freq.view(1, 1, -1)
        embeddings = embeddings.flatten(1)
        return embeddings

    def fast_pos_embed_interpolate(self, grid_thw):
        bs, t, h, w = grid_thw.shape
        device = self.pos_embed.weight.device
        h_den = torch.clamp(torch.scalar_tensor(h - 1, device=device, dtype=torch.float32), min=1.0)
        w_den = torch.clamp(torch.scalar_tensor(w - 1, device=device, dtype=torch.float32), min=1.0)
        h_idxs = torch.arange(h, device=device, dtype=torch.float32) * ((self.num_grid_per_side - 1) / h_den)
        w_idxs = torch.arange(w, device=device, dtype=torch.float32) * ((self.num_grid_per_side - 1) / w_den)

        h_idxs_floor = h_idxs.int()
        w_idxs_floor = w_idxs.int()

        max_idx_h = torch.full_like(h_idxs_floor, self.num_grid_per_side - 1)
        max_idx_w = torch.full_like(w_idxs_floor, self.num_grid_per_side - 1)
        h_idxs_ceil = torch.minimum(h_idxs_floor + 1, max_idx_h)
        w_idxs_ceil = torch.minimum(w_idxs_floor + 1, max_idx_w)

        dh = h_idxs - h_idxs_floor
        dw = w_idxs - w_idxs_floor

        base_h = h_idxs_floor * self.num_grid_per_side
        base_h_ceil = h_idxs_ceil * self.num_grid_per_side

        indices = [
            (base_h[None].T + w_idxs_floor[None]).flatten(),
            (base_h[None].T + w_idxs_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
        ]

        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]

        idx_tensor = torch.stack(indices, dim=0).to(dtype=torch.long, device=self.pos_embed.weight.device)  # [4, h*w]

        weight_tensor = torch.stack(weights, dim=0).to(
            dtype=self.pos_embed.weight.dtype, device=self.pos_embed.weight.device
        )
        pos_embeds = self.pos_embed(idx_tensor) * weight_tensor[:, :, None]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

        merge_size = self.config.spatial_merge_size
        pos_embed = patch_pos_embeds
        pos_embed = pos_embed.repeat(t, 1)

        pos_embed = (
            pos_embed.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(0, 4)
        )
        patch_pos_embeds = pos_embed
        x_expanded = patch_pos_embeds.unsqueeze(0)
        x_expanded = x_expanded.expand(bs, -1, -1)
        patch_pos_embeds = x_expanded.reshape(-1, patch_pos_embeds.size(1))
        return patch_pos_embeds

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        grid_thw = grid_thw.to(device=hidden_states.device)
        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
        hidden_states = hidden_states + pos_embeds

        rotary_pos_emb = self.rot_pos_emb(grid_thw)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())
        bs, t, h, w = grid_thw.shape

        cu_seqlens = torch.arange(bs * t + 1, dtype=torch.int32, device=hidden_states.device) * (h * w)

        if bs == 1 and grid_thw.shape[1] == 1:
            attention_mask = torch.zeros((), device=hidden_states.device, dtype=hidden_states.dtype)
        else:
            seq_len = hidden_states.shape[0]
            rows = torch.arange(seq_len, device=hidden_states.device).view(1, -1)
            cols = torch.arange(seq_len, device=hidden_states.device).view(-1, 1)
            start = cu_seqlens[:-1].view(-1, 1, 1)
            end = cu_seqlens[1:].view(-1, 1, 1)
            row_mask = (rows >= start) & (rows < end)
            col_mask = (cols >= start) & (cols < end)
            attention_mask = ~(row_mask & col_mask).any(dim=0).unsqueeze(0)
            attention_mask = torch.where(
                attention_mask,
                torch.full((), MIN_MASKED_ATTENTION_VALUE, device=hidden_states.device, dtype=hidden_states.dtype),
                torch.zeros((), device=hidden_states.device, dtype=hidden_states.dtype),
            )

        for blk in self.blocks:
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
            )
        hidden_states = self.merger(hidden_states)
        return hidden_states


class QEffQwen3_5MoeVisionAttention(Qwen3_5MoeVisionAttention):
    num_query_blocks = 44
    num_key_value_blocks = 4
    head_block_size = 4  # 16 heads / 4 = 4 head-groups of 4 heads each

    def __init__(self, dim: int, num_heads: int = 16) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        if position_embeddings is None:
            logger.warning(
                "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
                "through `rotary_pos_emb` (2D tensor of RoPE theta values), to using externally computed "
                "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.54 `rotary_pos_emb` will be "
                "removed and `position_embeddings` will be mandatory."
            )
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        else:
            cos, sin = position_embeddings
        cos = cos.to(device=q.device)
        sin = sin.to(device=q.device)
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

        if attention_mask is None:
            seq_len = q.shape[0]
            rows = torch.arange(seq_len, device=q.device).view(1, -1)
            cols = torch.arange(seq_len, device=q.device).view(-1, 1)
            start = cu_seqlens[:-1].view(-1, 1, 1)
            end = cu_seqlens[1:].view(-1, 1, 1)
            row_mask = (rows >= start) & (rows < end)
            col_mask = (cols >= start) & (cols < end)
            attention_mask = ~(row_mask & col_mask).any(dim=0).unsqueeze(0)
            attention_mask = torch.where(
                attention_mask,
                torch.full((), MIN_MASKED_ATTENTION_VALUE, device=q.device, dtype=q.dtype),
                torch.zeros((), device=q.device, dtype=q.dtype),
            )

        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        sequence_length = q.shape[-2]
        # Tiny inputs must not create empty query or key/value blocks.
        num_query_blocks = min(self.num_query_blocks, sequence_length)
        num_key_value_blocks = min(self.num_key_value_blocks, sequence_length)
        query_block_starts = [(-(-i * sequence_length) // num_query_blocks) for i in range(num_query_blocks)]
        key_value_block_starts = [
            (-(-i * sequence_length) // num_key_value_blocks) for i in range(num_key_value_blocks)
        ]

        # Head blocking: slice q/k/v along the heads dimension into groups of
        # head_block_size and run the existing query/kv-block loop per group.
        # When head_block_size is None, num_head_blocks == 1 and this is
        # identical to running the loop once over all heads (original behavior).
        num_heads_total = q.shape[0]
        head_block_size = self.head_block_size or num_heads_total
        num_head_blocks = -(-num_heads_total // head_block_size)  # ceil division

        head_block_outputs = []
        for head_block_index in range(num_head_blocks):
            h_start = head_block_index * head_block_size
            h_end = min(h_start + head_block_size, num_heads_total)

            q_h = q[h_start:h_end]
            k_h = k[h_start:h_end]
            v_h = v[h_start:h_end]
            head_attention_mask = (
                attention_mask[..., h_start:h_end, :, :]
                if attention_mask.ndim >= 3 and attention_mask.shape[-3] == num_heads_total
                else attention_mask
            )

            output_blocks = []

            for query_block_index in range(num_query_blocks):
                query_start = query_block_starts[query_block_index]
                query_end = (
                    sequence_length
                    if query_block_index == num_query_blocks - 1
                    else query_block_starts[query_block_index + 1]
                )
                query_block = q_h[:, query_start:query_end, :]
                query_block_length = query_end - query_start

                running_max = torch.full(
                    (query_block.shape[0], query_block_length),
                    float(MIN_MASKED_ATTENTION_VALUE),
                    device=query_block.device,
                    dtype=query_block.dtype,
                )
                running_denominator = torch.zeros_like(running_max)
                running_output = torch.zeros(
                    (query_block.shape[0], query_block_length, self.head_dim),
                    device=query_block.device,
                    dtype=query_block.dtype,
                )

                # Stream key/value blocks through an online Softmax so the complete
                # [query_block, sequence_length] score tensor is never materialized.
                for key_value_block_index in range(num_key_value_blocks):
                    key_value_start = key_value_block_starts[key_value_block_index]
                    key_value_end = (
                        sequence_length
                        if key_value_block_index == num_key_value_blocks - 1
                        else key_value_block_starts[key_value_block_index + 1]
                    )
                    key_block = k_h[:, key_value_start:key_value_end, :]
                    value_block = v_h[:, key_value_start:key_value_end, :]
                    attention_scores = torch.matmul(query_block, key_block.transpose(1, 2)) / math.sqrt(self.head_dim)
                    if attention_mask.ndim > 0:
                        attention_scores = (
                            attention_scores
                            + head_attention_mask[..., query_start:query_end, key_value_start:key_value_end]
                        )
                    else:
                        attention_scores = attention_scores + attention_mask

                    block_maximum = attention_scores.max(dim=-1).values
                    updated_maximum = torch.maximum(running_max, block_maximum)
                    softmax_maximum = updated_maximum
                    if attention_mask.ndim > 0:
                        # A fully masked KV block has no contribution until a visible block arrives.
                        softmax_maximum = torch.where(
                            updated_maximum == float("-inf"), torch.zeros_like(updated_maximum), updated_maximum
                        )
                    rescale = torch.exp(running_max - softmax_maximum)
                    block_exponential = torch.exp(attention_scores - softmax_maximum.unsqueeze(-1))
                    running_output = running_output * rescale.unsqueeze(-1) + torch.matmul(
                        block_exponential.to(value_block.dtype), value_block
                    )
                    running_denominator = running_denominator * rescale + block_exponential.sum(dim=-1)
                    running_max = updated_maximum

                output_blocks.append((running_output / running_denominator.unsqueeze(-1)).to(query_block.dtype))

            # Concatenate this head-group's query blocks back into one
            # [head_block_size, sequence_length, head_dim] tensor.
            head_block_outputs.append(torch.cat(output_blocks, dim=-2))

        # Restore the heads axis, including any leading mask broadcast axes,
        # before applying the legacy transpose and final view.
        attn_output = torch.cat(head_block_outputs, dim=-3).transpose(0, 1)
        attn_output = attn_output.reshape(seq_length, -1)
        attn_output = self.proj(attn_output)
        return attn_output


class QEffQwen3_5MoeEncoderWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.config = model.config

    def get_export_hash_params(self) -> dict:
        """Include the current per-layer vision blocking in encoder cache identity."""
        return {
            "qwen3_5_moe_encoder_version": 2,
            "qwen3_5_moe_vision_attention_version": 2,
            "vision_attention_blocking": [
                {
                    "head_block_size": module.head_block_size,
                    "num_query_blocks": module.num_query_blocks,
                    "num_key_value_blocks": module.num_key_value_blocks,
                }
                for module in self.modules()
                if isinstance(module, QEffQwen3_5MoeVisionAttention)
            ],
        }

    def get_submodules_for_export(self) -> Type[nn.Module]:
        if hasattr(self.model.model, "visual") and hasattr(self.model.model.visual, "blocks"):
            return {self.model.model.visual.blocks[0].__class__}
        if hasattr(self.model.model, "vision_model") and hasattr(self.model.model.vision_model, "blocks"):
            return {self.model.model.vision_model.blocks[0].__class__}
        return set()

    def forward(self, pixel_values, image_grid_thw):
        if hasattr(self.model.model, "visual"):
            image_outputs = self.model.model.visual(pixel_values, grid_thw=image_grid_thw)
            image_embeds = image_outputs[0] if isinstance(image_outputs, tuple) else image_outputs
        else:
            image_outputs: BaseModelOutputWithPooling = self.model.model.get_image_features(
                pixel_values, image_grid_thw, return_dict=True
            )
            image_embeds = image_outputs.pooler_output
            image_embeds = torch.cat(image_embeds, dim=0).to(pixel_values.device, pixel_values.dtype)
        bs = image_grid_thw.shape[0]
        # split_size = torch.floor_divide(torch.tensor(image_embeds.size(0)), bs)
        split_size = image_embeds.shape[0] // bs
        image_embeds = image_embeds.reshape(bs, split_size, image_embeds.size(1))
        return image_embeds


class QEffQwen3_5MoeDecoderWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.language_model = self.model.model.language_model
        self.config = model.config

    def get_export_hash_params(self) -> dict:
        return {"qwen3_5_moe_decoder_version": 2}

    def get_submodules_for_export(self) -> Type[nn.Module]:
        specialized_classes = {
            QEffQwen3_5MoeLinearAttentionDecoderLayer,
            QEffQwen3_5MoeFullAttentionDecoderLayer,
        }
        language_model = getattr(self, "language_model", None)
        layer_classes = {layer.__class__ for layer in getattr(language_model, "layers", ())}
        specialized_layers = layer_classes & specialized_classes
        return specialized_layers or {QEffQwen3_5MoeDecoderLayer}

    def _get_attention_blocking_config(self) -> Optional[AttentionBlockingConfig]:
        for layer in getattr(self.language_model, "layers", ()):
            for attention in (getattr(layer, "self_attn", None), getattr(layer, "linear_attn", None)):
                blocking_config = getattr(attention, "attn_blocking_config", None)
                if blocking_config is not None:
                    return blocking_config
        return None

    def _uses_gdn_full_state_update(self) -> bool:
        return any(
            bool(getattr(getattr(layer, "linear_attn", None), "gdn_full_state_update", False))
            for layer in getattr(self.language_model, "layers", ())
        )

    def get_onnx_past_key_value_names(self, layer_idx: int, layer_state=None) -> List[str]:
        if layer_idx >= self.config.text_config.num_hidden_layers and hasattr(self.language_model, "dflash_context_kv"):
            return [f"past_key.{layer_idx}", f"past_value.{layer_idx}"]
        if self.config.text_config.layer_types[layer_idx] == "full_attention":
            return [f"past_key.{layer_idx}", f"past_value.{layer_idx}"]
        return [f"conv_state.{layer_idx}", f"recurrent_state.{layer_idx}"]

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        vision_embeds=None,
        position_ids=None,
        image_idx=None,
        past_key_values=None,
        batch_index: Optional[torch.LongTensor] = None,
        comp_ctx_lengths: Optional[List[int]] = None,
        cache_commit: torch.Tensor | None = None,
        num_logits_to_keep: torch.LongTensor | None = None,
    ):
        if getattr(self.language_model, "target_layer_ids", None) and is_layerwise_active():
            raise ValueError("Qwen3.5-MoE DFlash requires the full target model; layerwise execution is unsupported.")
        # Continuous batching also supplies batch_index for prefill. Folded
        # attention is decode-only, so do not infer it from batch_index alone.
        seq_len = input_ids.shape[1] if input_ids is not None else position_ids.shape[-1]
        blocking_config = self._get_attention_blocking_config()
        batch_fold_cb = (
            batch_index is not None
            and seq_len == 1
            and blocking_config is not None
            and bool(blocking_config.batch_fold)
        )
        full_batch_state_update_cb = batch_index is not None and self._uses_gdn_full_state_update()
        physical_batch_cb = batch_fold_cb or full_batch_state_update_cb
        gdn_num_head_blocks = get_gdn_num_head_blocks(blocking_config, batch_fold_cb)
        layerwise = is_layerwise_active()
        first_layer_window = not layerwise or QEffQwen3_5MoeTextModel._start == 0

        if physical_batch_cb:
            # Full-batch retained-state updates expect physical cache-slot order.
            if first_layer_window:
                if input_ids is not None:
                    input_ids = _batch_index_scatter(input_ids, batch_index)
                elif inputs_embeds is not None:
                    inputs_embeds = _batch_index_scatter(inputs_embeds, batch_index)
            if position_ids is not None:
                position_ids = _batch_index_scatter(position_ids, batch_index, batch_dim=1)
            cache_batch_index = None
        else:
            cache_batch_index = batch_index

        if inputs_embeds is None:
            inputs_embeds = self.model.model.get_input_embeddings()(input_ids)

        if not is_layerwise_active():
            # Default (non-layerwise) path: image merge + full decoder + lm_head in
            # a single forward, identical to the pre-layerwise behavior/output contract.
            _, _, channel_size = inputs_embeds.shape
            selected = input_ids == self.model.config.image_token_id
            indices1 = selected.to(torch.int64).cumsum(1) - 1
            indices1 = torch.where(indices1 != -1, indices1 + image_idx, indices1)
            indices0 = torch.arange(selected.unsqueeze(0).shape[0]).view(-1, 1)
            image_features_expanded = vision_embeds.reshape(-1, channel_size).unsqueeze(0)[indices0, indices1]
            image_input_embeds = torch.where(selected.unsqueeze(-1), image_features_expanded, inputs_embeds)
            inputs_embeds = image_input_embeds
            context_kv = getattr(self.language_model, "dflash_context_kv", None)
            if context_kv is not None:
                # Draft layers use ordinary attention KV, not target recurrent states.
                num_target_layers = self.config.text_config.num_hidden_layers
                draft_cache = QEffDynamicCache.from_legacy_cache(past_key_values[num_target_layers:])
                past_key_values = past_key_values[:num_target_layers]

            outputs = self.language_model(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                past_key_values=past_key_values,
                comp_ctx_lengths=comp_ctx_lengths,
                batch_index=cache_batch_index,
                batch_fold=batch_fold_cb,
                gdn_num_head_blocks=gdn_num_head_blocks,
                use_cache=True,
                cache_commit=cache_commit,
            )
            if getattr(self.language_model, "target_layer_ids", None):
                hidden_states = outputs.last_hidden_state
                if num_logits_to_keep is not None:
                    hidden_states = filter_hidden_states(hidden_states, position_ids[0], num_logits_to_keep)
                logits = self.model.lm_head(hidden_states).float()
                image_idx = torch.where(selected.any(), (indices1.max() + 1).unsqueeze(0).unsqueeze(0), image_idx)
                qaic_config = getattr(self, "qaic_config", None) or {}
                predictions = (
                    logits
                    if qaic_config.get("speculative_model_type") == "target"
                    else logits.argmax(dim=-1).to(torch.int32)
                )
                if context_kv is not None:
                    # Draft RoPE uses token positions, not the target's spatial MRoPE.
                    context_kv(outputs.hidden_states, position_ids[0], draft_cache, cache_batch_index)
                    return (
                        predictions,
                        vision_embeds,
                        image_idx,
                        outputs.past_key_values + draft_cache.to_legacy_cache(),
                    )
                return (
                    predictions,
                    vision_embeds,
                    image_idx,
                    outputs.hidden_states,
                    outputs.past_key_values,
                )
            logit_index = position_ids[0].argmax(1, keepdim=True)
            hidden_states = outputs.last_hidden_state[torch.arange(position_ids[0].shape[0]).view(-1, 1), logit_index]
            if physical_batch_cb:
                hidden_states = _batch_index_gather(hidden_states, batch_index)
            logits = self.model.lm_head(hidden_states).float()
            image_idx = torch.where(selected.any(), (indices1.max() + 1).unsqueeze(0).unsqueeze(0), image_idx)
            return logits, vision_embeds.clone(), image_idx, outputs.past_key_values[: len(past_key_values)]

        if QEffQwen3_5MoeTextModel._start == 0:
            B, S, _ = inputs_embeds.shape
            if input_ids is None:
                input_ids = torch.zeros((B, S), dtype=torch.int64, device=inputs_embeds.device)
            _, _, channel_size = inputs_embeds.shape
            selected = input_ids == self.model.config.image_token_id
            indices1 = selected.to(torch.int64).cumsum(1) - 1
            indices1 = torch.where(indices1 != -1, indices1 + image_idx, indices1)
            indices0 = torch.arange(selected.unsqueeze(0).shape[0]).view(-1, 1)
            image_features_expanded = vision_embeds.reshape(-1, channel_size).unsqueeze(0)[indices0, indices1]
            image_input_embeds = torch.where(selected.unsqueeze(-1), image_features_expanded, inputs_embeds)
            inputs_embeds = image_input_embeds
            outputs = self.language_model(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                past_key_values=past_key_values,
                comp_ctx_lengths=comp_ctx_lengths,
                batch_index=cache_batch_index,
                batch_fold=batch_fold_cb,
                gdn_num_head_blocks=gdn_num_head_blocks,
                use_cache=True,
            )
            logit_index = position_ids[0].to(torch.int32).argmax(1, keepdim=True)
            if outputs.last_hidden_state.shape[1] > 1:
                hidden_states = outputs.last_hidden_state
            else:
                hidden_states = outputs.last_hidden_state[:, -1:, :]
            logits = hidden_states
            image_idx = torch.where(selected.any(), (indices1.max() + 1).unsqueeze(0).unsqueeze(0), image_idx)
            return logits, vision_embeds.clone(), image_idx, outputs.past_key_values

        elif QEffQwen3_5MoeTextModel._end == QEffQwen3_5MoeTextModel._total_layers:
            outputs = self.language_model(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                past_key_values=past_key_values,
                comp_ctx_lengths=comp_ctx_lengths,
                batch_index=cache_batch_index,
                batch_fold=batch_fold_cb,
                gdn_num_head_blocks=gdn_num_head_blocks,
                use_cache=True,
            )
            logit_index = position_ids[0].to(torch.int32).argmax(1, keepdim=True)
            hidden_states = outputs.last_hidden_state[torch.arange(position_ids[0].shape[0]).view(-1, 1), logit_index]
            if physical_batch_cb:
                hidden_states = _batch_index_gather(hidden_states, batch_index)
            logits = self.model.lm_head(hidden_states).float()
            return logits, outputs.past_key_values

        else:
            outputs = self.language_model(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                past_key_values=past_key_values,
                comp_ctx_lengths=comp_ctx_lengths,
                batch_index=cache_batch_index,
                batch_fold=batch_fold_cb,
                gdn_num_head_blocks=gdn_num_head_blocks,
                use_cache=True,
            )
            logit_index = position_ids[0].to(torch.int32).argmax(1, keepdim=True)
            if outputs.last_hidden_state.shape[1] > 1:
                hidden_states = outputs.last_hidden_state
            else:
                hidden_states = outputs.last_hidden_state[:, -1:, :]
            logits = hidden_states.float()
            return logits, outputs.past_key_values


class QEffQwen3_5MoeForConditionalGeneration(Qwen3_5MoeForConditionalGeneration):
    def get_qeff_vision_encoder(self):
        return QEffQwen3_5MoeEncoderWrapper(self)

    def get_qeff_language_decoder(self):
        return QEffQwen3_5MoeDecoderWrapper(self)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        comp_ctx_lengths: torch.LongTensor | None = None,
        batch_index: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ) -> tuple | Qwen3_5MoeCausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.

        Example:

        ```python
        >>> from transformers import AutoProcessor, Qwen3_5MoeForConditionalGeneration

        >>> model = Qwen3_5MoeForConditionalGeneration.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
        >>> processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")

        >>> messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg",
                    },
                    {"type": "text", "text": "Describe the image."},
                ],
            }
        ]

        >>> inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        >>> # Generate
        >>> generated_ids = model.generate(**inputs, max_new_tokens=1024)
        >>> generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        >>> output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        >>> print(output_text)
        ```
        """

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            comp_ctx_lengths=comp_ctx_lengths,
            batch_index=batch_index,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            mm_token_type_ids=mm_token_type_ids,
            **kwargs,
        )

        hidden_states = outputs[0]

        logit_index = position_ids[0].to(torch.int32).argmax(1, keepdim=True)
        hidden_states = outputs.last_hidden_state[torch.arange(position_ids[0].shape[0]).view(-1, 1), logit_index]
        logits = self.lm_head(hidden_states).float()

        return logits, outputs.past_key_values[: len(past_key_values)]

    def get_gdn_full_state_update_kwargs(
        self,
        qaic_config: dict | None = None,
        *,
        prefill_only: bool,
        prefill_seq_len: int | None = None,
        batch_size: int = 1,
        full_batch_size: int = 1,
        kv_cache_batch_size: int = 1,
    ) -> dict:
        if not (qaic_config and qaic_config.get("gdn_full_state_update") is True):
            return {}
        full_batch_size = batch_size if full_batch_size is None else full_batch_size
        kv_cache_batch_size = full_batch_size if kv_cache_batch_size is None else kv_cache_batch_size
        singleton_graph = batch_size == full_batch_size == kv_cache_batch_size == 1
        full_batch_decode = (
            prefill_only is False
            and prefill_seq_len == 1
            and full_batch_size > 0
            and full_batch_size == kv_cache_batch_size
        )
        if (
            batch_size < 1
            or (prefill_only is not True and prefill_only is not False)
            or not (singleton_graph or full_batch_decode)
        ):
            raise ValueError(
                "qaic_config['gdn_full_state_update'] requires qwen3_5_moe singleton prefill/decode or a "
                "decode-only graph with prefill_seq_len=1 and full_batch_size=kv_cache_batch_size"
            )
        return {"gdn_full_state_update": True}

    def get_specializations(
        self,
        batch_size: int,
        prefill_seq_len: int,
        ctx_len: int,
        height: int | List[int] = None,
        width: int | List[int] = None,
        img_size=None,
        time: int = 1,
        num_frames: int | List[int] = 1,
        kv_offload: bool = False,
        continuous_batching: bool = False,
        kv_cache_batch_size: Optional[int] = None,
        full_batch_size: Optional[int] = None,
        vision_batch_size: Optional[int] = None,
        **compiler_options,
    ):
        comp_ctx_lengths_prefill = compiler_options.pop("comp_ctx_lengths_prefill", None)
        comp_ctx_lengths_decode = compiler_options.pop("comp_ctx_lengths_decode", None)
        # Preserve the legacy shape when callers do not request a separate vision batch.
        vision_batch_size = batch_size if vision_batch_size is None else vision_batch_size

        language_model = getattr(getattr(self, "model", None), "language_model", None)
        layers = getattr(language_model, "layers", ())
        if getattr(language_model, "target_layer_ids", None):
            # Hybrid verification and replay retain the language model's chunk width.
            compiler_options.pop("dflash_block_size", None)
        blocking_config = None
        for layer in layers:
            attention = getattr(layer, "self_attn", None)
            blocking_config = getattr(attention, "attn_blocking_config", None)
            if blocking_config is not None:
                break
        if (
            continuous_batching
            and blocking_config is not None
            and blocking_config.batch_fold
            and batch_size != full_batch_size
        ):
            raise ValueError("Batch-folded continuous batching requires batch_size == full_batch_size.")

        if height is None or width is None:
            height = constants.QWEN3_VL_HEIGHT
            width = constants.QWEN3_VL_WIDTH
            logger.warning(
                f"Setting height and width to be {height} and {width} respectively, as it was neither passed nor found in vision_config"
            )

        height = [height] if isinstance(height, int) else height
        width = [width] if isinstance(width, int) else width
        num_frames = [num_frames] * len(height) if isinstance(num_frames, int) else num_frames

        prefill_seq_len = prefill_seq_len if prefill_seq_len else 128
        if getattr(language_model, "target_layer_ids", None):
            chunk_size = getattr(language_model, "dflash_chunk_size", QWEN3_5_MOE_DFLASH_CHUNK_SIZE)
            if prefill_seq_len < chunk_size or prefill_seq_len % chunk_size:
                raise ValueError(
                    f"Qwen3.5-MoE DFlash requires prefill_seq_len to be a positive multiple of {chunk_size}."
                )
        ctx_len = ctx_len if ctx_len else constants.INTERN_CTX_LEN
        kv_cache_batch_size = kv_cache_batch_size or full_batch_size or batch_size
        channel = 3
        patch_size = self.config.vision_config.patch_size
        temporal_patch_size = getattr(self.config.vision_config, "temporal_patch_size", 1)

        image_factor = constants.IMAGE_FACTOR_QWEN_3
        image_min_token_num = constants.IMAGE_MIN_TOKEN_NUM
        image_max_token_num = constants.IMAGE_MAX_TOKEN_NUM
        min_pixels = image_min_token_num * image_factor**2
        max_pixels = image_max_token_num * image_factor**2
        mm_processor_kwargs = compiler_options.pop("mm_processor_kwargs", None)
        if mm_processor_kwargs:
            min_pixels = mm_processor_kwargs.get("min_pixels", min_pixels)
            max_pixels = mm_processor_kwargs.get("max_pixels", max_pixels)

        vision = []
        max_vision_size = 0
        user_vision_size = compiler_options.pop("vision_size", None)
        if user_vision_size:
            assert user_vision_size < ctx_len, "vision_size must be less than ctx_len"
            max_vision_size = user_vision_size

        for h, w, f in zip(height, width, num_frames):
            resized_height, resized_width = smart_resize(
                height=h, width=w, factor=image_factor, min_pixels=min_pixels, max_pixels=max_pixels
            )
            grid_h, grid_w = resized_height // patch_size, resized_width // patch_size
            grid_height = grid_h * grid_w
            grid_width = patch_size * patch_size * temporal_patch_size * channel
            vision_size = (grid_height // 4) * time
            grid_height = grid_height * time * vision_batch_size

            if not user_vision_size:
                max_vision_size = max(max_vision_size, vision_size * f)
                assert max_vision_size < ctx_len, (
                    f"Computed vision_size of {vision_size * f} tokens "
                    f"(vision_size={vision_size}, num_frames={f}) for image resolution "
                    f"(width={w}, height={h}) must be less than ctx_len. Please adjust the image "
                    "resolution."
                )
            else:
                if vision_size * f > user_vision_size:
                    logger.warning_once(
                        f"Computed vision_size of {vision_size * f} tokens "
                        f"(vision_size={vision_size}, num_frames={f}) for image resolution "
                        f"(width={w}, height={h}) exceeds the provided "
                        f"vision_size={user_vision_size}. "
                        f"Vision embedding needs to be chunked during prefill."
                    )

            vision.append(
                {
                    "vision_batch_size": vision_batch_size,
                    "vision_size": vision_size,
                    "grid_height": grid_height,
                    "grid_width": grid_width,
                    "time": time,
                    "grid_h": grid_h,
                    "grid_w": grid_w,
                }
            )

        def _build_lang_spec(seq_len_val, comp_ctx_len=None, is_decode=False):
            is_decode = is_decode and bool(getattr(language_model, "target_layer_ids", None))
            spec = {
                "batch_size": full_batch_size
                if (continuous_batching and (seq_len_val == 1 or is_decode))
                else (1 if continuous_batching else batch_size),
                "seq_len": seq_len_val,
                "ctx_len": ctx_len,
            }
            if kv_offload:
                spec["vision_size"] = max_vision_size
                spec["vision_batch_size"] = vision_batch_size
            if comp_ctx_len is not None:
                spec["comp_ctx_lengths"] = comp_ctx_len
            if continuous_batching:
                spec["full_batch_size"] = kv_cache_batch_size
            else:
                spec["batch_size"] = kv_cache_batch_size
            if full_batch_size and seq_len_val != 1 and not is_decode:
                spec["full_batch_exec_size"] = full_batch_size
            return spec

        decode_seq_len = 2 * chunk_size if getattr(language_model, "target_layer_ids", None) else 1
        if getattr(language_model, "target_layer_ids", None) and prefill_seq_len < decode_seq_len:
            raise ValueError("Qwen3.5 DFlash requires prefill_seq_len >= 2 * block_size.")
        lang = []
        if comp_ctx_lengths_prefill is not None or comp_ctx_lengths_decode is not None:
            for comp_ctx in comp_ctx_lengths_prefill or []:
                prefill_spec = _build_lang_spec(prefill_seq_len, comp_ctx_len=comp_ctx)
                if getattr(language_model, "target_layer_ids", None):
                    prefill_spec["num_logits_to_keep"] = 1
                lang.append(prefill_spec)
            for comp_ctx in comp_ctx_lengths_decode or []:
                decode_spec = _build_lang_spec(decode_seq_len, comp_ctx_len=comp_ctx, is_decode=True)
                if getattr(language_model, "target_layer_ids", None):
                    decode_spec["num_logits_to_keep"] = chunk_size
                lang.append(decode_spec)
        else:
            prefill_spec = _build_lang_spec(prefill_seq_len)
            decode_spec = _build_lang_spec(decode_seq_len, is_decode=True)
            if getattr(language_model, "target_layer_ids", None):
                prefill_spec["num_logits_to_keep"] = 1
                decode_spec["num_logits_to_keep"] = chunk_size
            lang = [prefill_spec, decode_spec]

        if kv_offload:
            return {"vision": vision, "lang": lang}, compiler_options

        for spec in lang:
            spec.pop("vision_size", None)
            spec.pop("vision_batch_size", None)
        return lang, compiler_options

    def get_onnx_dynamic_axes(
        self,
        comp_ctx_lengths: Optional[List[int]] = None,
        kv_offload: bool = False,
        continuous_batching: bool = False,
        batch_fold: bool = False,
        gdn_full_state_update: bool = False,
    ):
        num_layers = self.config.text_config.num_hidden_layers
        batch_axis_name = "full_batch_size" if continuous_batching else "batch_size"
        physical_batch_update = continuous_batching and (batch_fold or gdn_full_state_update)
        input_batch_axis = "full_batch_size" if physical_batch_update else "batch_size"
        linear_state_batch_axis = input_batch_axis if gdn_full_state_update else batch_axis_name

        vision_dynamic_axes = {
            "pixel_values": {0: "grid_height", 1: "grid_width"},
            "image_grid_thw": {0: "vision_batch_size", 1: "time", 2: "grid_h", 3: "grid_w"},
        }

        lang_dynamic_axes = {
            "input_ids": {0: input_batch_axis, 1: "seq_len"},
            "position_ids": {1: input_batch_axis, 2: "seq_len"},
            "vision_embeds": {0: "vision_batch_size", 1: "vision_size"},
        }

        language_model = getattr(getattr(self, "model", None), "language_model", None)
        if getattr(language_model, "target_layer_ids", None) and not hasattr(language_model, "dflash_context_kv"):
            lang_dynamic_axes["hidden_states"] = {0: input_batch_axis, 1: "seq_len"}

        for i in range(num_layers):
            if self.config.text_config.layer_types[i] == "full_attention":
                lang_dynamic_axes[f"past_key.{i}"] = {0: batch_axis_name, 2: "ctx_len"}
                lang_dynamic_axes[f"past_value.{i}"] = {0: batch_axis_name, 2: "ctx_len"}
            else:
                lang_dynamic_axes[f"conv_state.{i}"] = {0: linear_state_batch_axis}
                lang_dynamic_axes[f"recurrent_state.{i}"] = {0: linear_state_batch_axis}
        context_kv = getattr(language_model, "dflash_context_kv", None)
        if context_kv is not None:
            for i in range(num_layers, num_layers + context_kv.config.num_hidden_layers):
                lang_dynamic_axes[f"past_key.{i}"] = {0: batch_axis_name, 2: "ctx_len"}
                lang_dynamic_axes[f"past_value.{i}"] = {0: batch_axis_name, 2: "ctx_len"}

        if continuous_batching:
            lang_dynamic_axes["batch_index"] = {0: input_batch_axis}

        if comp_ctx_lengths is not None:
            lang_dynamic_axes["comp_ctx_lengths"] = {0: "comp_ctx_lengths"}

        dynamic_axes = {}

        if kv_offload:
            dynamic_axes["vision"] = vision_dynamic_axes
            dynamic_axes["lang"] = lang_dynamic_axes
        else:
            lang_dynamic_axes.pop("vision_embeds")
            dynamic_axes = lang_dynamic_axes

        return dynamic_axes

    def get_dummy_inputs(
        self,
        comp_ctx_lengths: Optional[List[int]] = None,
        kv_offload: bool = False,
        continuous_batching: bool = False,
        **kwargs,
    ):
        inputs_shapes = {}
        vision_specialization = kwargs.pop("vision_specialization", None)
        language_specialization = kwargs.pop("language_specialization", None)
        runner_artifacts = kwargs.pop("_runner_artifacts", False)
        dummy_seq_len = int(kwargs.get("prefill_seq_len", 32))
        is_dflash = bool(getattr(self.model.language_model, "target_layer_ids", None))
        if is_dflash:
            if not kv_offload:
                raise ValueError("Qwen3.5-MoE DFlash requires kv_offload=True.")
            if dummy_seq_len < 2:
                raise ValueError("Qwen3.5-MoE DFlash requires prefill_seq_len >= 2 for the exported gated-delta graph.")
            chunk_size = getattr(self.model.language_model, "dflash_chunk_size", QWEN3_5_MOE_DFLASH_CHUNK_SIZE)
            # Export uses a small dummy to preserve the scripted loop's dynamic
            # trip count. Replay inputs instead match the compiled invocation.
            dummy_seq_len = (
                int(language_specialization.get("seq_len", dummy_seq_len))
                if runner_artifacts and language_specialization is not None
                else 2 * chunk_size
            )
        bs = kwargs.get("batch_size", constants.ONNX_EXPORT_EXAMPLE_BATCH_SIZE)
        if runner_artifacts and language_specialization is not None:
            bs = int(language_specialization.get("batch_size", bs))
        elif kwargs.get("weight_free", False):
            bs = max(2, bs)
        elif bs > 1:
            bs = 2
        fbs = constants.ONNX_EXPORT_EXAMPLE_FBS
        batch_fold = kwargs.pop("batch_fold", False)
        gdn_full_state_update = kwargs.pop("gdn_full_state_update", False)
        if continuous_batching and (batch_fold or gdn_full_state_update):
            bs = fbs
        inputs_shapes["input_ids"] = (bs, dummy_seq_len)

        inputs_shapes["position_ids"] = (
            4,
            bs,
            dummy_seq_len,
        )
        # The vision export must use an example compatible with the selected
        # compile specialization.  The symbols below are produced by
        # get_specializations() from the configured image geometry.  Keep the
        # legacy example shapes for direct export callers that do not provide
        # a specialization.
        if vision_specialization is None:
            vision_batch_size = bs
            grid_height, grid_width = 11008 * bs, 1536
            time, grid_h, grid_w = 1, 86, 128
            vision_size = 2752
        else:
            required_symbols = {
                "vision_batch_size",
                "grid_height",
                "grid_width",
                "time",
                "grid_h",
                "grid_w",
                "vision_size",
            }
            missing_symbols = required_symbols - vision_specialization.keys()
            if missing_symbols:
                raise ValueError(
                    f"Qwen3.5-MoE vision specialization is missing required symbols: {sorted(missing_symbols)}"
                )
            vision_batch_size = int(vision_specialization["vision_batch_size"])
            grid_height = int(vision_specialization["grid_height"])
            grid_width = int(vision_specialization["grid_width"])
            time = int(vision_specialization["time"])
            grid_h = int(vision_specialization["grid_h"])
            grid_w = int(vision_specialization["grid_w"])
            vision_size = int(vision_specialization["vision_size"])

        inputs_shapes["pixel_values"] = (grid_height, grid_width)
        inputs_shapes["image_grid_thw"] = (vision_batch_size, time, grid_h, grid_w)
        language_vision_batch_size = int(
            language_specialization.get("vision_batch_size", vision_batch_size)
            if language_specialization is not None
            else vision_batch_size
        )
        language_vision_size = int(
            language_specialization.get("vision_size", vision_size)
            if language_specialization is not None
            else vision_size
        )
        inputs_shapes["vision_embeds"] = (
            language_vision_batch_size,
            language_vision_size,
            self.model.config.text_config.hidden_size,
        )
        inputs_shapes["image_idx"] = (1, 1)

        vision_inputs = {}
        lang_inputs = {}
        # Float inputs follow the model dtype so float16 export traces cleanly.
        float_dtype = getattr(self.model.config, "torch_dtype", torch.float32)
        vision_inputs["pixel_values"] = torch.zeros((inputs_shapes["pixel_values"]), dtype=float_dtype)
        vision_inputs["image_grid_thw"] = torch.zeros((inputs_shapes["image_grid_thw"]), dtype=torch.int64)
        lang_inputs["input_ids"] = torch.zeros((inputs_shapes["input_ids"]), dtype=torch.int64)
        lang_inputs["vision_embeds"] = torch.zeros((inputs_shapes["vision_embeds"]), dtype=float_dtype)
        lang_inputs["position_ids"] = (
            (torch.arange(dummy_seq_len, dtype=torch.int64).view(1, dummy_seq_len).repeat(bs, 1))
            .unsqueeze(0)
            .repeat(4, 1, 1)
        )
        lang_inputs["image_idx"] = torch.zeros((inputs_shapes["image_idx"]), dtype=torch.int64)
        if is_dflash:
            lang_inputs["cache_commit"] = torch.ones(1, dtype=torch.int64)

        cache_seq_len = int(kwargs.get("ctx_len") or dummy_seq_len)
        kv_cache_shape = get_padding_shape_from_config(
            config=self.model.config.text_config,
            batch_size=fbs if continuous_batching else bs,
            seq_len=cache_seq_len,
        )

        linear_batch_size = bs if gdn_full_state_update else (fbs if continuous_batching else bs)

        lang_inputs["past_key_values"] = [[] for _ in range(self.model.config.text_config.num_hidden_layers)]
        # Default path exports all layers; layerwise exports only the active window's layer.
        if is_layerwise_active():
            window_layers = [QEffQwen3_5MoeTextModel._start]
        else:
            window_layers = range(self.model.config.text_config.num_hidden_layers)
        # KV/state dummy dtype follows the model dtype so the export trace works
        # for float16 as well as float32 (matches the qwen3_vl_moe export path).
        kv_dtype = getattr(self.model.config, "torch_dtype", torch.float32)
        for i in window_layers:
            if self.model.config.text_config.layer_types[i] == "full_attention":
                for kv in ["key", "value"]:
                    lang_inputs["past_key_values"][i].append(torch.zeros(kv_cache_shape, dtype=kv_dtype))
            else:
                layer = self.model.language_model.layers[i].linear_attn
                conv_shape = (linear_batch_size, layer.conv_kernel_size, layer.conv_dim)
                recurrent_shape = (linear_batch_size, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim)
                lang_inputs["past_key_values"][i].append(torch.zeros(conv_shape, dtype=kv_dtype))
                lang_inputs["past_key_values"][i].append(torch.zeros(recurrent_shape, dtype=kv_dtype))
        context_kv = getattr(self.model.language_model, "dflash_context_kv", None)
        if context_kv is not None:
            draft_shape = get_padding_shape_from_config(context_kv.config, linear_batch_size, cache_seq_len)
            lang_inputs["past_key_values"].extend(
                [torch.zeros(draft_shape, dtype=kv_dtype), torch.zeros(draft_shape, dtype=kv_dtype)]
                for _ in context_kv.layers
            )

        if continuous_batching:
            lang_inputs["batch_index"] = torch.arange(bs).view(bs, 1)

        if comp_ctx_lengths is not None:
            # CCL inputs are zero buffers whose length is the selected CCL
            # specialization, not a fixed/random export-only shape.
            ccl_length = (
                language_specialization.get("comp_ctx_lengths") if language_specialization is not None else None
            )
            if ccl_length is None:
                ccl_length = comp_ctx_lengths[0]
            lang_inputs["comp_ctx_lengths"] = torch.zeros(int(ccl_length), dtype=torch.int64)

        inputs = {}
        if kv_offload:
            inputs["vision"] = vision_inputs
            inputs["lang"] = lang_inputs
        else:
            lang_inputs.pop("vision_embeds")
            lang_inputs.pop("image_idx")
            inputs = lang_inputs

        return inputs

    def get_output_names(self, kv_offload: bool = False):
        vision_output_names = ["vision_embeds"]
        lang_output_names = ["logits"]
        context_kv = getattr(self.model.language_model, "dflash_context_kv", None)
        if getattr(self.model.language_model, "target_layer_ids", None) and context_kv is None:
            lang_output_names.append("hidden_states")
        for layer_idx, layer_type in enumerate(self.model.config.text_config.layer_types):
            if layer_idx < self.model.config.text_config.num_hidden_layers:
                if layer_type == "full_attention":
                    lang_output_names.extend(
                        [
                            f"past_key.{layer_idx}_RetainedState",
                            f"past_value.{layer_idx}_RetainedState",
                        ]
                    )
                else:
                    lang_output_names.extend(
                        [
                            f"conv_state.{layer_idx}_RetainedState",
                            f"recurrent_state.{layer_idx}_RetainedState",
                        ]
                    )

        if context_kv is not None:
            offset = self.model.config.text_config.num_hidden_layers
            for i in range(offset, offset + context_kv.config.num_hidden_layers):
                lang_output_names.extend([f"past_key.{i}_RetainedState", f"past_value.{i}_RetainedState"])
        output_names = {}
        if kv_offload:
            lang_output_names.insert(1, "vision_embeds_RetainedState")
            lang_output_names.insert(2, "image_idx_output")
            output_names["vision"] = vision_output_names
            output_names["lang"] = lang_output_names
        else:
            return lang_output_names
        return output_names

    def get_inputs_info(self):
        return [
            IOInfo(name="input_ids", datatype=torch.int64, shape=("batch_size", "seq_len")),
            IOInfo(name="attention_mask", datatype=torch.int64, shape=("batch_size", "seq_len")),
            # IOInfo(name="pixel_values", datatype=self.config.torch_dtype, shape=("batch_size", 3, "image_size", "image_size")),
        ]

    def prepare_inputs_for_generation(self, inputs, prefill_seq_len=32, batch_size=1):
        input_ids_length = inputs["input_ids"].shape[1]
        inputs["position_ids"] = torch.arange(input_ids_length).view(1, 1, input_ids_length).expand(-1, batch_size, -1)
        pos_ids, _rope_deltas = self.model.get_rope_index(
            inputs["input_ids"],
            inputs["mm_token_type_ids"],
            inputs.get("image_grid_thw", None),
            video_grid_thw=None,
            attention_mask=inputs["attention_mask"],
        )

        inputs["position_ids"] = torch.cat((inputs["position_ids"], pos_ids), dim=0)

        num_chunks = -(input_ids_length // -prefill_seq_len)  # ceil divide without float
        padded_len = num_chunks * prefill_seq_len  # Convert to a multiple of prompt_len

        inputs["position_ids"] = F.pad(
            inputs["position_ids"], pad=(0, padded_len - input_ids_length), mode="constant", value=-1
        )

        inputs.pop("mm_token_type_ids")
        return inputs


class QEffQwen3_5MoeTopKRouter(Qwen3_5MoeTopKRouter):
    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)  # (seq_len, num_experts)
        router_logits = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1).to(router_logits.dtype)
        router_top_value, router_indices = torch.topk(router_logits, self.top_k, dim=-1)  # (seq_len, top_k)
        router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        router_scores = router_top_value
        return router_logits, router_scores, router_indices


class _QEffQwen3_5MoeOriginalWeights:
    def __init__(self, gate, up, down):
        self.gate = gate
        self.up = up
        self.down = down
        self.gate_bias = None
        self.up_bias = None
        self.down_bias = None

    @property
    def num_experts(self) -> int:
        return self.gate.shape[0]

    @property
    def hidden_size(self) -> int:
        return self.gate.shape[1]

    @property
    def intermediate_size(self) -> int:
        return self.gate.shape[2]


class QEffQwen3_5MoeExperts(Qwen3_5MoeExperts):
    def __qeff_init__(self):
        self.weights_transformed = False
        self.expert_dim = getattr(self, "intermediate_size", self.gate_up_proj.shape[-2] // 2)

    def transform_weights(self) -> MoEWeights:
        if getattr(self, "weights_transformed", False):
            return self.moe_weights
        if getattr(self, "_qeff_use_original_checkpoint", False):
            self._qeff_original_checkpoint_layout = True
            self.weights_transformed = True
            self.moe_weights = self.original_moe_weights()
            return self.moe_weights
        self.moe_weights = build_canonical_expert_weights(
            gate_up=self.gate_up_proj,
            down=self.down_proj,
            fused=True,
            fused_split_dim=1,
            transpose_gate_up=True,
            transpose_down=True,
            clone=True,
        )
        delete_module_attrs(self, "gate_up_proj", "down_proj")
        self.weights_transformed = True
        return self.moe_weights

    def original_moe_weights(self) -> _QEffQwen3_5MoeOriginalWeights:
        expert_dim = getattr(self, "expert_dim", self.gate_up_proj.shape[-2] // 2)
        return _QEffQwen3_5MoeOriginalWeights(
            gate=self.gate_up_proj[:, :expert_dim].transpose(-1, -2),
            up=self.gate_up_proj[:, expert_dim:].transpose(-1, -2),
            down=self.down_proj.transpose(-1, -2),
        )


class QEffQwen3_5MoeSparseMoeBlock(QEffMoEBlockMixin, Qwen3_5MoeSparseMoeBlock):
    supported_moe_flavours = (
        MoEFlavour.SIMPLE_LOOP,
        MoEFlavour.DECODE_BMM,
        MoEFlavour.EXPERT_PARALLEL,
    )

    def __qeff_init__(self):
        super().__qeff_init__()
        self.top_k = getattr(self.gate, "top_k", None)
        self.norm_topk_prob = getattr(self.gate, "norm_topk_prob", False)
        self.num_experts = getattr(self.gate, "num_experts", getattr(self.experts, "num_experts", None))

    def transform_weights(self) -> MoEWeights:
        if getattr(self, "weights_transformed", False):
            return self.moe_weights
        weights = self.experts.transform_weights()
        self.moe_weights = weights
        if getattr(self.experts, "_qeff_original_checkpoint_layout", False):
            self._qeff_original_checkpoint_layout = True
        self.weights_transformed = True
        return self.moe_weights

    def _moe_weights_for_forward(self):
        if getattr(self.experts, "_qeff_original_checkpoint_layout", False):
            return self.experts.original_moe_weights()
        return self.moe_weights

    @property
    def moe_profile(self) -> MoEProfile:
        act_fn = getattr(self.experts, "act_fn", F.silu)
        return MoEProfile(expert_mlp=partial(silu_glu_mlp, act_fn=act_fn))

    def route(self, x: torch.Tensor):
        _, top_w, top_i = self.gate(x)
        top_w = top_w.to(x.dtype)
        return (top_i, top_w), None

    def apply_shared_experts(self, out: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        shared = self.shared_expert(residual)
        shared = F.sigmoid(self.shared_expert_gate(residual)) * shared
        return out + shared


QEffPrefillChunkedQwen3_5MoeSparseMoeBlock = QEffQwen3_5MoeSparseMoeBlock
