# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4Attention,
    DeepseekV4DecoderLayer,
    DeepseekV4Experts,
    DeepseekV4ForCausalLM,
    DeepseekV4HashRouter,
    DeepseekV4HyperConnection,
    DeepseekV4HyperHead,
    DeepseekV4MLP,
    DeepseekV4Model,
    DeepseekV4RotaryEmbedding,
    DeepseekV4SparseMoeBlock,
    DeepseekV4TopKRouter,
    DeepseekV4UnweightedRMSNorm,
)

from QEfficient.customop import (
    CtxGather1DFunc,
    V4CtxScatter1DFunc,
    ctx_gather_blocked_kv,
    ctx_gather_dp,
    ctx_gather_dp_cp,
    ctx_gather_folded_rows,
    ctx_scatter,
    ctx_scatter_dp,
    ctx_scatter_dp_cp,
    ctx_scatter_dp_masked,
    ctx_scatter_folded_rows,
)
from QEfficient.customop.rms_norm import CustomRMSNormAIC, CustomRMSNormFunc
from QEfficient.transformers.cache_utils import InvalidIndexProvider
from QEfficient.transformers.moe import (
    MoEProfile,
    MoEWeights,
    densify_topk,
    moe_expert_parallel,
    pack_moe_weights_for_expert_parallel,
)
from QEfficient.utils.constants import MIN_MASKED_ATTENTION_VALUE


def _is_export_capture() -> bool:
    return torch.onnx.is_in_onnx_export() or torch.jit.is_tracing() or torch._dynamo.is_compiling()


def _nonnegative_integer_floor_div(position: torch.Tensor, divisor: int) -> torch.Tensor:
    """Divide nonnegative position/index tensors using integer floor division."""
    if divisor < 1:
        raise ValueError(f"divisor must be positive, got {divisor}")
    return torch.div(position, divisor, rounding_mode="floor")


def _stable_softmax_in_dtype(scores: torch.Tensor, dim: int) -> torch.Tensor:
    valid = scores != float("-inf")
    maximum = scores.amax(dim=dim, keepdim=True)
    has_valid = valid.any(dim=dim, keepdim=True)
    maximum = torch.where(has_valid, maximum, torch.zeros_like(maximum))
    exponentials = torch.exp(scores - maximum)
    exponentials = torch.where(valid, exponentials, torch.zeros_like(exponentials))
    denominator = exponentials.sum(dim=dim, keepdim=True)
    denominator = torch.where(has_valid, denominator, torch.ones_like(denominator))
    return exponentials / denominator


def _cp_attention_max_and_exp(scores: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep an empty CP row's maximum at -inf without subtracting -inf from itself."""
    masked_scores = scores.masked_fill(~valid, MIN_MASKED_ATTENTION_VALUE)
    maxima = masked_scores.max(dim=-1).values
    safe_maxima = torch.where(valid.any(dim=-1), maxima, torch.zeros_like(maxima))
    return maxima, torch.exp(masked_scores - safe_maxima.unsqueeze(-1))


def _resolve_attention_compute_dtype(config: DeepseekV4Config, activation_dtype: torch.dtype) -> torch.dtype:
    compute_dtype = getattr(config, "qeff_attention_compute_dtype", None)
    if compute_dtype is None:
        return activation_dtype
    if isinstance(compute_dtype, str):
        compute_dtype = getattr(torch, compute_dtype.removeprefix("torch."), None)
    if not isinstance(compute_dtype, torch.dtype):
        raise ValueError("qeff_attention_compute_dtype must name a torch floating-point dtype.")
    if not compute_dtype.is_floating_point:
        raise ValueError("qeff_attention_compute_dtype must be floating point.")
    return compute_dtype


def _sliding_window_context_indices(
    position_ids: torch.Tensor,
    sliding_window: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-width (== sliding_window) context indices ending at the current query's
    last position, for reading back only the raw sliding window instead of the full
    ctx_len-wide cache. The window is always the most recent `sliding_window` absolute
    positions, so no wraparound/modular indexing is needed even though the underlying
    buffer is allocated at ctx_len width. Returns (context_indices, valid): valid is
    False for positions before decoding began (only relevant during the first
    `sliding_window` decode steps).
    """
    context_end = position_ids[:, -1:].to(torch.int32).unsqueeze(1) + 1
    offsets = torch.arange(sliding_window, device=device, dtype=torch.int32).view(1, 1, -1)
    context_indices = offsets + context_end - sliding_window
    valid = context_indices >= 0
    return context_indices, valid


def _folded_sliding_window_context_indices(
    position_ids: torch.Tensor, sliding_window: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return QEff mask-compatible chronological addresses for a folded ring cache."""
    position = position_ids[:, -1:].to(torch.int32)
    offsets = torch.arange(sliding_window, device=position_ids.device, dtype=torch.int32).view(1, -1)
    absolute_indices = offsets + position + 1 - sliding_window
    return torch.remainder(absolute_indices, sliding_window), absolute_indices >= 0


def _cp_rope_kv_feature_shards(
    tensor: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    cp: int,
    rotary_dim: int,
) -> torch.Tensor:
    batch_local, dp, sequence_length, head_dim = tensor.shape
    if cp < 1 or head_dim % cp:
        raise ValueError("RoPE feature width must divide evenly across CP rows.")
    width = head_dim // cp
    if width % 2 or rotary_dim < 0 or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError("RoPE feature shards must preserve rotary pairs.")

    feature_rows = tensor.reshape(batch_local, dp, sequence_length, cp, width).permute(0, 1, 3, 2, 4)
    coefficient_rows = cosine.reshape(batch_local, dp, cp, sequence_length, rotary_dim // 2)
    sine_rows = sine.reshape(batch_local, dp, cp, sequence_length, rotary_dim // 2)
    rotary_start = head_dim - rotary_dim
    rotated_rows = []
    for cp_row in range(cp):
        shard_start = cp_row * width
        shard_end = shard_start + width
        overlap_start = max(shard_start, rotary_start)
        overlap_end = min(shard_end, head_dim)
        row = feature_rows[:, :, cp_row]
        if overlap_start >= overlap_end:
            rotated_rows.append(row)
            continue

        local_start = overlap_start - shard_start
        local_end = overlap_end - shard_start
        coefficient_start = (overlap_start - rotary_start) // 2
        coefficient_end = (overlap_end - rotary_start) // 2
        if local_start % 2 or local_end % 2 or coefficient_end - coefficient_start != (local_end - local_start) // 2:
            raise ValueError("RoPE feature shards must preserve rotary pairs.")

        pairs = row[..., local_start:local_end].reshape(
            batch_local, dp, sequence_length, (local_end - local_start) // 2, 2
        )
        even, odd = pairs[..., 0].to(cosine.dtype), pairs[..., 1].to(cosine.dtype)
        row_cosine = coefficient_rows[:, :, cp_row, :, coefficient_start:coefficient_end]
        row_sine = sine_rows[:, :, cp_row, :, coefficient_start:coefficient_end]
        rotated = (
            torch.stack((even * row_cosine - odd * row_sine, odd * row_cosine + even * row_sine), dim=-1)
            .flatten(-2)
            .to(tensor.dtype)
        )
        rotated_rows.append(torch.cat((row[..., :local_start], rotated, row[..., local_end:]), dim=-1))

    return torch.stack(rotated_rows, dim=2).permute(0, 1, 3, 2, 4).reshape_as(tensor)


class QEffSlidingCacheLayer(CacheLayerMixin):
    """Fixed-capacity retained state for one DeepSeek V4 sliding-attention layer."""

    is_compileable = True
    is_sliding = True

    def __init__(
        self,
        config: DeepseekV4Config,
        sliding_window_kv: torch.Tensor,
        *,
        cumulative_length: int = 0,
    ) -> None:
        self._folded_row_cache = bool(getattr(config, "qeff_sliding_folded_row_cache", True))
        logical_cache_len = int(
            getattr(config, "qeff_sliding_cache_ctx_len", getattr(config, "max_position_embeddings", 0))
        )
        if logical_cache_len <= 0:
            logical_cache_len = sliding_window_kv.shape[2]
        self.sliding_window = min(config.sliding_window, logical_cache_len)
        expected = (
            (1, sliding_window_kv.shape[1], self.sliding_window, config.head_dim)
            if self._folded_row_cache
            else (
                sliding_window_kv.shape[0],
                config.num_key_value_heads,
                sliding_window_kv.shape[2],
                config.head_dim,
            )
        )
        if sliding_window_kv.ndim != 4 or tuple(sliding_window_kv.shape) != expected:
            raise ValueError(f"sliding_window_kv must have shape {expected}.")
        if not 0 <= cumulative_length <= logical_cache_len:
            raise ValueError("cumulative_length is outside the cache capacity.")
        self.sliding_window_kv = sliding_window_kv
        self.cumulative_length = cumulative_length
        self.max_cache_len = logical_cache_len
        self.is_initialized = True
        self.device = sliding_window_kv.device
        self.dtype = sliding_window_kv.dtype

    @property
    def max_batch_size(self) -> int:
        return self.sliding_window_kv.shape[1] if self._folded_row_cache else self.sliding_window_kv.shape[0]

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if key_states.shape[0] != self.max_batch_size or key_states.shape[-1] != self.sliding_window_kv.shape[-1]:
            raise ValueError("KV initialization shape does not match the allocated QEff sliding cache.")

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        is_full = self.cumulative_length >= self.sliding_window
        kv_offset = max(self.cumulative_length - self.sliding_window + 1, 0)
        if is_full:
            return self.sliding_window - 1 + query_length, kv_offset
        return self.cumulative_length + query_length, kv_offset

    def get_max_cache_shape(self) -> int:
        return self.max_cache_len

    def get_max_length(self) -> int:
        return self.max_cache_len

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if key_states is not value_states and not torch.equal(key_states, value_states):
            raise ValueError("QEffSlidingCache requires shared K/V states.")
        position_ids = (cache_kwargs or {}).get("position_ids")
        if position_ids is None:
            raise ValueError("QEffSlidingCache.update requires position_ids in cache_kwargs.")
        if position_ids.shape != key_states.shape[:1] + key_states.shape[2:3]:
            raise ValueError("position_ids must have shape [batch, query_length].")
        expected_num_heads = 1 if self._folded_row_cache else self.sliding_window_kv.shape[1]
        if key_states.shape[0] != self.max_batch_size or key_states.shape[1] != expected_num_heads:
            raise ValueError("KV update batch/head dimensions do not match the allocated cache.")
        if key_states.shape[-1] != self.sliding_window_kv.shape[-1]:
            raise ValueError("KV update head_dim does not match the allocated cache.")
        if not (_is_export_capture()):
            expected = position_ids[:, :1] + torch.arange(
                position_ids.shape[1], device=position_ids.device, dtype=position_ids.dtype
            )
            if not torch.equal(position_ids, expected):
                raise ValueError("QEffSlidingCache requires contiguous position_ids within each batch row.")
            expected_start = torch.full_like(position_ids[:, 0], self.cumulative_length)
            if not torch.equal(position_ids[:, 0], expected_start):
                raise ValueError("position_ids must begin at the cache's cumulative_length.")
            if position_ids.numel() and (
                position_ids.min().item() < 0 or position_ids.max().item() >= self.max_cache_len
            ):
                raise ValueError("position_ids exceed the allocated QEff sliding cache capacity.")
        if self._folded_row_cache:
            self.sliding_window_kv = ctx_scatter_folded_rows(
                self.sliding_window_kv,
                torch.remainder(position_ids, self.sliding_window).to(torch.int32),
                key_states.to(self.sliding_window_kv.dtype),
            )
        else:
            self.sliding_window_kv = ctx_scatter(
                self.sliding_window_kv, position_ids, key_states.to(self.sliding_window_kv.dtype)
            )
        self.cumulative_length += key_states.shape[2]

        invalid_index = torch.iinfo(torch.int32).max if _is_export_capture() else 0
        if self._folded_row_cache:
            context_indices, valid = _folded_sliding_window_context_indices(position_ids, self.sliding_window)
            safe_indices = torch.where(
                valid,
                context_indices,
                torch.full_like(context_indices, invalid_index),
            )
            gathered = ctx_gather_folded_rows(self.sliding_window_kv, safe_indices).squeeze(0).unsqueeze(1)
            valid = valid.unsqueeze(1)
        else:
            context_indices, valid = _sliding_window_context_indices(position_ids, self.sliding_window, self.device)
            context_indices = context_indices.expand(-1, self.sliding_window_kv.shape[1], -1)
            valid = valid.expand(-1, self.sliding_window_kv.shape[1], -1)
            gathered = ctx_gather_blocked_kv(self.sliding_window_kv, torch.where(valid, context_indices, invalid_index))
        gathered = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        return gathered, gathered

    def reset(self) -> None:
        self.sliding_window_kv.zero_()
        self.cumulative_length = 0

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        dim = 1 if self._folded_row_cache else 0
        self.sliding_window_kv = self.sliding_window_kv.index_select(dim, beam_idx.to(self.device))

    def crop(self, max_length: int) -> None:
        if max_length != self.cumulative_length:
            raise NotImplementedError("QEffSlidingCache does not support cropping fixed retained state.")

    def batch_repeat_interleave(self, repeats: int) -> None:
        dim = 1 if self._folded_row_cache else 0
        self.sliding_window_kv = self.sliding_window_kv.repeat_interleave(repeats, dim=dim)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self._folded_row_cache:
            self.sliding_window_kv = self.sliding_window_kv.index_select(1, indices.to(self.device))
        else:
            self.sliding_window_kv = self.sliding_window_kv[indices]


class QEffHCACacheLayer(CacheLayerMixin):
    """Fixed-capacity retained state for one DeepSeek V4 HCA layer."""

    is_compileable = True
    is_sliding = True

    def __init__(
        self,
        config: DeepseekV4Config,
        sliding_window_kv: torch.Tensor,
        compressor_kv_buffer: torch.Tensor,
        compressor_gate_buffer: torch.Tensor,
        actual_compressed_kv: torch.Tensor,
        *,
        cumulative_length: int = 0,
        compressor_entry_count: int = 0,
    ) -> None:
        self.sliding_window = config.sliding_window
        self.compression_size = config.compress_rates["heavily_compressed_attention"]
        self.sliding_window_kv = sliding_window_kv
        self.compressor_kv_buffer = compressor_kv_buffer
        self.compressor_gate_buffer = compressor_gate_buffer
        self.actual_compressed_kv = actual_compressed_kv
        self.cumulative_length = cumulative_length
        self.compressor_entry_count = compressor_entry_count
        self._attention_dp = int(getattr(config, "qeff_hca_attention_dp", 1))
        self._attention_cp = int(getattr(config, "qeff_hca_attention_cp", 1))
        self._compressed_kv_cp = int(getattr(config, "qeff_hca_compressed_kv_cp", 1))
        self._attention_blocks = int(getattr(config, "qeff_hca_attn_blocks", 1))
        self._folded_row_cache = bool(getattr(config, "qeff_hca_folded_row_cache", False))
        self.prefill_only = bool(getattr(config, "qeff_hca_prefill_only", False))
        self._uses_cp_layout = not self.prefill_only and self._attention_cp > 1
        self.max_cache_len = (
            actual_compressed_kv.shape[2] * self._attention_cp * self.compression_size
            if self._uses_cp_layout
            else actual_compressed_kv.shape[2] * self.compression_size
            if self._folded_row_cache or self.prefill_only
            else sliding_window_kv.shape[2]
        )
        self.is_initialized = True
        self.device = sliding_window_kv.device
        self.dtype = sliding_window_kv.dtype
        self._last_position_ids: torch.Tensor | None = None
        self._previous_length = cumulative_length
        self._validate_state(config)

    @property
    def uses_dp_layout(self) -> bool:
        return not self.prefill_only and self._attention_dp > 1

    @property
    def uses_cp_layout(self) -> bool:
        return self._uses_cp_layout

    @property
    def uses_folded_row_cache(self) -> bool:
        return self._folded_row_cache

    @property
    def attention_dp(self) -> int:
        return 1 if self.prefill_only else self._attention_dp

    @property
    def compressed_kv_cp(self) -> int:
        return 1 if self.prefill_only else self._compressed_kv_cp

    @property
    def attention_blocks(self) -> int:
        return 1 if self.prefill_only else self._attention_blocks

    def _validate_state(self, config: DeepseekV4Config) -> None:
        capacity = (self.max_cache_len + self.compression_size - 1) // self.compression_size
        if self.compressed_kv_cp < 1:
            raise ValueError("qeff_hca_compressed_kv_cp must be at least 1.")
        if self.attention_blocks < 1:
            raise ValueError("qeff_hca_attn_blocks must be at least 1.")
        if capacity % self.compressed_kv_cp:
            raise ValueError("HCA compressed-cache capacity must be divisible by qeff_hca_compressed_kv_cp.")
        if (capacity // self.compressed_kv_cp) % self.attention_blocks:
            raise ValueError("HCA CP-way slot count must be divisible by qeff_hca_attn_blocks.")
        if self.uses_cp_layout:
            if config.num_key_value_heads != 1:
                raise NotImplementedError("HCA CP cache layout currently requires one key/value head.")
            if self._attention_cp != self.compressed_kv_cp:
                raise ValueError("HCA attention CP and compressed-KV CP must match.")
            batch_local, rows, local_width, _ = self.sliding_window_kv.shape
            if rows % self.attention_dp:
                raise ValueError("HCA CP cache rows must be divisible by qeff_hca_attention_dp.")
            expected_rows = self.attention_dp * self._attention_cp
            if rows != expected_rows:
                raise ValueError(f"HCA CP cache row count must be {expected_rows}, got {rows}.")
            if self.sliding_window % self._attention_cp:
                raise ValueError("HCA sliding window must be divisible by qeff_hca_attention_cp.")
            if local_width != self.sliding_window // self._attention_cp:
                raise ValueError("HCA CP local-KV width does not match the contiguous slot partition.")
            batch_size = batch_local * self.attention_dp
            capacity = (self.max_cache_len + self.compression_size - 1) // self.compression_size
            common_prefix = (batch_local, expected_rows)
            expected = {
                "sliding_window_kv": (*common_prefix, local_width, config.head_dim),
                "compressor_kv_buffer": (*common_prefix, self.compression_size, config.head_dim),
                "compressor_gate_buffer": (*common_prefix, self.compression_size, config.head_dim),
                "actual_compressed_kv": (*common_prefix, capacity // self._attention_cp, config.head_dim),
            }
            if capacity % self._attention_cp:
                raise ValueError("HCA compressed-cache capacity must be divisible by qeff_hca_attention_cp.")
            for name, shape in expected.items():
                tensor = getattr(self, name)
                if tuple(tensor.shape) != shape:
                    raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}.")
                if tensor.device != self.device or tensor.dtype != self.dtype:
                    raise ValueError("All QEff HCA cache tensors must have the same device and dtype.")
            if not 0 <= self.cumulative_length <= self.max_cache_len:
                raise ValueError("cumulative_length is outside the cache capacity.")
            if not 0 <= self.compressor_entry_count <= capacity:
                raise ValueError("compressor_entry_count is outside the compressed cache capacity.")
            return
        if self.uses_dp_layout:
            if config.num_key_value_heads != 1:
                raise NotImplementedError("HCA DP cache layout currently requires one key/value head.")
            if self.uses_folded_row_cache:
                if self.sliding_window_kv.ndim != 4 or self.sliding_window_kv.shape[0] != 1:
                    raise ValueError("HCA folded-row cache must have shape [1, batch, sliding_window, head_dim].")
                batch_size = self.sliding_window_kv.shape[1]
                sliding_shape = (1, batch_size, self.sliding_window, config.head_dim)
            else:
                batch_local, attention_dp, _, _ = self.sliding_window_kv.shape
                if attention_dp != self.attention_dp:
                    raise ValueError("HCA DP cache attention dimension does not match qeff_hca_attention_dp.")
                batch_size = batch_local * attention_dp
                sliding_shape = (batch_local, attention_dp, self.max_cache_len, config.head_dim)
            if batch_size % self.attention_dp:
                raise ValueError("HCA DP cache batch size must be divisible by qeff_hca_attention_dp.")
            common_prefix = (batch_size // self.attention_dp, self.attention_dp)
            expected = {
                "sliding_window_kv": sliding_shape,
                "compressor_kv_buffer": (*common_prefix, self.compression_size, config.head_dim),
                "compressor_gate_buffer": (*common_prefix, self.compression_size, config.head_dim),
                "actual_compressed_kv": (*common_prefix, capacity, config.head_dim),
            }
            for name, shape in expected.items():
                tensor = getattr(self, name)
                if tuple(tensor.shape) != shape:
                    raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}.")
                if tensor.device != self.device or tensor.dtype != self.dtype:
                    raise ValueError("All QEff HCA cache tensors must have the same device and dtype.")
            if not 0 <= self.cumulative_length <= self.max_cache_len:
                raise ValueError("cumulative_length is outside the cache capacity.")
            return
        if self.compressed_kv_cp != 1:
            raise ValueError("qeff_hca_compressed_kv_cp requires qeff_hca_attention_dp > 1.")
        expected_prefix = (
            self.sliding_window_kv.shape[0],
            1,
        )
        if self.sliding_window_kv.ndim != 4:
            raise ValueError("sliding_window_kv must have shape [batch, heads, ctx_len, head_dim].")
        if self.sliding_window_kv.shape[1] != config.num_key_value_heads:
            raise ValueError("sliding_window_kv head count does not match the model config.")
        if self.sliding_window_kv.shape[-1] != config.head_dim:
            raise ValueError("sliding_window_kv head_dim does not match the model config.")
        expected_buffer_shape = (*expected_prefix, self.compression_size, config.head_dim)
        if tuple(self.compressor_kv_buffer.shape) != expected_buffer_shape:
            raise ValueError(
                f"compressor_kv_buffer must have shape {expected_buffer_shape}, "
                f"got {tuple(self.compressor_kv_buffer.shape)}."
            )
        if tuple(self.compressor_gate_buffer.shape) != expected_buffer_shape:
            raise ValueError(
                f"compressor_gate_buffer must have shape {expected_buffer_shape}, "
                f"got {tuple(self.compressor_gate_buffer.shape)}."
            )
        expected_compressed_shape = (
            self.sliding_window_kv.shape[0],
            1,
            (self.max_cache_len + self.compression_size - 1) // self.compression_size,
            config.head_dim,
        )
        if tuple(self.actual_compressed_kv.shape) != expected_compressed_shape:
            raise ValueError(
                f"actual_compressed_kv must have shape {expected_compressed_shape}, "
                f"got {tuple(self.actual_compressed_kv.shape)}."
            )
        states = (
            self.compressor_kv_buffer,
            self.compressor_gate_buffer,
            self.actual_compressed_kv,
        )
        if any(state.device != self.device or state.dtype != self.dtype for state in states):
            raise ValueError("All QEff HCA cache tensors must have the same device and dtype.")
        if not 0 <= self.cumulative_length <= self.max_cache_len:
            raise ValueError("cumulative_length is outside the cache capacity.")
        if not 0 <= self.compressor_entry_count <= self.actual_compressed_kv.shape[2]:
            raise ValueError("compressor_entry_count is outside the compressed cache capacity.")

    @property
    def max_batch_size(self) -> int:
        if self.uses_cp_layout:
            return self.sliding_window_kv.shape[0] * self.attention_dp
        if not self.uses_dp_layout:
            return self.sliding_window_kv.shape[0]
        if self.uses_folded_row_cache:
            return self.sliding_window_kv.shape[1]
        return self.sliding_window_kv.shape[0] * self.attention_dp

    def _to_dp_layout(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.uses_dp_layout:
            raise RuntimeError("HCA cache is not using the DP layout.")
        return tensor.reshape(self.max_batch_size // self.attention_dp, self.attention_dp, *tensor.shape[1:])

    def _from_dp_layout(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(self.max_batch_size, *tensor.shape[2:])

    def as_batch_major(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.uses_cp_layout:
            return tensor
        if not self.uses_dp_layout:
            return tensor
        if tensor is self.sliding_window_kv and self.uses_folded_row_cache:
            return tensor.permute(1, 0, 2, 3)
        return self._from_dp_layout(tensor).unsqueeze(1)

    def _select_batch(self, tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        if self.uses_cp_layout:
            cp = self._attention_cp
            rows = self.attention_dp * cp
            grouped = tensor.reshape(tensor.shape[0], self.attention_dp, cp, *tensor.shape[2:])
            selected = grouped.reshape(self.max_batch_size, cp, *tensor.shape[2:]).index_select(
                0, indices.to(tensor.device)
            )
            if selected.shape[0] % self.attention_dp:
                raise ValueError("HCA CP cache batch size must remain divisible by qeff_hca_attention_dp.")
            return selected.reshape(selected.shape[0] // self.attention_dp, rows, *tensor.shape[2:])
        if not self.uses_dp_layout:
            return tensor.index_select(0, indices.to(tensor.device))
        if tensor is self.sliding_window_kv and self.uses_folded_row_cache:
            return tensor.index_select(1, indices.to(tensor.device))
        selected = tensor.reshape(self.max_batch_size, *tensor.shape[2:]).index_select(0, indices.to(tensor.device))
        if selected.shape[0] % self.attention_dp:
            raise ValueError("HCA DP cache batch size must remain divisible by qeff_hca_attention_dp.")
        return selected.reshape(selected.shape[0] // self.attention_dp, self.attention_dp, *selected.shape[1:])

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if key_states.shape[0] != self.max_batch_size or key_states.shape[-1] != self.sliding_window_kv.shape[-1]:
            raise ValueError("KV initialization shape does not match the allocated QEff HCA cache.")

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        is_full = self.cumulative_length >= self.sliding_window
        kv_offset = max(self.cumulative_length - self.sliding_window + 1, 0)
        if is_full:
            return self.sliding_window - 1 + query_length, kv_offset
        return self.cumulative_length + query_length, kv_offset

    def get_max_cache_shape(self) -> int:
        return self.max_cache_len

    def get_max_length(self) -> int:
        return self.max_cache_len

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if key_states is not value_states and not torch.equal(key_states, value_states):
            raise ValueError("QEffHCACache requires shared K/V states.")
        cache_kwargs = cache_kwargs or {}
        position_ids = cache_kwargs.get("position_ids")
        if position_ids is None:
            raise ValueError("QEffHCACache.update requires position_ids in cache_kwargs.")
        if position_ids.shape != key_states.shape[:1] + key_states.shape[2:3]:
            raise ValueError("position_ids must have shape [batch, query_length].")
        expected_num_heads = 1 if self.uses_dp_layout else self.sliding_window_kv.shape[1]
        if key_states.shape[0] != self.max_batch_size or key_states.shape[1] != expected_num_heads:
            raise ValueError("KV update batch/head dimensions do not match the allocated cache.")
        if key_states.shape[-1] != self.sliding_window_kv.shape[-1]:
            raise ValueError("KV update head_dim does not match the allocated cache.")
        if not (_is_export_capture()):
            expected = position_ids[:, :1] + torch.arange(
                position_ids.shape[1], device=position_ids.device, dtype=position_ids.dtype
            )
            if not torch.equal(position_ids, expected):
                raise ValueError("QEffHCACache requires contiguous position_ids within each batch row.")
            expected_start = torch.full_like(position_ids[:, 0], self.cumulative_length)
            if not torch.equal(position_ids[:, 0], expected_start):
                raise ValueError("position_ids must begin at the cache's cumulative_length.")
            if position_ids.numel() and (
                position_ids.min().item() < 0 or position_ids.max().item() >= self.max_cache_len
            ):
                raise ValueError("position_ids exceed the allocated QEff HCA cache capacity.")

        self._previous_length = self.cumulative_length
        self._last_position_ids = position_ids
        scatter_positions = position_ids
        cache_key_states = key_states.to(self.sliding_window_kv.dtype)
        if self.uses_folded_row_cache:
            self.sliding_window_kv = ctx_scatter_folded_rows(
                self.sliding_window_kv,
                torch.remainder(scatter_positions, self.sliding_window).to(torch.int32),
                cache_key_states,
            )
        elif self.uses_dp_layout:
            self.sliding_window_kv = ctx_scatter_dp(
                self.sliding_window_kv,
                self._to_dp_layout(scatter_positions),
                self._to_dp_layout(cache_key_states[:, 0]),
            )
        else:
            self.sliding_window_kv = ctx_scatter(self.sliding_window_kv, scatter_positions, cache_key_states)
        self.cumulative_length += key_states.shape[2]

        projected_kv = cache_kwargs.get("compressor_kv")
        projected_gate = cache_kwargs.get("compressor_gate")
        if (projected_kv is None) != (projected_gate is None):
            raise ValueError("compressor_kv and compressor_gate must be provided together.")
        if projected_kv is not None:
            expected_shape = (self.max_batch_size, 1, self.sliding_window_kv.shape[-1])
            if tuple(projected_kv.shape) != expected_shape or projected_gate.shape != projected_kv.shape:
                raise ValueError(f"Decode-only compressor projections must both have shape {expected_shape}.")
            buffer_positions = torch.remainder(position_ids, self.compression_size)
            if self.uses_dp_layout:
                self.compressor_kv_buffer = ctx_scatter_dp(
                    self.compressor_kv_buffer,
                    self._to_dp_layout(buffer_positions),
                    self._to_dp_layout(projected_kv.to(self.compressor_kv_buffer.dtype)),
                )
                self.compressor_gate_buffer = ctx_scatter_dp(
                    self.compressor_gate_buffer,
                    self._to_dp_layout(buffer_positions),
                    self._to_dp_layout(projected_gate.to(self.compressor_gate_buffer.dtype)),
                )
            else:
                self.compressor_kv_buffer = ctx_scatter(
                    self.compressor_kv_buffer,
                    buffer_positions,
                    projected_kv.to(self.compressor_kv_buffer.dtype).unsqueeze(1),
                )
                self.compressor_gate_buffer = ctx_scatter(
                    self.compressor_gate_buffer,
                    buffer_positions,
                    projected_gate.to(self.compressor_gate_buffer.dtype).unsqueeze(1),
                )

        context_length = cache_kwargs.get("context_length")
        if context_length is None:
            context_indices = torch.arange(self.max_cache_len, device=self.device, dtype=torch.int32).view(1, 1, -1)
            context_indices = context_indices.expand(self.max_batch_size, 1, -1)
            valid = context_indices <= position_ids.max(dim=1, keepdim=True).values.to(torch.int32).unsqueeze(1)
        else:
            context_indices, valid = _sliding_window_context_indices(position_ids, self.sliding_window, self.device)
        if not self.uses_dp_layout:
            context_indices = context_indices.expand(-1, self.sliding_window_kv.shape[1], -1)
            valid = valid.expand(-1, self.sliding_window_kv.shape[1], -1)
        invalid_index = torch.iinfo(torch.int32).max if _is_export_capture() else 0
        if self.uses_folded_row_cache:
            folded_indices, folded_valid = _folded_sliding_window_context_indices(position_ids, self.sliding_window)
            safe_indices = torch.where(folded_valid, folded_indices, torch.full_like(folded_indices, invalid_index))
            gathered = ctx_gather_folded_rows(self.sliding_window_kv, safe_indices).squeeze(0).unsqueeze(1)
            valid = folded_valid.unsqueeze(1)
        elif self.uses_dp_layout:
            gathered = ctx_gather_dp(
                self.sliding_window_kv,
                self._to_dp_layout(torch.where(valid, context_indices, invalid_index)).squeeze(2),
            )
            gathered = self._from_dp_layout(gathered).unsqueeze(1)
        else:
            gathered = ctx_gather_blocked_kv(
                self.sliding_window_kv,
                torch.where(valid, context_indices, invalid_index),
            )
        gathered = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        return gathered, gathered

    def store_compression_weights(
        self,
        name: str,
        kv: torch.Tensor,
        gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        if name != "compressor":
            raise ValueError(f"Unsupported HCA compressor state: {name}")
        if self._last_position_ids is None:
            raise RuntimeError("Normal KV must be updated before compressor state.")
        if kv.shape != gate.shape or kv.ndim != 3:
            raise ValueError("Compressor KV and gate inputs must have matching [batch, seq, dim] shapes.")
        if kv.shape[0] != self.max_batch_size or kv.shape[-1] != self.sliding_window_kv.shape[-1]:
            raise ValueError("Compressor update shape does not match the allocated cache.")

        prior_count = self._previous_length % self.compression_size
        prior_kv = self.compressor_kv_buffer[:, 0, :prior_count]
        prior_gate = self.compressor_gate_buffer[:, 0, :prior_count]
        combined_kv = torch.cat([prior_kv, kv], dim=1)
        combined_gate = torch.cat([prior_gate, gate], dim=1)
        usable = (combined_kv.shape[1] // self.compression_size) * self.compression_size
        chunk_kv = combined_kv[:, :usable]
        chunk_gate = combined_gate[:, :usable]
        remainder_kv = combined_kv[:, usable:]
        remainder_gate = combined_gate[:, usable:]
        remainder_length = remainder_kv.shape[1]
        if remainder_length:
            buffer_positions = (
                torch.arange(remainder_length, device=kv.device, dtype=torch.int64)
                .unsqueeze(0)
                .expand(self.max_batch_size, -1)
            )
            self.compressor_kv_buffer = ctx_scatter(
                self.compressor_kv_buffer,
                buffer_positions,
                remainder_kv.unsqueeze(1),
            )
            self.compressor_gate_buffer = ctx_scatter(
                self.compressor_gate_buffer,
                buffer_positions,
                remainder_gate.unsqueeze(1),
            )
        first_window_position = self.compressor_entry_count * self.compression_size
        return chunk_kv, chunk_gate, first_window_position

    def update_compressor_states(
        self,
        name: str,
        compressed: torch.Tensor,
        *,
        entry_positions: torch.Tensor | None = None,
        write_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if name != "compressor":
            raise ValueError(f"Unsupported HCA compressor state: {name}")
        if compressed.ndim != 3 or compressed.shape[0] != self.max_batch_size:
            raise ValueError("Compressed KV must have shape [batch, entries, head_dim].")
        if entry_positions is not None:
            if compressed.shape[1] != 1 or entry_positions.shape != compressed.shape[:2]:
                raise ValueError("Decode-only compressed updates require one entry position per batch row.")
            if write_mask is None or write_mask.shape != entry_positions.shape:
                raise ValueError("Decode-only compressed updates require a matching write_mask.")
            if self.uses_dp_layout:
                positions = self._to_dp_layout(entry_positions)
                updates = self._to_dp_layout(compressed)
                if self.compressed_kv_cp > 1:
                    self.actual_compressed_kv = ctx_scatter_dp_cp(
                        self.actual_compressed_kv,
                        positions,
                        updates,
                        self.compressed_kv_cp,
                    )
                else:
                    self.actual_compressed_kv = ctx_scatter_dp(
                        self.actual_compressed_kv,
                        positions,
                        updates,
                    )
            else:
                self.actual_compressed_kv = ctx_scatter(
                    self.actual_compressed_kv,
                    entry_positions,
                    compressed.unsqueeze(1),
                )
            if not (_is_export_capture()):
                completed = entry_positions[write_mask.to(torch.bool)]
                if completed.numel():
                    self.compressor_entry_count = max(
                        self.compressor_entry_count,
                        int(completed.max().item()) + 1,
                    )
            return self.actual_compressed_kv

        new_entries = compressed.shape[1]
        new_count = self.compressor_entry_count + new_entries
        if new_count > self.actual_compressed_kv.shape[2]:
            raise ValueError("Compressed KV update exceeds the allocated cache capacity.")
        if new_entries:
            entry_positions = (
                torch.arange(
                    self.compressor_entry_count,
                    new_count,
                    device=compressed.device,
                    dtype=torch.int64,
                )
                .unsqueeze(0)
                .expand(self.max_batch_size, -1)
            )
            self.actual_compressed_kv = ctx_scatter(
                self.actual_compressed_kv,
                entry_positions,
                compressed.unsqueeze(1),
            )
        self.compressor_entry_count = new_count
        return self.actual_compressed_kv[:, 0, :new_count]

    def reset(self) -> None:
        self.sliding_window_kv.zero_()
        self.compressor_kv_buffer.zero_()
        self.compressor_gate_buffer.fill_(-1.0e4 if self.uses_cp_layout else 0.0)
        self.actual_compressed_kv.zero_()
        self.cumulative_length = 0
        self.compressor_entry_count = 0
        self._last_position_ids = None
        self._previous_length = 0

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        self.sliding_window_kv = self._select_batch(self.sliding_window_kv, beam_idx)
        self.compressor_kv_buffer = self._select_batch(self.compressor_kv_buffer, beam_idx)
        self.compressor_gate_buffer = self._select_batch(self.compressor_gate_buffer, beam_idx)
        self.actual_compressed_kv = self._select_batch(self.actual_compressed_kv, beam_idx)

    def crop(self, max_length: int) -> None:
        if max_length != self.cumulative_length:
            raise NotImplementedError("QEffHCACache does not support cropping fixed retained state.")

    def batch_repeat_interleave(self, repeats: int) -> None:
        indices = torch.arange(self.max_batch_size, device=self.device).repeat_interleave(repeats)
        self.reorder_cache(indices)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        self.reorder_cache(indices)


class QEffCSACacheLayer(CacheLayerMixin):
    """Fixed-capacity retained state with ping-pong buffers for one DeepSeek V4 CSA layer."""

    is_compileable = True
    is_sliding = True

    def __init__(
        self,
        config: DeepseekV4Config,
        local_kv_cache: torch.Tensor,
        compressed_kv_cache: torch.Tensor,
        *states: torch.Tensor,
        cumulative_length: int = 0,
        compressor_entry_count: int = 0,
        indexer_entry_count: int = 0,
    ) -> None:
        self.prefill_only = bool(getattr(config, "qeff_csa_prefill_only", False))
        self.sliding_window = config.sliding_window
        self.compression_size = config.compress_rates["compressed_sparse_attention"]
        self.local_kv_cache = local_kv_cache
        self.compressed_kv_cache = compressed_kv_cache
        self.cumulative_length = cumulative_length
        self.compressor_entry_count = compressor_entry_count
        self.indexer_entry_count = indexer_entry_count
        self._attention_dp = int(getattr(config, "qeff_csa_attention_dp", 1))
        self._attention_cp = int(getattr(config, "qeff_csa_attention_cp", 1))
        self._indexer_cp = int(getattr(config, "qeff_csa_indexer_cp", 1))
        self._indexer_num_kv_blocks = int(getattr(config, "qeff_csa_num_kv_blocks", 1))
        self._indexer_attention_cores = int(getattr(config, "qeff_csa_indexer_attention_cores", 1))
        self._folded_row_cache = bool(getattr(config, "qeff_csa_folded_row_cache", False))
        self._uses_cp_layout = not self.prefill_only and self._attention_cp > 1
        if len(states) == 3:
            self.indexer_kv_cache, self.comp_state, self.idx_state = states
        elif len(states) == 5:
            (
                compressor_kv_state,
                compressor_score_state,
                self.indexer_kv_cache,
                indexer_kv_state,
                indexer_score_state,
            ) = states
            self.comp_state = torch.cat((compressor_kv_state, compressor_score_state), dim=-1)
            self.idx_state = torch.cat((indexer_kv_state, indexer_score_state), dim=-1)
        else:
            raise ValueError("CSA cache layers require five benchmark bindings or seven legacy split tensors.")
        self.max_cache_len = (
            compressed_kv_cache.shape[1] * self.compression_size
            if self.prefill_only
            else (
                compressed_kv_cache.shape[2] * self._attention_cp * self.compression_size
                if self._uses_cp_layout
                else (
                    compressed_kv_cache.shape[2] * self.compression_size
                    if self._folded_row_cache
                    else local_kv_cache.shape[2]
                )
            )
        )
        self.is_initialized = True
        self.device = local_kv_cache.device
        self.dtype = local_kv_cache.dtype
        if self.prefill_only:
            expected = (
                (local_kv_cache, (local_kv_cache.shape[0], self.sliding_window, config.head_dim)),
                (compressed_kv_cache, (local_kv_cache.shape[0], compressed_kv_cache.shape[1], config.head_dim)),
                (
                    self.comp_state,
                    (local_kv_cache.shape[0], 2 * self.compression_size, 4 * config.head_dim),
                ),
                (
                    self.indexer_kv_cache,
                    (local_kv_cache.shape[0], compressed_kv_cache.shape[1], config.index_head_dim),
                ),
                (
                    self.idx_state,
                    (local_kv_cache.shape[0], 2 * self.compression_size, 4 * config.index_head_dim),
                ),
            )
            for tensor, shape in expected:
                if tuple(tensor.shape) != shape:
                    raise ValueError(f"CSA prefill cache tensor must have shape {shape}; got {tuple(tensor.shape)}.")
        else:
            self._validate_state(config)

    @property
    def uses_dp_layout(self) -> bool:
        return not self.prefill_only and self._attention_dp > 1

    @property
    def uses_cp_layout(self) -> bool:
        return self._uses_cp_layout

    @property
    def uses_folded_row_cache(self) -> bool:
        return self._folded_row_cache

    @property
    def attention_dp(self) -> int:
        return self._attention_dp

    @property
    def attention_cp(self) -> int:
        return self._attention_cp

    @property
    def compressor_kv_state(self) -> torch.Tensor:
        return self.comp_state[..., : 2 * self.local_kv_cache.shape[-1]]

    @compressor_kv_state.setter
    def compressor_kv_state(self, value: torch.Tensor) -> None:
        self.comp_state = torch.cat((value, self.compressor_score_state), dim=-1)

    @property
    def compressor_score_state(self) -> torch.Tensor:
        return self.comp_state[..., 2 * self.local_kv_cache.shape[-1] :]

    @compressor_score_state.setter
    def compressor_score_state(self, value: torch.Tensor) -> None:
        self.comp_state = torch.cat((self.compressor_kv_state, value), dim=-1)

    @property
    def indexer_kv_state(self) -> torch.Tensor:
        return self.idx_state[..., : 2 * self.indexer_kv_cache.shape[-1]]

    @indexer_kv_state.setter
    def indexer_kv_state(self, value: torch.Tensor) -> None:
        self.idx_state = torch.cat((value, self.indexer_score_state), dim=-1)

    @property
    def indexer_score_state(self) -> torch.Tensor:
        return self.idx_state[..., 2 * self.indexer_kv_cache.shape[-1] :]

    @indexer_score_state.setter
    def indexer_score_state(self, value: torch.Tensor) -> None:
        self.idx_state = torch.cat((self.indexer_kv_state, value), dim=-1)

    @property
    def indexer_cp(self) -> int:
        return self._indexer_cp

    @property
    def uses_blocked_indexer(self) -> bool:
        return self.uses_dp_layout and self._indexer_num_kv_blocks > 1

    @property
    def indexer_num_kv_blocks(self) -> int:
        return self._indexer_num_kv_blocks

    @property
    def indexer_attention_cores(self) -> int:
        return self._indexer_attention_cores

    def _validate_state(self, config: DeepseekV4Config) -> None:
        if self.uses_cp_layout:
            if self.compression_size != 4:
                raise NotImplementedError("CSA CP cache layout currently requires compression ratio 4.")
            if config.num_key_value_heads != 1:
                raise NotImplementedError("CSA CP cache layout currently requires one key/value head.")
            if self._attention_dp < 1 or self._attention_cp < 1 or self._indexer_cp < 1:
                raise ValueError("CSA DP and CP degrees must be positive.")
            if self._attention_cp & (self._attention_cp - 1) or self._indexer_cp & (self._indexer_cp - 1):
                raise ValueError("CSA attention and indexer CP degrees must be powers of two.")
            if self.local_kv_cache.ndim != 4:
                raise ValueError("CSA CP local KV must have shape [batch_local, rows, slots_per_cp, head_dim].")
            batch_local, attention_rows, local_width, _ = self.local_kv_cache.shape
            if attention_rows != self._attention_dp * self._attention_cp:
                raise ValueError("CSA local KV row count must equal attention_dp * attention_cp.")
            if self.sliding_window % self._attention_cp or local_width != self.sliding_window // self._attention_cp:
                raise ValueError("CSA local KV width must equal sliding_window // attention_cp.")
            batch_size = batch_local * self._attention_dp
            capacity = (self.max_cache_len + self.compression_size - 1) // self.compression_size
            if self._indexer_num_kv_blocks < 1 or self._indexer_attention_cores < 1:
                raise ValueError("CSA indexer block and core counts must be positive.")
            if capacity % self._attention_cp or capacity % self._indexer_cp:
                raise ValueError("CSA compressed-cache capacity must be divisible by both CP degrees.")
            if self.compressed_kv_cache.shape != (
                batch_local,
                self._attention_dp * self._attention_cp,
                capacity // self._attention_cp,
                config.head_dim,
            ):
                raise ValueError("CSA compressed KV shape does not match attention CP rows.")
            if self.indexer_kv_cache.shape != (
                batch_local,
                self._attention_dp * self._indexer_cp,
                capacity // self._indexer_cp,
                config.index_head_dim,
            ):
                raise ValueError("CSA indexer KV shape does not match indexer CP rows.")
            if self.comp_state.shape != (
                batch_local,
                self._attention_dp * self._attention_cp,
                2 * self.compression_size,
                4 * config.head_dim,
            ):
                raise ValueError("CSA packed compressor state has an incompatible shape.")
            if self.idx_state.shape != (
                batch_local,
                self._attention_dp * self._indexer_cp,
                2 * self.compression_size,
                4 * config.index_head_dim,
            ):
                raise ValueError("CSA packed indexer state has an incompatible shape.")
            indexer_slots_per_block = capacity // self._indexer_cp // self._indexer_num_kv_blocks
            if (capacity // self._indexer_cp) % self._indexer_num_kv_blocks:
                raise ValueError("CSA CP-local indexer slots must be divisible by num_kv_blocks.")
            if capacity // self._indexer_cp < config.index_topk:
                raise ValueError("CSA index_topk must not exceed CP-local indexer capacity.")
            if indexer_slots_per_block % self._indexer_attention_cores:
                raise ValueError("CSA indexer block width must be divisible by its attention-core count.")
            for tensor in (
                self.local_kv_cache,
                self.compressed_kv_cache,
                self.indexer_kv_cache,
                self.comp_state,
                self.idx_state,
            ):
                if tensor.device != self.device or tensor.dtype != self.dtype:
                    raise ValueError("All QEff CSA cache tensors must have the same device and dtype.")
            if not 0 <= self.cumulative_length <= self.max_cache_len:
                raise ValueError("cumulative_length is outside the cache capacity.")
            if not 0 <= self.compressor_entry_count <= capacity or not 0 <= self.indexer_entry_count <= capacity:
                raise ValueError("CSA compressor entry count is outside the compressed-cache capacity.")
            if batch_size < 1:
                raise ValueError("CSA CP cache batch size must be positive.")
            return
        if self.uses_dp_layout:
            if self.uses_folded_row_cache:
                if self.local_kv_cache.ndim != 4 or self.local_kv_cache.shape[0] != 1:
                    raise ValueError("CSA folded-row cache must have shape [1, batch, sliding_window, head_dim].")
                batch = self.local_kv_cache.shape[1]
                batch_local = batch // self.attention_dp
                attention_dp = self.attention_dp
            else:
                batch_local, attention_dp, _, _ = self.local_kv_cache.shape
            if attention_dp < 1:
                raise ValueError("CSA DP cache layout requires attention_dp >= 1.")
            if not self.uses_folded_row_cache:
                batch = batch_local * attention_dp
        else:
            batch = self.local_kv_cache.shape[0]
        capacity = (self.max_cache_len + self.compression_size - 1) // self.compression_size
        banked = 2 * self.compression_size
        if self.uses_dp_layout:
            if config.num_key_value_heads != 1:
                raise NotImplementedError("CSA DP cache layout currently requires one key/value head.")
            if self.indexer_cp < 1:
                raise ValueError("CSA indexer CP cache layout requires qeff_csa_indexer_cp >= 1.")
            if capacity % self.indexer_cp:
                raise ValueError("CSA compressed-cache capacity must be divisible by qeff_csa_indexer_cp.")
            if self.uses_blocked_indexer:
                if self.indexer_attention_cores < 1:
                    raise ValueError("qeff_csa_indexer_attention_cores must be at least 1.")
                slots_per_cp = capacity // self.indexer_cp
                if slots_per_cp % self.indexer_num_kv_blocks:
                    raise ValueError("CSA CP-way slot count must be divisible by qeff_csa_num_kv_blocks.")
                if (slots_per_cp // self.indexer_num_kv_blocks) % self.indexer_attention_cores:
                    raise ValueError("CSA KV-block width must be divisible by qeff_csa_indexer_attention_cores.")
            common_prefix = (batch_local, attention_dp)
            indexer_compressed_shape = (*common_prefix, capacity, config.index_head_dim)
            sliding_window_shape = (
                (1, batch, self.sliding_window, config.head_dim)
                if self.uses_folded_row_cache
                else (*common_prefix, self.max_cache_len, config.head_dim)
            )
            expected = {
                "local_kv_cache": sliding_window_shape,
                "compressed_kv_cache": (*common_prefix, capacity, config.head_dim),
                "indexer_kv_cache": indexer_compressed_shape,
                "comp_state": (*common_prefix, banked, 4 * config.head_dim),
                "idx_state": (*common_prefix, banked, 4 * config.index_head_dim),
            }
        else:
            if self.indexer_cp != 1:
                raise ValueError("CSA indexer CP cache layout requires qeff_csa_attention_dp > 1.")
            common_prefix = (batch, 1)
            expected = {
                "local_kv_cache": (batch, config.num_key_value_heads, self.max_cache_len, config.head_dim),
                "compressed_kv_cache": (*common_prefix, capacity, config.head_dim),
                "indexer_kv_cache": (*common_prefix, capacity, config.index_head_dim),
                "comp_state": (*common_prefix, banked, 4 * config.head_dim),
                "idx_state": (*common_prefix, banked, 4 * config.index_head_dim),
            }
        for name, shape in expected.items():
            tensor = getattr(self, name)
            if tuple(tensor.shape) != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}.")
            if tensor.device != self.device or tensor.dtype != self.dtype:
                raise ValueError("All QEff CSA cache tensors must have the same device and dtype.")
        if not 0 <= self.cumulative_length <= self.max_cache_len:
            raise ValueError("cumulative_length is outside the cache capacity.")

    @property
    def max_batch_size(self) -> int:
        if self.prefill_only:
            return self.local_kv_cache.shape[0]
        if self.uses_cp_layout:
            return self.local_kv_cache.shape[0] * self.attention_dp
        return (
            self.local_kv_cache.shape[1]
            if self.uses_folded_row_cache
            else self.local_kv_cache.shape[0] * self.attention_dp
        )

    def _to_dp_layout(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.uses_dp_layout:
            raise RuntimeError("CSA cache is not using the DP layout.")
        return tensor.reshape(self.max_batch_size // self.attention_dp, self.attention_dp, *tensor.shape[1:])

    def _from_dp_layout(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(self.max_batch_size, *tensor.shape[2:])

    def as_batch_major(self, tensor: torch.Tensor) -> torch.Tensor:
        """Expose DP retained states to existing DeepSeek attention math."""
        if self.uses_cp_layout:
            return tensor
        if not self.uses_dp_layout:
            return tensor
        if tensor is self.local_kv_cache and self.uses_folded_row_cache:
            return tensor.permute(1, 0, 2, 3)
        if tensor is self.indexer_kv_cache and self.indexer_cp > 1:
            capacity = tensor.shape[2]
            context_indices = torch.arange(capacity, device=tensor.device, dtype=torch.int32).view(1, 1, -1)
            context_indices = context_indices.expand(tensor.shape[0], tensor.shape[1], -1)
            return self._from_dp_layout(ctx_gather_dp_cp(tensor, context_indices, self.indexer_cp)).unsqueeze(1)
        if tensor.ndim == 5:
            return tensor.permute(0, 1, 3, 2, 4).reshape(self.max_batch_size, -1, tensor.shape[-1]).unsqueeze(1)
        return self._from_dp_layout(tensor).unsqueeze(1)

    def _select_batch(self, tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        if self.uses_cp_layout:
            cp = tensor.shape[1] // self.attention_dp
            grouped = tensor.reshape(tensor.shape[0], self.attention_dp, cp, *tensor.shape[2:])
            selected = grouped.reshape(self.max_batch_size, cp, *tensor.shape[2:]).index_select(
                0, indices.to(tensor.device)
            )
            if selected.shape[0] % self.attention_dp:
                raise ValueError("CSA CP cache batch size must remain divisible by qeff_csa_attention_dp.")
            return selected.reshape(selected.shape[0] // self.attention_dp, self.attention_dp * cp, *tensor.shape[2:])
        if not self.uses_dp_layout:
            return tensor.index_select(0, indices.to(tensor.device))
        if tensor is self.local_kv_cache and self.uses_folded_row_cache:
            return tensor.index_select(1, indices.to(tensor.device))
        source_batch_size = tensor.shape[0] * self.attention_dp
        selected = tensor.reshape(source_batch_size, *tensor.shape[2:]).index_select(0, indices.to(tensor.device))
        if selected.shape[0] % self.attention_dp:
            raise ValueError("CSA DP cache batch size must remain divisible by qeff_csa_attention_dp.")
        return selected.reshape(selected.shape[0] // self.attention_dp, self.attention_dp, *selected.shape[1:])

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if key_states.shape[0] != self.max_batch_size or key_states.shape[-1] != self.local_kv_cache.shape[-1]:
            raise ValueError("KV initialization shape does not match the allocated QEff CSA cache.")

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        is_full = self.cumulative_length >= self.sliding_window
        kv_offset = max(self.cumulative_length - self.sliding_window + 1, 0)
        if is_full:
            return self.sliding_window - 1 + query_length, kv_offset
        return self.cumulative_length + query_length, kv_offset

    def get_max_cache_shape(self) -> int:
        return self.max_cache_len

    def get_max_length(self) -> int:
        return self.max_cache_len

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if key_states is not value_states and not torch.equal(key_states, value_states):
            raise ValueError("QEffCSACache requires shared K/V states.")
        cache_kwargs = cache_kwargs or {}
        position_ids = cache_kwargs.get("position_ids")
        if position_ids is None:
            raise ValueError("QEffCSACache.update requires position_ids in cache_kwargs.")
        if position_ids.shape != key_states.shape[:1] + key_states.shape[2:3]:
            raise ValueError("position_ids must have shape [batch, query_length].")
        expected_num_heads = 1 if self.uses_dp_layout else self.local_kv_cache.shape[1]
        if key_states.shape[0] != self.max_batch_size or key_states.shape[1] != expected_num_heads:
            raise ValueError("KV update batch/head dimensions do not match the allocated cache.")
        if key_states.shape[-1] != self.local_kv_cache.shape[-1]:
            raise ValueError("KV update head_dim does not match the allocated cache.")
        if not (_is_export_capture()):
            expected = position_ids[:, :1] + torch.arange(
                position_ids.shape[1], device=position_ids.device, dtype=position_ids.dtype
            )
            if not torch.equal(position_ids, expected):
                raise ValueError("QEffCSACache requires contiguous position_ids within each batch row.")
            expected_start = torch.full_like(position_ids[:, 0], self.cumulative_length)
            if not torch.equal(position_ids[:, 0], expected_start):
                raise ValueError("position_ids must begin at the cache's cumulative_length.")
            if position_ids.numel() and (
                position_ids.min().item() < 0 or position_ids.max().item() >= self.max_cache_len
            ):
                raise ValueError("position_ids exceed the allocated QEff CSA cache capacity.")

        scatter_positions = position_ids
        if self.uses_folded_row_cache:
            self.local_kv_cache = ctx_scatter_folded_rows(
                self.local_kv_cache,
                torch.remainder(scatter_positions, self.sliding_window).to(torch.int32),
                key_states,
            )
        elif self.uses_dp_layout:
            key_updates = self._to_dp_layout(key_states[:, 0])
            self.local_kv_cache = ctx_scatter_dp(
                self.local_kv_cache,
                self._to_dp_layout(scatter_positions),
                key_updates,
            )
        else:
            self.local_kv_cache = ctx_scatter(self.local_kv_cache, scatter_positions, key_states)
        self.cumulative_length += key_states.shape[2]

        entry_positions = _nonnegative_integer_floor_div(position_ids, self.compression_size)
        buffer_positions = torch.remainder(entry_positions, 2) * self.compression_size + torch.remainder(
            position_ids, self.compression_size
        )
        for prefix, packed_state_name, expected_dim in (
            ("compressor", "comp_state", self.compressor_kv_state.shape[-1]),
            ("indexer", "idx_state", self.indexer_kv_state.shape[-1]),
        ):
            projected_kv = cache_kwargs.get(f"{prefix}_kv")
            projected_gate = cache_kwargs.get(f"{prefix}_gate")
            if (projected_kv is None) != (projected_gate is None):
                raise ValueError(f"{prefix}_kv and {prefix}_gate must be provided together.")
            if projected_kv is None:
                continue
            expected_shape = (self.max_batch_size, 1, expected_dim)
            if tuple(projected_kv.shape) != expected_shape or projected_gate.shape != projected_kv.shape:
                raise ValueError(f"Decode-only {prefix} projections must both have shape {expected_shape}.")
            packed_updates = torch.cat((projected_kv, projected_gate), dim=-1)
            if self.uses_dp_layout:
                setattr(
                    self,
                    packed_state_name,
                    ctx_scatter_dp(
                        getattr(self, packed_state_name),
                        self._to_dp_layout(buffer_positions),
                        self._to_dp_layout(packed_updates),
                    ),
                )
            else:
                setattr(
                    self,
                    packed_state_name,
                    ctx_scatter(getattr(self, packed_state_name), buffer_positions, packed_updates.unsqueeze(1)),
                )

        context_length = cache_kwargs.get("context_length")
        if context_length is None:
            context_indices = torch.arange(self.max_cache_len, device=self.device, dtype=torch.int32).view(1, 1, -1)
            context_indices = context_indices.expand(self.max_batch_size, 1, -1)
            valid = context_indices <= position_ids.max(dim=1, keepdim=True).values.to(torch.int32).unsqueeze(1)
        else:
            context_indices, valid = _sliding_window_context_indices(position_ids, self.sliding_window, self.device)
        if not self.uses_dp_layout:
            context_indices = context_indices.expand(-1, self.local_kv_cache.shape[1], -1)
            valid = valid.expand(-1, self.local_kv_cache.shape[1], -1)
        invalid_index = torch.iinfo(torch.int32).max if _is_export_capture() else 0
        if self.uses_folded_row_cache:
            folded_indices, folded_valid = _folded_sliding_window_context_indices(position_ids, self.sliding_window)
            safe_indices = torch.where(folded_valid, folded_indices, torch.full_like(folded_indices, invalid_index))
            gathered = ctx_gather_folded_rows(self.local_kv_cache, safe_indices).squeeze(0).unsqueeze(1)
            valid = folded_valid.unsqueeze(1)
        elif self.uses_dp_layout:
            gathered = ctx_gather_dp(
                self.local_kv_cache,
                self._to_dp_layout(torch.where(valid, context_indices, invalid_index)).squeeze(2),
            )
            gathered = self._from_dp_layout(gathered).unsqueeze(1)
        else:
            gathered = ctx_gather_blocked_kv(
                self.local_kv_cache,
                torch.where(valid, context_indices, invalid_index),
            )
        gathered = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        return gathered, gathered

    def update_csa_compressed_state(
        self,
        name: str,
        compressed: torch.Tensor,
        entry_positions: torch.Tensor,
        write_mask: torch.Tensor,
    ) -> torch.Tensor:
        if name == "compressor":
            compressed_attr = "compressed_kv_cache"
            count_attr = "compressor_entry_count"
        elif name == "indexer":
            compressed_attr = "indexer_kv_cache"
            count_attr = "indexer_entry_count"
        else:
            raise ValueError(f"Unsupported CSA compressor state: {name}")
        if self.uses_dp_layout:
            cache = getattr(self, compressed_attr)
            positions = self._to_dp_layout(entry_positions)
            updates = self._to_dp_layout(compressed.unsqueeze(1))
            if name == "indexer" and self.indexer_cp > 1:
                cache = ctx_scatter_dp_cp(cache, positions, updates, self.indexer_cp)
            else:
                cache = ctx_scatter_dp(cache, positions, updates)
            setattr(self, compressed_attr, cache)
        else:
            setattr(
                self,
                compressed_attr,
                ctx_scatter(
                    getattr(self, compressed_attr),
                    entry_positions,
                    compressed.unsqueeze(1).unsqueeze(1),
                ),
            )
        if not (_is_export_capture()):
            completed = entry_positions[write_mask.to(torch.bool)]
            if completed.numel():
                setattr(self, count_attr, max(getattr(self, count_attr), int(completed.max().item()) + 1))
        return self.as_batch_major(getattr(self, compressed_attr))

    def reset(self) -> None:
        self.local_kv_cache.zero_()
        self.compressed_kv_cache.zero_()
        self.indexer_kv_cache.zero_()
        self.comp_state.zero_()
        if not self.prefill_only:
            self.comp_state[..., 2 * self.local_kv_cache.shape[-1] :].fill_(float("-inf"))
        self.idx_state.zero_()
        if not self.prefill_only:
            self.idx_state[..., 2 * self.indexer_kv_cache.shape[-1] :].fill_(float("-inf"))
        self.cumulative_length = 0
        self.compressor_entry_count = 0
        self.indexer_entry_count = 0

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        for name in (
            "local_kv_cache",
            "compressed_kv_cache",
            "indexer_kv_cache",
            "comp_state",
            "idx_state",
        ):
            setattr(self, name, self._select_batch(getattr(self, name), beam_idx))

    def crop(self, max_length: int) -> None:
        if max_length != self.cumulative_length:
            raise NotImplementedError("QEffCSACache does not support cropping fixed retained state.")

    def batch_repeat_interleave(self, repeats: int) -> None:
        indices = torch.arange(self.max_batch_size, device=self.device).repeat_interleave(repeats)
        self.reorder_cache(indices)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        self.reorder_cache(indices)


def qeff_apply_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """Apply interleaved RoPE using export-friendly, explicitly bounded indexing."""
    rope_dtype = torch.promote_types(x.dtype, torch.promote_types(cos.dtype, sin.dtype))
    cos, sin = cos.to(rope_dtype), sin.to(rope_dtype)
    cos = cos.unsqueeze(-1).expand(-1, -1, -1, 2).flatten(-2)
    sin = sin.unsqueeze(-1).expand(-1, -1, -1, 2).flatten(-2)
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    head_dim = x.shape[-1]
    rope_dim = cos.shape[-1]
    rope_start = head_dim - rope_dim
    nope = torch.narrow(x, dim=x.dim() - 1, start=0, length=rope_start)
    rope = torch.narrow(x, dim=x.dim() - 1, start=rope_start, length=rope_dim)

    rope_pairs = rope.reshape(*rope.shape[:-1], rope_dim // 2, 2)
    rope_even = rope_pairs.select(dim=rope_pairs.dim() - 1, index=0)
    rope_odd = rope_pairs.select(dim=rope_pairs.dim() - 1, index=1)
    rotated_half = torch.stack((-rope_odd, rope_even), dim=-1).flatten(-2)
    rotated = ((rope.to(rope_dtype) * cos) + (rotated_half.to(rope_dtype) * sin)).to(x.dtype)
    return torch.cat((nope, rotated), dim=x.dim() - 1)


class QEffDeepseekV4RotaryEmbedding(DeepseekV4RotaryEmbedding):
    def __init__(
        self,
        config: DeepseekV4Config,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(config)
        if device is not None:
            self.to(device)
        self.__qeff_init__(dtype)

    def __qeff_init__(self, dtype: torch.dtype | None = None) -> None:
        seq_len = getattr(self.config, "max_seq_len_cached", None)
        if seq_len is None:
            seq_len = self.original_max_seq_len
        seq_len = int(seq_len)
        if seq_len <= 0:
            raise ValueError("DeepSeek V4 RoPE cache length must be positive.")

        position_ids = torch.arange(
            -1,
            seq_len,
            device=self.main_inv_freq.device,
            dtype=torch.long,
        ).unsqueeze(0)
        reference = torch.empty((), device=self.main_inv_freq.device, dtype=torch.float32)
        self.max_seq_len_cached = seq_len
        for layer_type in self.layer_types:
            cos, sin = super().forward(reference, position_ids, layer_type=layer_type)
            self.register_buffer(f"{layer_type}_cos_cached", cos.squeeze(0).contiguous(), persistent=False)
            self.register_buffer(f"{layer_type}_sin_cached", sin.squeeze(0).contiguous(), persistent=False)

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        layer_type: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_type not in self.layer_types:
            raise ValueError(f"Unsupported DeepSeek V4 RoPE layer type: {layer_type}.")
        cache_indices = position_ids + 1
        cos = getattr(self, f"{layer_type}_cos_cached")[cache_indices]
        sin = getattr(self, f"{layer_type}_sin_cached")[cache_indices]
        return cos.to(device=x.device), sin.to(device=x.device)


class QEffDeepseekV4Attention(DeepseekV4Attention):
    """DeepSeek V4 sliding/HCA/CSA attention using fixed-capacity QEff cache state."""

    def __qeff_init__(self) -> None:
        self._hca_cp_enabled = (
            self.layer_type == "heavily_compressed_attention"
            and not bool(getattr(self.config, "qeff_hca_prefill_only", False))
            and int(getattr(self.config, "qeff_hca_attention_cp", 1)) > 1
        )
        if self._hca_cp_enabled and not hasattr(self, "hca_cp_cos_rows"):
            cp = int(self.config.qeff_hca_attention_cp)
            dp = int(getattr(self.config, "qeff_hca_attention_dp", 1))
            ratio = self.compressor.compress_rate
            position_offset = ratio - 1
            max_seq_len = int(
                getattr(self.config, "qeff_hca_cache_ctx_len", None)
                or getattr(self.config, "max_seq_len_cached", None)
                or self.config.max_position_embeddings
            )
            rotary = self.compressor.rotary_emb
            inv_freq = getattr(rotary, "compress_inv_freq")
            if inv_freq.device.type == "meta":
                with torch.device("cpu"):
                    rotary = DeepseekV4RotaryEmbedding(self.config)
                inv_freq = getattr(rotary, "compress_inv_freq")
            positions = torch.arange(-position_offset, max_seq_len, dtype=torch.float32, device=inv_freq.device)
            frequencies = positions.unsqueeze(-1) * inv_freq.float().unsqueeze(0)
            rows = dp * cp
            self.register_buffer(
                "hca_cp_cos_rows",
                frequencies.cos().unsqueeze(0).unsqueeze(0).repeat(1, rows, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "hca_cp_sin_rows",
                frequencies.sin().unsqueeze(0).unsqueeze(0).repeat(1, rows, 1, 1),
                persistent=False,
            )
            self.hca_cp_position_offset = position_offset
            self.hca_cp_row_count = rows

        self._csa_cp_enabled = (
            self.layer_type == "compressed_sparse_attention"
            and not bool(getattr(self.config, "qeff_csa_prefill_only", False))
            and int(getattr(self.config, "qeff_csa_attention_cp", 1)) > 1
        )
        if self._csa_cp_enabled and not hasattr(self, "csa_cp_cos_rows"):
            dp = int(getattr(self.config, "qeff_csa_attention_dp", 1))
            csa_cp = int(self.config.qeff_csa_attention_cp)
            indexer_cp = int(getattr(self.config, "qeff_csa_indexer_cp", 1))
            max_seq_len = int(
                getattr(self.config, "qeff_csa_cache_ctx_len", None)
                or getattr(self.config, "max_seq_len_cached", None)
                or self.config.max_position_embeddings
            )
            rotary = self.compressor.rotary_emb
            inv_freq = getattr(rotary, "compress_inv_freq")
            if inv_freq.device.type == "meta":
                with torch.device("cpu"):
                    rotary = DeepseekV4RotaryEmbedding(self.config)
                inv_freq = getattr(rotary, "compress_inv_freq")
            positions = torch.arange(-1, max_seq_len, dtype=torch.float32, device=inv_freq.device)
            frequencies = positions.unsqueeze(-1) * inv_freq.float().unsqueeze(0)
            self.csa_cp_position_offset = 1
            self.csa_cp_row_counts = {}
            for cp in sorted({csa_cp, indexer_cp}):
                rows = dp * cp
                self.register_buffer(
                    f"csa_cp_cos_rows_{cp}",
                    frequencies.cos().unsqueeze(0).unsqueeze(0).repeat(1, rows, 1, 1),
                    persistent=False,
                )
                self.register_buffer(
                    f"csa_cp_sin_rows_{cp}",
                    frequencies.sin().unsqueeze(0).unsqueeze(0).repeat(1, rows, 1, 1),
                    persistent=False,
                )
                self.csa_cp_row_counts[cp] = rows
            projections = (
                self.q_a_proj,
                self.kv_proj,
                self.compressor.kv_proj,
                self.compressor.gate_proj,
                self.compressor.indexer.kv_proj,
                self.compressor.indexer.gate_proj,
            )
            self.csa_cp_projection_widths = tuple(projection.out_features for projection in projections)

    def _apply(self, fn, recurse=True):
        rope_buffers = [
            (module, name, value)
            for module in self.modules()
            for name, value in module._buffers.items()
            if value is not None
            and (
                "inv_freq" in name
                or name.startswith(("hca_cp_cos_rows", "hca_cp_sin_rows", "csa_cp_cos_rows_", "csa_cp_sin_rows_"))
            )
        ]
        result = super()._apply(fn, recurse=recurse)
        for module, name, value in rope_buffers:
            module._buffers[name] = value.to(device=module._buffers[name].device, dtype=torch.float32)
        return result

    @staticmethod
    def _csa_prefill_scatter(data: torch.Tensor, positions: torch.Tensor, updates: torch.Tensor) -> torch.Tensor:
        return V4CtxScatter1DFunc.apply(data, positions.to(torch.int32), updates.to(data.dtype))

    @staticmethod
    def _csa_prefill_gather(data: torch.Tensor, indices: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        safe_indices = torch.where(valid, indices, torch.zeros_like(indices)).to(torch.int32)
        gathered = CtxGather1DFunc.apply(data, safe_indices)
        return torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))

    def _csa_prefill_rotate(
        self,
        states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        inverse: bool = False,
        sequence_major: bool = False,
    ) -> torch.Tensor:
        if sequence_major:
            return qeff_apply_rotary_pos_emb(states, cos, -sin if inverse else sin, unsqueeze_dim=2)
        return qeff_apply_rotary_pos_emb(states, cos, -sin if inverse else sin)

    def _csa_prefill_select_indexer_slots(
        self,
        q_index: torch.Tensor,
        index_weights: torch.Tensor,
        position_ids: torch.Tensor,
        indexer_kv_cache: torch.Tensor,
        index_topk: int,
        compression_rate: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select CSA compressed-cache slots from bounded indexer-KV score tiles."""
        batch_size, chunk_length = position_ids.shape
        capacity = indexer_kv_cache.shape[1]
        tile_size = int(getattr(self.config, "qeff_csa_prefill_indexer_kv_block_size", 512))
        topk_per_tile = int(getattr(self.config, "qeff_csa_prefill_indexer_topk_per_block", 4))
        if tile_size < 1 or topk_per_tile < 1:
            raise ValueError("CSA prefill indexer tile size and top-k per tile must be positive.")

        num_tiles = (capacity + tile_size - 1) // tile_size
        top_k = min(index_topk, capacity)
        topk_per_tile = max(topk_per_tile, (top_k + num_tiles - 1) // num_tiles)
        causal_threshold = _nonnegative_integer_floor_div(position_ids + 1, compression_rate).unsqueeze(-1)

        candidate_scores = []
        candidate_indices = []
        query = q_index.reshape(batch_size, chunk_length * q_index.shape[2], q_index.shape[3])
        for tile_start in range(0, capacity, tile_size):
            tile_end = min(tile_start + tile_size, capacity)
            tile_cache = indexer_kv_cache[:, tile_start:tile_end]
            tile_scores = torch.bmm(query, tile_cache.to(query.dtype).transpose(1, 2))
            tile_scores = tile_scores.reshape(batch_size, chunk_length, q_index.shape[2], tile_end - tile_start).relu()
            tile_scores = (tile_scores * index_weights.unsqueeze(-1)).sum(dim=2)
            tile_indices = torch.arange(tile_start, tile_end, device=indexer_kv_cache.device).view(1, 1, -1)
            tile_scores = tile_scores.masked_fill(tile_indices >= causal_threshold, -3.0e4)
            tile_topk = torch.topk(tile_scores, k=min(topk_per_tile, tile_end - tile_start), dim=-1)
            candidate_scores.append(tile_topk.values)
            candidate_indices.append(tile_start + tile_topk.indices)

        candidate_scores = torch.cat(candidate_scores, dim=-1)
        candidate_indices = torch.cat(candidate_indices, dim=-1)
        candidate_count = candidate_scores.shape[-1]
        if index_topk >= candidate_count:
            selection = torch.arange(candidate_count, device=indexer_kv_cache.device).view(1, 1, -1)
            selection = selection.expand(batch_size, chunk_length, -1)
        else:
            selection = torch.topk(candidate_scores, k=index_topk, dim=-1).indices
        selected = torch.gather(candidate_indices, dim=-1, index=selection)
        return selected, selected < causal_threshold

    def _csa_prefill_attend_joint(
        self,
        query: torch.Tensor,
        local_states: torch.Tensor,
        local_valid: torch.Tensor,
        compressed_kv_cache: torch.Tensor,
        topk: torch.Tensor,
        compressed_valid: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, sequence_length, heads, _ = query.shape
        top_k = topk.shape[-1]
        gathered_compressed = self._csa_prefill_gather(
            compressed_kv_cache,
            topk.reshape(batch_size, -1),
            compressed_valid.reshape(batch_size, -1),
        ).reshape(batch_size, sequence_length, top_k, -1)
        query_bmm = query.reshape(batch_size * sequence_length, heads, -1)
        local_states = local_states.to(query.dtype)
        local_key_count = local_states.shape[1]
        local_values = (
            local_states[:, None]
            .expand(-1, sequence_length, -1, -1)
            .reshape(batch_size * sequence_length, local_key_count, -1)
        )
        local_scores = torch.bmm(query_bmm, local_values.to(query_bmm.dtype).transpose(1, 2))
        local_scores = local_scores.reshape(batch_size, sequence_length, heads, local_key_count).permute(0, 2, 1, 3)
        local_scores = local_scores * self.scaling
        local_masked_logit = local_scores[:, :, :1, :1].sum() * 0.0 - 3.0e4
        local_scores = torch.where(local_valid.unsqueeze(1), local_scores, local_masked_logit)

        compressed_values = gathered_compressed.reshape(batch_size * sequence_length, top_k, -1).to(query_bmm.dtype)
        compressed_scores = torch.bmm(query_bmm, compressed_values.transpose(1, 2))
        compressed_scores = compressed_scores.reshape(batch_size, sequence_length, heads, top_k).permute(0, 2, 1, 3)
        scale = query[:, :1, :1, :1].sum() * 0.0 + self.scaling
        compressed_scores = compressed_scores * scale
        masked_logit = scale * 0.0 - 3.0e4
        compressed_scores = torch.where(compressed_valid.unsqueeze(1), compressed_scores, masked_logit)

        sinks = self.sinks.view(1, heads, 1, 1).to(local_scores.dtype).expand(batch_size, -1, sequence_length, -1)
        probabilities = F.softmax(torch.cat((local_scores, sinks, compressed_scores), dim=-1), dim=-1)
        local_probabilities = (
            probabilities[..., :local_key_count]
            .permute(0, 2, 1, 3)
            .reshape(batch_size * sequence_length, heads, local_key_count)
        )
        local_output = torch.bmm(local_probabilities.to(local_values.dtype), local_values).reshape(
            batch_size, sequence_length, heads, -1
        )
        compressed_probabilities = (
            probabilities[..., local_key_count + 1 :]
            .permute(0, 2, 1, 3)
            .reshape(batch_size * sequence_length, heads, top_k)
        )
        compressed_values = gathered_compressed.reshape(batch_size * sequence_length, top_k, -1)
        compressed_output = torch.bmm(compressed_probabilities.to(compressed_values.dtype), compressed_values).reshape(
            batch_size, sequence_length, heads, -1
        )
        return self._csa_prefill_rotate(
            (local_output + compressed_output).to(query.dtype), cosine, sine, inverse=True, sequence_major=True
        )

    def _csa_prefill_update(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: torch.Tensor,
        packed_state: torch.Tensor,
        *,
        kv_proj: nn.Module,
        gate_proj: nn.Module,
        position_bias: torch.Tensor,
        norm: nn.Module,
        rotary_emb: DeepseekV4RotaryEmbedding,
        head_dim: int,
        pos0: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ratio = self.compressor.compress_rate
        batch_size = hidden_states.shape[0]
        kv_all = kv_proj(hidden_states)
        slots = torch.remainder(position_ids, ratio).to(torch.long)
        gate_all = gate_proj(hidden_states)
        score_all = gate_all + F.embedding(slots, position_bias)
        write_positions = ratio + slots
        packed_state = self._csa_prefill_scatter(
            packed_state, write_positions, torch.cat((kv_all, score_all), dim=-1).to(packed_state.dtype)
        )
        kv_state = packed_state[..., : 2 * head_dim].to(hidden_states.dtype)
        score_state = packed_state[..., 2 * head_dim :].to(hidden_states.dtype)

        lead_full = (ratio - pos0 % ratio) % ratio
        lead = lead_full if 0 < lead_full <= hidden_states.shape[1] else 0
        full_blocks = (hidden_states.shape[1] - lead) // ratio

        if lead > 0:
            previous_valid = (position_ids[:, :1].to(torch.int32) >= ratio).unsqueeze(-1)
            previous_kv = torch.where(
                previous_valid,
                kv_state[:, :ratio, :head_dim],
                torch.zeros_like(kv_state[:, :ratio, :head_dim]),
            )
            previous_score = torch.where(
                previous_valid,
                score_state[:, :ratio, :head_dim],
                torch.full_like(score_state[:, :ratio, :head_dim], float("-inf")),
            )
            pooled_kv = torch.cat((previous_kv, kv_state[:, ratio:, head_dim:]), dim=1)
            pooled_score = torch.cat((previous_score, score_state[:, ratio:, head_dim:]), dim=1)
            compressed = (pooled_kv * _stable_softmax_in_dtype(pooled_score, dim=1)).sum(dim=1, keepdim=True)
            compressed = norm(compressed.to(hidden_states.dtype))
            block_start = position_ids[:, :1] - torch.remainder(position_ids[:, :1], ratio)
            compressed_positions = block_start
            cos, sin = rotary_emb(compressed, position_ids=compressed_positions, layer_type="compress")
            compressed = self._csa_prefill_rotate(compressed.unsqueeze(1), cos, sin).squeeze(1)
            cache_positions = _nonnegative_integer_floor_div(block_start, ratio)
            kv_cache = self._csa_prefill_scatter(kv_cache, cache_positions, compressed)
            shifted_kv = kv_state[:, ratio:].clone()
            shifted_score = score_state[:, ratio:].clone()
            shifted_state = torch.cat((shifted_kv, shifted_score), dim=-1)
            packed_state = torch.cat((shifted_state, shifted_state), dim=1)

        if full_blocks > 0:
            block_kv = kv_all[:, lead : lead + full_blocks * ratio].reshape(batch_size, full_blocks, ratio, -1)
            block_slots = (
                torch.arange(ratio, device=hidden_states.device).view(1, 1, -1).expand(batch_size, full_blocks, -1)
            )
            block_gate = gate_all[:, lead : lead + full_blocks * ratio].reshape(batch_size, full_blocks, ratio, -1)
            block_score = block_gate + F.embedding(block_slots, position_bias)
            first_previous_valid = (position_ids[:, lead : lead + 1].to(torch.int32) >= ratio).unsqueeze(-1)
            first_previous_kv = torch.where(
                first_previous_valid,
                kv_state[:, :ratio, :head_dim],
                torch.zeros_like(kv_state[:, :ratio, :head_dim]),
            )
            first_previous_score = torch.where(
                first_previous_valid,
                score_state[:, :ratio, :head_dim],
                torch.full_like(score_state[:, :ratio, :head_dim], float("-inf")),
            )
            previous_kv = torch.cat((first_previous_kv.unsqueeze(1), block_kv[:, :-1, :, :head_dim]), dim=1)
            previous_score = torch.cat((first_previous_score.unsqueeze(1), block_score[:, :-1, :, :head_dim]), dim=1)
            pooled_kv = torch.cat((previous_kv, block_kv[..., head_dim:]), dim=2)
            pooled_score = torch.cat((previous_score, block_score[..., head_dim:]), dim=2)
            compressed = norm(
                (pooled_kv * _stable_softmax_in_dtype(pooled_score, dim=2)).sum(dim=2).to(hidden_states.dtype)
            )
            block_starts = position_ids[:, lead : lead + full_blocks * ratio : ratio]
            compressed_positions = block_starts
            cos, sin = rotary_emb(compressed, position_ids=compressed_positions, layer_type="compress")
            compressed = self._csa_prefill_rotate(compressed.unsqueeze(1), cos, sin).squeeze(1)
            cache_positions = _nonnegative_integer_floor_div(block_starts, ratio)
            kv_cache = self._csa_prefill_scatter(kv_cache, cache_positions, compressed)
            last_slots = torch.arange(ratio, device=hidden_states.device).view(1, -1).expand(batch_size, -1)
            last_packed = torch.cat((block_kv[:, -1], block_score[:, -1]), dim=-1).to(packed_state.dtype)
            write_positions = torch.cat((last_slots, last_slots + ratio), dim=1)
            write_updates = torch.cat((last_packed, last_packed), dim=1)
            packed_state = self._csa_prefill_scatter(packed_state, write_positions, write_updates)
        return kv_cache, packed_state

    def _swa_prefill_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        position_ids: torch.Tensor,
        cache_layer: QEffSlidingCacheLayer,
    ) -> torch.Tensor:
        if not cache_layer._folded_row_cache:
            raise ValueError("SWA prefill requires the folded sliding-window cache layout.")

        batch_size, sequence_length, _ = hidden_states.shape
        cos, sin = position_embeddings[self.rope_layer_type]
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query = self.q_a_norm(self.q_a_proj(hidden_states)).to(hidden_states.dtype)
        query = self.q_b_proj(query).view(*hidden_shape).transpose(1, 2)
        query = qeff_apply_rotary_pos_emb(self.q_b_norm(query), cos, sin)
        kv = self.kv_norm(self.kv_proj(hidden_states)).to(hidden_states.dtype).view(*hidden_shape).transpose(1, 2)
        kv = qeff_apply_rotary_pos_emb(kv, cos, sin)

        offsets = torch.arange(self.sliding_window, device=hidden_states.device, dtype=position_ids.dtype).view(1, -1)
        carry_positions = position_ids[:, :1] - self.sliding_window + offsets
        carry_valid = carry_positions >= 0
        carry_slots = torch.remainder(carry_positions.clamp(min=0), self.sliding_window).to(torch.int32)
        carry_kv = ctx_gather_folded_rows(cache_layer.sliding_window_kv, carry_slots).squeeze(0).unsqueeze(1)
        carry_kv = torch.where(carry_valid.unsqueeze(1).unsqueeze(-1), carry_kv, torch.zeros_like(carry_kv))

        query_positions = position_ids.unsqueeze(-1)
        carry_query_valid = carry_valid.unsqueeze(1) & (
            (query_positions - carry_positions.unsqueeze(1)) < self.sliding_window
        )
        token_indices = torch.arange(sequence_length, device=hidden_states.device)
        in_chunk_valid = (token_indices.view(1, 1, -1) <= token_indices.view(1, -1, 1)) & (
            token_indices.view(1, -1, 1) - token_indices.view(1, 1, -1) < self.sliding_window
        )
        local_valid = torch.cat((carry_query_valid, in_chunk_valid.expand(batch_size, -1, -1)), dim=-1)
        key_states = torch.cat((carry_kv, kv), dim=2)
        attention_output, _ = self._attention_forward(query, key_states, ~local_valid.unsqueeze(1))
        attention_output = qeff_apply_rotary_pos_emb(attention_output, cos, -sin, unsqueeze_dim=2)

        cache_layer.sliding_window_kv = ctx_scatter_folded_rows(
            cache_layer.sliding_window_kv,
            torch.remainder(position_ids, self.sliding_window).to(torch.int32),
            kv.to(cache_layer.sliding_window_kv.dtype),
        )
        cache_layer.cumulative_length += sequence_length
        grouped = attention_output.reshape(batch_size, sequence_length, self.config.o_groups, -1)
        return self.o_b_proj(self.o_a_proj(grouped.to(self.o_a_proj.weight.dtype)).flatten(2))

    def _csa_prefill_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        position_ids: torch.Tensor,
        cache_layer: QEffCSACacheLayer,
    ) -> torch.Tensor:
        if self.compressor is None or not cache_layer.prefill_only:
            raise ValueError("CSA prefill requires the benchmark CSA retained-state layout.")
        batch_size, sequence_length, _ = hidden_states.shape
        ratio = self.compressor.compress_rate
        q_block_size = int(getattr(self.config, "qeff_csa_prefill_q_block_size", self.sliding_window))
        gather_sub_block_size = int(getattr(self.config, "qeff_csa_prefill_attn_gather_sub_qc", 4))
        if q_block_size < 1 or gather_sub_block_size < 1:
            raise ValueError("CSA prefill block sizes must be positive.")

        cos, sin = position_embeddings["compress"]
        q_residual = self.q_a_norm(self.q_a_proj(hidden_states)).to(hidden_states.dtype)
        q_full = (
            self.q_b_proj(q_residual).view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)
        )
        q_full = self.q_b_norm(q_full)
        q_full = self._csa_prefill_rotate(q_full, cos, sin)
        kv_full = self.kv_norm(self.kv_proj(hidden_states)).to(hidden_states.dtype)
        kv_full = self._csa_prefill_rotate(kv_full.unsqueeze(1), cos, sin).squeeze(1)

        local_kv_cache = cache_layer.local_kv_cache
        compressed_kv_cache = cache_layer.compressed_kv_cache
        indexer_kv_cache = cache_layer.indexer_kv_cache
        compressor_state = cache_layer.comp_state
        indexer_state = cache_layer.idx_state
        indexer = self.compressor.indexer
        chunk_outputs = []
        for start in range(0, sequence_length, q_block_size):
            end = min(start + q_block_size, sequence_length)
            position_chunk = position_ids[:, start:end]
            query_chunk = q_full[:, :, start:end]
            kv_chunk = kv_full[:, start:end]
            hidden_chunk = hidden_states[:, start:end]
            residual_chunk = q_residual[:, start:end]

            offsets = torch.arange(self.sliding_window, device=hidden_states.device).view(1, -1)
            carry_positions = position_chunk[:, :1] - self.sliding_window + offsets
            carry_valid = carry_positions >= 0
            carry_slots = torch.remainder(carry_positions.clamp(min=0), self.sliding_window).to(torch.long)
            carry_kv = self._csa_prefill_gather(local_kv_cache, carry_slots, carry_valid)
            query_positions = position_chunk.unsqueeze(-1)
            carry_query_valid = carry_valid.unsqueeze(1) & (
                (query_positions - carry_positions.unsqueeze(1)) < self.sliding_window
            )
            chunk_length = end - start
            query_indices = torch.arange(chunk_length, device=hidden_states.device).view(1, -1, 1)
            key_indices = torch.arange(chunk_length, device=hidden_states.device).view(1, 1, -1)
            in_chunk_valid = (
                (key_indices <= query_indices) & ((query_indices - key_indices) < self.sliding_window)
            ).expand(batch_size, -1, -1)
            local_kv_cache = self._csa_prefill_scatter(
                local_kv_cache, torch.remainder(position_chunk, self.sliding_window), kv_chunk
            )
            compressed_kv_cache, compressor_state = self._csa_prefill_update(
                hidden_chunk,
                position_chunk,
                compressed_kv_cache,
                compressor_state,
                kv_proj=self.compressor.kv_proj,
                gate_proj=self.compressor.gate_proj,
                position_bias=self.compressor.position_bias,
                norm=self.compressor.kv_norm,
                rotary_emb=self.compressor.rotary_emb,
                head_dim=self.head_dim,
                pos0=start,
            )
            indexer_kv_cache, indexer_state = self._csa_prefill_update(
                hidden_chunk,
                position_chunk,
                indexer_kv_cache,
                indexer_state,
                kv_proj=indexer.kv_proj,
                gate_proj=indexer.gate_proj,
                position_bias=indexer.position_bias,
                norm=indexer.kv_norm,
                rotary_emb=indexer.rotary_emb,
                head_dim=indexer.head_dim,
                pos0=start,
            )

            q_index = indexer.q_b_proj(residual_chunk).view(
                batch_size, chunk_length, indexer.num_heads, indexer.head_dim
            )
            q_index = self._csa_prefill_rotate(
                q_index,
                cos[:, start:end],
                sin[:, start:end],
                sequence_major=True,
            )
            index_weights = (
                indexer.scorer.weights_proj(hidden_chunk)
                * indexer.scorer.softmax_scale
                * indexer.scorer.weights_scaling
            )
            selected, selected_valid = self._csa_prefill_select_indexer_slots(
                q_index,
                index_weights,
                position_chunk,
                indexer_kv_cache,
                indexer.index_topk,
                ratio,
            )

            local_states = torch.cat((carry_kv, kv_chunk), dim=1)
            local_valid = torch.cat((carry_query_valid, in_chunk_valid), dim=-1)
            local_query = query_chunk.transpose(1, 2).reshape(batch_size, chunk_length * self.num_heads, self.head_dim)
            local_scores = torch.bmm(local_query, local_states.to(local_query.dtype).transpose(1, 2)).reshape(
                batch_size, chunk_length, self.num_heads, local_states.shape[1]
            )
            local_scores = local_scores.transpose(1, 2) * self.scaling
            local_masked_logit = local_scores[:, :, :1, :1].sum() * 0.0 - 3.0e4
            local_scores = torch.where(local_valid.unsqueeze(1), local_scores, local_masked_logit)
            attention_parts = []
            scale = query_chunk[:, :1, :1, :1].sum() * 0.0 + self.scaling
            masked_logit = scale * 0.0 - 3.0e4
            for sub_start in range(0, chunk_length, gather_sub_block_size):
                sub_end = min(sub_start + gather_sub_block_size, chunk_length)
                selected_sub = selected[:, sub_start:sub_end]
                valid_sub = selected_valid[:, sub_start:sub_end]
                selected_kv = CtxGather1DFunc.apply(
                    compressed_kv_cache, selected_sub.reshape(batch_size, -1).to(torch.int32)
                ).reshape(batch_size, sub_end - sub_start, selected_sub.shape[-1], self.head_dim)
                query_sub = query_chunk[:, :, sub_start:sub_end]
                query_sub_bmm = query_sub.permute(0, 2, 1, 3).reshape(
                    batch_size * (sub_end - sub_start), self.num_heads, self.head_dim
                )
                selected_kv_bmm = selected_kv.reshape(
                    batch_size * (sub_end - sub_start), selected_kv.shape[-2], self.head_dim
                )
                compressed_scores = torch.bmm(query_sub_bmm, selected_kv_bmm.to(query_sub_bmm.dtype).transpose(1, 2))
                compressed_scores = (
                    compressed_scores.reshape(
                        batch_size, sub_end - sub_start, self.num_heads, selected_sub.shape[-1]
                    ).permute(0, 2, 1, 3)
                    * scale
                )
                compressed_scores = torch.where(valid_sub.unsqueeze(1), compressed_scores, masked_logit)
                joint_logits = torch.cat(
                    (
                        local_scores[:, :, sub_start:sub_end],
                        self.sinks.view(1, self.num_heads, 1, 1)
                        .to(local_scores.dtype)
                        .expand(batch_size, -1, sub_end - sub_start, -1),
                        compressed_scores,
                    ),
                    dim=-1,
                )
                probabilities = F.softmax(joint_logits, dim=-1)
                local_end = local_scores.shape[-1]
                local_probabilities = (
                    probabilities[..., :local_end]
                    .permute(0, 2, 1, 3)
                    .reshape(batch_size, (sub_end - sub_start) * self.num_heads, local_end)
                    .to(local_states.dtype)
                )
                local_output = (
                    torch.bmm(local_probabilities, local_states)
                    .reshape(batch_size, sub_end - sub_start, self.num_heads, self.head_dim)
                    .transpose(1, 2)
                )
                compressed_probabilities = (
                    probabilities[..., local_end + 1 :]
                    .permute(0, 2, 1, 3)
                    .reshape(batch_size * (sub_end - sub_start), self.num_heads, selected_sub.shape[-1])
                    .to(selected_kv.dtype)
                )
                selected_values_bmm = selected_kv.reshape(
                    batch_size * (sub_end - sub_start), selected_sub.shape[-1], self.head_dim
                )
                compressed_output = (
                    torch.bmm(compressed_probabilities, selected_values_bmm)
                    .reshape(batch_size, sub_end - sub_start, self.num_heads, self.head_dim)
                    .transpose(1, 2)
                )
                attention_output = (local_output + compressed_output).to(hidden_states.dtype).transpose(1, 2)
                attention_output = self._csa_prefill_rotate(
                    attention_output,
                    cos[:, start + sub_start : start + sub_end],
                    sin[:, start + sub_start : start + sub_end],
                    inverse=True,
                    sequence_major=True,
                ).transpose(1, 2)
                attention_parts.append(attention_output)
            chunk_outputs.append(torch.cat(attention_parts, dim=2))

        cache_layer.local_kv_cache = local_kv_cache
        cache_layer.compressed_kv_cache = compressed_kv_cache
        cache_layer.indexer_kv_cache = indexer_kv_cache
        cache_layer.comp_state = compressor_state
        cache_layer.idx_state = indexer_state
        attention_output = torch.cat(chunk_outputs, dim=2).transpose(1, 2)
        grouped = attention_output.reshape(batch_size, sequence_length, self.config.o_groups, -1)
        return self.o_b_proj(self.o_a_proj(grouped.to(self.o_a_proj.weight.dtype)).flatten(2))

    def _hca_prefill_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        position_ids: torch.Tensor,
        cache_layer: QEffHCACacheLayer,
    ) -> torch.Tensor:
        if self.compressor is None or not cache_layer.prefill_only:
            raise ValueError("HCA prefill requires the benchmark HCA retained-state layout.")
        if cache_layer.uses_dp_layout or cache_layer.compressed_kv_cp != 1:
            raise NotImplementedError("HCA prefill benchmark supports only the vanilla no-DP/no-CP layout.")

        batch_size, sequence_length, _ = hidden_states.shape
        ratio = self.compressor.compress_rate
        q_block_size = int(getattr(self.config, "qeff_hca_prefill_q_block_size", self.sliding_window))
        compressed_block_size = int(getattr(self.config, "qeff_hca_prefill_comp_kv_block_size", 128))
        cos, sin = position_embeddings["compress"]

        q_residual = self.q_a_norm(self.q_a_proj(hidden_states)).to(hidden_states.dtype)
        q_full = self.q_b_proj(q_residual).view(batch_size, sequence_length, self.num_heads, self.head_dim)
        q_full = self.q_b_norm(q_full)
        q_full = self._csa_prefill_rotate(q_full, cos, sin, sequence_major=True)
        kv_full = self.kv_norm(self.kv_proj(hidden_states)).to(hidden_states.dtype)
        kv_full = self._csa_prefill_rotate(kv_full.unsqueeze(1), cos, sin).squeeze(1)

        local_kv_cache = cache_layer.sliding_window_kv
        compressed_kv_cache = cache_layer.actual_compressed_kv
        compressor_state = cache_layer.compressor_kv_buffer[:, 0]
        compressor_score_state = cache_layer.compressor_gate_buffer[:, 0]
        state_slots = torch.arange(ratio, device=hidden_states.device).view(1, -1)
        chunk_outputs = []
        for start in range(0, sequence_length, q_block_size):
            end = min(start + q_block_size, sequence_length)
            chunk_length = end - start
            position_chunk = position_ids[:, start:end]
            query_chunk = q_full[:, start:end]
            query_flat = query_chunk.reshape(batch_size, chunk_length * self.num_heads, self.head_dim)
            kv_chunk = kv_full[:, start:end]
            hidden_chunk = hidden_states[:, start:end]

            offsets = torch.arange(self.sliding_window, device=hidden_states.device).view(1, -1)
            carry_positions = position_chunk[:, :1] - self.sliding_window + offsets
            carry_valid = carry_positions >= 0
            carry_slots = torch.remainder(carry_positions.clamp(min=0), self.sliding_window)
            safe_carry_slots = torch.where(carry_valid, carry_slots, torch.zeros_like(carry_slots)).to(torch.int32)
            carry_kv = ctx_gather_blocked_kv(local_kv_cache, safe_carry_slots.unsqueeze(1))[:, 0]
            carry_kv = torch.where(carry_valid.unsqueeze(-1), carry_kv, torch.zeros_like(carry_kv))
            query_positions = position_chunk.unsqueeze(-1)
            carry_query_valid = carry_valid.unsqueeze(1) & (
                (query_positions - carry_positions.unsqueeze(1)) < self.sliding_window
            )
            token_indices = torch.arange(chunk_length, device=hidden_states.device)
            in_chunk_valid = (token_indices.view(1, 1, -1) <= token_indices.view(1, -1, 1)) & (
                token_indices.view(1, -1, 1) - token_indices.view(1, 1, -1) < self.sliding_window
            )
            in_chunk_valid = in_chunk_valid.expand(batch_size, -1, -1)
            local_kv_cache = ctx_scatter(
                local_kv_cache,
                torch.remainder(position_chunk, self.sliding_window),
                kv_chunk.to(local_kv_cache.dtype).unsqueeze(1),
            )

            kv_all = self.compressor.kv_proj(hidden_chunk).float()
            gate_all = self.compressor.gate_proj(hidden_chunk).float()
            valid_positions = position_chunk >= 0
            last_position = torch.where(valid_positions, position_chunk, -1).amax(dim=1)
            last_token_index = (valid_positions.sum(dim=1) - 1).clamp(min=0)
            last_kv = kv_all.gather(1, last_token_index.view(batch_size, 1, 1).expand(-1, 1, kv_all.shape[-1]))
            last_gate = gate_all.gather(1, last_token_index.view(batch_size, 1, 1).expand(-1, 1, gate_all.shape[-1]))
            has_valid_positions = valid_positions.any(dim=1).view(batch_size, 1, 1)
            last_kv = torch.where(has_valid_positions, last_kv, compressor_state[:, :1])
            last_gate = torch.where(has_valid_positions, last_gate, compressor_score_state[:, :1])
            slots = torch.remainder(position_chunk.clamp(min=0), ratio).to(torch.long)
            last_slot = torch.remainder(last_position.clamp(min=0), ratio).unsqueeze(1)
            slots = torch.where(valid_positions, slots, last_slot)
            kv_all = torch.where(valid_positions.unsqueeze(-1), kv_all, last_kv.expand_as(kv_all))
            gate_all = torch.where(valid_positions.unsqueeze(-1), gate_all, last_gate.expand_as(gate_all))
            compressor_state = self._csa_prefill_scatter(compressor_state, slots, kv_all.to(compressor_state.dtype))
            compressor_score_state = self._csa_prefill_scatter(
                compressor_score_state, slots, gate_all.to(compressor_score_state.dtype)
            )
            lead_full = (ratio - start % ratio) % ratio
            lead = lead_full if 0 < lead_full <= chunk_length else 0
            full_blocks = (chunk_length - lead) // ratio
            if lead > 0:
                lead_slots = slots[:, :lead]
                compressor_state = self._csa_prefill_scatter(
                    compressor_state, lead_slots, kv_all[:, :lead].to(compressor_state.dtype)
                )
                compressor_score_state = self._csa_prefill_scatter(
                    compressor_score_state, lead_slots, gate_all[:, :lead].to(compressor_score_state.dtype)
                )
                pooling_state = compressor_state.to(hidden_states.dtype)
                lead_state_valid = state_slots < (torch.remainder(position_chunk[:, :1], ratio) + lead)
                pooling_scores = torch.where(
                    lead_state_valid.unsqueeze(-1),
                    compressor_score_state + self.compressor.position_bias,
                    torch.full_like(compressor_score_state, float("-inf")),
                ).to(hidden_states.dtype)
                compressor_weights = _stable_softmax_in_dtype(pooling_scores, dim=1)
                compressed = (pooling_state * compressor_weights).sum(dim=1, keepdim=True)
                compressed = self.compressor.kv_norm(compressed.to(hidden_states.dtype))
                block_starts = position_chunk[:, :1] - torch.remainder(position_chunk[:, :1], ratio)
                compressed_positions = block_starts
                compressed_cos, compressed_sin = self.compressor.rotary_emb(
                    compressed, position_ids=compressed_positions, layer_type="compress"
                )
                compressed = self._csa_prefill_rotate(compressed.unsqueeze(1), compressed_cos, compressed_sin).squeeze(
                    1
                )
                compressed_kv_cache = ctx_scatter(
                    compressed_kv_cache,
                    _nonnegative_integer_floor_div(block_starts, ratio),
                    compressed.unsqueeze(1),
                )
            if full_blocks > 0:
                block_hidden = hidden_chunk[:, lead : lead + full_blocks * ratio].reshape(
                    batch_size, full_blocks, ratio, -1
                )
                block_kv = self.compressor.kv_proj(block_hidden)
                block_slots = (
                    torch.arange(ratio, device=hidden_states.device).view(1, 1, -1).expand(batch_size, full_blocks, -1)
                )
                block_gate = self.compressor.gate_proj(block_hidden).float()
                block_score = block_gate + F.embedding(block_slots, self.compressor.position_bias)
                compressed = self.compressor.kv_norm(
                    (block_kv * block_score.float().softmax(dim=2).to(block_kv.dtype))
                    .sum(dim=2)
                    .to(hidden_states.dtype)
                )
                compressed = self.compressor.kv_norm(
                    (block_kv * _stable_softmax_in_dtype(block_score, dim=2)).sum(dim=2).to(hidden_states.dtype)
                )
                block_starts = position_chunk[:, lead : lead + full_blocks * ratio : ratio]
                compressed_positions = block_starts
                compressed_cos, compressed_sin = self.compressor.rotary_emb(
                    compressed, position_ids=compressed_positions, layer_type="compress"
                )
                compressed = self._csa_prefill_rotate(compressed.unsqueeze(1), compressed_cos, compressed_sin).squeeze(
                    1
                )
                compressed_kv_cache = ctx_scatter(
                    compressed_kv_cache,
                    _nonnegative_integer_floor_div(block_starts, ratio).view(1, -1).expand(batch_size, -1),
                    compressed.to(compressed_kv_cache.dtype).unsqueeze(1),
                )
                last_slots = torch.arange(ratio, device=hidden_states.device).view(1, -1).expand(batch_size, -1)
                compressor_state = self._csa_prefill_scatter(
                    compressor_state, last_slots, block_kv[:, -1].to(compressor_state.dtype)
                )
                compressor_score_state = self._csa_prefill_scatter(
                    compressor_score_state, last_slots, block_gate[:, -1].to(compressor_score_state.dtype)
                )

            block_complete = (last_position >= 0) & (torch.remainder(last_position + 1, ratio) == 0)
            if full_blocks == 0 and lead == 0:
                compressed = self.compressor.kv_norm(
                    (
                        compressor_state
                        * (compressor_score_state + self.compressor.position_bias)
                        .float()
                        .softmax(dim=1)
                        .to(compressor_state.dtype)
                    )
                    .sum(dim=1, keepdim=True)
                    .to(hidden_states.dtype)
                )
                block_starts = _nonnegative_integer_floor_div(last_position.clamp(min=0), ratio) * ratio
                compressed_cos, compressed_sin = self.compressor.rotary_emb(
                    compressed, position_ids=block_starts.unsqueeze(1), layer_type="compress"
                )
                compressed = self._csa_prefill_rotate(compressed.unsqueeze(1), compressed_cos, compressed_sin).squeeze(
                    1
                )
                block_indices = _nonnegative_integer_floor_div(last_position.clamp(min=0), ratio).unsqueeze(1)
                updated_compressed_kv_cache = ctx_scatter(
                    compressed_kv_cache,
                    block_indices,
                    compressed.unsqueeze(1),
                )
                compressed_kv_cache = torch.where(
                    block_complete.view(batch_size, 1, 1, 1),
                    updated_compressed_kv_cache,
                    compressed_kv_cache,
                )

            trailing_start = lead + full_blocks * ratio
            if trailing_start < chunk_length:
                trailing_slots = slots[:, trailing_start:]
                compressor_state = self._csa_prefill_scatter(
                    compressor_state,
                    trailing_slots,
                    kv_all[:, trailing_start:].to(compressor_state.dtype),
                )
                compressor_score_state = self._csa_prefill_scatter(
                    compressor_score_state,
                    trailing_slots,
                    gate_all[:, trailing_start:].to(compressor_score_state.dtype),
                )

            local_states = torch.cat((carry_kv, kv_chunk), dim=1)
            local_valid = torch.cat((carry_query_valid, in_chunk_valid), dim=-1)
            local_scores = (
                torch.bmm(query_flat, local_states.to(query_flat.dtype).transpose(1, 2)).reshape(
                    batch_size, chunk_length, self.num_heads, local_states.shape[1]
                )
                * self.scaling
            )
            local_scores = torch.where(
                local_valid.unsqueeze(2),
                local_scores,
                -3.0e4,
            )
            sinks = self.sinks.view(1, 1, self.num_heads, 1).to(local_scores.dtype)
            causal_threshold = _nonnegative_integer_floor_div(position_chunk + 1, ratio)
            running_max = torch.maximum(local_scores.amax(dim=-1), sinks.squeeze(-1))
            local_exp = torch.exp(local_scores - running_max.unsqueeze(-1))
            running_sum = local_exp.sum(dim=-1) + torch.exp(sinks.squeeze(-1) - running_max)
            running_output = torch.bmm(
                local_exp.reshape(batch_size, chunk_length * self.num_heads, local_exp.shape[-1]).to(query_flat.dtype),
                local_states.to(query_flat.dtype),
            ).reshape(batch_size, chunk_length, self.num_heads, self.head_dim)
            slot_ids = torch.arange(compressed_kv_cache.shape[2], device=hidden_states.device)
            for compressed_start in range(0, compressed_kv_cache.shape[2], compressed_block_size):
                compressed_end = min(compressed_start + compressed_block_size, compressed_kv_cache.shape[2])
                tile_slots = slot_ids[compressed_start:compressed_end]
                tile_valid = tile_slots.view(1, 1, -1) < causal_threshold.unsqueeze(-1)
                tile_indices = tile_slots.unsqueeze(0).expand(batch_size, -1)
                safe_indices = tile_indices.to(torch.int32)
                gathered = ctx_gather_blocked_kv(compressed_kv_cache, safe_indices.unsqueeze(1))[:, 0]
                compressed_scores = (
                    torch.bmm(query_flat, gathered.to(query_flat.dtype).transpose(1, 2)).reshape(
                        batch_size, chunk_length, self.num_heads, gathered.shape[1]
                    )
                    * self.scaling
                )
                compressed_scores = torch.where(
                    tile_valid.unsqueeze(2),
                    compressed_scores,
                    -3.0e4,
                )
                tile_max = compressed_scores.amax(dim=-1)
                next_max = torch.maximum(running_max, tile_max)
                previous_scale = torch.exp(running_max - next_max)
                exp_scores = torch.exp(compressed_scores - next_max.unsqueeze(-1))
                compressed_output = torch.bmm(
                    exp_scores.reshape(batch_size, chunk_length * self.num_heads, exp_scores.shape[-1]).to(
                        query_flat.dtype
                    ),
                    gathered.to(query_flat.dtype),
                ).reshape(batch_size, chunk_length, self.num_heads, self.head_dim)
                running_output = running_output * previous_scale.unsqueeze(-1) + compressed_output
                running_sum = running_sum * previous_scale + exp_scores.sum(dim=-1)
                running_max = next_max
            safe_running_sum = torch.where(running_sum > 0, running_sum, torch.ones_like(running_sum))
            attention_output = (running_output / safe_running_sum.unsqueeze(-1)).to(hidden_states.dtype)
            attention_output = self._csa_prefill_rotate(
                attention_output, cos[:, start:end], sin[:, start:end], inverse=True, sequence_major=True
            )
            chunk_outputs.append(attention_output)

        cache_layer.sliding_window_kv = local_kv_cache
        cache_layer.actual_compressed_kv = compressed_kv_cache
        cache_layer.compressor_kv_buffer = compressor_state.unsqueeze(1)
        cache_layer.compressor_gate_buffer = compressor_score_state.unsqueeze(1)
        attention_output = torch.cat(chunk_outputs, dim=1)
        grouped = attention_output.reshape(batch_size, sequence_length, self.config.o_groups, -1)
        return self.o_b_proj(self.o_a_proj(grouped.to(self.o_a_proj.weight.dtype)).flatten(2))

    def _attention_forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        attention_mask: torch.Tensor | None,
        compressed_key: torch.Tensor | None = None,
        compressed_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = key.to(query.dtype)
        if compressed_key is not None:
            compressed_key = compressed_key.to(query.dtype)

        def repeat_key_states(states: torch.Tensor) -> torch.Tensor:
            batch, num_kv_heads, key_length, head_dim = states.shape
            states = states[:, :, None, :, :].expand(
                batch,
                num_kv_heads,
                self.num_key_value_groups,
                key_length,
                head_dim,
            )
            return states.reshape(batch, self.num_heads, key_length, head_dim)

        score_dtype = _resolve_attention_compute_dtype(self.config, query.dtype)
        key_states = repeat_key_states(key)
        attn_logits = torch.matmul(query.to(score_dtype), key_states.to(score_dtype).transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            attn_logits = torch.where(
                attention_mask,
                torch.full_like(attn_logits, MIN_MASKED_ATTENTION_VALUE, dtype=attn_logits.dtype),
                attn_logits,
            )

        sinks = self.sinks.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1).to(score_dtype)
        compressed_states = None
        compressed_logits = None
        logit_parts = [attn_logits, sinks]
        if compressed_key is not None:
            compressed_states = repeat_key_states(compressed_key)
            compressed_logits = (
                torch.matmul(query.to(score_dtype), compressed_states.to(score_dtype).transpose(2, 3)) * self.scaling
            )
            if compressed_mask is not None:
                compressed_logits = torch.where(
                    compressed_mask,
                    torch.full_like(compressed_logits, MIN_MASKED_ATTENTION_VALUE, dtype=compressed_logits.dtype),
                    compressed_logits,
                )
            logit_parts.append(compressed_logits)

        combined_logits = torch.cat(logit_parts, dim=-1)
        combined_logits = combined_logits - combined_logits.max(dim=-1, keepdim=True).values
        probabilities = _stable_softmax_in_dtype(combined_logits, dim=-1)
        probability_parts = probabilities.split(tuple(logits.shape[-1] for logits in logit_parts), dim=-1)
        attn_weights = probability_parts[0]
        attn_weights = F.dropout(
            attn_weights,
            p=0.0 if not self.training else self.attention_dropout,
            training=self.training,
        ).to(key_states.dtype)
        attn_output = torch.matmul(attn_weights, key_states)
        if compressed_states is not None:
            compressed_weights = F.dropout(
                probability_parts[2],
                p=0.0 if not self.training else self.attention_dropout,
                training=self.training,
            ).to(compressed_states.dtype)
            attn_output = attn_output + torch.matmul(compressed_weights, compressed_states)
        return attn_output.transpose(1, 2).contiguous(), attn_weights

    @staticmethod
    def _hca_cp_expand_rows(tensor: torch.Tensor, cp: int) -> torch.Tensor:
        batch_local, dp = tensor.shape[:2]
        return (
            tensor.unsqueeze(2)
            .expand(batch_local, dp, cp, *tensor.shape[2:])
            .reshape(batch_local, dp * cp, *tensor.shape[2:])
        )

    def _hca_cp_lookup_rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_local, rows, sequence_length = positions.shape
        indices = (
            (positions.to(torch.int32) + self.hca_cp_position_offset)
            .transpose(0, 1)
            .reshape(1, rows, batch_local * sequence_length)
        )
        cosine = ctx_gather_dp(self.hca_cp_cos_rows, indices)
        sine = ctx_gather_dp(self.hca_cp_sin_rows, indices)
        rotary_factor = self.config.rope_parameters["compress"].get("partial_rotary_factor", 1.0)
        head_dim = int(self.config.head_dim * rotary_factor)
        half_dim = head_dim // 2
        return (
            cosine.reshape(rows, batch_local, sequence_length, half_dim).transpose(0, 1),
            sine.reshape(rows, batch_local, sequence_length, half_dim).transpose(0, 1),
        )

    def _hca_cp_rotate_rows(
        self,
        tensor: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor:
        rotary_factor = self.config.rope_parameters["compress"].get("partial_rotary_factor", 1.0)
        rotary_dim = int(tensor.shape[-1] * rotary_factor)
        lead = tensor.shape[-1] - rotary_dim
        rope = tensor[..., lead:]
        pairs = rope.reshape(*rope.shape[:-1], rotary_dim // 2, 2)
        even = pairs[..., 0].to(cosine.dtype)
        odd = pairs[..., 1].to(cosine.dtype)
        if inverse:
            sine = -sine
        if tensor.ndim == 5:
            cosine = cosine.unsqueeze(2)
            sine = sine.unsqueeze(2)
        rotated = torch.stack((even * cosine - odd * sine, odd * cosine + even * sine), dim=-1)
        rotated = rotated.flatten(-2).to(tensor.dtype)
        if lead:
            rotated = torch.cat((tensor[..., :lead], rotated), dim=-1)
        return rotated

    def _hca_cp_rope_heads(
        self,
        tensor: torch.Tensor,
        positions: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor:
        batch_local, dp, heads, sequence_length, head_dim = tensor.shape
        cp = int(self.config.qeff_hca_attention_cp)
        if heads % cp:
            raise ValueError("HCA query heads must be divisible by qeff_hca_attention_cp.")
        rows = dp * cp
        head_rows = tensor.reshape(batch_local, rows, heads // cp, sequence_length, head_dim)
        position_rows = self._hca_cp_expand_rows(positions, cp)
        cosine, sine = self._hca_cp_lookup_rope(position_rows)
        cosine = cosine.to(device=tensor.device)
        sine = sine.to(device=tensor.device)
        rotated = self._hca_cp_rotate_rows(head_rows, cosine, sine, inverse=inverse)
        return rotated.reshape_as(tensor)

    def _hca_cp_rope_kv(self, tensor: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        cp = int(self.config.qeff_hca_attention_cp)
        head_dim = tensor.shape[-1]
        rotary_factor = self.config.rope_parameters["compress"].get("partial_rotary_factor", 1.0)
        rope_dim = int(head_dim * rotary_factor)
        position_rows = self._hca_cp_expand_rows(positions, cp)
        cosine, sine = self._hca_cp_lookup_rope(position_rows)
        cosine = cosine.to(device=tensor.device)
        sine = sine.to(device=tensor.device)
        return _cp_rope_kv_feature_shards(tensor, cosine, sine, cp, rope_dim)

    def _hca_cp_scatter_local(
        self,
        cache: torch.Tensor,
        key_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        batch_local, dp, sequence_length, _ = key_states.shape
        cp = int(self.config.qeff_hca_attention_cp)
        rows = dp * cp
        local_width = cache.shape[2]
        cp_ids = torch.arange(cp, device=positions.device, dtype=torch.int32).view(1, 1, cp, 1)
        slots = torch.remainder(positions, self.sliding_window).unsqueeze(2)
        addresses = slots - cp_ids * local_width
        valid = (addresses >= 0) & (addresses < local_width)
        safe_addresses = torch.where(valid, addresses, torch.zeros_like(addresses)).reshape(
            batch_local, rows, sequence_length
        )
        block_ids = torch.arange(batch_local, device=positions.device, dtype=torch.int32).view(batch_local, 1, 1)
        block_ids = block_ids.expand(batch_local, rows, sequence_length)
        valid = valid.reshape(batch_local, rows, sequence_length)
        block_ids = torch.where(valid, block_ids, torch.full_like(block_ids, torch.iinfo(torch.int32).max))
        updates = key_states.unsqueeze(2).expand(batch_local, dp, cp, sequence_length, key_states.shape[-1])
        updates = updates.reshape(batch_local, rows, sequence_length, key_states.shape[-1])
        return ctx_scatter_dp_masked(cache, block_ids, safe_addresses, updates.to(cache.dtype))

    def _hca_cp_compress(
        self,
        cache_layer: QEffHCACacheLayer,
        position: dict[str, torch.Tensor],
        projected_kv: torch.Tensor,
        projected_gate: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cp = int(self.config.qeff_hca_attention_cp)
        position_dp = position["position"]
        batch_local, dp, sequence_length = position_dp.shape
        kv_rows = self._hca_cp_expand_rows(projected_kv.reshape(batch_local, dp, sequence_length, self.head_dim), cp)
        score_rows = self._hca_cp_expand_rows(
            projected_gate.reshape(batch_local, dp, sequence_length, self.head_dim), cp
        )
        state_positions = self._hca_cp_expand_rows(position["offset"], cp)
        state_batch_ids = torch.arange(batch_local, device=state_positions.device, dtype=torch.int32).view(
            batch_local, 1, 1
        )
        state_batch_ids = state_batch_ids.expand(batch_local, dp * cp, sequence_length)
        cache_layer.compressor_kv_buffer = ctx_scatter_dp_masked(
            cache_layer.compressor_kv_buffer,
            state_batch_ids,
            state_positions,
            kv_rows.to(cache_layer.dtype),
        )
        cache_layer.compressor_gate_buffer = ctx_scatter_dp_masked(
            cache_layer.compressor_gate_buffer,
            state_batch_ids,
            state_positions,
            score_rows.to(cache_layer.dtype),
        )
        kv_state = cache_layer.compressor_kv_buffer.to(dtype)
        score_state = cache_layer.compressor_gate_buffer.to(dtype)
        state_slots = torch.arange(cache_layer.compression_size, device=position_dp.device).view(1, 1, -1)
        state_valid = state_slots <= position["offset"][:, :, -1:]
        kv_state = torch.where(state_valid.unsqueeze(-1), kv_state, torch.zeros_like(kv_state))
        score_state = torch.where(state_valid.unsqueeze(-1), score_state, torch.full_like(score_state, float("-inf")))
        weights = _stable_softmax_in_dtype(score_state, dim=2)
        pooled = (kv_state * weights).sum(dim=2, keepdim=True)
        pooled = self.compressor.kv_norm(pooled.to(dtype))
        compressed_positions = self._hca_cp_expand_rows(position["compressed_position"], cp)
        cosine, sine = self._hca_cp_lookup_rope(compressed_positions)
        cosine = cosine.to(device=pooled.device)
        sine = sine.to(device=pooled.device)
        pooled = self._hca_cp_rotate_rows(pooled, cosine, sine)

        cp_ids = torch.arange(cp, device=position_dp.device, dtype=torch.int32).view(1, 1, cp)
        cp_ids = cp_ids.expand(batch_local, dp, cp).reshape(batch_local, dp * cp, 1)
        owner = cp_ids == self._hca_cp_expand_rows(position["compressed_owner"], cp)
        slot = self._hca_cp_expand_rows(position["compressed_slot"], cp)
        block_ids = torch.arange(batch_local, device=position_dp.device, dtype=torch.int32).view(batch_local, 1, 1)
        block_ids = block_ids.expand(batch_local, dp * cp, sequence_length)
        block_ids = torch.where(owner, block_ids, torch.full_like(block_ids, torch.iinfo(torch.int32).max))
        cache_layer.actual_compressed_kv = ctx_scatter_dp_masked(
            cache_layer.actual_compressed_kv,
            block_ids,
            slot,
            pooled.to(cache_layer.actual_compressed_kv.dtype),
        )
        if not _is_export_capture():
            complete = position["complete"].to(torch.bool)
            completed_groups = position["group"][complete]
            if completed_groups.numel():
                cache_layer.compressor_entry_count = max(
                    cache_layer.compressor_entry_count, int(completed_groups.max().item()) + 1
                )
        return cache_layer.actual_compressed_kv, cache_layer.compressor_kv_buffer, cache_layer.compressor_gate_buffer

    def _hca_cp_attend_core(
        self,
        query: torch.Tensor,
        key_values: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_local, rows, heads, sequence_length, head_dim = query.shape
        cores = int(getattr(self.config, "qeff_hca_attention_cores", 1))
        if cores < 1 or heads % cores:
            raise ValueError("HCA query heads must be divisible by qeff_hca_attention_cores.")
        query_core = query.reshape(batch_local, rows, cores, heads // cores * sequence_length, head_dim)
        key_values = torch.where(valid.unsqueeze(-1), key_values, torch.zeros_like(key_values))
        key_values_core = key_values.unsqueeze(2).repeat(1, 1, cores, 1, 1)
        valid_core = valid.unsqueeze(2).repeat(1, 1, cores, 1)
        key_values_core = key_values_core.to(query_core.dtype)
        compute_dtype = _resolve_attention_compute_dtype(self.config, query_core.dtype)
        scores = (
            torch.matmul(query_core.to(compute_dtype), key_values_core.to(compute_dtype).transpose(-1, -2))
            * self.scaling
        )
        maxima, exponentials = _cp_attention_max_and_exp(scores, valid_core.unsqueeze(3))
        sums = exponentials.sum(dim=-1)
        outputs = torch.matmul(exponentials.to(key_values_core.dtype), key_values_core)
        return (
            maxima.view(batch_local, rows, heads, sequence_length),
            sums.view(batch_local, rows, heads, sequence_length),
            outputs.view(batch_local, rows, heads, sequence_length, head_dim),
        )

    def _hca_cp_merge_attention(
        self,
        part_max: torch.Tensor,
        part_sum: torch.Tensor,
        part_output: torch.Tensor,
    ) -> torch.Tensor:
        batch_local, _, heads, sequence_length, head_dim = part_output.shape
        dp = int(getattr(self.config, "qeff_hca_attention_dp", 1))
        cp = int(self.config.qeff_hca_attention_cp)
        batch_size = batch_local * dp
        part_max = part_max.reshape(batch_size, cp, heads, sequence_length)
        part_sum = part_sum.reshape(batch_size, cp, heads, sequence_length)
        part_output = part_output.reshape(batch_size, cp, heads, sequence_length, head_dim)
        sinks = self.sinks.view(1, heads, 1).expand(batch_size, -1, sequence_length).to(part_max.dtype)
        global_max = torch.maximum(part_max.max(dim=1).values, sinks)
        part_weights = torch.exp(part_max - global_max.unsqueeze(1))
        denominator = (part_weights * part_sum).sum(dim=1) + torch.exp(sinks - global_max)
        heads_per_owner = heads // cp
        weighted_output = (part_weights.unsqueeze(-1) * part_output).reshape(
            batch_local, dp, cp, cp, heads_per_owner, sequence_length, head_dim
        )
        owner_rows = weighted_output.permute(0, 1, 3, 2, 4, 5, 6).reshape(
            batch_local, dp * cp, cp, heads_per_owner, sequence_length, head_dim
        )
        reduce_input = owner_rows.permute(0, 1, 3, 4, 5, 2).reshape(
            batch_local, dp * cp, heads_per_owner * sequence_length * head_dim, cp
        )
        ones = torch.ones((cp, 1), dtype=reduce_input.dtype, device=reduce_input.device)
        merged = torch.matmul(reduce_input, ones).reshape(batch_size, heads, sequence_length, head_dim)
        return (merged / denominator.unsqueeze(-1)).reshape(batch_local, dp, heads, sequence_length, head_dim)

    def _hca_cp_attention(
        self,
        query: torch.Tensor,
        local_cache: torch.Tensor,
        compressed_cache: torch.Tensor,
        compressed_valid: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        batch_local, dp, heads, sequence_length, head_dim = query.shape
        cp = int(self.config.qeff_hca_attention_cp)
        rows = dp * cp
        query_rows = query.unsqueeze(2).expand(batch_local, dp, cp, heads, sequence_length, head_dim)
        query_rows = query_rows.reshape(batch_local, rows, heads, sequence_length, head_dim)
        local_slots = local_cache.shape[2]
        slot_ids = torch.arange(cp * local_slots, device=positions.device, dtype=torch.int32).view(1, 1, -1)
        local_valid = (slot_ids <= positions[:, :, -1:]).reshape(batch_local, rows, local_slots)
        key_values = torch.cat((local_cache, compressed_cache), dim=2)
        valid = torch.cat((local_valid, compressed_valid), dim=2)
        part_max, part_sum, part_output = self._hca_cp_attend_core(query_rows, key_values, valid)
        merged = self._hca_cp_merge_attention(part_max, part_sum, part_output)
        return self._hca_cp_rope_heads(merged.to(query.dtype), positions, inverse=True)

    def _hca_cp_decode_forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cache_layer: QEffHCACacheLayer,
    ) -> torch.Tensor:
        if hidden_states.shape[1] != 1:
            raise ValueError("HCA CP decode requires query length 1.")
        batch, sequence_length, _ = hidden_states.shape
        dp = cache_layer.attention_dp
        cp = int(self.config.qeff_hca_attention_cp)
        batch_local = batch // dp
        position_ids_int32 = position_ids.to(torch.int32)
        positions = position_ids_int32.reshape(batch_local, dp, sequence_length)
        group = _nonnegative_integer_floor_div(positions, cache_layer.compression_size).to(torch.int32)
        offset = torch.remainder(positions, cache_layer.compression_size).to(torch.int32)
        complete = offset == cache_layer.compression_size - 1
        metadata = {
            "position": positions,
            "group": group,
            "offset": offset,
            "complete": complete,
            "ready": group + complete.to(torch.int32),
            "compressed_owner": torch.remainder(group, cp),
            "compressed_slot": _nonnegative_integer_floor_div(group, cp).to(torch.int32),
            "compressed_position": positions + 1 - cache_layer.compression_size,
            "local_write": torch.remainder(positions, cache_layer.sliding_window).to(torch.int32),
        }

        projections = (self.q_a_proj, self.kv_proj, self.compressor.kv_proj, self.compressor.gate_proj)
        fused_weight = torch.cat(tuple(projection.weight for projection in projections), dim=0)
        fused_output = F.linear(hidden_states, fused_weight)
        q_a, local_kv, compressor_kv, compressor_gate = fused_output.split(
            tuple(projection.out_features for projection in projections), dim=-1
        )
        q_residual = self.q_a_norm(q_a)
        query = self.q_b_proj(q_residual).view(batch_local, dp, sequence_length, self.num_heads, self.head_dim)
        query = query.permute(0, 1, 3, 2, 4)
        query = self._hca_cp_rope_heads(self.q_b_norm(query), positions)
        local_kv = self.kv_norm(local_kv).reshape(batch_local, dp, sequence_length, self.head_dim)
        local_kv = self._hca_cp_rope_kv(local_kv, positions)
        cache_layer.sliding_window_kv = self._hca_cp_scatter_local(cache_layer.sliding_window_kv, local_kv, positions)

        slots = metadata["offset"].reshape(batch, sequence_length).long()
        compressor_score = compressor_gate + F.embedding(slots, self.compressor.position_bias)
        self._hca_cp_compress(
            cache_layer,
            metadata,
            compressor_kv,
            compressor_score,
            hidden_states.dtype,
        )

        rows = dp * cp
        cp_ids = torch.arange(cp, device=position_ids.device, dtype=torch.int32).view(1, 1, cp)
        cp_ids = cp_ids.expand(batch_local, dp, cp).reshape(batch_local, rows, 1)
        slot_ids = torch.arange(
            cache_layer.actual_compressed_kv.shape[2], device=position_ids.device, dtype=torch.int32
        ).view(1, 1, -1)
        compressed_global_ids = slot_ids * cp + cp_ids
        compressed_valid = compressed_global_ids < self._hca_cp_expand_rows(metadata["ready"], cp)
        attention_output = self._hca_cp_attention(
            query,
            cache_layer.sliding_window_kv,
            cache_layer.actual_compressed_kv,
            compressed_valid,
            positions,
        )
        cache_layer.cumulative_length += sequence_length
        grouped = attention_output.transpose(2, 3).reshape(batch, sequence_length, self.config.o_groups, -1)
        return self.o_b_proj(self.o_a_proj(grouped.to(self.o_a_proj.weight.dtype)).flatten(2))

    @staticmethod
    def _csa_cp_expand_rows(tensor: torch.Tensor, cp: int) -> torch.Tensor:
        batch_local, dp = tensor.shape[:2]
        return (
            tensor.unsqueeze(2)
            .expand(batch_local, dp, cp, *tensor.shape[2:])
            .reshape(batch_local, dp * cp, *tensor.shape[2:])
        )

    def _csa_cp_lookup_rope(self, positions: torch.Tensor, cp: int) -> tuple[torch.Tensor, torch.Tensor]:
        batch_local, rows, sequence_length = positions.shape
        indices = (
            (positions.to(torch.int32) + self.csa_cp_position_offset)
            .transpose(0, 1)
            .reshape(1, rows, batch_local * sequence_length)
        )
        cosine = ctx_gather_dp(getattr(self, f"csa_cp_cos_rows_{cp}"), indices)
        sine = ctx_gather_dp(getattr(self, f"csa_cp_sin_rows_{cp}"), indices)
        half_dim = cosine.shape[-1]
        return (
            cosine.reshape(rows, batch_local, sequence_length, half_dim).transpose(0, 1),
            sine.reshape(rows, batch_local, sequence_length, half_dim).transpose(0, 1),
        )

    def _csa_cp_rotate_rows(
        self,
        tensor: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor:
        rotary_dim = int(
            self.config.head_dim * self.config.rope_parameters["compress"].get("partial_rotary_factor", 1.0)
        )
        lead = tensor.shape[-1] - rotary_dim
        if lead < 0:
            raise ValueError("CSA RoPE dimension exceeds the tensor feature width.")
        rope = tensor[..., lead:]
        pairs = rope.reshape(*rope.shape[:-1], rotary_dim // 2, 2)
        even, odd = pairs[..., 0].to(cosine.dtype), pairs[..., 1].to(cosine.dtype)
        if inverse:
            sine = -sine
        if tensor.ndim == 5:
            cosine, sine = cosine.unsqueeze(2), sine.unsqueeze(2)
        rotated = torch.stack((even * cosine - odd * sine, odd * cosine + even * sine), dim=-1)
        rotated = rotated.flatten(-2).to(tensor.dtype)
        return torch.cat((tensor[..., :lead], rotated), dim=-1) if lead else rotated

    def _csa_cp_rope_heads(
        self,
        tensor: torch.Tensor,
        positions: torch.Tensor,
        cp: int,
        *,
        inverse: bool = False,
    ) -> torch.Tensor:
        batch_local, dp, heads, sequence_length, head_dim = tensor.shape
        if heads % cp:
            raise ValueError("CSA query heads must be divisible by their RoPE CP degree.")
        rows = dp * cp
        head_rows = tensor.reshape(batch_local, rows, heads // cp, sequence_length, head_dim)
        position_rows = self._csa_cp_expand_rows(positions, cp)
        cosine, sine = self._csa_cp_lookup_rope(position_rows, cp)
        cosine = cosine.to(device=tensor.device)
        sine = sine.to(device=tensor.device)
        rotated = self._csa_cp_rotate_rows(head_rows, cosine, sine, inverse=inverse)
        return rotated.reshape_as(tensor)

    def _csa_cp_rope_kv(self, tensor: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        cp = int(self.config.qeff_csa_attention_cp)
        rotary_dim = int(
            self.config.head_dim * self.config.rope_parameters["compress"].get("partial_rotary_factor", 1.0)
        )
        position_rows = self._csa_cp_expand_rows(positions, cp)
        cosine, sine = self._csa_cp_lookup_rope(position_rows, cp)
        cosine = cosine.to(device=tensor.device)
        sine = sine.to(device=tensor.device)
        return _cp_rope_kv_feature_shards(tensor, cosine, sine, cp, rotary_dim)

    def _csa_cp_position_metadata(self, position_ids: torch.Tensor, dp: int) -> dict[str, torch.Tensor]:
        ratio = self.compressor.compress_rate
        batch_local, sequence_length = position_ids.shape[0] // dp, position_ids.shape[1]
        position = position_ids.to(torch.int32).reshape(batch_local, dp, sequence_length)
        group = _nonnegative_integer_floor_div(position, ratio).to(torch.int32)
        offset = torch.remainder(position, ratio).to(torch.int32)
        complete = offset == ratio - 1
        return {
            "position": position,
            "group": group,
            "offset": offset,
            "complete": complete,
            "ready": group + complete.to(torch.int32),
            "write": ratio + offset,
            "compressed_position": group * ratio,
            "previous_valid": group > 0,
            "local_write": torch.remainder(position, self.sliding_window).to(torch.int32),
        }

    def _csa_cp_fold_metadata(self, metadata: dict[str, torch.Tensor], cp: int) -> dict[str, torch.Tensor]:
        folded = {
            name: self._csa_cp_expand_rows(metadata[name], cp)
            for name in (
                "position",
                "group",
                "offset",
                "complete",
                "ready",
                "write",
                "compressed_position",
                "previous_valid",
            )
        }
        batch_local, dp = metadata["position"].shape[:2]
        cp_ids = torch.arange(cp, device=metadata["position"].device, dtype=torch.int32)
        cp_ids = cp_ids.view(1, 1, cp, 1).expand(batch_local, dp, cp, 1).reshape(batch_local, dp * cp, 1)
        folded["cp_ids"] = cp_ids
        folded["compressed_owner"] = self._csa_cp_expand_rows(torch.remainder(metadata["group"], cp), cp)
        folded["compressed_slot"] = self._csa_cp_expand_rows(
            _nonnegative_integer_floor_div(metadata["group"], cp).to(torch.int32), cp
        )
        numerator = folded["ready"] + cp - 1 - cp_ids
        nonnegative_numerator = torch.where(numerator >= 0, numerator, torch.zeros_like(numerator))
        folded["local_limit"] = _nonnegative_integer_floor_div(nonnegative_numerator, cp)
        folded["write_valid"] = folded["complete"] & (cp_ids == folded["compressed_owner"])
        return folded

    def _csa_cp_scatter_rows(
        self,
        cache: torch.Tensor,
        positions: torch.Tensor,
        updates: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_local, rows, sequence_length = positions.shape
        block_ids = torch.arange(batch_local, device=positions.device, dtype=torch.int32).view(batch_local, 1, 1)
        block_ids = block_ids.expand(batch_local, rows, sequence_length)
        if valid is not None:
            block_ids = torch.where(valid, block_ids, torch.full_like(block_ids, torch.iinfo(torch.int32).max))
        return ctx_scatter_dp_masked(cache, block_ids, positions.to(torch.int32), updates.to(cache.dtype))

    def _csa_cp_scatter_local(
        self,
        cache: torch.Tensor,
        key_states: torch.Tensor,
        metadata: dict[str, torch.Tensor],
        cp_ids: torch.Tensor,
    ) -> torch.Tensor:
        cp = int(self.config.qeff_csa_attention_cp)
        local_width = cache.shape[2]
        slots = self._csa_cp_expand_rows(metadata["local_write"], cp)
        addresses = slots - cp_ids * local_width
        valid = (addresses >= 0) & (addresses < local_width)
        safe_addresses = torch.where(valid, addresses, torch.zeros_like(addresses))
        batch_local, dp, sequence_length, dim = key_states.shape
        updates = key_states.unsqueeze(2).expand(batch_local, dp, cp, sequence_length, dim)
        updates = updates.reshape(batch_local, dp * cp, sequence_length, dim)
        return self._csa_cp_scatter_rows(cache, safe_addresses, updates, valid)

    def _csa_cp_compress(
        self,
        cache: torch.Tensor,
        packed_state: torch.Tensor,
        projected_kv: torch.Tensor,
        projected_gate: torch.Tensor,
        row_position: dict[str, torch.Tensor],
        position_bias: torch.Tensor,
        norm: nn.Module,
        dim: int,
        cp: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ratio = self.compressor.compress_rate
        batch_local, rows = packed_state.shape[:2]
        dp = int(self.config.qeff_csa_attention_dp)
        sequence_length = projected_kv.shape[1]
        kv = self._csa_cp_expand_rows(projected_kv.reshape(batch_local, dp, sequence_length, -1), cp)
        gate = self._csa_cp_expand_rows(projected_gate.reshape(batch_local, dp, sequence_length, -1), cp)
        score = gate + F.embedding(row_position["offset"].long(), position_bias)
        packed_updates = torch.cat((kv, score), dim=-1).to(packed_state.dtype)
        packed_state = self._csa_cp_scatter_rows(packed_state, row_position["write"], packed_updates)
        kv_state, score_state = packed_state[..., : 2 * dim], packed_state[..., 2 * dim :]
        pooled_kv = torch.cat((kv_state[:, :, :ratio, :dim], kv_state[:, :, ratio:, dim:]), dim=2).to(dtype)
        pooled_score = torch.cat((score_state[:, :, :ratio, :dim], score_state[:, :, ratio:, dim:]), dim=2).to(dtype)
        previous_valid = row_position["previous_valid"].unsqueeze(-1)
        previous_kv = torch.where(previous_valid, pooled_kv[:, :, :ratio], torch.zeros_like(pooled_kv[:, :, :ratio]))
        previous_score = torch.where(
            previous_valid, pooled_score[:, :, :ratio], torch.full_like(pooled_score[:, :, :ratio], float("-inf"))
        )
        slot_offsets = torch.arange(ratio, device=packed_state.device).view(1, 1, ratio)
        current_valid = slot_offsets <= row_position["offset"]
        current_kv = torch.where(current_valid.unsqueeze(-1), pooled_kv[:, :, ratio:], 0)
        current_score = torch.where(current_valid.unsqueeze(-1), pooled_score[:, :, ratio:], float("-inf"))
        pooled_kv = torch.cat((previous_kv, current_kv), dim=2)
        pooled_score = torch.cat((previous_score, current_score), dim=2)
        pooled_weights = _stable_softmax_in_dtype(pooled_score, dim=2)
        pooled = (pooled_kv * pooled_weights).sum(dim=2, keepdim=True)
        pooled = norm(pooled.to(dtype))
        compressed_position = row_position["compressed_position"]
        cosine, sine = self._csa_cp_lookup_rope(compressed_position, cp)
        cosine = cosine.to(device=pooled.device)
        sine = sine.to(device=pooled.device)
        pooled = self._csa_cp_rotate_rows(pooled, cosine, sine)
        cache = self._csa_cp_scatter_rows(cache, row_position["compressed_slot"], pooled, row_position["write_valid"])
        current = packed_state[:, :, ratio:]
        shifted = torch.cat((current, current), dim=2)
        complete = row_position["complete"].unsqueeze(-1)
        packed_state = torch.where(complete, shifted, packed_state)
        return cache, packed_state

    def _csa_cp_indexer_inputs(
        self, q_residual: torch.Tensor, hidden: torch.Tensor, position: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indexer = self.compressor.indexer
        dp = int(self.config.qeff_csa_attention_dp)
        cp = int(self.config.qeff_csa_indexer_cp)
        batch_local, _, sequence_length = position["position"].shape
        q = (
            indexer.q_b_proj(q_residual)
            .view(batch_local, dp, sequence_length, indexer.num_heads, indexer.head_dim)
            .permute(0, 1, 3, 2, 4)
        )
        position_rows = position["position"].reshape(batch_local, dp, cp, sequence_length)[:, :, 0, :]
        q = self._csa_cp_rope_heads(q, position_rows, cp)
        q_rows = self._csa_cp_expand_rows(q, cp).permute(0, 1, 3, 2, 4)
        hidden_rows = (
            hidden.reshape(batch_local, dp, sequence_length, -1)
            .unsqueeze(2)
            .expand(batch_local, dp, cp, sequence_length, hidden.shape[-1])
            .reshape(batch_local, dp * cp, sequence_length, hidden.shape[-1])
        )
        scores = indexer.scorer.weights_proj(hidden_rows)
        scores = scores * indexer.scorer.softmax_scale * indexer.scorer.weights_scaling
        return q_rows, scores

    def _csa_cp_topk(
        self,
        q_rows: torch.Tensor,
        weights: torch.Tensor,
        indexer_cache: torch.Tensor,
        position: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        indexer = self.compressor.indexer
        dp = int(self.config.qeff_csa_attention_dp)
        cp = int(self.config.qeff_csa_indexer_cp)
        batch_local, rows, sequence_length = q_rows.shape[:3]
        local_slots = indexer_cache.shape[2]
        if indexer.index_topk > local_slots:
            raise ValueError("CSA index_topk must not exceed CP-local indexer capacity.")
        blocks = int(getattr(self.config, "qeff_csa_num_kv_blocks", 1))
        if local_slots % blocks:
            raise ValueError("CSA CP-local indexer slots must be divisible by qeff_csa_num_kv_blocks.")
        block_width = local_slots // blocks
        candidate_scores = []
        compute_dtype = _resolve_attention_compute_dtype(self.config, q_rows.dtype)
        for block in range(blocks):
            start = block * block_width
            keys = indexer_cache[:, :, start : start + block_width].to(compute_dtype)
            head_scores = torch.matmul(q_rows.to(compute_dtype), keys.unsqueeze(2).transpose(-1, -2))
            candidate_scores.append((F.relu(head_scores) * weights.to(compute_dtype).unsqueeze(-1)).sum(dim=-2))
        scores = torch.cat(candidate_scores, dim=-1)
        local_ids = torch.arange(local_slots, device=scores.device, dtype=torch.int32).view(1, 1, 1, local_slots)
        scores = scores.masked_fill(local_ids >= position["local_limit"].unsqueeze(-1), -3.0e4)
        if indexer.index_topk >= local_slots:
            local_scores = scores
            selected = local_ids.expand_as(scores)
        else:
            local_scores, selected = torch.topk(scores, k=indexer.index_topk, dim=-1)
        global_ids = selected.to(torch.int32) * cp + position["cp_ids"].unsqueeze(-1)
        local_k = indexer.index_topk
        global_scores = local_scores.reshape(batch_local, dp, cp, sequence_length, local_k)
        global_scores = global_scores.permute(0, 1, 3, 2, 4).reshape(batch_local, dp, sequence_length, cp * local_k)
        global_ids = global_ids.reshape(batch_local, dp, cp, sequence_length, local_k)
        global_ids = global_ids.permute(0, 1, 3, 2, 4).reshape(batch_local, dp, sequence_length, cp * local_k)
        if indexer.index_topk >= cp * local_k:
            return global_ids
        return torch.gather(global_ids, -1, torch.topk(global_scores, k=indexer.index_topk, dim=-1).indices)

    def _csa_cp_gather_compressed(
        self,
        cache: torch.Tensor,
        topk: torch.Tensor,
        valid: torch.Tensor,
        cp_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dp = int(self.config.qeff_csa_attention_dp)
        cp = int(self.config.qeff_csa_attention_cp)
        batch_local, _, _, dim = cache.shape
        indices = topk.to(torch.int32).reshape(batch_local, dp, -1)
        addresses = _nonnegative_integer_floor_div(indices, cp).to(torch.int32)
        owners = torch.remainder(indices, cp).to(torch.int32)
        addresses = self._csa_cp_expand_rows(addresses, cp)
        owners = self._csa_cp_expand_rows(owners, cp)
        live = self._csa_cp_expand_rows(valid.reshape(batch_local, dp, -1), cp) & (owners == cp_ids)
        safe = torch.where(live, addresses, torch.zeros_like(addresses))
        gathered = ctx_gather_dp(cache, safe)
        return torch.where(live.unsqueeze(-1), gathered, torch.zeros_like(gathered)), live

    def _csa_cp_local_kv(self, cache: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dp = int(self.config.qeff_csa_attention_dp)
        cp = int(self.config.qeff_csa_attention_cp)
        batch_local, _, _ = positions.shape
        local_width = cache.shape[2]
        slots = torch.arange(cp * local_width, device=positions.device, dtype=torch.int32).view(1, 1, -1)
        valid = slots <= positions[:, :, -1:]
        valid = valid.reshape(batch_local, dp * cp, local_width)
        return torch.where(valid.unsqueeze(-1), cache, torch.zeros_like(cache)), valid

    def _csa_cp_attention_core(
        self, query: torch.Tensor, key_values: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_local, rows, heads, sequence_length, head_dim = query.shape
        cores = int(getattr(self.config, "qeff_csa_attention_cores", 1))
        if cores < 1 or heads % cores:
            raise ValueError("CSA query heads must be divisible by qeff_csa_attention_cores.")
        query_core = query.reshape(batch_local, rows, cores, heads // cores * sequence_length, head_dim)
        key_values = torch.where(valid.unsqueeze(-1), key_values, torch.zeros_like(key_values))
        key_core = key_values.unsqueeze(2).repeat(1, 1, cores, 1, 1)
        valid_core = valid.unsqueeze(2).repeat(1, 1, cores, 1)
        key_core = key_core.to(query_core.dtype)
        compute_dtype = _resolve_attention_compute_dtype(self.config, query_core.dtype)
        scores = torch.matmul(query_core.to(compute_dtype), key_core.to(compute_dtype).transpose(-1, -2)) * self.scaling
        maxima, exponentials = _cp_attention_max_and_exp(scores, valid_core.unsqueeze(3))
        sums = exponentials.sum(dim=-1)
        outputs = torch.matmul(exponentials.to(key_core.dtype), key_core)
        return (
            maxima.reshape(batch_local, rows, heads, sequence_length),
            sums.reshape(batch_local, rows, heads, sequence_length),
            outputs.reshape(batch_local, rows, heads, sequence_length, head_dim),
        )

    def _csa_cp_merge_attention(self, maxima: torch.Tensor, sums: torch.Tensor, outputs: torch.Tensor) -> torch.Tensor:
        batch_local, _, heads, sequence_length, head_dim = outputs.shape
        dp = int(self.config.qeff_csa_attention_dp)
        cp = int(self.config.qeff_csa_attention_cp)
        batch = batch_local * dp
        maxima = maxima.reshape(batch, cp, heads, sequence_length)
        sums = sums.reshape(batch, cp, heads, sequence_length)
        outputs = outputs.reshape(batch, cp, heads, sequence_length, head_dim)
        sinks = self.sinks.view(1, heads, 1).expand(batch, -1, sequence_length).to(maxima.dtype)
        global_max = torch.maximum(maxima.max(dim=1).values, sinks)
        weights = torch.exp(maxima - global_max.unsqueeze(1))
        denominator = (weights * sums).sum(dim=1) + torch.exp(sinks - global_max)
        if heads % cp:
            raise ValueError("CSA attention heads must be divisible by qeff_csa_attention_cp.")
        heads_per_cp = heads // cp
        weighted = (weights.unsqueeze(-1) * outputs).reshape(
            batch_local, dp, cp, cp, heads_per_cp, sequence_length, head_dim
        )
        owner_rows = weighted.permute(0, 1, 3, 2, 4, 5, 6).reshape(
            batch_local, dp * cp, cp, heads_per_cp, sequence_length, head_dim
        )
        reduction = owner_rows.permute(0, 1, 3, 4, 5, 2).reshape(
            batch_local, dp * cp, heads_per_cp * sequence_length * head_dim, cp
        )
        ones = torch.ones((cp, 1), dtype=reduction.dtype, device=reduction.device)
        merged = torch.matmul(reduction, ones).reshape(batch, heads, sequence_length, head_dim)
        return (merged / denominator.unsqueeze(-1)).reshape(batch_local, dp, heads, sequence_length, head_dim)

    def _csa_cp_attention(
        self,
        query: torch.Tensor,
        local_cache: torch.Tensor,
        compressed_cache: torch.Tensor,
        topk: torch.Tensor,
        compressed_valid: torch.Tensor,
        positions: torch.Tensor,
        cp_ids: torch.Tensor,
    ) -> torch.Tensor:
        cp = int(self.config.qeff_csa_attention_cp)
        query_rows = self._csa_cp_expand_rows(query, cp)
        local_kv, local_valid = self._csa_cp_local_kv(local_cache, positions)
        compressed_kv, compressed_valid = self._csa_cp_gather_compressed(
            compressed_cache, topk, compressed_valid, cp_ids
        )
        key_values = torch.cat((local_kv, compressed_kv), dim=2)
        valid = torch.cat((local_valid, compressed_valid), dim=2)
        maxima, sums, outputs = self._csa_cp_attention_core(query_rows, key_values, valid)
        merged = self._csa_cp_merge_attention(maxima, sums, outputs)
        return self._csa_cp_rope_heads(merged.to(query.dtype), positions, cp, inverse=True)

    def _csa_cp_decode_forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cache_layer: QEffCSACacheLayer,
    ) -> torch.Tensor:
        if hidden_states.shape[1] != 1:
            raise ValueError("CSA CP decode requires query length 1.")
        batch, sequence_length, _ = hidden_states.shape
        dp = cache_layer.attention_dp
        attention_cp = cache_layer.attention_cp
        indexer_cp = cache_layer.indexer_cp
        batch_local = batch // dp
        metadata = self._csa_cp_position_metadata(position_ids, dp)
        attention_position = self._csa_cp_fold_metadata(metadata, attention_cp)
        indexer_position = (
            attention_position if attention_cp == indexer_cp else self._csa_cp_fold_metadata(metadata, indexer_cp)
        )
        q_a = self.q_a_proj(hidden_states)
        local_kv = self.kv_proj(hidden_states)
        compressor_kv = self.compressor.kv_proj(hidden_states)
        compressor_gate = self.compressor.gate_proj(hidden_states)
        indexer_kv = self.compressor.indexer.kv_proj(hidden_states)
        indexer_gate = self.compressor.indexer.gate_proj(hidden_states)
        q_residual = self.q_a_norm(q_a)
        query = self.q_b_proj(q_residual).view(batch_local, dp, sequence_length, self.num_heads, self.head_dim)
        query = query.permute(0, 1, 3, 2, 4)
        query = self._csa_cp_rope_heads(self.q_b_norm(query), metadata["position"], attention_cp)
        local_kv = self.kv_norm(local_kv).reshape(batch_local, dp, sequence_length, self.head_dim)
        local_kv = self._csa_cp_rope_kv(local_kv, metadata["position"])
        cache_layer.local_kv_cache = self._csa_cp_scatter_local(
            cache_layer.local_kv_cache, local_kv, metadata, attention_position["cp_ids"]
        )
        cache_layer.compressed_kv_cache, cache_layer.comp_state = self._csa_cp_compress(
            cache_layer.compressed_kv_cache,
            cache_layer.comp_state,
            compressor_kv,
            compressor_gate,
            attention_position,
            self.compressor.position_bias,
            self.compressor.kv_norm,
            self.head_dim,
            attention_cp,
            hidden_states.dtype,
        )
        cache_layer.indexer_kv_cache, cache_layer.idx_state = self._csa_cp_compress(
            cache_layer.indexer_kv_cache,
            cache_layer.idx_state,
            indexer_kv,
            indexer_gate,
            indexer_position,
            self.compressor.indexer.position_bias,
            self.compressor.indexer.kv_norm,
            self.compressor.indexer.head_dim,
            indexer_cp,
            hidden_states.dtype,
        )
        if not _is_export_capture():
            completed_groups = metadata["group"][metadata["complete"]]
            if completed_groups.numel():
                entry_count = int(completed_groups.max().item()) + 1
                cache_layer.compressor_entry_count = max(cache_layer.compressor_entry_count, entry_count)
                cache_layer.indexer_entry_count = max(cache_layer.indexer_entry_count, entry_count)
        q_index, indexer_weights = self._csa_cp_indexer_inputs(q_residual, hidden_states, indexer_position)
        topk = self._csa_cp_topk(q_index, indexer_weights, cache_layer.indexer_kv_cache, indexer_position)
        topk = topk.reshape(batch, sequence_length, -1)
        valid = topk < metadata["ready"].reshape(batch, sequence_length, 1)
        attention_output = self._csa_cp_attention(
            query,
            cache_layer.local_kv_cache,
            cache_layer.compressed_kv_cache,
            topk,
            valid,
            metadata["position"],
            attention_position["cp_ids"],
        )
        cache_layer.cumulative_length += sequence_length
        grouped = attention_output.transpose(2, 3).reshape(batch, sequence_length, self.config.o_groups, -1)
        return self.o_b_proj(self.o_a_proj(grouped.to(self.o_a_proj.weight.dtype)).flatten(2))

    def _csa_blocked_indexer_topk(
        self,
        q_index: torch.Tensor,
        hidden_states: torch.Tensor,
        layer: QEffCSACacheLayer,
        completed_entries: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the benchmark's CP-local core-tiled CSA indexer scorer."""
        indexer = self.compressor.indexer
        if q_index.shape[1] != 1 or hidden_states.shape[1] != 1:
            raise ValueError("CSA blocked indexer layout supports decode sequence length 1 only.")

        batch_size = q_index.shape[0]
        batch_local = batch_size // layer.attention_dp
        capacity = layer.indexer_kv_cache.shape[2]
        top_k = min(indexer.index_topk, capacity)
        if indexer.index_topk >= capacity:
            top_k_indices = torch.arange(capacity, device=q_index.device, dtype=torch.int32).view(1, 1, -1)
            top_k_indices = top_k_indices.expand(batch_local, layer.attention_dp, capacity)
            valid = top_k_indices < completed_entries.view(batch_local, layer.attention_dp, 1)
            return top_k_indices, valid

        cp = layer.indexer_cp
        slots_per_cp = capacity // cp
        num_kv_blocks = layer.indexer_num_kv_blocks
        attention_cores = layer.indexer_attention_cores
        block_width = slots_per_cp // num_kv_blocks
        tokens_per_core = block_width // attention_cores
        score_cache = layer.indexer_kv_cache.view(
            batch_local,
            layer.attention_dp,
            cp,
            slots_per_cp,
            indexer.head_dim,
        )
        prepared_q = q_index.view(
            batch_local,
            layer.attention_dp,
            q_index.shape[1],
            indexer.num_heads,
            indexer.head_dim,
        ).permute(0, 1, 3, 2, 4)
        prepared_weights = (
            indexer.scorer.weights_proj(hidden_states) * indexer.scorer.softmax_scale * indexer.scorer.weights_scaling
        ).view(
            batch_local,
            layer.attention_dp,
            hidden_states.shape[1],
            indexer.num_heads,
        )
        compute_dtype = _resolve_attention_compute_dtype(self.config, prepared_q.dtype)

        if num_kv_blocks == 1:
            blocked_cache = score_cache.view(
                batch_local,
                layer.attention_dp,
                cp,
                num_kv_blocks,
                block_width,
                indexer.head_dim,
            )
            query_blocks = prepared_q.permute(0, 1, 3, 2, 4)
            blocked_cache = blocked_cache.to(compute_dtype)
            head_scores = (
                query_blocks.to(compute_dtype).unsqueeze(2).unsqueeze(3).unsqueeze(-2)
                * blocked_cache.unsqueeze(4).unsqueeze(5)
            ).sum(dim=-1)
            scores = (
                torch.relu(head_scores) * prepared_weights.to(compute_dtype).unsqueeze(2).unsqueeze(3).unsqueeze(-1)
            ).sum(dim=-2)[:, :, :, :, 0]
            cp_ids = torch.arange(cp, device=q_index.device, dtype=torch.int64).view(1, 1, cp, 1)
            threshold = completed_entries.view(batch_local, layer.attention_dp, 1, 1)
            local_ids = torch.arange(slots_per_cp, device=q_index.device, dtype=torch.int64).view(
                1,
                1,
                1,
                num_kv_blocks,
                block_width,
            )
            global_ids = local_ids * cp + cp_ids.unsqueeze(3)
            scores = scores.masked_fill(global_ids >= threshold.unsqueeze(3), -3.0e4)
            scores = scores.reshape(batch_local, layer.attention_dp, capacity)
            global_ids = global_ids.expand(
                batch_local,
                layer.attention_dp,
                cp,
                num_kv_blocks,
                block_width,
            ).reshape(batch_local, layer.attention_dp, capacity)
            selected = torch.topk(scores, k=top_k, dim=-1)
            top_k_indices = torch.gather(global_ids, 2, selected.indices).to(torch.int32)
            valid = top_k_indices < completed_entries.view(batch_local, layer.attention_dp, 1)
            return top_k_indices, valid

        tiled_cache = score_cache.view(
            batch_local,
            layer.attention_dp,
            cp,
            num_kv_blocks,
            attention_cores,
            tokens_per_core,
            indexer.head_dim,
        )
        folded_batch = batch_local * layer.attention_dp
        raw_tile_scores = torch.einsum(
            "bhd,bcgntd->bhcgnt",
            prepared_q[:, :, :, 0].reshape(folded_batch, indexer.num_heads, indexer.head_dim).to(compute_dtype),
            tiled_cache.reshape(
                folded_batch,
                cp,
                num_kv_blocks,
                attention_cores,
                tokens_per_core,
                indexer.head_dim,
            ).to(compute_dtype),
        ).relu()
        tile_scores = (
            (
                raw_tile_scores
                * prepared_weights[:, :, 0]
                .to(compute_dtype)
                .reshape(folded_batch, indexer.num_heads)
                .unsqueeze(-1)
                .unsqueeze(-1)
                .unsqueeze(-1)
                .unsqueeze(-1)
            )
            .sum(dim=1)
            .reshape(batch_local, layer.attention_dp, cp, num_kv_blocks, attention_cores, tokens_per_core)
        )

        local_ids = torch.arange(slots_per_cp, device=q_index.device, dtype=torch.int64).view(
            1,
            1,
            1,
            num_kv_blocks,
            attention_cores,
            tokens_per_core,
        )
        cp_ids = torch.arange(cp, device=q_index.device, dtype=torch.int64).view(1, 1, cp, 1, 1, 1)
        global_ids = local_ids * cp + cp_ids
        threshold = completed_entries.view(batch_local, layer.attention_dp, 1, 1, 1, 1)
        tile_scores = tile_scores.masked_fill(global_ids >= threshold, -3.0e4)

        core_k = min(top_k, tokens_per_core)
        core_scores, core_indices = torch.topk(tile_scores, k=core_k, dim=-1)
        core_ids = torch.gather(
            local_ids.expand(
                batch_local,
                layer.attention_dp,
                cp,
                num_kv_blocks,
                attention_cores,
                tokens_per_core,
            ),
            -1,
            core_indices,
        )
        local_k = min(top_k, num_kv_blocks * attention_cores * core_k)
        local_scores, local_indices = torch.topk(
            core_scores.reshape(batch_local, layer.attention_dp, cp, -1), k=local_k, dim=-1
        )
        local_ids = torch.gather(core_ids.reshape(batch_local, layer.attention_dp, cp, -1), -1, local_indices)

        candidate_scores = local_scores.reshape(batch_local, layer.attention_dp, cp * local_k)
        candidate_local = local_ids.reshape(batch_local, layer.attention_dp, cp * local_k)
        candidate_cp = (
            torch.arange(cp, device=q_index.device, dtype=torch.int64)
            .view(1, 1, cp, 1)
            .expand(batch_local, layer.attention_dp, cp, local_k)
        )
        candidate_global = candidate_local * cp + candidate_cp.reshape(batch_local, layer.attention_dp, cp * local_k)
        global_k = min(top_k, candidate_scores.shape[-1])
        _, selected = torch.topk(candidate_scores, k=global_k, dim=-1)
        top_k_indices = torch.gather(candidate_global, 2, selected).to(torch.int32)
        valid = top_k_indices < completed_entries.view(batch_local, layer.attention_dp, 1)
        return top_k_indices, valid

    def _parallel_blocked_attention_forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        attention_mask: torch.Tensor,
        compressed_key: torch.Tensor,
        compressed_mask: torch.Tensor,
        attention_dp: int,
        compressed_parts: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run benchmark-style explicit-DP blocked attention and online-softmax merge."""
        score_dtype = _resolve_attention_compute_dtype(self.config, query.dtype)

        def partials(
            states: torch.Tensor,
            valid: torch.Tensor,
            parts: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            batch_size, _, key_length, head_dim = states.shape
            batch_local = batch_size // attention_dp
            if key_length % parts:
                raise ValueError("Attention source length must be divisible by its block count.")
            tile_size = key_length // parts
            tiled_states = states[:, 0].view(batch_local, attention_dp, parts, tile_size, head_dim)
            tiled_states = tiled_states.to(score_dtype)
            tiled_valid = valid.view(batch_local, attention_dp, parts, tile_size)
            query_dp = query.view(
                batch_local,
                attention_dp,
                query.shape[1],
                query.shape[2],
                query.shape[3],
            )
            query_folded = query_dp.reshape(batch_local, attention_dp, 1, -1, head_dim).to(score_dtype)
            scores = torch.matmul(query_folded, tiled_states.transpose(-1, -2)) * self.scaling
            scores = scores.masked_fill(~tiled_valid[:, :, :, None, :], -3.0e4)
            maximum = scores.max(dim=-1).values
            all_masked = ~tiled_valid.any(dim=-1)[:, :, :, None]
            maximum = torch.where(all_masked, torch.full_like(maximum, -3.0e4), maximum)
            exponentials = torch.exp(scores - maximum.unsqueeze(-1))
            exponentials = torch.where(
                tiled_valid[:, :, :, None, :],
                exponentials,
                torch.zeros_like(exponentials),
            )
            sums = exponentials.sum(dim=-1)
            output = torch.matmul(exponentials.to(tiled_states.dtype), tiled_states)
            sums = torch.where(all_masked, torch.zeros_like(sums), sums)
            output = torch.where(all_masked.unsqueeze(-1), torch.zeros_like(output), output)
            num_heads = query.shape[1]
            query_length = query.shape[2]
            maximum = maximum.view(batch_local, attention_dp, parts, num_heads, query_length).permute(0, 1, 3, 2, 4)
            sums = sums.view(batch_local, attention_dp, parts, num_heads, query_length).permute(0, 1, 3, 2, 4)
            output = output.view(
                batch_local,
                attention_dp,
                parts,
                num_heads,
                query_length,
                head_dim,
            ).permute(0, 1, 3, 2, 4, 5)
            return maximum, sums, output

        local_valid = ~attention_mask[:, 0, 0]
        compressed_valid = ~compressed_mask[:, 0, 0]
        local_maximum, local_sums, local_output = partials(key, local_valid, 1)
        compressed_maximum, compressed_sums, compressed_output = partials(
            compressed_key,
            compressed_valid,
            compressed_parts,
        )
        maximum = torch.cat((local_maximum, compressed_maximum), dim=3)
        sums = torch.cat((local_sums, compressed_sums), dim=3)
        output = torch.cat((local_output, compressed_output), dim=3)
        batch_local = query.shape[0] // attention_dp
        sinks = (
            self.sinks.view(1, 1, -1, 1)
            .expand(
                batch_local,
                attention_dp,
                -1,
                query.shape[-2],
            )
            .to(maximum.dtype)
        )
        global_maximum = torch.maximum(maximum.max(dim=3).values, sinks)
        weights = torch.exp(maximum - global_maximum.unsqueeze(3))
        denominator = (weights * sums).sum(dim=3) + torch.exp(sinks - global_maximum)
        attention_output = (weights.unsqueeze(-1) * output).sum(dim=3) / denominator.unsqueeze(-1)

        attention_output = attention_output.view(
            query.shape[0],
            query.shape[1],
            query.shape[2],
            query.shape[3],
        )
        key = key.to(score_dtype)
        local_scores = torch.matmul(query.to(score_dtype), key.transpose(2, 3)) * self.scaling
        local_scores = local_scores.masked_fill(attention_mask, MIN_MASKED_ATTENTION_VALUE)
        global_maximum = global_maximum.view(query.shape[0], query.shape[1], query.shape[2])
        denominator = denominator.view(query.shape[0], query.shape[1], query.shape[2])
        local_weights = torch.exp(local_scores - global_maximum.unsqueeze(-1)) / denominator.unsqueeze(-1)
        return attention_output.to(query.dtype).transpose(1, 2).contiguous(), local_weights.to(query.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]] | tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if past_key_values is not None and not isinstance(past_key_values, QEffDeepseekV4Cache):
            raise TypeError("QEffDeepseekV4Attention requires QEffDeepseekV4Cache.")
        if self.layer_type == "sliding_attention" and bool(getattr(self.config, "qeff_swa_prefill_only", False)):
            if past_key_values is None:
                raise ValueError("SWA prefill requires retained-state cache inputs.")
            layer = past_key_values.layers[self.layer_idx]
            if not isinstance(layer, QEffSlidingCacheLayer):
                raise TypeError("SWA prefill requires a QEffSlidingCacheLayer.")
            return self._swa_prefill_forward(hidden_states, position_embeddings, position_ids, layer), None
        if self.layer_type == "compressed_sparse_attention" and bool(
            getattr(self.config, "qeff_csa_prefill_only", False)
        ):
            if past_key_values is None:
                raise ValueError("CSA prefill requires retained-state cache inputs.")
            layer = past_key_values.layers[self.layer_idx]
            if not isinstance(layer, QEffCSACacheLayer):
                raise TypeError("CSA prefill requires a QEffCSACacheLayer.")
            return self._csa_prefill_forward(hidden_states, position_embeddings, position_ids, layer), None
        if self.layer_type == "heavily_compressed_attention" and bool(
            getattr(self.config, "qeff_hca_prefill_only", False)
        ):
            if past_key_values is None:
                raise ValueError("HCA prefill requires retained-state cache inputs.")
            layer = past_key_values.layers[self.layer_idx]
            if not isinstance(layer, QEffHCACacheLayer):
                raise TypeError("HCA prefill requires a QEffHCACacheLayer.")
            return self._hca_prefill_forward(hidden_states, position_embeddings, position_ids, layer), None
        if (
            self.layer_type == "heavily_compressed_attention"
            and past_key_values is not None
            and isinstance(past_key_values.layers[self.layer_idx], QEffHCACacheLayer)
            and past_key_values.layers[self.layer_idx].uses_cp_layout
        ):
            return (
                self._hca_cp_decode_forward(hidden_states, position_ids, past_key_values.layers[self.layer_idx]),
                None,
            )
        if (
            self.layer_type == "compressed_sparse_attention"
            and past_key_values is not None
            and isinstance(past_key_values.layers[self.layer_idx], QEffCSACacheLayer)
            and past_key_values.layers[self.layer_idx].uses_cp_layout
        ):
            return (
                self._csa_cp_decode_forward(hidden_states, position_ids, past_key_values.layers[self.layer_idx]),
                None,
            )
        if hidden_states.shape[1] != 1:
            raise ValueError("QEff attention is decode-only and requires query length 1.")

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        if isinstance(position_embeddings, dict):
            cos, sin = position_embeddings[self.rope_layer_type]
        else:
            cos, sin = position_embeddings

        q_residual = self.q_a_norm(self.q_a_proj(hidden_states)).to(hidden_states.dtype)
        q = self.q_b_proj(q_residual).view(*hidden_shape).transpose(1, 2)
        q = self.q_b_norm(q)
        q = qeff_apply_rotary_pos_emb(q, cos, sin)

        kv = self.kv_norm(self.kv_proj(hidden_states)).to(hidden_states.dtype).view(*hidden_shape).transpose(1, 2)
        kv = qeff_apply_rotary_pos_emb(kv, cos, sin)

        projected_kv = None
        projected_gate = None
        indexer_kv = None
        indexer_gate = None
        if self.compressor is not None:
            projected_kv = self.compressor.kv_proj(hidden_states)
            projected_gate = self.compressor.gate_proj(hidden_states)
            if self.layer_type == "compressed_sparse_attention":
                indexer_kv = self.compressor.indexer.kv_proj(hidden_states)
                indexer_gate = self.compressor.indexer.gate_proj(hidden_states)

        if past_key_values is not None:
            if not isinstance(attention_mask, torch.Tensor):
                raise ValueError("QEff cached attention requires a tensor attention_mask.")
            kv = past_key_values.update(
                kv,
                kv,
                self.layer_idx,
                {
                    "position_ids": position_ids,
                    "context_length": attention_mask.shape[-1],
                    "compressor_kv": projected_kv,
                    "compressor_gate": projected_gate,
                    "indexer_kv": indexer_kv,
                    "indexer_gate": indexer_gate,
                },
            )[0]

        block_bias = None
        compressed_kv = None
        if (
            self.compressor is not None
            and past_key_values is not None
            and self.layer_type == "heavily_compressed_attention"
        ):
            layer = past_key_values.layers[self.layer_idx]
            compressor_kv_buffer = layer.as_batch_major(layer.compressor_kv_buffer)
            compressor_gate_buffer = layer.as_batch_major(layer.compressor_gate_buffer)
            weighted_gate = compressor_gate_buffer + self.compressor.position_bias.view(
                1, 1, layer.compression_size, -1
            )
            pooling_kv = compressor_kv_buffer.to(hidden_states.dtype)
            state_slots = torch.arange(layer.compression_size, device=position_ids.device).view(1, 1, -1)
            state_valid = state_slots <= torch.remainder(position_ids, layer.compression_size).unsqueeze(-1)
            pooling_kv = torch.where(state_valid.unsqueeze(-1), pooling_kv, torch.zeros_like(pooling_kv))
            pooling_gate = torch.where(
                state_valid.unsqueeze(-1),
                weighted_gate.to(hidden_states.dtype),
                torch.full_like(weighted_gate, float("-inf"), dtype=hidden_states.dtype),
            )
            pooling_weights = _stable_softmax_in_dtype(pooling_gate, dim=2)
            compressed = self.compressor.kv_norm(torch.einsum("bhrd->bhd", pooling_kv * pooling_weights))
            entry_positions = _nonnegative_integer_floor_div(position_ids, layer.compression_size)
            rope_positions = entry_positions * layer.compression_size
            comp_cos, comp_sin = self.compressor.rotary_emb(
                compressed,
                position_ids=rope_positions,
                layer_type=self.compressor.rope_layer_type,
            )
            compressed = qeff_apply_rotary_pos_emb(compressed.unsqueeze(1), comp_cos, comp_sin).squeeze(1)
            write_mask = torch.remainder(position_ids + 1, layer.compression_size) == 0
            compressed_kv = layer.update_compressor_states(
                "compressor",
                compressed,
                entry_positions=entry_positions,
                write_mask=write_mask,
            )
            compressed_kv = layer.as_batch_major(compressed_kv)
            compressed_capacity = compressed_kv.shape[2]
            completed_entries = _nonnegative_integer_floor_div(position_ids + 1, layer.compression_size)
            entry_indices = torch.arange(
                compressed_capacity, device=compressed_kv.device, dtype=completed_entries.dtype
            )
            if layer.compressed_kv_cp > 1:
                slots_per_cp = compressed_capacity // layer.compressed_kv_cp
                entry_indices = torch.remainder(
                    entry_indices, slots_per_cp
                ) * layer.compressed_kv_cp + _nonnegative_integer_floor_div(entry_indices, slots_per_cp)
            block_bias = entry_indices.view(1, 1, 1, -1) >= completed_entries.unsqueeze(1).unsqueeze(-1)
        elif (
            self.compressor is not None
            and past_key_values is not None
            and self.layer_type == "compressed_sparse_attention"
        ):
            layer = past_key_values.layers[self.layer_idx]

            def build_csa_pingpong_compressed(
                name: str,
                kv_buffer: torch.Tensor,
                gate_buffer: torch.Tensor,
                position_bias: torch.Tensor,
                norm: nn.Module,
                rotary: DeepseekV4RotaryEmbedding,
                head_dim: int,
            ) -> torch.Tensor:
                ratio = layer.compression_size
                entry_positions = _nonnegative_integer_floor_div(position_ids, ratio)
                if layer.uses_dp_layout:
                    entry_positions_dp = layer._to_dp_layout(entry_positions).squeeze(-1).to(torch.int32)
                    slot_offsets = torch.arange(ratio, device=position_ids.device, dtype=torch.int32).view(1, 1, -1)
                    current_positions = torch.remainder(entry_positions_dp, 2).unsqueeze(-1) * ratio + slot_offsets
                    previous_positions = (1 - torch.remainder(entry_positions_dp, 2)).unsqueeze(
                        -1
                    ) * ratio + slot_offsets
                    current_kv = ctx_gather_dp(kv_buffer, current_positions)
                    current_gate = ctx_gather_dp(gate_buffer, current_positions)
                    previous_kv = ctx_gather_dp(kv_buffer, previous_positions)
                    previous_gate = ctx_gather_dp(gate_buffer, previous_positions)
                    bias = position_bias.view(1, 1, ratio, 2 * head_dim)
                    current_valid = slot_offsets <= torch.remainder(
                        layer._to_dp_layout(position_ids).squeeze(-1).to(torch.int32), ratio
                    ).unsqueeze(-1)
                    previous_valid = entry_positions_dp > 0
                    current_kv = torch.where(
                        current_valid.unsqueeze(-1),
                        current_kv[..., head_dim:],
                        torch.zeros_like(current_kv[..., head_dim:]),
                    )
                    pooled_kv = torch.cat([previous_kv[..., :head_dim], current_kv], dim=2)
                    pooled_gate = torch.cat(
                        [
                            torch.where(
                                previous_valid.unsqueeze(-1).unsqueeze(-1),
                                previous_gate[..., :head_dim] + bias[..., :head_dim],
                                torch.full_like(previous_gate[..., :head_dim], float("-inf")),
                            ),
                            torch.where(
                                current_valid.unsqueeze(-1),
                                current_gate[..., head_dim:] + bias[..., head_dim:],
                                torch.full_like(current_gate[..., head_dim:], float("-inf")),
                            ),
                        ],
                        dim=2,
                    )
                    pooled_kv = torch.cat(
                        (
                            pooled_kv[:, :, :ratio],
                            torch.where(
                                current_valid.unsqueeze(-1),
                                pooled_kv[:, :, ratio:],
                                torch.zeros_like(pooled_kv[:, :, ratio:]),
                            ),
                        ),
                        dim=2,
                    )
                    pooling_kv = pooled_kv.to(hidden_states.dtype)
                    pooling_gate = pooled_gate.to(hidden_states.dtype)
                    pooling_weights = _stable_softmax_in_dtype(pooling_gate, dim=2)
                    compressed = norm(torch.einsum("bpnd->bpd", pooling_kv * pooling_weights))
                    compressed = compressed.reshape(hidden_states.shape[0], head_dim)
                    rope_positions = entry_positions * ratio
                    comp_cos, comp_sin = rotary(
                        compressed,
                        position_ids=rope_positions,
                        layer_type=self.compressor.rope_layer_type,
                    )
                    compressed = (
                        qeff_apply_rotary_pos_emb(compressed.unsqueeze(1).unsqueeze(1), comp_cos, comp_sin)
                        .squeeze(1)
                        .squeeze(1)
                    )
                    write_mask = torch.remainder(position_ids + 1, ratio) == 0
                    return layer.update_csa_compressed_state(name, compressed, entry_positions, write_mask)
                current_bank = torch.remainder(entry_positions, 2).to(torch.int32)
                previous_bank = 1 - current_bank
                slot_offsets = torch.arange(ratio, device=position_ids.device, dtype=torch.int32).unsqueeze(0)
                current_positions = current_bank.to(torch.int32) * ratio + slot_offsets
                previous_positions = previous_bank.to(torch.int32) * ratio + slot_offsets
                current_kv = ctx_gather_blocked_kv(kv_buffer, current_positions.unsqueeze(1))[:, 0]
                current_gate = ctx_gather_blocked_kv(gate_buffer, current_positions.unsqueeze(1))[:, 0]
                previous_kv = ctx_gather_blocked_kv(kv_buffer, previous_positions.unsqueeze(1))[:, 0]
                previous_gate = ctx_gather_blocked_kv(gate_buffer, previous_positions.unsqueeze(1))[:, 0]
                bias = position_bias.view(1, ratio, 2 * head_dim)
                current_gate = current_gate + bias
                previous_gate = previous_gate + bias
                current_valid = slot_offsets.view(1, ratio) <= torch.remainder(position_ids, ratio)
                new_kv = current_kv.new_zeros((current_kv.shape[0], 2 * ratio, head_dim))
                new_gate = current_gate.new_full((current_gate.shape[0], 2 * ratio, head_dim), float("-inf"))
                new_kv[:, :ratio] = previous_kv[..., :head_dim]
                previous_valid = entry_positions > 0
                new_gate[:, :ratio] = torch.where(
                    previous_valid.unsqueeze(-1),
                    previous_gate[..., :head_dim],
                    new_gate[:, :ratio],
                )
                new_kv[:, ratio:] = torch.where(
                    current_valid.unsqueeze(-1),
                    current_kv[..., head_dim:],
                    torch.zeros_like(current_kv[..., head_dim:]),
                )
                new_gate[:, ratio:] = torch.where(
                    current_valid.unsqueeze(-1), current_gate[..., head_dim:], new_gate[:, ratio:]
                )
                pooling_kv = new_kv.to(hidden_states.dtype)
                pooling_gate = new_gate.to(hidden_states.dtype)
                pooling_weights = _stable_softmax_in_dtype(pooling_gate, dim=1)
                compressed = norm(torch.einsum("brd->bd", pooling_kv * pooling_weights))
                rope_positions = entry_positions * ratio
                comp_cos, comp_sin = rotary(
                    compressed,
                    position_ids=rope_positions,
                    layer_type=self.compressor.rope_layer_type,
                )
                compressed = (
                    qeff_apply_rotary_pos_emb(compressed.unsqueeze(1).unsqueeze(1), comp_cos, comp_sin)
                    .squeeze(1)
                    .squeeze(1)
                )
                write_mask = torch.remainder(position_ids + 1, ratio) == 0
                return layer.update_csa_compressed_state(
                    name,
                    compressed,
                    entry_positions,
                    write_mask,
                )

            compressed_kv = build_csa_pingpong_compressed(
                "compressor",
                layer.compressor_kv_state,
                layer.compressor_score_state,
                self.compressor.position_bias,
                self.compressor.kv_norm,
                self.compressor.rotary_emb,
                self.compressor.head_dim,
            )
            indexer_compressed = build_csa_pingpong_compressed(
                "indexer",
                layer.indexer_kv_state,
                layer.indexer_score_state,
                self.compressor.indexer.position_bias,
                self.compressor.indexer.kv_norm,
                self.compressor.indexer.rotary_emb,
                self.compressor.indexer.head_dim,
            )
            completed_entries = _nonnegative_integer_floor_div(position_ids + 1, layer.compression_size)
            compressed_capacity = compressed_kv.shape[2]
            entry_indices = torch.arange(
                compressed_capacity, device=compressed_kv.device, dtype=completed_entries.dtype
            )

            indexer = self.compressor.indexer
            cos_q, sin_q = indexer.rotary_emb(
                hidden_states, position_ids=position_ids, layer_type=indexer.rope_layer_type
            )
            q_index = (
                indexer.q_b_proj(q_residual)
                .view(hidden_states.shape[0], 1, indexer.num_heads, indexer.head_dim)
                .transpose(1, 2)
            )
            q_index = qeff_apply_rotary_pos_emb(q_index, cos_q, sin_q).transpose(1, 2)
            if layer.uses_blocked_indexer:
                top_k_indices, valid = self._csa_blocked_indexer_topk(
                    q_index,
                    hidden_states,
                    layer,
                    completed_entries,
                )
                safe_indices = torch.where(valid, top_k_indices, torch.zeros_like(top_k_indices)).to(torch.int32)
                gathered_compressed = ctx_gather_dp(layer.compressed_kv_cache, safe_indices)
                compressed_kv = gathered_compressed.reshape(
                    hidden_states.shape[0],
                    top_k_indices.shape[-1],
                    gathered_compressed.shape[-1],
                ).unsqueeze(1)
                valid = valid.reshape(hidden_states.shape[0], 1, -1)
            else:
                compute_dtype = _resolve_attention_compute_dtype(self.config, q_index.dtype)
                indexer_keys = indexer_compressed[:, 0].to(compute_dtype)
                indexer_query = q_index.to(compute_dtype)
                indexer_weights = indexer.scorer.weights_proj(hidden_states).to(compute_dtype)
                indexer_weights = indexer_weights * indexer.scorer.softmax_scale * indexer.scorer.weights_scaling
                head_scores = torch.matmul(indexer_query, indexer_keys.unsqueeze(1).transpose(-1, -2))
                index_scores = (F.relu(head_scores) * indexer_weights.unsqueeze(-1)).sum(dim=-2)
                future_mask = entry_indices.view(1, 1, -1) >= completed_entries.unsqueeze(-1)
                index_scores = index_scores.masked_fill(future_mask, float("-inf"))
                top_k = min(indexer.index_topk, compressed_capacity)
                top_k_indices = index_scores.topk(top_k, dim=-1).indices
                valid = top_k_indices < completed_entries.unsqueeze(-1)
                safe_indices = torch.where(valid, top_k_indices, torch.zeros_like(top_k_indices)).to(torch.int32)
                compressed_kv = ctx_gather_blocked_kv(compressed_kv, safe_indices[:, 0].unsqueeze(1))
            block_bias = ~valid[:, None, :, :]
        elif self.compressor is not None:
            compressed_kv, block_bias = self.compressor(
                hidden_states, q_residual, position_ids, past_key_values, self.layer_idx
            )

        parallel_layer = past_key_values.layers[self.layer_idx] if past_key_values is not None else None
        if (
            compressed_kv is not None
            and isinstance(parallel_layer, (QEffHCACacheLayer, QEffCSACacheLayer))
            and parallel_layer.uses_dp_layout
        ):
            compressed_parts = (
                parallel_layer.compressed_kv_cp * parallel_layer.attention_blocks
                if isinstance(parallel_layer, QEffHCACacheLayer)
                else 1
            )
            attn_output, attn_weights = self._parallel_blocked_attention_forward(
                q,
                kv,
                attention_mask,
                compressed_kv,
                block_bias,
                parallel_layer.attention_dp,
                compressed_parts,
            )
        else:
            attn_output, attn_weights = self._attention_forward(
                q,
                kv,
                attention_mask,
                compressed_kv,
                block_bias,
            )

        attn_output = qeff_apply_rotary_pos_emb(attn_output.transpose(1, 2), cos, -sin).transpose(1, 2)
        grouped = attn_output.reshape(*input_shape, self.config.o_groups, -1)
        grouped = self.o_a_proj(grouped.to(self.o_a_proj.weight.dtype)).flatten(2)
        output = self.o_b_proj(grouped)
        return output, attn_weights


class QEffDeepseekV4Cache(Cache):
    """Multi-layer fixed-capacity cache represented as tensor tuples at model I/O."""

    _HCA_STATE_NAMES = (
        "sliding_window_kv",
        "compressor_kv_buffer",
        "compressor_gate_buffer",
        "actual_compressed_kv",
    )
    _CSA_STATE_NAMES = (
        "local_kv_cache",
        "compressed_kv_cache",
        "indexer_kv_cache",
        "comp_state",
        "idx_state",
    )
    _CSA_LEGACY_SPLIT_STATE_NAMES = (
        "local_kv_cache",
        "compressed_kv_cache",
        "compressor_kv_state",
        "compressor_score_state",
        "indexer_kv_cache",
        "indexer_kv_state",
        "indexer_score_state",
    )

    def __init__(self, layers: list[CacheLayerMixin]) -> None:
        super().__init__(layers=layers)

    @staticmethod
    def _position(position_ids: torch.Tensor) -> int:
        if _is_export_capture():
            return 0
        return int(position_ids[:, 0].min().item())

    @classmethod
    def from_legacy_cache(
        cls,
        config: DeepseekV4Config,
        past_key_values: tuple[tuple[torch.Tensor, ...], ...],
        position_ids: torch.Tensor,
    ) -> "QEffDeepseekV4Cache":
        if len(past_key_values) != config.num_hidden_layers:
            raise ValueError("DeepSeek V4 cache must contain one state tuple per decoder layer.")
        cumulative_length = cls._position(position_ids)
        layers = []
        for layer_type, states in zip(config.layer_types, past_key_values):
            if layer_type == "sliding_attention":
                if len(states) != 1:
                    raise ValueError("Sliding-attention cache layers require one retained-state tensor.")
                layers.append(QEffSlidingCacheLayer(config, states[0], cumulative_length=cumulative_length))
            elif layer_type == "heavily_compressed_attention":
                if len(states) != len(cls._HCA_STATE_NAMES):
                    raise ValueError("HCA cache layers require four retained-state tensors.")
                ratio = config.compress_rates[layer_type]
                layers.append(
                    QEffHCACacheLayer(
                        config,
                        *states,
                        cumulative_length=cumulative_length,
                        compressor_entry_count=cumulative_length // ratio,
                    )
                )
            elif layer_type == "compressed_sparse_attention":
                ratio = config.compress_rates[layer_type]
                entry_count = cumulative_length // ratio
                if len(states) not in (len(cls._CSA_STATE_NAMES), len(cls._CSA_LEGACY_SPLIT_STATE_NAMES)):
                    raise ValueError(
                        "CSA cache layers require five benchmark bindings or seven legacy split-state tensors."
                    )
                layers.append(
                    QEffCSACacheLayer(
                        config,
                        *states,
                        cumulative_length=cumulative_length,
                        compressor_entry_count=entry_count,
                        indexer_entry_count=entry_count,
                    )
                )
            else:
                raise ValueError(f"Unsupported DeepSeek V4 attention layer type: {layer_type}")
        return cls(layers)

    def to_legacy_cache(self) -> tuple[tuple[torch.Tensor, ...], ...]:
        return tuple(self.get_layer_legacy_cache(layer_idx) for layer_idx in range(len(self.layers)))

    def get_layer_legacy_cache(self, layer_idx: int) -> tuple[torch.Tensor, ...]:
        layer = self.layers[layer_idx]
        if isinstance(layer, QEffSlidingCacheLayer):
            names = ("sliding_window_kv",)
        elif isinstance(layer, QEffHCACacheLayer):
            names = self._HCA_STATE_NAMES
        elif isinstance(layer, QEffCSACacheLayer):
            names = self._CSA_STATE_NAMES
        else:
            raise TypeError(f"Unsupported DeepSeek V4 cache layer: {type(layer).__name__}")
        return tuple(getattr(layer, name) for name in names)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.layers[layer_idx].update(key_states, value_states, cache_kwargs)

    @classmethod
    def get_dummy_cache(
        cls,
        config: DeepseekV4Config,
        batch_size: int,
        ctx_len: int,
        dtype: torch.dtype,
        device: torch.device | str = "cpu",
    ) -> tuple[tuple[torch.Tensor, ...], ...]:
        common = {"device": device, "dtype": dtype}
        config.qeff_sliding_folded_row_cache = True
        config.qeff_sliding_cache_ctx_len = ctx_len
        layers = []
        for layer_type in config.layer_types:
            if layer_type == "sliding_attention":
                sliding = torch.zeros(
                    1,
                    batch_size,
                    min(config.sliding_window, ctx_len),
                    config.head_dim,
                    **common,
                )
                layers.append((sliding,))
                continue
            sliding = torch.zeros(batch_size, config.num_key_value_heads, ctx_len, config.head_dim, **common)
            ratio = config.compress_rates[layer_type]
            capacity = (ctx_len + ratio - 1) // ratio
            if layer_type == "heavily_compressed_attention":
                if bool(getattr(config, "qeff_hca_prefill_only", False)):
                    layers.append(
                        (
                            torch.zeros(batch_size, 1, config.sliding_window, config.head_dim, **common),
                            torch.zeros(batch_size, 1, ratio, config.head_dim, **common),
                            torch.zeros(batch_size, 1, ratio, config.head_dim, **common),
                            torch.zeros(batch_size, 1, capacity, config.head_dim, **common),
                        )
                    )
                    continue
                attention_dp = int(getattr(config, "qeff_hca_attention_dp", 1))
                attention_cp = int(getattr(config, "qeff_hca_attention_cp", 1))
                folded_row_cache = bool(getattr(config, "qeff_hca_folded_row_cache", False))
                compressed_kv_cp = int(getattr(config, "qeff_hca_compressed_kv_cp", 1))
                attention_blocks = int(getattr(config, "qeff_hca_attn_blocks", 1))
                if attention_cp > 1:
                    if batch_size % attention_dp:
                        raise ValueError("batch_size must be divisible by qeff_hca_attention_dp.")
                    if config.num_key_value_heads != 1:
                        raise NotImplementedError("HCA CP cache layout currently requires one key/value head.")
                    if attention_cp != compressed_kv_cp:
                        raise ValueError("HCA attention CP and compressed-KV CP must match.")
                    if config.sliding_window % attention_cp:
                        raise ValueError("HCA sliding window must be divisible by qeff_hca_attention_cp.")
                    if capacity % attention_cp:
                        raise ValueError("HCA compressed-cache capacity must be divisible by qeff_hca_attention_cp.")
                    if (capacity // attention_cp) % attention_blocks:
                        raise ValueError("HCA CP-way slot count must be divisible by qeff_hca_attn_blocks.")
                    batch_local = batch_size // attention_dp
                    rows = attention_dp * attention_cp
                    layers.append(
                        (
                            torch.zeros(
                                batch_local,
                                rows,
                                config.sliding_window // attention_cp,
                                config.head_dim,
                                **common,
                            ),
                            torch.zeros(batch_local, rows, ratio, config.head_dim, **common),
                            torch.full((batch_local, rows, ratio, config.head_dim), -1.0e4, **common),
                            torch.zeros(batch_local, rows, capacity // attention_cp, config.head_dim, **common),
                        )
                    )
                    continue
                if attention_dp > 1:
                    if batch_size % attention_dp:
                        raise ValueError("batch_size must be divisible by qeff_hca_attention_dp.")
                    if config.num_key_value_heads != 1:
                        raise NotImplementedError("HCA DP cache layout currently requires one key/value head.")
                    if capacity % compressed_kv_cp:
                        raise ValueError(
                            "HCA compressed-cache capacity must be divisible by qeff_hca_compressed_kv_cp."
                        )
                    if (capacity // compressed_kv_cp) % attention_blocks:
                        raise ValueError("HCA CP-way slot count must be divisible by qeff_hca_attn_blocks.")
                    batch_local = batch_size // attention_dp
                    layers.append(
                        (
                            (
                                torch.zeros(1, batch_size, config.sliding_window, config.head_dim, **common)
                                if folded_row_cache
                                else torch.zeros(batch_local, attention_dp, ctx_len, config.head_dim, **common)
                            ),
                            torch.zeros(batch_local, attention_dp, ratio, config.head_dim, **common),
                            torch.zeros(batch_local, attention_dp, ratio, config.head_dim, **common),
                            torch.zeros(batch_local, attention_dp, capacity, config.head_dim, **common),
                        )
                    )
                    continue
                layers.append(
                    (
                        sliding,
                        torch.zeros(batch_size, 1, ratio, config.head_dim, **common),
                        torch.zeros(batch_size, 1, ratio, config.head_dim, **common),
                        torch.zeros(batch_size, 1, capacity, config.head_dim, **common),
                    )
                )
                continue
            if bool(getattr(config, "qeff_csa_prefill_only", False)):
                comp_state = torch.zeros(batch_size, 2 * ratio, 4 * config.head_dim, **common)
                idx_state = torch.zeros(batch_size, 2 * ratio, 4 * config.index_head_dim, **common)
                layers.append(
                    (
                        torch.zeros(batch_size, config.sliding_window, config.head_dim, **common),
                        torch.zeros(batch_size, capacity, config.head_dim, **common),
                        torch.zeros(batch_size, capacity, config.index_head_dim, **common),
                        comp_state,
                        idx_state,
                    )
                )
                continue
            banked = 2 * ratio
            attention_dp = int(getattr(config, "qeff_csa_attention_dp", 1))
            attention_cp = int(getattr(config, "qeff_csa_attention_cp", 1))
            indexer_cp = int(getattr(config, "qeff_csa_indexer_cp", 1))
            if attention_cp > 1:
                if attention_dp < 1 or indexer_cp < 1:
                    raise ValueError("CSA DP and CP degrees must be positive.")
                if attention_cp & (attention_cp - 1) or indexer_cp & (indexer_cp - 1):
                    raise ValueError("CSA attention and indexer CP degrees must be powers of two.")
                if batch_size % attention_dp:
                    raise ValueError("batch_size must be divisible by qeff_csa_attention_dp.")
                if config.num_key_value_heads != 1:
                    raise NotImplementedError("CSA CP cache layout currently requires one key/value head.")
                if config.sliding_window % attention_cp:
                    raise ValueError("CSA sliding window must be divisible by qeff_csa_attention_cp.")
                if capacity % attention_cp or capacity % indexer_cp:
                    raise ValueError("CSA compressed-cache capacity must be divisible by both CP degrees.")
                num_kv_blocks = int(getattr(config, "qeff_csa_num_kv_blocks", 1))
                if num_kv_blocks < 1 or (capacity // indexer_cp) % num_kv_blocks:
                    raise ValueError("CSA CP-local indexer slots must be divisible by num_kv_blocks.")
                batch_local = batch_size // attention_dp
                compressor_state = torch.zeros(
                    batch_local, attention_dp * attention_cp, banked, 4 * config.head_dim, **common
                )
                compressor_state[..., 2 * config.head_dim :].fill_(float("-inf"))
                indexer_state = torch.zeros(
                    batch_local, attention_dp * indexer_cp, banked, 4 * config.index_head_dim, **common
                )
                indexer_state[..., 2 * config.index_head_dim :].fill_(float("-inf"))
                layers.append(
                    (
                        torch.zeros(
                            batch_local,
                            attention_dp * attention_cp,
                            config.sliding_window // attention_cp,
                            config.head_dim,
                            **common,
                        ),
                        torch.zeros(
                            batch_local,
                            attention_dp * attention_cp,
                            capacity // attention_cp,
                            config.head_dim,
                            **common,
                        ),
                        torch.zeros(
                            batch_local,
                            attention_dp * indexer_cp,
                            capacity // indexer_cp,
                            config.index_head_dim,
                            **common,
                        ),
                        compressor_state,
                        indexer_state,
                    )
                )
                continue
            if attention_dp > 1:
                if batch_size % attention_dp:
                    raise ValueError("batch_size must be divisible by qeff_csa_attention_dp.")
                if config.num_key_value_heads != 1:
                    raise NotImplementedError("CSA DP cache layout currently requires one key/value head.")
                if indexer_cp < 1:
                    raise ValueError("qeff_csa_indexer_cp must be >= 1.")
                if capacity % indexer_cp:
                    raise ValueError("CSA compressed-cache capacity must be divisible by qeff_csa_indexer_cp.")
                batch_local = batch_size // attention_dp
                folded_row_cache = bool(getattr(config, "qeff_csa_folded_row_cache", False))
                comp_state = torch.zeros(batch_local, attention_dp, banked, 4 * config.head_dim, **common)
                idx_state = torch.zeros(batch_local, attention_dp, banked, 4 * config.index_head_dim, **common)
                comp_state[..., 2 * config.head_dim :].fill_(float("-inf"))
                idx_state[..., 2 * config.index_head_dim :].fill_(float("-inf"))
                layers.append(
                    (
                        (
                            torch.zeros(1, batch_size, config.sliding_window, config.head_dim, **common)
                            if folded_row_cache
                            else torch.zeros(batch_local, attention_dp, ctx_len, config.head_dim, **common)
                        ),
                        torch.zeros(batch_local, attention_dp, capacity, config.head_dim, **common),
                        torch.zeros(batch_local, attention_dp, capacity, config.index_head_dim, **common),
                        comp_state,
                        idx_state,
                    )
                )
                continue
            if indexer_cp != 1:
                raise ValueError("qeff_csa_indexer_cp requires qeff_csa_attention_dp > 1.")
            comp_state = torch.zeros(batch_size, 1, banked, 4 * config.head_dim, **common)
            idx_state = torch.zeros(batch_size, 1, banked, 4 * config.index_head_dim, **common)
            comp_state[..., 2 * config.head_dim :].fill_(float("-inf"))
            idx_state[..., 2 * config.index_head_dim :].fill_(float("-inf"))
            layers.append(
                (
                    sliding,
                    torch.zeros(batch_size, 1, capacity, config.head_dim, **common),
                    torch.zeros(batch_size, 1, capacity, config.index_head_dim, **common),
                    comp_state,
                    idx_state,
                )
            )
        return tuple(layers)


class QEffDeepseekV4Experts(DeepseekV4Experts):
    """Gather routed expert weights and evaluate them as activations with BMM."""

    def __qeff_init__(self):
        self.expert_dim = self.intermediate_dim
        self.gate_proj = nn.Parameter(self.gate_up_proj[:, : self.expert_dim, :].transpose(1, 2).detach().clone())
        self.up_proj = nn.Parameter(self.gate_up_proj[:, self.expert_dim :, :].transpose(1, 2).detach().clone())
        self.down_proj = nn.Parameter(self.down_proj.transpose(1, 2).detach().clone())
        delattr(self, "gate_up_proj")
        self.ffn_token_block_size = None
        self.ffn_weight_block_size = None

    def configure_ffn_blocking(
        self,
        mode: str = "default",
        token_block_size: int | None = None,
        weight_block_size: int | None = None,
    ) -> None:
        self.ffn_token_block_size = token_block_size if mode in {"token", "token_weight"} else None
        self.ffn_weight_block_size = weight_block_size if mode in {"weight", "token_weight"} else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        token_block_size = self.ffn_token_block_size
        if token_block_size is not None and token_block_size < hidden_states.shape[0]:
            outputs = []
            for start in range(0, hidden_states.shape[0], token_block_size):
                end = min(start + token_block_size, hidden_states.shape[0])
                outputs.append(
                    self._forward_token_tile(hidden_states[start:end], top_k_index[start:end], top_k_weights[start:end])
                )
            return torch.cat(outputs, dim=0)
        return self._forward_token_tile(hidden_states, top_k_index, top_k_weights)

    def _forward_token_tile(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        expert_in = hidden_states.unsqueeze(1).expand(-1, self.top_k, -1).contiguous().view(-1, 1, hidden_dim)
        flat_indices = top_k_index.flatten()

        if self.ffn_weight_block_size is None:
            gate_proj = self.gate_proj[flat_indices]
            up_proj = self.up_proj[flat_indices]
            down_proj = self.down_proj[flat_indices]
            gate = torch.bmm(expert_in, gate_proj)
            up = torch.bmm(expert_in, up_proj)
            gate = gate.float().clamp(max=self.limit).to(gate.dtype)
            up = up.float().clamp(min=-self.limit, max=self.limit).to(up.dtype)
            activated = self.act_fn(gate) * up
            expert_out = torch.bmm(activated, down_proj).view(num_tokens, self.top_k, hidden_dim)
        else:
            expert_out = hidden_states.new_zeros(num_tokens, self.top_k, hidden_dim)
            for start in range(0, self.expert_dim, self.ffn_weight_block_size):
                end = min(start + self.ffn_weight_block_size, self.expert_dim)
                gate_proj = self.gate_proj[:, :, start:end][flat_indices]
                up_proj = self.up_proj[:, :, start:end][flat_indices]
                down_proj = self.down_proj[:, start:end, :][flat_indices]
                gate = torch.bmm(expert_in, gate_proj)
                up = torch.bmm(expert_in, up_proj)
                gate = gate.float().clamp(max=self.limit).to(gate.dtype)
                up = up.float().clamp(min=-self.limit, max=self.limit).to(up.dtype)
                activated = self.act_fn(gate) * up
                expert_out += torch.bmm(activated, down_proj).view(num_tokens, self.top_k, hidden_dim)

        expert_out = expert_out * top_k_weights.unsqueeze(-1)
        return torch.einsum("tkh->th", expert_out)


class QEffDeepseekV4MLP(DeepseekV4MLP):
    """Shared expert MLP with compiler-supported SwiGLU bounds."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)
        gate = gate.float().clamp(max=self.limit).to(gate.dtype)
        up = up.float().clamp(min=-self.limit, max=self.limit).to(up.dtype)
        return self.down_proj(self.act_fn(gate) * up)


class QEffDeepseekV4RMSNorm(CustomRMSNormAIC):
    """DeepSeek V4 RMSNorm using QEff's dtype-preserving custom operation."""


class QEffDeepseekV4UnweightedRMSNorm(DeepseekV4UnweightedRMSNorm):
    """DeepSeek V4 unweighted RMSNorm using QEff's custom operation."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        weight = torch.ones(hidden_states.shape[-1], dtype=hidden_states.dtype, device=hidden_states.device)
        return CustomRMSNormFunc.apply(hidden_states, weight, self.eps)


def _deepseek_v4_clamped_swiglu_mlp(
    x: torch.Tensor,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    _gate_bias: torch.Tensor | None = None,
    _up_bias: torch.Tensor | None = None,
    _down_bias: torch.Tensor | None = None,
    *,
    act_fn,
    limit: float,
) -> torch.Tensor:
    gate = x @ gate_proj
    up = x @ up_proj
    gate = gate.float().clamp(max=limit).to(gate.dtype)
    up = up.float().clamp(min=-limit, max=limit).to(up.dtype)
    return (act_fn(gate) * up) @ down_proj


class QEffDeepseekV4SparseMoeBlock(DeepseekV4SparseMoeBlock):
    def __qeff_init__(self):
        self.experts.top_k = self.gate.top_k
        self._prefill_expert_parallel = False

    def configure_prefill_expert_parallel(
        self,
        *,
        enabled: bool,
        num_pipeline_stages: int | None = None,
        num_parallelized_experts: int | None = None,
        num_devices: int = 1,
        experts_per_soc: int | None = None,
        tree_reduce: bool = False,
        num_packed_chunks: int = 1,
    ) -> None:
        self._prefill_expert_parallel = enabled
        if not enabled:
            if hasattr(self, "moe_weights"):
                delattr(self, "moe_weights")
            return
        if num_pipeline_stages is None or num_parallelized_experts is None:
            raise ValueError("Expert-parallel DeepSeek V4 prefill requires a resolved expert layout.")
        canonical_weights = MoEWeights(
            gate=self.experts.gate_proj,
            up=self.experts.up_proj,
            down=self.experts.down_proj,
        )
        self.moe_weights = pack_moe_weights_for_expert_parallel(
            canonical_weights,
            num_pipeline_stages=num_pipeline_stages,
            num_parallelized_experts=num_parallelized_experts,
        )
        self.num_pipeline_stages = num_pipeline_stages
        self.num_parallelized_experts = num_parallelized_experts
        self.num_devices = num_devices
        self.experts_per_soc = experts_per_soc
        self.tree_reduce = tree_reduce
        self.expert_parallel_num_packed_chunks = num_packed_chunks

    def _prefill_moe_profile(self) -> MoEProfile:
        return MoEProfile(
            expert_mlp=lambda x, gate_proj, up_proj, down_proj, *_: _deepseek_v4_clamped_swiglu_mlp(
                x,
                gate_proj,
                up_proj,
                down_proj,
                act_fn=self.experts.act_fn,
                limit=self.experts.limit,
            )
        )

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        batch, seq_len, hidden_dim = hidden_states.shape
        flat = hidden_states.view(-1, hidden_dim)
        if self.is_hash:
            if input_ids is None:
                raise ValueError("input_ids are required for hash-routed DeepSeek V4 MoE.")
            _, weights, indices = self.gate(hidden_states, input_ids)
        else:
            _, weights, indices = self.gate(hidden_states)
        if self._prefill_expert_parallel:
            routing_weights = densify_topk(indices, weights.to(flat.dtype), self.experts.num_experts)
            routed = moe_expert_parallel(
                flat,
                routing_weights,
                self.moe_weights,
                self._prefill_moe_profile(),
                num_pipeline_stages=self.num_pipeline_stages,
                num_parallelized_experts=self.num_parallelized_experts,
                num_devices=self.num_devices,
                experts_per_soc=self.experts_per_soc,
                tree_reduce=self.tree_reduce,
                num_packed_chunks=self.expert_parallel_num_packed_chunks,
            ).view(batch, seq_len, hidden_dim)
        else:
            routed = self.experts(flat, indices, weights).view(batch, seq_len, hidden_dim)
        return routed + self.shared_experts(hidden_states)


class QEffDeepseekV4TopKRouter(DeepseekV4TopKRouter):
    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(flat, self.weight)
        scores = self.score_fn(logits.float())
        indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (torch.einsum("tk->t", weights).unsqueeze(-1) + 1e-20)
        return logits, (weights * self.routed_scaling_factor).to(flat.dtype), indices


class QEffDeepseekV4HashRouter(DeepseekV4HashRouter):
    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(flat, self.weight)
        scores = self.score_fn(logits.float())
        indices = self.tid2eid[input_ids.reshape(-1)].reshape(-1, self.top_k).long()
        weights = scores.gather(1, indices)
        weights = weights / (torch.einsum("tk->t", weights).unsqueeze(-1) + 1e-20)
        return logits, (weights * self.routed_scaling_factor).to(flat.dtype), indices


class QEffDeepseekV4HyperConnection(DeepseekV4HyperConnection):
    def forward(self, hidden_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hc = self.hc_mult
        flat = self.input_norm(hidden_streams.flatten(start_dim=2).float())
        pre_w, post_w, comb_w = F.linear(flat, self.fn.float()).split([hc, hc, hc * hc], dim=-1)
        pre_b, post_b, comb_b = self.base.split([hc, hc, hc * hc])
        pre_scale, post_scale, comb_scale = self.scale.unbind(0)

        pre = torch.sigmoid(pre_w * pre_scale + pre_b) + self.hc_eps
        post = 2 * torch.sigmoid(post_w * post_scale + post_b)
        comb_logits = comb_w.view(*comb_w.shape[:-1], hc, hc) * comb_scale + comb_b.view(hc, hc)
        comb = torch.softmax(comb_logits.float(), dim=-1) + self.hc_eps
        comb = comb / (torch.einsum("bsij->bsj", comb).unsqueeze(-2) + self.hc_eps)
        for _ in range(self.hc_sinkhorn_iters - 1):
            comb = comb / (torch.einsum("bsij->bsi", comb).unsqueeze(-1) + self.hc_eps)
            comb = comb / (torch.einsum("bsij->bsj", comb).unsqueeze(-2) + self.hc_eps)
        collapsed = torch.einsum("bsh,bshd->bsd", pre, hidden_streams.float()).to(hidden_streams.dtype)
        return post, comb, collapsed


class QEffDeepseekV4HyperHead(DeepseekV4HyperHead):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = self.input_norm(x.flatten(2).float())
        mixes = F.linear(flat, self.hc_fn.float())
        pre = torch.sigmoid(mixes * self.hc_scale.float() + self.hc_base.float()) + self.eps
        return torch.einsum("bsh,bshd->bsd", pre, x.float()).to(x.dtype)


class QEffDeepseekV4DecoderLayer(DeepseekV4DecoderLayer):
    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        dtype = hidden_states.dtype
        past_key_values = kwargs.get("past_key_values")
        post, comb, collapsed = self.attn_hc(hidden_states)
        normalized = self.input_layernorm(collapsed.to(dtype)).to(dtype)
        attn_output, _ = self.self_attn(normalized, **kwargs)
        hidden_states = post.to(dtype).unsqueeze(-1) * attn_output.unsqueeze(-2) + torch.matmul(
            comb.to(dtype).transpose(-1, -2), hidden_states
        )

        post, comb, collapsed = self.ffn_hc(hidden_states)
        normalized = self.post_attention_layernorm(collapsed.to(dtype)).to(dtype)
        mlp_output = self.mlp(normalized, input_ids=input_ids)
        hidden_states = post.to(dtype).unsqueeze(-1) * mlp_output.unsqueeze(-2) + torch.matmul(
            comb.to(dtype).transpose(-1, -2), hidden_states
        )
        prefill_cache = any(
            bool(getattr(self.self_attn.config, flag, False))
            for flag in ("qeff_swa_prefill_only", "qeff_csa_prefill_only", "qeff_hca_prefill_only")
        )
        subfunction_cache_export = InvalidIndexProvider.SUBFUNC_ENABLED and _is_export_capture()
        if not prefill_cache and not subfunction_cache_export:
            return hidden_states
        if not isinstance(past_key_values, QEffDeepseekV4Cache):
            raise TypeError("DeepSeek V4 retained-state export requires a QEff cache.")
        retained_states = past_key_values.get_layer_legacy_cache(self.self_attn.layer_idx)
        return (hidden_states, *(state.clone() for state in retained_states))


class QEffDeepseekV4Model(DeepseekV4Model):
    def __qeff_init__(self) -> None:
        rotary_device = self.embed_tokens.weight.device
        if rotary_device.type == "meta":
            rotary_device = torch.device("cpu")
        rotary_emb = QEffDeepseekV4RotaryEmbedding(
            self.config,
            device=rotary_device,
            dtype=self.embed_tokens.weight.dtype,
        )
        for layer_type in rotary_emb.layer_types:
            self.register_buffer(
                f"{layer_type}_cos_cached", getattr(rotary_emb, f"{layer_type}_cos_cached"), persistent=False
            )
            self.register_buffer(
                f"{layer_type}_sin_cached", getattr(rotary_emb, f"{layer_type}_sin_cached"), persistent=False
            )
        self.rotary_emb = nn.Identity()

    def _apply(self, fn, recurse=True):
        rope_buffer_names = tuple(name for name in self._buffers if name.endswith(("_cos_cached", "_sin_cached")))
        rope_buffers = {name: self._buffers[name] for name in rope_buffer_names}
        result = super()._apply(fn, recurse=recurse)
        for name, value in rope_buffers.items():
            self._buffers[name] = value.to(device=self._buffers[name].device, dtype=torch.float32)
        return result

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: tuple[tuple[torch.Tensor, ...], ...] | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds.")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.shape[1] != 1 and not (
            bool(getattr(self.config, "qeff_swa_prefill_only", False))
            or bool(getattr(self.config, "qeff_csa_prefill_only", False))
            or bool(getattr(self.config, "qeff_hca_prefill_only", False))
        ):
            raise ValueError("DeepSeek V4 QEff integration is decode-only and requires one token per call.")
        if position_ids is None:
            raise ValueError("DeepSeek V4 QEff integration requires explicit position_ids.")
        if past_key_values is None:
            ctx_len = attention_mask.shape[-1] if attention_mask is not None else self.config.max_seq_len_cached
            if ctx_len is None:
                raise ValueError("A cache or attention_mask is required to determine retained-state capacity.")
            past_key_values = QEffDeepseekV4Cache.get_dummy_cache(
                self.config, inputs_embeds.shape[0], ctx_len, inputs_embeds.dtype, inputs_embeds.device
            )
        cache = QEffDeepseekV4Cache.from_legacy_cache(self.config, past_key_values, position_ids)
        _, valid = _sliding_window_context_indices(position_ids, self.config.sliding_window, position_ids.device)
        causal_mask = ~valid.unsqueeze(1)
        hidden_states = inputs_embeds.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
        rope_indices = position_ids + 1
        position_embeddings = {
            layer_type: (
                getattr(self, f"{layer_type}_cos_cached")[rope_indices].to(device=inputs_embeds.device),
                getattr(self, f"{layer_type}_sin_cached")[rope_indices].to(device=inputs_embeds.device),
            )
            for layer_type in ("main", "compress")
        }
        prefill_cache = any(
            bool(getattr(self.config, flag, False))
            for flag in ("qeff_swa_prefill_only", "qeff_csa_prefill_only", "qeff_hca_prefill_only")
        )
        retained_states = list(cache.to_legacy_cache()) if prefill_cache else None
        for layer in self.layers:
            layer_output = layer(
                hidden_states,
                position_embeddings=(
                    position_embeddings if prefill_cache else position_embeddings[layer.self_attn.rope_layer_type]
                ),
                position_ids=position_ids,
                attention_mask=causal_mask,
                input_ids=input_ids,
                past_key_values=cache,
                **kwargs,
            )
            if isinstance(layer_output, tuple):
                if retained_states is None:
                    retained_states = list(cache.to_legacy_cache())
                hidden_states = layer_output[0]
                retained_states[layer.self_attn.layer_idx] = tuple(layer_output[1:])
            else:
                hidden_states = layer_output
        hidden_states = self.norm(self.hc_head(hidden_states)).to(inputs_embeds.dtype)
        return MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=(tuple(retained_states) if retained_states is not None else cache.to_legacy_cache())
            if use_cache is not False
            else None,
        )


class QEffDeepseekV4ForCausalLM(DeepseekV4ForCausalLM):
    def get_submodules_for_export(self) -> type[nn.Module]:
        return {QEffDeepseekV4DecoderLayer}

    def get_specializations(self, batch_size: int, prefill_seq_len: int, ctx_len: int, **kwargs: Any) -> list[dict]:
        del kwargs
        compressed_capacities = {
            f"compressed_ctx_len_{layer_idx}": (ctx_len + self.config.compress_rates[layer_type] - 1)
            // self.config.compress_rates[layer_type]
            for layer_idx, layer_type in enumerate(self.config.layer_types)
            if layer_type != "sliding_attention"
        }
        return [
            {
                "batch_size": batch_size,
                "seq_len": seq_len,
                "ctx_len": ctx_len,
                **compressed_capacities,
            }
            for seq_len in (prefill_seq_len, 1)
        ]

    def get_dummy_pkv_cache(self, config: DeepseekV4Config, batch_size: int, ctx_len: int):
        cache_dtype = getattr(config, "qeff_kv_cache_type", None)
        dtype = getattr(torch, cache_dtype) if cache_dtype is not None else next(self.parameters()).dtype
        return QEffDeepseekV4Cache.get_dummy_cache(config, batch_size, ctx_len, dtype)

    def get_onnx_past_key_value_names(self, layer_idx: int, layer_state: tuple[torch.Tensor, ...]) -> list[str]:
        layer_type = self.config.layer_types[layer_idx]
        if layer_type == "sliding_attention":
            state_names = ("sliding_window_kv",)
        elif layer_type == "heavily_compressed_attention":
            state_names = QEffDeepseekV4Cache._HCA_STATE_NAMES
        elif layer_type == "compressed_sparse_attention":
            state_names = (
                QEffDeepseekV4Cache._CSA_STATE_NAMES
                if len(layer_state) == len(QEffDeepseekV4Cache._CSA_STATE_NAMES)
                else QEffDeepseekV4Cache._CSA_LEGACY_SPLIT_STATE_NAMES
            )
        else:
            raise ValueError(f"Unsupported DeepSeek V4 attention layer type: {layer_type}")
        if len(layer_state) != len(state_names):
            raise ValueError(f"Layer {layer_idx} cache has {len(layer_state)} tensors; expected {len(state_names)}.")
        return [f"past_{name}.{layer_idx}" for name in state_names]

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: tuple[tuple[torch.Tensor, ...], ...] | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_router_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Any,
    ) -> MoeCausalLMOutputWithPast:
        if labels is not None:
            raise NotImplementedError("Training is not supported by the decode-only DeepSeek V4 wrapper.")
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logit_index = position_ids.to(torch.int32).argmax(dim=1, keepdim=True)
        batch_index = torch.arange(position_ids.shape[0], device=position_ids.device).view(-1, 1)
        hidden_states = outputs.last_hidden_state[batch_index, logit_index]
        logits = self.lm_head(hidden_states).float()
        return MoeCausalLMOutputWithPast(logits=logits, past_key_values=outputs.past_key_values)
