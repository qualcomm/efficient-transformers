# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# ----------------------------------------------------------------------------

"""Checkpoint preparation transforms for weight-free ONNX export.

Each transform declares a stable TRANSFORM_ID and plans grouped tasks. The
pipeline schedules those tasks under one RAM budget, while each task loads its
raw tensors, applies all compatible in-memory stages, and writes one final
output shard. Only the pipeline owns checkpoint execution and finalization.
"""

import os
import re
import shutil
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional, Tuple

import torch
from safetensors import safe_open

from QEfficient.base.checkpoint_transforms import (
    CHECKPOINT_PREPARED_SENTINEL,
    BaseCheckpointTransform,
    CheckpointPlanningContext,
    CheckpointStage,
    CheckpointTask,
    CheckpointTaskPlan,
    TaskParams,
    TensorRef,
)
from QEfficient.transformers.quantizers.quantizer_utils import blockwise_dequantize, convert_moe_packed_tensors
from QEfficient.utils.checkpoint_utils import (
    atomic_save,
    copy_checkpoint_aux_files,
    read_weight_map,
    safetensors_dtype_to_torch,
    write_index,
)
from QEfficient.utils.logging_utils import QEFFLogger

logger = QEFFLogger.get_logger("INFRA")
_SENTINEL = CHECKPOINT_PREPARED_SENTINEL
_GLM_CHECKPOINT_EXPERT_LOCK = Lock()
_GLM_ROUTER_CORRECTION_BIAS_SUFFIX = ".mlp.gate.e_score_correction_bias"


def _convert_checkpoint_tensor_dtype(key: str, tensor: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Cast checkpoint tensors without rounding GLM's source-precision router bias."""
    if tensor.is_floating_point() and key.endswith(_GLM_ROUTER_CORRECTION_BIAS_SUFFIX):
        return tensor
    return tensor.to(target_dtype) if tensor.is_floating_point() else tensor

# ---------------------------------------------------------------------------
# Canonical key mapping helpers
# ---------------------------------------------------------------------------


def build_canonical_maps(
    weight_map: Dict[str, str],
    key_remap: Dict[str, str],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Build canonical index and key translation from raw weight_map + KEY_REMAP.

    Parameters
    ----------
    weight_map
        Raw ``{actual_key: shard_file}`` from model.safetensors.index.json.
    key_remap
        ``{regex_pattern: canonical_suffix_replacement}`` declared by the
        transform class.  Empty dict means no remapping (Mixtral-style
        checkpoints already use canonical names).

    Returns
    -------
    canonical_index
        ``{canonical_key: shard_file}`` — WHERE to find each tensor.
    key_translation
        ``{canonical_key: actual_key_in_shard}`` — WHAT to ask the shard for.
        Only contains entries where the key was remapped; absent means
        canonical_key == actual_key.
    """
    canonical_index: Dict[str, str] = {}
    key_translation: Dict[str, str] = {}
    for actual_key, shard_file in weight_map.items():
        canonical_key = actual_key
        for pattern, replacement in key_remap.items():
            remapped = re.sub(pattern, replacement, actual_key)
            if remapped != actual_key:
                canonical_key = remapped
                key_translation[canonical_key] = actual_key
                break
        canonical_index[canonical_key] = shard_file
    return canonical_index, key_translation


# ---------------------------------------------------------------------------
# MoE-specific memory estimation — tied to _LayerStacker's tensor layout below,
# so it stays here rather than in the generic checkpoint_utils helpers.
# ---------------------------------------------------------------------------


def _moe_weights_prefix_from_experts_prefix(prefix: str) -> str:
    """Return the parent ``moe_weights`` prefix for a checkpoint expert prefix."""
    if prefix.endswith(".experts"):
        return prefix[: -len(".experts")] + ".moe_weights"
    return f"{prefix}.moe_weights"


def _infer_fused_gate_up_split_dim(
    gate_up_shape: Tuple[int, ...],
    down_shape: Optional[Tuple[int, ...]],
    *,
    preferred_split_dim: Optional[int] = None,
) -> int:
    """Infer whether fused gate/up uses [E,2I,H] or [E,H,2I]."""
    if len(gate_up_shape) != 3 or down_shape is None or len(down_shape) != 3:
        return preferred_split_dim if preferred_split_dim in (1, 2) else 1

    split_dim_1_match = gate_up_shape[1] == 2 * down_shape[2] and gate_up_shape[2] == down_shape[1]
    split_dim_2_match = gate_up_shape[2] == 2 * down_shape[1] and gate_up_shape[1] == down_shape[2]
    if split_dim_1_match and not split_dim_2_match:
        return 1
    if split_dim_2_match and not split_dim_1_match:
        return 2
    return preferred_split_dim if preferred_split_dim in (1, 2) else 1


def _split_fused_gate_up_to_canonical(
    gate_up: torch.Tensor,
    down_shape: Optional[Tuple[int, ...]] = None,
    *,
    interleaved: bool = False,
    preferred_split_dim: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split fused gate/up tensor into canonical gate/up [E,H,I] tensors."""
    split_dim = _infer_fused_gate_up_split_dim(
        tuple(gate_up.shape),
        down_shape,
        preferred_split_dim=preferred_split_dim,
    )
    if split_dim == 2:
        if interleaved:
            return gate_up[..., 0::2].contiguous(), gate_up[..., 1::2].contiguous()
        ffn_dim = gate_up.shape[2] // 2
        return gate_up[..., :ffn_dim].contiguous(), gate_up[..., ffn_dim:].contiguous()

    ffn_dim = gate_up.shape[1] // 2
    gate = gate_up[:, :ffn_dim, :].transpose(1, 2).contiguous()
    up = gate_up[:, ffn_dim:, :].transpose(1, 2).contiguous()
    return gate, up


def _down_to_canonical(
    down: torch.Tensor,
    gate_up_shape: Optional[Tuple[int, ...]] = None,
    *,
    preferred_split_dim: Optional[int] = None,
) -> torch.Tensor:
    """Return canonical down [E,I,H] for the fused source layout."""
    split_dim = _infer_fused_gate_up_split_dim(
        gate_up_shape or (),
        tuple(down.shape),
        preferred_split_dim=preferred_split_dim,
    )
    if split_dim == 2:
        return down.contiguous().clone()
    return down.transpose(1, 2).contiguous()


def _split_gate_up_bias(gate_up_bias: torch.Tensor, *, interleaved: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split fused gate/up bias into canonical gate/up bias [E,I] tensors."""
    if interleaved:
        return gate_up_bias[..., 0::2].contiguous(), gate_up_bias[..., 1::2].contiguous()
    ffn_dim = gate_up_bias.shape[-1] // 2
    return gate_up_bias[..., :ffn_dim].contiguous(), gate_up_bias[..., ffn_dim:].contiguous()


# ---------------------------------------------------------------------------
# Transform 1: dtype conversion only — dense model path
# ---------------------------------------------------------------------------


_KV_PROJ_RE = re.compile(r"\.self_attn\.(?:k_proj|v_proj)\.(?:weight|bias)$")


def _repeat_kv_projection_for_checkpoint(
    key: str,
    tensor: torch.Tensor,
    *,
    orig_kv_heads: int,
    num_replicate_kv_heads: int,
) -> torch.Tensor:
    """Repeat K/V projection rows per head to mirror the in-memory KV transform."""
    if tensor.shape[0] % orig_kv_heads != 0:
        raise ValueError(
            f"Cannot repeat KV checkpoint tensor {key!r}: shape={tuple(tensor.shape)}, orig_kv_heads={orig_kv_heads}"
        )
    per_head = tensor.shape[0] // orig_kv_heads
    expanded = tensor.reshape(orig_kv_heads, per_head, *tensor.shape[1:])
    expanded = torch.repeat_interleave(expanded, num_replicate_kv_heads, dim=0)
    return expanded.reshape(orig_kv_heads * num_replicate_kv_heads * per_head, *tensor.shape[1:])


class ReplicateKVHeadCheckpointTransform(BaseCheckpointTransform):
    """Plan head-wise K/V projection replication for weight-free checkpoints."""

    TRANSFORM_ID = "replicate_kv_heads_v1"

    @classmethod
    def is_applicable(cls, weight_map: Dict[str, str], **kwargs) -> bool:
        hash_params = kwargs.get("hash_params", {})
        repeat = int(hash_params.get("num_replicate_kv_heads", 1) or 1)
        orig_kv_heads = hash_params.get("orig_kv_heads")
        return (
            repeat > 1
            and isinstance(orig_kv_heads, int)
            and orig_kv_heads > 0
            and any(_KV_PROJ_RE.search(key) for key in weight_map)
        )

    @classmethod
    def plan_tasks(cls, context: CheckpointPlanningContext) -> None:
        repeat = int(context.hash_params["num_replicate_kv_heads"])
        orig_kv_heads = int(context.hash_params["orig_kv_heads"])
        by_shard: Dict[str, List[str]] = {}
        for key, shard_name in context.remaining_weight_map().items():
            if _KV_PROJ_RE.search(key):
                by_shard.setdefault(shard_name, []).append(key)

        for index, (shard_name, keys) in enumerate(sorted(by_shard.items())):
            keys = tuple(sorted(keys))
            input_refs = _task_refs(keys)
            replicated_refs = tuple(TensorRef(key, "kv_replicated") for key in keys)

            def runner(get_tensor, target_dtype, input_refs=input_refs, output_refs=replicated_refs):
                return {
                    output_ref: _repeat_kv_projection_for_checkpoint(
                        input_ref.key,
                        get_tensor(input_ref),
                        orig_kv_heads=orig_kv_heads,
                        num_replicate_kv_heads=repeat,
                    )
                    for input_ref, output_ref in zip(input_refs, output_refs)
                }

            task_plan = CheckpointTaskPlan(
                task_id=f"{cls.TRANSFORM_ID}:{shard_name}",
                input_refs=input_refs,
                source_files=(shard_name,),
                output_file=f"kv-replicated-{index:04d}.safetensors",
                estimated_peak_bytes=_estimate_task_bytes(
                    context.source_dir,
                    context.weight_map,
                    keys,
                    context.target_dtype,
                    output_copies=repeat,
                ),
                params=TaskParams(
                    cls.TRANSFORM_ID,
                    _task_values(
                        keys=keys,
                        orig_kv_heads=orig_kv_heads,
                        repeat=repeat,
                    ),
                ),
            )
            task_plan.append_stage(
                CheckpointStage(
                    stage_id="replicate_kv_heads",
                    input_refs=input_refs,
                    output_refs=replicated_refs,
                    params=TaskParams(
                        cls.TRANSFORM_ID,
                        _task_values(orig_kv_heads=orig_kv_heads, repeat=repeat),
                    ),
                    runner=runner,
                    labels=("replicate_kv_heads",),
                )
            )
            context.add_task_plan(task_plan)


class DtypeConversionCheckpointTransform(BaseCheckpointTransform):
    """Plan dense shard reuse or dtype conversion into final checkpoint shards."""

    TRANSFORM_ID = "dtype_conversion_v3"

    @classmethod
    def plan_tasks(cls, context: CheckpointPlanningContext) -> None:
        _plan_dtype_stages(cls, context)


# ---------------------------------------------------------------------------
# MiniMax-M3 dense gate/up fusion
# ---------------------------------------------------------------------------


class MiniMaxM3DenseGateUpCheckpointTransform(BaseCheckpointTransform):
    """Fuse serialized MiniMax-M3 dense gate/up weights for the live model layout."""

    TRANSFORM_ID = "minimax_m3_dense_gate_up_fusion_v1"
    _GATE_RE = re.compile(r"^(.+\.layers\.\d+\.(?:mlp|block_sparse_moe\.shared_experts))\.gate_proj\.weight$")

    @classmethod
    def is_applicable(cls, weight_map: Dict[str, str], **kwargs) -> bool:
        config = kwargs.get("config")
        model_types = {
            getattr(config, "model_type", None),
            getattr(getattr(config, "text_config", None), "model_type", None),
        }
        return bool({"minimax_m3_vl", "minimax_m3_vl_text"} & model_types) and any(
            cls._GATE_RE.match(key) for key in weight_map
        )

    @classmethod
    def plan_tasks(cls, context: CheckpointPlanningContext) -> None:
        for gate_key, gate_shard in sorted(context.weight_map.items()):
            match = cls._GATE_RE.match(gate_key)
            if match is None:
                continue

            prefix = match.group(1)
            up_key = f"{prefix}.up_proj.weight"
            if up_key not in context.weight_map:
                raise ValueError(f"MiniMax-M3 dense MLP is missing paired weight: {up_key}")

            input_keys = (gate_key, up_key)
            input_refs = _task_refs(input_keys)
            output_key = f"{prefix}.gate_up_proj.weight"
            output_ref = TensorRef(output_key, "fused")
            layer_match = re.search(r"\.layers\.(\d+)\.", prefix)
            layer_index = int(layer_match.group(1)) if layer_match else -1
            component = "shared" if prefix.endswith("block_sparse_moe.shared_experts") else "dense"
            output_file = f"minimax-gate-up-{component}-layer-{layer_index:05d}.safetensors"

            def runner(get_tensor, target_dtype, input_refs=input_refs, output_ref=output_ref):
                del target_dtype
                gate = get_tensor(input_refs[0])
                up = get_tensor(input_refs[1])
                if gate.shape != up.shape:
                    raise ValueError(
                        f"MiniMax-M3 gate/up weight shapes must match, got {tuple(gate.shape)} and {tuple(up.shape)}."
                    )
                return {output_ref: torch.cat((gate, up), dim=0).contiguous()}

            task_plan = CheckpointTaskPlan(
                task_id=f"{cls.TRANSFORM_ID}:{prefix}",
                input_refs=input_refs,
                source_files=tuple(sorted({gate_shard, context.weight_map[up_key]})),
                output_file=output_file,
                estimated_peak_bytes=_estimate_task_bytes(
                    context.source_dir,
                    context.weight_map,
                    input_keys,
                    context.target_dtype,
                ),
                params=TaskParams(
                    cls.TRANSFORM_ID,
                    _task_values(output_key=output_key, output_file=output_file),
                ),
            )
            task_plan.append_stage(
                CheckpointStage(
                    stage_id="fuse_gate_up",
                    input_refs=input_refs,
                    output_refs=(output_ref,),
                    params=TaskParams(cls.TRANSFORM_ID, _task_values(output_key=output_key)),
                    runner=runner,
                    labels=("gate_up_fusion",),
                )
            )
            context.add_task_plan(task_plan)


# ---------------------------------------------------------------------------
# Internal stacker helper for MoE layers
# ---------------------------------------------------------------------------


class _LayerStacker:
    """Accumulates per-expert tensors for one MoE layer and produces batched output."""

    def __init__(self, prefix: str, num_experts: int):
        """Create an accumulator for all experts in one MoE layer."""
        self.prefix = prefix
        self.num_experts = num_experts
        self._gate: Optional[torch.Tensor] = None
        self._up: Optional[torch.Tensor] = None
        self._down: Optional[torch.Tensor] = None

    def add(self, expert_idx: int, kind: str, tensor: torch.Tensor) -> None:
        """Add one expert projection tensor to the layer accumulator."""
        # Accept qwen3-moe names (gate_proj/up_proj/down_proj),
        # grok-1 names (linear/linear_v/linear_1),
        # and Mixtral names (w1=gate, w3=up, w2=down) — map to the same accumulators.
        if kind in ("gate_proj", "linear", "w1"):
            ffn_dim, hidden_dim = tensor.shape
            if self._gate is None:
                self._gate = torch.empty(self.num_experts, ffn_dim, hidden_dim, dtype=tensor.dtype)
            self._gate[expert_idx] = tensor
        elif kind in ("up_proj", "linear_v", "w3"):
            ffn_dim, hidden_dim = tensor.shape
            if self._up is None:
                self._up = torch.empty(self.num_experts, ffn_dim, hidden_dim, dtype=tensor.dtype)
            self._up[expert_idx] = tensor
        else:  # down_proj / linear_1 / w2 — shape is [hidden_dim, ffn_dim]
            hidden_dim, ffn_dim = tensor.shape
            if self._down is None:
                self._down = torch.empty(self.num_experts, hidden_dim, ffn_dim, dtype=tensor.dtype)
            self._down[expert_idx] = tensor

    def stack(self) -> Dict[str, torch.Tensor]:
        """Return stacked expert tensors in the derived QEff checkpoint layout."""
        # Output in the canonical layout that OptimizedMoETransform creates so
        # promote_initializers_and_build_spec finds an exact checkpoint key match.
        #   _gate [E, I, H] -> transpose(1,2) -> moe_weights.gate [E, H, I]
        #   _up   [E, I, H] -> transpose(1,2) -> moe_weights.up   [E, H, I]
        #   _down [E, H, I] -> transpose(1,2) -> moe_weights.down [E, I, H]
        moe_prefix = _moe_weights_prefix_from_experts_prefix(self.prefix)
        gate = self._gate.transpose(1, 2).contiguous()
        up = self._up.transpose(1, 2).contiguous()
        down = self._down.transpose(1, 2).contiguous()
        return {
            f"{moe_prefix}.gate": gate,  # [E, H, I]
            f"{moe_prefix}.up": up,  # [E, H, I]
            f"{moe_prefix}.down": down,  # [E, I, H]
        }


class DeepseekV4CheckpointTransform(BaseCheckpointTransform):
    """Prepare native DeepSeek-V4 checkpoints for QEff weight-free export.

    DeepSeek-V4-Flash uses a native namespace and stores routed experts in
    packed FP4 tensors.  The normal Transformers loader renames the dense
    keys and dequantizes/merges those expert tensors while loading them into
    memory.  Weight-free export needs the same result on disk so ONNX inputs
    can reference the QEff model's parameter names directly.
    """

    TRANSFORM_ID = "deepseek_v4_native_v1"
    EXPERT_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.(weight|scale)$")

    @staticmethod
    def _decode_ue8m0_scale(tensor: torch.Tensor) -> torch.Tensor:
        """Materialize UE8M0 block scales in a compiler-supported dtype."""
        ue8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
        if tensor.dtype == torch.uint8:
            return (tensor.to(torch.float32) - 127.0).exp2()
        if ue8m0_dtype is not None and tensor.dtype == ue8m0_dtype:
            return tensor.to(torch.float32)
        return tensor

    @classmethod
    def is_applicable(cls, weight_map: Dict[str, str], **kwargs) -> bool:
        """Return True for the native DeepSeek-V4 routed-expert layout."""
        return "embed.weight" in weight_map and any(cls.EXPERT_RE.match(key) for key in weight_map)

    @staticmethod
    def _rename_key(key: str, weight_map: Optional[Dict[str, str]] = None) -> str:
        """Apply the upstream DeepSeek-V4 key conversion for non-expert tensors."""
        from transformers.conversion_mapping import WeightRenaming, get_checkpoint_conversion_mapping

        renamed = key
        for transform in get_checkpoint_conversion_mapping("deepseek_v4"):
            if isinstance(transform, WeightRenaming):
                renamed, _ = transform.rename_source_key(renamed)

        if renamed.endswith(".scale") and weight_map is not None and key[: -len(".scale")] + ".weight" in weight_map:
            renamed = renamed[: -len(".scale")] + ".weight_scale_inv"
        return renamed if renamed.startswith("lm_head.") else f"model.{renamed}"

    @classmethod
    def plan_tasks(cls, context: CheckpointPlanningContext) -> None:
        """Plan native key conversion and routed-expert materialization."""
        config = context.config
        num_hidden_layers = getattr(config, "num_hidden_layers", None)
        flavour = context.hash_params.get("moe_prefill_flavour", "none")
        flavour = getattr(flavour, "value", flavour)
        expert_parallel = flavour == "expert_parallel"
        num_pipeline_stages = context.hash_params.get("moe_prefill_num_pipeline_stages") if expert_parallel else None
        num_parallelized_experts = (
            context.hash_params.get("moe_prefill_num_parallelized_experts") if expert_parallel else None
        )
        if expert_parallel and (num_pipeline_stages is None or num_parallelized_experts is None):
            raise ValueError(
                "DeepSeek V4 expert-parallel checkpoint packing requires pipeline stages and parallelized experts."
            )
        if num_pipeline_stages is not None:
            num_pipeline_stages = int(num_pipeline_stages)
            num_parallelized_experts = int(num_parallelized_experts)

        expert_entries: Dict[Tuple[int, int, str], Dict[str, str]] = {}
        base_entries: Dict[str, str] = {}
        excluded_by_reason: Dict[str, list[str]] = {}

        def exclude(key: str, reason: str) -> None:
            excluded_by_reason.setdefault(reason, []).append(key)

        for key, shard_name in context.weight_map.items():
            expert_match = cls.EXPERT_RE.match(key)
            if expert_match:
                layer_idx, expert_idx, projection, tensor_kind = expert_match.groups()
                layer_idx = int(layer_idx)
                if num_hidden_layers is not None and layer_idx >= num_hidden_layers:
                    exclude(key, "outside configured DeepSeek V4 layer range")
                else:
                    expert_entries.setdefault((layer_idx, int(expert_idx), projection), {})[tensor_kind] = key
                continue

            layer_match = re.match(r"^layers\.(\d+)\.", key)
            if layer_match and num_hidden_layers is not None and int(layer_match.group(1)) >= num_hidden_layers:
                exclude(key, "outside configured DeepSeek V4 layer range")
                continue
            if key.startswith("mtp."):
                exclude(key, "DeepSeek V4 MTP weights are not exported")
                continue
            if key.endswith(".scale") and key[: -len(".scale")] + ".weight" in context.weight_map:
                continue
            base_entries[key] = shard_name

        for reason, keys in excluded_by_reason.items():
            context.exclude_raw_keys(keys, reason=reason)

        base_by_shard: Dict[str, list[str]] = {}
        for key, shard_name in base_entries.items():
            base_by_shard.setdefault(shard_name, []).append(key)

        for shard_idx, (shard_name, keys) in enumerate(sorted(base_by_shard.items())):
            source_keys = tuple(sorted(keys))
            input_keys = list(source_keys)
            output_keys = []
            for key in source_keys:
                scale_key = key[: -len(".weight")] + ".scale" if key.endswith(".weight") else None
                if scale_key in context.weight_map:
                    input_keys.append(scale_key)
                output_keys.append(cls._rename_key(key, context.weight_map))
            input_keys = tuple(dict.fromkeys(input_keys))
            input_refs = tuple(TensorRef(key) for key in input_keys)
            output_refs = tuple(TensorRef(key, "final") for key in output_keys)

            def runner(
                get_tensor,
                target_dtype,
                source_keys=source_keys,
                output_refs=output_refs,
            ):
                from transformers.integrations.finegrained_fp8 import Fp8Dequantize

                outputs = {}
                dequantizer = Fp8Dequantize(None)
                for key, output_ref in zip(source_keys, output_refs):
                    tensor = get_tensor(TensorRef(key))
                    scale_key = key[: -len(".weight")] + ".scale" if key.endswith(".weight") else None
                    if scale_key in context.weight_map:
                        tensor = dequantizer._dequantize_one(
                            tensor,
                            get_tensor(TensorRef(scale_key)),
                            target_dtype,
                        )
                    elif tensor.is_floating_point() and not output_ref.key.endswith("weight_scale_inv"):
                        tensor = _convert_checkpoint_tensor_dtype(key, tensor, target_dtype)
                    if output_ref.key.endswith("weight_scale_inv"):
                        tensor = cls._decode_ue8m0_scale(tensor)
                    outputs[output_ref] = tensor
                return outputs

            output_file = f"base-{shard_idx:04d}.safetensors"
            task_plan = CheckpointTaskPlan(
                task_id=f"{cls.TRANSFORM_ID}:base:{shard_idx}",
                input_refs=input_refs,
                source_files=tuple(sorted({context.weight_map[key] for key in input_keys})),
                output_file=output_file,
                estimated_peak_bytes=_estimate_task_bytes(
                    context.source_dir,
                    context.weight_map,
                    input_keys,
                    context.target_dtype,
                ),
                params=TaskParams(
                    cls.TRANSFORM_ID,
                    _task_values(
                        output_file=output_file,
                        output_keys=tuple(output_keys),
                        source_keys=source_keys,
                    ),
                ),
            )
            task_plan.append_stage(
                CheckpointStage(
                    stage_id="rename_and_dequantize",
                    input_refs=input_refs,
                    output_refs=output_refs,
                    params=TaskParams(cls.TRANSFORM_ID, _task_values(output_keys=tuple(output_keys))),
                    runner=runner,
                    labels=("rename", "dequantize"),
                )
            )
            context.add_task_plan(task_plan, layout_transform_id=cls.TRANSFORM_ID)

        layer_indices = sorted({layer_idx for layer_idx, _, _ in expert_entries})
        for layer_idx in layer_indices:
            layer_entries = {
                (expert_idx, projection): entry
                for (entry_layer_idx, expert_idx, projection), entry in expert_entries.items()
                if entry_layer_idx == layer_idx
            }
            expert_indices = sorted({expert_idx for expert_idx, _ in layer_entries})
            if expert_indices != list(range(len(expert_indices))):
                raise ValueError(f"DeepSeek-V4 layer {layer_idx} has non-contiguous routed expert indices.")
            projections = {projection for _, projection in layer_entries}
            if projections != {"w1", "w2", "w3"}:
                raise ValueError(f"DeepSeek-V4 layer {layer_idx} is missing routed-expert projections: {projections}")
            for expert_idx in expert_indices:
                for projection in ("w1", "w2", "w3"):
                    if set(layer_entries[(expert_idx, projection)]) != {"weight", "scale"}:
                        raise ValueError(
                            f"DeepSeek-V4 layer {layer_idx} expert {expert_idx} {projection} "
                            "is missing weight or scale."
                        )

            if expert_parallel:
                expected_experts = num_pipeline_stages * num_parallelized_experts
                if len(expert_indices) != expected_experts:
                    raise ValueError(
                        f"DeepSeek-V4 layer {layer_idx} has {len(expert_indices)} experts, which does not match "
                        f"expert-parallel layout {num_pipeline_stages} x {num_parallelized_experts}."
                    )
                output_keys = (
                    f"model.layers.{layer_idx}.mlp.moe_weights.gate",
                    f"model.layers.{layer_idx}.mlp.moe_weights.up",
                    f"model.layers.{layer_idx}.mlp.moe_weights.down",
                )
                layout = "expert_parallel"
            else:
                output_keys = (
                    f"model.layers.{layer_idx}.mlp.experts.gate_proj",
                    f"model.layers.{layer_idx}.mlp.experts.up_proj",
                    f"model.layers.{layer_idx}.mlp.experts.down_proj",
                )
                layout = "decode"

            ordered_entries = tuple(
                (
                    expert_idx,
                    projection,
                    layer_entries[(expert_idx, projection)]["weight"],
                    layer_entries[(expert_idx, projection)]["scale"],
                )
                for expert_idx in expert_indices
                for projection in ("w1", "w2", "w3")
            )
            input_keys = tuple(key for entry in ordered_entries for key in entry[2:])
            input_refs = tuple(TensorRef(key) for key in input_keys)
            output_refs = tuple(TensorRef(key, "final") for key in output_keys)

            def runner(
                get_tensor,
                target_dtype,
                ordered_entries=ordered_entries,
                output_refs=output_refs,
                layout=layout,
                num_pipeline_stages=num_pipeline_stages,
                num_parallelized_experts=num_parallelized_experts,
            ):
                from transformers.integrations.finegrained_fp8 import Fp8Dequantize

                dequantizer = Fp8Dequantize(None)
                dequantized = {"w1": [], "w2": [], "w3": []}
                for _, projection, weight_key, scale_key in ordered_entries:
                    dequantized[projection].append(
                        dequantizer._dequantize_one(
                            get_tensor(TensorRef(weight_key)),
                            get_tensor(TensorRef(scale_key)),
                            target_dtype,
                        )
                    )

                gate = torch.stack(dequantized["w1"]).transpose(1, 2)
                up = torch.stack(dequantized["w3"]).transpose(1, 2)
                down = torch.stack(dequantized["w2"]).transpose(1, 2)
                tensors = (gate, up, down)
                if layout == "expert_parallel":
                    tensors = tuple(
                        tensor.view(
                            num_pipeline_stages,
                            num_parallelized_experts,
                            *tensor.shape[1:],
                        ).transpose(0, 1)
                        for tensor in tensors
                    )
                return {output_ref: tensor for output_ref, tensor in zip(output_refs, tensors)}

            output_file = f"experts-layer-{layer_idx:05d}.safetensors"
            task_plan = CheckpointTaskPlan(
                task_id=f"{cls.TRANSFORM_ID}:experts:{layer_idx}",
                input_refs=input_refs,
                source_files=tuple(sorted({context.weight_map[key] for key in input_keys})),
                output_file=output_file,
                estimated_peak_bytes=_estimate_task_bytes(
                    context.source_dir,
                    context.weight_map,
                    input_keys,
                    context.target_dtype,
                ),
                params=TaskParams(
                    cls.TRANSFORM_ID,
                    _task_values(
                        layer=layer_idx,
                        layout=layout,
                        num_experts=len(expert_indices),
                        num_parallelized_experts=num_parallelized_experts,
                        num_pipeline_stages=num_pipeline_stages,
                        output_file=output_file,
                    ),
                ),
            )
            task_plan.append_stage(
                CheckpointStage(
                    stage_id="dequantize_and_stack_experts",
                    input_refs=input_refs,
                    output_refs=output_refs,
                    params=TaskParams(
                        cls.TRANSFORM_ID,
                        _task_values(
                            layout=layout,
                            num_parallelized_experts=num_parallelized_experts,
                            num_pipeline_stages=num_pipeline_stages,
                        ),
                    ),
                    runner=runner,
                    labels=("dequantize", "stack", layout),
                )
            )
            context.add_task_plan(task_plan, layout_transform_id=cls.TRANSFORM_ID)


# ---------------------------------------------------------------------------
# Transform 2: MoE expert stacking
# ---------------------------------------------------------------------------


class MoEExpertStackingCheckpointTransform(BaseCheckpointTransform):
    """Stack per-expert checkpoint keys into canonical batched tensors.

    Detects the HuggingFace per-expert layout::

        *.experts.{E}.gate_proj.weight  [I, H]  x  num_experts
        *.experts.{E}.up_proj.weight    [I, H]  x  num_experts
        *.experts.{E}.down_proj.weight  [H, I]  x  num_experts

    and produces::

        *.moe_weights.gate [E, H, I]   (gate weights, transposed)
        *.moe_weights.up   [E, H, I]   (up weights, transposed)
        *.moe_weights.down [E, I, H]   (down weights, transposed)

    matching the derived parameter layout that OptimizedMoETransform creates.
    Dtype conversion is an independent later stage attached by the shared
    planning context. Expert-parallel prefill reads these canonical tensors
    directly and selects each pipeline slot's experts in the graph.
    """

    TRANSFORM_ID = "moe_expert_stacking_v1"
    EXPERT_RE = re.compile(
        r"^(.+\.layers\.(\d+)\..+?\.experts)\.(\d+)\."
        r"(gate_proj|up_proj|down_proj|linear|linear_v|linear_1|w1|w2|w3)\.weight$"
    )

    @classmethod
    def is_applicable(cls, weight_map: Dict[str, str], **kwargs) -> bool:
        """Return True when the checkpoint uses per-expert MoE tensor keys."""
        config = kwargs.get("config") or kwargs.get("model_config")
        if getattr(config, "model_type", None) == "glm_moe_dsa":
            return False
        return any(cls.EXPERT_RE.match(k) for k in weight_map)

    @classmethod
    def resolve_onnx_key(cls, onnx_key: str, checkpoint_index: Dict[str, str]) -> Optional[str]:
        """Explicit ONNX → checkpoint key mapping for per-expert MoE models.

        Handles the Mixtral/Qwen3-MoE convention where the ONNX graph names
        the MoE block as ``.mlp.`` but the checkpoint stores it as
        ``.block_sparse_moe.``.
        """
        if onnx_key in checkpoint_index:
            return onnx_key
        candidate = onnx_key.replace(".mlp.", ".block_sparse_moe.")
        if candidate in checkpoint_index:
            return candidate
        return None

    @classmethod
    def plan_tasks(cls, context: CheckpointPlanningContext) -> None:
        _plan_expert_stages(cls, context)


# ---------------------------------------------------------------------------
# Transform 3: GptOss MXFP4 dequantize + split fused projections
# ---------------------------------------------------------------------------


class GptOssMxfp4ExpertDequantSplitCheckpointTransform(BaseCheckpointTransform):
    """Dequantize MXFP4-packed stacked expert tensors and split fused gate_up_proj.

    Detects the GptOss MXFP4 checkpoint layout::

        *.experts.gate_up_proj_blocks  [E, 2*I, G, B]   U8
        *.experts.gate_up_proj_scales  [E, 2*I, G]       U8
        *.experts.gate_up_proj_bias    [E, 2*I]           BF16
        *.experts.down_proj_blocks     [E, I,   G, B]   U8
        *.experts.down_proj_scales     [E, I,   G]       U8
        *.experts.down_proj_bias       [E, H]             BF16

    and produces::

        *.moe_weights.gate      [E, H, I]   (dequant gate_up_proj, first half)
        *.moe_weights.up        [E, H, I]   (dequant gate_up_proj, second half)
        *.moe_weights.gate_bias [E, I]       (gate_up_proj_bias, first half)
        *.moe_weights.up_bias   [E, I]       (gate_up_proj_bias, second half)
        *.moe_weights.down      [E, I, H]   (dequant down_proj)
        *.moe_weights.down_bias [E, H]       (dtype-converted)

    matching the derived parameter layout that OptimizedMoETransform creates.
    Dtype conversion is an independent later stage attached by the shared
    planning context. Expert-parallel prefill reads these canonical tensors
    directly and selects each pipeline slot's experts in the graph.
    """

    TRANSFORM_ID = "gptoss_mxfp4_dequant_v1"
    _BLOCKS_RE = re.compile(r"^(.+\.layers\.(\d+)\..+?\.experts)\.(gate_up_proj|down_proj)_blocks$")

    @classmethod
    def is_applicable(cls, weight_map: Dict[str, str], **kwargs) -> bool:
        """Return True when the checkpoint contains GPT-OSS MXFP4 expert blocks."""
        return any(cls._BLOCKS_RE.match(k) for k in weight_map)

    @classmethod
    def resolve_onnx_key(cls, onnx_key: str, checkpoint_index: Dict[str, str]) -> Optional[str]:
        """Direct lookup only — GptOss checkpoint keys match ONNX names directly."""
        return onnx_key if onnx_key in checkpoint_index else None

    @classmethod
    def plan_tasks(cls, context: CheckpointPlanningContext) -> None:
        _plan_gptoss_stages(cls, context)


class FusedExpertSplitCheckpointTransform(BaseCheckpointTransform):
    """Split pre-stacked fused expert tensors into canonical moe_weights layout.

    Handles checkpoints where all experts are stored as one stacked tensor:

        *.experts.gate_up_proj  [E, 2*I, H]   → moe_weights.gate + up
        *.experts.down_proj     [E, H, I]      → moe_weights.down

    Architecture-specific key names are translated to the canonical form
    before grouped tasks are planned.
    """

    TRANSFORM_ID = "fused_expert_split_v2"

    # Canonical key patterns — all architectures map to these names.
    _FUSED_GATE_UP_RE = re.compile(r"^(.+\.experts)\.gate_up_proj$")
    _FUSED_DOWN_RE = re.compile(r"^(.+\.experts)\.down_proj$")
    _FUSED_GATE_UP_BIAS_RE = re.compile(r"^(.+\.experts)\.gate_up_proj_bias$")
    _FUSED_DOWN_BIAS_RE = re.compile(r"^(.+\.experts)\.down_proj_bias$")

    @classmethod
    def _get_key_remap(cls, weight_map: Dict[str, str]) -> Dict[str, str]:
        """Detect architecture from weight_map keys and return the right remap.

        Uses weight_map key patterns — consistent with the rest of the detection
        design and requires no config or model_type.

        GraniteMoE always uses input_linear/output_linear key names.
        Mixtral fused and others already use canonical experts.gate_up_proj names.
        """
        if any("input_linear.weight" in k for k in weight_map):
            return {
                r"\.input_linear\.weight$": ".experts.gate_up_proj",
                r"\.output_linear\.weight$": ".experts.down_proj",
            }
        return {}

    @classmethod
    def is_applicable(cls, weight_map: Dict[str, str], **kwargs) -> bool:
        canonical_index, _ = build_canonical_maps(weight_map, cls._get_key_remap(weight_map))
        return any(cls._FUSED_GATE_UP_RE.match(k) for k in canonical_index)

    @classmethod
    def resolve_onnx_key(cls, onnx_key: str, checkpoint_index: Dict[str, str]) -> Optional[str]:
        """Explicit ONNX → checkpoint key mapping for fused MoE models.

        Handles the Mixtral convention where the ONNX graph names the MoE
        block as ``.mlp.`` but the checkpoint stores it as ``.block_sparse_moe.``.
        Also handles GraniteMoE which uses canonical names after key remapping.
        """
        base_candidates = [onnx_key, onnx_key.replace(".mlp.", ".block_sparse_moe.")]
        candidates = [
            *base_candidates,
            *(
                candidate.replace(".router.weight", ".router.layer.weight")
                for candidate in base_candidates
                if candidate.endswith(".router.weight")
            ),
        ]
        for candidate in candidates:
            if candidate in checkpoint_index:
                return candidate
        return None

    @classmethod
    def plan_tasks(cls, context: CheckpointPlanningContext) -> None:
        _plan_fused_stages(cls, context)

    @classmethod
    def _resolve_split_dim(cls, prefix: str, canonical_index: Dict[str, str]) -> int:
        """Return split dimension from canonical_index key presence.

        GptOss-MXFP4 has its own transform so FusedExpertSplitCheckpointTransform
        only sees two cases:
          bias present → GptOss dense interleaved → dim=2
          bias absent  → Mixtral or GraniteMoE    → dim=1
        No shape reads needed — canonical_index (from index.json) is sufficient.
        """
        return 2 if f"{prefix}.gate_up_proj_bias" in canonical_index else 1


# ---------------------------------------------------------------------------
# Transform 4: materialize Wav2Vec2 positional-convolution weight normalization
# ---------------------------------------------------------------------------


class Wav2Vec2PositionalConvWeightNormCheckpointTransform(BaseCheckpointTransform):
    """Add the materialized Wav2Vec2 positional-convolution weight to a prepared checkpoint.

    HF stores this weight as ``weight_g`` and ``weight_v``. The Dynamo model
    exports the effective ``weight`` after QEff removes the parametrization, so
    weight-free checkpoint preparation must generate the matching tensor.
    """

    TRANSFORM_ID = "wav2vec2_pos_conv_weight_norm_v1"
    _PREFIX = "wav2vec2.encoder.pos_conv_embed.conv"

    @classmethod
    def is_applicable(cls, weight_map: Dict[str, str], **kwargs) -> bool:
        # Apply only to HF checkpoints that store the parametrized form.
        return all(f"{cls._PREFIX}.{suffix}" in weight_map for suffix in ("weight_g", "weight_v"))

    @classmethod
    def plan_tasks(cls, context: CheckpointPlanningContext) -> None:
        weight_g_key = f"{cls._PREFIX}.weight_g"
        weight_v_key = f"{cls._PREFIX}.weight_v"
        weight_key = f"{cls._PREFIX}.weight"
        input_refs = _task_refs((weight_g_key, weight_v_key))
        output_ref = TensorRef(weight_key, "final")

        def runner(get_tensor, target_dtype):
            weight_g = get_tensor(TensorRef(weight_g_key))
            weight_v = get_tensor(TensorRef(weight_v_key))
            if weight_g.is_floating_point():
                weight_g = weight_g.to(target_dtype)
            if weight_v.is_floating_point():
                weight_v = weight_v.to(target_dtype)

            # HF's Conv1d weight_norm uses dim=2: normalize across output and
            # input-channel dimensions while retaining the kernel dimension.
            norm_dims = tuple(dim for dim in range(weight_v.ndim) if dim != 2)
            weight = weight_g * weight_v / torch.linalg.vector_norm(weight_v, dim=norm_dims, keepdim=True)
            return {output_ref: weight.contiguous()}

        stage = CheckpointStage(
            stage_id="materialize_weight_norm",
            input_refs=input_refs,
            output_refs=(output_ref,),
            params=TaskParams(cls.TRANSFORM_ID, _task_values(target_dtype=str(context.target_dtype))),
            runner=runner,
            labels=("wav2vec2_pos_conv_weight_norm",),
        )
        task_plan = CheckpointTaskPlan(
            task_id="wav2vec2_pos_conv_weight_norm",
            input_refs=input_refs,
            source_files=tuple(sorted({context.weight_map[ref.key] for ref in input_refs})),
            output_file="wav2vec2-pos-conv.safetensors",
            estimated_peak_bytes=_estimate_task_bytes(
                context.source_dir,
                context.weight_map,
                [ref.key for ref in input_refs],
                context.target_dtype,
                output_copies=2,
            ),
            params=TaskParams(cls.TRANSFORM_ID, _task_values(output_key=weight_key)),
        )
        task_plan.append_stage(stage)
        context.add_task_plan(task_plan)


# ---------------------------------------------------------------------------
# Independent stage transforms and task planning
# ---------------------------------------------------------------------------


def _estimate_task_bytes(
    src: Optional[Path],
    weight_map: Dict[str, str],
    keys,
    target_dtype,
    *,
    output_copies: int = 1,
) -> int:
    """Estimate source tensors plus live target-sized output copies."""
    if src is None or not keys:
        return 1
    source_bytes = 0
    output_bytes = 0
    seen = set()
    target_element_size = torch.empty((), dtype=target_dtype).element_size()
    for key in keys:
        shard = weight_map[key]
        if (shard, key) in seen:
            continue
        seen.add((shard, key))
        with safe_open(str(src / shard), framework="pt") as handle:
            tensor_slice = handle.get_slice(key)
            elements = 1
            for dimension in tensor_slice.get_shape():
                elements *= dimension
            dtype_name = tensor_slice.get_dtype()
            source_element_size = {"F32": 4, "F16": 2, "BF16": 2}.get(dtype_name, 1)
            source_bytes += elements * source_element_size
            output_bytes += elements * target_element_size
    return max(1, source_bytes + output_bytes * output_copies)


def _estimate_gptoss_task_bytes(
    src: Optional[Path],
    weight_map: Dict[str, str],
    keys,
    target_dtype: torch.dtype,
) -> int:
    """Estimate MXFP4 inputs, dequantized temporaries, and final outputs."""
    if src is None or not keys:
        return 1

    source_bytes = 0
    final_output_bytes = 0
    target_element_size = torch.empty((), dtype=target_dtype).element_size()
    for key in keys:
        with safe_open(str(src / weight_map[key]), framework="pt") as handle:
            tensor_slice = handle.get_slice(key)
            elements = 1
            for dimension in tensor_slice.get_shape():
                elements *= dimension
            dtype_name = tensor_slice.get_dtype()
            source_element_size = {"F32": 4, "F16": 2, "BF16": 2}.get(dtype_name, 1)
            source_bytes += elements * source_element_size
            if key.endswith("_blocks"):
                final_output_bytes += elements * 2 * target_element_size
            elif key.endswith("_bias"):
                final_output_bytes += elements * target_element_size

    output_copies = 2
    return max(1, source_bytes + final_output_bytes * output_copies)


def _task_refs(keys, stage="raw") -> tuple[TensorRef, ...]:
    return tuple(TensorRef(key, stage) for key in sorted(keys))


def _task_values(**values) -> tuple[tuple[str, object], ...]:
    return tuple(sorted(values.items(), key=lambda item: item[0]))


def _declared_num_experts(config) -> Optional[int]:
    if config is None:
        return None
    return getattr(config, "num_local_experts", None) or getattr(config, "num_experts", None)


def _source_num_experts(context: CheckpointPlanningContext, key: str) -> int:
    with safe_open(str(context.source_dir / context.weight_map[key]), framework="pt") as handle:
        return int(handle.get_slice(key).get_shape()[0])


def _can_reuse_dense_bf16_shard(
    source_dir: Optional[Path],
    shard_name: str,
    keys: tuple[str, ...],
    target_dtype: torch.dtype,
) -> bool:
    if source_dir is None or target_dtype != torch.bfloat16:
        return False

    with safe_open(str(source_dir / shard_name), framework="pt") as handle:
        if set(handle.keys()) != set(keys):
            return False

        for key in keys:
            safetensors_dtype = handle.get_slice(key).get_dtype()
            torch_dtype = safetensors_dtype_to_torch(safetensors_dtype)
            if torch_dtype is not None and torch_dtype != target_dtype:
                return False
            if torch_dtype is None and safetensors_dtype.startswith(("F", "BF")):
                return False

    return True


def _run_reuse_shard_task(shard_name, keys, output_file):
    def runner(src: Path, out: Path, target_dtype: torch.dtype) -> Dict[str, str]:
        source = (src / shard_name).resolve()
        destination = out / output_file
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.unlink(missing_ok=True)

        try:
            os.link(source, temporary)
        except OSError:
            try:
                temporary.symlink_to(source)
            except OSError:
                shutil.copy2(source, temporary)

        temporary.replace(destination)
        return {key: output_file for key in keys}

    return runner


def _make_dtype_stage(cls, input_refs: tuple[TensorRef, ...], target_dtype: torch.dtype) -> CheckpointStage:
    output_refs = tuple(TensorRef(ref.key, "final") for ref in input_refs)

    def runner(get_tensor, requested_dtype):
        outputs = {}
        for input_ref, output_ref in zip(input_refs, output_refs):
            tensor = get_tensor(input_ref)
            if tensor.is_floating_point() and tensor.dtype not in (torch.float8_e4m3fn, requested_dtype):
                tensor = _convert_checkpoint_tensor_dtype(input_ref.key, tensor, requested_dtype)
            if input_ref.key.endswith("weight_scale"):
                if tensor.ndim == 2 and tensor.shape[1] == 1:
                    tensor = tensor.squeeze(-1)
                elif tensor.numel() == 1:
                    tensor = tensor.reshape(())
            outputs[output_ref] = tensor.contiguous()
        return outputs

    return CheckpointStage(
        stage_id="dtype",
        input_refs=input_refs,
        output_refs=output_refs,
        params=TaskParams(cls.TRANSFORM_ID, _task_values(target_dtype=str(target_dtype))),
        runner=runner,
        labels=("dtype",),
    )


def _plan_dtype_stages(cls, context: CheckpointPlanningContext) -> None:
    for task_plan in context.task_plans:
        if any(ref.stage == "final" for ref in task_plan.current_refs):
            continue
        task_plan.append_stage(_make_dtype_stage(cls, task_plan.current_refs, context.target_dtype))

    remaining_weight_map = context.remaining_weight_map()
    by_shard: Dict[str, List[str]] = {}
    for key, shard in remaining_weight_map.items():
        by_shard.setdefault(shard, []).append(key)

    allow_shard_reuse = not context.active_layout_ids
    for index, (shard_name, keys) in enumerate(sorted(by_shard.items())):
        keys = tuple(sorted(keys))
        output_file = f"base-{index:04d}.safetensors"
        if allow_shard_reuse and _can_reuse_dense_bf16_shard(
            context.source_dir,
            shard_name,
            keys,
            context.target_dtype,
        ):
            context.add_direct_task(
                CheckpointTask(
                    task_id=f"reuse:{shard_name}",
                    input_refs=_task_refs(keys),
                    output_refs=_task_refs(keys, "final"),
                    source_files=(shard_name,),
                    output_file=output_file,
                    estimated_peak_bytes=1,
                    params=TaskParams(
                        "dense_bf16_shard_reuse_v1",
                        _task_values(
                            keys=keys,
                            output_file=output_file,
                            source_file=shard_name,
                            stages=("reuse", "final"),
                            target_dtype=str(context.target_dtype),
                        ),
                    ),
                    runner=_run_reuse_shard_task(shard_name, keys, output_file),
                )
            )
            continue

        input_refs = _task_refs(keys)
        task_plan = CheckpointTaskPlan(
            task_id=f"dtype:{shard_name}",
            input_refs=input_refs,
            source_files=(shard_name,),
            output_file=output_file,
            estimated_peak_bytes=_estimate_task_bytes(
                context.source_dir,
                context.weight_map,
                keys,
                context.target_dtype,
            ),
            params=TaskParams(
                cls.TRANSFORM_ID,
                _task_values(keys=keys, output_file=output_file, target_dtype=str(context.target_dtype)),
            ),
        )
        task_plan.append_stage(_make_dtype_stage(cls, input_refs, context.target_dtype))
        context.add_task_plan(task_plan)


def _expert_entries_for_plan(cls, weight_map):
    entries: Dict[int, Dict[Tuple[int, str], Tuple[str, str]]] = {}
    prefixes: Dict[int, str] = {}
    for key, shard in weight_map.items():
        match = cls.EXPERT_RE.match(key)
        if match:
            layer_index = int(match.group(2))
            expert_index = int(match.group(3))
            kind = match.group(4)
            entries.setdefault(layer_index, {})[(expert_index, kind)] = (shard, key)
            prefixes[layer_index] = match.group(1)

    for layer_index, layer_entries in entries.items():
        expert_indices = sorted({expert for expert, _ in layer_entries})
        groups = [
            {"gate_proj", "linear", "w1"},
            {"up_proj", "linear_v", "w3"},
            {"down_proj", "linear_1", "w2"},
        ]
        for expert_index in expert_indices:
            for group in groups:
                if not any((expert_index, kind) in layer_entries for kind in group):
                    raise ValueError(
                        f"Layer {layer_index}, expert {expert_index} is missing one of {sorted(group)} projection keys."
                    )
    return entries, prefixes


def _plan_expert_stages(cls, context: CheckpointPlanningContext) -> None:
    entries_by_layer, prefixes = _expert_entries_for_plan(cls, context.weight_map)
    declared_num_experts = _declared_num_experts(context.config)
    for layer_index in sorted(entries_by_layer):
        layer_entries = entries_by_layer[layer_index]
        expert_indices = {expert for expert, _ in layer_entries}
        num_experts = len(expert_indices)
        if declared_num_experts is not None and expert_indices != set(range(declared_num_experts)):
            raise ValueError(
                f"Layer {layer_index}: config declares {declared_num_experts} experts "
                f"but checkpoint contains indices {sorted(expert_indices)}."
            )

        input_keys = [key for _, key in layer_entries.values()]
        input_refs = _task_refs(input_keys)
        output_prefix = _moe_weights_prefix_from_experts_prefix(prefixes[layer_index])
        output_refs = _task_refs(
            [f"{output_prefix}.gate", f"{output_prefix}.up", f"{output_prefix}.down"],
            "stacked",
        )
        output_file = f"experts-layer-{layer_index:05d}.safetensors"

        def runner(
            get_tensor,
            target_dtype,
            layer_entries=layer_entries,
            prefix=prefixes[layer_index],
            num_experts=num_experts,
            output_refs=output_refs,
        ):
            stacker = _LayerStacker(prefix, num_experts)
            for (expert_index, kind), (_, key) in sorted(layer_entries.items()):
                stacker.add(expert_index, kind, get_tensor(TensorRef(key, "raw")))
            stacked = stacker.stack()
            return {output_ref: stacked[output_ref.key] for output_ref in output_refs}

        task_plan = CheckpointTaskPlan(
            task_id=f"{cls.TRANSFORM_ID}:layer:{layer_index}",
            input_refs=input_refs,
            source_files=tuple(sorted({shard for shard, _ in layer_entries.values()})),
            output_file=output_file,
            estimated_peak_bytes=_estimate_task_bytes(
                context.source_dir,
                context.weight_map,
                input_keys,
                context.target_dtype,
            ),
            params=TaskParams(
                cls.TRANSFORM_ID,
                _task_values(layer=layer_index, num_experts=num_experts, output_file=output_file),
            ),
        )
        task_plan.append_stage(
            CheckpointStage(
                stage_id="stack",
                input_refs=input_refs,
                output_refs=output_refs,
                params=TaskParams(cls.TRANSFORM_ID, _task_values(layer=layer_index, num_experts=num_experts)),
                runner=runner,
                labels=("stack",),
            )
        )
        context.add_task_plan(task_plan, layout_transform_id=cls.TRANSFORM_ID)


def _gptoss_locations_for_plan(cls, weight_map):
    scales_re = re.compile(r"^(.+\.layers\.(\d+)\..+?\.experts)\.(gate_up_proj|down_proj)_scales$")
    bias_re = re.compile(r"^(.+\.layers\.(\d+)\..+?\.experts)\.(gate_up_proj|down_proj)_bias$")
    locations = {}
    biases = {}
    prefixes = {}
    for key, shard in weight_map.items():
        match = cls._BLOCKS_RE.match(key)
        if match:
            locations.setdefault(int(match.group(2)), {}).setdefault(match.group(3), {})["blocks"] = (shard, key)
            prefixes[int(match.group(2))] = match.group(1)
            continue
        match = scales_re.match(key)
        if match:
            locations.setdefault(int(match.group(2)), {}).setdefault(match.group(3), {})["scales"] = (shard, key)
            prefixes[int(match.group(2))] = match.group(1)
            continue
        match = bias_re.match(key)
        if match:
            biases[(int(match.group(2)), match.group(3))] = (shard, key)
            prefixes[int(match.group(2))] = match.group(1)

    for layer_index, kinds in locations.items():
        for kind in ("gate_up_proj", "down_proj"):
            if "blocks" not in kinds.get(kind, {}) or "scales" not in kinds.get(kind, {}):
                raise ValueError(f"GPT-OSS layer {layer_index} is missing {kind} blocks or scales.")
    return locations, biases, prefixes


def _plan_gptoss_stages(cls, context: CheckpointPlanningContext) -> None:
    locations_by_layer, biases, prefixes = _gptoss_locations_for_plan(cls, context.weight_map)
    for layer_index in sorted(locations_by_layer):
        locations = locations_by_layer[layer_index]
        input_keys = [
            key
            for kind in ("gate_up_proj", "down_proj")
            for part in ("blocks", "scales")
            for _, key in [locations[kind][part]]
        ]
        for kind in ("gate_up_proj", "down_proj"):
            if (layer_index, kind) in biases:
                input_keys.append(biases[(layer_index, kind)][1])

        input_refs = _task_refs(input_keys)
        output_prefix = _moe_weights_prefix_from_experts_prefix(prefixes[layer_index])
        output_keys = [f"{output_prefix}.gate", f"{output_prefix}.up", f"{output_prefix}.down"]
        if (layer_index, "gate_up_proj") in biases:
            output_keys.extend([f"{output_prefix}.gate_bias", f"{output_prefix}.up_bias"])
        if (layer_index, "down_proj") in biases:
            output_keys.append(f"{output_prefix}.down_bias")
        output_refs = _task_refs(output_keys, "canonical")
        output_file = f"experts-layer-{layer_index:05d}.safetensors"
        num_experts = _declared_num_experts(context.config) or _source_num_experts(
            context, locations["gate_up_proj"]["blocks"][1]
        )

        def runner(
            get_tensor,
            target_dtype,
            locations=locations,
            biases=biases,
            layer_index=layer_index,
            output_prefix=output_prefix,
            output_refs=output_refs,
        ):
            def load(location):
                return get_tensor(TensorRef(location[1], "raw"))

            tensors = {}
            gate_up = convert_moe_packed_tensors(
                load(locations["gate_up_proj"]["blocks"]),
                load(locations["gate_up_proj"]["scales"]),
                dtype=target_dtype,
            )
            tensors[f"{output_prefix}.gate"] = gate_up[..., 0::2].contiguous()
            tensors[f"{output_prefix}.up"] = gate_up[..., 1::2].contiguous()
            if (layer_index, "gate_up_proj") in biases:
                bias = load(biases[(layer_index, "gate_up_proj")])
                tensors[f"{output_prefix}.gate_bias"] = bias[..., 0::2].contiguous()
                tensors[f"{output_prefix}.up_bias"] = bias[..., 1::2].contiguous()

            tensors[f"{output_prefix}.down"] = convert_moe_packed_tensors(
                load(locations["down_proj"]["blocks"]),
                load(locations["down_proj"]["scales"]),
                dtype=target_dtype,
            )
            if (layer_index, "down_proj") in biases:
                tensors[f"{output_prefix}.down_bias"] = load(biases[(layer_index, "down_proj")])
            return {output_ref: tensors[output_ref.key] for output_ref in output_refs}

        task_plan = CheckpointTaskPlan(
            task_id=f"{cls.TRANSFORM_ID}:layer:{layer_index}",
            input_refs=input_refs,
            source_files=tuple(sorted({context.weight_map[key] for key in input_keys})),
            output_file=output_file,
            estimated_peak_bytes=_estimate_gptoss_task_bytes(
                context.source_dir,
                context.weight_map,
                input_keys,
                context.target_dtype,
            ),
            params=TaskParams(
                cls.TRANSFORM_ID,
                _task_values(layer=layer_index, num_experts=num_experts, output_file=output_file),
            ),
        )
        task_plan.append_stage(
            CheckpointStage(
                stage_id="gptoss_dequant_split",
                input_refs=input_refs,
                output_refs=output_refs,
                params=TaskParams(cls.TRANSFORM_ID, _task_values(layer=layer_index)),
                runner=runner,
                labels=("dequant", "split"),
            )
        )
        context.add_task_plan(task_plan, layout_transform_id=cls.TRANSFORM_ID)


def _plan_fused_stages(cls, context: CheckpointPlanningContext) -> None:
    key_remap = cls._get_key_remap(context.weight_map)
    canonical_index, key_translation = build_canonical_maps(context.weight_map, key_remap)
    keys_by_prefix: Dict[str, List[str]] = {}
    for canonical_key in canonical_index:
        match = (
            cls._FUSED_GATE_UP_RE.match(canonical_key)
            or cls._FUSED_DOWN_RE.match(canonical_key)
            or cls._FUSED_GATE_UP_BIAS_RE.match(canonical_key)
            or cls._FUSED_DOWN_BIAS_RE.match(canonical_key)
        )
        if match:
            keys_by_prefix.setdefault(match.group(1), []).append(canonical_key)

    for group_index, prefix in enumerate(sorted(keys_by_prefix)):
        canonical_keys = tuple(sorted(keys_by_prefix[prefix]))
        required_keys = {f"{prefix}.gate_up_proj", f"{prefix}.down_proj"}
        missing_keys = sorted(required_keys - set(canonical_keys))
        if missing_keys:
            raise ValueError(f"Fused expert group {prefix} is missing required keys: {missing_keys}")

        raw_keys = [key_translation.get(key, key) for key in canonical_keys]
        input_refs = _task_refs(raw_keys)
        output_file = f"fused-group-{group_index:05d}.safetensors"
        moe_prefix = _moe_weights_prefix_from_experts_prefix(prefix)
        output_keys = [f"{moe_prefix}.gate", f"{moe_prefix}.up", f"{moe_prefix}.down"]
        if f"{prefix}.gate_up_proj_bias" in canonical_keys:
            output_keys.extend([f"{moe_prefix}.gate_bias", f"{moe_prefix}.up_bias"])
        if f"{prefix}.down_proj_bias" in canonical_keys:
            output_keys.append(f"{moe_prefix}.down_bias")
        output_refs = _task_refs(output_keys, "canonical")
        gate_up_raw_key = key_translation.get(f"{prefix}.gate_up_proj", f"{prefix}.gate_up_proj")
        num_experts = _declared_num_experts(context.config) or _source_num_experts(context, gate_up_raw_key)

        def runner(
            get_tensor,
            target_dtype,
            canonical_keys=canonical_keys,
            key_translation=key_translation,
            canonical_index=canonical_index,
            output_refs=output_refs,
        ):
            out_tensors = {}
            source_tensors = {
                canonical_key: get_tensor(TensorRef(key_translation.get(canonical_key, canonical_key), "raw"))
                for canonical_key in canonical_keys
            }
            for canonical_key, tensor in source_tensors.items():
                gate_up_match = cls._FUSED_GATE_UP_RE.match(canonical_key)
                down_match = cls._FUSED_DOWN_RE.match(canonical_key)
                gate_bias_match = cls._FUSED_GATE_UP_BIAS_RE.match(canonical_key)
                down_bias_match = cls._FUSED_DOWN_BIAS_RE.match(canonical_key)

                if gate_up_match:
                    group_prefix = gate_up_match.group(1)
                    group_moe_prefix = _moe_weights_prefix_from_experts_prefix(group_prefix)
                    down = source_tensors[f"{group_prefix}.down_proj"]
                    split_dim = _infer_fused_gate_up_split_dim(
                        tuple(tensor.shape),
                        tuple(down.shape),
                        preferred_split_dim=cls._resolve_split_dim(group_prefix, canonical_index),
                    )
                    gate, up = _split_fused_gate_up_to_canonical(
                        tensor,
                        tuple(down.shape),
                        interleaved=f"{group_prefix}.gate_up_proj_bias" in canonical_index,
                        preferred_split_dim=split_dim,
                    )
                    out_tensors[f"{group_moe_prefix}.gate"] = gate
                    out_tensors[f"{group_moe_prefix}.up"] = up
                elif down_match:
                    group_prefix = down_match.group(1)
                    group_moe_prefix = _moe_weights_prefix_from_experts_prefix(group_prefix)
                    gate_up = source_tensors[f"{group_prefix}.gate_up_proj"]
                    out_tensors[f"{group_moe_prefix}.down"] = _down_to_canonical(
                        tensor,
                        tuple(gate_up.shape),
                        preferred_split_dim=cls._resolve_split_dim(group_prefix, canonical_index),
                    )
                elif gate_bias_match:
                    group_prefix = gate_bias_match.group(1)
                    group_moe_prefix = _moe_weights_prefix_from_experts_prefix(group_prefix)
                    gate_bias, up_bias = _split_gate_up_bias(tensor, interleaved=True)
                    out_tensors[f"{group_moe_prefix}.gate_bias"] = gate_bias
                    out_tensors[f"{group_moe_prefix}.up_bias"] = up_bias
                elif down_bias_match:
                    group_prefix = down_bias_match.group(1)
                    group_moe_prefix = _moe_weights_prefix_from_experts_prefix(group_prefix)
                    out_tensors[f"{group_moe_prefix}.down_bias"] = tensor.contiguous()
            return {output_ref: out_tensors[output_ref.key] for output_ref in output_refs}

        task_plan = CheckpointTaskPlan(
            task_id=f"{cls.TRANSFORM_ID}:{prefix}",
            input_refs=input_refs,
            source_files=tuple(sorted({canonical_index[key] for key in canonical_keys})),
            output_file=output_file,
            estimated_peak_bytes=_estimate_task_bytes(
                context.source_dir,
                context.weight_map,
                raw_keys,
                context.target_dtype,
            ),
            params=TaskParams(
                cls.TRANSFORM_ID,
                _task_values(
                    keys=canonical_keys,
                    num_experts=num_experts,
                    output_file=output_file,
                    prefix=prefix,
                ),
            ),
        )
        task_plan.append_stage(
            CheckpointStage(
                stage_id="fused_split",
                input_refs=input_refs,
                output_refs=output_refs,
                params=TaskParams(cls.TRANSFORM_ID, _task_values(keys=canonical_keys, prefix=prefix)),
                runner=runner,
                labels=("split",),
            )
        )
        context.add_task_plan(task_plan, layout_transform_id=cls.TRANSFORM_ID)


# Backward-compatible aliases — existing callers keep working.
GraniteMoeFusedExpertSplitCheckpointTransform = FusedExpertSplitCheckpointTransform
MoEFusedExpertSplitCheckpointTransform = FusedExpertSplitCheckpointTransform


class GlmMoeDsaReducedCheckpointTransform(BaseCheckpointTransform):
    """Prepare the configured GLM-MoE-DSA checkpoint layer range.

    The source checkpoint contains blockwise FP8 weights for the full model.
    This transform reads only the configured active layers, dequantizes their
    FP8 weights, and materializes QEff-only attention and MoE parameters that
    do not exist in the upstream checkpoint.
    """

    TRANSFORM_ID = "glm_moe_dsa_reduced_v1"
    _LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")
    _EXPERT_RE = re.compile(r"^(model\.layers\.(\d+)\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    _Q_B_PROJ_SUFFIX = ".self_attn.q_b_proj.weight"
    _SCALE_SUFFIX = "_scale_inv"

    @classmethod
    def is_applicable(cls, weight_map: dict[str, str], **kwargs) -> bool:
        """Return True for GLM-MoE-DSA FP8 checkpoints."""
        model_config = kwargs.get("model_config") or kwargs.get("config")
        is_glm_config = getattr(model_config, "model_type", None) == "glm_moe_dsa"
        quantization_config = getattr(model_config, "quantization_config", None)
        if isinstance(quantization_config, dict):
            quant_method = quantization_config.get("quant_method") or quantization_config.get("quant_type")
        else:
            quant_method = getattr(quantization_config, "quant_method", None) or getattr(
                quantization_config, "quant_type", None
            )
        quant_method = quant_method.value if hasattr(quant_method, "value") else quant_method
        has_preserved_fp8_metadata = getattr(model_config, "_glm_moe_dsa_weight_block_size", None) is not None
        is_fp8_checkpoint = quant_method == "fp8" or (quant_method is None and has_preserved_fp8_metadata)
        has_q_b_proj = any(
            key.endswith(cls._Q_B_PROJ_SUFFIX) and f"{key}{cls._SCALE_SUFFIX}" in weight_map for key in weight_map
        )
        dense_mlp_suffixes = (".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight")
        has_dense_mlp = all(any(key.endswith(suffix) for key in weight_map) for suffix in dense_mlp_suffixes)
        has_per_expert_mlp = any(cls._EXPERT_RE.match(key) for key in weight_map)
        # Weight-free GLM export clears config.quantization_config before
        # tracing, but the source checkpoint still carries the FP8 tensors and
        # scale-inverse entries.  Select the reduced-layer transform from the
        # checkpoint structure in that case as well; otherwise the generic
        # expert stacker scans every layer in the full checkpoint.
        return is_glm_config and is_fp8_checkpoint and has_q_b_proj and has_dense_mlp and has_per_expert_mlp

    @staticmethod
    def _weight_block_size(model_config) -> tuple[int, int]:
        quantization_config = getattr(model_config, "quantization_config", None)
        if isinstance(quantization_config, dict):
            block_size = quantization_config.get("weight_block_size")
        else:
            block_size = getattr(quantization_config, "weight_block_size", None)
        # The weight-free GLM tracing flow clears quantization_config before
        # constructing the QEff model.  Preserve/use the source FP8 metadata
        # when that happens instead of losing the dequantization block shape.
        if block_size is None:
            block_size = getattr(model_config, "_glm_moe_dsa_weight_block_size", None)
        if not isinstance(block_size, (list, tuple)) or len(block_size) != 2:
            raise ValueError("GLM-MoE-DSA weight-free export requires a two-dimensional FP8 weight_block_size.")
        return tuple(int(size) for size in block_size)

    @staticmethod
    def _dequantize_fp8_weight(
        tensor: torch.Tensor,
        scale: torch.Tensor,
        block_size: tuple[int, int],
    ) -> torch.Tensor:
        """Dequantize a blockwise FP8 tensor, including a partial final block."""
        rows, cols = tensor.shape[-2:]
        block_rows, block_cols = block_size
        padded_rows = scale.shape[-2] * block_rows
        padded_cols = scale.shape[-1] * block_cols
        if padded_rows == rows and padded_cols == cols:
            return blockwise_dequantize(tensor, scale, block_size)
        if padded_rows < rows or padded_cols < cols:
            raise ValueError(
                f"FP8 scale grid {tuple(scale.shape[-2:])} cannot cover weight shape {(rows, cols)} "
                f"with block size {block_size}."
            )
        padded = torch.zeros((*tensor.shape[:-2], padded_rows, padded_cols), dtype=tensor.dtype, device=tensor.device)
        padded[..., :rows, :cols] = tensor
        return blockwise_dequantize(padded, scale, block_size)[..., :rows, :cols]

    @classmethod
    def plan_tasks(cls, context: CheckpointPlanningContext) -> None:
        """Plan preparation of the active GLM checkpoint layers."""
        config = context.config
        num_hidden_layers = getattr(config, "num_hidden_layers", None)
        if not isinstance(num_hidden_layers, int) or num_hidden_layers <= 0:
            raise ValueError("GLM-MoE-DSA weight-free export requires a positive num_hidden_layers value.")

        block_size = cls._weight_block_size(config)
        weight_map = context.weight_map
        expert_entries: dict[tuple[int, int, str], tuple[str, str]] = {}
        base_entries: dict[str, str] = {}
        consumed_scale_keys: set[str] = set()
        excluded_by_reason: dict[str, list[str]] = {}
        excluded_keys: set[str] = set()

        def exclude(key: str, reason: str) -> None:
            excluded_by_reason.setdefault(reason, []).append(key)
            excluded_keys.add(key)

        for key, shard_name in weight_map.items():
            layer_match = cls._LAYER_RE.match(key)
            layer_idx = int(layer_match.group(1)) if layer_match else None
            if layer_idx is not None and layer_idx >= num_hidden_layers:
                exclude(key, "outside configured GLM layer range")
                continue
            if key.startswith("model.mtp"):
                exclude(key, "GLM MTP weights are not exported")
                continue

            expert_match = cls._EXPERT_RE.match(key)
            if expert_match:
                expert_layer = int(expert_match.group(2))
                if expert_layer < num_hidden_layers:
                    expert_entries[(expert_layer, int(expert_match.group(3)), expert_match.group(4))] = (
                        shard_name,
                        key,
                    )
                else:
                    exclude(key, "outside configured GLM layer range")
                continue

            if key.endswith(cls._SCALE_SUFFIX):
                weight_key = key[: -len(cls._SCALE_SUFFIX)]
                if weight_key in weight_map:
                    continue
                exclude(key, "orphan GLM FP8 scale")
                continue

            base_entries[key] = shard_name

        num_experts = getattr(config, "n_routed_experts", None) or getattr(config, "num_local_experts", None)
        if num_experts is None:
            num_experts = len({expert_idx for _, expert_idx, _ in expert_entries})
        flavour = context.hash_params.get("moe_prefill_flavour", "none")
        flavour = getattr(flavour, "value", flavour)
        expert_parallel_layout = None
        if flavour == "expert_parallel":
            num_pipeline_stages = context.hash_params.get("moe_prefill_num_pipeline_stages")
            num_parallelized_experts = context.hash_params.get("moe_prefill_num_parallelized_experts")
            if num_pipeline_stages is None or num_parallelized_experts is None:
                raise ValueError(
                    "GLM expert-parallel checkpoint packing requires pipeline stages and parallelized experts."
                )
            num_pipeline_stages = int(num_pipeline_stages)
            num_parallelized_experts = int(num_parallelized_experts)
            if min(num_pipeline_stages, num_parallelized_experts) <= 0:
                raise ValueError("GLM expert-parallel checkpoint layout values must be positive.")
            if num_experts != num_pipeline_stages * num_parallelized_experts:
                raise ValueError(
                    "GLM EP checkpoint layout is inconsistent with the checkpoint: "
                    f"{num_experts} experts != {num_pipeline_stages} stages * "
                    f"{num_parallelized_experts} parallel experts"
                )
            expert_parallel_layout = {
                "flavour": flavour,
                "layout_version": 1,
                "num_pipeline_stages": num_pipeline_stages,
                "num_parallelized_experts": num_parallelized_experts,
            }
        expert_layers = sorted({layer_idx for layer_idx, _, _ in expert_entries})
        expected_expert_entries = {
            (layer_idx, expert_idx, kind)
            for layer_idx in expert_layers
            for expert_idx in range(num_experts)
            for kind in ("gate_proj", "up_proj", "down_proj")
        }
        missing_expert_entries = expected_expert_entries.difference(expert_entries)
        if missing_expert_entries:
            sample = ", ".join(f"expert {expert_idx} {kind}" for expert_idx, kind in sorted(missing_expert_entries)[:3])
            raise ValueError(f"GLM-MoE-DSA is missing required expert weights: {sample}.")

        active_expert_keys = {key for _, key in expert_entries.values()}
        for key in weight_map:
            if key.endswith(cls._SCALE_SUFFIX):
                weight_key = key[: -len(cls._SCALE_SUFFIX)]
                if weight_key in active_expert_keys or weight_key in base_entries:
                    consumed_scale_keys.add(key)
                elif key not in excluded_keys:
                    exclude(key, "GLM FP8 scale is not consumed by the active slice")

        for reason, keys in excluded_by_reason.items():
            context.exclude_raw_keys(keys, reason=reason)

        def load_dequantized(get_tensor, key: str, target_dtype: torch.dtype) -> torch.Tensor:
            tensor = get_tensor(TensorRef(key))
            scale_key = f"{key}{cls._SCALE_SUFFIX}"
            if scale_key in consumed_scale_keys:
                tensor = cls._dequantize_fp8_weight(
                    tensor,
                    get_tensor(TensorRef(scale_key)),
                    block_size,
                )
                return tensor.to(target_dtype)
            return _convert_checkpoint_tensor_dtype(key, tensor, target_dtype)

        # MLA derivation consumes kv_b_proj directly alongside q_b_proj. Remove
        # those raw keys from their ordinary shard task so each source tensor has
        # exactly one owner, even when the two projections are in different shards.
        derived_kv_keys = {
            f"{key[: -len('.q_b_proj.weight')]}.kv_b_proj.weight"
            for key in base_entries
            if key.endswith(cls._Q_B_PROJ_SUFFIX)
        }
        for key in derived_kv_keys:
            if key in base_entries:
                del base_entries[key]

        base_by_shard: dict[str, list[str]] = {}
        for key, shard_name in base_entries.items():
            base_by_shard.setdefault(shard_name, []).append(key)

        from QEfficient.transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
            derive_glm_mla_parameters,
            split_glm_moe_dsa_q_b_proj,
        )

        for shard_index, (shard_name, keys) in enumerate(sorted(base_by_shard.items())):
            source_keys = tuple(sorted(keys))
            input_keys = list(source_keys)
            for key in source_keys:
                scale_key = f"{key}{cls._SCALE_SUFFIX}"
                if scale_key in consumed_scale_keys:
                    input_keys.append(scale_key)
            output_keys = list(source_keys)
            for key in source_keys:
                scale_key = f"{key}{cls._SCALE_SUFFIX}"
                if scale_key in consumed_scale_keys:
                    output_keys.append(scale_key)
            derived_keys_by_q_b: dict[str, tuple[str, ...]] = {}
            for key in source_keys:
                if key.endswith(cls._Q_B_PROJ_SUFFIX):
                    prefix = key[: -len(".q_b_proj.weight")]
                    kv_b_key = f"{prefix}.kv_b_proj.weight"
                    if kv_b_key in weight_map:
                        derived_keys = tuple(
                            f"{prefix}.{name}"
                            for name in (
                                "q_up",
                                "q_rope",
                                "k_up",
                                "v_up",
                                "per_head_q_up",
                                "per_head_k_up",
                                "per_head_k_up_normal",
                                "per_head_v_up",
                                "fusedqk",
                            )
                        )
                        derived_keys_by_q_b[key] = derived_keys
                        output_keys.extend(derived_keys)
                        kv_scale_key = f"{kv_b_key}{cls._SCALE_SUFFIX}"
                        if kv_b_key not in input_keys:
                            input_keys.append(kv_b_key)
                        if kv_scale_key in consumed_scale_keys and kv_scale_key not in input_keys:
                            input_keys.append(kv_scale_key)
                    else:
                        derived_keys_by_q_b[key] = (
                            f"{prefix}.q_up",
                            f"{prefix}.q_rope",
                        )
                        output_keys.extend(derived_keys_by_q_b[key])
            input_refs = _task_refs(input_keys)
            output_refs = _task_refs(output_keys, "final")

            def runner(
                get_tensor,
                target_dtype,
                source_keys=source_keys,
                output_refs=output_refs,
                derived_keys_by_q_b=derived_keys_by_q_b,
            ):
                outputs = {}
                output_by_key = {ref.key: ref for ref in output_refs}
                for key in source_keys:
                    tensor = load_dequantized(get_tensor, key, target_dtype)
                    outputs[output_by_key[key]] = tensor
                    scale_key = f"{key}{cls._SCALE_SUFFIX}"
                    if scale_key in consumed_scale_keys:
                        outputs[output_by_key[scale_key]] = get_tensor(TensorRef(scale_key))
                    if key in derived_keys_by_q_b:
                        prefix = key[: -len(".q_b_proj.weight")]
                        kv_b_key = f"{prefix}.kv_b_proj.weight"
                        if kv_b_key in weight_map:
                            derived = derive_glm_mla_parameters(
                                tensor,
                                load_dequantized(get_tensor, kv_b_key, target_dtype),
                                num_heads=config.num_attention_heads,
                                q_lora_rank=config.q_lora_rank,
                                kv_lora_rank=config.kv_lora_rank,
                                qk_nope_head_dim=config.qk_nope_head_dim,
                                qk_rope_head_dim=config.qk_rope_head_dim,
                                v_head_dim=config.v_head_dim,
                            )
                            outputs.update(
                                {output_by_key[f"{prefix}.{name}"]: value for name, value in derived.items()}
                            )
                        else:
                            q_up, q_rope = split_glm_moe_dsa_q_b_proj(
                                tensor,
                                config.num_attention_heads,
                                config.qk_nope_head_dim,
                                config.qk_rope_head_dim,
                            )
                            outputs[output_by_key[f"{prefix}.q_up"]] = q_up
                            outputs[output_by_key[f"{prefix}.q_rope"]] = q_rope
                return outputs

            output_file = f"model_{shard_index:04d}.safetensors"
            task_plan = CheckpointTaskPlan(
                task_id=f"{cls.TRANSFORM_ID}:base:{shard_index}",
                input_refs=input_refs,
                source_files=tuple(sorted({weight_map[key] for key in input_keys})),
                output_file=output_file,
                estimated_peak_bytes=_estimate_task_bytes(
                    context.source_dir,
                    weight_map,
                    input_keys,
                    context.target_dtype,
                    output_copies=2,
                ),
                params=TaskParams(
                    cls.TRANSFORM_ID,
                    _task_values(output_keys=tuple(output_keys), output_file=output_file),
                ),
            )
            task_plan.append_stage(
                CheckpointStage(
                    stage_id="dequantize_and_derive",
                    input_refs=input_refs,
                    output_refs=output_refs,
                    params=TaskParams(cls.TRANSFORM_ID, _task_values(output_keys=tuple(output_keys))),
                    runner=runner,
                    labels=("dequantize", "derive_mla"),
                )
            )
            context.add_task_plan(task_plan, layout_transform_id=cls.TRANSFORM_ID)

        expert_lock = _GLM_CHECKPOINT_EXPERT_LOCK
        expert_layers = sorted({layer_idx for layer_idx, _, _ in expert_entries})
        for layer_idx in expert_layers:
            layer_entries = {
                (expert_idx, kind): (shard_name, key)
                for (entry_layer_idx, expert_idx, kind), (shard_name, key) in expert_entries.items()
                if entry_layer_idx == layer_idx
            }
            layer_experts = sorted({expert_idx for expert_idx, _ in layer_entries})
            if layer_experts != list(range(num_experts)):
                raise ValueError(
                    f"GLM layer {layer_idx} has experts {layer_experts}, expected {list(range(num_experts))}."
                )

            for kind_index, kind in enumerate(("gate_proj", "up_proj", "down_proj")):
                entries = tuple(layer_entries[(expert_idx, kind)] for expert_idx in range(num_experts))
                input_keys = []
                for _, key in entries:
                    input_keys.append(key)
                    scale_key = f"{key}{cls._SCALE_SUFFIX}"
                    if scale_key in consumed_scale_keys:
                        input_keys.append(scale_key)
                input_refs = _task_refs(input_keys)
                output_key = f"model.layers.{layer_idx}.mlp.moe_weights.{kind.removesuffix('_proj')}"
                output_refs = _task_refs((output_key,), "final")
                output_file = f"model_glm_experts_layer_{layer_idx:05d}_{kind_index:02d}.safetensors"

                def expert_runner(
                    get_tensor,
                    target_dtype,
                    entries=entries,
                    output_ref=output_refs[0],
                    parallel_layout=expert_parallel_layout,
                ):
                    with expert_lock:
                        first = load_dequantized(get_tensor, entries[0][1], target_dtype)
                        stacked = torch.empty((num_experts, first.shape[1], first.shape[0]), dtype=target_dtype)
                        stacked[0] = first.transpose(0, 1)
                        del first
                        for expert_idx, (_, key) in enumerate(entries[1:], start=1):
                            tensor = load_dequantized(get_tensor, key, target_dtype)
                            stacked[expert_idx] = tensor.transpose(0, 1)
                            del tensor
                        if parallel_layout is not None:
                            from QEfficient.transformers.moe.weights import pack_expert_parallel_tensor

                            stacked = pack_expert_parallel_tensor(
                                stacked,
                                num_pipeline_stages=parallel_layout["num_pipeline_stages"],
                                num_parallelized_experts=parallel_layout["num_parallelized_experts"],
                            )
                        return {output_ref: stacked}

                task_plan = CheckpointTaskPlan(
                    task_id=f"{cls.TRANSFORM_ID}:experts:{layer_idx}:{kind}",
                    input_refs=input_refs,
                    source_files=tuple(sorted({shard for shard, _ in entries})),
                    output_file=output_file,
                    estimated_peak_bytes=_estimate_task_bytes(
                        context.source_dir,
                        weight_map,
                        input_keys,
                        context.target_dtype,
                        output_copies=2,
                    ),
                    params=TaskParams(
                        cls.TRANSFORM_ID,
                        _task_values(
                            layer=layer_idx,
                            kind=kind,
                            output_file=output_file,
                            expert_parallel_layout=expert_parallel_layout,
                        ),
                    ),
                )
                task_plan.append_stage(
                    CheckpointStage(
                        stage_id="dequantize_and_stack",
                        input_refs=input_refs,
                        output_refs=output_refs,
                        params=TaskParams(
                            cls.TRANSFORM_ID,
                            _task_values(layer=layer_idx, kind=kind, expert_parallel_layout=expert_parallel_layout),
                        ),
                        runner=expert_runner,
                        labels=("dequantize", "stack"),
                    )
                )
                context.add_task_plan(task_plan, layout_transform_id=cls.TRANSFORM_ID)

    @classmethod
    def apply(
        cls,
        src: Path,
        out: Path,
        target_dtype: torch.dtype = torch.float32,
        model_config=None,
        **kwargs,
    ) -> bool:
        """Write a dequantized configured-layer GLM-MoE-DSA checkpoint slice."""
        sentinel = out / _SENTINEL
        if sentinel.exists():
            logger.info("GlmMoeDsaReducedCheckpointTransform: prepared checkpoint exists, skipping.")
            return False
        num_hidden_layers = getattr(model_config, "num_hidden_layers", None)
        if not isinstance(num_hidden_layers, int) or num_hidden_layers <= 0:
            raise ValueError("GLM-MoE-DSA weight-free export requires a positive num_hidden_layers value.")

        block_size = cls._weight_block_size(model_config)
        weight_map = read_weight_map(src)
        if not cls.is_applicable(weight_map, model_config=model_config):
            raise ValueError("Checkpoint does not use the supported GLM-5.3 FP8 per-expert layout.")

        base_entries: dict[str, str] = {}
        expert_entries: dict[tuple[int, int, str], tuple[str, str]] = {}
        for key, shard_name in weight_map.items():
            layer_match = cls._LAYER_RE.match(key)
            if layer_match is not None and int(layer_match.group(1)) >= model_config.num_hidden_layers:
                continue
            if key.startswith("model.mtp"):
                continue
            expert_match = cls._EXPERT_RE.match(key)
            if expert_match is not None:
                layer_idx = int(expert_match.group(2))
                if layer_idx < num_hidden_layers:
                    expert_idx = int(expert_match.group(3))
                    expert_entries[(layer_idx, expert_idx, expert_match.group(4))] = (shard_name, key)
                continue
            if key.endswith(cls._SCALE_SUFFIX):
                continue
            base_entries[key] = shard_name

        num_experts = getattr(model_config, "n_routed_experts", None) or getattr(
            model_config, "num_local_experts", None
        )
        if num_experts is None:
            num_experts = len({expert_idx for _, expert_idx, _ in expert_entries})
        expert_layers = sorted({layer_idx for layer_idx, _, _ in expert_entries})
        expected_expert_entries = {
            (layer_idx, expert_idx, kind)
            for layer_idx in expert_layers
            for expert_idx in range(num_experts)
            for kind in ("gate_proj", "up_proj", "down_proj")
        }
        missing_expert_entries = expected_expert_entries.difference(expert_entries)
        if missing_expert_entries:
            sample = ", ".join(f"expert {idx} {kind}" for idx, kind in sorted(missing_expert_entries)[:3])
            raise ValueError(f"GLM-MoE-DSA is missing required expert weights: {sample}.")

        out.mkdir(parents=True, exist_ok=True)
        copy_checkpoint_aux_files(src, out)
        new_weight_map: dict[str, str] = {}
        entries_by_shard: dict[str, list[str]] = {}
        for key, shard_name in base_entries.items():
            entries_by_shard.setdefault(shard_name, []).append(key)

        from QEfficient.transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
            derive_glm_mla_parameters,
            split_glm_moe_dsa_q_b_proj,
        )

        def _load_dequantized(key: str, checkpoint=None) -> torch.Tensor:
            shard_name = weight_map[key]
            if checkpoint is not None:
                tensor = checkpoint.get_tensor(key)
            else:
                with safe_open(str(src / shard_name), framework="pt") as source_checkpoint:
                    tensor = source_checkpoint.get_tensor(key)
            scale_key = f"{key}{cls._SCALE_SUFFIX}"
            if scale_key in weight_map:
                scale_shard = weight_map[scale_key]
                if checkpoint is not None and scale_shard == shard_name:
                    scale = checkpoint.get_tensor(scale_key)
                else:
                    with safe_open(str(src / scale_shard), framework="pt") as scale_checkpoint:
                        scale = scale_checkpoint.get_tensor(scale_key)
                return cls._dequantize_fp8_weight(tensor, scale, block_size).to(target_dtype)
            return _convert_checkpoint_tensor_dtype(key, tensor, target_dtype)

        for shard_index, (shard_name, keys) in enumerate(sorted(entries_by_shard.items())):
            tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(src / shard_name), framework="pt") as checkpoint:
                for key in keys:
                    tensor = _load_dequantized(key, checkpoint)
                    tensors[key] = tensor
                    if key.endswith(cls._Q_B_PROJ_SUFFIX):
                        prefix = key[: -len(".q_b_proj.weight")]
                        kv_b_key = f"{prefix}.kv_b_proj.weight"
                        if kv_b_key in weight_map:
                            derived = derive_glm_mla_parameters(
                                tensor,
                                _load_dequantized(kv_b_key),
                                num_heads=model_config.num_attention_heads,
                                q_lora_rank=model_config.q_lora_rank,
                                kv_lora_rank=model_config.kv_lora_rank,
                                qk_nope_head_dim=model_config.qk_nope_head_dim,
                                qk_rope_head_dim=model_config.qk_rope_head_dim,
                                v_head_dim=model_config.v_head_dim,
                            )
                            tensors.update({f"{prefix}.{name}": value for name, value in derived.items()})
                        else:
                            q_up, q_rope = split_glm_moe_dsa_q_b_proj(
                                tensor,
                                model_config.num_attention_heads,
                                model_config.qk_nope_head_dim,
                                model_config.qk_rope_head_dim,
                            )
                            tensors[f"{prefix}.q_up"] = q_up
                            tensors[f"{prefix}.q_rope"] = q_rope

            out_name = f"model_{shard_index:04d}.safetensors"
            atomic_save(tensors, out / out_name)
            new_weight_map.update({key: out_name for key in tensors})

        for layer_idx in expert_layers:
            layer_entries = {
                (expert_idx, kind): (shard_name, key)
                for (entry_layer_idx, expert_idx, kind), (shard_name, key) in expert_entries.items()
                if entry_layer_idx == layer_idx
            }
            for kind_index, kind in enumerate(("gate_proj", "up_proj", "down_proj")):
                entries_for_kind: dict[str, list[tuple[int, str]]] = {}
                for expert_idx in range(num_experts):
                    shard_name, expert_key = layer_entries[(expert_idx, kind)]
                    entries_for_kind.setdefault(shard_name, []).append((expert_idx, expert_key))

                first_key = layer_entries[(0, kind)][1]
                with safe_open(str(src / weight_map[first_key]), framework="pt") as checkpoint:
                    first_shape = checkpoint.get_slice(first_key).get_shape()
                stacked = torch.empty((num_experts, first_shape[1], first_shape[0]), dtype=target_dtype)
                for shard_name, shard_entries in sorted(entries_for_kind.items()):
                    with safe_open(str(src / shard_name), framework="pt") as checkpoint:
                        for expert_idx, expert_key in shard_entries:
                            stacked[expert_idx] = _load_dequantized(expert_key, checkpoint).transpose(0, 1)

                canonical_kind = kind.removesuffix("_proj")
                canonical_key = f"model.layers.{layer_idx}.mlp.moe_weights.{canonical_kind}"
                out_name = f"model_glm_experts_layer_{layer_idx:05d}_{kind_index:02d}.safetensors"
                expert_parallel_layout = kwargs.get("expert_parallel_layout")
                if expert_parallel_layout is not None:
                    from QEfficient.transformers.moe.weights import pack_expert_parallel_tensor

                    num_pipeline_stages = int(expert_parallel_layout["num_pipeline_stages"])
                    num_parallelized_experts = int(expert_parallel_layout["num_parallelized_experts"])
                    if num_experts != num_pipeline_stages * num_parallelized_experts:
                        raise ValueError(
                            "GLM EP checkpoint layout is inconsistent with the checkpoint: "
                            f"{num_experts} experts != {num_pipeline_stages} stages * "
                            f"{num_parallelized_experts} parallel experts"
                        )
                    stacked = pack_expert_parallel_tensor(
                        stacked,
                        num_pipeline_stages=num_pipeline_stages,
                        num_parallelized_experts=num_parallelized_experts,
                    )
                atomic_save({canonical_key: stacked}, out / out_name)
                new_weight_map[canonical_key] = out_name
                del stacked

        write_index(out, new_weight_map)
        sentinel.touch()
        logger.info("GlmMoeDsaReducedCheckpointTransform: done -> %s", out)
        return True


# ---------------------------------------------------------------------------
# Internal stacker helper for MoE layers
# ---------------------------------------------------------------------------
