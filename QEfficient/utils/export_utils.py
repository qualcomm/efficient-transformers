# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

import copy
import inspect
import re
import warnings
from collections import Counter
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Optional

import onnx
import torch
from torch import nn
from torch.export import Dim

from QEfficient.base.onnx_transforms import (
    CustomOpTransform,
    DeduplicateRepeatedSubgraphTransform,
    InlineV4CtxGatherRowsDynamoWrapperTransform,
    LocalizeFunctionReduceSumAxesTransform,
    PreserveNestedCacheRetainedStateTransform,
    RenameFunctionOutputsTransform,
    RenameRepeatedSubgraphTransform,
    RenameWsubNodesTransform,
)
from QEfficient.proxy.modeling_utils import (
    _get_language_config,
    _get_layer_signature,
    _get_signature_horizon,
    _get_vision_config,
    _get_vision_num_layers,
)
from QEfficient.transformers.cache_utils import InvalidIndexProvider
from QEfficient.utils.cache import QEFF_HOME
from QEfficient.utils.constants import (
    _KNOWN_DECODER_LAYER_ATTR_PATHS,
    _KNOWN_DECODER_LAYER_SUFFIXES,
    DYNAMO_DIM_MAX_BATCH_SIZE,
    DYNAMO_DIM_MIN_COMP_CTX_LENGTHS,
    WAV2VEC2_MAX_SEQ_LEN,
)
from QEfficient.utils.hash_utils import create_export_hash
from QEfficient.utils.logging_utils import QEFFLogger, log_api_arguments
from QEfficient.utils.runtime_requirements import validate_dynamo_export_requirements
from QEfficient.utils.torch_patches import (
    apply_torch_patches,
    temporarily_enable_nested_compile_regions,
    undo_torch_patches,
)

logger = QEFFLogger.get_logger("INFRA")
ONNX_SUBFUNCTION_VERSION = 4
DEEPSEEK_WEIGHT_FREE_SUBFUNCTION_VERSION = 5


def _onnx_subfunction_version(qeff_model) -> int:
    has_export_transform = callable(getattr(qeff_model.model, "get_onnx_transforms_for_export", None))
    if getattr(qeff_model, "_weight_free", False) and has_export_transform:
        return DEEPSEEK_WEIGHT_FREE_SUBFUNCTION_VERSION
    return ONNX_SUBFUNCTION_VERSION


_EXPORT_FROM_COMPILE = ContextVar("export_from_compile", default=False)


@contextmanager
def export_from_compile():
    """Suppress the direct-export deprecation warning during compilation."""
    token = _EXPORT_FROM_COMPILE.set(True)
    try:
        yield
    finally:
        _EXPORT_FROM_COMPILE.reset(token)


def reorder_inputs_by_signature(model, example_inputs, dynamic_shapes=None):
    """Reorder example_inputs (and optional dynamic_shapes) to match model.forward signature.

    torch.export requires inputs and dynamic_shapes to follow the forward parameter order
    so that each shape constraint binds to the correct input tensor.
    """
    sig_keys = list(inspect.signature(model.forward).parameters.keys())
    sig_key_set = set(sig_keys)
    ordered_inputs = {}
    for k in sig_keys:
        if k in example_inputs:
            ordered_inputs[k] = example_inputs[k]
    reordered_inputs = {**ordered_inputs, **{k: v for k, v in example_inputs.items() if k not in sig_key_set}}
    if dynamic_shapes is not None:
        # Legacy dynamic_axes may also describe outputs. torch.export accepts
        # constraints only for actual forward inputs, so discard output-only
        # entries while preserving any valid **kwargs inputs.
        reordered_shapes = {key: dynamic_shapes.get(key, {}) for key in reordered_inputs}
        if getattr(getattr(model, "config", None), "model_type", None) in {
            "minimax_m3_vl",
            "minimax_m3_vl_text",
        }:

            def _concretize(spec, value):
                if torch.is_tensor(value) and isinstance(spec, dict):
                    return {axis: int(value.shape[axis]) for axis in spec}
                if isinstance(spec, (list, tuple)) and isinstance(value, (list, tuple)):
                    return type(spec)(_concretize(s, v) for s, v in zip(spec, value))
                if isinstance(spec, dict) and isinstance(value, dict):
                    return {key: _concretize(item, value.get(key)) for key, item in spec.items()}
                return spec

            reordered_shapes = {key: _concretize(spec, reordered_inputs[key]) for key, spec in reordered_shapes.items()}
        return reordered_inputs, reordered_shapes
    return reordered_inputs, None


def build_dynamo_export_kwargs(export_kwargs):
    """Prepare export kwargs for dynamo (torch.export) path.

    Sets dynamo=True, default report/optimize flags, and injects DYNAMO_CUSTOM_OP_TABLE
    into custom_translation_table. Returns a new dict; does not mutate the input.
    """
    from QEfficient.customop.dynamo_ops import DYNAMO_CUSTOM_OP_TABLE
    from QEfficient.utils import constants

    kwargs = dict(export_kwargs)
    kwargs.setdefault("report", False)
    kwargs.setdefault("optimize", False)
    kwargs["dynamo"] = True
    kwargs["opset_version"] = constants.ONNX_DYNAMO_EXPORT_OPSET
    kwargs["custom_translation_table"] = {
        **(kwargs.pop("custom_translation_table", None) or {}),
        **DYNAMO_CUSTOM_OP_TABLE,
    }
    return kwargs


def convert_dynamic_axes_to_dynamic_shapes(
    dynamic_axes: dict[str, dict[int, str]],
    model_config=None,
    example_inputs=None,
    qaic_config: dict | None = None,
) -> dict[str, Any]:
    """
    Convert ONNX dynamic_axes format to torch.export dynamic_shapes format.

    Parameters
    ----------
    dynamic_axes : Dict[str, Dict[int, str]]
        ONNX-style axes map, e.g.
        {"input_ids": {0: "batch_size", 1: "seq_len"},
         "past_key.0": {0: "batch_size", 2: "ctx_len"}, ...}
    model_config : optional
        The HuggingFace model config object (model.config). Used to read:
          - max_position_embeddings  -> upper bound for seq_len / ctx_len dims
          - sliding_window           -> upper bound for sliding_window dim
        When None, safe defaults are used for all bounds and model-type-specific
        passes are skipped.
    example_inputs : optional
        Concrete export inputs used to identify dimensions that are statically
        specialized by the traced graph, such as singleton vision axes and
        one-token decode sequence length.
    qaic_config : optional
        QAIC topology settings. When retained-state axes include
        ``local_batch_size``, ``attn_dp`` declares that the model batch is the
        derived dimension ``attn_dp * local_batch_size``.

    Returns
    -------
    Dict[str, Any]
        torch.export dynamic_shapes dict with Dim objects, suitable for
        torch.onnx.export(dynamic_shapes=...).
    """
    text_config = getattr(model_config, "text_config", None)
    max_seq_len = getattr(model_config, "max_position_embeddings", None)
    if max_seq_len is None:
        max_seq_len = getattr(text_config, "max_position_embeddings", 1024)
    model_type = getattr(model_config, "model_type", None)
    batch_min = 1 if model_type in {"gpt_oss", "minimax_m3_vl", "minimax_m3_vl_text"} else 2

    observed_dim_values: dict[str, set[int]] = {}
    if example_inputs is not None:
        for input_name, axes_map in dynamic_axes.items():
            sample = example_inputs.get(input_name)
            if not isinstance(sample, torch.Tensor):
                continue
            for axis_idx, dim_name in axes_map.items():
                if axis_idx < sample.ndim:
                    observed_dim_values.setdefault(dim_name, set()).add(int(sample.shape[axis_idx]))

    has_local_batch_size = any(
        dim_name == "local_batch_size" for axes_map in dynamic_axes.values() for dim_name in axes_map.values()
    )
    attn_dp = int((qaic_config or {}).get("attn_dp", 1) or 1)
    local_batch_factor = attn_dp if has_local_batch_size and attn_dp > 1 else 1

    dim_registry: dict[str, Any] = {}

    def resolve_dim(dim_name: str, input_name: str):
        if dim_name not in dim_registry:
            if (
                ("seq_len" in dim_name and model_type in {"glm_moe_dsa", "qwen3_5_moe"})
                or (
                    "seq_len" in dim_name
                    and observed_dim_values.get(dim_name) == {1}
                    and model_type
                    in {
                        "qwen3_vl",
                        "qwen3_vl_moe",
                        "qwen3_5",
                        "qwen3_5_moe",
                        "qwen3_5_text",
                        "qwen3_5_moe_text",
                    }
                )
                or (dim_name == "vision_batch_size" and observed_dim_values.get(dim_name) == {1})
            ):
                dim_registry[dim_name] = Dim.STATIC
            elif "local_ctx_len" in dim_name:
                dim_registry[dim_name] = Dim("local_ctx_len", min=1, max=max_seq_len)
            elif dim_name == "local_batch_size":
                dim_registry[dim_name] = Dim(
                    "local_batch_size", min=1, max=DYNAMO_DIM_MAX_BATCH_SIZE // local_batch_factor
                )
            elif dim_name == "time" and observed_dim_values.get(dim_name) == {1}:
                dim_registry[dim_name] = Dim("time")
            elif observed_dim_values.get(dim_name) == {1}:
                dim_registry[dim_name] = Dim.STATIC if model_type == "glm_moe_dsa" else Dim.AUTO
            elif dim_name == "batch_size" and model_type == "glm_moe_dsa":
                # GLM DSA can fold batch across attention-DP lanes. Dynamo may
                # specialize it to the export batch for a concrete DP layout.
                dim_registry[dim_name] = Dim.STATIC
            elif dim_name == "batch_size" and local_batch_factor > 1:
                dim_registry[dim_name] = local_batch_factor * resolve_dim("local_batch_size", input_name)
            elif dim_name == "batch_size":
                dim_registry[dim_name] = Dim("batch_size", min=batch_min, max=DYNAMO_DIM_MAX_BATCH_SIZE)
            elif dim_name == "full_batch_size":
                dim_registry[dim_name] = Dim(
                    "full_batch_size",
                    min=batch_min + 1,
                    max=DYNAMO_DIM_MAX_BATCH_SIZE,
                )
            elif model_type == "wav2vec2" and input_name == "input_values" and dim_name == "seq_len":
                # Wav2Vec2's input sequence is raw audio samples, not transformer positions.
                dim_registry[dim_name] = Dim("seq_len", min=2, max=WAV2VEC2_MAX_SEQ_LEN)
            elif "seq_len" in dim_name:
                seq_min = 1 if model_type in {"glm_moe_dsa", "minimax_m3_vl", "minimax_m3_vl_text"} else 2
                dim_registry[dim_name] = Dim("seq_len", min=seq_min, max=max_seq_len)
            elif "comp_ctx_lengths" in dim_name:
                dim_registry[dim_name] = Dim(
                    "comp_ctx_lengths",
                    min=DYNAMO_DIM_MIN_COMP_CTX_LENGTHS,
                    max=max_seq_len,
                )
            elif "encoder_ctx_len" in dim_name:
                # Encoder-decoder cross-attention cache length (e.g. Whisper); independent from the
                # decoder's ctx_len, so it must not share that symbol.
                dim_registry[dim_name] = Dim(
                    "encoder_ctx_len", min=2, max=getattr(model_config, "max_source_positions", max_seq_len)
                )
            elif "decoder_ctx_len" in dim_name:
                # Whisper names its decoder KV-cache axis "decoder_ctx_len" (to disambiguate from
                # encoder_ctx_len) but get_specializations keys the compiled specialization the same
                # way; the symbol embedded in the exported graph must match that key exactly, so it
                # can't fall through to the generic "ctx_len" branch below.
                dim_registry[dim_name] = Dim("decoder_ctx_len", min=2, max=max_seq_len)
            elif "pooled_ctx_len" in dim_name:
                dim_registry[dim_name] = Dim("pooled_ctx_len", min=2, max=max_seq_len)
            elif dim_name.startswith("compressed_ctx_len_"):
                dim_registry[dim_name] = Dim(dim_name, min=1, max=max_seq_len)
            elif model_type in {"minimax_m3_vl", "minimax_m3_vl_text"} and "ctx_len" in dim_name:
                dim_registry[dim_name] = Dim(dim_name, min=1, max=max_seq_len)
            elif model_type == "glm_moe_dsa" and "ctx_len" in dim_name:
                dim_registry[dim_name] = Dim.STATIC
            elif "ctx_len" in dim_name:
                dim_registry[dim_name] = Dim("ctx_len", min=1, max=max_seq_len)
            elif "sliding_window" in dim_name:
                dim_registry[dim_name] = Dim(
                    "sliding_window",
                    min=1,
                    max=getattr(model_config, "sliding_window", max_seq_len),
                )
            else:
                dim_registry[dim_name] = Dim(dim_name)
        return dim_registry[dim_name]

    dynamic_shapes: dict[str, Any] = {}
    past_keys: dict[int, Any] = {}
    past_values: dict[int, Any] = {}
    conv_states: dict[int, Any] = {}
    recurrent_states: dict[int, Any] = {}
    compressed_kv_layers: dict[int, Any] = {}
    k_pe_layers: dict[int, Any] = {}
    deepseek_v4_past_states: dict[int, list[Any]] = {}
    indexer_key_layers: dict[int, Any] = {}
    # Encoder-decoder models (e.g. Whisper) carry separate self- and cross-attention
    # caches per layer instead of the plain decoder-only past_key./past_value. pair.
    past_key_self_layers: dict[int, Any] = {}
    past_value_self_layers: dict[int, Any] = {}
    past_key_cross_layers: dict[int, Any] = {}
    past_value_cross_layers: dict[int, Any] = {}

    for input_name, axes_map in dynamic_axes.items():
        # Dynamic axes metadata also contains retained-state outputs. They use
        # names such as ``past_key.0_RetainedState`` but are not inputs to the
        # torch.export pytree, so do not parse their suffix as a layer index.
        if input_name.endswith(("_RetainedState", "_InternalRetainedState")):
            continue

        # Folded GLM cache dimensions are derived from fixed DP/CP topology
        # values. Keep their distinct names in ONNX dynamic_axes metadata, but
        # leave them static for torch.export, which cannot express B/DP or T/CP
        # relationships and correctly infers these traced dimensions as static.
        resolved = {
            axis_idx: resolve_dim(dim_name, input_name)
            for axis_idx, dim_name in axes_map.items()
            if not dim_name.startswith("glm_")
            # Whisper's decoder mask construction (cache_position.reshape(-1, 1)) only holds for
            # batch_size == 1, which is the only batch size it runs with today; keeping this axis
            # static avoids tracing through that latent bsz>1 bug during export.
            and not (model_type == "whisper" and dim_name == "batch_size")
        }

        if input_name.startswith("past_key_self."):
            past_key_self_layers[int(input_name.split(".")[1])] = resolved
        elif input_name.startswith("past_value_self."):
            past_value_self_layers[int(input_name.split(".")[1])] = resolved
        elif input_name.startswith("past_key_cross."):
            past_key_cross_layers[int(input_name.split(".")[1])] = resolved
        elif input_name.startswith("past_value_cross."):
            past_value_cross_layers[int(input_name.split(".")[1])] = resolved
        elif input_name.startswith("indexer_key."):
            indexer_key_layers[int(input_name.rsplit(".", maxsplit=1)[1])] = resolved
        elif model_type == "deepseek_v4" and input_name.startswith("past_"):
            _, layer_idx = input_name.rsplit(".", maxsplit=1)
            deepseek_v4_past_states.setdefault(int(layer_idx), []).append(resolved)
        elif input_name.startswith("past_key."):
            past_keys[int(input_name.split(".")[1])] = resolved
        elif input_name.startswith("past_value."):
            past_values[int(input_name.split(".")[1])] = resolved
        elif input_name.startswith("conv_state."):
            conv_states[int(input_name.split(".")[1])] = resolved
        elif input_name.startswith("recurrent_state."):
            recurrent_states[int(input_name.split(".")[1])] = resolved
        elif input_name.startswith("compressed_kv."):
            compressed_kv_layers[int(input_name.split(".")[1])] = resolved
        elif input_name.startswith("k_pe."):
            k_pe_layers[int(input_name.split(".")[1])] = resolved
        elif input_name.startswith(("indexer_key.", "index_key.")):
            indexer_key_layers[int(input_name.split(".")[1])] = resolved
        else:
            dynamic_shapes[input_name] = resolved

    cache_layer_indices = set(past_keys) | set(past_values) | set(conv_states) | set(recurrent_states)
    if cache_layer_indices:
        max_layer = max(cache_layer_indices)
        dynamic_shapes["past_key_values"] = [
            [
                past_keys.get(i, conv_states.get(i, {})),
                past_values.get(i, recurrent_states.get(i, {})),
            ]
            for i in range(max_layer + 1)
        ]

    if past_key_self_layers or past_value_self_layers or past_key_cross_layers or past_value_cross_layers:
        max_layer = max(
            list(past_key_self_layers.keys())
            + list(past_value_self_layers.keys())
            + list(past_key_cross_layers.keys())
            + list(past_value_cross_layers.keys())
        )
        # Order matches QEffWhisperForConditionalGeneration.get_dummy_inputs: [key_self, value_self, key_cross, value_cross] per layer.
        dynamic_shapes["past_key_values"] = [
            [
                past_key_self_layers.get(i, {}),
                past_value_self_layers.get(i, {}),
                past_key_cross_layers.get(i, {}),
                past_value_cross_layers.get(i, {}),
            ]
            for i in range(max_layer + 1)
        ]

    if compressed_kv_layers or k_pe_layers:
        max_layer = max(list(compressed_kv_layers.keys()) + list(k_pe_layers.keys()))
        dynamic_shapes["compressed_kvs"] = [
            [compressed_kv_layers.get(i, {}), k_pe_layers.get(i, {})] for i in range(max_layer + 1)
        ]

    if indexer_key_layers:
        index_key_name = "index_keys" if model_type == "minimax_m3_vl" else "indexer_key_cache"
        dynamic_shapes[index_key_name] = [
            resolved for _, resolved in sorted(indexer_key_layers.items(), key=lambda item: item[0])
        ]

    if deepseek_v4_past_states:
        max_layer = max(deepseek_v4_past_states)
        dynamic_shapes["past_key_values"] = [deepseek_v4_past_states.get(i, []) for i in range(max_layer + 1)]

    return dynamic_shapes


def _resolve_attr_path(root, attr_path):
    current = root
    for attr in attr_path.split("."):
        if current is None or not hasattr(current, attr):
            return None
        current = getattr(current, attr)
    return current


def _extract_repeated_block_class(candidate):
    if isinstance(candidate, (nn.ModuleList, nn.Sequential, list, tuple)):
        modules = [item for item in candidate if isinstance(item, nn.Module)]
        if len(modules) < 2:
            return None
        first_cls = modules[0].__class__
        if all(isinstance(item, first_cls) for item in modules):
            return first_cls
    return None


def _discover_submodule_classes_for_export(model):
    discovered = set()

    for attr_path in _KNOWN_DECODER_LAYER_ATTR_PATHS:
        candidate = _resolve_attr_path(model, attr_path)
        repeated_cls = _extract_repeated_block_class(candidate)
        if repeated_cls is not None:
            discovered.add(repeated_cls)

    if discovered:
        return discovered

    if not hasattr(model, "named_modules"):
        return discovered

    for module_name, module in model.named_modules():
        if not module_name:
            continue
        if not module_name.endswith(_KNOWN_DECODER_LAYER_SUFFIXES):
            continue
        repeated_cls = _extract_repeated_block_class(module)
        if repeated_cls is None:
            continue
        cls_name = repeated_cls.__name__.lower()
        if any(token in cls_name for token in ("layer", "block", "decoder", "encoder")):
            discovered.add(repeated_cls)

    return discovered


def get_decoder_layer_classes_for_export(model):
    get_submodules_for_export = getattr(model, "get_submodules_for_export", None)
    if get_submodules_for_export is not None:
        try:
            submodule_classes = get_submodules_for_export()
            if submodule_classes:
                if inspect.isclass(submodule_classes):
                    return [submodule_classes]
                # Preserve hook order and duplicate classes because dynamo uses this list to name repeated functions.
                return [cls for cls in submodule_classes if inspect.isclass(cls)]
        except Exception as exc:
            logger.warning(
                f"get_submodules_for_export failed for {model.__class__.__name__}: "
                f"{type(exc).__name__}: {exc}. Falling back to auto-discovery."
            )

    discovered = _discover_submodule_classes_for_export(model)
    if discovered:
        logger.info(
            "Auto-discovered repeated submodule classes for export: "
            + ", ".join(sorted(cls.__name__ for cls in discovered))
        )
        return sorted(discovered, key=lambda cls: cls.__name__)
    return []


def _ordered_decoder_layer_classes(model, decoder_layer_classes):
    """Order decoder classes by first occurrence in model execution order.

    Dynamo emits repeated regions in module order. Sorting heterogeneous
    decoder classes can associate a generated function name with the wrong
    function body; classes not reachable from the model keep a deterministic
    fallback order.
    """
    remaining = {cls for cls in decoder_layer_classes if inspect.isclass(cls)}
    ordered = []
    for module in model.modules():
        module_class = module.__class__
        if module_class in remaining:
            ordered.append(module_class)
            remaining.remove(module_class)
    return ordered + sorted(remaining, key=lambda cls: cls.__name__)


def _function_proto_id(function_proto) -> tuple[str, str]:
    return function_proto.domain, function_proto.name


def _node_function_id(node) -> tuple[str, str]:
    return node.domain, node.op_type


def _format_function_id(function_id: tuple[str, str]) -> str:
    domain, name = function_id
    return f"{domain}::{name}" if domain else name


def _decoder_function_call_nodes(onnx_model, function_ids: set[tuple[str, str]]):
    """Return top-level decoder function calls in graph execution order."""
    return [node for node in onnx_model.graph.node if _node_function_id(node) in function_ids]


def _function_call_counts(onnx_model, function_ids: set[tuple[str, str]]) -> Counter:
    """Count top-level decoder function calls by exact ONNX function variant."""
    return Counter(_node_function_id(node) for node in _decoder_function_call_nodes(onnx_model, function_ids))


_VISION_MASK_ONLY_ATTENTION_SIGNATURES = {
    (("layer_type", "window_attention"),),
    (("layer_type", "full_attention"),),
}


def _allows_shared_vision_function_signature_mix(
    proxy_component: str, signatures: set[tuple[tuple[str, str], ...]]
) -> bool:
    return proxy_component == "vision" and signatures.issubset(_VISION_MASK_ONLY_ATTENTION_SIGNATURES)


def _logical_proxy_signature_info(qeff_model, decoder_call_nodes):
    """Return required and observed proxy signatures when model config supports them."""
    model_config = getattr(getattr(qeff_model, "model", None), "config", None)
    if model_config is None:
        return None

    proxy_component = getattr(qeff_model, "_proxy_component", "language")
    if proxy_component == "vision":
        component_config = _get_vision_config(model_config)
        num_hidden_layers = _get_vision_num_layers(component_config)
    else:
        component_config = _get_language_config(model_config)
        num_hidden_layers = getattr(component_config, "num_hidden_layers", None)

    if not isinstance(num_hidden_layers, int) or num_hidden_layers < 1:
        return None

    signature_horizon = _get_signature_horizon(component_config, num_hidden_layers)
    required_signatures = {_get_layer_signature(component_config, layer_idx) for layer_idx in range(signature_horizon)}
    observed_signatures = [
        _get_layer_signature(component_config, layer_idx) for layer_idx in range(len(decoder_call_nodes))
    ]
    function_signatures = {}
    for node, signature in zip(decoder_call_nodes, observed_signatures):
        function_signatures.setdefault(_node_function_id(node), set()).add(signature)

    return required_signatures, observed_signatures, Counter(observed_signatures), function_signatures


def _proxy_subfunction_validation_classes(qeff_model) -> list[type[nn.Module]]:
    """Return component-layer classes that need repeated proxy subfunction calls."""
    model = qeff_model.model
    proxy_component = getattr(qeff_model, "_proxy_component", "language")

    if proxy_component == "vision":
        get_vision_encoder = getattr(model, "get_qeff_vision_encoder", None)
        if callable(get_vision_encoder):
            try:
                model = get_vision_encoder()
            except Exception as exc:
                logger.warning(
                    f"get_qeff_vision_encoder failed for {model.__class__.__name__}: "
                    f"{type(exc).__name__}: {exc}. Falling back to model-level subfunction validation."
                )
        return get_decoder_layer_classes_for_export(model)

    if qeff_model.__class__.__name__ == "QEffVisionEncoderForTextImageToTextModel":
        return []

    get_language_decoder = getattr(model, "get_qeff_language_decoder", None)
    if callable(get_language_decoder):
        try:
            language_decoder = get_language_decoder()
            language_classes = get_decoder_layer_classes_for_export(language_decoder)
            if language_classes:
                return language_classes
        except Exception as exc:
            logger.warning(
                f"get_qeff_language_decoder failed for {model.__class__.__name__}: "
                f"{type(exc).__name__}: {exc}. Falling back to model-level subfunction validation."
            )

    submodule_classes = get_decoder_layer_classes_for_export(model)
    return [cls for cls in submodule_classes if "vision" not in cls.__name__.lower()]


def _subfunction_target_classes(qeff_model) -> list[type[nn.Module]]:
    """Return module classes to export as ONNX subfunctions."""
    if getattr(qeff_model, "_enable_proxy", False):
        return _proxy_subfunction_validation_classes(qeff_model)
    return get_decoder_layer_classes_for_export(qeff_model.model)


def _validate_proxy_subfunction_calls(qeff_model, onnx_path) -> None:
    """Ensure proxy component subfunctions are repeated enough to be useful performance proxies."""
    if not getattr(qeff_model, "_enable_proxy", False):
        return

    proxy_component = getattr(qeff_model, "_proxy_component", "language")
    decoder_layer_classes = _proxy_subfunction_validation_classes(qeff_model)
    if not decoder_layer_classes:
        return

    target_classnames = {cls.__name__ for cls in decoder_layer_classes}
    onnx_model = onnx.load(onnx_path, load_external_data=False)
    function_ids = {
        _function_proto_id(function_proto)
        for function_proto in onnx_model.functions
        if any(classname in function_proto.name for classname in target_classnames)
    }
    if not function_ids:
        raise RuntimeError(
            "Proxy ONNX subfunction validation failed: no proxy-component subfunctions were found "
            f"for {proxy_component} classes {sorted(target_classnames)}."
        )

    decoder_call_nodes = _decoder_function_call_nodes(onnx_model, function_ids)
    call_counts = _function_call_counts(onnx_model, function_ids)
    exact_function_variant_counts = {
        _format_function_id(function_id): call_counts.get(function_id, 0) for function_id in sorted(function_ids)
    }
    signature_info = _logical_proxy_signature_info(qeff_model, decoder_call_nodes)

    if signature_info is None:
        single_call_functions = {name: count for name, count in exact_function_variant_counts.items() if count <= 1}
        if single_call_functions:
            raise RuntimeError(
                "Proxy ONNX subfunction validation failed: each decoder-layer subfunction must be invoked "
                "more than once for a faithful compiler performance proxy. "
                f"Observed exact function-variant call counts: {exact_function_variant_counts}."
            )
        return

    required_signatures, ordered_signatures, logical_signature_counts, function_signatures = signature_info
    missing_signatures = required_signatures - set(logical_signature_counts)
    underrepresented_signatures = {
        signature: count for signature, count in logical_signature_counts.items() if count < 2
    }
    underrepresented_signatures.update({signature: 0 for signature in missing_signatures})
    mixed_signature_functions = {
        _format_function_id(function_id): sorted(signatures)
        for function_id, signatures in function_signatures.items()
        if len(signatures) > 1 and not _allows_shared_vision_function_signature_mix(proxy_component, signatures)
    }
    unused_function_variants = {name: count for name, count in exact_function_variant_counts.items() if count == 0}

    first_call_signature = ordered_signatures[0] if ordered_signatures else None
    if first_call_signature is None:
        underrepresented_signatures["<missing first decoder call>"] = 0
    elif logical_signature_counts[first_call_signature] < 2:
        underrepresented_signatures[first_call_signature] = logical_signature_counts[first_call_signature]

    if underrepresented_signatures or mixed_signature_functions or unused_function_variants:
        raise RuntimeError(
            "Proxy ONNX subfunction validation failed: each proxy-component subfunction must be "
            "invoked at least twice for a faithful compiler performance proxy. "
            f"Observed exact function-variant call counts: {exact_function_variant_counts}. "
            f"Observed logical layer-signature call counts: {logical_signature_counts}. "
            f"Underrepresented logical signatures: {underrepresented_signatures}. "
            f"Function variants assigned to multiple logical signatures: {mixed_signature_functions}. "
            f"Unused exact function variants: {unused_function_variants}."
        )


def export_wrapper(func):
    """
    Decorator for export methods that orchestrates the complete export lifecycle.

    Responsibilities:
    1. Prepare export directory structure
    2. Generate reproducible hash for export configuration
    3. Setup ONNX subfunction environment (if enabled)
    4. Execute the wrapped export function
    5. Cleanup subfunction environment (if enabled)
    6. Save export metadata

    Args:
        func: The export method to wrap (typically _export)

    Returns:
        Wrapped function with complete export lifecycle management
    """

    def wrapper(self, *args, **kwargs):
        if not _EXPORT_FROM_COMPILE.get():
            warnings.warn(
                "Direct .export() is deprecated. Use .compile() to export and compile with the complete configuration.",
                DeprecationWarning,
                stacklevel=2,
            )

        # Weight-free export always uses Dynamo, even when callers do not pass
        # ``dynamo=True`` explicitly.
        dynamo = kwargs.get("dynamo", False) or getattr(self, "_weight_free", False)
        if dynamo:
            kwargs["dynamo"] = True
        use_onnx_subfunctions = kwargs.pop("use_onnx_subfunctions", False)

        if dynamo:
            validate_dynamo_export_requirements("dynamo=True")
            # VLM component exports pass dynamic_axes positionally. Bind the
            # complete call instead of looking only in kwargs, otherwise the
            # Dynamo export silently receives dynamic_shapes=None and emits a
            # static graph that cannot distinguish compile specializations.
            bound_export_args = inspect.signature(func).bind_partial(self, *args, **kwargs)
            dynamic_axes = bound_export_args.arguments.get("dynamic_axes")
            if dynamic_axes is not None:
                model_config = getattr(self.model, "config", None)
                example_inputs = bound_export_args.arguments.get("example_inputs")
                kwargs["dynamic_shapes"] = convert_dynamic_axes_to_dynamic_shapes(
                    dynamic_axes,
                    model_config,
                    example_inputs,
                    getattr(self.model, "qaic_config", None),
                )

        # Cache probe flag (used for layerwise inspection runs)
        cache_probe = kwargs.pop("_layerwise_cache_probe", False)

        # Default context managers and state trackers
        export_context = nullcontext()
        subfunction_state = None

        # 1. Setup the requested export mode
        if use_onnx_subfunctions:
            # Handles both Path 4 (dynamo + subfunctions) and Path 2 (TorchScript + subfunctions).
            args, kwargs, subfunction_state = _setup_onnx_subfunctions(self, args, kwargs, dynamo=dynamo)
            if dynamo:
                # Wrap only decoder layers (not top-level model) — wrapping top-level breaks dynamic_shapes validation.
                target_classes = subfunction_state.get("decoder_layer_classes") or None
                export_context = temporarily_enable_nested_compile_regions(self.model, target_classes=target_classes)

        # 2. Prepare export directory
        export_dir = _prepare_export_directory(self, kwargs)

        # 3. Generate hash and finalize export directory path
        export_hash, filtered_hash_params = _generate_export_hash(self, args, kwargs, func)
        log_api_arguments(
            "export",
            self.__class__.__name__,
            {"export_hash": export_hash, "hash_params": filtered_hash_params},
        )
        export_dir = export_dir.with_name(export_dir.name + "-" + export_hash)
        kwargs["export_dir"] = export_dir
        self.export_hash = export_hash
        self._export_cache_hit = False

        # Re-inject cache probe flag if needed
        if cache_probe:
            kwargs["_layerwise_cache_probe"] = True

        try:
            # 4. Execute the actual export
            # Keep each decoder layer as a repeated_subgraph; inline_single_use_invoke_subgraph=True
            # would inline single-use layers before ONNX translation, losing _RetainedState wiring.
            dynamo_patch = (
                torch._dynamo.config.patch(inline_single_use_invoke_subgraph=False)
                if use_onnx_subfunctions and dynamo
                else nullcontext()
            )
            # This is an inference export. Without no_grad, the first layer's
            # input has requires_grad=False while later layer inputs have
            # requires_grad=True. PyTorch's region comparison treats their
            # otherwise identical bodies as different subgraphs.
            grad_context = torch.no_grad() if use_onnx_subfunctions and dynamo else nullcontext()
            try:
                with export_context, dynamo_patch, grad_context:
                    onnx_path = func(self, *args, **kwargs)
            except Exception as export_exc:
                QEFFLogger.log_api_failure("export", self.__class__.__name__, export_exc)
                if use_onnx_subfunctions and dynamo:
                    raise RuntimeError(
                        "Export failed with dynamo=True and use_onnx_subfunctions=True "
                        "while nested compile regions were enabled for repeated-subgraph "
                        f"extraction ({type(export_exc).__name__}: {export_exc}). "
                        "Retry export with use_onnx_subfunctions=False for this model/runtime."
                    ) from export_exc
                raise

            if use_onnx_subfunctions:
                _validate_proxy_subfunction_calls(self, onnx_path)

            # 5. Save export metadata (skip when running cache probe)
            if not cache_probe:
                _save_export_metadata(export_dir, filtered_hash_params)

        finally:
            # 6. Always cleanup subfunctions if they were setup
            if use_onnx_subfunctions:
                _cleanup_onnx_subfunctions(self, subfunction_state)

        if getattr(self, "_export_cache_hit", False):
            QEFFLogger.log_event(
                "milestone",
                self.__class__.__name__,
                "ONNX export skipped (cached ONNX).",
                api="export",
                milestone=QEFFLogger.MILESTONE_EXPORT_SKIPPED,
            )
        else:
            QEFFLogger.log_event(
                "milestone",
                self.__class__.__name__,
                "ONNX export completed.",
                api="export",
                milestone=QEFFLogger.MILESTONE_EXPORT_COMPLETE,
            )
        return onnx_path

    return wrapper


def _prepare_export_directory(qeff_model, kwargs) -> Path:
    """
    Prepare and return the base export directory path.

    Args:
        qeff_model: The QEff model instance
        kwargs: Keyword arguments containing optional export_dir

    Returns:
        Path object for the base export directory
    """
    export_dir = kwargs.get("export_dir", None)
    parent_dir = qeff_model.model_architecture or qeff_model.model_name
    return Path(export_dir or (QEFF_HOME / parent_dir / qeff_model.model_name))


def _generate_export_hash(qeff_model, args, kwargs, func):
    """
    Generate export hash from model parameters and export arguments.

    The hash ensures reproducibility and prevents conflicts between
    different export configurations.

    Args:
        qeff_model: The QEff model instance
        args: Positional arguments to the export function
        kwargs: Keyword arguments to the export function
        func: The export function being wrapped

    Returns:
        Tuple of (export_hash: str, filtered_hash_params: dict)
    """
    original_sig = inspect.signature(func)
    params = list(original_sig.parameters.values())[1:]  # Skip 'self'
    new_sig = inspect.Signature(params)
    bound_args = new_sig.bind(*args, **kwargs)
    bound_args.apply_defaults()
    all_args = bound_args.arguments
    if func.__name__ == "_export_layerwise":
        export_kwargs = dict(all_args.get("export_kwargs") or {})
        export_kwargs["_qeff_layerwise_export"] = True
        all_args["export_kwargs"] = export_kwargs

    # Use the model's current configuration for hashing to ensure any post-load modifications are captured
    # TODO: Replace with get_model_config property of modeling classes and remove the if-else
    # Determine the config dict to use, preferring .to_diff_dict() if available
    if hasattr(qeff_model.model, "config") and hasattr(qeff_model.model.config, "to_diff_dict"):
        config_val = qeff_model.model.config.to_diff_dict()
    elif hasattr(qeff_model.model, "model") and hasattr(qeff_model.model.model.config, "to_diff_dict"):
        config_val = qeff_model.model.model.config.to_diff_dict()
    else:
        config_val = qeff_model.model.config

    copy_of_hash_params = copy.deepcopy(qeff_model.hash_params)
    copy_of_hash_params.update(
        {
            "config": config_val,
            "use_onnx_subfunctions": getattr(qeff_model, "_use_onnx_subfunctions", False),
            "onnx_transform_version": 1,
            "dynamo": all_args.get("dynamo", False),
        }
    )
    if all_args.get("dynamo", False):
        # Dynamo node names are compiler/MDP-facing artifacts. Bump this when
        # their post-export normalization changes so cached generic-name ONNX
        # files are not reused.
        copy_of_hash_params["dynamo_node_name_version"] = 1
        if (
            hasattr(qeff_model.model, "config")
            and getattr(qeff_model.model.config, "model_type", None) == "minimax_m3_vl"
        ):
            input_ids = (all_args.get("example_inputs") or {}).get("input_ids")
            if torch.is_tensor(input_ids):
                copy_of_hash_params["onnx_export_batch_size"] = int(input_ids.shape[0])
    if getattr(qeff_model, "_weight_free", False):
        copy_of_hash_params["weight_free"] = True
    if getattr(qeff_model, "_use_original_checkpoint", False):
        copy_of_hash_params["use_original_checkpoint"] = True
    if getattr(qeff_model, "_use_onnx_subfunctions", False):
        copy_of_hash_params["onnx_subfunction_version"] = 4
    # Generate hash from relevant parameters
    export_hash, filtered_hash_params = create_export_hash(
        model_params=copy_of_hash_params,
        output_names=all_args.get("output_names"),
        dynamic_axes=all_args.get("dynamic_axes"),
        blocking_kwargs=all_args.get("blocking_kwargs", None),
        dynamic_shapes=all_args.get("dynamic_shapes"),
        export_kwargs=all_args.get("export_kwargs", None),
        onnx_transform_kwargs=all_args.get("onnx_transform_kwargs", None),
    )

    return export_hash, filtered_hash_params


def _is_glm_multitoken_prefill(model_config, prefill_only: bool, prefill_seq_len: Optional[int]) -> bool:
    is_glm_moe_dsa = (
        getattr(model_config, "model_type", None) == "glm_moe_dsa"
        or "GlmMoeDsaForCausalLM" in (getattr(model_config, "architectures", None) or [])
    )
    is_multitoken_prefill = prefill_seq_len is None or prefill_seq_len > 1
    return is_glm_moe_dsa and prefill_only is True and is_multitoken_prefill


def _setup_onnx_subfunctions(qeff_model, args, kwargs, dynamo=False):
    """
    Setup ONNX subfunction export environment.

    This function prepares the model and environment for exporting with
    ONNX subfunctions enabled. It:
    - Applies necessary torch patches (TorchScript path only)
    - Modifies output names for subfunction compatibility
    - Adds subfunction-specific ONNX transforms
    - Updates export kwargs with module classes

    Args:
        qeff_model: The QEff model instance.
        args: Positional export arguments.
        kwargs: Export keyword arguments (modified in-place).
        dynamo: Whether the dynamo exporter is active. Passed explicitly by the
            caller so this function does not need to read it from kwargs.

    Returns:
        Updated args/kwargs plus cleanup state used to restore the original
        ONNX transform list after export.
    """
    warnings.warn(
        "The subfunction feature is experimental. Please note that using compile "
        "consecutively with and without subfunction may produce inconsistent results."
    )
    orig_use_onnx_subfunctions = getattr(qeff_model, "_use_onnx_subfunctions", False)
    orig_hash_use_subfunctions = qeff_model.hash_params.get("use_onnx_subfunctions", False)
    orig_hash_subfunction_version = qeff_model.hash_params.get("onnx_subfunction_version")
    qeff_model._use_onnx_subfunctions = True
    qeff_model.hash_params["use_onnx_subfunctions"] = True
    qeff_model.hash_params["onnx_subfunction_version"] = 4
    # TorchScript patches are irrelevant on the dynamo path.
    if not dynamo:
        apply_torch_patches()
    InvalidIndexProvider.SUBFUNC_ENABLED = True

    # TorchScript renames _RetainedState → _InternalRetainedState; dynamo keeps _RetainedState for PreserveNestedCacheRetainedStateTransform.
    if not dynamo:
        if "output_names" in kwargs:
            kwargs["output_names"] = [
                re.sub("_RetainedState", "_InternalRetainedState", name)
                if name.endswith("_RetainedState")
                and (
                    "key" in name
                    or "value" in name
                    or "compressed_kv" in name
                    or "k_pe" in name
                    or "conv" in name
                    or "recurrent" in name
                )
                else name
                for name in kwargs["output_names"]
            ]
        else:
            warnings.warn(
                "ONNX subfunctions are enabled, but no retained-state output names were found to rewrite. "
                "Ensure `output_names` includes key/value retained states if subfunction compatibility is required."
            )

    # Work on an instance-local copy and restore it in cleanup. Without this,
    # failed or repeated subfunction exports can leak transforms into later exports.
    original_transforms = list(qeff_model._onnx_transforms)
    qeff_model._onnx_transforms = list(original_transforms)

    # Add subfunction-specific ONNX transforms based on export path
    if dynamo:
        # Dynamo repairs retained cache outputs, collapses duplicate local functions, then assigns semantic names.
        if PreserveNestedCacheRetainedStateTransform not in qeff_model._onnx_transforms:
            qeff_model._onnx_transforms.append(PreserveNestedCacheRetainedStateTransform)
        if DeduplicateRepeatedSubgraphTransform not in qeff_model._onnx_transforms:
            qeff_model._onnx_transforms.append(DeduplicateRepeatedSubgraphTransform)
        if RenameRepeatedSubgraphTransform not in qeff_model._onnx_transforms:
            qeff_model._onnx_transforms.append(RenameRepeatedSubgraphTransform)
    else:
        # TorchScript: RenameFunctionOutputsTransform + CustomOpTransform.
        if RenameFunctionOutputsTransform not in qeff_model._onnx_transforms:
            qeff_model._onnx_transforms.append(RenameFunctionOutputsTransform)
        if CustomOpTransform not in qeff_model._onnx_transforms:
            qeff_model._onnx_transforms.append(CustomOpTransform)
        if RenameWsubNodesTransform not in qeff_model._onnx_transforms:
            qeff_model._onnx_transforms.append(RenameWsubNodesTransform)

    if LocalizeFunctionReduceSumAxesTransform not in qeff_model._onnx_transforms:
        qeff_model._onnx_transforms.append(LocalizeFunctionReduceSumAxesTransform)

    model_config = getattr(qeff_model.model, "config", None)
    is_glm_multitoken_prefill = _is_glm_multitoken_prefill(
        model_config,
        kwargs.get("prefill_only"),
        kwargs.get("prefill_seq_len"),
    )
    if (
        dynamo
        and is_glm_multitoken_prefill
        and InlineV4CtxGatherRowsDynamoWrapperTransform not in qeff_model._onnx_transforms
    ):
        qeff_model._onnx_transforms.append(InlineV4CtxGatherRowsDynamoWrapperTransform)

    # TODO: Handle this in the modelling class QEFFTransformersBase, remove from here.
    decoder_layer_classes = _subfunction_target_classes(qeff_model)
    if decoder_layer_classes:
        if dynamo:
            # Preserve the module execution order when associating heterogeneous
            # decoder classes with generated Dynamo subfunctions.
            ordered_decoder_classes = _ordered_decoder_layer_classes(qeff_model.model, decoder_layer_classes)
            resolved_classnames = [cls.__name__ for cls in ordered_decoder_classes]
            qeff_model._subfunction_target_classnames = resolved_classnames
            onnx_transform_kwargs = dict(kwargs.get("onnx_transform_kwargs") or {})
            onnx_transform_kwargs["target_classnames"] = resolved_classnames
            onnx_transform_kwargs["target_class_modules"] = {
                cls.__name__: cls.__module__ for cls in ordered_decoder_classes
            }
            kwargs["onnx_transform_kwargs"] = onnx_transform_kwargs
        else:
            # TorchScript path: pass class objects for export_modules_as_functions
            kwargs["export_modules_as_functions"] = set(decoder_layer_classes)

    return (
        args,
        kwargs,
        {
            "onnx_transforms": original_transforms,
            "dynamo": dynamo,
            "use_onnx_subfunctions": orig_use_onnx_subfunctions,
            "hash_use_subfunctions": orig_hash_use_subfunctions,
            "hash_subfunction_version": orig_hash_subfunction_version,
            "decoder_layer_classes": decoder_layer_classes if dynamo else None,
        },
    )


def _cleanup_onnx_subfunctions(qeff_model, state=None):
    """
    Cleanup ONNX subfunction export environment.

    Restores the model and environment to pre-subfunction state by:
    - Undoing torch patches (TorchScript path only)
    - Resetting InvalidIndexProvider flag
    - Restoring original ONNX transforms list

    Args:
        qeff_model: The QEff model instance

    Note:
        This function is called in a finally block to ensure cleanup
        even if export fails. Errors during cleanup are logged but
        not re-raised to avoid masking the original exception.
    """
    # TorchScript patches are only applied on the non-dynamo path, so only undo them there.
    if state is None or not state.get("dynamo", False):
        undo_torch_patches()
    InvalidIndexProvider.SUBFUNC_ENABLED = False
    if state is not None and "onnx_transforms" in state:
        qeff_model._onnx_transforms = state["onnx_transforms"]
    if state is not None:
        qeff_model._use_onnx_subfunctions = state.get("use_onnx_subfunctions", False)
        qeff_model.hash_params["use_onnx_subfunctions"] = state.get("hash_use_subfunctions", False)
        if state.get("hash_subfunction_version") is None:
            qeff_model.hash_params.pop("onnx_subfunction_version", None)
        else:
            qeff_model.hash_params["onnx_subfunction_version"] = state["hash_subfunction_version"]


def _save_export_metadata(export_dir: Path, filtered_hash_params: dict):
    """
    Save export metadata to JSON file for reproducibility.

    Args:
        export_dir: Directory where the export was saved
        filtered_hash_params: Dictionary of parameters used for hashing
    """
    # Import here to avoid circular dependency
    from QEfficient.utils._utils import create_json

    hashed_params_path = export_dir / "hashed_export_params.json"
    create_json(hashed_params_path, filtered_hash_params)
    logger.info("Hashed parameters exported successfully.")
