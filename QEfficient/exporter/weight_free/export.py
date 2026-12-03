# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# ----------------------------------------------------------------------------

import hashlib
import inspect
import json
import time
from pathlib import Path
from typing import Any

import onnx
import onnx_ir as ir
import torch
from accelerate import init_empty_weights

from QEfficient.exporter.weight_free.checkpoint_key_resolver import promote_initializers_and_build_spec
from QEfficient.exporter.weight_free.weight_spec import load_weight_spec, resolve_weight_spec_path, save_weight_spec
from QEfficient.utils import load_json, resolve_torch_dtype
from QEfficient.utils.checkpoint_utils import resolve_checkpoint_dir
from QEfficient.utils.export_profiler import (
    PROFILER,
    dynamo_phase_report,
    loop_unroll_budget,
    maybe_cprofile,
    torch_export_internals_timed,
)
from QEfficient.utils.logging_utils import QEFFLogger
from QEfficient.utils.torch_patches import (
    dynamo_invoke_subgraph_fallback_env,
    isolate_invoke_subgraph_cache,
    preserve_subfunction_source_lines,
)

logger = QEFFLogger.get_logger("INFRA")


_TORCH_ONNX_STACK_TRACE_KEY = "pkg.torch.onnx.stack_trace"


def _strip_torch_onnx_stack_traces(model_proto: onnx.ModelProto) -> int:
    """Remove only PyTorch's debug stack-trace metadata from an ONNX model."""
    removed = 0

    def strip_nodes(nodes) -> None:
        nonlocal removed
        for node in nodes:
            for index in range(len(node.metadata_props) - 1, -1, -1):
                if node.metadata_props[index].key == _TORCH_ONNX_STACK_TRACE_KEY:
                    del node.metadata_props[index]
                    removed += 1
            for attribute in node.attribute:
                if attribute.HasField("g"):
                    strip_nodes(attribute.g.node)
                for graph in attribute.graphs:
                    strip_nodes(graph.node)

    strip_nodes(model_proto.graph.node)
    for function in model_proto.functions:
        strip_nodes(function.node)
    for training_info in model_proto.training_info:
        strip_nodes(training_info.initialization.node)
        strip_nodes(training_info.algorithm.node)
    return removed


def _to_meta(value: Any) -> Any:
    """Recursively move tensor-like example inputs to equivalent meta tensors."""
    if isinstance(value, torch.Tensor):
        return torch.empty_like(value, device="meta")
    if isinstance(value, tuple):
        return tuple(_to_meta(item) for item in value)
    if isinstance(value, list):
        return [_to_meta(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_meta(item) for key, item in value.items()}
    return value


def _iter_weight_free_configs(qeff_model):
    model = getattr(qeff_model, "model", None)
    nested_model = getattr(model, "model", None)

    for config in (
        getattr(model, "config", None),
        getattr(qeff_model, "config", None),
        getattr(getattr(model, "vision_model", None), "config", None),
        getattr(getattr(nested_model, "vision_model", None), "config", None),
        getattr(nested_model, "config", None),
    ):
        if config is not None:
            yield config


def _resolve_weight_free_config(qeff_model):
    return next(_iter_weight_free_configs(qeff_model), None)


def _resolve_weight_free_target_dtype(qeff_model) -> torch.dtype:
    configs = list(_iter_weight_free_configs(qeff_model))
    if not configs and qeff_model is not None:
        configs = [qeff_model]
    target_dtype = None
    dtype_config = None
    for config in configs:
        for attr in ("torch_dtype", "dtype"):
            dtype = getattr(config, attr, None)
            if dtype is None:
                continue
            target_dtype = resolve_torch_dtype(dtype)
            dtype_config = config
            break
        if target_dtype is not None:
            break
    if dtype_config is None and configs:
        dtype_config = configs[0]
    target_dtype = resolve_torch_dtype(target_dtype, default=torch.float32)
    if dtype_config is not None:
        dtype_config.torch_dtype = target_dtype
        dtype_config.dtype = target_dtype
    return target_dtype


def _build_qeff_quantization_config(config_cls, quantization_config: dict):
    """Construct a QEff quantization config from checkpoint metadata."""
    config_kwargs = dict(quantization_config)
    if "quant_method" not in config_kwargs and "quant_type" in config_kwargs:
        config_kwargs["quant_method"] = config_kwargs["quant_type"]

    supported_kwargs = inspect.signature(config_cls).parameters
    return config_cls(**{key: value for key, value in config_kwargs.items() if key in supported_kwargs})


def _preserve_non_persistent_buffers(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return generated buffers that must stay materialized in the exported graph."""
    preserved_buffers = {}
    for module_name, module in model.named_modules():
        for buffer_name in module._non_persistent_buffers_set:
            buffer = module._buffers.get(buffer_name)
            if buffer is not None:
                full_name = f"{module_name}.{buffer_name}" if module_name else buffer_name
                preserved_buffers[full_name] = buffer.detach().cpu()
    return preserved_buffers


def _restore_non_persistent_buffers(model: torch.nn.Module, preserved_buffers: dict[str, torch.Tensor]) -> None:
    """Restore generated buffers after ``to_empty(device='meta')`` removes their data."""
    for full_name, buffer in preserved_buffers.items():
        module_path, _, buffer_name = full_name.rpartition(".")
        module = model.get_submodule(module_path) if module_path else model
        module._buffers[buffer_name] = buffer


def _restore_embedded_initializers(onnx_program, preserved_buffers: dict[str, torch.Tensor]) -> None:
    """Replace meta ONNX initializers for generated buffers with their captured values."""
    for name, tensor in preserved_buffers.items():
        initializer = onnx_program.model.graph.initializers.get(name)
        if initializer is not None:
            if tensor.dtype == torch.bfloat16:
                from onnx_ir.tensor_adapters import TorchTensor

                initializer.const_value = TorchTensor(tensor, name=name)
            else:
                initializer.const_value = ir.Tensor(
                    tensor,
                    dtype=initializer.dtype,
                    shape=initializer.shape,
                    name=name,
                )


def _cast_model_to_weightfree_dtype(model, target_dtype: torch.dtype):
    """Cast a model while retaining GLM router correction-bias precision."""
    preserved_router_biases = []
    if getattr(getattr(model, "config", None), "model_type", None) == "glm_moe_dsa":
        for module in model.modules():
            bias = getattr(module, "e_score_correction_bias", None)
            if isinstance(bias, torch.Tensor) and bias.is_floating_point():
                preserved_router_biases.append((module, bias.dtype))

    model = model.to(dtype=target_dtype)
    for module, source_dtype in preserved_router_biases:
        bias = getattr(module, "e_score_correction_bias", None)
        if not isinstance(bias, torch.Tensor) or bias.dtype == source_dtype:
            continue
        if isinstance(bias, torch.nn.Parameter):
            bias.data = bias.data.to(dtype=source_dtype)
        else:
            module.e_score_correction_bias = bias.to(dtype=source_dtype)
    return model


def _run_quantizer_for_wf(qeff_model, target_dtype: torch.dtype):
    """Finish preparing a meta-device QEfficient wrapper for weight-free tracing, in place."""
    model_ref = qeff_model.hash_params.get("pretrained_model_name_or_path")
    if not model_ref:
        raise ValueError(
            "Weight-free export requires checkpoint metadata. "
            "Pass `pretrained_model_name_or_path=...` when constructing the QEff model manually."
        )

    config = _resolve_weight_free_config(qeff_model)
    quant_config = getattr(config, "quantization_config", None)

    if quant_config is not None:
        # For quantized models the meta model must use the same quantized layer types as the
        # checkpoint so that ONNX initializer names match the checkpoint's storage keys.
        # qeff_model.model was built via from_config (no real quantized checkpoint load), so
        # Mxfp4GptOssExpertDequantizeTransform already ran as a no-op during __init__ and will
        # not undo the replacement applied here.
        from QEfficient.transformers.quantizers.auto import (
            QEFF_AUTO_QUANTIZATION_CONFIG_MAPPING,
            QEFF_AUTO_QUANTIZER_MAPPING,
        )

        # quantization_config may be a plain dict (AutoConfig.from_pretrained) or a proper
        # config object (QEFFAutoModelForCausalLM.from_pretrained). Determine the quantization
        # type first so model-specific weight-free paths can bypass the ordinary quantizer.
        if isinstance(quant_config, dict):
            quant_type = quant_config.get("quant_method") or quant_config.get("quant_type")
        else:
            quant_method = getattr(quant_config, "quant_method", None) or getattr(quant_config, "quant_type", None)
            quant_type = quant_method.value if hasattr(quant_method, "value") else quant_method

        model_type = getattr(qeff_model.model.config, "model_type", None)
        if quant_type == "fp8" and model_type == "glm_moe_dsa":
            # The GLM checkpoint transform dequantizes FP8 weights into the floating-point
            # parameters already present on the meta model. Running the generic FP8 quantizer
            # would change the module/initializer contract, while to_empty() would discard
            # generated RoPE parameters such as sin_cached and cos_cached.
            qeff_model.model = _cast_model_to_weightfree_dtype(qeff_model.model, target_dtype)
            return qeff_model

        # Normalize dictionary metadata only for paths that use the ordinary quantizer.
        if isinstance(quant_config, dict):
            config_cls = QEFF_AUTO_QUANTIZATION_CONFIG_MAPPING.get(quant_type)
            if config_cls is None:
                raise NotImplementedError(
                    f"Weight-free export is not implemented for quantization type '{quant_type}'. Supported: mxfp4"
                )
            quant_config = _build_qeff_quantization_config(config_cls, quant_config)

        if quant_type == "fp8" and model_type == "deepseek_v4":
            preserved_buffers = _preserve_non_persistent_buffers(qeff_model.model)
            qeff_model.model = qeff_model.model.to(dtype=target_dtype)
            qeff_model.model.to_empty(device="meta")
            qeff_model._weight_free_embedded_buffers = preserved_buffers
            return qeff_model

        if quant_type == "fp8" and getattr(qeff_model.model.config, "model_type", None) == "deepseek_v4":
            preserved_buffers = _preserve_non_persistent_buffers(qeff_model.model)
            qeff_model.model = qeff_model.model.to(dtype=target_dtype)
            qeff_model.model.to_empty(device="meta")
            qeff_model._weight_free_embedded_buffers = preserved_buffers
            return qeff_model

        quantizer_cls = QEFF_AUTO_QUANTIZER_MAPPING.get(quant_type) if quant_type else None
        if quantizer_cls is None:
            raise NotImplementedError(
                f"Weight-free export is not implemented for quantization type '{quant_type}'. Supported: mxfp4"
            )
        quantizer = quantizer_cls(quant_config)
        # Run inside init_empty_weights so newly created quantized layer buffers stay on
        # the meta device and are treated as weight-spec entries, not embedded constants.
        with init_empty_weights(include_buffers=True):
            quantizer._process_model_before_weight_loading(qeff_model.model)
        preserved_buffers = _preserve_non_persistent_buffers(qeff_model.model)
        qeff_model.model.to_empty(device="meta")
        _restore_non_persistent_buffers(qeff_model.model, preserved_buffers)
    else:
        qeff_model.model = _cast_model_to_weightfree_dtype(qeff_model.model, target_dtype)

    return qeff_model


def _resolve_expert_parallel_checkpoint_layout(qeff_model) -> dict[str, Any] | None:
    """Return the EP weight layout that must also be materialized on disk."""
    config = qeff_model.model.config
    architectures = getattr(config, "architectures", None) or []
    is_glm_moe_dsa = (
        "GlmMoeDsaForCausalLM" in architectures
        or getattr(config, "model_type", None) == "glm_moe_dsa"
    )
    if not is_glm_moe_dsa:
        return None
    hash_params = getattr(qeff_model, "hash_params", {}) or {}
    flavour = hash_params.get("moe_prefill_flavour")
    flavour = getattr(flavour, "value", flavour)
    if flavour != "expert_parallel":
        return None

    layout_fields = {
        "num_pipeline_stages": "moe_prefill_num_pipeline_stages",
        "num_parallelized_experts": "moe_prefill_num_parallelized_experts",
    }
    layout = {name: hash_params.get(param_name) for name, param_name in layout_fields.items()}
    if any(value is None for value in layout.values()):
        raise ValueError(
            "Weight-free EP export requires num_pipeline_stages and num_parallelized_experts "
            "in the model's resolved export parameters."
        )
    layout = {name: int(value) for name, value in layout.items()}
    if any(value <= 0 for value in layout.values()):
        raise ValueError(f"Invalid weight-free EP checkpoint layout: {layout}")
    return {"flavour": flavour, "layout_version": 1, **layout}
def _prune_unused_fake_initializers(onnx_program) -> None:
    """Remove FakeTensor initializers not referenced by any graph node.

    During weight-free dynamo export, meta-device parameters that are not
    actually consumed in the forward graph can end up as orphan initializers.
    Serialising them fails (no data to write), so we drop them here before save.
    """
    from torch._subclasses.fake_tensor import FakeTensor

    initializers = onnx_program.model.graph.initializers
    used_names = {name for node in onnx_program.model.graph for name in node.inputs}
    used_names.update(output.name for output in onnx_program.model.graph.outputs)
    for name in list(initializers):
        const_value = getattr(initializers[name], "const_value", None)
        raw_value = getattr(const_value, "raw", None)
        if isinstance(raw_value, FakeTensor) and name not in used_names:
            del initializers[name]


def _materialize_lifted_attention_mask_zero_initializers(onnx_program) -> bool:
    """Replace meta scalar zero constants from Transformers attention masks with real CPU tensors."""
    initializers = onnx_program.model.graph.initializers
    replacements = {}

    for name, init_value in initializers.items():
        if "lifted_tensor" not in name:
            continue

        const_value = getattr(init_value, "const_value", None)
        raw_value = getattr(const_value, "raw", None)
        if (
            not isinstance(raw_value, torch.Tensor)
            or not getattr(raw_value, "is_meta", False)
            or raw_value.numel() != 1
        ):
            continue

        for node in onnx_program.model.graph:
            if getattr(node, "op_type", None) != "Where":
                continue
            inputs = list(getattr(node, "inputs", ()))
            if len(inputs) < 2 or getattr(inputs[1], "name", None) != name:
                continue

            metadata = getattr(node, "metadata_props", {}) or {}
            metadata_text = "\n".join(str(value) for value in metadata.values())
            if "aten.where.ScalarOther" not in metadata_text or "create_bidirectional_mask" not in metadata_text:
                continue

            replacements[name] = torch.zeros(tuple(raw_value.shape), dtype=raw_value.dtype)
            break

    if not replacements:
        return False

    onnx_program.apply_weights(replacements)
    return True


def _materialize_computed_initializers(onnx_program, qeff_model) -> None:
    """Materialize model-generated constants before serializing a meta graph."""
    from torch.onnx._internal.exporter._core import TorchTensor

    get_initializers = getattr(qeff_model.model, "get_weightfree_computed_initializers", None)
    if not callable(get_initializers):
        return
    for name, value in get_initializers().items():
        initializer = onnx_program.model.graph.initializers.get(name)
        if initializer is not None:
            initializer.const_value = TorchTensor(value.detach().cpu().contiguous(), name=name)


def _prepared_checkpoint_hash(
    model_ref: str,
    target_dtype: torch.dtype,
    active_group_transform_id: str,
    plan_payload: dict | None = None,
) -> str:
    """Return a 12-char content-addressable hash for the prepared checkpoint.

    The plan fingerprint describes exactly what is written, so it is the only
    weight-layout input. MoE export flavour, P and E/P are deliberately absent:
    every flavour reads the same canonical tensors.
    """
    content = {
        "model_ref": model_ref,
        "target_dtype": str(target_dtype),
        "active_group": active_group_transform_id,
        "plan": plan_payload or {},
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:12]


def _prepare_checkpoint_for_weight_free_export(
    qeff_model,
    model_ref: str,
    target_dtype: torch.dtype,
) -> str:
    """Prepare a checkpoint directory for weight-free ONNX export.

    Parameters
    ----------
    qeff_model
        QEfficient model wrapper that provides checkpoint transform classes.
    model_ref : str
        Local model path or Hugging Face Hub model id.
    target_dtype : torch.dtype
        Floating-point dtype expected by the exported ONNX graph.

    Returns
    -------
    str
        Path to the prepared checkpoint directory.
    """
    from QEfficient.base.checkpoint_transforms import CheckpointTransformPipeline
    from QEfficient.utils.cache import QEFF_CHECKPOINT_HOME

    source_dir = resolve_checkpoint_dir(model_ref)
    hash_params = dict(qeff_model.hash_params)
    text_config = getattr(qeff_model.model.config, "text_config", None) or qeff_model.model.config
    orig_kv_heads = getattr(text_config, "orig_kv_heads", None)
    if orig_kv_heads is not None:
        hash_params["orig_kv_heads"] = int(orig_kv_heads)
    expert_parallel_layout = _resolve_expert_parallel_checkpoint_layout(qeff_model)
    if expert_parallel_layout is not None:
        hash_params["moe_prefill_flavour"] = expert_parallel_layout["flavour"]
        hash_params["moe_prefill_num_pipeline_stages"] = expert_parallel_layout["num_pipeline_stages"]
        hash_params["moe_prefill_num_parallelized_experts"] = expert_parallel_layout["num_parallelized_experts"]
    prep_pipeline = CheckpointTransformPipeline(transforms=qeff_model._checkpoint_transforms)
    plan, active_group_id = prep_pipeline.build_plan(
        source_dir,
        target_dtype,
        config=getattr(qeff_model.model, "config", None),
        hash_params=hash_params,
    )
    model_config = getattr(qeff_model.model, "config", None)
    plan_payload = plan.fingerprint_payload()
    if getattr(model_config, "model_type", None) == "glm_moe_dsa":
        plan_payload = {**plan_payload, "glm_router_correction_bias_dtype": "preserve-source-v1"}
    if expert_parallel_layout is not None:
        plan_payload = {**plan_payload, "expert_parallel_layout": expert_parallel_layout}
    is_deepseek_v4 = getattr(model_config, "model_type", None) == "deepseek_v4"
    num_hidden_layers = getattr(model_config, "num_hidden_layers", None)
    if is_deepseek_v4:
        plan_payload = {**plan_payload, "num_hidden_layers": num_hidden_layers}

    prepared_hash = _prepared_checkpoint_hash(
        model_ref=model_ref,
        target_dtype=target_dtype,
        active_group_transform_id=active_group_id,
        plan_payload=plan_payload,
    )
    prepared_name = source_dir.name + f"-qeff-prepared-{prepared_hash}"
    if QEFF_CHECKPOINT_HOME:
        prepared_out = QEFF_CHECKPOINT_HOME.expanduser() / prepared_name
    else:
        prepared_out = source_dir.parent / prepared_name

    return str(
        prep_pipeline.apply(
            src=source_dir,
            out=prepared_out,
            target_dtype=target_dtype,
            config=model_config,
            hash_params=hash_params,
            plan=plan,
        )
    )


def export_weight_free_onnx(
    qeff_model,
    onnx_path: Path,
    example_inputs: dict[str, torch.Tensor],
    input_names: list[str],
    output_names: list[str],
    dynamic_shapes: dict[str, Any],
    export_kwargs: dict[str, Any],
    onnx_transform_kwargs: dict[str, Any],
):
    """Export a QEfficient model to ONNX with checkpoint weights externalized.

    Parameters
    ----------
    qeff_model
        Loaded QEfficient model wrapper used as the source of config and export options.
    onnx_path : Path
        Destination path where the dynamo export is saved.
    example_inputs : Dict[str, torch.Tensor]
        Example inputs used to trace the model.
    input_names : List[str]
        ONNX graph input names.
    output_names : List[str]
        ONNX graph output names.
    dynamic_shapes : Dict[str, Any]
        Dynamo export dynamic shape specification.
    export_kwargs : Dict[str, Any]
        Additional keyword arguments forwarded to ``torch.onnx.export``.
    onnx_transform_kwargs : Dict[str, Any]
        ONNX transform options carried through the export flow.

    Returns
    -------
    tuple
        Meta QEfficient model, updated ONNX transform kwargs, and cleanup callback.
    """
    target_dtype = _resolve_weight_free_target_dtype(qeff_model)
    meta_qeff_model = _run_quantizer_for_wf(qeff_model, target_dtype)

    from QEfficient.base.modeling_qeff import _build_blocked_translation_table

    export_kwargs.setdefault("custom_translation_table", {}).update(
        _build_blocked_translation_table(meta_qeff_model.model)
    )

    # export_wrapper (the @export_wrapper decorator on _export) already ran
    # _setup_onnx_subfunctions on this same object before calling into this
    # function, and already has temporarily_enable_nested_compile_regions active
    # around the whole call chain — meta_qeff_model is qeff_model is self, mutated
    # in place, not a clone. Re-running subfunction setup here would only be
    # necessary if _run_quantizer_for_wf's quantizer rewrite (which runs after
    # export_wrapper's setup) changed the repeated decoder-block class itself;
    # quantizer rewrites replace layer types inside a decoder block (e.g. MoE
    # experts), not the decoder block class, so the classes export_wrapper already
    # resolved remain correct.

    PROFILER.reset()
    meta_example_inputs = _to_meta(example_inputs)
    model_ref = meta_qeff_model.hash_params["pretrained_model_name_or_path"]

    meta_qeff_model.model.requires_grad_(False)
    PROFILER.note("loop_unroll_budget", loop_unroll_budget(meta_qeff_model.model))
    PROFILER.note("export_kwargs", {k: v for k, v in export_kwargs.items() if k != "custom_translation_table"})
    with PROFILER.stage("torch.onnx.export (capture + decompose + translate)"):
        with (
            dynamo_invoke_subgraph_fallback_env(),
            isolate_invoke_subgraph_cache(),
            preserve_subfunction_source_lines(),
            torch_export_internals_timed(),
            maybe_cprofile(Path(onnx_path).parent),
        ):
            onnx_program = torch.onnx.export(
                meta_qeff_model.model,
                args=(),
                f=None,
                kwargs=meta_example_inputs,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=None,
                dynamic_shapes=dynamic_shapes,
                **export_kwargs,
            )
    dynamo_phase_report()
    if onnx_program is None:
        raise RuntimeError("torch.onnx.export returned None for weight-free dynamo export")
    _restore_embedded_initializers(onnx_program, getattr(meta_qeff_model, "_weight_free_embedded_buffers", {}))

    with PROFILER.stage("checkpoint preparation"):
        prep_start = time.perf_counter()
        if meta_qeff_model._use_original_checkpoint:
            from QEfficient.utils.checkpoint_utils import resolve_checkpoint_dir

            prepared_model_ref = str(resolve_checkpoint_dir(model_ref))
            logger.info("Using original checkpoint directly for weight-free export: %s", prepared_model_ref)
        else:
            prepared_model_ref = _prepare_checkpoint_for_weight_free_export(meta_qeff_model, model_ref, target_dtype)
        prep_duration_seconds = time.perf_counter() - prep_start
    logger.info(
        "Weight-free checkpoint preparation completed in %.2fs: %s",
        prep_duration_seconds,
        prepared_model_ref,
    )

    with PROFILER.stage("weight spec build"):
        spec = promote_initializers_and_build_spec(
            onnx_program=onnx_program,
            model_ref=prepared_model_ref,
            model_name=qeff_model.model_name,
            qeff_model=meta_qeff_model,
        )
    with PROFILER.stage("prune + save raw ONNX"):
        _prune_unused_fake_initializers(onnx_program)
        _materialize_computed_initializers(onnx_program, meta_qeff_model)
        _materialize_lifted_attention_mask_zero_initializers(onnx_program)
        # ONNXProgram.model_proto returns a freshly serialized copy of its IR model.
        # Save that edited ModelProto directly after removing debug stack traces.
        model_proto = onnx_program.model_proto
        removed_stack_traces = _strip_torch_onnx_stack_traces(model_proto)
        logger.info("Removed %d PyTorch ONNX stack-trace metadata entries", removed_stack_traces)
        onnx.save_model(model_proto, str(onnx_path))
        save_weight_spec(resolve_weight_spec_path(onnx_path), spec)

    return meta_qeff_model, onnx_transform_kwargs


def embed_weight_spec_as_metadata(model, weight_spec_path) -> None:
    """Embed weight_spec.json into the ONNX model as com.qti.aisw.extdata metadata.

    The QAIC compiler reads this key to locate and load external checkpoint weights
    at compile time.
    """

    weight_spec_json = json.dumps(load_json(Path(weight_spec_path)), separators=(",", ":"), sort_keys=True)
    model.metadata_props.append(onnx.StringStringEntryProto(key="com.qti.aisw.extdata", value=weight_spec_json))


def link_prepared_checkpoint_dir(onnx_path: Path, weight_spec_path: Path) -> None:
    """Place the checkpoint directory referenced by the weight spec next to the ONNX export.

    Weight specs store checkpoint files relative to their checkpoint root.
    Keeping this link beside the ONNX lets the compiler resolve those paths when
    it consumes the embedded weight spec.
    """
    spec = load_weight_spec(Path(weight_spec_path))
    prepared_out = Path(spec.model_id).expanduser()
    symlink = Path(onnx_path).parent / prepared_out.name
    if prepared_out.exists():
        prepared_out = prepared_out.resolve()
        if symlink.is_symlink() and symlink.resolve(strict=False) != prepared_out:
            symlink.unlink()
        if symlink.exists():
            return
        try:
            symlink.symlink_to(prepared_out, target_is_directory=prepared_out.is_dir())
        except OSError as exc:
            logger.warning(
                "Could not create symlink %s -> %s: %s. "
                "Checkpoint files may not resolve at compile time if paths are relative.",
                symlink,
                prepared_out,
                exc,
            )
