# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""
Weight-free export ONNX structure and ORT parity tests.

Tests export with weight_free=True; Whisper explicitly disables ONNX subfunctions.
Each test validates:
  - ONNX graph structure: _RetainedState outputs, subfunctions, naming
  - Weight-free-specific: unique graph input names, no int64 KV cache inputs
  - HF PT == ORT token parity (weights injected from HF cache via load_weight_free_ort_inputs)

CPU-only. No QAIC hardware required.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime
import pytest
import torch
from transformers import AutoTokenizer

from QEfficient.blocking.attention_blocking import BlockingMode
from QEfficient.exporter.weight_free import load_weight_free_ort_inputs, resolve_weight_spec_path
from QEfficient.exporter.weight_free.export import (
    _build_qeff_quantization_config,
    _strip_torch_onnx_stack_traces,
)
from QEfficient.transformers.embeddings.embedding_utils import POOLING_MAP
from QEfficient.transformers.models.modeling_auto import (
    QEFFAutoModel,
    QEFFAutoModelForCausalLM,
    QEFFAutoModelForCTC,
    QEFFAutoModelForSpeechSeq2Seq,
)
from QEfficient.transformers.quantizers.quantizer_compressed_tensors import QEffFP8Config
from QEfficient.utils import get_num_layers_from_config
from QEfficient.utils.run_utils import ApiRunner

from ._helpers import (
    BATCH_SIZE,
    CTX_LEN,
    PROMPT_LEN,
    WEIGHT_FREE_ASR_MODEL_IDS,
    WEIGHT_FREE_BLOCKING_CAUSAL_LM_MODEL_IDS,
    WEIGHT_FREE_BLOCKING_MODE_CASES,
    WEIGHT_FREE_CAUSAL_LM_MODEL_IDS,
    WEIGHT_FREE_EMBEDDING_MODEL_PARAMS,
    assert_blocked_kv_ops_for_mode,
    assert_has_subfunctions,
    assert_no_int64_kv_cache_inputs,
    assert_retained_state_outputs,
    assert_subfunction_names_match_decoder_class,
    assert_unique_graph_input_names,
    exported_onnx_path,
    load_causal_lm_config,
    load_hf_embedding_model,
    load_hf_model,
    load_tokenizer,
    run_weight_free_ort,
    skip_on_model_fetch_error,
)

_BLOCKING_EXPORT_CASES = [
    pytest.param("llama", blocking_key, id=f"llama-{blocking_key}") for blocking_key in WEIGHT_FREE_BLOCKING_MODE_CASES
]

_BLOCKING_GATHER_EXPORT_MODE_CASES = {
    "kv": {"blocking_mode": "kv", "num_kv_blocks": 2},
    "qkv": {"blocking_mode": "qkv", "num_kv_blocks": 2, "num_q_blocks": 2},
    "hkv": {"blocking_mode": "hkv", "head_block_size": 2, "num_kv_blocks": 2},
    "hqkv": {"blocking_mode": "hqkv", "head_block_size": 2, "num_kv_blocks": 2, "num_q_blocks": 2},
}


def test_weight_free_fp8_config_accepts_checkpoint_scale_format():
    quantization_config = _build_qeff_quantization_config(
        QEffFP8Config,
        {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [128, 128],
        },
    )

    assert quantization_config.activation_scheme == "dynamic"
    assert quantization_config.fmt == "e4m3"
    assert quantization_config.scale_fmt == "ue8m0"
    assert quantization_config.weight_block_size == [128, 128]


def test_weight_free_checkpoint_home_uses_documented_environment_variable(tmp_path):
    environment = {**os.environ, "QEFF_CHECKPOINT_HOME": str(tmp_path), "QEFF_WF_HOME": ""}
    output = subprocess.check_output(
        [sys.executable, "-c", "from QEfficient.utils.cache import QEFF_CHECKPOINT_HOME; print(QEFF_CHECKPOINT_HOME)"],
        env=environment,
        text=True,
    )

    assert output.splitlines()[0].strip() == str(tmp_path)


@pytest.mark.weight_free
@pytest.mark.weight_free_export
@pytest.mark.parametrize("model_type,model_id,pooling", WEIGHT_FREE_EMBEDDING_MODEL_PARAMS)
def test_weight_free_embedding_export_ort_parity(model_type, model_id, pooling, tmp_export_dir):
    """Export an embedding model without weights and validate HF-to-ORT parity."""
    try:
        model_hf = load_hf_embedding_model(model_id)
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        if model_type in {"jina", "nomic"}:
            raise
        skip_on_model_fetch_error(exc, model_id)

    inputs = tokenizer("hello world", return_tensors="pt")
    with torch.no_grad():
        hf_hidden_states = model_hf(**inputs).last_hidden_state
        hf_output = POOLING_MAP[pooling](hf_hidden_states, inputs["attention_mask"])

    qeff_model = QEFFAutoModel.from_pretrained(model_id, pooling=pooling, weight_free=True)
    onnx_path = exported_onnx_path(qeff_model.export(tmp_export_dir, dynamo=True, offload_pt_weights=False))
    assert onnx_path.is_file(), f"Expected ONNX file at {onnx_path}"

    weight_spec_path = resolve_weight_spec_path(onnx_path)
    assert weight_spec_path.is_file(), f"Expected weight spec at {weight_spec_path}"

    onnx_model = onnx.load(str(onnx_path), load_external_data=False)
    graph_input_names = [value.name for value in onnx_model.graph.input]
    assert len(graph_input_names) == len(set(graph_input_names))
    assert {"input_ids", "attention_mask"}.issubset(graph_input_names)

    session = onnxruntime.InferenceSession(str(onnx_path))
    session_input_names = {value.name for value in session.get_inputs()}
    ort_inputs = {name: value.detach().cpu().numpy() for name, value in inputs.items() if name in session_input_names}
    ort_inputs = load_weight_free_ort_inputs(weight_spec_path, ort_inputs)
    ort_output = session.run(None, ort_inputs)[0]

    np.testing.assert_allclose(
        hf_output.detach().cpu().numpy(),
        ort_output,
        rtol=1e-4,
        atol=1e-4,
        err_msg=f"HF PT vs weight-free ORT parity failed for {model_type}",
    )


def test_strip_torch_onnx_stack_traces_preserves_other_metadata_recursively():
    """Strip stack traces from the graph, nested graphs, and local functions only."""

    def add_metadata(node, key, value):
        entry = node.metadata_props.add()
        entry.key = key
        entry.value = value

    nested_node = onnx.helper.make_node("Identity", ["nested_in"], ["nested_out"], name="nested")
    add_metadata(nested_node, "pkg.torch.onnx.stack_trace", "nested trace")
    add_metadata(nested_node, "pkg.torch.onnx.name_scopes", "['layers.0']")
    nested_graph = onnx.helper.make_graph(
        [nested_node],
        "nested_graph",
        [onnx.helper.make_tensor_value_info("nested_in", onnx.TensorProto.FLOAT, [1])],
        [onnx.helper.make_tensor_value_info("nested_out", onnx.TensorProto.FLOAT, [1])],
    )
    else_node = onnx.helper.make_node("Identity", ["else_in"], ["else_out"], name="else_node")
    else_graph = onnx.helper.make_graph(
        [else_node],
        "else_graph",
        [onnx.helper.make_tensor_value_info("else_in", onnx.TensorProto.FLOAT, [1])],
        [onnx.helper.make_tensor_value_info("else_out", onnx.TensorProto.FLOAT, [1])],
    )

    graph_node = onnx.helper.make_node(
        "If", ["condition"], ["result"], then_branch=nested_graph, else_branch=else_graph, name="if_node"
    )
    add_metadata(graph_node, "pkg.torch.onnx.stack_trace", "top-level trace")
    add_metadata(graph_node, "pkg.torch.onnx.name_scopes", "['layers.0']")
    add_metadata(graph_node, "custom.keep", "preserve me")
    graph = onnx.helper.make_graph(
        [graph_node],
        "main_graph",
        [onnx.helper.make_tensor_value_info("condition", onnx.TensorProto.BOOL, [])],
        [onnx.helper.make_tensor_value_info("result", onnx.TensorProto.FLOAT, [1])],
    )
    model_proto = onnx.helper.make_model(graph)

    function = model_proto.functions.add()
    function.name = "test_function"
    function.domain = "test"
    function.input.append("function_in")
    function.output.append("function_out")
    function_node = function.node.add()
    function_node.CopyFrom(onnx.helper.make_node("Identity", ["function_in"], ["function_out"], name="function_node"))
    add_metadata(function_node, "pkg.torch.onnx.stack_trace", "function trace")
    add_metadata(function_node, "pkg.torch.onnx.name_scopes", "['layers.1']")

    assert _strip_torch_onnx_stack_traces(model_proto) == 3
    serialized = io.BytesIO()
    onnx.save_model(model_proto, serialized)
    model_proto = onnx.load_model_from_string(serialized.getvalue())

    top_level_node = model_proto.graph.node[0]
    nested_node = next(attribute.g.node[0] for attribute in top_level_node.attribute if attribute.name == "then_branch")
    function_node = model_proto.functions[0].node[0]
    nodes = [top_level_node, nested_node, function_node]
    assert all(
        not any(entry.key == "pkg.torch.onnx.stack_trace" for entry in node.metadata_props)
        for node in nodes
    )
    assert {entry.key: entry.value for entry in top_level_node.metadata_props} == {
        "pkg.torch.onnx.name_scopes": "['layers.0']",
        "custom.keep": "preserve me",
    }
    assert {entry.key: entry.value for entry in nested_node.metadata_props} == {
        "pkg.torch.onnx.name_scopes": "['layers.0']"
    }
    assert {entry.key: entry.value for entry in function_node.metadata_props} == {
        "pkg.torch.onnx.name_scopes": "['layers.1']"
    }


@pytest.mark.weight_free
@pytest.mark.weight_free_export
@pytest.mark.parametrize(
    "model_type,model_id",
    sorted(WEIGHT_FREE_CAUSAL_LM_MODEL_IDS.items()),
    ids=sorted(WEIGHT_FREE_CAUSAL_LM_MODEL_IDS),
)
def test_weight_free_export_onnx_structure(model_type, model_id, tmp_export_dir):
    """Export with weight_free=True and use_onnx_subfunctions=True, then validate:
    - Correct _RetainedState output count (2 x num_layers)
    - Subfunctions renamed to decoder class names
    - No duplicate graph input names (guards position_ids aliasing regression)
    - No int64 tensor named past_key.X / past_value.X (same regression, dtype check)

    CPU-only. No QAIC hardware or weight injection required.
    """
    try:
        # Build meta-device model — no weights loaded, only shapes.
        # pretrained_model_name_or_path is carried in the QEff model so the export
        # can write weight_spec.json pointing at the HF cache checkpoint.
        config = load_causal_lm_config(model_id)
        config.num_hidden_layers = 2
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(model_id, config=config, weight_free=True)
    except Exception as exc:  # noqa: BLE001
        skip_on_model_fetch_error(exc, model_id)

    onnx_path = exported_onnx_path(
        qeff_model.export(
            tmp_export_dir,
            use_onnx_subfunctions=True,
            offload_pt_weights=False,
        )
    )

    # Shared structure checks
    num_layers = qeff_model.model.config.num_hidden_layers
    assert_retained_state_outputs(onnx_path, expected_count=2 * num_layers)
    assert_has_subfunctions(onnx_path, qeff_model)
    assert_subfunction_names_match_decoder_class(onnx_path, qeff_model)

    # Weight-free-specific regression guards
    assert_unique_graph_input_names(onnx_path)
    assert_no_int64_kv_cache_inputs(onnx_path)


@pytest.mark.weight_free
@pytest.mark.weight_free_export
@pytest.mark.parametrize("model_type,blocking_key", _BLOCKING_EXPORT_CASES)
def test_weight_free_export_applies_causal_lm_blocking_from_qaic_config(model_type, blocking_key, tmp_export_dir):
    """Direct CausalLM weight-free export honors qaic_config blocking modes."""
    use_onnx_subfunctions = True
    model_id = WEIGHT_FREE_CAUSAL_LM_MODEL_IDS.get(model_type, model_type)
    qaic_config = dict(WEIGHT_FREE_BLOCKING_MODE_CASES[blocking_key])
    try:
        config = load_causal_lm_config(model_id)
        config.num_hidden_layers = 2
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(
            model_id,
            config=config,
            weight_free=True,
            qaic_config=qaic_config,
        )
    except Exception as exc:  # noqa: BLE001
        skip_on_model_fetch_error(exc, model_id)

    onnx_path = exported_onnx_path(
        qeff_model.export(
            tmp_export_dir,
            use_onnx_subfunctions=use_onnx_subfunctions,
            offload_pt_weights=False,
        )
    )

    blocking_config = qeff_model.hash_params.get("blocking_kwargs")
    assert blocking_config is not None
    assert blocking_config.mode == BlockingMode(qaic_config["blocking_mode"])
    if use_onnx_subfunctions:
        assert_has_subfunctions(onnx_path, qeff_model)
    assert_blocked_kv_ops_for_mode(onnx_path, qeff_model, blocking_key)


@pytest.mark.weight_free
@pytest.mark.weight_free_export
@pytest.mark.weight_free_blocking
@pytest.mark.parametrize("blocking_key", list(_BLOCKING_GATHER_EXPORT_MODE_CASES))
@pytest.mark.parametrize(
    "model_type,model_id",
    sorted(WEIGHT_FREE_BLOCKING_CAUSAL_LM_MODEL_IDS.items()),
    ids=sorted(WEIGHT_FREE_BLOCKING_CAUSAL_LM_MODEL_IDS),
)
def test_weight_free_blocking_export_gather_ops(model_type, model_id, blocking_key, tmp_export_dir):
    """Mirror tests/dynamo/unit_tests/test_blocking.py for the weight-free export path."""
    if blocking_key == "hkv" and model_type != "gpt_oss":
        pytest.xfail(f"blocked_hqkv_attention_forward crashes on mode='{blocking_key}' (None block count)")

    qaic_config = dict(_BLOCKING_GATHER_EXPORT_MODE_CASES[blocking_key])
    try:
        config = load_causal_lm_config(model_id)
        config.num_hidden_layers = 2
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(
            model_id,
            config=config,
            weight_free=True,
            qaic_config=qaic_config,
        )
    except Exception as exc:  # noqa: BLE001
        skip_on_model_fetch_error(exc, model_id)

    onnx_path = exported_onnx_path(
        qeff_model.export(
            tmp_export_dir,
            use_onnx_subfunctions=True,
            offload_pt_weights=False,
        )
    )

    expected_mode = BlockingMode(_BLOCKING_GATHER_EXPORT_MODE_CASES[blocking_key]["blocking_mode"])
    attached_configs = [
        module.attn_blocking_config for module in qeff_model.model.modules() if hasattr(module, "attn_blocking_config")
    ]
    assert attached_configs, "Expected blocking config on at least one attention module"
    assert all(config.mode == expected_mode for config in attached_configs)

    onnx_model = onnx.load(str(onnx_path), load_external_data=False)
    get_submodules = getattr(qeff_model.model, "get_submodules_for_export", None)
    decoder_names = {cls.__name__ for cls in get_submodules()} if callable(get_submodules) else set()
    decoder_functions = [fn for fn in onnx_model.functions if any(name in fn.name for name in decoder_names)]
    assert decoder_functions, (
        f"Expected decoder-block subfunctions ({decoder_names}) but found none. "
        f"Functions present: {[fn.name for fn in onnx_model.functions]}"
    )

    assert_blocked_kv_ops_for_mode(onnx_path, qeff_model, blocking_key)


@pytest.mark.weight_free
@pytest.mark.weight_free_export
@pytest.mark.parametrize(
    "model_type,model_id",
    [("gpt_oss", WEIGHT_FREE_CAUSAL_LM_MODEL_IDS["gpt_oss"])],
    ids=["gpt_oss"],
)
def test_weight_free_dynamo_export_with_kv_cache_prefix(model_type, model_id, tmp_export_dir):
    """Regression for dangling prefixed retained-state outputs in Dynamo exports.

    This is a CPU-only graph-structure check.  It reproduces the weight-free
    GPT-OSS export used by vLLM disaggregated serving without requiring QAIC.
    """
    try:
        config = load_causal_lm_config(model_id)
        config.num_hidden_layers = 2
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(model_id, config=config, weight_free=True)
    except Exception as exc:
        skip_on_model_fetch_error(exc, model_id)

    onnx_path = exported_onnx_path(
        qeff_model.export(
            tmp_export_dir,
            dynamo=True,
            use_onnx_subfunctions=True,
            kv_cache_prefix="vllmKvCache",
            offload_pt_weights=False,
        )
    )
    model = onnx.load(str(onnx_path), load_external_data=False)

    # A graph output must be returned by a graph node or a declared function
    # output.  Before the fix, the prefixed retained-state outputs were present
    # in graph.output but the decoder call nodes had no corresponding outputs.
    graph_node_outputs = {name for node in model.graph.node for name in node.output if name}
    function_outputs = {name for function in model.functions for name in function.output if name}
    produced_names = graph_node_outputs | function_outputs
    missing_outputs = [output.name for output in model.graph.output if output.name not in produced_names]
    assert not missing_outputs, f"{model_type}: graph outputs without producers: {missing_outputs}"

    kv_inputs = [value.name for value in model.graph.input if value.name.startswith(("past_key.", "past_value."))]
    assert kv_inputs, f"Expected {model_type} KV-cache graph inputs"
    assert all("_vllmKvCache" in name for name in kv_inputs), f"Unprefixed KV graph inputs: {kv_inputs}"


@pytest.mark.weight_free
@pytest.mark.weight_free_export
@pytest.mark.parametrize(
    "model_type,model_id",
    sorted(WEIGHT_FREE_CAUSAL_LM_MODEL_IDS.items()),
    ids=sorted(WEIGHT_FREE_CAUSAL_LM_MODEL_IDS),
)
def test_weight_free_export_ort_parity(model_type, model_id, tmp_export_dir):
    """Export with weight_free=True, inject real weights into ORT, then validate
    HF PyTorch == ORT token parity.

    Unlike regular ONNX (which embeds weights), weight-free ONNX stores weights externally
    in a weight_spec.json. load_weight_free_ort_inputs reads the checkpoint from HF cache
    and injects the tensors as ORT inputs at each generation step.

    CPU-only. No QAIC hardware required.
    """
    try:
        model_hf = load_hf_model(model_id)
        tokenizer = load_tokenizer(model_id)
    except Exception as exc:  # noqa: BLE001
        skip_on_model_fetch_error(exc, model_id)

    api_runner = ApiRunner(
        batch_size=BATCH_SIZE,
        tokenizer=tokenizer,
        config=model_hf.config,
        prompt=["hello world"],
        prompt_len=PROMPT_LEN,
        ctx_len=CTX_LEN,
        full_batch_size=None,
    )

    # HF PyTorch reference tokens (real weights)
    hf_tokens = api_runner.run_hf_model_on_pytorch(model_hf)

    # Weight-free export uses a meta-device model — no weights in the ONNX.
    # The real weights are read from the HF cache at ORT inference time via
    # load_weight_free_ort_inputs(weight_spec_path, inputs).
    # The exported model must have the same layer count as model_hf, or the
    # HF PT and ORT token streams come from architecturally different models.
    try:
        config = load_causal_lm_config(model_id)
        config.num_hidden_layers = get_num_layers_from_config(model_hf.config)
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(model_id, config=config, weight_free=True)
    except Exception as exc:  # noqa: BLE001
        skip_on_model_fetch_error(exc, model_id)

    onnx_path = exported_onnx_path(
        qeff_model.export(
            tmp_export_dir,
            use_onnx_subfunctions=True,
            offload_pt_weights=False,
        )
    )
    weight_spec_path = resolve_weight_spec_path(onnx_path)

    # ORT inference with weights injected from HF cache
    ort_tokens = run_weight_free_ort(api_runner, onnx_path, weight_spec_path)

    assert hf_tokens is not None and ort_tokens is not None
    assert hf_tokens.flatten().tolist() == ort_tokens.flatten().tolist(), (
        f"HF PT vs weight-free ORT parity failed for {model_hf.__class__.__name__}: "
        f"HF={hf_tokens.flatten().tolist()}, ORT={ort_tokens.flatten().tolist()}"
    )


WEIGHT_FREE_ASR_QEFF_CLASSES = {
    "wav2vec2": QEFFAutoModelForCTC,
    "whisper": QEFFAutoModelForSpeechSeq2Seq,
}


@pytest.mark.weight_free
@pytest.mark.weight_free_export
@pytest.mark.parametrize(
    "model_type,model_id",
    sorted(WEIGHT_FREE_ASR_MODEL_IDS.items()),
    ids=sorted(WEIGHT_FREE_ASR_MODEL_IDS),
)
def test_weight_free_asr_export_onnx_structure(model_type, model_id, tmp_export_dir):
    """Weight-free Dynamo export creates an external weight spec for each ASR wrapper."""
    qeff_class = WEIGHT_FREE_ASR_QEFF_CLASSES[model_type]
    try:
        qeff_model = qeff_class.from_pretrained(model_id, trust_remote_code=True, weight_free=True)
    except Exception as exc:
        skip_on_model_fetch_error(exc, model_id)
    onnx_path = exported_onnx_path(
        qeff_model.export(tmp_export_dir, use_onnx_subfunctions=model_type != "whisper", offload_pt_weights=False)
    )

    assert resolve_weight_spec_path(onnx_path).is_file()
    onnx_model = onnx.load(str(onnx_path), load_external_data=False)
    graph_input_names = [value.name for value in onnx_model.graph.input]
    assert len(graph_input_names) == len(set(graph_input_names))
    expected_input_name = "input_values" if model_type == "wav2vec2" else "input_features"
    assert expected_input_name in graph_input_names

    retained_outputs = [value.name for value in onnx_model.graph.output if value.name.endswith("_RetainedState")]
    if model_type == "whisper":
        assert len(retained_outputs) == 4 * qeff_model.model.config.num_hidden_layers
    else:
        assert not retained_outputs


@pytest.mark.weight_free
@pytest.mark.weight_free_export
@pytest.mark.parametrize(
    "model_type,model_id",
    sorted(WEIGHT_FREE_ASR_MODEL_IDS.items()),
    ids=sorted(WEIGHT_FREE_ASR_MODEL_IDS),
)
def test_weight_free_asr_export_ort_parity(model_type, model_id, tmp_export_dir):
    """Injected weight-free ORT logits preserve HF PyTorch top-1 ASR outputs."""
    try:
        model_hf, processor = load_hf_model(model_id, model_type=model_type)
        qeff_class = WEIGHT_FREE_ASR_QEFF_CLASSES[model_type]
        qeff_model = qeff_class.from_pretrained(model_id, trust_remote_code=True, weight_free=True)
    except Exception as exc:
        skip_on_model_fetch_error(exc, model_id)

    if model_type == "wav2vec2":
        input_values = processor(
            np.zeros(16000, dtype=np.float32), sampling_rate=16000, return_tensors="pt"
        ).input_values
        hf_logits = model_hf(input_values=input_values).logits.detach().numpy()
        runtime_inputs = {"input_values": input_values.detach().numpy()}
    else:
        input_features = processor(
            np.zeros(16000, dtype=np.float32), sampling_rate=16000, return_tensors="pt"
        ).input_features
        decoder_input_ids = torch.full((1, 1), model_hf.config.decoder_start_token_id, dtype=torch.int64)
        hf_logits = model_hf(input_features=input_features, decoder_input_ids=decoder_input_ids).logits.detach().numpy()

        dummy_inputs = qeff_model.model.get_dummy_inputs(dynamo=True)
        dummy_inputs["input_features"] = input_features
        dummy_inputs["input_ids"] = decoder_input_ids
        dummy_inputs["position_ids"] = torch.zeros((1, 1), dtype=torch.int64)
        runtime_inputs = {
            "input_features": input_features.detach().numpy(),
            "input_ids": decoder_input_ids.numpy(),
            "position_ids": dummy_inputs["position_ids"].numpy(),
        }
        for layer_idx, layer_cache in enumerate(dummy_inputs["past_key_values"]):
            for cache_name, cache_value in zip(
                ("past_key_self", "past_value_self", "past_key_cross", "past_value_cross"), layer_cache
            ):
                runtime_inputs[f"{cache_name}.{layer_idx}"] = cache_value.numpy()

    onnx_path = exported_onnx_path(
        qeff_model.export(
            tmp_export_dir,
            use_onnx_subfunctions=model_type != "whisper",
            offload_pt_weights=False,
        )
    )
    session = onnxruntime.InferenceSession(str(onnx_path))
    session_input_names = {value.name for value in session.get_inputs()}
    ort_inputs = {name: value for name, value in runtime_inputs.items() if name in session_input_names}
    for name in session_input_names:
        if name.endswith("_RetainedState"):
            base_name = name[: -len("_RetainedState")]
            if base_name in runtime_inputs:
                ort_inputs[name] = runtime_inputs[base_name]
    ort_inputs = load_weight_free_ort_inputs(resolve_weight_spec_path(onnx_path), ort_inputs)
    ort_logits = session.run(None, ort_inputs)[0]

    assert hf_logits.shape == ort_logits.shape
    assert hf_logits.argmax(-1).tolist() == ort_logits.argmax(-1).tolist(), (
        f"HF PT vs weight-free ORT parity failed for {model_hf.__class__.__name__}"
    )
