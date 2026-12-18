# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""
Unit tests for the dynamo-specific transforms used by the weight-free export pipeline.

These are the same transforms tested in tests/dynamo/test_transforms.py.
They are duplicated here because PruneFakeInitializersTransform is specifically
relevant to weight-free export (it removes meta/fake tensor initializers that only
appear when the model was traced on meta device).

CPU-only. No QAIC hardware required.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import onnx_ir as ir
import pytest
import torch
from onnx import TensorProto, helper
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

from QEfficient.base.checkpoint_transforms import (
    CHECKPOINT_PREPARED_MANIFEST,
    CHECKPOINT_PREPARED_SENTINEL,
    CheckpointPlan,
    CheckpointTask,
    CheckpointTransformPipeline,
    TaskParams,
    TensorRef,
    detect_group_transform,
    execute_checkpoint_plan,
)
from QEfficient.base.onnx_transforms import (
    PreserveNestedCacheRetainedStateTransform,
    PruneFakeInitializersTransform,
    RenameRepeatedSubgraphTransform,
)
from QEfficient.exporter.weight_free import checkpoint_key_resolver
from QEfficient.exporter.weight_free.checkpoint_key_resolver import (
    _is_non_persistent_buffer,
    find_checkpoint_key,
)
from QEfficient.exporter.weight_free.checkpoint_transforms import (
    DeepseekV4CheckpointTransform,
    DtypeConversionCheckpointTransform,
    GptOssMxfp4ExpertDequantSplitCheckpointTransform,
    GraniteMoeFusedExpertSplitCheckpointTransform,
    MiniMaxM3DenseGateUpCheckpointTransform,
    MoEExpertStackingCheckpointTransform,
    MoEFusedExpertSplitCheckpointTransform,
    ReplicateKVHeadCheckpointTransform,
    Wav2Vec2PositionalConvWeightNormCheckpointTransform,
    _convert_checkpoint_tensor_dtype,
)
from QEfficient.exporter.weight_free.export import (
    _cast_model_to_weightfree_dtype,
    _materialize_lifted_attention_mask_zero_initializers,
    _resolve_weight_free_target_dtype,
)
from QEfficient.exporter.weight_free.ort_weight_injection import load_weight_free_ort_inputs
from QEfficient.transformers.models.llama.modeling_llama import QEffLlamaDecoderLayer
from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForCausalLM
from QEfficient.transformers.moe.weights import MoEWeights
from QEfficient.utils import runtime_requirements
from QEfficient.utils.export_utils import (
    _generate_export_hash,
    convert_dynamic_axes_to_dynamic_shapes,
    get_decoder_layer_classes_for_export,
)
from QEfficient.utils.runtime_requirements import validate_runtime_requirements
from QEfficient.utils.torch_patches import temporarily_enable_nested_compile_regions

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_tiny_llama():
    cfg = LlamaConfig(
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        hidden_size=64,
        intermediate_size=128,
        vocab_size=500,
        max_position_embeddings=32,
    )
    model = LlamaForCausalLM(cfg).eval()
    return model, cfg


def test_dynamic_shapes_accept_qwen_decode_sequence_length():
    class Decode(torch.nn.Module):
        def forward(self, input_ids):
            return input_ids.float()

    inputs = (torch.zeros((2, 1), dtype=torch.long),)
    dynamic_shapes = convert_dynamic_axes_to_dynamic_shapes(
        {"input_ids": {0: "batch_size", 1: "seq_len"}},
        model_config=SimpleNamespace(model_type="qwen3_5"),
        example_inputs={"input_ids": inputs[0]},
    )

    torch.export.export(Decode(), inputs, dynamic_shapes=dynamic_shapes, strict=True)

    assert dynamic_shapes["input_ids"][1] is torch.export.Dim.STATIC


def test_dynamic_shapes_specialize_qwen35_moe_prefill_sequence_length():
    dynamic_shapes = convert_dynamic_axes_to_dynamic_shapes(
        {"input_ids": {0: "batch_size", 1: "seq_len"}},
        model_config=SimpleNamespace(model_type="qwen3_5_moe"),
        example_inputs={"input_ids": torch.zeros((2, 64), dtype=torch.int64)},
    )

    assert dynamic_shapes["input_ids"][1] is torch.export.Dim.STATIC


def test_dynamic_shapes_preserve_qwen_vision_time_axis():
    dynamic_shapes = convert_dynamic_axes_to_dynamic_shapes(
        {"image_grid_thw": {0: "vision_batch_size", 1: "time", 2: "grid_h", 3: "grid_w"}},
        model_config=SimpleNamespace(model_type="qwen3_5_moe"),
        example_inputs={"image_grid_thw": torch.zeros((2, 1, 86, 128), dtype=torch.int64)},
    )

    assert dynamic_shapes["image_grid_thw"][1].__name__ == "time"


def test_dynamic_shapes_specialize_singleton_qwen_vision_batch():
    dynamic_shapes = convert_dynamic_axes_to_dynamic_shapes(
        {"image_grid_thw": {0: "vision_batch_size", 1: "time", 2: "grid_h", 3: "grid_w"}},
        model_config=SimpleNamespace(model_type="qwen3_5_moe"),
        example_inputs={"image_grid_thw": torch.zeros((1, 1, 86, 128), dtype=torch.int64)},
    )

    assert dynamic_shapes["image_grid_thw"][0] is torch.export.Dim.STATIC


def _make_minimal_onnx_with_repeated_subgraphs(
    num_layers: int = 2,
    scatter_count_per_fn: int = 2,
    include_unrelated_scatter: bool = False,
):
    """
    Build a minimal ONNX ModelProto that mimics dynamo's repeated-subgraph output:
      - graph has num_layers call nodes (one per layer), each referencing repeated_subgraphN
      - each function contains scatter_count_per_fn CtxScatter nodes
      - graph outputs include past_key/value _RetainedState placeholders (dangling)
    """
    functions = []
    call_nodes = []
    graph_outputs = []
    graph_inputs = []

    for i in range(num_layers):
        fn_name = f"repeated_subgraph{i}"

        scatter_nodes = []
        fn_outputs = []
        fn_inputs = [f"past_key.{i}", f"past_value.{i}", f"hidden_{i}", "position_ids"]
        if include_unrelated_scatter:
            fn_inputs.append(f"moe_indices_{i}")
            scatter_nodes.append(
                helper.make_node(
                    "CtxScatter3DInt",
                    inputs=[f"moe_indices_{i}", "position_ids", f"moe_indices_{i}"],
                    outputs=[f"moe_scatter_{i}"],
                    domain="qti.aisw",
                )
            )
        for j in range(scatter_count_per_fn):
            kind = "key" if j == 0 else "value"
            scatter_out = f"scatter_{i}_{j}"
            scatter_node = helper.make_node(
                "CtxScatter",
                inputs=[f"past_{kind}.{i}", f"new_{kind}_{i}", "position_ids"],
                outputs=[scatter_out],
                domain="qti.aisw",
            )
            scatter_nodes.append(scatter_node)
            fn_outputs.append(scatter_out)

        fn = helper.make_function(
            domain="",
            fname=fn_name,
            inputs=fn_inputs,
            outputs=fn_outputs,
            nodes=scatter_nodes,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("qti.aisw", 1)],
        )
        functions.append(fn)

        retained_key = f"past_key.{i}_RetainedState"
        retained_val = f"past_value.{i}_RetainedState"
        call_node = helper.make_node(
            fn_name,
            inputs=fn_inputs,
            outputs=[],
            domain="",
        )
        call_nodes.append(call_node)

        graph_outputs.append(helper.make_tensor_value_info(retained_key, TensorProto.FLOAT, None))
        graph_outputs.append(helper.make_tensor_value_info(retained_val, TensorProto.FLOAT, None))

        graph_inputs.append(helper.make_tensor_value_info(f"past_key.{i}", TensorProto.FLOAT, None))
        graph_inputs.append(helper.make_tensor_value_info(f"past_value.{i}", TensorProto.FLOAT, None))
        graph_inputs.append(helper.make_tensor_value_info(f"hidden_{i}", TensorProto.FLOAT, None))
        if include_unrelated_scatter:
            graph_inputs.append(helper.make_tensor_value_info(f"moe_indices_{i}", TensorProto.INT32, None))

    graph_inputs.append(helper.make_tensor_value_info("position_ids", TensorProto.INT64, None))

    graph = helper.make_graph(call_nodes, "test_graph", graph_inputs, graph_outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    for fn in functions:
        model.functions.append(fn)
    return model


def _write_safetensors_checkpoint(root, tensors):
    shard_name = "model.safetensors"
    save_file({key: tensor.contiguous() for key, tensor in tensors.items()}, str(root / shard_name))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {key: shard_name for key in tensors}}, indent=2)
    )


def _write_sharded_safetensors_checkpoint(root, shards):
    weight_map = {}
    for shard_name, tensors in shards.items():
        save_file({key: tensor.contiguous() for key, tensor in tensors.items()}, str(root / shard_name))
        weight_map.update({key: shard_name for key in tensors})
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2))


def _load_prepared_tensors(root):
    """Load all tensors from a prepared checkpoint directory.

    Reads from model.safetensors.index.json if present; otherwise scans
    all safetensors shards directly. The index is written by the pipeline
    Stage ⑤ finalise step. Tests that call transforms directly (without
    going through the pipeline) will not have an index file, so the shard
    scan fallback is needed there.
    """
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())["weight_map"]
    else:
        index = {}
        for sf in sorted(root.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt") as handle:
                for k in handle:
                    index[k] = sf.name
    loaded = {}
    for key, shard_name in index.items():
        with safe_open(str(root / shard_name), framework="pt") as handle:
            loaded[key] = handle.get_tensor(key)
    return loaded


# ---------------------------------------------------------------------------
# Test checkpoint layout transforms
# ---------------------------------------------------------------------------


class TestWeightFreeCheckpointTransforms:
    def test_glm_router_bias_dtype_is_preserved_by_checkpoint_planner(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        bias_key = "model.layers.3.mlp.gate.e_score_correction_bias"
        bias = torch.tensor([1.0003, -0.3711], dtype=torch.float32)
        _write_safetensors_checkpoint(
            src,
            {
                bias_key: bias,
                "model.layers.3.input_layernorm.weight": torch.ones(2, dtype=torch.float32),
            },
        )

        CheckpointTransformPipeline([DtypeConversionCheckpointTransform]).apply(
            src, out, target_dtype=torch.bfloat16
        )

        prepared = _load_prepared_tensors(out)
        assert prepared[bias_key].dtype == torch.float32
        torch.testing.assert_close(prepared[bias_key], bias)
        assert prepared["model.layers.3.input_layernorm.weight"].dtype == torch.bfloat16

    def test_glm_router_bias_stays_source_dtype_in_weightfree_model(self):
        class Router(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.e_score_correction_bias = torch.nn.Parameter(torch.empty(4, dtype=torch.float32, device="meta"))

        class TinyGlm(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(model_type="glm_moe_dsa")
                self.router = Router()
                self.other_weight = torch.nn.Parameter(torch.empty(2, dtype=torch.float32, device="meta"))

        model = _cast_model_to_weightfree_dtype(TinyGlm(), torch.bfloat16)

        assert model.router.e_score_correction_bias.dtype == torch.float32
        assert model.other_weight.dtype == torch.bfloat16

    def test_detects_gptoss_layout_without_model_type(self):
        prefix = "model.layers.0.mlp.experts"
        weight_map = {
            f"{prefix}.gate_up_proj_blocks": "experts.safetensors",
            f"{prefix}.down_proj_blocks": "experts.safetensors",
        }

        transform = detect_group_transform(SimpleNamespace(num_local_experts=2), weight_map)

        assert transform is GptOssMxfp4ExpertDequantSplitCheckpointTransform

    def test_materializes_wav2vec2_positional_conv_weight(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        prefix = "wav2vec2.encoder.pos_conv_embed.conv"
        weight_g = torch.tensor([[[2.0, 3.0, 4.0]]])
        weight_v = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3) + 1
        _write_safetensors_checkpoint(
            src,
            {
                f"{prefix}.weight_g": weight_g,
                f"{prefix}.weight_v": weight_v,
            },
        )

        prepared = CheckpointTransformPipeline(
            [Wav2Vec2PositionalConvWeightNormCheckpointTransform, DtypeConversionCheckpointTransform]
        ).apply(src, out, target_dtype=torch.float32)

        assert prepared == out
        expected = weight_g * weight_v / torch.linalg.vector_norm(weight_v, dim=(0, 1), keepdim=True)
        torch.testing.assert_close(_load_prepared_tensors(out)[f"{prefix}.weight"], expected)

    def test_prepares_native_deepseek_v4_checkpoint(self, tmp_path, monkeypatch):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        _write_safetensors_checkpoint(
            src,
            {
                "embed.weight": torch.ones(2, 4),
                "head.weight": torch.full((2, 4), 2.0),
                "norm.weight": torch.ones(4),
                "layers.0.attn.wkv.weight": torch.ones(2, 4),
                "layers.0.attn.wkv.scale": torch.full((1, 1), 0.5),
                "layers.0.hc_attn_scale": torch.ones(1),
                "layers.1.norm.weight": torch.ones(4),
                "mtp.extra.weight": torch.ones(2, 2),
                "layers.0.ffn.experts.0.w1.weight": torch.tensor([[0x21], [0x43]], dtype=torch.int8),
                "layers.0.ffn.experts.0.w1.scale": torch.full((2, 1), 127, dtype=torch.uint8),
                "layers.0.ffn.experts.0.w2.weight": torch.tensor([[0x21], [0x43]], dtype=torch.int8),
                "layers.0.ffn.experts.0.w2.scale": torch.full((2, 1), 127, dtype=torch.uint8),
                "layers.0.ffn.experts.0.w3.weight": torch.tensor([[0x21], [0x43]], dtype=torch.int8),
                "layers.0.ffn.experts.0.w3.scale": torch.full((2, 1), 127, dtype=torch.uint8),
            },
        )

        pipeline = CheckpointTransformPipeline([DeepseekV4CheckpointTransform, DtypeConversionCheckpointTransform])
        config = SimpleNamespace(model_type="deepseek_v4", num_hidden_layers=1)
        decode_plan, decode_group = pipeline.build_plan(src, torch.float32, config=config)
        pipeline.apply(src, out, target_dtype=torch.float32, config=config, plan=decode_plan)

        assert decode_group == DeepseekV4CheckpointTransform.TRANSFORM_ID
        assert dict(decode_plan.excluded_raw_refs) == {
            "layers.1.norm.weight": "outside configured DeepSeek V4 layer range",
            "mtp.extra.weight": "DeepSeek V4 MTP weights are not exported",
        }

        from QEfficient.exporter.weight_free.export import _prepare_checkpoint_for_weight_free_export
        from QEfficient.utils import cache as cache_utils

        checkpoint_cache = tmp_path / "checkpoint-cache"
        monkeypatch.setattr(cache_utils, "QEFF_CHECKPOINT_HOME", checkpoint_cache)
        qeff_model = SimpleNamespace(
            hash_params={"pretrained_model_name_or_path": str(src)},
            model=SimpleNamespace(config=config),
            _checkpoint_transforms=[DeepseekV4CheckpointTransform, DtypeConversionCheckpointTransform],
        )
        prepared_path = Path(_prepare_checkpoint_for_weight_free_export(qeff_model, str(src), torch.float32))
        assert prepared_path.parent == checkpoint_cache
        assert (prepared_path / CHECKPOINT_PREPARED_MANIFEST).is_file()

        tensors = _load_prepared_tensors(out)
        assert "model.embed_tokens.weight" in tensors
        assert "lm_head.weight" in tensors
        assert "model.layers.0.self_attn.kv_proj.weight" in tensors
        assert "model.layers.0.self_attn.kv_proj.weight_scale_inv" not in tensors
        assert "model.layers.0.attn_hc.scale" in tensors
        torch.testing.assert_close(tensors["model.layers.0.self_attn.kv_proj.weight"], torch.full((2, 4), 0.5))
        from transformers.integrations.finegrained_fp8 import Fp8Dequantize

        expected = (
            Fp8Dequantize(None)
            ._dequantize_one(
                torch.tensor([[0x21], [0x43]], dtype=torch.int8),
                torch.full((2, 1), 127, dtype=torch.uint8),
                output_dtype=torch.float32,
            )
            .transpose(0, 1)
            .unsqueeze(0)
        )
        torch.testing.assert_close(tensors["model.layers.0.mlp.experts.gate_proj"], expected)
        torch.testing.assert_close(tensors["model.layers.0.mlp.experts.up_proj"], expected)
        torch.testing.assert_close(tensors["model.layers.0.mlp.experts.down_proj"], expected)

        prefill_out = tmp_path / "prefill-out"
        prefill_hash_params = {
            "moe_prefill_flavour": "expert_parallel",
            "moe_prefill_num_pipeline_stages": 1,
            "moe_prefill_num_parallelized_experts": 1,
        }
        prefill_plan, prefill_group = pipeline.build_plan(
            src,
            torch.float32,
            config=config,
            hash_params=prefill_hash_params,
        )
        pipeline.apply(
            src,
            prefill_out,
            target_dtype=torch.float32,
            config=config,
            hash_params=prefill_hash_params,
            plan=prefill_plan,
        )

        assert prefill_group == DeepseekV4CheckpointTransform.TRANSFORM_ID
        assert prefill_plan.fingerprint_payload() != decode_plan.fingerprint_payload()
        from QEfficient.exporter.weight_free.export import _prepared_checkpoint_hash

        decode_hash = _prepared_checkpoint_hash(
            model_ref=str(src),
            target_dtype=torch.float32,
            active_group_transform_id=decode_group,
            plan_payload=decode_plan.fingerprint_payload(),
        )
        prefill_hash = _prepared_checkpoint_hash(
            model_ref=str(src),
            target_dtype=torch.float32,
            active_group_transform_id=prefill_group,
            plan_payload=prefill_plan.fingerprint_payload(),
        )
        assert decode_hash != prefill_hash
        prefill_tensors = _load_prepared_tensors(prefill_out)
        assert "model.layers.0.mlp.experts.gate_proj" not in prefill_tensors
        assert prefill_tensors["model.layers.0.mlp.moe_weights.gate"].shape == expected.unsqueeze(0).shape
        torch.testing.assert_close(prefill_tensors["model.layers.0.mlp.moe_weights.gate"], expected.unsqueeze(0))

    @pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason="PyTorch does not provide UE8M0 tensors")
    def test_deepseek_v4_transform_decodes_ue8m0_scales(self):
        scale = torch.tensor([0.5, 1.0], dtype=torch.float8_e8m0fnu)

        decoded = DeepseekV4CheckpointTransform._decode_ue8m0_scale(scale)

        assert decoded.dtype == torch.float32
        torch.testing.assert_close(decoded, scale.to(torch.float32))

    def test_pipeline_reuses_full_checkpoint_across_configured_decoder_layer_counts(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        _write_safetensors_checkpoint(
            src,
            {
                "model.embed_tokens.weight": torch.ones(2, 2),
                "model.layers.0.self_attn.q_proj.weight": torch.ones(2, 2),
                "model.layers.1.self_attn.q_proj.weight": torch.ones(2, 2),
                "model.layers.2.self_attn.q_proj.weight": torch.ones(2, 2),
            },
        )

        pipeline = CheckpointTransformPipeline([DtypeConversionCheckpointTransform])
        plan_two_layers, _ = pipeline.build_plan(
            src,
            target_dtype=torch.float32,
            config=SimpleNamespace(num_hidden_layers=2),
        )
        plan_three_layers, _ = pipeline.build_plan(
            src,
            target_dtype=torch.float32,
            config=SimpleNamespace(num_hidden_layers=3),
        )
        assert plan_two_layers.fingerprint_payload() == plan_three_layers.fingerprint_payload()

        pipeline.apply(
            src,
            out,
            target_dtype=torch.float32,
            config=SimpleNamespace(num_hidden_layers=2),
        )

        assert set(_load_prepared_tensors(out)) == {
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.1.self_attn.q_proj.weight",
            "model.layers.2.self_attn.q_proj.weight",
        }

    def test_pipeline_replicates_kv_projection_weights_and_tracks_plan_parameters(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        k_proj = torch.arange(16, dtype=torch.float16).reshape(4, 4)
        v_bias = torch.arange(4, dtype=torch.float16)
        _write_safetensors_checkpoint(
            src,
            {
                "model.layers.0.self_attn.k_proj.weight": k_proj,
                "model.layers.0.self_attn.v_proj.bias": v_bias,
                "model.layers.0.self_attn.q_proj.weight": torch.ones(4, 4, dtype=torch.float16),
            },
        )

        pipeline = CheckpointTransformPipeline([ReplicateKVHeadCheckpointTransform])
        common_kwargs = {"config": SimpleNamespace(num_hidden_layers=1), "target_dtype": torch.float16}
        plan_repeat_2, _ = pipeline.build_plan(
            src, hash_params={"orig_kv_heads": 2, "num_replicate_kv_heads": 2}, **common_kwargs
        )
        plan_repeat_4, _ = pipeline.build_plan(
            src, hash_params={"orig_kv_heads": 2, "num_replicate_kv_heads": 4}, **common_kwargs
        )
        assert plan_repeat_2.fingerprint_payload() != plan_repeat_4.fingerprint_payload()

        pipeline.apply(src, out, hash_params={"orig_kv_heads": 2, "num_replicate_kv_heads": 2}, **common_kwargs)
        prepared = _load_prepared_tensors(out)
        torch.testing.assert_close(
            prepared["model.layers.0.self_attn.k_proj.weight"],
            torch.repeat_interleave(k_proj.reshape(2, 2, 4), 2, dim=0).reshape(8, 4),
        )
        torch.testing.assert_close(
            prepared["model.layers.0.self_attn.v_proj.bias"],
            torch.repeat_interleave(v_bias.reshape(2, 2), 2, dim=0).reshape(8),
        )
        torch.testing.assert_close(
            prepared["model.layers.0.self_attn.q_proj.weight"], torch.ones(4, 4, dtype=torch.float16)
        )

    def test_qwen3_transform_weights_exposes_canonical_parameter_names(self):
        from transformers import Qwen3MoeConfig

        from QEfficient.transformers.models.qwen3_moe.modeling_qwen3_moe import QEffQwen3MoeExperts

        experts = QEffQwen3MoeExperts(
            Qwen3MoeConfig(num_experts=2, hidden_size=4, moe_intermediate_size=6, intermediate_size=6)
        )

        weights = experts.transform_weights()
        parameter_names = {name for name, _ in experts.named_parameters()}

        assert parameter_names == {"moe_weights.gate", "moe_weights.up", "moe_weights.down"}
        assert tuple(weights.gate.shape) == (2, 4, 6)
        assert tuple(weights.up.shape) == (2, 4, 6)
        assert tuple(weights.down.shape) == (2, 6, 4)

    def test_qwen3_5_original_weights_keep_source_parameter_names(self):
        from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import QEffQwen3_5MoeExperts

        experts = object.__new__(QEffQwen3_5MoeExperts)
        torch.nn.Module.__init__(experts)
        gate_up = torch.arange(2 * 8 * 3, dtype=torch.float32).reshape(2, 8, 3)
        down = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
        experts.gate_up_proj = torch.nn.Parameter(gate_up)
        experts.down_proj = torch.nn.Parameter(down)
        experts.expert_dim = 4
        experts.weights_transformed = False
        experts._qeff_use_original_checkpoint = True

        weights = experts.transform_weights()

        assert set(dict(experts.named_parameters())) == {"gate_up_proj", "down_proj"}
        torch.testing.assert_close(weights.gate, gate_up[:, :4].transpose(-1, -2))
        torch.testing.assert_close(weights.up, gate_up[:, 4:].transpose(-1, -2))
        torch.testing.assert_close(weights.down, down.transpose(-1, -2))

    def test_gpt_oss_original_layout_splits_fused_source_weights_in_forward(self):
        from transformers import GptOssConfig

        from QEfficient.transformers.models.gpt_oss.modeling_gpt_oss import QEffGptOssExperts

        experts = QEffGptOssExperts(GptOssConfig(num_local_experts=2, hidden_size=4, intermediate_size=6))
        with torch.no_grad():
            for parameter in experts.parameters():
                parameter.copy_(torch.arange(parameter.numel(), dtype=parameter.dtype).reshape_as(parameter))
        source = {name: parameter.detach().clone() for name, parameter in experts.named_parameters()}
        experts._qeff_use_original_checkpoint = True

        weights = experts.transform_weights()

        torch.testing.assert_close(weights.gate, source["gate_up_proj"][..., ::2])
        torch.testing.assert_close(weights.up, source["gate_up_proj"][..., 1::2])
        torch.testing.assert_close(weights.down, source["down_proj"])
        torch.testing.assert_close(weights.gate_bias, source["gate_up_proj_bias"][..., ::2])
        torch.testing.assert_close(weights.up_bias, source["gate_up_proj_bias"][..., 1::2])
        torch.testing.assert_close(weights.down_bias, source["down_proj_bias"])
        assert set(dict(experts.named_parameters())) == set(source)

    def test_glm_partial_fp8_hf_patch_uses_configured_block_size(self, monkeypatch):
        from transformers.integrations.finegrained_fp8 import Fp8Dequantize

        from examples.glm.glm53_four_layer_decode_compile_generate import install_partial_fp8_dequant_patch

        monkeypatch.setattr(Fp8Dequantize, "_dequantize_one", Fp8Dequantize._dequantize_one)
        install_partial_fp8_dequant_patch(weight_block_size=(4, 2))

        dequantizer = object.__new__(Fp8Dequantize)
        quantized = torch.ones((5, 2), dtype=torch.float32)
        scales = torch.tensor([[2.0], [3.0]], dtype=torch.float32)
        result = dequantizer._dequantize_one(quantized, scales, output_dtype=torch.float32)

        expected = torch.tensor([[2.0, 2.0]] * 4 + [[3.0, 3.0]])
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize(
        ("preset", "expected"),
        [
            ("dsa_cp1", (1, 2176, 1, 32)),
            ("dsa_cp2", (1, 2176, 2, 32)),
            ("dsa_ts16_smoke", (16, 4096, 16, 32)),
        ],
    )
    def test_glm_validation_runtime_defaults_are_preset_specific(self, preset, expected):
        from examples.glm.glm53_four_layer_decode_compile_generate import resolve_runtime_dimensions

        args = SimpleNamespace(
            attention_preset=preset,
            batch_size=None,
            ctx_len=None,
            num_devices=None,
            generation_len=None,
            prompt_len=4,
        )
        assert resolve_runtime_dimensions(args) == expected

    def test_glm_validation_runtime_cli_values_override_preset_defaults(self):
        from examples.glm.glm53_four_layer_decode_compile_generate import resolve_runtime_dimensions

        args = SimpleNamespace(
            attention_preset="dsa_ts16_smoke",
            batch_size=32,
            ctx_len=8192,
            num_devices=32,
            generation_len=7,
            prompt_len=4,
            mdp_num_partitions=1,
        )
        assert resolve_runtime_dimensions(args) == (32, 8192, 32, 7)

    def test_glm_weight_free_runtime_batch_matches_export_minimum(self):
        from examples.glm.glm53_four_layer_decode_compile_generate import resolve_runtime_dimensions

        args = SimpleNamespace(
            attention_preset="dsa_cp1",
            batch_size=None,
            ctx_len=128,
            num_devices=1,
            generation_len=2,
            prompt_len=8,
            mdp_num_partitions=1,
            weight_free=True,
        )
        assert resolve_runtime_dimensions(args) == (2, 128, 1, 2)

    def test_glm_decode_qaic_config_defaults_to_expert_parallel(self):
        from examples.glm.glm53_four_layer_decode_compile_generate import build_decode_qaic_config

        config = build_decode_qaic_config("dsa_cp1")

        assert config["moe_config"] == {"flavour": "expert_parallel"}

    def test_glm_decode_qaic_json_can_override_expert_parallel_default(self):
        from examples.glm.glm53_four_layer_decode_compile_generate import build_decode_qaic_config

        config = build_decode_qaic_config("dsa_cp1", '{"moe_config": {"flavour": "tensor_parallel"}}')

        assert config["moe_config"] == {"flavour": "tensor_parallel"}

    def test_glm_generation_perf_metrics_are_json_safe(self):
        from examples.glm.glm53_four_layer_decode_compile_generate import serialize_qeff_perf_metrics

        exec_info = SimpleNamespace(
            perf_metrics=SimpleNamespace(
                prefill_time=0.25,
                decode_perf=50.0,
                total_perf=40.0,
                total_time=1.5,
            )
        )

        assert serialize_qeff_perf_metrics(exec_info, batch_size=2) == {
            "prefill_time": 0.25,
            "decode_perf": 50.0,
            "total_perf": 40.0,
            "total_time": 1.5,
            "decode_token_latency_ms_per_token": 10.0,
        }

    def test_glm_weight_free_compile_uses_mxint8_for_all_cache_io(self, tmp_path):
        from examples.glm.glm53_four_layer_decode_compile_generate import compile_weight_free_decode_only

        qeff_model = SimpleNamespace(
            model=SimpleNamespace(
                config=SimpleNamespace(num_hidden_layers=2),
                get_indexer_cache_layers=lambda config: (0,),
            ),
            _compile=MagicMock(return_value=tmp_path / "qpc"),
        )

        compile_weight_free_decode_only(
            qeff_model,
            tmp_path / "model.onnx",
            tmp_path / "compile",
            ctx_len=4096,
            batch_size=16,
            num_devices=16,
            num_cores=16,
            cache_io_dtype="mxint8",
            user_tiled=False,
            use_onnx_subfunctions=True,
        )

        compile_kwargs = qeff_model._compile.call_args.kwargs
        assert compile_kwargs["custom_io"] == {
            "compressed_kv.0": "mxint8",
            "compressed_kv.0_RetainedState": "mxint8",
            "k_pe.0": "mxint8",
            "k_pe.0_RetainedState": "mxint8",
            "compressed_kv.1": "mxint8",
            "compressed_kv.1_RetainedState": "mxint8",
            "k_pe.1": "mxint8",
            "k_pe.1_RetainedState": "mxint8",
            "indexer_key.0": "mxint8",
            "indexer_key.0_RetainedState": "mxint8",
        }
        assert compile_kwargs["mxint8_kv_cache"] is True
        assert compile_kwargs["allow_mxint8_mdp_io"] is True
        assert compile_kwargs["use_onnx_subfunctions"] is True
        assert "mdp_num_partitions" not in compile_kwargs

        compile_weight_free_decode_only(
            qeff_model,
            tmp_path / "model.onnx",
            tmp_path / "compile",
            ctx_len=4096,
            batch_size=16,
            num_devices=16,
            num_cores=16,
            cache_io_dtype="mxint8",
            user_tiled=False,
            mdp_num_partitions=2,
        )
        assert qeff_model._compile.call_args.kwargs["mdp_num_partitions"] == 2

    def test_checkpoint_pipeline_rebuilds_when_source_changes(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        _write_safetensors_checkpoint(src, {"weight": torch.ones(2, dtype=torch.float16)})

        pipeline = CheckpointTransformPipeline([DtypeConversionCheckpointTransform])
        prepared = pipeline.apply(src, out, target_dtype=torch.float32)

        assert prepared == out
        assert (out / CHECKPOINT_PREPARED_MANIFEST).is_file()
        torch.testing.assert_close(_load_prepared_tensors(out)["weight"], torch.ones(2, dtype=torch.float32))

        (out / "base-0000.safetensors").unlink()
        pipeline.apply(src, out, target_dtype=torch.float32)
        torch.testing.assert_close(_load_prepared_tensors(out)["weight"], torch.ones(2, dtype=torch.float32))

        _write_safetensors_checkpoint(src, {"weight": torch.ones(3, dtype=torch.float16)})
        prepared = pipeline.apply(src, out, target_dtype=torch.float32)

        assert prepared == out
        torch.testing.assert_close(_load_prepared_tensors(out)["weight"], torch.ones(3, dtype=torch.float32))

    def test_checkpoint_pipeline_rebuilds_incomplete_prepared_dir(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        _write_safetensors_checkpoint(src, {"weight": torch.ones(2, dtype=torch.float16)})

        pipeline = CheckpointTransformPipeline([DtypeConversionCheckpointTransform])
        prepared = pipeline.apply(src, out, target_dtype=torch.float32)
        prepared_weight_map = json.loads((prepared / "model.safetensors.index.json").read_text())["weight_map"]
        prepared_shard = next(iter(set(prepared_weight_map.values())))
        (prepared / prepared_shard).unlink()

        assert (out / CHECKPOINT_PREPARED_MANIFEST).is_file()
        assert (out / CHECKPOINT_PREPARED_SENTINEL).is_file()

        prepared = pipeline.apply(src, out, target_dtype=torch.float32)

        assert prepared == out
        torch.testing.assert_close(_load_prepared_tensors(out)["weight"], torch.ones(2, dtype=torch.float32))

    def test_checkpoint_pipeline_publishes_prepared_dir_after_execution(self, tmp_path, monkeypatch):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        _write_safetensors_checkpoint(src, {"weight": torch.ones(2, dtype=torch.float16)})

        def fake_execute_checkpoint_plan(plan, src_path, work_out, target_dtype, **kwargs):
            del plan, src_path, target_dtype, kwargs
            assert work_out != out
            assert not out.exists()
            save_file({"weight": torch.ones(2, dtype=torch.float32)}, str(work_out / "base-0000.safetensors"))
            return {"weight": "base-0000.safetensors"}

        monkeypatch.setattr(
            "QEfficient.base.checkpoint_transforms.execute_checkpoint_plan",
            fake_execute_checkpoint_plan,
        )

        pipeline = CheckpointTransformPipeline([DtypeConversionCheckpointTransform])
        prepared = pipeline.apply(src, out, target_dtype=torch.float32)

        assert prepared == out
        assert (out / CHECKPOINT_PREPARED_MANIFEST).is_file()
        torch.testing.assert_close(_load_prepared_tensors(out)["weight"], torch.ones(2, dtype=torch.float32))

    def test_checkpoint_pipeline_rebuilds_when_layer_count_changes(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        _write_safetensors_checkpoint(src, {"weight": torch.ones(2, dtype=torch.float16)})

        pipeline = CheckpointTransformPipeline([DtypeConversionCheckpointTransform])
        pipeline.apply(src, out, target_dtype=torch.float32, num_hidden_layers=4)
        first_manifest = json.loads((out / CHECKPOINT_PREPARED_MANIFEST).read_text())

        pipeline.apply(src, out, target_dtype=torch.float32, num_hidden_layers=43)
        second_manifest = json.loads((out / CHECKPOINT_PREPARED_MANIFEST).read_text())

        assert first_manifest["num_hidden_layers"] == 4
        assert second_manifest["num_hidden_layers"] == 43

    def test_ort_weight_injection_resolves_cache_relative_spec_for_absolute_model_id(self, tmp_path):
        hf_cache = tmp_path / "hf_cache"
        prepared = hf_cache / "models--org--model" / "snapshots" / "prepared"
        export_dir = tmp_path / "export"
        prepared.mkdir(parents=True)
        export_dir.mkdir()
        save_file({"weight": torch.tensor([1.0, 2.0])}, str(prepared / "model.safetensors"))

        weight_spec_path = export_dir / "weight_spec.json"
        weight_spec_path.write_text(
            json.dumps(
                {
                    "files": [
                        {
                            "format": "safetensors",
                            "path": "models--org--model/snapshots/prepared/model.safetensors",
                        }
                    ],
                    "inputs": [{"name": "weight", "location": {"file": 0, "key": "weight"}}],
                    "model_id": str(prepared),
                    "model_name": "tiny",
                    "version": 5,
                }
            )
        )

        ort_inputs = load_weight_free_ort_inputs(weight_spec_path, {})

        assert ort_inputs["weight"].tolist() == [1.0, 2.0]

    def test_stacks_per_expert_weights_to_moe_weights(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        prefix = "model.layers.0.block_sparse_moe"

        gate_0 = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        gate_1 = gate_0 + 100
        up_0 = gate_0 + 200
        up_1 = gate_0 + 300
        down_0 = torch.arange(8, dtype=torch.float32).reshape(4, 2) + 400
        down_1 = down_0 + 100
        _write_safetensors_checkpoint(
            src,
            {
                f"{prefix}.experts.0.w1.weight": gate_0,
                f"{prefix}.experts.0.w3.weight": up_0,
                f"{prefix}.experts.0.w2.weight": down_0,
                f"{prefix}.experts.1.w1.weight": gate_1,
                f"{prefix}.experts.1.w3.weight": up_1,
                f"{prefix}.experts.1.w2.weight": down_1,
                "model.embed_tokens.weight": torch.ones(2, 4),
            },
        )

        pipeline = CheckpointTransformPipeline([MoEExpertStackingCheckpointTransform])
        pipeline.apply(
            src,
            out,
            target_dtype=torch.float32,
            config=SimpleNamespace(num_local_experts=2),
            max_workers=1,
        )

        tensors = _load_prepared_tensors(out)
        torch.testing.assert_close(
            tensors[f"{prefix}.moe_weights.gate"],
            torch.stack([gate_0, gate_1]).transpose(1, 2),
        )
        torch.testing.assert_close(
            tensors[f"{prefix}.moe_weights.up"],
            torch.stack([up_0, up_1]).transpose(1, 2),
        )
        torch.testing.assert_close(
            tensors[f"{prefix}.moe_weights.down"],
            torch.stack([down_0, down_1]).transpose(1, 2),
        )
        assert f"{prefix}.experts.gate_proj" not in tensors
        assert f"{prefix}.experts.down_proj_t" not in tensors

    def test_pipeline_keeps_expert_parallel_experts_canonical_with_one_final_write(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        prefix = "model.layers.0.block_sparse_moe"
        tensors = {}
        gate_weights = []
        up_weights = []
        down_weights = []
        for expert_index in range(8):
            gate = torch.arange(8, dtype=torch.float32).reshape(2, 4) + expert_index * 100
            up = gate + 1_000
            down = torch.arange(8, dtype=torch.float32).reshape(4, 2) + expert_index * 100 + 2_000
            gate_weights.append(gate)
            up_weights.append(up)
            down_weights.append(down)
            tensors[f"{prefix}.experts.{expert_index}.w1.weight"] = gate
            tensors[f"{prefix}.experts.{expert_index}.w3.weight"] = up
            tensors[f"{prefix}.experts.{expert_index}.w2.weight"] = down
        _write_safetensors_checkpoint(src, tensors)

        expected_weights = MoEWeights(
            gate=torch.stack(gate_weights).transpose(1, 2),
            up=torch.stack(up_weights).transpose(1, 2),
            down=torch.stack(down_weights).transpose(1, 2),
        )

        pipeline = CheckpointTransformPipeline(
            [MoEExpertStackingCheckpointTransform, DtypeConversionCheckpointTransform]
        )
        pipeline.apply(
            src,
            out,
            target_dtype=torch.float32,
            config=SimpleNamespace(num_local_experts=8, model_type="mixtral"),
            hash_params={
                "moe_prefill_flavour": "expert_parallel",
                "moe_prefill_num_pipeline_stages": 2,
                "moe_prefill_num_parallelized_experts": 4,
            },
            max_workers=1,
        )

        assert sorted(path.name for path in out.glob("*.safetensors")) == ["experts-layer-00000.safetensors"]
        tensors = _load_prepared_tensors(out)
        torch.testing.assert_close(tensors[f"{prefix}.moe_weights.gate"], expected_weights.gate)
        torch.testing.assert_close(tensors[f"{prefix}.moe_weights.up"], expected_weights.up)
        torch.testing.assert_close(tensors[f"{prefix}.moe_weights.down"], expected_weights.down)

    def test_pipeline_dequantizes_gptoss_to_canonical_final_keys(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        prefix = "model.layers.0.mlp.experts"
        _write_sharded_safetensors_checkpoint(
            src,
            {
                "experts-a.safetensors": {
                    f"{prefix}.gate_up_proj_blocks": torch.zeros((2, 6, 1, 2), dtype=torch.uint8),
                    f"{prefix}.gate_up_proj_scales": torch.full((2, 6, 1), 127, dtype=torch.uint8),
                    f"{prefix}.gate_up_proj_bias": torch.arange(12, dtype=torch.float16).reshape(2, 6),
                },
                "experts-b.safetensors": {
                    f"{prefix}.down_proj_blocks": torch.zeros((2, 4, 1, 2), dtype=torch.uint8),
                    f"{prefix}.down_proj_scales": torch.full((2, 4, 1), 127, dtype=torch.uint8),
                    f"{prefix}.down_proj_bias": torch.ones((2, 4), dtype=torch.float16),
                    "model.embed_tokens.weight": torch.ones((4, 4), dtype=torch.float16),
                },
            },
        )
        pipeline = CheckpointTransformPipeline(
            [
                GptOssMxfp4ExpertDequantSplitCheckpointTransform,
                MoEExpertStackingCheckpointTransform,
                MoEFusedExpertSplitCheckpointTransform,
                DtypeConversionCheckpointTransform,
            ]
        )

        pipeline.apply(
            src,
            out,
            target_dtype=torch.bfloat16,
            config=SimpleNamespace(num_local_experts=2, model_type="gpt_oss"),
            max_workers=1,
        )

        tensors = _load_prepared_tensors(out)
        moe_prefix = "model.layers.0.mlp.moe_weights"
        assert tensors[f"{moe_prefix}.gate"].shape == (2, 4, 3)
        assert tensors[f"{moe_prefix}.up"].shape == (2, 4, 3)
        assert tensors[f"{moe_prefix}.down"].shape == (2, 4, 4)
        assert tensors[f"{moe_prefix}.gate_bias"].dtype == torch.bfloat16
        assert tensors[f"{moe_prefix}.up_bias"].dtype == torch.bfloat16
        assert tensors[f"{moe_prefix}.down_bias"].dtype == torch.bfloat16
        assert tensors["model.embed_tokens.weight"].dtype == torch.bfloat16

    def test_pipeline_prefers_fused_layout_when_auxiliary_per_expert_keys_exist(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        main_prefix = "model.language_model.layers.0.mlp.experts"
        auxiliary_prefix = "mtp.layers.0.mlp.experts"
        canonical_prefix = "model.language_model.layers.0.mlp.moe_weights"
        tensors = {
            f"{main_prefix}.gate_up_proj": torch.ones((2, 4, 4)),
            f"{main_prefix}.down_proj": torch.ones((2, 2, 4)),
            f"{canonical_prefix}.gate": torch.ones((2, 4, 2)),
            f"{canonical_prefix}.up": torch.ones((2, 4, 2)),
            f"{canonical_prefix}.down": torch.ones((2, 2, 4)),
        }
        for expert_index in range(2):
            tensors.update(
                {
                    f"{auxiliary_prefix}.{expert_index}.gate_proj.weight": torch.ones((2, 4)),
                    f"{auxiliary_prefix}.{expert_index}.up_proj.weight": torch.ones((2, 4)),
                    f"{auxiliary_prefix}.{expert_index}.down_proj.weight": torch.ones((4, 2)),
                }
            )
        _write_safetensors_checkpoint(src, tensors)

        pipeline = CheckpointTransformPipeline(
            [
                MoEExpertStackingCheckpointTransform,
                MoEFusedExpertSplitCheckpointTransform,
                DtypeConversionCheckpointTransform,
            ]
        )
        plan, active_group_id = pipeline.build_plan(
            src,
            torch.float32,
            config=SimpleNamespace(num_local_experts=2, model_type="qwen3_5_moe"),
        )

        assert active_group_id == MoEFusedExpertSplitCheckpointTransform.TRANSFORM_ID
        assert MoEExpertStackingCheckpointTransform.TRANSFORM_ID not in plan.transform_ids
        output_refs = [ref for task in plan.tasks for ref in task.output_refs]
        assert len(output_refs) == len(set(output_refs))

    @pytest.mark.parametrize("layout", ["mixtral", "granite"])
    def test_pipeline_groups_fused_experts_across_source_shards(self, tmp_path, layout):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        prefix = "model.layers.0.block_sparse_moe"
        gate = torch.arange(8, dtype=torch.float16).reshape(1, 2, 4)
        up = gate + 100
        gate_up = torch.cat((gate, up), dim=1)
        down = torch.arange(8, dtype=torch.float16).reshape(1, 4, 2)

        if layout == "mixtral":
            gate_key = f"{prefix}.experts.gate_up_proj"
            down_key = f"{prefix}.experts.down_proj"
        else:
            gate_key = f"{prefix}.input_linear.weight"
            down_key = f"{prefix}.output_linear.weight"

        _write_sharded_safetensors_checkpoint(
            src,
            {
                "gate.safetensors": {gate_key: gate_up},
                "down.safetensors": {down_key: down},
            },
        )
        pipeline = CheckpointTransformPipeline(
            [MoEExpertStackingCheckpointTransform, MoEFusedExpertSplitCheckpointTransform]
        )

        pipeline.apply(
            src,
            out,
            target_dtype=torch.float32,
            config=SimpleNamespace(num_local_experts=1, model_type=layout),
            max_workers=1,
        )

        assert sorted(path.name for path in out.glob("*.safetensors")) == ["fused-group-00000.safetensors"]
        tensors = _load_prepared_tensors(out)
        moe_prefix = f"{prefix}.moe_weights"
        torch.testing.assert_close(tensors[f"{moe_prefix}.gate"], gate.transpose(1, 2).float())
        torch.testing.assert_close(tensors[f"{moe_prefix}.up"], up.transpose(1, 2).float())
        torch.testing.assert_close(tensors[f"{moe_prefix}.down"], down.transpose(1, 2).float())

        index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        assert set(index) == set(tensors)
        assert all((out / shard_name).is_file() for shard_name in index.values())

    def test_pipeline_splits_qwen_dim2_fused_experts_to_moe_weights(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        prefix = "model.language_model.layers.0.mlp.experts"
        moe_prefix = "model.language_model.layers.0.mlp.moe_weights"
        gate = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
        up = gate + 100
        gate_up = torch.cat((gate, up), dim=2)
        down = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        _write_safetensors_checkpoint(
            src,
            {
                f"{prefix}.gate_up_proj": gate_up,
                f"{prefix}.down_proj": down,
            },
        )

        pipeline = CheckpointTransformPipeline([MoEFusedExpertSplitCheckpointTransform])
        pipeline.apply(
            src,
            out,
            target_dtype=torch.float32,
            config=SimpleNamespace(num_experts=2),
        )

        tensors = _load_prepared_tensors(out)
        torch.testing.assert_close(tensors[f"{moe_prefix}.gate"], gate)
        torch.testing.assert_close(tensors[f"{moe_prefix}.up"], up)
        torch.testing.assert_close(tensors[f"{moe_prefix}.down"], down)

    def test_pipeline_splits_fused_experts_canonically_in_one_task(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        prefix = "model.layers.0.block_sparse_moe.experts"
        gate = torch.arange(32, dtype=torch.float32).reshape(4, 2, 4)
        up = gate + 100
        gate_up = torch.cat((gate, up), dim=1)
        down = torch.arange(32, dtype=torch.float32).reshape(4, 4, 2)
        _write_sharded_safetensors_checkpoint(
            src,
            {
                "gate.safetensors": {f"{prefix}.gate_up_proj": gate_up},
                "down.safetensors": {f"{prefix}.down_proj": down},
            },
        )
        pipeline = CheckpointTransformPipeline(
            [
                MoEFusedExpertSplitCheckpointTransform,
                DtypeConversionCheckpointTransform,
            ]
        )

        plan, _ = pipeline.build_plan(
            src,
            torch.float32,
            config=SimpleNamespace(num_local_experts=4, model_type="mixtral"),
            hash_params={
                "moe_prefill_flavour": "expert_parallel",
                "moe_prefill_num_pipeline_stages": 2,
                "moe_prefill_num_parallelized_experts": 2,
            },
        )
        pipeline.apply(src, out, target_dtype=torch.float32, plan=plan, max_workers=1)

        assert len(plan.tasks) == 1
        task = plan.tasks[0]
        assert task.params.as_dict()["stages"] == (
            "split",
            "dtype",
            "final",
        )
        assert [stage.params.transform_id for stage in task.stages] == [
            MoEFusedExpertSplitCheckpointTransform.TRANSFORM_ID,
            DtypeConversionCheckpointTransform.TRANSFORM_ID,
        ]
        assert {ref.stage for ref in task.stages[0].output_refs} == {"canonical"}
        assert set(task.stages[1].input_refs) == set(task.stages[0].output_refs)
        assert {ref.stage for ref in task.stages[1].output_refs} == {"final"}

        tensors = _load_prepared_tensors(out)
        moe_prefix = "model.layers.0.block_sparse_moe.moe_weights"
        torch.testing.assert_close(tensors[f"{moe_prefix}.gate"], gate.transpose(1, 2))
        torch.testing.assert_close(tensors[f"{moe_prefix}.up"], up.transpose(1, 2))
        torch.testing.assert_close(tensors[f"{moe_prefix}.down"], down.transpose(1, 2))
        assert sorted(path.name for path in out.glob("*.safetensors")) == ["fused-group-00000.safetensors"]

    def test_fused_plan_rejects_missing_required_tensor_before_output(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        prefix = "model.layers.0.block_sparse_moe.experts"
        _write_safetensors_checkpoint(
            src,
            {f"{prefix}.gate_up_proj": torch.ones((1, 4, 4), dtype=torch.float16)},
        )
        pipeline = CheckpointTransformPipeline([MoEFusedExpertSplitCheckpointTransform])

        with pytest.raises(ValueError, match="missing required keys"):
            pipeline.build_plan(
                src,
                torch.float32,
                config=SimpleNamespace(num_local_experts=1, model_type="mixtral"),
            )

        assert not (tmp_path / "out").exists()

    def test_grouped_plan_rejects_missing_expert_projection_before_output(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        prefix = "model.layers.0.block_sparse_moe"
        _write_safetensors_checkpoint(
            src,
            {
                f"{prefix}.experts.0.w1.weight": torch.ones(2, 4),
                f"{prefix}.experts.0.w2.weight": torch.ones(4, 2),
            },
        )
        pipeline = CheckpointTransformPipeline(
            [MoEExpertStackingCheckpointTransform, DtypeConversionCheckpointTransform]
        )

        with pytest.raises(ValueError, match="missing one of"):
            pipeline.build_plan(
                src,
                torch.float32,
                config=SimpleNamespace(num_local_experts=1, model_type="mixtral"),
            )

        assert not (tmp_path / "out").exists()

    def test_prefill_and_decode_share_one_prepared_checkpoint(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        prefix = "model.layers.0.block_sparse_moe"
        tensors = {}
        for expert_index in range(4):
            tensors[f"{prefix}.experts.{expert_index}.w1.weight"] = torch.ones(2, 4)
            tensors[f"{prefix}.experts.{expert_index}.w3.weight"] = torch.ones(2, 4)
            tensors[f"{prefix}.experts.{expert_index}.w2.weight"] = torch.ones(4, 2)
        _write_safetensors_checkpoint(src, tensors)
        pipeline = CheckpointTransformPipeline(
            [MoEExpertStackingCheckpointTransform, DtypeConversionCheckpointTransform]
        )
        config = SimpleNamespace(num_local_experts=4, model_type="mixtral")

        from QEfficient.exporter.weight_free.export import _prepared_checkpoint_hash

        hash_params = [
            {"moe_prefill_flavour": "decode_bmm"},
            {
                "moe_prefill_flavour": "expert_parallel",
                "moe_prefill_num_pipeline_stages": 2,
                "moe_prefill_num_parallelized_experts": 2,
                "moe_prefill_expert_parallel_chunk_size": 64,
            },
            {
                "moe_prefill_flavour": "expert_parallel",
                "moe_prefill_num_pipeline_stages": 4,
                "moe_prefill_num_parallelized_experts": 1,
                "moe_prefill_expert_parallel_chunk_size": 128,
            },
        ]
        hashes = set()
        for params in hash_params:
            plan, active_group = pipeline.build_plan(src, torch.float32, config=config, hash_params=params)
            hashes.add(
                _prepared_checkpoint_hash(
                    model_ref=str(src),
                    target_dtype=torch.float32,
                    active_group_transform_id=active_group,
                    plan_payload=plan.fingerprint_payload(),
                )
            )
        assert len(hashes) == 1

    def test_spec_builder_rejects_weight_shape_that_differs_from_checkpoint(self):
        from QEfficient.exporter.weight_free.checkpoint_key_resolver import _check_stored_shape

        _check_stored_shape("w", [8, 4, 2], "w", [8, 4, 2])
        _check_stored_shape("w", ["batch", 4, 2], "w", [8, 4, 2])
        with pytest.raises(ValueError, match="stored layout"):
            _check_stored_shape("moe.gate", [4, 2, 4, 2], "moe.gate", [8, 4, 2])

    def test_safetensors_header_shapes_match_tensors(self, tmp_path):
        from QEfficient.exporter.weight_free.checkpoint_key_resolver import _safetensors_shapes

        _write_safetensors_checkpoint(tmp_path, {"a": torch.ones(3, 5), "b": torch.ones(7)})
        assert _safetensors_shapes(str(tmp_path / "model.safetensors")) == {"a": [3, 5], "b": [7]}

    @staticmethod
    def _weight_graph(source_dtype, target_dtype, target_shape=(2, 2), source_shape=None):
        weight = ir.Value(name="weight", shape=target_shape, type=ir.TensorType(target_dtype))
        hidden = ir.Value(name="hidden", shape=[target_shape[1], 2], type=ir.TensorType(ir.DataType.FLOAT))
        output = ir.Value(name="output", shape=[target_shape[0], 2], type=ir.TensorType(ir.DataType.FLOAT))
        matmul = ir.Node(
            domain="",
            op_type="MatMul",
            inputs=[weight, hidden],
            outputs=[output],
            name="matmul",
            version=17,
        )
        graph = ir.Graph(
            inputs=[hidden],
            outputs=[output],
            nodes=[matmul],
            initializers=[weight],
            opset_imports={"": 17},
        )
        from QEfficient.exporter.weight_free.checkpoint_key_resolver import _promote_initializer

        _promote_initializer(SimpleNamespace(graph=graph), "weight", weight, source_dtype, source_shape)
        return graph

    def test_original_bfloat16_weight_casts_to_fp16_graph_dtype(self):
        graph = self._weight_graph(ir.DataType.BFLOAT16, ir.DataType.FLOAT16)

        assert [(value.name, value.dtype) for value in graph.inputs] == [
            ("hidden", ir.DataType.FLOAT),
            ("weight", ir.DataType.BFLOAT16),
        ]
        assert [node.op_type for node in graph] == ["Cast", "MatMul"]
        cast, matmul = list(graph)
        assert cast.attributes["to"].value == int(ir.DataType.FLOAT16)
        assert matmul.inputs[0].name == cast.outputs[0].name
        assert not graph.initializers

    def test_original_bfloat16_weight_has_no_cast_for_bfloat16_graph_dtype(self):
        graph = self._weight_graph(ir.DataType.BFLOAT16, ir.DataType.BFLOAT16)

        assert [(value.name, value.dtype) for value in graph.inputs] == [
            ("hidden", ir.DataType.FLOAT),
            ("weight", ir.DataType.BFLOAT16),
        ]
        assert [node.op_type for node in graph] == ["MatMul"]
        assert list(graph)[0].inputs[0].name == "weight"
        assert not graph.initializers

    def test_original_weight_layout_inserts_transpose(self):
        graph = self._weight_graph(
            ir.DataType.FLOAT16,
            ir.DataType.FLOAT16,
            target_shape=(2, 3),
            source_shape=[3, 2],
        )

        assert [(value.name, list(value.shape)) for value in graph.inputs] == [
            ("hidden", [3, 2]),
            ("weight", [3, 2]),
        ]
        assert [node.op_type for node in graph] == ["Transpose", "MatMul"]
        transpose, matmul = list(graph)
        assert list(transpose.attributes["perm"].value) == [1, 0]
        assert matmul.inputs[0].name == transpose.outputs[0].name

    def test_scheduler_waits_for_staged_dependency(self, tmp_path):
        execution_order = []

        first = CheckpointTask(
            task_id="stack",
            input_refs=(TensorRef("expert", "raw"),),
            output_refs=(TensorRef("expert", "stacked"),),
            source_files=("model.safetensors",),
            output_file="unused-stacked.safetensors",
            estimated_peak_bytes=1,
            params=TaskParams("stack"),
            runner=lambda src, out, dtype: execution_order.append("stack") or {},
        )
        second = CheckpointTask(
            task_id="pack",
            input_refs=(TensorRef("expert", "stacked"),),
            output_refs=(TensorRef("expert", "final"),),
            source_files=(),
            output_file="final.safetensors",
            estimated_peak_bytes=1,
            params=TaskParams("pack"),
            runner=lambda src, out, dtype: execution_order.append("pack") or {"expert": "final.safetensors"},
        )
        plan = CheckpointPlan(
            tasks=[second, first],
            raw_refs={TensorRef("expert", "raw")},
            target_dtype=torch.float32,
            source_fingerprint=[],
            transform_ids=("stack", "pack"),
        )

        result = execute_checkpoint_plan(
            plan,
            tmp_path,
            tmp_path,
            torch.float32,
            max_ram_bytes=2,
            max_workers=2,
        )

        assert execution_order == ["stack", "pack"]
        assert result == {"expert": "final.safetensors"}

    def test_scheduler_limits_concurrent_task_memory(self, tmp_path):
        lock = threading.Lock()
        active = 0
        max_active = 0

        def make_runner(name):
            def runner(src, out, dtype):
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                time.sleep(0.05)
                with lock:
                    active -= 1
                return {name: f"{name}.safetensors"}

            return runner

        tasks = [
            CheckpointTask(
                task_id=name,
                input_refs=(TensorRef(name, "raw"),),
                output_refs=(TensorRef(name, "final"),),
                source_files=(f"{name}.safetensors",),
                output_file=f"{name}.safetensors",
                estimated_peak_bytes=6,
                params=TaskParams("test"),
                runner=make_runner(name),
            )
            for name in ("a", "b")
        ]
        plan = CheckpointPlan(
            tasks=tasks,
            raw_refs={TensorRef("a", "raw"), TensorRef("b", "raw")},
            target_dtype=torch.float32,
            source_fingerprint=[],
            transform_ids=("test",),
        )

        execute_checkpoint_plan(
            plan,
            tmp_path,
            tmp_path,
            torch.float32,
            max_ram_bytes=10,
            max_workers=2,
        )

        assert max_active == 1

    def test_scheduler_rejects_task_above_memory_cap(self, tmp_path):
        task = CheckpointTask(
            task_id="too-large",
            input_refs=(TensorRef("weight", "raw"),),
            output_refs=(TensorRef("weight", "final"),),
            source_files=("model.safetensors",),
            output_file="model.safetensors",
            estimated_peak_bytes=11,
            params=TaskParams("test"),
            runner=lambda src, out, dtype: {},
        )
        plan = CheckpointPlan(
            tasks=[task],
            raw_refs={TensorRef("weight", "raw")},
            target_dtype=torch.float32,
            source_fingerprint=[],
            transform_ids=("test",),
        )

        with pytest.raises(ValueError, match="requires at least"):
            execute_checkpoint_plan(
                plan,
                tmp_path,
                tmp_path,
                torch.float32,
                max_ram_bytes=10,
            )

    def test_splits_dim2_fused_experts_with_bias_to_moe_weights(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        prefix = "model.layers.0.mlp.experts"
        moe_prefix = "model.layers.0.mlp.moe_weights"
        gate = torch.full((2, 3, 4), 1.0)
        up = torch.full((2, 3, 4), 2.0)
        gate_up = torch.empty(2, 3, 8)
        gate_up[..., 0::2] = gate
        gate_up[..., 1::2] = up
        down = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
        gate_bias = torch.full((2, 4), 3.0)
        up_bias = torch.full((2, 4), 4.0)
        gate_up_bias = torch.empty(2, 8)
        gate_up_bias[..., 0::2] = gate_bias
        gate_up_bias[..., 1::2] = up_bias
        down_bias = torch.full((2, 3), 5.0)
        _write_safetensors_checkpoint(
            src,
            {
                f"{prefix}.gate_up_proj": gate_up,
                f"{prefix}.down_proj": down,
                f"{prefix}.gate_up_proj_bias": gate_up_bias,
                f"{prefix}.down_proj_bias": down_bias,
            },
        )

        pipeline = CheckpointTransformPipeline([MoEFusedExpertSplitCheckpointTransform])
        pipeline.apply(
            src,
            out,
            target_dtype=torch.float32,
            config=SimpleNamespace(num_local_experts=2),
        )

        tensors = _load_prepared_tensors(out)
        torch.testing.assert_close(tensors[f"{moe_prefix}.gate"], gate)
        torch.testing.assert_close(tensors[f"{moe_prefix}.up"], up)
        torch.testing.assert_close(tensors[f"{moe_prefix}.down"], down)
        torch.testing.assert_close(tensors[f"{moe_prefix}.gate_bias"], gate_bias)
        torch.testing.assert_close(tensors[f"{moe_prefix}.up_bias"], up_bias)
        torch.testing.assert_close(tensors[f"{moe_prefix}.down_bias"], down_bias)

    def test_splits_granitemoe_fused_parallel_experts_to_moe_weights(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        prefix = "model.layers.0.block_sparse_moe"
        gate = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        up = gate + 100
        gate_up = torch.cat((gate, up), dim=0).reshape(1, 4, 4)
        down = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2)
        _write_safetensors_checkpoint(
            src,
            {
                f"{prefix}.input_linear.weight": gate_up,
                f"{prefix}.output_linear.weight": down,
            },
        )

        pipeline = CheckpointTransformPipeline([GraniteMoeFusedExpertSplitCheckpointTransform])
        pipeline.apply(
            src,
            out,
            target_dtype=torch.float32,
            config=SimpleNamespace(num_local_experts=1),
        )

        tensors = _load_prepared_tensors(out)
        torch.testing.assert_close(tensors[f"{prefix}.moe_weights.gate"], gate_up[:, :2, :].transpose(1, 2))
        torch.testing.assert_close(tensors[f"{prefix}.moe_weights.up"], gate_up[:, 2:, :].transpose(1, 2))
        torch.testing.assert_close(tensors[f"{prefix}.moe_weights.down"], down.transpose(1, 2))

    def test_minimax_m3_dense_gate_up_fusion(self, tmp_path):
        src = tmp_path / "src"
        out = tmp_path / "out"
        src.mkdir()
        dense_prefix = "language_model.model.layers.0.mlp"
        shared_prefix = "language_model.model.layers.3.block_sparse_moe.shared_experts"
        dense_gate = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        dense_up = dense_gate + 20
        shared_gate = dense_gate + 40
        shared_up = dense_gate + 60
        dense_down = torch.ones((3, 4), dtype=torch.float32)
        _write_safetensors_checkpoint(
            src,
            {
                f"{dense_prefix}.gate_proj.weight": dense_gate,
                f"{dense_prefix}.up_proj.weight": dense_up,
                f"{dense_prefix}.down_proj.weight": dense_down,
                f"{shared_prefix}.gate_proj.weight": shared_gate,
                f"{shared_prefix}.up_proj.weight": shared_up,
            },
        )

        config = SimpleNamespace(
            model_type="minimax_m3_vl",
            text_config=SimpleNamespace(model_type="minimax_m3_vl_text", num_local_experts=16),
        )
        pipeline = CheckpointTransformPipeline(
            [MiniMaxM3DenseGateUpCheckpointTransform, DtypeConversionCheckpointTransform]
        )
        pipeline.apply(src, out, target_dtype=torch.float16, config=config)

        tensors = _load_prepared_tensors(out)
        torch.testing.assert_close(
            tensors[f"{dense_prefix}.gate_up_proj.weight"],
            torch.cat((dense_gate, dense_up), dim=0).to(torch.float16),
        )
        torch.testing.assert_close(
            tensors[f"{shared_prefix}.gate_up_proj.weight"],
            torch.cat((shared_gate, shared_up), dim=0).to(torch.float16),
        )
        torch.testing.assert_close(tensors[f"{dense_prefix}.down_proj.weight"], dense_down.to(torch.float16))
        assert f"{dense_prefix}.gate_proj.weight" not in tensors
        assert f"{dense_prefix}.up_proj.weight" not in tensors

    def test_resolver_accepts_moe_weight_aliases(self):
        checkpoint_index = {
            "model.layers.0.mlp.moe_weights.gate": "model.safetensors",
            "model.layers.1.mlp.experts.moe_weights.up": "model.safetensors",
            "model.layers.2.block_sparse_moe.experts.down_proj_t": "model.safetensors",
        }
        backbone = MagicMock()
        backbone.base_model_prefix = "model"

        assert (
            find_checkpoint_key("model.layers.0.mlp.experts.moe_weights.gate", checkpoint_index, backbone)
            == "model.layers.0.mlp.moe_weights.gate"
        )
        assert (
            find_checkpoint_key("model.layers.1.mlp.moe_weights.up", checkpoint_index, backbone)
            == "model.layers.1.mlp.experts.moe_weights.up"
        )
        assert (
            find_checkpoint_key("model.layers.2.block_sparse_moe.moe_weights.down", checkpoint_index, backbone)
            == "model.layers.2.block_sparse_moe.experts.down_proj_t"
        )

    def test_resolver_accepts_granitemoe_router_layer_alias(self):
        checkpoint_index = {"model.layers.0.block_sparse_moe.router.layer.weight": "model.safetensors"}

        backbone = MagicMock()
        backbone.base_model_prefix = "model"
        assert (
            find_checkpoint_key("model.layers.0.block_sparse_moe.router.weight", checkpoint_index, backbone)
            == "model.layers.0.block_sparse_moe.router.layer.weight"
        )

    @pytest.mark.parametrize(
        ("onnx_name", "checkpoint_name"),
        [
            ("model.vision_model.patch_embed.proj.weight", "model.visual.patch_embed.proj.weight"),
            ("model.visual.patch_embed.proj.weight", "model.vision_model.patch_embed.proj.weight"),
        ],
    )
    def test_resolver_accepts_vlm_vision_namespace_aliases(self, onnx_name, checkpoint_name):
        backbone = MagicMock()
        backbone.base_model_prefix = "model"

        assert find_checkpoint_key(onnx_name, {checkpoint_name: "model.safetensors"}, backbone) == checkpoint_name

    def test_resolver_accepts_component_wrapper_prefix_for_root_parameter(self):
        backbone = MagicMock()
        backbone.base_model_prefix = "model"

        assert (
            find_checkpoint_key(
                "model.lm_head.weight",
                {"lm_head.weight": "model.safetensors"},
                backbone,
            )
            == "lm_head.weight"
        )

    def test_resolver_accepts_hf_model_prefix_for_component_parameter(self):
        backbone = MagicMock()
        backbone.base_model_prefix = ""

        assert (
            find_checkpoint_key(
                "language_model.embed_tokens.weight",
                {"model.language_model.embed_tokens.weight": "model.safetensors"},
                backbone,
            )
            == "model.language_model.embed_tokens.weight"
        )

    @pytest.mark.parametrize(
        ("onnx_name", "checkpoint_name"),
        [
            ("model.layers.0.mlp.gate.weight", "model.layers.0.mlp.router.weight"),
            ("model.layers.0.mlp.router.weight", "model.layers.0.mlp.gate.weight"),
        ],
    )
    def test_resolver_accepts_router_gate_aliases(self, onnx_name, checkpoint_name):
        backbone = MagicMock()
        backbone.base_model_prefix = "model"

        assert find_checkpoint_key(onnx_name, {checkpoint_name: "model.safetensors"}, backbone) == checkpoint_name

    @pytest.mark.parametrize(
        ("onnx_name", "checkpoint_name"),
        [
            (
                "model.model.language_model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
            ),
            (
                "model.model.language_model.layers.0.input_layernorm.weight",
                "language_model.model.layers.0.input_layernorm.weight",
            ),
            ("model.lm_head.weight", "language_model.lm_head.weight"),
        ],
    )
    def test_resolver_accepts_vlm_language_model_aliases(self, onnx_name, checkpoint_name):
        backbone = MagicMock()
        backbone.base_model_prefix = ""

        assert find_checkpoint_key(onnx_name, {checkpoint_name: "model.safetensors"}, backbone) == checkpoint_name

    @pytest.mark.parametrize("parameter_name", ["q_proj", "k_proj", "q_norm", "k_norm"])
    def test_resolver_accepts_minimax_vlm_indexer_aliases(self, parameter_name):
        onnx_name = f"model.model.language_model.layers.3.self_attn.indexer.{parameter_name}.weight"
        checkpoint_name = f"language_model.model.layers.3.self_attn.index_{parameter_name}.weight"
        backbone = MagicMock()
        backbone.base_model_prefix = ""

        assert find_checkpoint_key(onnx_name, {checkpoint_name: "model.safetensors"}, backbone) == checkpoint_name

    def test_resolver_combines_vlm_alias_with_active_transform(self):
        checkpoint_name = "language_model.model.layers.0.block_sparse_moe.router.weight"
        backbone = MagicMock()
        backbone.base_model_prefix = ""

        assert (
            find_checkpoint_key(
                "model.model.language_model.layers.0.mlp.gate.weight",
                {checkpoint_name: "model.safetensors"},
                backbone,
                MoEExpertStackingCheckpointTransform,
            )
            == checkpoint_name
        )

    def test_resolver_combines_vlm_router_bias_alias_with_active_transform(self):
        checkpoint_name = "language_model.model.layers.3.block_sparse_moe.e_score_correction_bias"
        backbone = MagicMock()
        backbone.base_model_prefix = ""

        assert (
            find_checkpoint_key(
                "language_model.layers.3.mlp.gate.e_score_correction_bias",
                {checkpoint_name: "model.safetensors"},
                backbone,
                MoEExpertStackingCheckpointTransform,
            )
            == checkpoint_name
        )

    def test_resolver_prefers_exact_router_gate_name(self):
        checkpoint_index = {
            "model.layers.0.mlp.gate.weight": "model.safetensors",
            "model.layers.0.mlp.router.weight": "model.safetensors",
        }
        backbone = MagicMock()
        backbone.base_model_prefix = "model"

        assert (
            find_checkpoint_key("model.layers.0.mlp.gate.weight", checkpoint_index, backbone)
            == "model.layers.0.mlp.gate.weight"
        )

    def test_resolver_strips_vlm_wrapper_prefix_before_visual_alias(self):
        backbone = MagicMock()
        backbone.base_model_prefix = "model"
        assert (
            find_checkpoint_key(
                "model.vision_model.patch_embed.proj.weight",
                {"visual.patch_embed.proj.weight": "model.safetensors"},
                backbone,
            )
            == "visual.patch_embed.proj.weight"
        )

    def test_resolver_maps_nested_qwen35_visual_prefix(self):
        backbone = MagicMock()
        backbone.base_model_prefix = "model"
        assert (
            find_checkpoint_key(
                "model.model.visual.patch_embed.proj.weight",
                {"model.language_model.visual.patch_embed.proj.weight": "model.safetensors"},
                backbone,
            )
            == "model.language_model.visual.patch_embed.proj.weight"
        )

    def test_resolver_strips_language_model_wrapper_for_tied_vlm_weights(self):
        backbone = MagicMock()
        backbone.base_model_prefix = "model"
        assert (
            find_checkpoint_key(
                "model.language_model.embed_tokens.weight", {"model.embed_tokens.weight": "model.safetensors"}, backbone
            )
            == "model.embed_tokens.weight"
        )
        assert (
            find_checkpoint_key(
                "language_model.embed_tokens.weight", {"model.embed_tokens.weight": "model.safetensors"}, backbone
            )
            == "model.embed_tokens.weight"
        )

    def test_non_persistent_buffers_are_classified_as_computed(self):
        import torch.nn as nn

        module = nn.Module()
        module.register_buffer("generated_mask", torch.ones(2), persistent=False)
        module.register_buffer("checkpoint_buffer", torch.ones(2), persistent=True)
        assert _is_non_persistent_buffer(module, "generated_mask")
        assert not _is_non_persistent_buffer(module, "checkpoint_buffer")

    def test_resolver_prefers_exact_lm_head_over_tied_embedding_alias(self):
        checkpoint_index = {
            "lm_head.weight": "model.safetensors",
            "model.embed_tokens.weight": "model.safetensors",
        }
        backbone = MagicMock()
        backbone.base_model_prefix = "model"
        assert find_checkpoint_key("lm_head.weight", checkpoint_index, backbone) == "lm_head.weight"

    def test_resolver_accepts_language_model_checkpoint_prefix(self):
        checkpoint_index = {
            "model.language_model.embed_tokens.weight": "model.safetensors",
            "model.language_model.layers.0.input_layernorm.weight": "model.safetensors",
        }
        backbone = MagicMock()
        backbone.base_model_prefix = "model"
        assert find_checkpoint_key("model.embed_tokens.weight", checkpoint_index, backbone) == (
            "model.language_model.embed_tokens.weight"
        )
        assert find_checkpoint_key("model.layers.0.input_layernorm.weight", checkpoint_index, backbone) == (
            "model.language_model.layers.0.input_layernorm.weight"
        )

    def test_resolver_maps_wrapped_vision_model_to_gemma4_vision_tower(self):
        checkpoint_name = "model.vision_tower.patch_embedder.position_embedding_table"
        backbone = MagicMock()
        backbone.base_model_prefix = "model"
        assert (
            find_checkpoint_key(
                "model.vision_model.patch_embedder.position_embedding_table",
                {checkpoint_name: "model.safetensors"},
                backbone,
            )
            == checkpoint_name
        )

    def test_resolver_combines_router_gate_alias_with_active_transform(self):
        checkpoint_name = "model.layers.0.block_sparse_moe.router.weight"
        backbone = MagicMock()
        backbone.base_model_prefix = "model"

        assert (
            find_checkpoint_key(
                "model.layers.0.mlp.gate.weight",
                {checkpoint_name: "model.safetensors"},
                backbone,
                MoEExpertStackingCheckpointTransform,
            )
            == checkpoint_name
        )

    def test_resolver_rejects_ambiguous_moe_weight_aliases(self):
        checkpoint_index = {
            "model.layers.0.mlp.experts.moe_weights.gate": "model.safetensors",
            "model.layers.0.mlp.moe_weights.gate": "model.safetensors",
        }
        backbone = MagicMock()
        backbone.base_model_prefix = "model"

        with pytest.raises(ValueError, match="Ambiguous checkpoint key"):
            find_checkpoint_key("model.layers.0.mlp.experts.moe_weights.gate", checkpoint_index, backbone)

    def test_resolver_rejects_ambiguous_prefix_fallbacks(self):
        checkpoint_index = {
            "base_model.model.embed_tokens.weight": "model.safetensors",
            "model.embed_tokens.weight": "model.safetensors",
        }
        backbone = MagicMock()
        backbone.base_model_prefix = "model"

        with pytest.raises(ValueError, match="Ambiguous checkpoint key"):
            find_checkpoint_key("base_model.model.embed_tokens.weight", checkpoint_index, backbone)

    def test_resolver_accepts_language_model_prefix_alias(self):
        checkpoint_index = {
            "model.language_model.embed_tokens.weight": "model.safetensors",
        }
        backbone = MagicMock()
        backbone.base_model_prefix = "model"

        assert (
            find_checkpoint_key("model.embed_tokens.weight", checkpoint_index, backbone)
            == "model.language_model.embed_tokens.weight"
        )

    @pytest.mark.parametrize(
        "state_kind,state_name",
        [
            ("parameter", "weight"),
            ("buffer", "running_scale"),
        ],
    )
    def test_promote_initializers_rejects_unresolved_model_state(self, tmp_path, monkeypatch, state_kind, state_name):
        src = tmp_path / "src"
        src.mkdir()
        _write_safetensors_checkpoint(src, {"other.weight": torch.ones(2, dtype=torch.float32)})

        class MissingStateModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if state_kind == "parameter":
                    self.register_parameter(state_name, torch.nn.Parameter(torch.ones(2)))
                else:
                    self.register_buffer(state_name, torch.ones(2))

        initializer = SimpleNamespace(shape=(2,), dtype=ir.DataType.FLOAT)
        graph = SimpleNamespace(initializers={state_name: initializer}, inputs=[])
        onnx_program = SimpleNamespace(model=SimpleNamespace(graph=graph))
        monkeypatch.setattr(
            checkpoint_key_resolver.ir,
            "Value",
            lambda name, shape, type: SimpleNamespace(name=name, shape=shape, type=type),
        )

        with pytest.raises(ValueError, match=f"Could not resolve model initializer '{state_name}'"):
            checkpoint_key_resolver.promote_initializers_and_build_spec(
                onnx_program=onnx_program,
                model_ref=str(src),
                model_name="tiny-missing-state",
                qeff_model=SimpleNamespace(model=MissingStateModel()),
            )

    @pytest.mark.parametrize(
        "state_kind,state_name",
        [
            ("buffer", "rotary_emb.inv_freq"),
            ("buffer", "model.rotary_emb.main_inv_freq"),
            ("buffer", "model.rotary_emb.main_original_inv_freq"),
            ("buffer", "model.rotary_emb.compress_inv_freq"),
            ("buffer", "model.rotary_emb.compress_original_inv_freq"),
            ("buffer", "transformer.h.0.attn.embed_positions"),
            ("buffer", "model.embed_tokens.embed_scale"),
            ("buffer", "model.layers.0.linear_attn._mask_causal"),
            ("parameter", "model.layers.4.self_attn.sinks"),
            ("parameter", "model.sin_cached"),
            ("parameter", "model.cos_cached"),
            ("buffer", "language_model.layers.0.self_attn.v_norm._qeff_unit_weight"),
        ],
    )
    def test_promote_initializers_keeps_computed_state_embedded(self, tmp_path, monkeypatch, state_kind, state_name):
        src = tmp_path / "src"
        src.mkdir()
        _write_safetensors_checkpoint(src, {"other.weight": torch.ones(2, dtype=torch.float32)})

        class ComputedStateModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                parent = self
                parts = state_name.split(".")
                for part in parts[:-1]:
                    child = torch.nn.Module()
                    setattr(parent, part, child)
                    parent = child
                if state_kind == "parameter":
                    parent.register_parameter(parts[-1], torch.nn.Parameter(torch.ones(2)))
                else:
                    parent.register_buffer(parts[-1], torch.ones(2))

        initializer = SimpleNamespace(shape=(2,), dtype=ir.DataType.FLOAT)
        graph = SimpleNamespace(initializers={state_name: initializer}, inputs=[])
        onnx_program = SimpleNamespace(model=SimpleNamespace(graph=graph))
        monkeypatch.setattr(
            checkpoint_key_resolver.ir,
            "Value",
            lambda name, shape, type: SimpleNamespace(name=name, shape=shape, type=type),
        )

        spec = checkpoint_key_resolver.promote_initializers_and_build_spec(
            onnx_program=onnx_program,
            model_ref=str(src),
            model_name="tiny-computed-state",
            qeff_model=SimpleNamespace(model=ComputedStateModel()),
        )

        assert state_name in graph.initializers
        assert graph.inputs == []
        assert spec.inputs == []

    def test_promotes_embed_tokens_for_tied_model(self, tmp_path, monkeypatch):
        """When tie_word_embeddings=True, torch.export deduplicates tied weights —
        only model.embed_tokens.weight appears as an ONNX initializer, never
        lm_head.weight. Verify the canonical name is promoted correctly."""
        src = tmp_path / "src"
        src.mkdir()
        tied_weight = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        _write_safetensors_checkpoint(src, {"model.embed_tokens.weight": tied_weight})

        class TiedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.embed_tokens = torch.nn.Embedding(4, 3)
                self.lm_head = torch.nn.Linear(3, 4, bias=False)
                self.lm_head.weight = self.model.embed_tokens.weight

        initializer = SimpleNamespace(shape=tied_weight.shape, dtype=ir.DataType.FLOAT)
        # Realistic: torch.export deduplicates tied weights — only the canonical
        # name (model.embed_tokens.weight) appears as an ONNX initializer.
        graph = SimpleNamespace(initializers={"model.embed_tokens.weight": initializer}, inputs=[])
        onnx_program = SimpleNamespace(model=SimpleNamespace(graph=graph))
        monkeypatch.setattr(
            checkpoint_key_resolver.ir,
            "Value",
            lambda name, shape, type: SimpleNamespace(name=name, shape=shape, type=type),
        )

        spec = checkpoint_key_resolver.promote_initializers_and_build_spec(
            onnx_program=onnx_program,
            model_ref=str(src),
            model_name="tiny-tied",
            qeff_model=SimpleNamespace(model=TiedModel()),
        )

        assert "model.embed_tokens.weight" not in graph.initializers
        assert [v.name for v in graph.inputs] == ["model.embed_tokens.weight"]
        assert spec.inputs[0].name == "model.embed_tokens.weight"
        assert spec.inputs[0].location.key == "model.embed_tokens.weight"

    def test_promotes_moe_alias_initializer(self, tmp_path, monkeypatch):
        src = tmp_path / "src"
        src.mkdir()
        weight = torch.ones(2, 3, 4)
        _write_safetensors_checkpoint(src, {"model.layers.0.mlp.moe_weights.gate": weight})

        class MoEAliasModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList([torch.nn.Module()])
                self.model.layers[0].mlp = torch.nn.Module()
                self.model.layers[0].mlp.experts = torch.nn.Module()
                self.model.layers[0].mlp.experts.moe_weights = torch.nn.ParameterDict(
                    {"gate": torch.nn.Parameter(weight)}
                )

        initializer = SimpleNamespace(shape=weight.shape, dtype=ir.DataType.FLOAT)
        graph = SimpleNamespace(initializers={"model.layers.0.mlp.moe_weights.gate": initializer}, inputs=[])
        onnx_program = SimpleNamespace(model=SimpleNamespace(graph=graph))
        monkeypatch.setattr(
            checkpoint_key_resolver.ir,
            "Value",
            lambda name, shape, type: SimpleNamespace(name=name, shape=shape, type=type),
        )

        spec = checkpoint_key_resolver.promote_initializers_and_build_spec(
            onnx_program=onnx_program,
            model_ref=str(src),
            model_name="tiny-moe-alias",
            qeff_model=SimpleNamespace(model=MoEAliasModel()),
        )

        assert "model.layers.0.mlp.moe_weights.gate" not in graph.initializers
        assert [value.name for value in graph.inputs] == ["model.layers.0.mlp.moe_weights.gate"]
        assert spec.inputs[0].name == "model.layers.0.mlp.moe_weights.gate"
        assert spec.inputs[0].location.key == "model.layers.0.mlp.moe_weights.gate"

    def test_promotes_lm_head_from_wrapped_tied_vlm(self, tmp_path, monkeypatch):
        src = tmp_path / "src"
        src.mkdir()
        tied_weight = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        checkpoint_key = "model.language_model.embed_tokens.weight"
        _write_safetensors_checkpoint(src, {checkpoint_key: tied_weight})

        class TiedVLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.language_model = torch.nn.Module()
                self.model.language_model.embed_tokens = torch.nn.Embedding(4, 3)
                self.lm_head = torch.nn.Linear(3, 4, bias=False)
                self.lm_head.weight = self.model.language_model.embed_tokens.weight

            def get_expanded_tied_weights_keys(self, all_submodels=True):
                return {"lm_head.weight": checkpoint_key}

        class DecoderWrapper(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = TiedVLM()
                self.language_model = self.model.model.language_model

        initializer = SimpleNamespace(shape=tied_weight.shape, dtype=ir.DataType.FLOAT)
        graph = SimpleNamespace(initializers={"model.lm_head.weight": initializer}, inputs=[])
        onnx_program = SimpleNamespace(model=SimpleNamespace(graph=graph))
        monkeypatch.setattr(
            checkpoint_key_resolver.ir,
            "Value",
            lambda name, shape, type: SimpleNamespace(name=name, shape=shape, type=type),
        )

        spec = checkpoint_key_resolver.promote_initializers_and_build_spec(
            onnx_program=onnx_program,
            model_ref=str(src),
            model_name="tiny-wrapped-tied-vlm",
            qeff_model=SimpleNamespace(model=DecoderWrapper()),
        )

        assert "model.lm_head.weight" not in graph.initializers
        assert [value.name for value in graph.inputs] == ["model.lm_head.weight"]
        assert spec.inputs[0].location.key == checkpoint_key

    def test_resolves_repeated_model_wrapper_prefix(self):
        checkpoint_key = "model.visual.patch_embed.proj.weight"
        checkpoint_index = {checkpoint_key: "base-0000.safetensors"}
        backbone = torch.nn.Module()

        assert (
            checkpoint_key_resolver.find_checkpoint_key(
                "model.model.visual.patch_embed.proj.weight", checkpoint_index, backbone
            )
            == checkpoint_key
        )


def _fake_export(
    self,
    example_inputs,
    output_names,
    dynamic_axes,
    onnx_transform_kwargs=None,
    export_dir=None,
    dynamo=False,
    dynamic_shapes=None,
    **export_kwargs,
):
    pass


class TestWeightFreeExportHash:
    def test_weight_free_export_hash_differs_from_regular_dynamo(self):
        config = SimpleNamespace(to_diff_dict=lambda: {"model_type": "llama"})
        common_model = SimpleNamespace(
            model=SimpleNamespace(config=config),
            hash_params={"pretrained_model_name_or_path": "tiny"},
            _use_onnx_subfunctions=False,
            _weight_free=False,
        )
        weight_free_model = SimpleNamespace(
            model=SimpleNamespace(config=config),
            hash_params={"pretrained_model_name_or_path": "tiny"},
            _use_onnx_subfunctions=False,
            _weight_free=True,
        )
        common_kwargs = {
            "example_inputs": {"input_ids": torch.ones(1, 2, dtype=torch.int64)},
            "output_names": ["logits"],
            "dynamic_axes": {"input_ids": {0: "batch_size"}},
            "dynamo": True,
        }

        regular_hash, regular_params = _generate_export_hash(
            common_model,
            (),
            dict(common_kwargs),
            _fake_export,
        )
        weight_free_hash, weight_free_params = _generate_export_hash(
            weight_free_model,
            (),
            dict(common_kwargs),
            _fake_export,
        )

        assert regular_hash != weight_free_hash
        assert "weight_free" not in regular_params
        assert weight_free_params["weight_free"] is True

    def test_original_checkpoint_export_hash_differs_from_converted_checkpoint(self):
        config = SimpleNamespace(to_diff_dict=lambda: {"model_type": "qwen3_5_moe"})
        common_model = {
            "model": SimpleNamespace(config=config),
            "hash_params": {"pretrained_model_name_or_path": "tiny"},
            "_use_onnx_subfunctions": False,
            "_weight_free": True,
        }
        common_kwargs = {
            "example_inputs": {"input_ids": torch.ones(1, 2, dtype=torch.int64)},
            "output_names": ["logits"],
            "dynamic_axes": {"input_ids": {0: "batch_size"}},
            "dynamo": True,
        }

        converted_hash, converted_params = _generate_export_hash(
            SimpleNamespace(**common_model, _use_original_checkpoint=False),
            (),
            dict(common_kwargs),
            _fake_export,
        )
        original_hash, original_params = _generate_export_hash(
            SimpleNamespace(**common_model, _use_original_checkpoint=True),
            (),
            dict(common_kwargs),
            _fake_export,
        )

        assert converted_hash != original_hash
        assert "use_original_checkpoint" not in converted_params
        assert original_params["use_original_checkpoint"] is True

    def test_minimax_capture_batch_changes_export_hash(self):
        config = SimpleNamespace(
            to_diff_dict=lambda: {"model_type": "minimax_m3_vl"},
            model_type="minimax_m3_vl",
        )
        qeff_model = SimpleNamespace(
            model=SimpleNamespace(config=config),
            hash_params={"pretrained_model_name_or_path": "tiny"},
            _use_onnx_subfunctions=True,
            _weight_free=True,
        )
        common_kwargs = {
            "output_names": ["logits"],
            "dynamic_axes": {"input_ids": {}},
            "dynamo": True,
        }

        batch_one_hash, batch_one_params = _generate_export_hash(
            qeff_model,
            (),
            {**common_kwargs, "example_inputs": {"input_ids": torch.ones(1, 1, dtype=torch.int64)}},
            _fake_export,
        )
        batch_two_hash, batch_two_params = _generate_export_hash(
            qeff_model,
            (),
            {**common_kwargs, "example_inputs": {"input_ids": torch.ones(2, 1, dtype=torch.int64)}},
            _fake_export,
        )

        assert batch_one_hash != batch_two_hash
        assert batch_one_params["onnx_export_batch_size"] == 1
        assert batch_two_params["onnx_export_batch_size"] == 2


class TestWeightFreeExportDtype:
    def test_target_dtype_prefers_normalized_torch_dtype_over_dtype(self):
        config = SimpleNamespace(torch_dtype=torch.float32, dtype=torch.float16)

        target_dtype = _resolve_weight_free_target_dtype(config)

        assert target_dtype is torch.float32
        assert config.torch_dtype is torch.float32
        assert config.dtype is torch.float32

    def test_target_dtype_accepts_string_alias_from_dtype(self):
        config = SimpleNamespace(torch_dtype=None, dtype="fp16")

        target_dtype = _resolve_weight_free_target_dtype(config)

        assert target_dtype is torch.float16
        assert config.torch_dtype is torch.float16
        assert config.dtype is torch.float16


class TestRuntimeRequirements:
    def test_validate_runtime_requirements_accepts_matching_requirements(self, monkeypatch):
        requirements = {"torch": "==2.13.0", "accelerate": "==1.10.1"}
        versions = {"torch": "2.13.0+cpu", "accelerate": "1.10.1"}

        monkeypatch.setattr(runtime_requirements.metadata, "version", lambda name: versions[name])

        validate_runtime_requirements(
            requirements,
            feature_name="weight_free=True",
            install_command="pip install -r requirements.txt",
        )

    def test_validate_runtime_requirements_reports_all_mismatches(self, monkeypatch):
        requirements = {"accelerate": "==1.10.1", "missing-package": "==1.0"}

        def version(name):
            if name == "missing-package":
                raise runtime_requirements.metadata.PackageNotFoundError
            return "1.14.0"

        monkeypatch.setattr(runtime_requirements.metadata, "version", version)

        with pytest.raises(AssertionError) as exc_info:
            validate_runtime_requirements(
                requirements,
                feature_name="dynamo=True",
                install_command="pip install -r requirements.txt",
            )

        message = str(exc_info.value)
        assert "dynamo=True requires the Dynamo export environment" in message
        assert "Mismatched packages:" in message
        assert "Install or repair the environment with:" in message
        assert "accelerate: installed 1.14.0, expected ==1.10.1" in message
        assert "missing-package: not installed, expected ==1.0" in message

    def test_weight_free_from_pretrained_validates_requirements_before_model_build(self, monkeypatch):
        calls = []

        def validate(feature_name):
            calls.append(feature_name)
            raise AssertionError("bad weight-free environment")

        monkeypatch.setattr(
            "QEfficient.transformers.models.modeling_auto.validate_dynamo_export_requirements",
            validate,
        )
        monkeypatch.setattr(
            "QEfficient.transformers.models.modeling_auto._build_meta_model",
            lambda *args, **kwargs: pytest.fail("_build_meta_model should not be called"),
        )

        with pytest.raises(AssertionError, match="bad weight-free environment"):
            QEFFAutoModelForCausalLM.from_pretrained("dummy-model", weight_free=True)

        assert calls == ["weight_free=True"]

    def test_reorder_inputs_drops_output_only_dynamic_shapes(self):
        from QEfficient.utils.export_utils import reorder_inputs_by_signature

        class VisionModel:
            def forward(self, pixel_values, image_grid_thw, image_idx):
                return pixel_values, image_grid_thw

        example_inputs = {
            "pixel_values": object(),
            "image_grid_thw": object(),
            "image_idx": object(),
        }
        dynamic_shapes = {
            "pixel_values": {0: "grid_height"},
            "image_grid_thw": {0: "vision_batch_size"},
            "deepstack_features": {1: "vision_batch_size"},
        }

        reordered_inputs, reordered_shapes = reorder_inputs_by_signature(VisionModel(), example_inputs, dynamic_shapes)

        assert list(reordered_inputs) == ["pixel_values", "image_grid_thw", "image_idx"]
        assert list(reordered_shapes) == ["pixel_values", "image_grid_thw", "image_idx"]
        assert reordered_shapes["image_idx"] == {}

    def test_export_wrapper_validates_dynamo_requirements_before_export(self, monkeypatch, tmp_path):
        from QEfficient.utils.export_utils import export_wrapper

        calls = []

        def validate(feature_name):
            calls.append(feature_name)
            raise AssertionError("bad dynamo environment")

        monkeypatch.setattr("QEfficient.utils.export_utils.validate_dynamo_export_requirements", validate)

        class DummyQEff:
            @export_wrapper
            def export(
                self,
                example_inputs,
                output_names,
                dynamic_axes,
                export_dir=None,
                dynamo=False,
                dynamic_shapes=None,
            ):
                pytest.fail("export should not run")

        with (
            pytest.warns(DeprecationWarning, match="Direct \\.export\\(\\) is deprecated"),
            pytest.raises(AssertionError, match="bad dynamo environment"),
        ):
            DummyQEff().export(
                example_inputs={},
                output_names=[],
                dynamic_axes={},
                export_dir=tmp_path,
                dynamo=True,
            )

        assert calls == ["dynamo=True"]


# ---------------------------------------------------------------------------
# TestTemporarilyEnableNestedCompileRegions
# ---------------------------------------------------------------------------


class TestTemporarilyEnableNestedCompileRegions:
    def test_patches_decoder_layers_and_restores(self):
        model_hf, _ = make_tiny_llama()
        qeff_model = QEFFAutoModelForCausalLM(model_hf)
        inner_model = qeff_model.model

        decoder_layers = [m for m in inner_model.modules() if isinstance(m, QEffLlamaDecoderLayer)]
        assert len(decoder_layers) > 0, "No QEffLlamaDecoderLayer found in wrapped model"

        original_qualnames = [getattr(m.forward, "__qualname__", "") for m in decoder_layers]

        with temporarily_enable_nested_compile_regions(inner_model, target_classes=[QEffLlamaDecoderLayer]):
            for m in decoder_layers:
                fwd = getattr(m, "forward", None)
                qualname = getattr(fwd, "__qualname__", "")
                assert (
                    "mark_compile_region" in qualname or "nested_compile_region" in qualname or "inner" in qualname
                ), (
                    f"Expected nested_compile_region wrapper on {m.__class__.__name__}.forward, "
                    f"got qualname: {qualname!r}"
                )

        for m, orig_qn in zip(decoder_layers, original_qualnames):
            fwd = getattr(m, "forward", None)
            qualname = getattr(fwd, "__qualname__", "")
            assert qualname == orig_qn, f"forward qualname not restored: expected {orig_qn!r}, got {qualname!r}"

    def test_noop_when_already_wrapped(self):
        model_hf, _ = make_tiny_llama()
        qeff_model = QEFFAutoModelForCausalLM(model_hf)
        inner_model = qeff_model.model

        decoder_layers = [m for m in inner_model.modules() if isinstance(m, QEffLlamaDecoderLayer)]

        with temporarily_enable_nested_compile_regions(inner_model, target_classes=[QEffLlamaDecoderLayer]):
            wrapped_forwards_first = [id(m.forward) for m in decoder_layers]

            with temporarily_enable_nested_compile_regions(inner_model, target_classes=[QEffLlamaDecoderLayer]):
                wrapped_forwards_second = [id(m.forward) for m in decoder_layers]

        assert len(wrapped_forwards_first) == len(wrapped_forwards_second)


# ---------------------------------------------------------------------------
# TestPreserveNestedCacheRetainedStateTransform
# ---------------------------------------------------------------------------


class TestPreserveNestedCacheRetainedStateTransform:
    def test_adds_retained_state_outputs_to_call_nodes(self):
        model = _make_minimal_onnx_with_repeated_subgraphs(num_layers=2, scatter_count_per_fn=2)
        changed = PreserveNestedCacheRetainedStateTransform.apply(model)
        assert changed, "Transform should have modified the model (dangling _RetainedState outputs)"

        for fn in model.functions:
            assert len(fn.output) >= 2, (
                f"Function '{fn.name}' should have at least 2 outputs after transform, got {list(fn.output)}"
            )

    def test_preserves_kv_cache_prefix_when_wiring_call_outputs(self):
        model = _make_minimal_onnx_with_repeated_subgraphs(num_layers=1, scatter_count_per_fn=2)
        for output in model.graph.output:
            output.name = output.name.replace("_RetainedState", "_X_RetainedState")

        changed = PreserveNestedCacheRetainedStateTransform.apply(model, kv_cache_prefix="X")

        assert changed
        assert [output.name for output in model.graph.output] == [
            "past_key.0_X_RetainedState",
            "past_value.0_X_RetainedState",
        ]
        assert list(model.graph.node[0].output) == [
            "past_key.0_X_RetainedState",
            "past_value.0_X_RetainedState",
        ]

    def test_noop_when_no_dangling_retained_states(self):
        model = _make_minimal_onnx_with_repeated_subgraphs(num_layers=2, scatter_count_per_fn=2)

        for out in list(model.graph.output):
            if out.name.endswith("_RetainedState"):
                model.graph.output.remove(out)

        changed = PreserveNestedCacheRetainedStateTransform.apply(model)
        assert not changed, "Transform should be a no-op when there are no dangling _RetainedState outputs"

    def test_rejects_missing_cache_writer_without_partial_rewire(self):
        model = _make_minimal_onnx_with_repeated_subgraphs(num_layers=1, scatter_count_per_fn=1)
        with pytest.raises(ValueError, match="Could not uniquely resolve"):
            PreserveNestedCacheRetainedStateTransform.apply(model)
        fn = model.functions[0]
        assert len(fn.output) == 1, f"Function with 1 scatter should not have outputs added, got {list(fn.output)}"
        assert not model.graph.node[0].output, "Function call must not be partially rewired"

    def test_uses_cache_input_lineage_when_moe_scatter_is_present(self):
        model = _make_minimal_onnx_with_repeated_subgraphs(
            num_layers=1,
            scatter_count_per_fn=2,
            include_unrelated_scatter=True,
        )

        changed = PreserveNestedCacheRetainedStateTransform.apply(model)

        assert changed
        fn = model.functions[0]
        call_node = model.graph.node[0]
        assert "moe_scatter_0" not in fn.output
        assert fn.output[-2:] == ["scatter_0_0", "scatter_0_1"]
        assert call_node.output[-2:] == ["past_key.0_RetainedState", "past_value.0_RetainedState"]


# ---------------------------------------------------------------------------
# TestRenameRepeatedSubgraphTransform
# ---------------------------------------------------------------------------


class TestRenameRepeatedSubgraphTransform:
    def test_renames_repeated_subgraph_functions(self):
        model = _make_minimal_onnx_with_repeated_subgraphs(num_layers=2)
        changed = RenameRepeatedSubgraphTransform.apply(model, target_classnames=["QEffLlamaDecoderLayer"])
        assert changed

        fn_names = [fn.name for fn in model.functions]
        assert "QEffLlamaDecoderLayer" in fn_names, f"Expected 'QEffLlamaDecoderLayer' in {fn_names}"
        assert "QEffLlamaDecoderLayer_1" in fn_names, f"Expected 'QEffLlamaDecoderLayer_1' in {fn_names}"

        node_op_types = [n.op_type for n in model.graph.node]
        assert "QEffLlamaDecoderLayer" in node_op_types
        assert "QEffLlamaDecoderLayer_1" in node_op_types

    def test_noop_on_empty_classnames(self):
        model = _make_minimal_onnx_with_repeated_subgraphs(num_layers=2)
        changed = RenameRepeatedSubgraphTransform.apply(model, target_classnames=[])
        assert not changed

    def test_noop_when_no_repeated_subgraph_functions(self):
        fn = helper.make_function(
            domain="",
            fname="SomeOtherFunction",
            inputs=[],
            outputs=[],
            nodes=[],
            opset_imports=[helper.make_opsetid("", 17)],
        )
        graph = helper.make_graph([], "g", [], [])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.functions.append(fn)

        changed = RenameRepeatedSubgraphTransform.apply(model, target_classnames=["QEffLlamaDecoderLayer"])
        assert not changed

    def test_handles_alternative_subgraph_pattern(self):
        fn0 = helper.make_function(
            domain="",
            fname="subgraph_0",
            inputs=[],
            outputs=[],
            nodes=[],
            opset_imports=[helper.make_opsetid("", 17)],
        )
        fn1 = helper.make_function(
            domain="",
            fname="subgraph_1",
            inputs=[],
            outputs=[],
            nodes=[],
            opset_imports=[helper.make_opsetid("", 17)],
        )
        call0 = helper.make_node("subgraph_0", inputs=[], outputs=[])
        call1 = helper.make_node("subgraph_1", inputs=[], outputs=[])
        graph = helper.make_graph([call0, call1], "g", [], [])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.functions.extend([fn0, fn1])

        changed = RenameRepeatedSubgraphTransform.apply(model, target_classnames=["MyDecoderLayer"])
        assert changed
        fn_names = {fn.name for fn in model.functions}
        assert "MyDecoderLayer" in fn_names


class TestSubfunctionTargetDiscovery:
    def test_preserves_ordered_duplicate_classes_from_model_hook(self):
        class FirstBlock(torch.nn.Module):
            pass

        class SecondBlock(torch.nn.Module):
            pass

        class ModelWithSubfunctionTargets(torch.nn.Module):
            def get_submodules_for_export(self):
                return [FirstBlock, FirstBlock, SecondBlock]

        assert get_decoder_layer_classes_for_export(ModelWithSubfunctionTargets()) == [
            FirstBlock,
            FirstBlock,
            SecondBlock,
        ]


# ---------------------------------------------------------------------------
# TestPruneFakeInitializersTransform
# ---------------------------------------------------------------------------


class TestPruneFakeInitializersTransform:
    def _make_mock_onnx_program(self, initializer_names, used_names, fake_initializers):
        from torch._subclasses.fake_tensor import FakeTensor

        initializers = {}
        for name in initializer_names:
            mock_init = MagicMock()
            if name in fake_initializers:
                fake_tensor = MagicMock(spec=FakeTensor)
                mock_init.const_value.raw = fake_tensor
            else:
                mock_init.const_value.raw = torch.zeros(2)
            initializers[name] = mock_init

        mock_graph = MagicMock()
        mock_graph.initializers = initializers

        mock_node = MagicMock()
        mock_node.inputs = list(used_names)
        mock_graph.__iter__ = lambda self: iter([mock_node])
        mock_graph.outputs = []

        mock_program = MagicMock()
        mock_program.model.graph = mock_graph
        return mock_program

    def test_prunes_fake_tensor_initializers(self):
        program = self._make_mock_onnx_program(
            initializer_names=["weight_a", "weight_b"],
            used_names=set(),
            fake_initializers={"weight_a"},
        )
        changed = PruneFakeInitializersTransform.apply(program)
        assert changed
        assert "weight_a" not in program.model.graph.initializers

    def test_preserves_used_fake_initializers(self):
        program = self._make_mock_onnx_program(
            initializer_names=["weight_a"],
            used_names={"weight_a"},
            fake_initializers={"weight_a"},
        )
        changed = PruneFakeInitializersTransform.apply(program)
        assert not changed
        assert "weight_a" in program.model.graph.initializers

    def test_preserves_non_fake_initializers(self):
        program = self._make_mock_onnx_program(
            initializer_names=["real_weight"],
            used_names=set(),
            fake_initializers=set(),
        )
        changed = PruneFakeInitializersTransform.apply(program)
        assert not changed
        assert "real_weight" in program.model.graph.initializers


class TestMaterializeLiftedAttentionMaskZeroInitializers:
    def test_materializes_meta_scalar_where_zero_input(self):
        raw_value = torch.empty((), device="meta", dtype=torch.float32)
        initializer = MagicMock()
        initializer.const_value.raw = raw_value

        node = MagicMock()
        node.op_type = "Where"
        node.inputs = [SimpleNamespace(name="condition"), SimpleNamespace(name="base_model.lifted_tensor_0")]
        node.metadata_props = {
            "pkg.torch.onnx.fx_node": "target=torch.ops.aten.where.ScalarOther",
            "pkg.torch.onnx.stack_trace": "attention_mask = create_bidirectional_mask(",
        }

        graph = MagicMock()
        graph.initializers = {"base_model.lifted_tensor_0": initializer}
        graph.__iter__ = lambda self: iter([node])

        program = MagicMock()
        program.model.graph = graph

        changed = _materialize_lifted_attention_mask_zero_initializers(program)

        assert changed
        program.apply_weights.assert_called_once()
        replacement = program.apply_weights.call_args.args[0]["base_model.lifted_tensor_0"]
        assert replacement.shape == torch.Size([])
        assert replacement.dtype is torch.float32
        assert replacement.item() == 0.0
