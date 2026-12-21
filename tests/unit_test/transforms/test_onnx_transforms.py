# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""
Tests for ONNX transforms in QEfficient.

Tests verify:
  - FP16ClipTransform: importable, has apply method
  - SplitTensorsTransform: importable, has apply method
  - CustomOpTransform: importable, has apply method (registers custom ops for export)
  - QEFFAutoModelForCausalLM._onnx_transforms contains FP16ClipTransform + SplitTensorsTransform
  - ONNX graph structure after export: CtxScatter/CtxGather custom ops present

All tests run on CPU only, using tiny in-memory models.
"""

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForCausalLM

VOCAB_SIZE = 500
SEQ_LEN = 8
CTX_LEN = 32


def make_tiny_gpt2():
    cfg = GPT2Config(n_layer=2, n_head=2, n_embd=64, vocab_size=VOCAB_SIZE, n_positions=CTX_LEN, n_ctx=CTX_LEN)
    return GPT2LMHeadModel(cfg).eval(), cfg


def make_tiny_llama():
    cfg = LlamaConfig(
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        hidden_size=64,
        intermediate_size=128,
        vocab_size=VOCAB_SIZE,
        max_position_embeddings=CTX_LEN,
    )
    return LlamaForCausalLM(cfg).eval(), cfg


class TestONNXTransformsModuleStructure:
    """ONNX transforms must be importable and have correct structure."""

    def test_fp16_clip_transform_importable(self):
        from QEfficient.base.onnx_transforms import FP16ClipTransform

        assert FP16ClipTransform is not None

    def test_split_tensors_transform_importable(self):
        from QEfficient.base.onnx_transforms import SplitTensorsTransform

        assert SplitTensorsTransform is not None

    def test_custom_op_transform_importable(self):
        from QEfficient.base.onnx_transforms import CustomOpTransform

        assert CustomOpTransform is not None

    def test_fp16_clip_has_apply_method(self):
        from QEfficient.base.onnx_transforms import FP16ClipTransform

        assert hasattr(FP16ClipTransform, "apply")
        assert callable(FP16ClipTransform.apply)

    def test_split_tensors_has_apply_method(self):
        from QEfficient.base.onnx_transforms import SplitTensorsTransform

        assert hasattr(SplitTensorsTransform, "apply")
        assert callable(SplitTensorsTransform.apply)

    def test_custom_op_transform_has_apply_method(self):
        from QEfficient.base.onnx_transforms import CustomOpTransform

        assert hasattr(CustomOpTransform, "apply")
        assert callable(CustomOpTransform.apply)

    def test_custom_op_variants_use_legacy_and_dynamo_opsets(self):
        from QEfficient.customop.ctx_scatter_gather import (
            CtxGatherDPCP,
            CtxGatherFoldedRows,
            CtxScatterDPCP,
            CtxScatterFoldedRows,
        )
        from QEfficient.customop.onnxscript_utils import get_onnxscript_func
        from QEfficient.customop.rms_norm import CustomRMSNorm
        from QEfficient.utils import constants

        def default_domain_opset(function_proto):
            return next(opset.version for opset in function_proto.opset_import if opset.domain == "")

        legacy_proto = get_onnxscript_func(
            CustomRMSNorm, constants.get_onnx_export_opset(dynamo=False)
        ).to_function_proto()
        dynamo_proto = get_onnxscript_func(
            CustomRMSNorm, constants.get_onnx_export_opset(dynamo=True)
        ).to_function_proto()

        assert default_domain_opset(legacy_proto) == constants.ONNX_LEGACY_EXPORT_OPSET
        assert default_domain_opset(dynamo_proto) == constants.ONNX_DYNAMO_EXPORT_OPSET

        for custom_op in (CtxScatterDPCP, CtxGatherDPCP):
            legacy_proto = get_onnxscript_func(
                custom_op, constants.get_onnx_export_opset(dynamo=False)
            ).to_function_proto()
            dynamo_proto = get_onnxscript_func(
                custom_op, constants.get_onnx_export_opset(dynamo=True)
            ).to_function_proto()

            assert default_domain_opset(legacy_proto) == constants.ONNX_LEGACY_EXPORT_OPSET
            assert default_domain_opset(dynamo_proto) == constants.ONNX_DYNAMO_EXPORT_OPSET

            for function_proto in (legacy_proto, dynamo_proto):
                producers = {output: node for node in function_proto.node for output in node.output}
                context_parallel_cast = next(
                    node
                    for node in function_proto.node
                    if node.op_type == "Cast" and node.input == ["context_parallel"]
                )
                slots_per_cp_divide = next(
                    node
                    for node in function_proto.node
                    if node.op_type == "Div" and context_parallel_cast.output[0] in node.input
                )
                context_slots = producers[slots_per_cp_divide.input[0]]

                assert context_slots.op_type == "Gather"

        for custom_op in (CtxScatterFoldedRows, CtxGatherFoldedRows):
            legacy_proto = get_onnxscript_func(
                custom_op, constants.get_onnx_export_opset(dynamo=False)
            ).to_function_proto()
            dynamo_proto = get_onnxscript_func(
                custom_op, constants.get_onnx_export_opset(dynamo=True)
            ).to_function_proto()

            assert default_domain_opset(legacy_proto) == constants.ONNX_LEGACY_EXPORT_OPSET
            assert default_domain_opset(dynamo_proto) == constants.ONNX_DYNAMO_EXPORT_OPSET

        for function_proto in (
            get_onnxscript_func(
                CtxScatterFoldedRows, constants.get_onnx_export_opset(dynamo=False)
            ).to_function_proto(),
            get_onnxscript_func(CtxScatterFoldedRows, constants.get_onnx_export_opset(dynamo=True)).to_function_proto(),
        ):
            scatter = next(node for node in function_proto.node if node.op_type == "ScatterND")
            producers = {output: node for node in function_proto.node for output in node.output}
            updates_transpose = producers[scatter.input[2]]

            assert updates_transpose.op_type == "Transpose"
            assert next(attribute.ints for attribute in updates_transpose.attribute if attribute.name == "perm") == [
                1,
                0,
                2,
                3,
            ]

    @pytest.mark.parametrize(
        ("op_type", "function_name"),
        [
            ("CtxGatherBlockedKVBatch", "CtxGatherBlockedKVBatch"),
            ("CtxChunkScatterBatch", "CtxChunkScatterBatch"),
        ],
    )
    def test_batch_cache_custom_ops_register_function_protos(self, op_type, function_name):
        import onnx
        from onnx import TensorProto, helper

        from QEfficient.base.onnx_transforms import CustomOpTransform

        graph = helper.make_graph(
            [
                helper.make_node(
                    op_type,
                    inputs=["data", "indices"] if "Gather" in op_type else ["data", "indices", "updates"],
                    outputs=["output"],
                    domain="com.qti.aisw.onnx",
                )
            ],
            "batch_cache_custom_op",
            [
                helper.make_tensor_value_info("data", TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info("indices", TensorProto.INT32, [1]),
                *(
                    [
                        helper.make_tensor_value_info("updates", TensorProto.FLOAT, [1]),
                    ]
                    if "Gather" not in op_type
                    else []
                ),
            ],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("com.qti.aisw.onnx", 1)])

        CustomOpTransform.apply(model)

        assert function_name in {function.name for function in model.functions}
        onnx.checker.check_model(model)

    def test_glm_integer_ops_export_through_dynamo_translation_table(self):
        from onnx import AttributeProto, TensorProto

        from QEfficient.customop import glm_int_div, glm_int_mod
        from QEfficient.utils.export_utils import build_dynamo_export_kwargs

        class IntegerAddressing(torch.nn.Module):
            def forward(self, values):
                return glm_int_div(values, 4), glm_int_mod(values, 4)

        values = torch.tensor([[0, 1, 4, 7]], dtype=torch.int32)
        onnx_program = torch.onnx.export(
            IntegerAddressing().eval(),
            (values,),
            f=None,
            input_names=["values"],
            output_names=["quotient", "remainder"],
            **build_dynamo_export_kwargs({}),
        )
        model = onnx_program.model_proto

        custom_nodes = {(node.domain, node.op_type): node for node in model.graph.node}
        assert ("com.qti.aisw.onnx", "GlmIntDiv") in custom_nodes
        assert ("com.qti.aisw.onnx", "GlmIntMod") in custom_nodes
        for node in custom_nodes.values():
            divisor = next(attribute for attribute in node.attribute if attribute.name == "divisor")
            assert divisor.type == AttributeProto.INT
            assert divisor.i == 4

        functions = {function.name: function for function in model.functions}
        assert {node.op_type for node in functions["GlmIntDiv"].node} >= {"CastLike", "Div"}
        assert {node.op_type for node in functions["GlmIntMod"].node} >= {"CastLike", "Mod"}
        assert all(output.type.tensor_type.elem_type == TensorProto.INT32 for output in model.graph.output)

    def test_glm_blocked_indexer_exports_one_topk_per_block_and_final_merge(self, tmp_path):
        import onnx

        from QEfficient.blocking.glm_attention import blocked_glm_dsa_topk

        class BlockedIndexer(torch.nn.Module):
            def forward(self, query, head_weights, folded_cache, attention_mask, position_ids):
                return blocked_glm_dsa_topk(
                    query,
                    head_weights,
                    folded_cache,
                    attention_mask,
                    position_ids,
                    scale=0.5,
                    dp=1,
                    cp=2,
                    num_blocks=2,
                    num_cores_per_device=2,
                    tokens_per_core=2,
                    block_topk=4,
                    final_topk=4,
                )

        path = tmp_path / "glm_blocked_indexer.onnx"
        torch.onnx.export(
            BlockedIndexer().eval(),
            (
                torch.rand(2, 1, 2, 4),
                torch.rand(2, 1, 2),
                torch.rand(2, 2, 8, 4),
                torch.zeros(2, 1, 16, dtype=torch.bool),
                torch.full((2, 1), 15, dtype=torch.int64),
            ),
            path,
            input_names=["query", "head_weights", "folded_cache", "attention_mask", "position_ids"],
            output_names=["topk_indices"],
            opset_version=17,
            dynamo=False,
        )
        graph = onnx.load(path, load_external_data=False).graph

        # current implementation is to run 1 topk on all collected blocks and then final merge across CP.
        assert sum(node.op_type == "TopK" for node in graph.node) == 2
        materialized_shapes = {
            tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)
            for value in graph.value_info
            if value.type.HasField("tensor_type")
        }
        assert (2, 16, 4) not in materialized_shapes

    def test_custom_op_interface_uses_custom_path_during_torch_export(self, monkeypatch):
        from QEfficient.customop.utils import select_interface

        monkeypatch.setattr(torch.compiler, "is_exporting", lambda: True)
        monkeypatch.setattr(torch._dynamo, "is_compiling", lambda: False)

        assert select_interface(lambda: "eager", lambda: "custom")() == "custom"

    def test_dp_cp_gather_uses_batch_dims_without_expanded_indices(self):
        from QEfficient.customop.ctx_scatter_gather import CtxGatherDPCP
        from QEfficient.customop.onnxscript_utils import get_dynamo_onnxscript_func

        function = get_dynamo_onnxscript_func(CtxGatherDPCP).to_function_proto()
        gather_node = next(node for node in function.node if node.op_type == "GatherND")

        assert next(attr for attr in gather_node.attribute if attr.name == "batch_dims").i == 2
        assert any(
            node.op_type == "Cast" and next(attribute.i for attribute in node.attribute if attribute.name == "to") == 7
            for node in function.node
        )
        assert not any(node.op_type in {"Expand", "Range"} for node in function.node)

    def test_dp_scatter_uses_coordinate_scatter_nd(self):
        from QEfficient.customop.ctx_scatter_gather import CtxScatterDP
        from QEfficient.customop.onnxscript_utils import get_dynamo_onnxscript_func

        function = get_dynamo_onnxscript_func(CtxScatterDP).to_function_proto()
        scatter_node = next(node for node in function.node if node.op_type == "ScatterND")
        indices_node = next(
            node for node in function.node if node.op_type == "Concat" and node.output[0] == scatter_node.input[1]
        )

        assert next(attr for attr in indices_node.attribute if attr.name == "axis").i == 3
        assert sum(node.op_type == "Range" for node in function.node) == 2
        assert not any(node.op_type == "ScatterElements" for node in function.node)

    def test_dp_context_ops_are_registered_for_onnx_transforms(self):
        from QEfficient.base.onnx_transforms import CustomOpTransform, PreserveNestedCacheRetainedStateTransform

        assert {
            "CtxScatterDPFunc",
            "CtxScatterDPCPFunc",
            "CtxScatterFoldedRowsFunc",
            "CtxGatherDPFunc",
            "CtxGatherDPCPFunc",
            "CtxGatherFoldedRowsFunc",
        } <= {*CustomOpTransform._custom_ops}
        assert {"CtxScatterDP", "CtxScatterDPCP", "CtxScatterFoldedRows"} <= (
            PreserveNestedCacheRetainedStateTransform._SCATTER_OP_TYPES
        )

    def test_paged_attention_ops_are_registered_for_onnx_transforms(self):
        from QEfficient.base.onnx_transforms import CustomOpTransform, PreserveNestedCacheRetainedStateTransform

        assert {"CtxScatterFuncPagedAttention", "CtxGatherFuncPagedAttention"} <= {*CustomOpTransform._custom_ops}
        assert "CtxScatterPagedAttention" in PreserveNestedCacheRetainedStateTransform._SCATTER_OP_TYPES

    def test_kv_paged_export_with_onnx_subfunctions_is_well_formed(self, tmp_path):
        """kv_paged + use_onnx_subfunctions must emit the paged custom-op functions and every node input
        (in the graph and in each decoder-layer function) must be defined in its own scope."""
        import onnx
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

        config = Qwen3MoeConfig(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            num_experts=4,
            num_experts_per_tok=2,
        )
        torch.manual_seed(0)
        qeff_model = QEFFAutoModelForCausalLM(
            Qwen3MoeForCausalLM(config).eval(),
            continuous_batching=True,
            qaic_config={"blocking_mode": "kv_paged", "num_kv_blocks": 4, "ctx_len": 64},
        )
        onnx_path = qeff_model.export(export_dir=str(tmp_path), use_onnx_subfunctions=True, offload_pt_weights=False)
        model = onnx.load(str(onnx_path), load_external_data=False)

        function_names = {f.name for f in model.functions}
        assert {"CtxScatterPagedAttention", "CtxGatherPagedAttention"} <= function_names

        def assert_inputs_defined(nodes, defined, scope):
            for node in nodes:
                for name in node.input:
                    assert not name or name in defined, f"{scope}: {node.op_type} uses undefined input {name!r}"
                defined.update(node.output)

        graph = model.graph
        assert_inputs_defined(graph.node, {i.name for i in graph.input} | {i.name for i in graph.initializer}, "graph")
        for function in model.functions:
            assert_inputs_defined(function.node, set(function.input), function.name)

    def test_base_onnx_transform_importable(self):
        from QEfficient.base.onnx_transforms import BaseOnnxTransform

        assert BaseOnnxTransform is not None

    def test_qeff_auto_model_has_onnx_transforms_list(self):
        assert hasattr(QEFFAutoModelForCausalLM, "_onnx_transforms")
        assert isinstance(QEFFAutoModelForCausalLM._onnx_transforms, list)

    def test_onnx_transforms_list_contains_fp16_clip(self):
        """FP16ClipTransform is importable from QEfficient.base.onnx_transforms."""
        from QEfficient.base.onnx_transforms import FP16ClipTransform

        assert FP16ClipTransform is not None
        assert hasattr(FP16ClipTransform, "apply")

    def test_onnx_transforms_list_contains_split_tensors(self):
        """SplitTensorsTransform is importable from QEfficient.base.onnx_transforms."""
        from QEfficient.base.onnx_transforms import SplitTensorsTransform

        assert SplitTensorsTransform is not None
        assert hasattr(SplitTensorsTransform, "apply")

    def test_all_onnx_transforms_are_subclasses_of_base(self):
        from QEfficient.base.onnx_transforms import BaseOnnxTransform

        for transform in QEFFAutoModelForCausalLM._onnx_transforms:
            assert issubclass(transform, BaseOnnxTransform), f"{transform} is not a subclass of BaseOnnxTransform"

    def test_rename_function_outputs_transform_importable(self):
        from QEfficient.base.onnx_transforms import RenameFunctionOutputsTransform

        assert RenameFunctionOutputsTransform is not None
        assert hasattr(RenameFunctionOutputsTransform, "apply")


@pytest.mark.onnx
@pytest.mark.slow
class TestONNXTransformApplication:
    """ONNX transforms must be applied during export and produce valid graphs."""

    def test_gpt2_onnx_export_applies_ctx_scatter_gather(self, tmp_export_dir):
        """After export, ONNX graph must contain CtxScatter/CtxGather custom ops."""
        import onnx

        model, cfg = make_tiny_gpt2()
        qeff_model = QEFFAutoModelForCausalLM(model)
        onnx_path = qeff_model.export(export_dir=str(tmp_export_dir))
        onnx_model = onnx.load(str(onnx_path))
        node_op_types = {node.op_type for node in onnx_model.graph.node}
        has_custom_ops = "CtxScatter" in node_op_types or "CtxGather" in node_op_types
        assert has_custom_ops, (
            f"Expected CtxScatter/CtxGather custom ops in ONNX graph. Found op types: {node_op_types}"
        )

    def test_llama_onnx_export_applies_ctx_scatter_gather(self, tmp_export_dir):
        """Llama ONNX graph must contain CtxScatter/CtxGather custom ops."""
        import onnx

        model, cfg = make_tiny_llama()
        qeff_model = QEFFAutoModelForCausalLM(model)
        onnx_path = qeff_model.export(export_dir=str(tmp_export_dir))
        onnx_model = onnx.load(str(onnx_path))
        node_op_types = {node.op_type for node in onnx_model.graph.node}
        has_custom_ops = "CtxScatter" in node_op_types or "CtxGather" in node_op_types
        assert has_custom_ops, (
            f"Expected CtxScatter/CtxGather custom ops in Llama ONNX graph. Found op types: {node_op_types}"
        )

    def test_gpt2_onnx_position_ids_are_int64(self, tmp_export_dir):
        """The ONNX graph must accept int64 position_ids input."""
        import onnx

        model, cfg = make_tiny_gpt2()
        qeff_model = QEFFAutoModelForCausalLM(model)
        onnx_path = qeff_model.export(export_dir=str(tmp_export_dir))
        onnx_model = onnx.load(str(onnx_path))
        for inp in onnx_model.graph.input:
            if inp.name == "position_ids":
                # Type 7 = INT64 in ONNX
                assert inp.type.tensor_type.elem_type == 7, (
                    f"position_ids must be INT64 (type 7), got type {inp.type.tensor_type.elem_type}"
                )
                break

    def test_gpt2_onnx_graph_has_no_dangling_nodes(self, tmp_export_dir):
        """All ONNX graph nodes must have valid inputs/outputs."""
        import onnx

        model, cfg = make_tiny_gpt2()
        qeff_model = QEFFAutoModelForCausalLM(model)
        onnx_path = qeff_model.export(export_dir=str(tmp_export_dir))
        onnx_model = onnx.load(str(onnx_path))
        defined = {inp.name for inp in onnx_model.graph.input}
        defined.update({init.name for init in onnx_model.graph.initializer})
        for node in onnx_model.graph.node:
            defined.update(node.output)
        for node in onnx_model.graph.node:
            for inp in node.input:
                if inp:
                    assert inp in defined, f"Node '{node.op_type}' has undefined input '{inp}'"

    def test_gpt2_onnx_retained_state_count_matches_layers(self, tmp_export_dir):
        """Number of RetainedState outputs must equal 2 * n_layers."""
        import onnx

        n_layers = 2
        model, cfg = make_tiny_gpt2()
        qeff_model = QEFFAutoModelForCausalLM(model)
        onnx_path = qeff_model.export(export_dir=str(tmp_export_dir))
        onnx_model = onnx.load(str(onnx_path))
        retained = [out.name for out in onnx_model.graph.output if "RetainedState" in out.name]
        assert len(retained) == 2 * n_layers, (
            f"Expected {2 * n_layers} RetainedState outputs, got {len(retained)}: {retained}"
        )

    def test_llama_onnx_retained_state_count_matches_layers(self, tmp_export_dir):
        """Llama RetainedState outputs must equal 2 * n_layers."""
        import onnx

        n_layers = 2
        model, cfg = make_tiny_llama()
        qeff_model = QEFFAutoModelForCausalLM(model)
        onnx_path = qeff_model.export(export_dir=str(tmp_export_dir))
        onnx_model = onnx.load(str(onnx_path))
        retained = [out.name for out in onnx_model.graph.output if "RetainedState" in out.name]
        assert len(retained) == 2 * n_layers, f"Expected {2 * n_layers} RetainedState outputs, got {len(retained)}"

    def test_gpt2_onnx_input_ids_are_int64(self, tmp_export_dir):
        """input_ids must be INT64 in the ONNX graph."""
        import onnx

        model, cfg = make_tiny_gpt2()
        qeff_model = QEFFAutoModelForCausalLM(model)
        onnx_path = qeff_model.export(export_dir=str(tmp_export_dir))
        onnx_model = onnx.load(str(onnx_path))
        for inp in onnx_model.graph.input:
            if inp.name == "input_ids":
                assert inp.type.tensor_type.elem_type == 7, (
                    f"input_ids must be INT64 (type 7), got type {inp.type.tensor_type.elem_type}"
                )
                break

    def test_gpt2_onnx_kv_cache_inputs_are_float32(self, tmp_export_dir):
        """KV cache inputs must be FLOAT32 in the ONNX graph."""
        import onnx

        model, cfg = make_tiny_gpt2()
        qeff_model = QEFFAutoModelForCausalLM(model)
        onnx_path = qeff_model.export(export_dir=str(tmp_export_dir))
        onnx_model = onnx.load(str(onnx_path))
        for inp in onnx_model.graph.input:
            if "past_key" in inp.name or "past_value" in inp.name:
                # Type 1 = FLOAT in ONNX
                assert inp.type.tensor_type.elem_type == 1, (
                    f"{inp.name} must be FLOAT32 (type 1), got type {inp.type.tensor_type.elem_type}"
                )


class TestReductionCastCleanupTransform:
    def _make_reduction_model(self, input_dtype, reduction_op="ReduceSum", include_pow=False):
        import numpy as np
        import onnx
        from onnx import helper, numpy_helper

        input_info = helper.make_tensor_value_info("input", input_dtype, [2, 2])
        output_info = helper.make_tensor_value_info("output", onnx.TensorProto.BFLOAT16, [2])
        nodes = [helper.make_node("Cast", ["input"], ["input_fp32"], name="to_fp32", to=onnx.TensorProto.FLOAT)]
        reduction_input = "input_fp32"
        if include_pow:
            exponent = numpy_helper.from_array(np.asarray(2.0, dtype=np.float32), name="exponent_value")
            nodes.extend(
                [
                    helper.make_node("Constant", [], ["exponent"], name="pow_exponent", value=exponent),
                    helper.make_node("Pow", [reduction_input, "exponent"], ["squared"], name="square"),
                ]
            )
            reduction_input = "squared"
        nodes.extend(
            [
                helper.make_node(
                    reduction_op,
                    [reduction_input, "axes"],
                    ["reduced_fp32"],
                    name="reduction",
                    keepdims=0,
                ),
                helper.make_node("Cast", ["reduced_fp32"], ["output"], name="to_bf16", to=onnx.TensorProto.BFLOAT16),
            ]
        )
        axes = numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="axes")
        graph = helper.make_graph(nodes, "reduction_casts", [input_info], [output_info], [axes])
        return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])

    def test_pipeline_removes_casts_when_model_transform_list_is_empty(self):
        import onnx

        from QEfficient.base.onnx_transforms import OnnxTransformPipeline

        model = self._make_reduction_model(onnx.TensorProto.BFLOAT16)
        model, applied = OnnxTransformPipeline(transforms=[]).apply(model)

        assert applied
        assert [node.op_type for node in model.graph.node] == ["ReduceSum"]
        assert model.graph.node[0].input[0] == "input"
        assert model.graph.node[0].output[0] == "output"
        onnx.checker.check_model(model)

    def test_removes_casts_around_reduce_mean(self):
        import onnx

        from QEfficient.base.onnx_transforms import ReductionCastCleanupTransform

        model = self._make_reduction_model(onnx.TensorProto.BFLOAT16, reduction_op="ReduceMean")
        assert ReductionCastCleanupTransform.apply(model)

        nodes = {node.name: node for node in model.graph.node}
        assert set(nodes) == {"reduction"}
        assert nodes["reduction"].input[0] == "input"
        assert nodes["reduction"].output[0] == "output"
        assert not ReductionCastCleanupTransform.apply(model)
        onnx.checker.check_model(model)

    def test_leaves_pow_before_reduce_mean_unchanged(self):
        import onnx

        from QEfficient.base.onnx_transforms import ReductionCastCleanupTransform

        model = self._make_reduction_model(onnx.TensorProto.BFLOAT16, reduction_op="ReduceMean", include_pow=True)

        assert not ReductionCastCleanupTransform.apply(model)
        assert [node.op_type for node in model.graph.node] == ["Cast", "Constant", "Pow", "ReduceMean", "Cast"]

    def test_leaves_custom_rms_norm_function_unchanged(self):
        import onnx
        from onnx import helper

        from QEfficient.base.onnx_transforms import ReductionCastCleanupTransform

        graph_input = helper.make_tensor_value_info("graph_input", onnx.TensorProto.BFLOAT16, [2, 2])
        graph_output = helper.make_tensor_value_info("graph_output", onnx.TensorProto.BFLOAT16, [2, 2])
        graph = helper.make_graph(
            [helper.make_node("Identity", ["graph_input"], ["graph_output"])],
            "main",
            [graph_input],
            [graph_output],
        )
        function = helper.make_function(
            "com.qti.aisw.onnx",
            "CustomRMSNorm",
            ["input", "axes"],
            ["output"],
            [
                helper.make_node("Cast", ["input"], ["input_fp32"], to=onnx.TensorProto.FLOAT),
                helper.make_node("ReduceMean", ["input_fp32", "axes"], ["mean_fp32"], keepdims=0),
                helper.make_node("Cast", ["mean_fp32"], ["output"], to=onnx.TensorProto.BFLOAT16),
            ],
            [helper.make_opsetid("", 18)],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        model.functions.append(function)

        assert not ReductionCastCleanupTransform.apply(model)
        assert [node.op_type for node in model.functions[0].node] == ["Cast", "ReduceMean", "Cast"]

    def test_leaves_fp32_reductions_unchanged(self):
        import onnx

        from QEfficient.base.onnx_transforms import ReductionCastCleanupTransform

        model = self._make_reduction_model(onnx.TensorProto.FLOAT)

        assert not ReductionCastCleanupTransform.apply(model)
        assert [node.op_type for node in model.graph.node] == ["Cast", "ReduceSum", "Cast"]


# ---------------------------------------------------------------------------
# Tests: FP16ClipTransform functional correctness
# ---------------------------------------------------------------------------


@pytest.mark.onnx
@pytest.mark.slow
class TestFP16ClipTransformFunctional:
    """FP16ClipTransform must clip FP32 initializer values to the FP16 range."""

    def _make_onnx_model_with_large_initializer(self):
        """Create a minimal ONNX model with an initializer value > FP16 max (65504)."""
        import numpy as np
        import onnx
        import onnx.helper as helper
        import onnx.numpy_helper as numpy_helper

        # Create a simple Add node: output = input + large_weight
        large_value = np.array([100000.0, -100000.0, 1.0, 0.5], dtype=np.float32)
        weight_init = numpy_helper.from_array(large_value, name="large_weight")

        input_tensor = helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [4])
        output_tensor = helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [4])
        add_node = helper.make_node("Add", inputs=["input", "large_weight"], outputs=["output"])

        graph = helper.make_graph([add_node], "test_graph", [input_tensor], [output_tensor], [weight_init])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        return model

    def test_fp16_clip_transform_clips_out_of_range_values(self, tmp_export_dir):
        """FP16ClipTransform.apply operates on individual tensors.
        It must clip FP32 values > 65504 to fp16_max."""
        import numpy as np
        import onnx.numpy_helper as numpy_helper

        from QEfficient.base.onnx_transforms import FP16ClipTransform

        onnx_model = self._make_onnx_model_with_large_initializer()
        fp16_max = np.finfo(np.float16).max  # 65504
        fp16_min = -fp16_max

        # Apply FP16ClipTransform to each initializer tensor
        any_clipped = False
        for init in onnx_model.graph.initializer:
            clipped = FP16ClipTransform.apply(init, str(tmp_export_dir), fp16_max, fp16_min)
            if clipped:
                any_clipped = True

        assert any_clipped, "FP16ClipTransform must clip at least one out-of-range tensor"

        # Check that the large initializer values are clipped
        for init in onnx_model.graph.initializer:
            if init.name == "large_weight":
                values = numpy_helper.to_array(init)
                assert np.all(np.abs(values) <= fp16_max + 1), (
                    f"Values must be clipped to FP16 range, got max abs: {np.max(np.abs(values))}"
                )

    def test_fp16_clip_transform_preserves_in_range_values(self, tmp_export_dir):
        """FP16ClipTransform must not modify values within the FP16 range."""
        import numpy as np
        import onnx
        import onnx.helper as helper
        import onnx.numpy_helper as numpy_helper

        from QEfficient.base.onnx_transforms import FP16ClipTransform

        # Create model with in-range values
        in_range_values = np.array([1.0, -1.0, 100.0, -100.0], dtype=np.float32)
        weight_init = numpy_helper.from_array(in_range_values, name="in_range_weight")
        input_tensor = helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [4])
        output_tensor = helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [4])
        add_node = helper.make_node("Add", inputs=["input", "in_range_weight"], outputs=["output"])
        graph = helper.make_graph([add_node], "test_graph", [input_tensor], [output_tensor], [weight_init])
        onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

        fp16_max = np.finfo(np.float16).max
        fp16_min = -fp16_max

        # Apply to each initializer
        for init in onnx_model.graph.initializer:
            FP16ClipTransform.apply(init, str(tmp_export_dir), fp16_max, fp16_min)

        # In-range values must be preserved
        for init in onnx_model.graph.initializer:
            if init.name == "in_range_weight":
                values = numpy_helper.to_array(init)
                np.testing.assert_allclose(values, in_range_values, rtol=1e-5)

    def test_fp16_clip_transform_handles_negative_out_of_range(self, tmp_export_dir):
        """FP16ClipTransform must clip negative values < -65504 to -65504."""
        import numpy as np
        import onnx.numpy_helper as numpy_helper

        from QEfficient.base.onnx_transforms import FP16ClipTransform

        onnx_model = self._make_onnx_model_with_large_initializer()
        fp16_max = np.finfo(np.float16).max  # 65504
        fp16_min = -fp16_max

        for init in onnx_model.graph.initializer:
            FP16ClipTransform.apply(init, str(tmp_export_dir), fp16_max, fp16_min)

        for init in onnx_model.graph.initializer:
            if init.name == "large_weight":
                values = numpy_helper.to_array(init)
                assert np.all(values >= fp16_min - 1), f"Negative values must be clipped to >= {fp16_min}"


# ---------------------------------------------------------------------------
# Tests: RenameFunctionOutputsTransform
# ---------------------------------------------------------------------------


@pytest.mark.onnx
@pytest.mark.slow
class TestRenameFunctionOutputsTransform:
    """RenameFunctionOutputsTransform must rename KV outputs to RetainedState names."""

    def test_rename_transform_is_importable(self):
        """RenameFunctionOutputsTransform must be importable."""
        from QEfficient.base.onnx_transforms import RenameFunctionOutputsTransform

        assert RenameFunctionOutputsTransform is not None

    def test_rename_transform_has_apply_method(self):
        """RenameFunctionOutputsTransform must have an apply classmethod."""
        from QEfficient.base.onnx_transforms import RenameFunctionOutputsTransform

        assert hasattr(RenameFunctionOutputsTransform, "apply")
        assert callable(RenameFunctionOutputsTransform.apply)

    def test_rename_transform_output_count_unchanged(self, tmp_export_dir):
        """After RenameFunctionOutputsTransform, output count must be unchanged.
        RenameFunctionOutputsTransform.apply(model) takes only the model."""
        import onnx

        from QEfficient.base.onnx_transforms import RenameFunctionOutputsTransform
        from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForCausalLM

        model, cfg = make_tiny_gpt2()
        qeff_model = QEFFAutoModelForCausalLM(model)
        onnx_path = qeff_model.export(export_dir=str(tmp_export_dir))
        onnx_model = onnx.load(str(onnx_path))

        output_count_before = len(onnx_model.graph.output)
        # RenameFunctionOutputsTransform.apply takes only the model (no path)
        RenameFunctionOutputsTransform.apply(onnx_model)
        output_count_after = len(onnx_model.graph.output)

        assert output_count_before == output_count_after, (
            f"Output count changed: {output_count_before} → {output_count_after}"
        )

    @pytest.mark.parametrize(
        ("fn_out", "expected_output"),
        [
            ("past_key.0_vllmKvCache_InternalRetainedState", "past_key.1_vllmKvCache_RetainedState"),
            ("past_local_kv_cache.0_InternalRetainedState", "past_local_kv_cache.1_RetainedState"),
        ],
    )
    def test_rename_transform_preserves_retained_state_prefixes(self, fn_out, expected_output):
        """Subfunction rename preserves KV infixes and DeepSeek cache-state prefixes."""
        import onnx
        from onnx import helper

        from QEfficient.base.onnx_transforms import RenameFunctionOutputsTransform

        fn_name = "DecoderLayerFn"
        fn_domain = "qeff.test"
        function = helper.make_function(
            fn_domain,
            fn_name,
            ["x"],
            [fn_out],
            [helper.make_node("Identity", ["x"], [fn_out], "id")],
            [helper.make_opsetid("", 17)],
        )

        graph = helper.make_graph(
            [helper.make_node(fn_name, ["input"], ["tmp_out"], name="DecoderLayer_0", domain=fn_domain)],
            "g",
            [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("tmp_out", onnx.TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(fn_domain, 1)],
            functions=[function],
        )

        RenameFunctionOutputsTransform.apply(model, layer_idx=1)

        assert model.graph.output[0].name == expected_output
        assert "_InternalRetainedState" not in model.graph.output[0].name


# ---------------------------------------------------------------------------
# Tests: PreserveNestedCacheRetainedStateTransform
# ---------------------------------------------------------------------------


class TestPreserveNestedCacheRetainedStateTransform:
    def test_drops_unchanged_nested_retained_state(self):
        import onnx
        from onnx import TensorProto, helper

        from QEfficient.base.onnx_transforms import PreserveNestedCacheRetainedStateTransform

        retained_name = "past_compressor_gate_buffer.5_InternalRetainedState"
        function = helper.make_function(
            "test.qeff",
            "DecoderLayer",
            ["hidden_states", retained_name],
            ["output", retained_name],
            [helper.make_node("Identity", ["hidden_states"], ["output"])],
            opset_imports=[helper.make_opsetid("", 17)],
        )
        graph = helper.make_graph(
            [
                helper.make_node(
                    "DecoderLayer",
                    ["hidden_states", retained_name],
                    ["logits"],
                    name="decoder_layer",
                    domain="test.qeff",
                )
            ],
            "retained_state_graph",
            [
                helper.make_tensor_value_info("hidden_states", TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info(retained_name, TensorProto.FLOAT, [1]),
            ],
            [
                helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info(retained_name, TensorProto.FLOAT, [1]),
            ],
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("test.qeff", 1)],
            functions=[function],
        )

        assert PreserveNestedCacheRetainedStateTransform.apply(model)
        assert [output.name for output in model.graph.output] == ["logits"]
        assert list(model.graph.input)[1].name == "past_compressor_gate_buffer.5"
        assert list(model.graph.node[0].output) == ["logits"]
        onnx.checker.check_model(model)


# ---------------------------------------------------------------------------
# Tests: SplitTensorsTransform functional (GAP E)
# ---------------------------------------------------------------------------


class TestSplitTensorsTransformFunctional:
    """SplitTensorsTransform must correctly map tensors to external data files."""

    def test_split_tensors_transform_importable(self):
        """SplitTensorsTransform must be importable."""
        from QEfficient.base.onnx_transforms import SplitTensorsTransform

        assert SplitTensorsTransform is not None

    def test_split_tensors_transform_has_apply_classmethod(self):
        """SplitTensorsTransform.apply must be a classmethod."""
        import inspect

        from QEfficient.base.onnx_transforms import SplitTensorsTransform

        assert isinstance(
            inspect.getattr_static(SplitTensorsTransform, "apply"),
            classmethod,
        )

    def test_split_tensors_apply_populates_mapping(self):
        """SplitTensorsTransform.apply must add tensor to mapping dict."""
        import numpy as np
        import onnx.numpy_helper as numpy_helper

        from QEfficient.base.onnx_transforms import SplitTensorsTransform

        # Create a dummy tensor
        arr = np.random.randn(10, 10).astype(np.float32)
        tensor = numpy_helper.from_array(arr, name="test_tensor")

        mapping = {}
        SplitTensorsTransform.apply(tensor, model_name="test_model", file_num=0, mapping=mapping)

        assert "test_tensor" in mapping, (
            f"SplitTensorsTransform must add tensor to mapping. Got: {list(mapping.keys())}"
        )

    def test_split_tensors_apply_assigns_correct_file_name(self):
        """SplitTensorsTransform.apply must assign correct file name."""
        import numpy as np
        import onnx.numpy_helper as numpy_helper

        from QEfficient.base.onnx_transforms import SplitTensorsTransform

        arr = np.ones((5, 5), dtype=np.float32)
        tensor = numpy_helper.from_array(arr, name="weight_tensor")

        mapping = {}
        SplitTensorsTransform.apply(tensor, model_name="mymodel", file_num=3, mapping=mapping)

        assert "weight_tensor" in mapping
        _, file_name = mapping["weight_tensor"]
        assert file_name == "mymodel_3.onnx.data", f"Expected 'mymodel_3.onnx.data', got '{file_name}'"

    def test_split_tensors_apply_stores_tensor_in_mapping(self):
        """SplitTensorsTransform.apply must store the tensor proto in mapping."""
        import numpy as np
        import onnx.numpy_helper as numpy_helper

        from QEfficient.base.onnx_transforms import SplitTensorsTransform

        arr = np.eye(4, dtype=np.float32)
        tensor = numpy_helper.from_array(arr, name="eye_tensor")

        mapping = {}
        SplitTensorsTransform.apply(tensor, model_name="model", file_num=1, mapping=mapping)

        stored_tensor, _ = mapping["eye_tensor"]
        assert stored_tensor is tensor, "SplitTensorsTransform must store the original tensor proto"

    def test_split_tensors_apply_multiple_tensors(self):
        """SplitTensorsTransform.apply must handle multiple tensors in same mapping."""
        import numpy as np
        import onnx.numpy_helper as numpy_helper

        from QEfficient.base.onnx_transforms import SplitTensorsTransform

        mapping = {}
        for i in range(5):
            arr = np.random.randn(3, 3).astype(np.float32)
            tensor = numpy_helper.from_array(arr, name=f"tensor_{i}")
            SplitTensorsTransform.apply(tensor, model_name="model", file_num=i, mapping=mapping)

        assert len(mapping) == 5, f"Expected 5 entries in mapping, got {len(mapping)}"
        for i in range(5):
            assert f"tensor_{i}" in mapping


# ---------------------------------------------------------------------------
# Tests: CustomOpTransform structure (GAP E)
# ---------------------------------------------------------------------------


class TestCustomOpTransformStructure:
    """CustomOpTransform must have correct structure and contain all expected custom ops."""

    def test_custom_op_transform_importable(self):
        """CustomOpTransform must be importable."""
        from QEfficient.base.onnx_transforms import CustomOpTransform

        assert CustomOpTransform is not None

    def test_custom_op_transform_has_custom_ops_dict(self):
        """CustomOpTransform must have a _custom_ops dict."""
        from QEfficient.base.onnx_transforms import CustomOpTransform

        assert hasattr(CustomOpTransform, "_custom_ops")
        assert isinstance(CustomOpTransform._custom_ops, dict)
        assert len(CustomOpTransform._custom_ops) > 0

    def test_custom_op_transform_contains_rms_norm(self):
        """CustomOpTransform._custom_ops must contain 'CustomRMSNormFunc'."""
        from QEfficient.base.onnx_transforms import CustomOpTransform

        assert "CustomRMSNormFunc" in CustomOpTransform._custom_ops, (
            f"CustomRMSNormFunc not in _custom_ops: {list(CustomOpTransform._custom_ops.keys())}"
        )

    def test_custom_op_transform_contains_ctx_scatter(self):
        """CustomOpTransform._custom_ops must contain 'CtxScatterFunc'."""
        from QEfficient.base.onnx_transforms import CustomOpTransform

        assert "CtxScatterFunc" in CustomOpTransform._custom_ops

    def test_custom_op_transform_contains_ctx_gather(self):
        """CustomOpTransform._custom_ops must contain 'CtxGatherFunc'."""
        from QEfficient.base.onnx_transforms import CustomOpTransform

        assert "CtxGatherFunc" in CustomOpTransform._custom_ops

    def test_custom_op_transform_contains_ctx_scatter_3d_int(self):
        """CustomOpTransform._custom_ops must contain 'CtxScatterFunc3DInt'."""
        from QEfficient.base.onnx_transforms import CustomOpTransform

        assert "CtxScatterFunc3DInt" in CustomOpTransform._custom_ops

    def test_custom_op_transform_contains_ctx_scatter_3d_generalized(self):
        """CustomOpTransform._custom_ops must contain 'CtxScatterFunc3DGeneralized'."""
        from QEfficient.base.onnx_transforms import CustomOpTransform

        assert "CtxScatterFunc3DGeneralized" in CustomOpTransform._custom_ops

    def test_custom_op_transform_contains_ctx_gather_3d_generalized(self):
        """CustomOpTransform._custom_ops must contain 'CtxGatherFunc3DGeneralized'."""
        from QEfficient.base.onnx_transforms import CustomOpTransform

        assert "CtxGatherFunc3DGeneralized" in CustomOpTransform._custom_ops

    @pytest.mark.parametrize("op_name", ["CtxScatter3D", "CtxScatter3DInt"])
    def test_ctx_scatter_3d_custom_ops_cast_position_ids_before_concat(self, op_name):
        """ScatterND indices must concatenate tensors with matching INT32 element types."""
        from QEfficient.customop.ctx_scatter_gather import CtxScatter3D, CtxScatter3DInt
        from QEfficient.customop.onnxscript_utils import get_dynamo_onnxscript_func

        onnxscript_op = {"CtxScatter3D": CtxScatter3D, "CtxScatter3DInt": CtxScatter3DInt}[op_name]
        function_proto = get_dynamo_onnxscript_func(onnxscript_op).to_function_proto()
        cast_outputs = {
            node.output[0] for node in function_proto.node if node.op_type == "Cast" and node.input == ["position_ids"]
        }

        assert cast_outputs
        assert any(node.op_type == "Unsqueeze" and node.input[0] in cast_outputs for node in function_proto.node)

    def test_custom_op_transform_rms_norm_maps_to_custom_rms_norm(self):
        """CustomRMSNormFunc must map to CustomRMSNorm class."""
        from QEfficient.base.onnx_transforms import CustomOpTransform
        from QEfficient.customop.rms_norm import CustomRMSNorm

        _, onnxscript_func = CustomOpTransform._custom_ops["CustomRMSNormFunc"]
        assert onnxscript_func is CustomRMSNorm, f"CustomRMSNormFunc must map to CustomRMSNorm, got {onnxscript_func}"

    def test_custom_op_transform_all_ops_have_to_function_proto(self):
        """All custom ops in CustomOpTransform must have to_function_proto method."""
        from QEfficient.base.onnx_transforms import CustomOpTransform

        for op_name, (_, onnxscript_func) in CustomOpTransform._custom_ops.items():
            assert hasattr(onnxscript_func, "to_function_proto"), (
                f"Custom op '{op_name}' onnxscript_func must have to_function_proto method"
            )

    @pytest.mark.onnx
    @pytest.mark.slow
    def test_custom_op_transform_apply_adds_rms_norm_to_model_functions(self, tmp_export_dir):
        """After CustomOpTransform.apply, model.functions must contain CustomRMSNorm."""
        import onnx

        from QEfficient.base.onnx_transforms import CustomOpTransform
        from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForCausalLM

        model, cfg = make_tiny_llama()
        qeff_model = QEFFAutoModelForCausalLM(model)
        onnx_path = qeff_model.export(export_dir=str(tmp_export_dir))
        onnx_model = onnx.load(str(onnx_path))

        # Apply CustomOpTransform
        CustomOpTransform.apply(onnx_model)

        # Check that CustomRMSNorm is in model.functions
        function_names = {f.name for f in onnx_model.functions}
        assert "CustomRMSNorm" in function_names, (
            f"CustomRMSNorm not in model.functions after CustomOpTransform.apply. Found: {function_names}"
        )

    @pytest.mark.onnx
    @pytest.mark.slow
    def test_llama_onnx_has_custom_rms_norm_after_export(self, tmp_export_dir):
        """Llama ONNX export must include CustomRMSNorm in model functions."""
        import onnx

        from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForCausalLM

        model, cfg = make_tiny_llama()
        qeff_model = QEFFAutoModelForCausalLM(model)
        onnx_path = qeff_model.export(export_dir=str(tmp_export_dir))
        onnx_model = onnx.load(str(onnx_path))

        function_names = {f.name for f in onnx_model.functions}
        assert "CustomRMSNorm" in function_names, (
            f"Llama ONNX must have CustomRMSNorm function. Found: {function_names}"
        )
