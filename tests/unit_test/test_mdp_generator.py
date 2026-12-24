# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Focused tests for MDP partition generation and validation."""

import json
from importlib import import_module
from unittest.mock import Mock

import onnx
import pytest
from onnx import TensorProto, helper

from QEfficient.compile.mdp_generator import (
    MdpStrategy,
    _find_mdp_partition_order_violations,
    _get_layer_num_from_inputs,
    _layer_partition_bounds,
    _repair_scoped_alias_partitioning,
    generate_disagg_mdp_config,
    generate_disagg_mdp_intersection_config,
    generate_disagg_mdp_partition_config,
    precheck_and_autofix_mdp_partition_order,
)

mdp_generator_module = import_module("QEfficient.compile.mdp_generator")


def _save_dependency_graph(path, nodes, output_names=("output",), functions=()):
    graph = helper.make_graph(
        nodes,
        "mdp_dependency_graph",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])],
        outputs=[helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in output_names],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("test.functions", 1)],
    )
    model.functions.extend(functions)
    onnx.save(model, path)
    return path


def _mdp(*node_lists):
    return {
        "connections": [{"devices": [0, 1], "type": "p2p"}],
        "partitions": [
            {
                "name": f"Partition{index}",
                "devices": [{"deviceId": index, "numCores": 16}],
                "nodeList": list(node_list),
                "metadata": f"preserve-{index}",
            }
            for index, node_list in enumerate(node_lists)
        ],
        "root_metadata": "preserve-root",
    }


def _bounds_to_layer_counts(bounds, total_layers):
    """Convert exclusive upper bounds to per-partition layer counts."""
    points = [0] + bounds + [total_layers]
    return [points[index + 1] - points[index] for index in range(len(points) - 1)]


@pytest.mark.cpu_only
@pytest.mark.parametrize("partitions", [1, 2, 18])
def test_context_kv_stays_in_last_target_partition(tmp_path, partitions):
    nodes = []
    previous = "input"
    for index in range(36):
        output = f"hidden{index}"
        nodes.append(helper.make_node("Identity", [previous], [output], name=f"/model/layers.{index}/hidden"))
        previous = output
    for index in range(5):
        nodes.append(
            helper.make_node(
                "Identity", [previous], [f"draft{index}"], name=f"/dflash_context_kv/layers.{index}/k_proj/MatMul"
            )
        )
    nodes.append(helper.make_node("Identity", [previous], ["output"], name="/lm_head/MatMul"))
    onnx_path = _save_dependency_graph(tmp_path / "context_kv.onnx", nodes)
    mdp = generate_disagg_mdp_partition_config(
        str(onnx_path),
        partitions,
        partitions,
        36,
        8,
        qaic_config={"target_layer_ids": [36], "dflash_context_kv": True},
    )
    owners = {name: index for index, part in enumerate(mdp["partitions"]) for name in part["nodeList"]}
    for index in range(36):
        assert owners[f"/model/layers.{index}/hidden"] == index // (36 // partitions)
    for index in range(5):
        assert owners[f"/dflash_context_kv/layers.{index}/k_proj/MatMul"] == partitions - 1
    assert owners["/lm_head/MatMul"] == partitions - 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("partitions", [1, 2, 18, 36])
@pytest.mark.parametrize("last_tap", [1, 17, 33, 35])
def test_context_kv_follows_last_required_hidden_state(tmp_path, partitions, last_tap):
    nodes = [helper.make_node("Identity", ["input"], ["shared"], name="/shared_preprocessing")]
    previous = "shared"
    for index in range(36):
        output = f"hidden{index}"
        nodes.append(helper.make_node("Identity", [previous], [output], name=f"/model/layers.{index}/hidden"))
        previous = output
    nodes.extend(
        [
            helper.make_node("Add", ["hidden1", f"hidden{last_tap}"], ["features"], name="/feature_merge"),
            helper.make_node("Identity", ["features"], ["projected"], name="/model/fc/MatMul"),
            helper.make_node("Identity", ["projected"], ["normalized"], name="/model/hidden_norm/Identity"),
        ]
    )
    for index in range(5):
        nodes.append(
            helper.make_node(
                "Add",
                ["normalized", "shared"],
                [f"draft{index}"],
                name=f"/dflash_context_kv/layers.{index}/k_proj/MatMul",
            )
        )
    nodes.append(helper.make_node("Identity", [previous], ["output"], name="/lm_head/MatMul"))
    onnx_path = _save_dependency_graph(tmp_path / "early_context_kv.onnx", nodes)
    mdp = generate_disagg_mdp_partition_config(
        str(onnx_path),
        partitions,
        partitions,
        36,
        8,
        qaic_config={"target_layer_ids": [2, last_tap + 1], "dflash_context_kv": True},
    )
    owners = {name: index for index, part in enumerate(mdp["partitions"]) for name in part["nodeList"]}
    expected = last_tap // (36 // partitions)
    for name in ("/feature_merge", "/model/fc/MatMul", "/model/hidden_norm/Identity"):
        assert owners[name] == expected
    for index in range(5):
        assert owners[f"/dflash_context_kv/layers.{index}/k_proj/MatMul"] == expected
    for index in range(36):
        assert owners[f"/model/layers.{index}/hidden"] == index // (36 // partitions)
    assert owners["/shared_preprocessing"] == 0
    assert owners["/lm_head/MatMul"] == partitions - 1
    producers = {value: node.name for node in nodes for value in node.output}
    assert all(
        owners[producers[value]] <= owners[node.name] for node in nodes for value in node.input if value in producers
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("strategy", [MdpStrategy.ONNX, MdpStrategy.INTERSECTION])
@pytest.mark.parametrize(
    "qaic_config",
    [
        None,
        {},
        {"speculative_model_type": "target"},
        {"target_layer_ids": [1]},
        {"target_layer_ids": [1], "dflash_context_kv": False},
        {"dflash_context_kv": True},
        {"target_layer_ids": [], "dflash_context_kv": True},
        {"dflash_dlm": True, "dflash_context_kv": True},
        {"target_layer_ids": [1], "dflash_context_kv": True},
    ],
)
def test_context_kv_placement_requires_opted_in_target(tmp_path, monkeypatch, strategy, qaic_config):
    nodes = [
        helper.make_node("Identity", ["input"], ["hidden0"], name="/model/layers.0/hidden"),
        helper.make_node("Identity", ["hidden0"], ["hidden1"], name="/model/layers.1/hidden"),
        helper.make_node("Identity", ["hidden0"], ["features"], name="/model/fc/MatMul"),
        helper.make_node("Identity", ["features"], ["draft"], name="/dflash_context_kv/k_proj/MatMul"),
        helper.make_node("Identity", ["hidden1"], ["output"], name="/lm_head/MatMul"),
    ]
    onnx_path = _save_dependency_graph(tmp_path / "gated_context_kv.onnx", nodes)
    dump_path = tmp_path / "compiler_dump.json"
    enabled = bool(qaic_config and qaic_config.get("target_layer_ids") and qaic_config.get("dflash_context_kv"))
    first, last = [nodes[0].name], [nodes[1].name]
    (first if enabled else last).extend(node.name for node in nodes[2:4])
    last.append(nodes[-1].name)
    # Keep compiler ownership aligned to isolate the gate from alias repair.
    dump_path.write_text(json.dumps({"partitions": [{"nodeList": first}, {"nodeList": last}]}))
    branch_walk = Mock(wraps=mdp_generator_module._get_context_kv_branch)
    monkeypatch.setattr(mdp_generator_module, "_get_context_kv_branch", branch_walk)
    _, mdp = generate_disagg_mdp_config(
        onnx_path,
        tmp_path,
        2,
        2,
        strategy,
        str(dump_path),
        8,
        2,
        qaic_config=qaic_config,
    )
    assert branch_walk.call_count == int(enabled)
    assert [part["nodeList"] for part in mdp["partitions"]] == [first, last]


@pytest.mark.cpu_only
def test_intersection_relocates_top_level_node_to_compiler_partition(tmp_path):
    onnx_path = _save_dependency_graph(
        tmp_path / "scoped_alias.onnx",
        [
            helper.make_node("Identity", ["input"], ["hidden0"], name="/language_model/layers.0/hidden"),
            helper.make_node("Identity", ["input"], ["scoped_hidden"], name="/language_model/Gather_5"),
            helper.make_node("Identity", ["input"], ["hidden1"], name="/language_model/layers.1/hidden"),
            helper.make_node("Identity", ["input"], ["output"], name="/Gather_5"),
        ],
    )
    compiler_dump_path = tmp_path / "compiler_dump.json"
    compiler_dump_path.write_text(
        json.dumps(
            {
                "partitions": [
                    {"nodeList": ["/language_model/layers.0/hidden", "/Gather_5"]},
                    {"nodeList": ["/language_model/layers.1/hidden"]},
                ]
            }
        )
    )

    mdp_json = generate_disagg_mdp_intersection_config(
        onnx_path=str(onnx_path),
        compiler_dump_path=str(compiler_dump_path),
        num_devices=2,
        num_partitions=2,
        num_layers=2,
    )
    selected = {name for partition in mdp_json["partitions"] for name in partition["nodeList"]}
    assert precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json, protected_nodes=selected) == 0
    assert mdp_json["partitions"][0]["nodeList"] == ["/language_model/layers.0/hidden", "/Gather_5"]
    assert mdp_json["partitions"][1]["nodeList"] == ["/language_model/layers.1/hidden"]


@pytest.mark.cpu_only
def test_intersection_repair_restores_onnx_dependency_order(tmp_path, monkeypatch):
    """Compiler-guided relocations retain ONNX dependency order within each partition."""
    onnx_path = _save_dependency_graph(
        tmp_path / "dependency_order.onnx",
        [
            helper.make_node("Identity", ["input"], ["middle"], name="/Producer"),
            helper.make_node("Identity", ["middle"], ["output"], name="/Consumer"),
        ],
    )
    model = onnx.load(onnx_path)
    model.graph.input.append(helper.make_tensor_value_info("past_idx_state.4", TensorProto.FLOAT, [1]))
    model.graph.node.append(
        helper.make_node(
            "Identity",
            ["past_idx_state.4"],
            ["past_idx_state.4_RetainedState"],
            name="/model/layers.4/retained_state",
        )
    )
    model.graph.output.append(helper.make_tensor_value_info("past_idx_state.4_RetainedState", TensorProto.FLOAT, [1]))
    onnx.save(model, onnx_path)
    qeff_mdp = _mdp(
        ["/Producer"],
        ["/Consumer", "/model/layers.4/retained_state", "past_idx_state.4", "past_idx_state.4_RetainedState"],
    )
    monkeypatch.setattr(mdp_generator_module, "generate_disagg_mdp_partition_config", lambda **kwargs: qeff_mdp)

    compiler_dump_path = tmp_path / "compiler_dump.json"
    compiler_dump_path.write_text(
        json.dumps(
            {
                "partitions": [
                    {"nodeList": ["/Consumer", "/Producer"]},
                    {"nodeList": ["/model/layers.4/retained_state"]},
                ]
            }
        )
    )

    mdp_json = generate_disagg_mdp_intersection_config(
        onnx_path=str(onnx_path),
        compiler_dump_path=str(compiler_dump_path),
        num_devices=2,
        num_partitions=2,
        num_layers=2,
    )

    assert mdp_json["partitions"][0]["nodeList"] == ["/Producer", "/Consumer"]
    assert "past_idx_state.4_RetainedState" in mdp_json["partitions"][1]["nodeList"]
    assert "past_idx_state.4" in mdp_json["partitions"][1]["nodeList"]
    selected_nodes = {name for partition in mdp_json["partitions"] for name in partition["nodeList"]}
    assert precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json, protected_nodes=selected_nodes) == 0
    assert _find_mdp_partition_order_violations(str(onnx_path), mdp_json) == []


@pytest.mark.cpu_only
def test_intersection_preserves_scoped_and_unscoped_nodes_selected_by_compiler(tmp_path):
    onnx_path = _save_dependency_graph(
        tmp_path / "dual_scoped_alias.onnx",
        [
            helper.make_node("Identity", ["input"], ["hidden0"], name="/language_model/layers.0/hidden"),
            helper.make_node("Identity", ["input"], ["scoped_hidden"], name="/language_model/Gather_10"),
            helper.make_node("Identity", ["input"], ["hidden1"], name="/language_model/layers.1/hidden"),
            helper.make_node("Identity", ["input"], ["output"], name="/Gather_10"),
        ],
    )
    compiler_dump_path = tmp_path / "compiler_dump.json"
    compiler_dump_path.write_text(
        json.dumps(
            {
                "partitions": [
                    {"nodeList": ["/language_model/layers.0/hidden", "/language_model/Gather_10"]},
                    {"nodeList": ["/language_model/layers.1/hidden", "/Gather_10"]},
                ]
            }
        )
    )

    _, mdp_json = generate_disagg_mdp_config(
        onnx_path=onnx_path,
        compile_dir=tmp_path,
        mdp_ts_num_devices=2,
        mdp_num_partitions=2,
        mdp_strategy=MdpStrategy.INTERSECTION,
        mdp_compiler_dump_path=str(compiler_dump_path),
        num_cores=16,
        num_layers=2,
    )

    assert mdp_json["partitions"][0]["nodeList"] == [
        "/language_model/layers.0/hidden",
        "/language_model/Gather_10",
    ]
    assert mdp_json["partitions"][1]["nodeList"] == ["/language_model/layers.1/hidden", "/Gather_10"]


@pytest.mark.cpu_only
def test_precheck_preserves_model_scoped_decoder_layer_callsite(tmp_path):
    decoder_callsite = "/model/layers.0/QEffGptOssDecoderLayer"
    producer = "/model/embed_tokens/Gather"
    onnx_path = _save_dependency_graph(
        tmp_path / "model_scoped_decoder.onnx",
        [
            helper.make_node("Identity", ["input"], ["hidden"], name=producer),
            helper.make_node("Identity", ["hidden"], ["output"], name=decoder_callsite),
        ],
    )
    mdp_json = _mdp([decoder_callsite], [producer])

    precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json)

    assert decoder_callsite in mdp_json["partitions"][0]["nodeList"]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("protected_nodes", "expected_removed", "expected_node_lists"),
    [
        (set(), 1, [[], ["/Producer"]]),
        ({"/Consumer"}, 1, [["/Consumer"], []]),
        ({"/Producer"}, 1, [[], ["/Producer"]]),
        ({"/Consumer", "/Producer"}, 0, [["/Consumer"], ["/Producer"]]),
    ],
)
def test_precheck_respects_protected_nodes(tmp_path, protected_nodes, expected_removed, expected_node_lists):
    onnx_path = _save_dependency_graph(
        tmp_path / "ordering_violation.onnx",
        [
            helper.make_node("Identity", ["input"], ["middle"], name="/Producer"),
            helper.make_node("Identity", ["middle"], ["output"], name="/Consumer"),
        ],
    )
    mdp_json = _mdp(["/Consumer"], ["/Producer"])

    removed = precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json, protected_nodes=protected_nodes)

    assert removed == expected_removed
    assert [partition["nodeList"] for partition in mdp_json["partitions"]] == expected_node_lists


@pytest.mark.cpu_only
def test_onnx_strategy_retains_legacy_alias_cleanup(tmp_path):
    onnx_path = _save_dependency_graph(
        tmp_path / "onnx_strategy_alias.onnx",
        [
            helper.make_node("Identity", ["input"], ["scoped_output"], name="/language_model/Gather_10"),
            helper.make_node("Identity", ["input"], ["output"], name="/Gather_10"),
        ],
    )

    _, mdp_json = generate_disagg_mdp_config(
        onnx_path=onnx_path,
        compile_dir=tmp_path,
        mdp_ts_num_devices=2,
        mdp_num_partitions=2,
        mdp_strategy=MdpStrategy.ONNX,
        mdp_compiler_dump_path=None,
        num_cores=16,
        num_layers=2,
    )

    assert mdp_json["partitions"][0]["nodeList"] == ["/language_model/Gather_10"]
    assert mdp_json["partitions"][1]["nodeList"] == []


@pytest.mark.cpu_only
def test_intersection_skips_relocation_that_would_follow_consumer(tmp_path):
    consumer = "/language_model/Gather_11"
    onnx_path = _save_dependency_graph(
        tmp_path / "relocation_dependency.onnx",
        [
            helper.make_node("Identity", ["input"], ["hidden0"], name="/language_model/layers.0/hidden"),
            helper.make_node("Identity", ["input"], ["scoped_alias"], name="/language_model/Gather_9"),
            helper.make_node("Identity", ["input"], ["producer_output"], name="/Gather_9"),
            helper.make_node("Identity", ["producer_output"], ["consumer_output"], name=consumer),
            helper.make_node("Identity", ["input"], ["hidden1"], name="/language_model/layers.1/hidden"),
        ],
        output_names=("consumer_output",),
    )
    compiler_dump_path = tmp_path / "compiler_dump.json"
    compiler_dump_path.write_text(
        json.dumps(
            {
                "partitions": [
                    {"nodeList": ["/language_model/layers.0/hidden", consumer]},
                    {"nodeList": ["/Gather_9", "/language_model/layers.1/hidden"]},
                ]
            }
        )
    )

    mdp_json = generate_disagg_mdp_intersection_config(
        onnx_path=str(onnx_path),
        compiler_dump_path=str(compiler_dump_path),
        num_devices=2,
        num_partitions=2,
        num_layers=2,
    )
    selected = {name for partition in mdp_json["partitions"] for name in partition["nodeList"]}
    assert precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json, protected_nodes=selected) == 0
    assert "/Gather_9" in mdp_json["partitions"][0]["nodeList"]


@pytest.mark.cpu_only
@pytest.mark.mdp
class TestMdpLayerPartitionBounds:
    """Balanced layer allocation used by the ONNX MDP strategy."""

    def test_deepseek_v4_retained_states_are_assigned_by_layer(self, tmp_path):
        cache_names = [
            "past_compressor_gate_buffer.0",
            "past_sliding_window_kv.0",
            "past_compressor_gate_buffer.5",
            "past_sliding_window_kv.5",
            "past_idx_state.4",
        ]
        nodes = []
        for layer_num in range(6):
            nodes.append(
                helper.make_node(
                    "Identity",
                    ["input"],
                    [f"hidden_{layer_num}"],
                    name=f"/model/layers.{layer_num}/Identity",
                )
            )
            for cache_name in cache_names:
                cache_layer = int(cache_name.rsplit(".", 1)[1])
                if cache_layer == layer_num:
                    nodes.append(
                        helper.make_node(
                            "Identity",
                            [cache_name],
                            [f"{cache_name}_RetainedState"],
                            name=f"/model/layers.{layer_num}/{cache_name.rsplit('.', 1)[0]}",
                        )
                    )

        graph = helper.make_graph(
            nodes,
            "deepseek_v4_mdp_graph",
            inputs=[helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in ["input", *cache_names]],
            outputs=[
                helper.make_tensor_value_info(name, TensorProto.FLOAT, [1])
                for name in ["hidden_5", *(f"{cache_name}_RetainedState" for cache_name in cache_names)]
            ],
        )
        onnx_path = tmp_path / "deepseek_v4_mdp.onnx"
        onnx.save(helper.make_model(graph), onnx_path)

        mdp_json = generate_disagg_mdp_partition_config(
            onnx_path=str(onnx_path),
            num_devices=2,
            num_partitions=2,
            num_layers=6,
        )

        assert all(name in mdp_json["partitions"][0]["nodeList"] for name in cache_names[:2])
        assert all(name in mdp_json["partitions"][1]["nodeList"] for name in cache_names[2:])
        for cache_name in cache_names:
            cache_layer = int(cache_name.rsplit(".", 1)[1])
            partition = mdp_json["partitions"][0 if cache_layer == 0 else 1]["nodeList"]
            producer_name = f"/model/layers.{cache_layer}/{cache_name.rsplit('.', 1)[0]}"
            assert producer_name in partition
            assert f"{cache_name}_RetainedState" in partition

    def test_generic_decoder_callsite_uses_model_layer_input(self):
        assert (
            _get_layer_num_from_inputs(
                ["embedding", "model.layers.3.input_layernorm.weight", "model.layers.3.self_attn.q_proj.weight"]
            )
            == 3
        )

    def test_8_layers_3_partitions_counts(self):
        assert _bounds_to_layer_counts(_layer_partition_bounds(8, 3), 8) == [3, 3, 2]

    def test_10_layers_4_partitions_counts(self):
        assert _bounds_to_layer_counts(_layer_partition_bounds(10, 4), 10) == [2, 3, 3, 2]

    @pytest.mark.parametrize(("num_layers", "num_partitions"), [(8, 3), (10, 4)])
    def test_layer_counts_are_balanced(self, num_layers, num_partitions):
        counts = _bounds_to_layer_counts(_layer_partition_bounds(num_layers, num_partitions), num_layers)
        assert max(counts) - min(counts) <= 1

    def test_remainder_is_distributed_to_middle_partitions_when_possible(self):
        assert _bounds_to_layer_counts(_layer_partition_bounds(10, 4), 10) == [2, 3, 3, 2]

    def test_even_layer_count_distribution(self):
        assert _bounds_to_layer_counts(_layer_partition_bounds(12, 4), 12) == [3, 3, 3, 3]

    def test_two_partition_remainder_goes_to_first_partition(self):
        assert _bounds_to_layer_counts(_layer_partition_bounds(5, 2), 5) == [3, 2]

    @pytest.mark.parametrize(("num_layers", "num_partitions"), [(8, 3), (10, 4), (12, 4), (5, 2)])
    def test_bounds_length_is_partition_count_minus_one(self, num_layers, num_partitions):
        assert len(_layer_partition_bounds(num_layers, num_partitions)) == num_partitions - 1

    @pytest.mark.parametrize(("num_layers", "num_partitions"), [(8, 3), (10, 4), (12, 4), (5, 2), (9, 4)])
    def test_layer_counts_preserve_total(self, num_layers, num_partitions):
        counts = _bounds_to_layer_counts(_layer_partition_bounds(num_layers, num_partitions), num_layers)
        assert sum(counts) == num_layers


@pytest.mark.cpu_only
def test_precheck_removes_gather_before_argmax_partition_violation(tmp_path):
    """Reproduce the compiler error for a Gather partitioned before its ArgMax producer."""
    onnx_path = tmp_path / "argmax_gather.onnx"
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "ArgMax",
                    inputs=["input"],
                    outputs=["argmax_indices"],
                    axis=1,
                    keepdims=0,
                    name="/ArgMax",
                ),
                helper.make_node(
                    "Gather",
                    inputs=["input", "argmax_indices"],
                    outputs=["output"],
                    axis=1,
                    name="/Gather_16",
                ),
            ],
            name="argmax_gather_graph",
            inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])],
            outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)

    # Mirrors the failing 4-partition assignment: consumer in Partition1,
    # producer in Partition3.
    mdp_json = {
        "partitions": [
            {"name": "Partition0", "nodeList": []},
            {"name": "Partition1", "nodeList": ["/Gather_16"]},
            {"name": "Partition2", "nodeList": []},
            {"name": "Partition3", "nodeList": ["/ArgMax"]},
        ]
    }

    assert _find_mdp_partition_order_violations(str(onnx_path), mdp_json) == [("/Gather_16", "/ArgMax")]

    removed = precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json)

    assert removed == 1
    assert mdp_json["partitions"][1]["nodeList"] == []
    assert mdp_json["partitions"][3]["nodeList"] == ["/ArgMax"]
    assert _find_mdp_partition_order_violations(str(onnx_path), mdp_json) == []


@pytest.mark.cpu_only
def test_intersection_precheck_does_not_reorder_protected_nodes(tmp_path):
    """The ordering pre-check does not topologically reorder protected names."""
    onnx_path = _save_dependency_graph(
        tmp_path / "stable_sort.onnx",
        [
            helper.make_node("Identity", ["input"], ["middle"], name="/Producer"),
            helper.make_node("Identity", ["middle"], ["output"], name="/Consumer"),
            helper.make_node("Identity", ["input"], ["independent"], name="/Independent"),
        ],
        output_names=("output", "independent"),
    )
    mdp_json = _mdp(["/Consumer", "/Independent", "/Producer"])
    assert _find_mdp_partition_order_violations(str(onnx_path), mdp_json) == [("/Consumer", "/Producer")]

    changed = precheck_and_autofix_mdp_partition_order(
        str(onnx_path), mdp_json, protected_nodes={"/Consumer", "/Independent", "/Producer"}
    )

    assert changed == 0
    assert [partition["nodeList"] for partition in mdp_json["partitions"]] == [
        ["/Consumer", "/Independent", "/Producer"]
    ]


@pytest.mark.cpu_only
def test_intersection_precheck_leaves_protected_cross_partition_violation(tmp_path):
    """Protected nodes are not moved or removed by the ordering pre-check."""
    onnx_path = _save_dependency_graph(
        tmp_path / "cross_partition.onnx",
        [
            helper.make_node("Identity", ["input"], ["middle"], name="/Producer"),
            helper.make_node("Identity", ["middle"], ["consumer_output"], name="/Consumer"),
            helper.make_node("Identity", ["input"], ["independent0"], name="/Independent0"),
            helper.make_node("Identity", ["input"], ["output"], name="/Independent1"),
        ],
        output_names=("consumer_output", "independent0", "output"),
    )
    mdp_json = _mdp(["/Consumer", "/Independent0"], ["/Producer", "/Independent1"])
    original = [dict(partition, nodeList=list(partition["nodeList"])) for partition in mdp_json["partitions"]]
    selected = {name for partition in mdp_json["partitions"] for name in partition["nodeList"]}

    assert _find_mdp_partition_order_violations(str(onnx_path), mdp_json) == [("/Consumer", "/Producer")]

    changed = precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json, protected_nodes=selected)

    assert changed == 0
    assert mdp_json["partitions"] == original
    assert mdp_json["root_metadata"] == "preserve-root"


@pytest.mark.cpu_only
def test_order_precheck_does_not_trace_through_omitted_nodes(tmp_path):
    """The legacy pre-check only checks direct edges whose endpoints are in the MDP."""
    onnx_path = _save_dependency_graph(
        tmp_path / "omitted_path.onnx",
        [
            helper.make_node("Identity", ["input"], ["value0"], name="/SelectedA"),
            helper.make_node("Identity", ["value0"], ["value1"], name="/Omitted0"),
            helper.make_node("Identity", ["value1"], ["value2"], name="/SelectedB"),
            helper.make_node("Identity", ["value2"], ["value3"], name="/Omitted1"),
            helper.make_node("Identity", ["value3"], ["output"], name="/SelectedC"),
        ],
    )
    mdp_json = _mdp(["/SelectedC", "/SelectedA"], ["/SelectedB"])
    selected = {"/SelectedA", "/SelectedB", "/SelectedC"}
    original_node_lists = [list(partition["nodeList"]) for partition in mdp_json["partitions"]]

    # Every dependency in this chain has an omitted endpoint, so the current
    # main-graph pre-check finds no selected-to-selected direct edge.
    assert _find_mdp_partition_order_violations(str(onnx_path), mdp_json) == []
    assert precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json, protected_nodes=selected) == 0

    assert [partition["nodeList"] for partition in mdp_json["partitions"]] == original_node_lists
    assert {name for partition in mdp_json["partitions"] for name in partition["nodeList"]} == selected


@pytest.mark.cpu_only
def test_order_precheck_does_not_validate_local_function_body_dependencies(tmp_path):
    """The pre-check indexes top-level nodes, not inlined function-body names."""
    local_function = helper.make_function(
        "test.functions",
        "Wrapped",
        inputs=["function_input"],
        outputs=["function_output"],
        nodes=[
            helper.make_node("Identity", ["function_input"], ["middle"], name="body_producer"),
            helper.make_node("Identity", ["middle"], ["function_output"], name="body_consumer"),
        ],
        opset_imports=[helper.make_opsetid("", 17)],
    )
    onnx_path = _save_dependency_graph(
        tmp_path / "local_function.onnx",
        [
            helper.make_node("Identity", ["input"], ["call_input"], name="/Before"),
            helper.make_node("Wrapped", ["call_input"], ["call_output"], domain="test.functions", name="/Call"),
            helper.make_node("Identity", ["call_output"], ["output"], name="/After"),
        ],
        functions=(local_function,),
    )
    selected = {"/Before", "/Call/body_producer", "/Call/body_consumer", "/After"}
    mdp_json = _mdp(["/After", "/Call/body_consumer"], ["/Call/body_producer", "/Before"])
    original_node_lists = [list(partition["nodeList"]) for partition in mdp_json["partitions"]]

    assert _find_mdp_partition_order_violations(str(onnx_path), mdp_json) == []
    assert precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json, protected_nodes=selected) == 0

    assert [partition["nodeList"] for partition in mdp_json["partitions"]] == original_node_lists


@pytest.mark.cpu_only
def test_order_precheck_does_not_validate_general_graph_cycles(tmp_path):
    """Cycle detection is outside this main-graph ordering pre-check's scope."""
    onnx_path = _save_dependency_graph(
        tmp_path / "cycle.onnx",
        [
            helper.make_node("Identity", ["value_b"], ["value_a"], name="/CycleA"),
            helper.make_node("Identity", ["value_a"], ["value_b"], name="/CycleB"),
        ],
        output_names=("value_a",),
    )
    mdp_json = _mdp(["/CycleA"], ["/CycleB"])
    original_node_lists = [list(partition["nodeList"]) for partition in mdp_json["partitions"]]

    # The scan observes CycleA -> CycleB from ONNX list order, but cannot infer
    # the reverse edge because CycleB's output has not been seen when CycleA is
    # visited. General ONNX cycle validation is not performed here.
    assert _find_mdp_partition_order_violations(str(onnx_path), mdp_json) == []
    assert (
        precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json, protected_nodes={"/CycleA", "/CycleB"}) == 0
    )

    assert [partition["nodeList"] for partition in mdp_json["partitions"]] == original_node_lists


@pytest.mark.cpu_only
def test_order_precheck_does_not_validate_assignment_completeness_or_uniqueness(tmp_path):
    """The pre-check handles order violations, not selected-name assignment integrity."""
    onnx_path = _save_dependency_graph(
        tmp_path / "assignment_validation.onnx",
        [helper.make_node("Identity", ["input"], ["output"], name="/Selected")],
    )
    duplicate_mdp = _mdp(["/Selected"], ["/Selected"])
    duplicate_original = [list(partition["nodeList"]) for partition in duplicate_mdp["partitions"]]

    assert precheck_and_autofix_mdp_partition_order(str(onnx_path), duplicate_mdp, protected_nodes={"/Selected"}) == 0

    assert [partition["nodeList"] for partition in duplicate_mdp["partitions"]] == duplicate_original

    missing_mdp = _mdp(["/Selected"], [])
    missing_original = [list(partition["nodeList"]) for partition in missing_mdp["partitions"]]
    assert (
        precheck_and_autofix_mdp_partition_order(str(onnx_path), missing_mdp, protected_nodes={"/Selected", "/Missing"})
        == 0
    )

    assert [partition["nodeList"] for partition in missing_mdp["partitions"]] == missing_original


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "protected_nodes, expected_removed, expected_node_lists",
    [
        (None, 1, [["/language_model/Gather_5"], []]),
        (set(), 1, [["/language_model/Gather_5"], []]),
        ({"/language_model/Gather_5"}, 1, [["/language_model/Gather_5"], []]),
        ({"/Gather_5"}, 0, [["/language_model/Gather_5"], ["/Gather_5"]]),
        (
            {"/language_model/Gather_5", "/Gather_5"},
            0,
            [["/language_model/Gather_5"], ["/Gather_5"]],
        ),
    ],
    ids=("legacy-none", "empty-set", "scoped-protected", "unscoped-protected", "both-protected"),
)
def test_precheck_alias_cleanup_respects_exact_protected_name(
    tmp_path, protected_nodes, expected_removed, expected_node_lists
):
    """The legacy cleanup targets the unscoped name unless that exact name is protected."""
    onnx_path = _save_dependency_graph(
        tmp_path / "distinct_names.onnx",
        [
            helper.make_node("Identity", ["input"], ["scoped_output"], name="/language_model/Gather_5"),
            helper.make_node("Identity", ["input"], ["output"], name="/Gather_5"),
        ],
    )
    mdp_json = _mdp(["/language_model/Gather_5"], ["/Gather_5"])

    removed = precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json, protected_nodes=protected_nodes)

    assert removed == expected_removed
    assert [partition["nodeList"] for partition in mdp_json["partitions"]] == expected_node_lists


@pytest.mark.cpu_only
def test_precheck_preserves_same_suffix_nodes_with_distinct_computations(tmp_path):
    nodes = [
        helper.make_node("Reshape", ["data", "shape_a"], ["scoped_reshape"], name="/language_model/Reshape_4"),
        helper.make_node("Reshape", ["data", "shape_b"], ["top_reshape"], name="/Reshape_4"),
        helper.make_node("Gather", ["data", "indices"], ["scoped_gather"], axis=0, name="/language_model/Gather_9"),
        helper.make_node("Gather", ["data", "indices"], ["top_gather"], axis=1, name="/Gather_9"),
    ]
    graph = helper.make_graph(
        nodes,
        "distinct_same_suffix_computations",
        inputs=[
            helper.make_tensor_value_info("data", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("shape_a", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("shape_b", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("indices", TensorProto.INT64, [1]),
        ],
        outputs=[
            helper.make_tensor_value_info(name, TensorProto.FLOAT, [None, None])
            for name in ("scoped_reshape", "top_reshape", "scoped_gather", "top_gather")
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx_path = tmp_path / "distinct_same_suffix_computations.onnx"
    onnx.save(model, onnx_path)
    mdp_json = _mdp(["/language_model/Reshape_4", "/language_model/Gather_9"], ["/Reshape_4", "/Gather_9"])

    removed = precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json)

    assert removed == 0
    assert mdp_json["partitions"][0]["nodeList"] == ["/language_model/Reshape_4", "/language_model/Gather_9"]
    assert mdp_json["partitions"][1]["nodeList"] == ["/Reshape_4", "/Gather_9"]


@pytest.mark.cpu_only
def test_compiler_repair_uses_exact_top_level_name_not_scoped_peer(tmp_path):
    """Only the unscoped top-level name is relocated; its scoped peer is distinct."""
    onnx_path = _save_dependency_graph(
        tmp_path / "distinct_compiler_names.onnx",
        [
            helper.make_node("Identity", ["input"], ["scoped_output"], name="/language_model/Gather_5"),
            helper.make_node("Identity", ["input"], ["output"], name="/Gather_5"),
        ],
        output_names=("scoped_output", "output"),
    )
    mdp_json = _mdp(["/language_model/Gather_5"], ["/Gather_5"])
    compiler_dump = {
        "partitions": [
            {"nodeList": ["/Gather_5"]},
            {"nodeList": ["/language_model/Gather_5"]},
        ]
    }

    repaired = _repair_scoped_alias_partitioning(
        onnx_path=str(onnx_path),
        mdp_json=mdp_json,
        compiler_dump=compiler_dump,
    )

    assert repaired == 1
    assert [partition["nodeList"] for partition in mdp_json["partitions"]] == [
        ["/Gather_5", "/language_model/Gather_5"],
        [],
    ]


@pytest.mark.cpu_only
def test_intersection_generator_equalizes_compiler_dump_and_relocates_root_node(tmp_path, monkeypatch):
    """A 2-part compiler dump can guide placement in a 7-part MDP."""
    callsite = "/language_model/layers.3/QEffQwen3_5FullAttentionDecoderLayer"
    onnx_path = _save_dependency_graph(
        tmp_path / "compiler_partition_repair.onnx",
        [
            helper.make_node("Identity", ["input"], ["gather_output"], name="/Gather_5"),
            helper.make_node("Identity", ["gather_output"], ["output"], name=callsite),
        ],
    )
    qeff_mdp = _mdp([callsite], [], [], [], [], [], ["/Gather_5"])
    qeff_mdp["connections"] = [{"devices": list(range(7)), "type": "p2p"}]
    monkeypatch.setattr(mdp_generator_module, "generate_disagg_mdp_partition_config", lambda **kwargs: qeff_mdp)

    compiler_dump_path = tmp_path / "tmp_mdp_compiler_dump_3d_3p.json"
    compiler_dump_path.write_text(
        json.dumps(
            {
                "connections": [{"devices": [8, 9], "type": "compiler-dump"}],
                "partitions": [
                    {
                        "name": "CompilerPartition0",
                        "nodeList": ["/Gather_5", "/Other0", "/Other1", "/Other2", callsite, "/Other3", "/Other4"],
                    },
                    {"name": "CompilerPartition1", "nodeList": [f"/Other{index}" for index in range(5, 12)]},
                ],
            }
        )
    )

    mdp_json = generate_disagg_mdp_intersection_config(
        onnx_path=str(onnx_path),
        compiler_dump_path=str(compiler_dump_path),
        num_devices=7,
        num_partitions=7,
        num_layers=7,
    )

    assert mdp_json["partitions"][0]["nodeList"] == ["/Gather_5", callsite]
    assert all(not partition["nodeList"] for partition in mdp_json["partitions"][1:])
    selected_nodes = [name for partition in mdp_json["partitions"] for name in partition["nodeList"]]
    assert sorted(selected_nodes) == sorted(["/Gather_5", callsite])
    assert selected_nodes.count("/Gather_5") == 1
    assert selected_nodes.count(callsite) == 1
    assert [partition["name"] for partition in mdp_json["partitions"]] == [
        partition["name"] for partition in qeff_mdp["partitions"]
    ]
    assert [partition["devices"] for partition in mdp_json["partitions"]] == [
        partition["devices"] for partition in qeff_mdp["partitions"]
    ]
    assert mdp_json["connections"] == qeff_mdp["connections"]

    equalized_dump_path = tmp_path / "tmp_compiler_pp_updated.json"
    assert equalized_dump_path.exists()
    equalized_dump = json.loads(equalized_dump_path.read_text())
    assert [len(partition["nodeList"]) for partition in equalized_dump["partitions"]] == [2] * 7
    assert [partition["nodeList"] for partition in equalized_dump["partitions"]] == [
        ["/Gather_5", "/Other0"],
        ["/Other1", "/Other2"],
        [callsite, "/Other3"],
        ["/Other4", "/Other5"],
        ["/Other6", "/Other7"],
        ["/Other8", "/Other9"],
        ["/Other10", "/Other11"],
    ]
    assert [partition["devices"] for partition in equalized_dump["partitions"]] == [
        partition["devices"] for partition in qeff_mdp["partitions"]
    ]
    assert equalized_dump["connections"] == qeff_mdp["connections"]
    assert not (tmp_path / "tmp_updated_compiler_dump.json").exists()


@pytest.mark.cpu_only
@pytest.mark.parametrize("blocked_dependency", ["producer", "consumer"])
def test_intersection_repair_skips_moves_crossing_transitive_dependencies(tmp_path, blocked_dependency):
    """The repair guard traces through omitted main-graph nodes in both directions."""
    callsite = "/language_model/layers.3/QEffQwen3_5FullAttentionDecoderLayer"
    onnx_path = _save_dependency_graph(
        tmp_path / f"blocked_{blocked_dependency}.onnx",
        [
            helper.make_node("Identity", ["input"], ["producer_value"], name="/Producer"),
            helper.make_node("Identity", ["producer_value"], ["gather_input"], name="/OmittedProducer"),
            helper.make_node("Identity", ["gather_input"], ["gather_value"], name="/Gather_5"),
            helper.make_node("Identity", ["gather_value"], ["consumer_input"], name="/OmittedConsumer"),
            helper.make_node("Identity", ["consumer_input"], ["output"], name=callsite),
        ],
    )

    if blocked_dependency == "producer":
        mdp_json = _mdp([callsite], ["/Producer"], ["/Gather_5"])
        compiler_node_lists = [["/Gather_5", callsite], ["/Producer", "/Other"]]
    else:
        mdp_json = _mdp([callsite], [], ["/Gather_5"])
        compiler_node_lists = [[callsite, "/Other0"], ["/Gather_5", "/Other1"]]

    compiler_dump = {"partitions": [{"nodeList": nodes} for nodes in compiler_node_lists]}
    original_node_lists = [list(partition["nodeList"]) for partition in mdp_json["partitions"]]

    repaired = _repair_scoped_alias_partitioning(
        onnx_path=str(onnx_path),
        mdp_json=mdp_json,
        compiler_dump=compiler_dump,
        compiler_dump_path=str(tmp_path / "compiler_dump.json"),
    )

    assert repaired == 0
    assert [partition["nodeList"] for partition in mdp_json["partitions"]] == original_node_lists


@pytest.mark.cpu_only
def test_mdp_partition_assigns_generic_producer_to_first_consumer_layer(tmp_path):
    decoder_layer_0 = "/model/layers.0/QEffGptOssDecoderLayer"
    decoder_layer_1 = "/model/layers.1/QEffGptOssDecoderLayer"
    producer = "Identity_100"
    onnx_path = _save_dependency_graph(
        tmp_path / "generic_layer_producer.onnx",
        [
            helper.make_node("Identity", ["input"], ["later_output"], name=decoder_layer_1),
            helper.make_node("Identity", ["input"], ["layer0_input"], name=producer),
            helper.make_node("Identity", ["layer0_input"], ["output"], name=decoder_layer_0),
        ],
    )

    mdp_json = generate_disagg_mdp_partition_config(str(onnx_path), 2, 2, 2, 4)

    assert mdp_json["partitions"][0]["nodeList"] == [producer, decoder_layer_0]
    assert mdp_json["partitions"][1]["nodeList"] == [decoder_layer_1]
    assert precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json) == 0


@pytest.mark.cpu_only
def test_mdp_partition_keeps_external_gathers_in_first_partition(tmp_path):
    full_attention_gather = "/language_model/Gather"
    sliding_attention_gather = "/language_model/Gather_2"
    decoder_layer_0 = "/language_model/layers.0/QEffGemma4TextDecoderLayer"
    decoder_layer_1 = "/language_model/layers.1/QEffGemma4TextDecoderLayer"
    onnx_path = tmp_path / "external_gathers.onnx"
    graph = helper.make_graph(
        [
            helper.make_node(
                "Gather", ["full_cache", "position_ids"], ["full_rotary"], axis=0, name=full_attention_gather
            ),
            helper.make_node(
                "Gather", ["sliding_cache", "position_ids"], ["sliding_rotary"], axis=0, name=sliding_attention_gather
            ),
            helper.make_node("Identity", ["sliding_rotary"], ["hidden"], name=decoder_layer_0),
            helper.make_node("Add", ["hidden", "full_rotary"], ["output"], name=decoder_layer_1),
        ],
        "gemma4_external_gathers",
        inputs=[
            helper.make_tensor_value_info("full_cache", TensorProto.FLOAT, [4, 4]),
            helper.make_tensor_value_info("sliding_cache", TensorProto.FLOAT, [4, 4]),
            helper.make_tensor_value_info("position_ids", TensorProto.INT64, [1]),
        ],
        outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)

    mdp_json = generate_disagg_mdp_partition_config(str(onnx_path), 2, 2, 2, 4)

    assert full_attention_gather in mdp_json["partitions"][0]["nodeList"]
    assert sliding_attention_gather in mdp_json["partitions"][0]["nodeList"]
    assert precheck_and_autofix_mdp_partition_order(str(onnx_path), mdp_json) == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("model_prefix", "expert_prefix", "layers_per_partition"),
    [
        ("model", "mlp.experts.moe_weights", (2, 2)),
        ("model", "mlp.moe_weights", (2, 2)),
        ("model", "mlp.moe_weights", (4,)),
        ("model.language_model", "mlp.moe_weights", (2, 2, 1)),
        ("language_model.model", "mlp.moe_weights", (4,) * 23),
    ],
    ids=["legacy", "prepared", "single-stage", "nested-uneven-stages", "nested-full-model"],
)
def test_mdp_partition_assigns_expert_inputs_to_owning_stage(
    tmp_path, model_prefix, expert_prefix, layers_per_partition
):
    inputs = [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])]
    nodes = []
    expected_weights = []
    hidden = "input"
    layer_num = 0
    for partition_idx, layer_count in enumerate(layers_per_partition):
        for _ in range(layer_count):
            for projection in ("gate", "up", "down"):
                weight_name = f"{model_prefix}.layers.{layer_num}.{expert_prefix}.{projection}"
                inputs.append(helper.make_tensor_value_info(weight_name, TensorProto.FLOAT, [1]))
                output = f"hidden_{layer_num}_{projection}"
                nodes.append(
                    helper.make_node(
                        "Add", [hidden, weight_name], [output], name=f"/model/layers.{layer_num}/{projection}"
                    )
                )
                expected_weights.append((weight_name, partition_idx))
                hidden = output
            layer_num += 1

    graph = helper.make_graph(
        nodes,
        "expert_input_partitions",
        inputs=inputs,
        outputs=[helper.make_tensor_value_info(hidden, TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx_path = tmp_path / "expert_inputs.onnx"
    onnx.save(model, onnx_path)

    num_partitions = len(layers_per_partition)
    mdp_json = generate_disagg_mdp_partition_config(str(onnx_path), num_partitions * 4, num_partitions, layer_num, 4)
    node_lists = [partition["nodeList"] for partition in mdp_json["partitions"]]
    for weight_name, partition_idx in expected_weights:
        assert weight_name in node_lists[partition_idx]
        assert sum(node_list.count(weight_name) for node_list in node_lists) == 1
    assert all(len(partition["devices"]) == 4 for partition in mdp_json["partitions"])
    assert _find_mdp_partition_order_violations(str(onnx_path), mdp_json) == []


@pytest.mark.cpu_only
@pytest.mark.parametrize("index_source", ["initializer", "constant", "folded_constant", "unnamed_constant"])
def test_mdp_partition_keeps_constant_index_gather_early_and_weights_with_layer(tmp_path, index_source):
    gather_name = "/select_position"
    weight_name = "model.layers.1.mlp.experts.moe_weights.gate"
    initializer_name = "model.layers.1._ones_lower"
    state_name = "recurrent_state.1"
    nodes = [helper.make_node("Identity", ["input"], ["hidden0"], name="/model/layers.0/hidden")]
    initializers = [helper.make_tensor(initializer_name, TensorProto.FLOAT, [1], [1.0])]
    if index_source == "initializer":
        initializers.append(helper.make_tensor("index", TensorProto.INT64, [1], [0]))
    else:
        folded = index_source == "folded_constant"
        constant_output = "raw_index" if folded else "index"
        nodes.append(
            helper.make_node(
                "Constant",
                [],
                [constant_output],
                name="" if index_source == "unnamed_constant" else "/index_constant",
                value=helper.make_tensor("index_value", TensorProto.FLOAT if folded else TensorProto.INT64, [1], [0]),
            )
        )
        if folded:
            nodes.append(helper.make_node("Cast", ["raw_index"], ["index"], to=TensorProto.INT64, name="/index_cast"))
    nodes.extend(
        [
            helper.make_node("Gather", ["position_ids", "index"], ["selected_position"], name=gather_name),
            helper.make_node(
                "Cast", ["selected_position"], ["position_float"], to=TensorProto.FLOAT, name="/position_cast"
            ),
            helper.make_node("Add", ["hidden0", "position_float"], ["hidden1"], name="/model/layers.1/position"),
            helper.make_node("Add", ["hidden1", weight_name], ["weighted"], name="/model/layers.1/expert"),
            helper.make_node("Add", ["weighted", initializer_name], ["scaled"], name="/model/layers.1/scale"),
            helper.make_node("Add", ["scaled", state_name], ["output"], name="/model/layers.1/output"),
        ]
    )
    graph = helper.make_graph(
        nodes,
        "constant_index_gather",
        inputs=[
            helper.make_tensor_value_info(name, TensorProto.INT64 if name == "position_ids" else TensorProto.FLOAT, [1])
            for name in ("input", "position_ids", weight_name, state_name)
        ],
        outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx_path = tmp_path / "constant_index_gather.onnx"
    onnx.save(model, onnx_path)

    mdp_json = generate_disagg_mdp_partition_config(str(onnx_path), 2, 2, 2, 4)
    node_lists = [partition["nodeList"] for partition in mdp_json["partitions"]]
    assert gather_name in node_lists[0]
    assert gather_name not in node_lists[1]
    for name in (weight_name, initializer_name, state_name):
        assert name in node_lists[1]
        assert sum(node_list.count(name) for node_list in node_lists) == 1
        assert node_lists[1].index(name) < node_lists[1].index("/model/layers.1/expert")
    assert all("/index_constant" not in node_list and "/index_cast" not in node_list for node_list in node_lists)
    assert _find_mdp_partition_order_violations(str(onnx_path), mdp_json) == []


@pytest.mark.cpu_only
def test_mdp_partition_does_not_move_activation_gather_before_its_producer(tmp_path):
    gather_name = "/activation_gather"
    onnx_path = _save_dependency_graph(
        tmp_path / "activation_gather.onnx",
        [
            helper.make_node("Identity", ["input"], ["hidden0"], name="/model/layers.0/hidden"),
            helper.make_node(
                "Constant", [], ["index"], name="/index", value=helper.make_tensor("index", TensorProto.INT64, [1], [0])
            ),
            helper.make_node("Identity", ["hidden0"], ["hidden1"], name="/model/layers.1/hidden"),
            helper.make_node("Gather", ["hidden1", "index"], ["output"], name=gather_name),
        ],
    )

    mdp_json = generate_disagg_mdp_partition_config(str(onnx_path), 2, 2, 2, 4)
    assert gather_name not in mdp_json["partitions"][0]["nodeList"]
    late_nodes = mdp_json["partitions"][1]["nodeList"]
    assert late_nodes.index("/model/layers.1/hidden") < late_nodes.index(gather_name)
    assert _find_mdp_partition_order_violations(str(onnx_path), mdp_json) == []


@pytest.mark.cpu_only
def test_mdp_partition_keeps_parameter_preprocessing_with_its_consumer(tmp_path):
    preprocessing_name = "/model/norm/weight_add"
    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["input"], ["hidden0"], name="/model/layers.0/hidden"),
            helper.make_node("Identity", ["hidden0"], ["hidden1"], name="/model/layers.1/hidden"),
            helper.make_node(
                "Constant", [], ["one"], name="/one", value=helper.make_tensor("one", TensorProto.FLOAT, [1], [1.0])
            ),
            helper.make_node("Add", ["model.norm.weight", "one"], ["norm_weight"], name=preprocessing_name),
            helper.make_node("Mul", ["hidden1", "norm_weight"], ["output"], name="/model/norm/output"),
        ],
        "final_norm_preprocessing",
        inputs=[helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in ("input", "model.norm.weight")],
        outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx_path = tmp_path / "norm_preprocessing.onnx"
    onnx.save(model, onnx_path)

    mdp_json = generate_disagg_mdp_partition_config(str(onnx_path), 2, 2, 2, 4)
    assert preprocessing_name not in mdp_json["partitions"][0]["nodeList"]
    late_nodes = mdp_json["partitions"][1]["nodeList"]
    assert late_nodes.index(preprocessing_name) < late_nodes.index("/model/norm/output")
    assert _find_mdp_partition_order_violations(str(onnx_path), mdp_json) == []


@pytest.mark.cpu_only
def test_mdp_partition_rejects_gather_before_constant_index_producer(tmp_path):
    onnx_path = _save_dependency_graph(
        tmp_path / "misordered_constant.onnx",
        [
            helper.make_node("Gather", ["input", "index"], ["output"], name="/gather"),
            helper.make_node(
                "Constant", [], ["index"], name="/index", value=helper.make_tensor("index", TensorProto.INT64, [1], [0])
            ),
        ],
    )

    with pytest.raises(ValueError, match="violates topological order"):
        generate_disagg_mdp_partition_config(str(onnx_path), 2, 2, 2, 4)
