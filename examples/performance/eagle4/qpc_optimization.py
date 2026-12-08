#!/usr/bin/env python3
"""Opt-in, checkpoint-preserving graph candidates for EAGLE-4 QPCs."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def _active_context(model):
    if any(value.name == "key_positions" for value in model.graph.input):
        raise ValueError("Source already has active-context attention.")
    ranges = [
        node for node in model.graph.node if node.op_type == "Range" and node.name.startswith("/layers.0/self_attn/")
    ]
    cache_names = {"past_key_RetainedState", "past_value_RetainedState"}
    scatters = [node for node in model.graph.node if node.op_type == "ScatterElements"]
    if len(ranges) != 1 or {node.output[0] for node in scatters} != cache_names:
        raise ValueError("Expected the normal EAGLE-4 chronological retained-KV graph.")
    consumers = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    broadcasts = consumers.get(ranges[0].output[0], [])
    if len(broadcasts) != 1 or broadcasts[0].op_type != "Unsqueeze":
        raise ValueError("Expected the first key-position broadcast.")
    following = consumers.get(broadcasts[0].output[0], [])
    if len(following) != 1 or following[0].op_type != "Unsqueeze":
        raise ValueError("Expected the second key-position broadcast.")
    prefix = "eagle4/active_context"
    shape_name, end_name = f"{prefix}/shape", f"{prefix}/end"
    constants = {name: f"{prefix}/{name}" for name in ("start", "axis", "step")}
    for name, value in (("start", 0), ("axis", 2), ("step", 1)):
        model.graph.initializer.append(numpy_helper.from_array(np.asarray([value], dtype=np.int64), constants[name]))
    nodes = [
        helper.make_node("Shape", ["key_positions"], [shape_name], name=shape_name),
        helper.make_node("Gather", [shape_name, constants["axis"]], [end_name], axis=0, name=end_name),
    ]
    replacements = {name: f"{prefix}/{name}" for name in cache_names}
    removed = {ranges[0].name, broadcasts[0].name}
    for node in model.graph.node:
        if node.name in removed:
            continue
        if node.name == following[0].name:
            nodes.append(helper.make_node("Identity", ["key_positions"], list(node.output), name=f"{prefix}/positions"))
            continue
        for index, name in enumerate(node.input):
            if name in replacements:
                node.input[index] = replacements[name]
        nodes.append(node)
        if node.op_type == "ScatterElements":
            cache_name = node.output[0]
            nodes.append(
                helper.make_node(
                    "Slice",
                    [cache_name, constants["start"], end_name, constants["axis"], constants["step"]],
                    [replacements[cache_name]],
                    name=replacements[cache_name],
                )
            )
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.input.append(
        helper.make_tensor_value_info("key_positions", onnx.TensorProto.INT64, ["batch_size", "seq_len", "attn_ctx"])
    )


def _context_scatter(model):
    from QEfficient.customop.ctx_scatter_gather import CtxScatter

    producers = {output: node for node in model.graph.node for output in node.output}
    cache_names = {"past_key", "past_value"}
    expected = {
        value.name
        for value in model.graph.input
        if value.name in cache_names or value.name.startswith(("past_key.", "past_value."))
    }
    roots = {name: name for name in expected}
    counts = dict.fromkeys(expected, 0)
    replacements = {}
    for node in model.graph.node:
        if node.op_type != "ScatterElements" or node.input[0] not in roots:
            continue
        if next((attribute.i for attribute in node.attribute if attribute.name == "axis"), None) != 2:
            raise ValueError("Expected context-axis cache scatter.")
        index = node.input[1]
        while index in producers and producers[index].op_type in {"Expand", "Unsqueeze"}:
            index = producers[index].input[0]
        if index not in producers or producers[index].op_type not in {"Clip", "Where"}:
            raise ValueError("Expected clamped or validity-guarded cache positions.")
        root = roots[node.input[0]]
        roots[node.output[0]] = root
        counts[root] += 1
        replacements[node.name] = helper.make_node(
            "CtxScatter",
            [node.input[0], index, node.input[2]],
            list(node.output),
            name=f"{node.name}/context",
            domain="com.qualcomm.cloud",
        )
    expected_count = 1
    if not expected or any(count != expected_count for count in counts.values()):
        raise ValueError("Unexpected number of scatter updates per retained key/value cache.")
    nodes = [replacements.get(node.name, node) for node in model.graph.node]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    function = CtxScatter.to_function_proto()
    function_nodes = []
    for node in function.node:
        if node.op_type == "Range":
            for offset, name in enumerate(node.input):
                scalar = f"{node.output[0]}_scalar_{offset}"
                function_nodes.append(helper.make_node("Squeeze", [name], [scalar]))
                node.input[offset] = scalar
        function_nodes.append(node)
    del function.node[:]
    function.node.extend(function_nodes)
    if not any(item.domain == function.domain and item.name == function.name for item in model.functions):
        model.functions.append(function)
    if not any(item.domain == function.domain for item in model.opset_import):
        model.opset_import.append(helper.make_opsetid(function.domain, 1))


def _fuse_projections(model, source_directory, names, label):
    nodes = [next((node for node in model.graph.node if node.name == name), None) for name in names]
    if any(node is None or node.op_type != "MatMul" for node in nodes):
        raise ValueError(f"Missing expected {label} projections.")
    if len({node.input[0] for node in nodes}) != 1:
        raise ValueError(f"{label} projections must share the same activation.")
    initializers = {item.name: item for item in model.graph.initializer}
    weights = [initializers[node.input[1]] for node in nodes]
    if any(len(item.dims) != 2 or item.dims[0] != weights[0].dims[0] for item in weights):
        raise ValueError(f"Incompatible {label} projection weights.")
    combined = np.concatenate([numpy_helper.to_array(item, base_dir=str(source_directory)) for item in weights], axis=1)
    weight_name, sizes_name, output_name = (f"eagle4/{label}/{suffix}" for suffix in ("weight", "sizes", "output"))
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(combined, weight_name),
            numpy_helper.from_array(np.asarray([item.dims[1] for item in weights], dtype=np.int64), sizes_name),
        ]
    )
    fused = [
        helper.make_node("MatMul", [nodes[0].input[0], weight_name], [output_name], name=f"eagle4/{label}/MatMul"),
        helper.make_node(
            "Split",
            [output_name, sizes_name],
            [node.output[0] for node in nodes],
            axis=-1,
            name=f"eagle4/{label}/Split",
        ),
    ]
    rewritten = []
    for node in model.graph.node:
        if node.name == names[0]:
            rewritten.extend(fused)
        elif node.name not in names:
            rewritten.append(node)
    del model.graph.node[:]
    model.graph.node.extend(rewritten)


def optimize_graph(
    source,
    destination,
    *,
    context_scatter=False,
    fuse_qkv=False,
    fuse_mlp=False,
    active_context=False,
):
    """Preserve weights/cache IO; active attention adds a key-position input."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not source.is_file() or destination.exists():
        raise ValueError("Provide an existing source and a new destination.")
    if not any((context_scatter, fuse_qkv, fuse_mlp, active_context)):
        raise ValueError("Select at least one graph optimization candidate.")
    model = onnx.load(source, load_external_data=False)
    if active_context:
        _active_context(model)
    if context_scatter:
        _context_scatter(model)
    if fuse_qkv:
        _fuse_projections(
            model, source.parent, [f"/layers.0/self_attn/{name}_proj/MatMul" for name in ("q", "k", "v")], "qkv"
        )
    if fuse_mlp:
        _fuse_projections(
            model, source.parent, [f"/layers.0/mlp/{name}_proj/MatMul" for name in ("gate", "up")], "gate_up"
        )
    required = {value.name for value in model.graph.output}
    retained_nodes = []
    for node in reversed(model.graph.node):
        if required.intersection(node.output):
            required.update(node.input)
            retained_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(reversed(retained_nodes))
    retained_weights = [item for item in model.graph.initializer if item.name in required]
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained_weights)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tensors = list(model.graph.initializer)
    tensors.extend(
        attribute.t
        for node in model.graph.node
        for attribute in node.attribute
        if attribute.type == onnx.AttributeProto.TENSOR
    )
    links = {}
    for tensor in tensors:
        for field in tensor.external_data:
            if field.key != "location":
                continue
            external = (source.parent / field.value).resolve(strict=True)
            if external not in links:
                name = f"source-external-{len(links)}.bin"
                (destination.parent / name).symlink_to(external)
                links[external] = name
            field.value = links[external]
    onnx.save_model(
        model,
        destination,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=f"{destination.name}.weights",
        size_threshold=1024,
    )
    onnx.checker.check_model(str(destination))
    return destination
