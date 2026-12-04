#!/usr/bin/env python3
"""Compile isolated EAGLE-4 graph/scheduling candidates from an existing QPC plan."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from examples.performance.eagle4.qpc_optimization import optimize_graph
from examples.performance.eagle4.utils import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--role", choices=("draft",), default="draft")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-scatter", action="store_true")
    parser.add_argument("--fuse-qkv", action="store_true")
    parser.add_argument("--fuse-mlp", action="store_true")
    parser.add_argument("--attention-context-lengths", type=int, nargs="+")
    parser.add_argument("--mos", type=int, choices=(1, 2, 4))
    parser.add_argument("--ols", type=int, choices=(1, 2, 4))
    parser.add_argument("--stats-level", type=int, choices=(40, 70))
    parser.add_argument("--tmpdir", type=Path, required=True)
    arguments = parser.parse_args()
    source, output = arguments.source.resolve(), arguments.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((source / f"{arguments.role}.json").read_text())
    if "tree_nodes" in manifest:
        raise ValueError("This optimizer supports normal argmax draft QPCs only.")
    plan_path = source / "compile-plan.json"
    if not plan_path.is_file():
        plan_path = Path(manifest["qpc"]).resolve().parent / "hashed_compile_params.json"
    plan = json.loads(plan_path.read_text())
    allocations = {(1, 16), (4, 8)}
    if (manifest["num_devices"], manifest["num_cores"]) not in allocations:
        raise ValueError("This experiment preserves DLM1x16 or DLM4x8 hardware allocation.")
    spans = arguments.attention_context_lengths
    if spans is not None and (
        not spans or spans != sorted(set(spans)) or spans[0] < 1 or spans[-1] != manifest["context_length"]
    ):
        raise ValueError("Sorted unique positive spans must include the full retained context.")
    output.mkdir(parents=True)
    arguments.tmpdir.mkdir(parents=True, exist_ok=True)
    graph = Path(manifest["onnx"])
    options = {name: getattr(arguments, name) for name in ("context_scatter", "fuse_qkv", "fuse_mlp")}
    if spans is not None:
        options["active_context"] = True
    if any(options.values()):
        graph = optimize_graph(graph, output / f"Eagle4{arguments.role.title()}.onnx", **options)
    command = []
    replaced = {"m": str(graph), "aic-binary-dir": str(output / "qpc")}
    if spans is not None:
        specializations_path = next(
            argument.split("=", 1)[1]
            for argument in plan["command"]
            if argument.startswith("-network-specialization-config=")
        )
        specializations = json.loads(Path(specializations_path).read_text())
        expanded = []
        for entry in specializations["specializations"]:
            for span in spans:
                expanded.append(
                    {
                        **entry,
                        "name": f"{entry['name']}_active{span}",
                        "symbols": {**entry["symbols"], "attn_ctx": str(span)},
                    }
                )
        destination = output / "specializations.json"
        write_json(destination, {"specializations": expanded})
        replaced["network-specialization-config"] = str(destination)
    for name in ("mos", "ols", "stats_level"):
        value = getattr(arguments, name)
        if value is not None:
            replaced[name.replace("_", "-")] = str(value)
    for argument in plan["command"]:
        key = argument.lstrip("-").split("=", 1)[0]
        if key in replaced:
            command.append(f"-{key}={replaced.pop(key)}")
        else:
            command.append(argument)
    command.extend(f"-{name}={value}" for name, value in replaced.items())
    if command[0] != "/opt/qti-aic/exec/qaic-compile":
        raise ValueError("Expected the archived native QAIC compiler command.")
    inherited = manifest.get("optimizations", {})
    effective_options = {**inherited, **{name: value or inherited.get(name, False) for name, value in options.items()}}
    write_json(
        output / "compile-plan.json", {"command": command, "source": str(source), "optimizations": effective_options}
    )
    started = time.perf_counter()
    with (output / "compile.log").open("w") as log:
        result = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "TMPDIR": str(arguments.tmpdir.resolve())},
            check=False,
        )
    (output / "compile.exit").write_text(f"{result.returncode}\n")
    result.check_returncode()
    if not (output / "qpc/programqpc.bin").is_file():
        raise RuntimeError("Compiler did not produce a complete QPC.")
    manifest.update(
        qpc=str(output / "qpc"),
        onnx=str(graph),
        optimizations=effective_options,
        compile_seconds=time.perf_counter() - started,
        graph_sha256=hashlib.sha256(graph.read_bytes()).hexdigest(),
        status="candidate_requires_parity_and_matched_benchmark",
    )
    if spans is not None:
        manifest["attention_context_lengths"] = spans
    write_json(output / f"{arguments.role}.json", manifest)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
