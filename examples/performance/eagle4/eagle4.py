"""Advanced EAGLE-4 compilation and correctness CLI."""

import argparse

import torch
from transformers import AutoConfig

from examples.performance.eagle4.utils import (
    build_prompt,
    compile_baseline,
    compile_draft,
    compile_target,
    run_qaic,
    run_target_greedy,
    test_cpu,
    validate_benchmark_prompts,
    write_json,
)
from QEfficient.transformers.models.eagle4_draft import Eagle4Draft

__all__ = [
    "build_prompt",
    "compile_baseline",
    "compile_draft",
    "compile_target",
    "run_qaic",
    "run_target_greedy",
    "test_cpu",
    "validate_benchmark_prompts",
    "write_json",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "print-layers",
            "export-draft",
            "compile-draft",
            "compile-target",
            "compile-baseline",
            "test-cpu",
            "run-qaic",
            "test-qaic",
        ],
    )
    parser.add_argument("--target", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--draft", default="EAGLE-Corp/Qwen3.8-27B-EAGLE4")
    parser.add_argument("--output", default="artifacts/qpcs")
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--prefill-seq-len", type=int, default=128)
    parser.add_argument("--num-draft-tokens", type=int, default=7)
    parser.add_argument("--draft-output-mode", choices=["last_valid", "all_positions"], default="last_valid")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--num-devices", type=int, default=1)
    parser.add_argument("--num-cores", type=int, default=16)
    parser.add_argument("--mxfp6", action="store_true")
    parser.add_argument("--mxint8-kv", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--target-dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--prompt", action="append", default=None)
    parser.add_argument(
        "--target-devices", type=lambda value: [int(item) for item in value.split(",")], default=[0, 1, 2, 3]
    )
    parser.add_argument("--draft-devices", type=lambda value: [int(item) for item in value.split(",")], default=[4])
    arguments = parser.parse_args()
    arguments.prompt = arguments.prompt or ["Write a Python function that adds two integers."]
    if arguments.action == "print-layers":
        config = AutoConfig.from_pretrained(arguments.draft)
        with torch.device("meta"):
            print(Eagle4Draft(config))
    elif arguments.action in {"export-draft", "compile-draft"}:
        compile_draft(arguments)
    elif arguments.action == "compile-target":
        compile_target(arguments)
    elif arguments.action == "compile-baseline":
        compile_baseline(arguments)
    elif arguments.action == "test-cpu":
        test_cpu(arguments)
    else:
        run_qaic(arguments)


if __name__ == "__main__":
    main()
