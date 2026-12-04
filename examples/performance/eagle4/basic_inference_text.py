"""Compile or reuse QPCs and run dense EAGLE-4 text speculation."""

import argparse
import json
from argparse import Namespace
from pathlib import Path

from examples.performance.eagle4.utils import compile_draft, compile_target, run_qaic


def parse_devices(value):
    try:
        devices = [int(item.strip()) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use comma-separated integer device IDs.") from error
    if not devices or min(devices) < 0 or len(devices) != len(set(devices)):
        raise argparse.ArgumentTypeError("Device IDs must be non-negative and unique.")
    return devices


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--draft", default="EAGLE-Corp/Qwen3.8-27B-EAGLE4")
    parser.add_argument("--prompt", action="append", default=None)
    parser.add_argument("--qpcs", type=Path, default=Path("qpcs/eagle4"))
    parser.add_argument("--output", type=Path, default=Path("results/inference.json"))
    parser.add_argument("--tlm-devices", type=parse_devices, default=[0, 1, 2, 3])
    parser.add_argument("--dlm-devices", type=parse_devices, default=[4, 5, 6, 7])
    parser.add_argument("--tlm-cores", type=int, default=8)
    parser.add_argument("--dlm-cores", type=int, default=8)
    parser.add_argument("--ctx-len", type=int, default=4096)
    parser.add_argument("--prefill-seq-len", type=int, default=128)
    parser.add_argument("--num-draft-tokens", type=int, default=7)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--draft-output-mode", choices=["all_positions", "last_valid"], default="all_positions")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    arguments = parser.parse_args(argv)
    if set(arguments.tlm_devices) & set(arguments.dlm_devices):
        parser.error("Target and draft device groups must be disjoint.")
    if not all(1 <= cores <= 16 for cores in (arguments.tlm_cores, arguments.dlm_cores)):
        parser.error("Each device must use between 1 and 16 cores.")
    block_size = arguments.num_draft_tokens + 1
    if block_size < 2 or block_size & (block_size - 1):
        parser.error("num-draft-tokens + 1 must be a power of two greater than one.")
    if arguments.max_new_tokens < 1 or arguments.prefill_seq_len < 1:
        parser.error("Generation and prefill lengths must be positive.")
    if arguments.ctx_len < max(arguments.prefill_seq_len, block_size):
        parser.error("Context length must cover prefill and the verification block.")
    arguments.prompt = arguments.prompt or ["Write a Python function that adds two integers."]
    return arguments


def prepare_qpcs(arguments):
    shared = {
        "target": arguments.target,
        "draft": arguments.draft,
        "output": arguments.qpcs,
        "context_length": arguments.ctx_len,
        "prefill_seq_len": arguments.prefill_seq_len,
        "num_draft_tokens": arguments.num_draft_tokens,
        "draft_output_mode": arguments.draft_output_mode,
        "mxfp6": True,
        "mxint8_kv": True,
    }
    for component, devices, cores, compiler in (
        ("target", arguments.tlm_devices, arguments.tlm_cores, compile_target),
        ("draft", arguments.dlm_devices, arguments.dlm_cores, compile_draft),
    ):
        manifest_path = arguments.qpcs / f"{component}.json"
        if not manifest_path.exists():
            compiler(Namespace(**shared, action=f"compile-{component}", num_devices=len(devices), num_cores=cores))
        manifest = json.loads(manifest_path.read_text())
        expected = {
            "context_length": arguments.ctx_len,
            "prefill_seq_len": arguments.prefill_seq_len,
            "num_devices": len(devices),
            "num_cores": cores,
        }
        expected.update(
            {
                "target_checkpoint": arguments.target,
                "draft_checkpoint": arguments.draft,
                "block_size": arguments.num_draft_tokens + 1,
            }
            if component == "target"
            else {
                "checkpoint": arguments.draft,
                "extend_seq_len": arguments.num_draft_tokens + 1,
                "output_mode": arguments.draft_output_mode,
            }
        )
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{manifest_path} does not match the requested configuration; use a new --qpcs directory.")
        if not manifest.get("qpc") or not Path(manifest["qpc"]).exists():
            raise FileNotFoundError(f"The compiled QPC referenced by {manifest_path} is unavailable.")


def main(argv=None):
    arguments = parse_args(argv)
    prepare_qpcs(arguments)
    if not arguments.compile_only:
        run_qaic(
            Namespace(
                action="test-qaic" if arguments.verify else "run-qaic",
                target=arguments.target,
                draft=arguments.draft,
                qpcs=arguments.qpcs,
                output=arguments.output,
                target_devices=arguments.tlm_devices,
                draft_devices=arguments.dlm_devices,
                prompt=arguments.prompt,
                max_new_tokens=arguments.max_new_tokens,
                num_draft_tokens=arguments.num_draft_tokens,
            )
        )


if __name__ == "__main__":
    main()
