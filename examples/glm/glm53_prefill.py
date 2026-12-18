#!/usr/bin/env python3
# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""Export and compile GLM-5.3 prefill; optionally collect opstats and check HF parity."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import shlex
import subprocess
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
if __package__:
    from .glm53_four_layer_decode_compile_generate import (
        DEFAULT_HF_CACHE,
        DEFAULT_QEFF_HOME,
        MODEL_ID,
        install_partial_fp8_dequant_patch,
    )
else:
    from glm53_four_layer_decode_compile_generate import (
        DEFAULT_HF_CACHE,
        DEFAULT_QEFF_HOME,
        MODEL_ID,
        install_partial_fp8_dequant_patch,
    )
from transformers import AutoConfig, AutoModelForCausalLM

PERF_RUNNER = "/opt/qti-aic/exec/qaic-runner"
PERF_OPSTATS = "/opt/qti-aic/exec/qaic-opstats"
OPSTATS_NUM_ITERS = 10
OPSTATS_PROFILE_START_ITER = 5
OPSTATS_NUM_SAMPLES = 2
OPSTATS_STATS_LEVEL = 70
OPSTATS_COMPILE_FLAGS = (
    f"-stats-level={OPSTATS_STATS_LEVEL}",
    "-ddr-stats",
    "-aic-pmu-recipe=KernelUtil",
    "-aic-perf-metrics",
)

PREFILL_ATTENTION_PRESETS = {
    "dense_prefill_parallel": {
        "blocking_mode": "prefill_par",
        "num_kv_blocks": 2,
        "par_num_split": 16,
        "mla_absorption": {"absorption": True, "online": False, "cache_compressed": True},
    },
    "dense_prefill_parallel_online": {
        "blocking_mode": "prefill_par_online",
        "num_kv_blocks": 2,
        "par_num_split": 16,
        "mla_absorption": {"absorption": True, "online": True, "cache_compressed": True},
    },
    "dsa_prefill_cp1": {
        "mla_absorption": {"absorption": True, "online": False, "cache_compressed": True},
        "indexer_dp": 1,
        "indexer_cp": 1,
        "indexer_kvp": 1,
        "attn_dp": 1,
        "attn_cp": 1,
        "attn_kvp": 1,
        "indexer_num_blocks": 1,
        "num_cores_per_device": 16,
        "indexer_ql_chunk": 128,
        "indexer_q_block_size": 32,
        "indexer_topk_blocking": 16,
        "indexer_prefill_parallel": True,
        "sparse_q_block_size": 128,
        "sparse_kv_num_blocks": 1,
    },
    # Configuration used by glm_attention_benchmark for the 1-device,
    # sequence-512 / context-65536 prefill case.  The benchmark's parallel
    # selector is implemented in QEfficient.blocking.glm_attention.
    "dsa_benchmark_prefill": {
        "mla_absorption": {"absorption": True, "online": False, "cache_compressed": True},
        "indexer_dp": 1,
        "indexer_cp": 1,
        "indexer_kvp": 1,
        "attn_dp": 1,
        "attn_cp": 1,
        "attn_kvp": 1,
        "indexer_num_blocks": 8,
        "num_cores_per_device": 1,
        "indexer_ql_chunk": 512,
        "indexer_q_block_size": 512,
        "indexer_topk_blocking": 4,
        "indexer_prefill_parallel": True,
        "sparse_q_block_size": 16,
        "sparse_kv_num_blocks": 8,
    },
}


def resolve_prefill_torch_dtype(dtype_name: str) -> torch.dtype:
    """Resolve the prefill CLI dtype using the same choices as the decode example."""
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    try:
        return dtype_map[dtype_name]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported dtype {dtype_name!r}; choose from {tuple(dtype_map)}."
        ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--hf-cache", default=DEFAULT_HF_CACHE)
    parser.add_argument("--qeff-home", default=str(Path(DEFAULT_QEFF_HOME).with_name("glm53_prefill_only")))
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--prefill-seq-len", type=int, default=128)
    parser.add_argument("--ctx-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-devices", type=int, default=1)
    parser.add_argument(
        "--device-ids",
        type=int,
        nargs="+",
        default=None,
        help="Optional QAIC device IDs to use for parity inference.",
    )
    parser.add_argument("--num-cores", type=int, default=16)
    parser.add_argument("--mdp-num-partitions", "--pp-size", dest="mdp_num_partitions", type=int, default=1)
    parser.add_argument(
        "--mdp-strategy",
        choices=("onnx", "intersection"),
        default="onnx",
        help="Partition assignment strategy when pipeline parallelism is enabled.",
    )
    parser.add_argument("--dynamo", action="store_true", help="Use the torch.export-based ONNX exporter.")
    parser.add_argument("--hw-version", choices=("ai100", "ai200"), default="ai100")
    parser.add_argument("--mxfp6-matmul", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--ffn-blocking-mode",
        choices=("default", "token"),
        default=None,
        help="Optional routed-MoE FFN blocking mode supported by the GLM transform.",
    )
    parser.add_argument("--ffn-token-block-size", type=int, default=None)
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
        help="Target floating-point dtype for the model and prepared weights.",
    )
    parser.add_argument("--compile-dir", default=None)
    parser.add_argument("--export-dir", default=None)
    parser.add_argument(
        "--kv-cache-prefix",
        default=None,
        help="Optional infix for retained KV-cache buffer names, e.g. vllmKvCache.",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--skip-compile", action="store_true")
    parser.add_argument(
        "--opstats",
        action="store_true",
        help="Compile a profiling-enabled QPC, run two inferences, and generate QAIC opstats.",
    )
    parser.add_argument(
        "--parity-check",
        action="store_true",
        help="Compare the compiled QPC logits with Hugging Face logits after compilation.",
    )
    parser.add_argument(
        "--weight-free",
        action="store_true",
        help="Load the prepared checkpoint via weight-free export.",
    )
    parser.add_argument("--use-onnx-subfunctions", action="store_true")
    parser.add_argument(
        "--attention-preset", choices=sorted(PREFILL_ATTENTION_PRESETS), default="dense_prefill_parallel"
    )
    parser.add_argument("--attention-qaic-json", default=None, help="JSON object merged over the selected preset.")
    args = parser.parse_args()
    args.torch_dtype = resolve_prefill_torch_dtype(args.dtype)
    return args


def validate_pipeline_parallel(
    *, num_devices: int, mdp_num_partitions: int, skip_compile: bool, num_layers: int | None = None
) -> None:
    if num_devices < 1:
        raise ValueError("num_devices must be at least 1.")
    if mdp_num_partitions < 1:
        raise ValueError("mdp_num_partitions must be at least 1.")
    if mdp_num_partitions > 1:
        if num_devices % mdp_num_partitions:
            raise ValueError("num_devices must be divisible by mdp_num_partitions.")
        if num_layers is not None and mdp_num_partitions > num_layers:
            raise ValueError("mdp_num_partitions cannot exceed the selected num_layers.")
        if skip_compile:
            raise ValueError("Pipeline-parallel prefill requires compilation; do not use --skip-compile.")


def configure_prefill_model_depth(config: Any, *, num_layers: int, attention_preset: str) -> int:
    """Apply a requested prefix of checkpoint layers and return the checkpoint depth."""
    checkpoint_num_layers = int(config.num_hidden_layers)
    if not 1 <= num_layers <= checkpoint_num_layers:
        raise ValueError(
            f"num_layers must be in [1, {checkpoint_num_layers}] for this checkpoint; got {num_layers}."
        )
    config.num_hidden_layers = num_layers
    if attention_preset.startswith("dense"):
        config.layer_types = ["full_attention"] * num_layers
    else:
        config.layer_types = list(config.layer_types[:num_layers])
    if hasattr(config, "indexer_types"):
        config.indexer_types = list(config.indexer_types[:num_layers])
    return checkpoint_num_layers


def build_pipeline_kwargs(
    *, prefill_seq_len: int, mdp_num_partitions: int, mdp_strategy: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return transform, export, and compile kwargs for PP prefill."""
    if mdp_num_partitions == 1:
        return {}, {}, {}
    transform_kwargs = {
        "seq_len": prefill_seq_len,
        "prefill_seq_len": prefill_seq_len,
        "mdp_num_partitions": mdp_num_partitions,
    }
    disagg_kwargs = {
        "enable_chunking": True,
        "retain_full_kv": True,
        "split_model_io": True,
        "mdp_num_partitions": mdp_num_partitions,
        "mdp_strategy": mdp_strategy,
    }
    return transform_kwargs, dict(disagg_kwargs), dict(disagg_kwargs)


def build_prefill_qaic_config(args: argparse.Namespace) -> dict[str, Any]:
    qaic_config = copy.deepcopy(PREFILL_ATTENTION_PRESETS[args.attention_preset])
    if args.attention_qaic_json:
        qaic_config.update(json.loads(args.attention_qaic_json))
    # Keep EP local to prefill by default while allowing explicit A/B overrides.
    moe_config = qaic_config.setdefault("moe_config", {})
    if not isinstance(moe_config, dict):
        raise ValueError("qaic_config['moe_config'] must be a JSON object.")
    moe_config.setdefault("flavour", "expert_parallel")

    if args.ffn_blocking_mode is not None:
        qaic_config["ffn_blocking_mode"] = args.ffn_blocking_mode
    if args.ffn_token_block_size is not None:
        qaic_config["ffn_token_block_size"] = args.ffn_token_block_size

    blocking_mode = qaic_config.get("ffn_blocking_mode", "default")
    token_block_size = qaic_config.get("ffn_token_block_size")
    if blocking_mode not in {"default", "token"}:
        raise ValueError("GLM FFN blocking mode must be 'default' or 'token'.")
    if token_block_size is not None and (
        not isinstance(token_block_size, int) or isinstance(token_block_size, bool) or token_block_size < 1
    ):
        raise ValueError("ffn_token_block_size must be a positive integer.")
    if blocking_mode == "token" and token_block_size is None:
        raise ValueError("Token FFN blocking requires ffn_token_block_size.")
    if token_block_size is not None and blocking_mode != "token":
        raise ValueError("ffn_token_block_size requires ffn_blocking_mode='token'.")
    return qaic_config


def validate_prefill_dimensions(qaic_config: dict[str, Any], *, prefill_seq_len: int, ctx_len: int) -> None:
    if prefill_seq_len <= 1:
        raise ValueError("prefill_seq_len must be greater than 1 for a prefill-only graph.")
    if prefill_seq_len > ctx_len:
        raise ValueError("prefill_seq_len must not exceed ctx_len.")
    num_kv_blocks = int(qaic_config.get("num_kv_blocks", 1))
    par_num_split = int(qaic_config.get("par_num_split", 1))
    if num_kv_blocks <= 0 or par_num_split <= 0:
        raise ValueError("num_kv_blocks and par_num_split must be positive.")
    if num_kv_blocks > ctx_len:
        raise ValueError("num_kv_blocks cannot exceed ctx_len.")
    if par_num_split > max(1, ctx_len // num_kv_blocks):
        raise ValueError("par_num_split cannot exceed the dense MLA KV block width.")


def retained_state_names(qeff_model) -> set[str]:
    config = qeff_model.model.config
    names: set[str] = set()
    for layer_idx in range(config.num_hidden_layers):
        for cache_name in (f"compressed_kv.{layer_idx}", f"k_pe.{layer_idx}"):
            names.update(
                (cache_name, f"{cache_name}_RetainedState", f"{cache_name}_InternalRetainedState")
            )
    for cache_idx, _ in enumerate(qeff_model.model.get_indexer_cache_layers(config)):
        cache_name = f"indexer_key.{cache_idx}"
        names.update((cache_name, f"{cache_name}_RetainedState", f"{cache_name}_InternalRetainedState"))
    return names


def _onnx_value_info(model, name: str):
    values = [*model.graph.input, *model.graph.output, *model.graph.value_info]
    for value in values:
        if value.name == name or value.name.rsplit("/", 1)[-1] == name:
            return value
    raise KeyError(f"ONNX value {name!r} was not found.")


def _onnx_numpy_dtype(value_info) -> np.dtype:
    import onnx

    elem_type = value_info.type.tensor_type.elem_type
    if elem_type == onnx.TensorProto.BFLOAT16:
        import ml_dtypes

        return np.dtype(ml_dtypes.bfloat16)
    return np.dtype(onnx.helper.tensor_dtype_to_np_dtype(elem_type))


def build_synthetic_io(
    onnx_path: Path,
    *,
    batch_size: int,
    prefill_seq_len: int,
    vocab_size: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    import onnx

    model = onnx.load(onnx_path, load_external_data=False)
    input_ids_info = _onnx_value_info(model, "input_ids")
    position_ids_info = _onnx_value_info(model, "position_ids")
    logits_info = _onnx_value_info(model, "logits")
    inputs = {
        "input_ids": np.zeros((batch_size, prefill_seq_len), dtype=_onnx_numpy_dtype(input_ids_info)),
        "position_ids": np.broadcast_to(
            np.arange(prefill_seq_len, dtype=_onnx_numpy_dtype(position_ids_info)),
            (batch_size, prefill_seq_len),
        ).copy(),
    }
    outputs = {
        "logits": np.zeros(
            (batch_size, prefill_seq_len, vocab_size),
            dtype=_onnx_numpy_dtype(logits_info),
        )
    }
    return inputs, outputs


def dump_qaic_io(
    inputs: dict[str, np.ndarray],
    outputs: dict[str, np.ndarray],
    io_dir: Path,
    *,
    skip_names: set[str],
) -> Path:
    data_dir = io_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    io_list: list[dict[str, Any]] = []
    for direction, tensors in (("in", inputs), ("out", outputs)):
        for name, array in tensors.items():
            if name in skip_names:
                continue
            raw_path = data_dir / f"{name}.raw"
            array.tofile(raw_path)
            io_list.append(
                {
                    "path": f"data/{name}.raw",
                    "io-direction": direction,
                    "elem-size": array.itemsize,
                    "map-to": name,
                    "dims": list(array.shape),
                }
            )
    json_path = io_dir / "aic_batch_io.json"
    json_path.write_text(json.dumps({"IO-files": [io_list]}, indent=2), encoding="utf-8")
    return json_path


@contextmanager
def add_opstats_compile_flags():
    """Add profiling flags only to QAIC compile invocations in opstats mode."""
    import QEfficient.base.modeling_qeff as modeling_qeff

    original_run = modeling_qeff.subprocess.run
    profiled_commands: list[list[str]] = []

    def run_with_opstats_flags(command, *args, **kwargs):
        command_is_string = isinstance(command, str)
        command_parts = shlex.split(command) if command_is_string else [str(part) for part in command]
        if command_parts and Path(command_parts[0]).name == "qaic-compile":
            for flag in OPSTATS_COMPILE_FLAGS:
                flag_name = flag.split("=", 1)[0]
                if "=" in flag:
                    command_parts = [part for part in command_parts if not part.startswith(f"{flag_name}=")]
                elif flag in command_parts:
                    continue
                command_parts.append(flag)
            profiled_commands.append(command_parts.copy())
            command = shlex.join(command_parts) if command_is_string else command_parts
        return original_run(command, *args, **kwargs)

    modeling_qeff.subprocess.run = run_with_opstats_flags
    try:
        yield profiled_commands
    finally:
        modeling_qeff.subprocess.run = original_run


def run_logged_command(command: list[str], log_path: Path, description: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{description}; log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        if process.stdout is None:
            raise RuntimeError(f"Could not capture output from {description}.")
        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()
        return_code = process.wait()
    if return_code:
        raise RuntimeError(f"{description} failed with exit code {return_code}; see {log_path}.")


def generate_opstats(qpc_dir: Path, onnx_path: Path, qeff_model, config, args: argparse.Namespace) -> Path:
    if not (qpc_dir / "programqpc.bin").is_file():
        raise FileNotFoundError(f"Compiled QPC binary not found under {qpc_dir}.")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = qpc_dir.parent / "opstats" / f"run-{run_id}"
    io_json_path = dump_qaic_io(
        *build_synthetic_io(
            onnx_path,
            batch_size=args.batch_size,
            prefill_seq_len=args.prefill_seq_len,
            vocab_size=int(config.vocab_size),
        ),
        run_dir / "io",
        skip_names=retained_state_names(qeff_model),
    )
    stats_dir = run_dir / "raw_device_stats"
    decoded_dir = run_dir / "opstats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    decoded_dir.mkdir(parents=True, exist_ok=True)

    runner_command = [
        PERF_RUNNER,
        "-t",
        str(qpc_dir),
        "-n",
        str(OPSTATS_NUM_ITERS),
        "--aic-profiling-type",
        "raw_device_stats",
        "--aic-profiling-start-iter",
        str(OPSTATS_PROFILE_START_ITER),
        "--aic-profiling-num-samples",
        str(OPSTATS_NUM_SAMPLES),
        "--aic-profiling-out-dir",
        str(stats_dir),
        "--aic-batch-json-input",
        str(io_json_path),
    ]
    run_logged_command(
        runner_command,
        run_dir / "run_perf.log",
        f"Running {OPSTATS_NUM_ITERS} QPC iterations with {OPSTATS_NUM_SAMPLES} profiled samples "
        f"starting at iteration {OPSTATS_PROFILE_START_ITER}",
    )
    raw_samples = [path for path in stats_dir.rglob("*") if path.is_file()]
    if not raw_samples:
        raise RuntimeError(
            "qaic-runner produced no raw device stats; the QPC may not have been compiled with profiling flags. "
            f"Inspect {run_dir / 'run_perf.log'}."
        )

    opstats_command = [
        PERF_OPSTATS,
        "--qpc",
        str(qpc_dir / "programqpc.bin"),
        "--input-dir",
        str(stats_dir),
        "--output-dir",
        str(decoded_dir),
        "--summary",
        "--trace",
    ]
    run_logged_command(opstats_command, run_dir / "opstats.log", "Decoding per-op summaries and traces")
    summaries = sorted(decoded_dir.glob("*.summary.txt"))
    traces = sorted(decoded_dir.glob("*.trace.json"))
    if not summaries or not traces:
        raise RuntimeError(f"qaic-opstats did not produce both summaries and traces under {decoded_dir}.")
    print(
        json.dumps(
            {
                "event": "opstats_done",
                "output_dir": str(run_dir),
                "raw_samples": len(raw_samples),
                "summaries": [str(path) for path in summaries],
                "traces": [str(path) for path in traces],
            }
        ),
        flush=True,
    )
    return run_dir


def build_parity_prompt_ids(tokenizer, seq_len: int) -> np.ndarray:
    """Create the same deterministic prefill token sequence as the standalone parity script."""
    text = "GLM-5.3 prefill parity check"
    while True:
        input_ids = tokenizer(text, return_tensors="pt").input_ids
        if input_ids.shape[1] >= seq_len:
            return input_ids[:, :seq_len].contiguous().cpu().numpy().astype(np.int64, copy=False)
        text += " test"


def repeat_batch_to_size(values: np.ndarray, target_batch_size: int) -> np.ndarray:
    """Repeat a reference batch when the compiled QPC has a larger static batch."""
    values = np.asarray(values)
    if values.ndim == 0 or values.shape[0] <= 0:
        raise ValueError("Batch inputs must have a non-empty leading batch dimension.")
    if target_batch_size <= 0 or target_batch_size % values.shape[0]:
        raise ValueError(
            f"QPC batch size {target_batch_size} must be a positive multiple of input batch size {values.shape[0]}."
        )
    return np.repeat(values, target_batch_size // values.shape[0], axis=0)


def compare_parity_logits(reference: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    """Compare full [1, sequence, vocab] logits using the standalone parity metrics."""
    reference = np.asarray(reference, dtype=np.float32)
    actual = np.asarray(actual, dtype=np.float32)
    if reference.shape != actual.shape:
        raise ValueError(f"Logit shape mismatch: HF {reference.shape}, QPC {actual.shape}.")
    if reference.ndim != 3 or reference.shape[0] != 1:
        raise ValueError(f"Expected logits of shape [1, sequence, vocab], got {reference.shape}.")

    n_values = 0
    sum_abs = 0.0
    sum_sq = 0.0
    max_abs = 0.0
    dot = 0.0
    reference_sq = 0.0
    actual_sq = 0.0
    position_metrics: list[dict[str, Any]] = []
    top1_matches = 0
    top5_overlap_total = 0
    for position in range(reference.shape[1]):
        reference_row = reference[0, position]
        actual_row = actual[0, position]
        delta = actual_row - reference_row
        abs_delta = np.abs(delta)
        reference_norm = float(np.linalg.norm(reference_row))
        actual_norm = float(np.linalg.norm(actual_row))
        row_cosine = (
            float(np.dot(reference_row, actual_row) / (reference_norm * actual_norm))
            if reference_norm and actual_norm
            else 0.0
        )
        reference_top1 = int(reference_row.argmax())
        actual_top1 = int(actual_row.argmax())
        reference_top5 = set(np.argpartition(reference_row, -5)[-5:].tolist())
        actual_top5 = set(np.argpartition(actual_row, -5)[-5:].tolist())
        top5_overlap = len(reference_top5 & actual_top5)
        top1_matches += int(reference_top1 == actual_top1)
        top5_overlap_total += top5_overlap
        n_values += int(reference_row.size)
        sum_abs += float(abs_delta.sum(dtype=np.float64))
        sum_sq += float(np.square(delta, dtype=np.float64).sum(dtype=np.float64))
        max_abs = max(max_abs, float(abs_delta.max()))
        dot += float(np.dot(reference_row.astype(np.float64), actual_row.astype(np.float64)))
        reference_sq += float(np.square(reference_row, dtype=np.float64).sum(dtype=np.float64))
        actual_sq += float(np.square(actual_row, dtype=np.float64).sum(dtype=np.float64))
        position_metrics.append(
            {
                "position": position,
                "hf_top1_token_id": reference_top1,
                "qpc_top1_token_id": actual_top1,
                "top1_match": reference_top1 == actual_top1,
                "top5_overlap": top5_overlap,
                "cosine_similarity": row_cosine,
                "max_abs_error": float(abs_delta.max()),
                "mean_abs_error": float(abs_delta.mean(dtype=np.float64)),
                "rmse": float(np.sqrt(np.square(delta, dtype=np.float64).mean(dtype=np.float64))),
                "hf_top1_margin": float(
                    np.partition(reference_row, -2)[-1] - np.partition(reference_row, -2)[-2]
                ),
                "qpc_top1_margin": float(
                    np.partition(actual_row, -2)[-1] - np.partition(actual_row, -2)[-2]
                ),
            }
        )

    cosine = float(dot / np.sqrt(reference_sq * actual_sq)) if reference_sq and actual_sq else 0.0
    rmse = float(np.sqrt(sum_sq / n_values))
    reference_rms = float(np.sqrt(reference_sq / n_values))
    worst_positions = sorted(position_metrics, key=lambda item: item["rmse"], reverse=True)[:10]
    first_top1_mismatch = next((item["position"] for item in position_metrics if not item["top1_match"]), None)
    return {
        "logits_shape": list(reference.shape),
        "positions_compared": int(reference.shape[1]),
        "vocab_size": int(reference.shape[2]),
        "top1_match_positions": int(top1_matches),
        "top1_match_rate": float(top1_matches / reference.shape[1]),
        "first_top1_mismatch_position": first_top1_mismatch,
        "mean_top5_overlap": float(top5_overlap_total / reference.shape[1]),
        "cosine_similarity": cosine,
        "max_abs_error": max_abs,
        "mean_abs_error": float(sum_abs / n_values),
        "rmse": rmse,
        "reference_rms": reference_rms,
        "normalized_rmse": float(rmse / reference_rms) if reference_rms else 0.0,
        "worst_positions_by_rmse": worst_positions,
        "per_position": position_metrics,
    }


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary_path.open("wb") as output_file:
        np.save(output_file, array, allow_pickle=False)
    os.replace(temporary_path, path)


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary_path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary_path, path)


def run_parity_check(
    qpc_dir: Path,
    args: argparse.Namespace,
    *,
    model_revision: str | None,
    vocab_size: int,
) -> Path:
    """Run one HF-vs-QPC comparison, reusing a validated HF-logit cache when available."""
    from transformers import AutoTokenizer

    if not (qpc_dir / "programqpc.bin").is_file():
        raise FileNotFoundError(f"Compiled QPC binary not found under {qpc_dir}.")
    if args.batch_size != 1:
        raise ValueError("--parity-check currently supports --batch-size 1 only.")

    parity_dir = Path(args.qeff_home).expanduser().resolve() / "parity"
    parity_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        cache_dir=args.hf_cache,
        revision=model_revision,
    )
    input_ids = build_parity_prompt_ids(tokenizer, args.prefill_seq_len)
    input_ids_sha256 = hashlib.sha256(input_ids.tobytes()).hexdigest()

    import transformers

    cache_metadata = {
        "schema_version": 1,
        "model_id": args.model_id,
        "model_revision": model_revision,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "dtype": args.dtype,
        "num_layers": args.num_layers,
        "prefill_seq_len": args.prefill_seq_len,
        "input_ids_sha256": input_ids_sha256,
        "logits_shape": [1, args.prefill_seq_len, vocab_size],
        "logits_dtype": "float32",
    }
    cache_key = hashlib.sha256(
        json.dumps(cache_metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    input_ids_path = parity_dir / f"input_ids_{cache_key}.npy"
    logits_cache_path = parity_dir / f"hf_logits_{cache_key}.npy"
    metadata_path = parity_dir / f"hf_logits_{cache_key}.json"
    if not input_ids_path.is_file():
        _atomic_save_npy(input_ids_path, input_ids)

    expected_shape = tuple(cache_metadata["logits_shape"])
    hf_logits: np.ndarray | None = None
    cache_hit = False
    if logits_cache_path.is_file() and metadata_path.is_file():
        try:
            manifest = json.loads(metadata_path.read_text(encoding="utf-8"))
            cached_logits = np.load(logits_cache_path, mmap_mode="r", allow_pickle=False)
            if (
                manifest.get("metadata") == cache_metadata
                and tuple(cached_logits.shape) == expected_shape
                and cached_logits.dtype == np.dtype(np.float32)
            ):
                hf_logits = cached_logits
                cache_hit = True
        except (OSError, ValueError, json.JSONDecodeError):
            hf_logits = None

    print(
        json.dumps(
            {
                "event": "parity_hf_cache",
                "status": "hit" if cache_hit else "miss",
                "hf_logits_cache": str(logits_cache_path),
                "model_revision": model_revision,
                "input_ids_sha256": input_ids_sha256,
            }
        ),
        flush=True,
    )

    if not cache_hit:
        print(json.dumps({"event": "parity_hf_forward_start"}), flush=True)
        if args.weight_free:
            install_partial_fp8_dequant_patch()
        hf_config = AutoConfig.from_pretrained(
            args.model_id,
            cache_dir=args.hf_cache,
            revision=model_revision,
        )
        hf_config.num_hidden_layers = args.num_layers
        if hasattr(hf_config, "layer_types"):
            hf_config.layer_types = list(hf_config.layer_types[: args.num_layers])
        if hasattr(hf_config, "indexer_types"):
            hf_config.indexer_types = list(hf_config.indexer_types[: args.num_layers])
        hf_config.use_cache = True
        hf_config.torch_dtype = args.torch_dtype
        hf_config.dtype = args.torch_dtype
        hf_model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            config=hf_config,
            cache_dir=args.hf_cache,
            revision=model_revision,
            torch_dtype=args.torch_dtype,
            device_map="cpu",
        ).eval()
        input_ids_tensor = torch.from_numpy(input_ids)
        position_ids = torch.arange(args.prefill_seq_len, dtype=torch.long).unsqueeze(0)
        attention_mask = torch.ones_like(input_ids_tensor)
        with torch.inference_mode():
            hf_output = hf_model(
                input_ids=input_ids_tensor,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                logits_to_keep=args.prefill_seq_len,
            )
        hf_logits = hf_output.logits.float().cpu().numpy()
        if tuple(hf_logits.shape) != expected_shape:
            raise ValueError(
                f"HF logits have shape {tuple(hf_logits.shape)}; expected {expected_shape}."
            )
        _atomic_save_npy(logits_cache_path, hf_logits)
        _atomic_write_json(metadata_path, {"cache_key": cache_key, "metadata": cache_metadata})
        del hf_output, hf_model
        hf_logits = np.load(logits_cache_path, mmap_mode="r", allow_pickle=False)
        print(json.dumps({"event": "parity_hf_cache_saved"}), flush=True)

    from QEfficient.generation._kv_dma_handoff import is_retained_state_name
    from QEfficient.generation import cloud_infer
    from QEfficient.generation.cloud_infer import QAICInferenceSession

    device_ids = getattr(args, "device_ids", None)
    session = QAICInferenceSession(str(qpc_dir), device_ids=device_ids)
    retained = [name for name in session.input_names + session.output_names if is_retained_state_name(name)]
    session.skip_buffers(retained)
    logits_name = next(
        (name for name in session.output_names if name.rsplit("/", 1)[-1] == "logits"),
        None,
    )
    if logits_name is None:
        raise RuntimeError(f"No logits output in QPC. Outputs: {session.output_names}")
    logits_binding = session.bindings[session.binding_index_map[logits_name]]
    logits_shape = tuple(int(dim) for dim in logits_binding.dims)
    input_ids_binding = session.bindings[session.binding_index_map["input_ids"]]
    qpc_batch_size = int(input_ids_binding.dims[0])
    if (
        logits_shape[0] != qpc_batch_size
        or logits_shape[1:] != expected_shape[1:]
        or qpc_batch_size < args.batch_size
        or qpc_batch_size % args.batch_size
    ):
        raise ValueError(
            f"QPC input/logits shapes {tuple(input_ids_binding.dims)} / {logits_shape} are incompatible "
            f"with requested batch/sequence/vocabulary {expected_shape}."
        )
    output_storage_dtype = session.aic_to_np_dtype_mapping[logits_binding.type]
    session.set_buffers({logits_name: np.empty(logits_shape, dtype=output_storage_dtype)})
    qpc_inputs = {
        "input_ids": repeat_batch_to_size(input_ids, qpc_batch_size),
        "position_ids": repeat_batch_to_size(
            np.arange(args.prefill_seq_len, dtype=np.int64).reshape(1, -1), qpc_batch_size
        ),
    }
    required_inputs = {
        name.rsplit("/", 1)[-1]
        for name in session.input_names
        if not is_retained_state_name(name)
    }
    missing = required_inputs - qpc_inputs.keys()
    if missing:
        raise RuntimeError(f"QPC has unsupported non-retained inputs: {sorted(missing)}")
    print(json.dumps({"event": "parity_qpc_forward_start", "inputs": sorted(required_inputs)}), flush=True)
    qpc_output = session.run(qpc_inputs)
    qpc_logits_full = qpc_output.get("logits")
    if qpc_logits_full is None:
        raise RuntimeError(f"QPC did not return logits. Outputs: {sorted(qpc_output)}")
    if logits_binding.type == getattr(cloud_infer.aicapi, "BFLOAT16_TYPE", 11):
        qpc_dtype = "bfloat16"
        # QAICInferenceSession.run() has already converted BF16 logits to float32.
        qpc_logits = np.asarray(qpc_logits_full, dtype=np.float32)
    elif logits_binding.type == cloud_infer.aicapi.FLOAT_16_TYPE:
        qpc_dtype = "float16"
        qpc_logits = np.asarray(qpc_logits_full, dtype=np.float32)
    elif logits_binding.type == cloud_infer.aicapi.FLOAT_TYPE:
        qpc_dtype = "float32"
        qpc_logits = np.asarray(qpc_logits_full, dtype=np.float32)
    else:
        raise TypeError(f"Unsupported QPC logits element type: {logits_binding.type}")

    comparison = compare_parity_logits(hf_logits, qpc_logits[: args.batch_size])
    result = {
        "event": "prefill_logits_compare",
        "comparison_mode": "compiled_qpc",
        "model_id": args.model_id,
        "model_revision": model_revision,
        "qpc": str(qpc_dir.resolve()),
        "device_ids": device_ids,
        "num_layers": args.num_layers,
        "prefill_seq_len": args.prefill_seq_len,
        "dtype": args.dtype,
        "qpc_logits_dtype": qpc_dtype,
        "qpc_batch_size": qpc_batch_size,
        "qpc_batch_padding": qpc_batch_size - args.batch_size,
        "input_ids_sha256": input_ids_sha256,
        "input_ids_npy": str(input_ids_path),
        "hf_logits_cache": str(logits_cache_path),
        "hf_logits_cache_hit": cache_hit,
        **comparison,
    }
    results_path = parity_dir / "hf_vs_qpc.json"
    _atomic_write_json(results_path, result)
    print(json.dumps({"event": "parity_done", "results_json": str(results_path)}), flush=True)
    print(json.dumps(result, indent=2), flush=True)
    return results_path


def main() -> None:
    args = parse_args()
    if args.opstats and args.skip_compile:
        raise ValueError("--opstats requires compilation; do not combine it with --skip-compile.")
    if args.parity_check and args.skip_compile:
        raise ValueError("--parity-check requires compilation; do not combine it with --skip-compile.")
    if args.parity_check and args.batch_size != 1:
        raise ValueError("--parity-check currently supports --batch-size 1 only.")
    validate_pipeline_parallel(
        num_devices=args.num_devices,
        mdp_num_partitions=args.mdp_num_partitions,
        skip_compile=args.skip_compile,
        num_layers=args.num_layers,
    )
    ctx_len = args.ctx_len if args.ctx_len is not None else args.prefill_seq_len
    qaic_config = build_prefill_qaic_config(args)
    validate_prefill_dimensions(qaic_config, prefill_seq_len=args.prefill_seq_len, ctx_len=ctx_len)

    os.environ.setdefault("HF_HUB_CACHE", args.hf_cache)
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    os.environ.setdefault("QEFF_HOME", args.qeff_home)
    if args.opstats:
        temp_root = Path(os.environ["QEFF_HOME"]) / "tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        for variable in ("TMPDIR", "TMP", "TEMP"):
            os.environ[variable] = str(temp_root)

    from QEfficient import QEFFAutoModelForCausalLM

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)

    config = AutoConfig.from_pretrained(args.model_id, cache_dir=args.hf_cache)
    model_revision = getattr(config, "_commit_hash", None)
    # Weight-free export clears quantization_config, but GLM FP8 checkpoint
    # preparation still needs its source block geometry.
    source_quantization_config = getattr(config, "quantization_config", None)
    if isinstance(source_quantization_config, dict):
        source_block_size = source_quantization_config.get("weight_block_size")
    else:
        source_block_size = getattr(source_quantization_config, "weight_block_size", None)
    if source_block_size is not None:
        config._glm_moe_dsa_weight_block_size = tuple(int(size) for size in source_block_size)
    checkpoint_num_layers = configure_prefill_model_depth(
        config, num_layers=args.num_layers, attention_preset=args.attention_preset
    )
    config.use_cache = True
    config.torch_dtype = args.torch_dtype
    config.dtype = args.torch_dtype

    print(
        json.dumps(
            {
                "event": "config",
                "model_id": args.model_id,
                "num_layers": args.num_layers,
                "checkpoint_num_layers": checkpoint_num_layers,
                "dtype": str(args.torch_dtype),
                "batch_size": args.batch_size,
                "num_devices": args.num_devices,
                "prefill_seq_len": args.prefill_seq_len,
                "ctx_len": ctx_len,
                "qeff_home": os.environ["QEFF_HOME"],
                "attention_preset": args.attention_preset,
                "qaic_config": qaic_config,
                "weight_free": args.weight_free,
                "mdp_num_partitions": args.mdp_num_partitions,
                "devices_per_partition": args.num_devices // args.mdp_num_partitions,
                "mdp_strategy": args.mdp_strategy,
                "dynamo": args.dynamo or args.weight_free,
                "hw_version": args.hw_version,
                "mxfp6_matmul": args.mxfp6_matmul,
            }
        ),
        flush=True,
    )

    if args.weight_free:
        config.quantization_config = None
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(
            args.model_id,
            config=config,
            cache_dir=args.hf_cache,
            torch_dtype=args.torch_dtype,
            weight_free=True,
            qaic_config=qaic_config,
        )
    else:
        install_partial_fp8_dequant_patch()
        hf_model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            config=config,
            cache_dir=args.hf_cache,
            torch_dtype=args.torch_dtype,
            device_map="cpu",
        ).eval()
        qeff_model = QEFFAutoModelForCausalLM(
            hf_model,
            pretrained_model_name_or_path=args.model_id,
            qaic_config=qaic_config,
        )
    transform_kwargs = {
        "ctx_len": ctx_len,
        "seq_len": args.prefill_seq_len,
        "bs": args.batch_size,
        "num_devices": args.num_devices,
        "qaic_config": qaic_config,
        "num_cores": args.num_cores,
        "prefill_only": True,
    }
    pipeline_transform_kwargs, pipeline_export_kwargs, pipeline_compile_kwargs = build_pipeline_kwargs(
        prefill_seq_len=args.prefill_seq_len,
        mdp_num_partitions=args.mdp_num_partitions,
        mdp_strategy=args.mdp_strategy,
    )
    transform_kwargs.update(pipeline_transform_kwargs)
    qeff_model.transform(**transform_kwargs)

    export_dir = Path(args.export_dir) if args.export_dir is not None else Path(args.qeff_home) / "prefill_export"
    onnx_path = qeff_model.export(
        export_dir=str(export_dir),
        prefill_only=True,
        prefill_seq_len=args.prefill_seq_len,
        export_batch_size=args.batch_size,
        offload_pt_weights=False,
        dynamo=args.dynamo or args.weight_free,
        use_onnx_subfunctions=args.use_onnx_subfunctions,
        kv_cache_prefix=args.kv_cache_prefix,
        **pipeline_export_kwargs,
    )
    print(json.dumps({"event": "export_done", "onnx_path": str(onnx_path)}), flush=True)
    if args.skip_compile:
        print(json.dumps({"event": "skip_compile"}), flush=True)
        return

    base_compile_dir = (
        Path(args.compile_dir)
        if args.compile_dir is not None
        else Path(args.qeff_home) / "prefill_compile"
    )
    compile_dir = (
        base_compile_dir.with_name(f"{base_compile_dir.name}_opstats") if args.opstats else base_compile_dir
    )
    compile_kwargs = {
        "onnx_path": str(onnx_path),
        "compile_dir": str(compile_dir),
        "prefill_seq_len": args.prefill_seq_len,
        "ctx_len": ctx_len,
        "batch_size": args.batch_size,
        "num_devices": args.num_devices,
        "num_cores": args.num_cores,
        "prefill_only": True,
        "offload_pt_weights": False,
        "user_tiled": True,
        "aic_hw_version": args.hw_version,
        "dynamo": args.dynamo or args.weight_free,
        "mxfp6_matmul": args.mxfp6_matmul,
        "use_onnx_subfunctions": args.use_onnx_subfunctions,
        "kv_cache_prefix": args.kv_cache_prefix,
        **pipeline_compile_kwargs,
    }
    compile_context = add_opstats_compile_flags() if args.opstats else nullcontext([])
    with compile_context as profiled_commands:
        qpc_path = qeff_model.compile(**compile_kwargs)
    print(json.dumps({"event": "compile_done", "qpc_path": str(qpc_path)}), flush=True)
    if args.opstats:
        print(
            json.dumps(
                {
                    "event": "opstats_compile",
                    "compile_dir": str(compile_dir),
                    "profiling_compile_command_captured": bool(profiled_commands),
                    "profiling_flags": list(OPSTATS_COMPILE_FLAGS),
                }
            ),
            flush=True,
        )
        generate_opstats(Path(qpc_path), Path(onnx_path), qeff_model, config, args)
    if args.parity_check:
        import gc

        del qeff_model
        if not args.weight_free:
            del hf_model
        gc.collect()
        run_parity_check(
            Path(qpc_path),
            args,
            model_revision=model_revision,
            vocab_size=int(config.vocab_size),
        )


if __name__ == "__main__":
    main()
