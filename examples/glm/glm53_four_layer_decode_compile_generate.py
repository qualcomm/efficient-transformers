#!/usr/bin/env python3
# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""Run a configurable GLM-5.3 decode-only export, compile, and generation experiment."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "zai-org/GLM-5.3"
DEFAULT_HF_CACHE = "/home/huggingface_hub"
DEFAULT_QEFF_HOME = "/home/ochougul/efficient-transformers/artifacts/glm53_decode_only"

ATTENTION_PRESETS = {
    "baseline": {},
    "dense": {
        "blocking_mode": "none",
        "mla_absorption": {"absorption": False, "online": False, "cache_compressed": True},
    },
    "dense_offline": {
        "blocking_mode": "none",
        "mla_absorption": {"absorption": True, "online": False, "cache_compressed": True},
    },
    "dense_online": {
        "blocking_mode": "none",
        "mla_absorption": {"absorption": True, "online": True, "cache_compressed": True},
    },
    "dense_parallel": {
        "blocking_mode": "par",
        "num_kv_blocks": 2,
        "par_num_split": 16,
        "mla_absorption": {"absorption": True, "online": False, "cache_compressed": True},
    },
    "dsa_cp1": {
        "indexer_dp": 1,
        "indexer_cp": 1,
        "indexer_kvp": 1,
        "attn_dp": 1,
        "attn_cp": 1,
        "attn_kvp": 1,
        "indexer_num_blocks": 1,
        "num_cores_per_device": 16,
    },
    "dsa_cp2": {
        "indexer_dp": 1,
        "indexer_cp": 2,
        "indexer_kvp": 1,
        "attn_dp": 1,
        "attn_cp": 2,
        "attn_kvp": 1,
        "indexer_num_blocks": 1,
        "num_cores_per_device": 16,
    },
    "dsa_ts16_smoke": {
        "indexer_dp": 1,
        "indexer_cp": 16,
        "indexer_kvp": 1,
        "attn_dp": 16,
        "attn_cp": 1,
        "attn_kvp": 1,
        "indexer_num_blocks": 16,
        "num_cores_per_device": 16,
    },
    "dsa_ts16_ai200_smoke": {
        "indexer_dp": 1,
        "indexer_cp": 16,
        "indexer_kvp": 1,
        "attn_dp": 16,
        "attn_cp": 1,
        "attn_kvp": 1,
        "indexer_num_blocks": 8,
        "num_cores_per_device": 4,
    },
    "dsa_ts24_smoke": {
        "indexer_dp": 1,
        "indexer_cp": 24,
        "indexer_kvp": 1,
        "attn_dp": 24,
        "attn_cp": 1,
        "attn_kvp": 1,
        "indexer_num_blocks": 12,
        "num_cores_per_device": 4,
    },
}

DEFAULT_RUNTIME_CONFIG = {"batch_size": 1, "ctx_len": 2048 + 128, "num_devices": 1}
PRESET_RUNTIME_DEFAULTS = {
    "dsa_cp2": {"num_devices": 2},
    "dsa_ts16_smoke": {"batch_size": 16, "ctx_len": 4096, "num_devices": 16},
}
DEFAULT_GENERATION_LEN = 32


def install_partial_fp8_dequant_patch(weight_block_size: tuple[int, int] = (128, 128)) -> None:
    """Allow reduced-layer CPU loads when an FP8 scale grid has a partial edge block.

    The real checkpoint is valid, but loading only the first few layers can expose
    a target tensor whose rows are not evenly divisible by the scale grid. This
    pads only for dequantization and slices back to the original weight shape.
    """

    from transformers.integrations import finegrained_fp8

    original_dequantize_one = finegrained_fp8.Fp8Dequantize._dequantize_one
    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)

    def patched_dequantize_one(
        self,
        quantized: torch.Tensor,
        scales: torch.Tensor,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if quantized.dtype == torch.int8 or (fp4_dtype is not None and quantized.dtype == fp4_dtype):
            quantized_fp32 = self._unpack_fp4(quantized)
        else:
            quantized_fp32 = quantized.to(torch.float32)

        rows, cols = quantized_fp32.shape[-2:]
        try:
            scale_rows, scale_cols = scales.shape[-2:]
        except (AttributeError, TypeError, ValueError):
            return original_dequantize_one(self, quantized, scales, output_dtype=output_dtype)

        if rows % scale_rows == 0 and cols % scale_cols == 0:
            return original_dequantize_one(self, quantized, scales, output_dtype=output_dtype)

        block_m, block_n = weight_block_size
        padded_rows = scale_rows * block_m
        padded_cols = scale_cols * block_n
        if (
            padded_rows < rows
            or padded_cols < cols
            or rows <= (scale_rows - 1) * block_m
            or cols <= (scale_cols - 1) * block_n
        ):
            return original_dequantize_one(self, quantized, scales, output_dtype=output_dtype)

        if output_dtype is None:
            output_dtype = (
                scales.dtype if scales.dtype.is_floating_point and scales.element_size() >= 2 else torch.bfloat16
            )

        if scales.dtype == torch.uint8:
            scales_fp32 = (scales.to(torch.float32) - 127.0).exp2()
        else:
            scales_fp32 = scales.to(torch.float32)

        padded = torch.zeros(
            (*quantized_fp32.shape[:-2], padded_rows, padded_cols),
            dtype=torch.float32,
            device=quantized_fp32.device,
        )
        padded[..., :rows, :cols] = quantized_fp32
        dequantized = (
            padded.reshape(-1, scale_rows, block_m, scale_cols, block_n)
            * scales_fp32.reshape(-1, scale_rows, scale_cols).unsqueeze(-1).unsqueeze(2)
        ).reshape(padded.shape)
        return dequantized[..., :rows, :cols].to(output_dtype)

    finegrained_fp8.Fp8Dequantize._dequantize_one = patched_dequantize_one


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--hf-cache", default=DEFAULT_HF_CACHE)
    parser.add_argument("--qeff-home", default=DEFAULT_QEFF_HOME)
    parser.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="Number of transformer layers. Defaults to 4 unless --full-model is set.",
    )
    parser.add_argument(
        "--full-model",
        action="store_true",
        help="Use all transformer layers defined by the model config.",
    )
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--ctx-len", type=int, default=None)
    parser.add_argument("--generation-len", type=int, default=None)
    parser.add_argument("--compile-dir", default=None)
    parser.add_argument("--mxfp6-matmul", action="store_true", help="Compress constant MatMul weights to MXFP6.")
    parser.add_argument("--export-dir", default=None)
    parser.add_argument("--num-cores", type=int, default=16)
    parser.add_argument("--device-id", type=int, nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--opstats", action="store_true", help="Compile with profiling and capture QAIC opstats.")
    parser.add_argument("--opstats-num-iters", type=int, default=3)
    parser.add_argument("--opstats-profile-start-iter", type=int, default=1)
    parser.add_argument("--opstats-num-samples", type=int, default=1)
    parser.add_argument("--opstats-device-list", default=None)
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
        help="Target floating-point dtype for the model and prepared weight-free checkpoint.",
    )
    parser.add_argument("--weight-free", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument(
        "--use-onnx-subfunctions",
        action="store_true",
        help="Preserve ONNX subfunctions during export and compilation.",
    )
    parser.add_argument("--user-tiled", action="store_true")
    parser.add_argument(
        "--static-glm-cache-context",
        action="store_true",
        help="Export GLM retained cache context axes as static dimensions at the configured context length.",
    )
    parser.add_argument("--cache-io-dtype", choices=("float16", "bfloat16", "mxint8"), default=None)
    parser.add_argument(
        "--ffn-blocking-mode",
        choices=("default", "token"),
        default="default",
        help="Routed-expert FFN blocking mode. The default preserves the unblocked graph.",
    )
    parser.add_argument(
        "--ffn-token-block-size",
        type=int,
        default=None,
        help="Token tile size for token FFN blocking.",
    )
    parser.add_argument(
        "--num-weight-blocks",
        type=int,
        default=None,
        help="Split each routed expert's gate/up and down weights into this many decode-BMM blocks.",
    )
    parser.add_argument("--attention-preset", choices=sorted(ATTENTION_PRESETS), default="dsa_cp1")
    parser.add_argument(
        "--attention-qaic-json",
        default=None,
        help="JSON object merged over the selected attention preset.",
    )
    parser.add_argument("--all-attention-configs", action="store_true")
    parser.add_argument("--results-json", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-devices", type=int, default=None)
    parser.add_argument(
        "--mdp-num-partitions",
        type=int,
        default=1,
        help="Pipeline-parallel MDP partitions. Values above one generate a layer-aware MDP configuration.",
    )
    args = parser.parse_args()
    args.torch_dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]
    if args.cache_io_dtype is None:
        args.cache_io_dtype = "bfloat16" if args.dtype == "bfloat16" else "float16"
    return args


def resolve_runtime_dimensions(args: argparse.Namespace) -> tuple[int, int, int, int]:
    runtime_defaults = {**DEFAULT_RUNTIME_CONFIG, **PRESET_RUNTIME_DEFAULTS.get(args.attention_preset, {})}
    batch_size = args.batch_size if args.batch_size is not None else runtime_defaults["batch_size"]
    if getattr(args, "weight_free", False):
        # GLM's weight-free Dynamo graph requires an example batch of at least two.
        batch_size = max(2, batch_size)
    ctx_len = args.ctx_len if args.ctx_len is not None else runtime_defaults["ctx_len"]
    num_devices = args.num_devices if args.num_devices is not None else runtime_defaults["num_devices"]
    generation_len = args.generation_len if args.generation_len is not None else DEFAULT_GENERATION_LEN
    for name, value in {
        "batch_size": batch_size,
        "ctx_len": ctx_len,
        "num_devices": num_devices,
        "generation_len": generation_len,
    }.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}.")
    if args.prompt_len + generation_len > ctx_len:
        raise ValueError("prompt_len + generation_len must not exceed ctx_len.")
    mdp_num_partitions = getattr(args, "mdp_num_partitions", 1)
    if mdp_num_partitions <= 0 or num_devices % mdp_num_partitions:
        raise ValueError("--num-devices must be divisible by a positive --mdp-num-partitions value.")
    return batch_size, ctx_len, num_devices, generation_len


def build_decode_qaic_config(
    attention_preset: str,
    attention_qaic_json: str | None = None,
    num_weight_blocks: int | None = None,
) -> dict[str, Any]:
    """Build decode QAIC config, optionally selecting weight-blocked decode BMM."""
    qaic_config = copy.deepcopy(ATTENTION_PRESETS[attention_preset])
    # Leave the chunk size unset so the library's standard EP packing default applies.
    #qaic_config["moe_config"] = {"flavour": "expert_parallel"}
    if attention_qaic_json:
        qaic_config.update(json.loads(attention_qaic_json))
    if num_weight_blocks is not None:
        qaic_config.setdefault("moe_config", {})["flavour"] = "decode_bmm"
        qaic_config["moe_config"]["num_weight_blocks"] = num_weight_blocks
    return qaic_config


def validate_attention_runtime_dimensions(
    qaic_config: dict[str, Any],
    *,
    batch_size: int,
    context_length: int,
    num_devices: int,
    mdp_num_partitions: int,
    model_topk: int,
) -> None:
    if "indexer_dp" not in qaic_config and "attn_dp" not in qaic_config:
        return
    indexer_dp = int(qaic_config.get("indexer_dp", 1))
    indexer_cp = int(qaic_config.get("indexer_cp", 1))
    attn_dp = int(qaic_config.get("attn_dp", 1))
    attn_cp = int(qaic_config.get("attn_cp", 1))
    num_blocks = int(qaic_config.get("indexer_num_blocks", 1))
    cores = int(qaic_config.get("num_cores_per_device", 1))
    effective_topk = min(model_topk, context_length)
    partition_num_devices = num_devices // mdp_num_partitions
    for name, dp, cp in (("indexer", indexer_dp, indexer_cp), ("attention", attn_dp, attn_cp)):
        if dp * cp != partition_num_devices:
            raise ValueError(f"{name}_dp * {name}_cp must equal devices per MDP partition ({partition_num_devices}).")
        if batch_size % dp:
            raise ValueError(f"batch_size must be divisible by {name}_dp.")
        if context_length % cp:
            raise ValueError(f"context_length must be divisible by {name}_cp.")
    if effective_topk % cores:
        raise ValueError("model index_topk must be divisible by num_cores_per_device.")
    if (context_length // indexer_cp) % (num_blocks * cores):
        raise ValueError("indexer local context must be divisible by indexer_num_blocks * num_cores_per_device.")


def build_exact_length_prompt(tokenizer: Any, prompt_len: int, prompt: str | None) -> tuple[str, torch.Tensor]:
    if prompt is not None:
        tokenized = tokenizer(prompt, return_tensors="pt")
        input_ids = tokenized.input_ids
        if input_ids.shape[1] != prompt_len:
            raise ValueError(f"Provided prompt tokenized to {input_ids.shape[1]} tokens, expected {prompt_len}.")
        return prompt, input_ids

    text = "GLM decode parity"
    for _ in range(512):
        input_ids = tokenizer(text, return_tensors="pt").input_ids
        if input_ids.shape[1] == prompt_len:
            return text, input_ids
        if input_ids.shape[1] > prompt_len:
            candidate = tokenizer.decode(input_ids[0, :prompt_len], skip_special_tokens=False)
            candidate_ids = tokenizer(candidate, return_tensors="pt").input_ids
            if candidate_ids.shape[1] == prompt_len:
                return candidate, candidate_ids
        text += " test"
    raise RuntimeError(f"Could not synthesize a prompt with exactly {prompt_len} tokens.")


def tokens_from_qeff_output(exec_info: Any) -> np.ndarray:
    generated_ids = getattr(exec_info, "generated_ids", None)
    if generated_ids is None:
        raise RuntimeError("QEff generate did not return `generated_ids`.")
    generated_ids = np.asarray(generated_ids)
    if generated_ids.ndim == 3:
        # QEff may return either [batch, 1, sequence] or [1, batch, sequence].
        if generated_ids.shape[1] == 1:
            generated_ids = generated_ids[:, 0, :]
        elif generated_ids.shape[0] == 1:
            generated_ids = generated_ids[0, :, :]
    return generated_ids


def serialize_qeff_perf_metrics(exec_info: Any, batch_size: int) -> dict[str, float | None]:
    """Return JSON-safe QEff generation metrics, including aggregate decode token latency."""
    metrics = getattr(exec_info, "perf_metrics", None)
    if metrics is None:
        return {}

    serialized = {
        field: float(value)
        for field in ("prefill_time", "decode_perf", "total_perf", "total_time")
        if (value := getattr(metrics, field, None)) is not None
    }
    if "decode_perf" in serialized:
        aggregate_decode_perf = serialized["decode_perf"] * batch_size
        serialized["decode_token_latency_ms_per_token"] = (
            1000.0 / aggregate_decode_perf if aggregate_decode_perf > 0 else None
        )
    return serialized


def run_hf_decode_only(model: torch.nn.Module, input_ids: torch.Tensor, generation_len: int) -> torch.Tensor:
    """Run greedy HF generation using only single-token forward passes."""
    past_key_values = None
    outputs = None
    prompt_len = input_ids.shape[1]

    for position in range(prompt_len):
        cache_position = torch.tensor([position], dtype=torch.long)
        outputs = model(
            input_ids=input_ids[:, position : position + 1],
            attention_mask=torch.ones((input_ids.shape[0], position + 1), dtype=torch.long),
            position_ids=cache_position.unsqueeze(0),
            cache_position=cache_position,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values

    if outputs is None:
        raise ValueError("Decode-only HF generation requires at least one prompt token.")

    generated = []
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    for step in range(generation_len):
        generated.append(next_token)
        if step == generation_len - 1:
            break
        position = prompt_len + step
        cache_position = torch.tensor([position], dtype=torch.long)
        outputs = model(
            input_ids=next_token,
            attention_mask=torch.ones((input_ids.shape[0], position + 1), dtype=torch.long),
            position_ids=cache_position.unsqueeze(0),
            cache_position=cache_position,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    return torch.cat((input_ids, *generated), dim=1)


def compile_weight_free_decode_only(
    qeff_model,
    onnx_path: Path,
    compile_dir: Path,
    ctx_len: int,
    batch_size: int,
    num_devices: int,
    num_cores: int,
    cache_io_dtype: str,
    user_tiled: bool,
    use_onnx_subfunctions: bool = False,
    mdp_num_partitions: int = 1,
    enable_opstats: bool = False,
    model_dtype: str = "float32",
    mxfp6_matmul: bool = False,
):
    """Compile the validated single-token GLM weight-free specialization."""
    custom_io = {}
    for layer_idx in range(qeff_model.model.config.num_hidden_layers):
        for cache_name in (f"compressed_kv.{layer_idx}", f"k_pe.{layer_idx}"):
            custom_io[cache_name] = cache_io_dtype
            custom_io[f"{cache_name}_RetainedState"] = cache_io_dtype
    for layer_idx in qeff_model.model.get_indexer_cache_layers(qeff_model.model.config):
        cache_name = f"indexer_key.{layer_idx}"
        custom_io[cache_name] = cache_io_dtype
        custom_io[f"{cache_name}_RetainedState"] = cache_io_dtype

    ###Change back convert to fp16 .  if NO FP16 and go BF16!!!!
    compile_kwargs = {
        "onnx_path": str(onnx_path),
        "compile_dir": str(compile_dir),
        "specializations": [{"_graph_name": "Decode", "batch_size": batch_size, "seq_len": 1, "ctx_len": ctx_len}],
        "prefill_only": False,
        "retained_state": True,
        "convert_to_fp16": False,
        "mxfp6_matmul": mxfp6_matmul,
        "mdp_ts_num_devices": num_devices,
        "aic_num_cores": num_cores,
        "mxfp6_matmul": mxfp6_matmul,
        "mxint8_kv_cache": cache_io_dtype == "mxint8",
        "allow_mxint8_mdp_io": cache_io_dtype == "mxint8",
        "user_tiled": user_tiled,
        "use_onnx_subfunctions": use_onnx_subfunctions,
    }
    if model_dtype != "bfloat16":
        compile_kwargs["convert_to_fp16"] = True
    compile_kwargs["custom_io"] = custom_io
    if mdp_num_partitions > 1:
        compile_kwargs["mdp_num_partitions"] = mdp_num_partitions
    if enable_opstats:
        compile_kwargs.update(
            stats_level=70,
            ddr_stats=True,
            aic_pmu_recipe="KernelUtil",
            aic_perf_metrics=True,
        )
    return qeff_model._compile(**compile_kwargs)


def generate_qaic_runner_scripts(
    qpc_path: Path,
    *,
    ctx_len: int,
    batch_size: int,
    vocab_size: int,
    dtype: str,
    device_ids: list[int] | None,
) -> list[Path]:
    context = {2048: "CL2K", 131072: "CL128K"}.get(ctx_len, f"CL{ctx_len}")
    dtype = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}[dtype]
    tests = {pos: f"posID{pos}" for pos in (2046, 2047) if pos < ctx_len}
    tests[ctx_len - 1] = f"CLminus1_posID{ctx_len - 1}"
    scripts = []
    input_dir = Path(__file__).resolve().parent
    qpc_dir = Path(qpc_path).resolve()
    for position, label in tests.items():
        io_json = input_dir / f"io_glm5.3_pos{position}_s1_b{batch_size}_logits{vocab_size}" / "aic_batch_io.json"
        device_option = f"-D {':'.join(map(str, device_ids))} " if device_ids else ""
        script_path = input_dir / f"run_qaic_runner_{context}_{label}_{dtype}"
        script_path.write_text(
            f'''#!/usr/bin/env bash
set -euo pipefail
QPC_DIR="{qpc_dir}"
RUN_LABEL="glm5p3_{dtype}_{context}_{label}_$(date +%Y%m%d_%H%M%S)"
cd "{input_dir}"
mkdir -p "$RUN_LABEL-stats" "$RUN_LABEL-opstats"
/opt/qti-aic/exec/qaic-runner -vv {device_option}-t "$QPC_DIR" \\
  --aic-batch-json-input "{io_json}" -S 1 -n 20 \\
  --aic-profiling-start-iter 19 --aic-profiling-num-samples 1 \\
  --aic-profiling-type raw_device_stats --aic-profiling-out-dir "$RUN_LABEL-stats" \\
  | tee "$RUN_LABEL.log"
/opt/qti-aic/exec/qaic-opstats --qpc "$QPC_DIR/programqpc.bin" \\
  --input-dir "$RUN_LABEL-stats" --output-dir "$RUN_LABEL-opstats" --summary --trace
''',
            encoding="utf-8",
        )
        script_path.chmod(script_path.stat().st_mode | 0o111)
        scripts.append(script_path)

    return scripts


def run_decode_opstats(
    qpc_path: Path,
    onnx_path: Path,
    *,
    artifact_dir: Path,
    batch_size: int,
    input_ids: torch.Tensor,
    vocab_size: int,
    num_iters: int,
    profile_start_iter: int,
    num_samples: int,
    device_list: str | None = None,
) -> Path:
    """Run QAIC profiling on the decode QPC and generate per-op summaries and traces."""
    import onnx

    model = onnx.load(onnx_path, load_external_data=False)

    def get_value_info(name: str):
        values = [*model.graph.input, *model.graph.output, *model.graph.value_info]
        return next(value for value in values if value.name == name)

    def get_dtype(name: str) -> np.dtype:
        value_info = get_value_info(name)
        elem_type = value_info.type.tensor_type.elem_type
        if elem_type == onnx.TensorProto.BFLOAT16:
            import ml_dtypes

            return np.dtype(ml_dtypes.bfloat16)
        return np.dtype(onnx.helper.tensor_dtype_to_np_dtype(elem_type))

    def get_shape(name: str, fallback: tuple[int, ...]) -> tuple[int, ...]:
        dimensions = get_value_info(name).type.tensor_type.shape.dim
        return tuple(dimension.dim_value or fallback[index] for index, dimension in enumerate(dimensions))

    input_shape = get_shape("input_ids", (batch_size, 1))
    position_shape = get_shape("position_ids", (batch_size, 1))
    output_shape = get_shape("logits", (batch_size, 1, vocab_size))
    input_ids_array = input_ids[:, -input_shape[1] :].detach().cpu().numpy().astype(get_dtype("input_ids"), copy=False)
    if input_ids_array.shape != input_shape:
        raise ValueError(f"Opstats input_ids shape {input_ids_array.shape} does not match ONNX shape {input_shape}.")
    inputs = {
        "input_ids": input_ids_array,
        "position_ids": np.zeros(position_shape, dtype=get_dtype("position_ids")),
    }
    outputs = {"logits": np.zeros(output_shape, dtype=get_dtype("logits"))}

    io_dir = artifact_dir / "opstats_io"
    data_dir = io_dir / "data"
    stats_dir = artifact_dir / "raw_device_stats"
    opstats_dir = artifact_dir / "opstats"
    for directory in (data_dir, stats_dir, opstats_dir):
        directory.mkdir(parents=True, exist_ok=True)

    io_files = []
    for direction, tensors in (("in", inputs), ("out", outputs)):
        for name, array in tensors.items():
            raw_path = data_dir / f"{name}.raw"
            array.tofile(raw_path)
            io_files.append(
                {
                    "path": f"data/{name}.raw",
                    "io-direction": direction,
                    "elem-size": array.itemsize,
                    "map-to": name,
                    "dims": list(array.shape),
                }
            )
    io_json_path = io_dir / "aic_batch_io.json"
    io_json_path.write_text(json.dumps({"IO-files": [io_files]}, indent=2), encoding="utf-8")

    runner_cmd = [
        "/opt/qti-aic/exec/qaic-runner",
        "--datapath-timeout",
        "600000",
        "-vv",
        "-t",
        str(qpc_path),
        "-n",
        str(num_iters),
        "--aic-profiling-type",
        "raw_device_stats",
        "--aic-profiling-start-iter",
        str(profile_start_iter),
        "--aic-profiling-num-samples",
        str(num_samples),
        "--aic-profiling-out-dir",
        str(stats_dir),
        "--aic-batch-json-input",
        str(io_json_path),
    ]
    if device_list is not None:
        runner_cmd.extend(["-D", device_list])
    subprocess.run(runner_cmd, check=True)
    subprocess.run(
        [
            "/opt/qti-aic/exec/qaic-opstats",
            "--qpc",
            str(qpc_path / "programqpc.bin"),
            "--input-dir",
            str(stats_dir),
            "--output-dir",
            str(opstats_dir),
            "--summary",
            "--trace",
        ],
        check=True,
    )
    return opstats_dir


def compare_tokens(hf_tokens: torch.Tensor, qeff_tokens: np.ndarray, prompt_len: int) -> dict[str, Any]:
    hf_np = hf_tokens.detach().cpu().numpy()
    qeff_np = np.asarray(qeff_tokens)
    if qeff_np.ndim == 1:
        qeff_np = qeff_np[None, :]

    comparisons = []
    if qeff_np.shape == hf_np.shape:
        comparisons.append(("full_sequence", hf_np, qeff_np))

    hf_new = hf_np[:, prompt_len:]
    if qeff_np.shape == hf_new.shape:
        comparisons.append(("generated_only", hf_new, qeff_np))
    if qeff_np.ndim == 2 and qeff_np.shape[0] == hf_new.shape[0] and qeff_np.shape[1] >= hf_new.shape[1]:
        comparisons.append(("generated_only_prefix", hf_new, qeff_np[:, : hf_new.shape[1]]))
    if qeff_np.ndim == 2 and qeff_np.shape[0] == hf_np.shape[0] and qeff_np.shape[1] >= hf_np.shape[1]:
        comparisons.append(("full_sequence_prefix", hf_np, qeff_np[:, : hf_np.shape[1]]))

    if not comparisons:
        return {
            "matched": False,
            "mode": "shape_mismatch",
            "hf_shape": list(hf_np.shape),
            "qeff_shape": list(qeff_np.shape),
        }

    mode, lhs, rhs = comparisons[0]
    mismatch = np.argwhere(lhs != rhs)
    result: dict[str, Any] = {
        "matched": mismatch.size == 0,
        "mode": mode,
        "hf_shape": list(hf_np.shape),
        "qeff_shape": list(qeff_np.shape),
    }
    if mismatch.size:
        batch_idx, token_idx = mismatch[0].tolist()
        result.update(
            {
                "first_mismatch": {
                    "batch": batch_idx,
                    "token_index": token_idx,
                    "hf_token": int(lhs[batch_idx, token_idx]),
                    "qeff_token": int(rhs[batch_idx, token_idx]),
                }
            }
        )
    return result


def main() -> None:
    args = parse_args()
    if args.all_attention_configs:
        script_args = [arg for arg in sys.argv[1:] if arg != "--all-attention-configs"]
        for preset in ATTENTION_PRESETS:
            filtered = []
            skip_next = False
            for arg in script_args:
                if skip_next:
                    skip_next = False
                    continue
                if arg == "--attention-preset":
                    skip_next = True
                    continue
                if arg.startswith("--attention-preset="):
                    continue
                filtered.append(arg)
            subprocess.run([sys.executable, __file__, *filtered, "--attention-preset", preset], check=True)
        return
    if args.export_only and not args.weight_free:
        raise ValueError("--export-only is supported only with --weight-free.")
    if args.opstats and not args.weight_free:
        raise ValueError("--opstats currently requires --weight-free.")
    if args.opstats_num_iters < 1 or args.opstats_profile_start_iter < 0 or args.opstats_num_samples < 1:
        raise ValueError("Opstats iteration and sample counts must be positive; profile start may be zero.")
    if args.opstats_profile_start_iter + args.opstats_num_samples > args.opstats_num_iters:
        raise ValueError("--opstats-profile-start-iter plus --opstats-num-samples must not exceed --opstats-num-iters.")
    args.batch_size, args.ctx_len, args.num_devices, generation_len = resolve_runtime_dimensions(args)
    qaic_config = build_decode_qaic_config(
        args.attention_preset,
        args.attention_qaic_json,
        num_weight_blocks=args.num_weight_blocks,
    )
    if args.ffn_token_block_size is not None and args.ffn_token_block_size < 1:
        raise ValueError("--ffn-token-block-size must be a positive integer.")
    if args.num_weight_blocks is not None:
        if args.num_weight_blocks < 1:
            raise ValueError("--num-weight-blocks must be a positive integer.")
        if args.ffn_blocking_mode != "token" or args.ffn_token_block_size is None:
            raise ValueError("--num-weight-blocks requires --ffn-blocking-mode token and --ffn-token-block-size.")
    qaic_config["ffn_blocking_mode"] = args.ffn_blocking_mode
    qaic_config["ffn_token_block_size"] = args.ffn_token_block_size
    os.environ.setdefault("HF_HUB_CACHE", args.hf_cache)
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    os.environ.setdefault("QEFF_HOME", args.qeff_home)
    os.environ.setdefault("QEFF_WF_HOME", str(Path(args.qeff_home) / "weight_free_checkpoints"))

    from QEfficient import QEFFAutoModelForCausalLM

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)

    config = AutoConfig.from_pretrained(args.model_id, cache_dir=args.hf_cache)
    full_num_layers = int(config.num_hidden_layers)
    if args.full_model and args.num_layers is not None:
        raise ValueError("Use either --full-model or --num-layers, not both.")
    args.num_layers = full_num_layers if args.full_model else (args.num_layers if args.num_layers is not None else 4)
    if args.num_layers < 1 or args.num_layers > full_num_layers:
        raise ValueError(
            f"--num-layers must be between 1 and the model's full layer count ({full_num_layers}), "
            f"got {args.num_layers}."
        )
    config.num_hidden_layers = args.num_layers
    config.use_cache = True
    config.torch_dtype = args.torch_dtype
    config.dtype = args.torch_dtype
    validate_attention_runtime_dimensions(
        qaic_config,
        batch_size=args.batch_size,
        context_length=args.ctx_len,
        num_devices=args.num_devices,
        mdp_num_partitions=args.mdp_num_partitions,
        model_topk=int(config.index_topk),
    )
    native_hf_config = copy.deepcopy(config)
    is_dense_validation = args.attention_preset.startswith("dense")
    if is_dense_validation:
        config.layer_types = ["full_attention"] * args.num_layers
        if args.prompt_len + generation_len > native_hf_config.index_topk:
            raise ValueError(
                "Dense-vs-native-DSA validation requires prompt_len + generation_len <= index_topk "
                f"({native_hf_config.index_topk})."
            )
    print(
        json.dumps(
            {
                "event": "config",
                "model_id": args.model_id,
                "num_layers": args.num_layers,
                "dtype": str(args.torch_dtype),
                "prompt_len": args.prompt_len,
                "ctx_len": args.ctx_len,
                "generation_len": generation_len,
                "cache_io_dtype": args.cache_io_dtype,
                "mxfp6_matmul": args.mxfp6_matmul,
                "mdp_num_partitions": args.mdp_num_partitions,
                "qeff_home": os.environ["QEFF_HOME"],
                "attention_preset": args.attention_preset,
                "qaic_config": qaic_config,
                "layer_types": list(config.layer_types[: args.num_layers]),
            }
        ),
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=args.hf_cache)
    prompt, input_ids = build_exact_length_prompt(tokenizer, args.prompt_len, args.prompt)
    input_ids = input_ids.expand(args.batch_size, -1).contiguous()
    attention_mask = torch.ones_like(input_ids)
    print(json.dumps({"event": "prompt", "prompt": prompt, "token_count": int(input_ids.shape[1])}), flush=True)

    hf_model = None
    onnx_path = None
    if args.weight_free:
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(
            args.model_id,
            config=config,
            cache_dir=args.hf_cache,
            torch_dtype=args.torch_dtype,
            weight_free=True,
            qaic_config=qaic_config,
        )
        qeff_model.model.eval()
        qeff_model.transform(
            ctx_len=args.ctx_len,
            seq_len=1,
            bs=args.batch_size,
            num_devices=args.num_devices,
            mdp_num_partitions=args.mdp_num_partitions,
            qaic_config=qaic_config,
            num_cores=args.num_cores,
        )
        print(
            json.dumps({"event": "qeff_initialized", "model_class": qeff_model.model.__class__.__name__}),
            flush=True,
        )
        export_dir = (
            Path(args.export_dir) if args.export_dir is not None else Path(args.qeff_home) / "weight_free_export"
        )
        onnx_path = qeff_model.export(
            export_dir=str(export_dir),
            prefill_only=False,
            offload_pt_weights=False,
            use_onnx_subfunctions=args.use_onnx_subfunctions,
            static_glm_cache_context=args.static_glm_cache_context,
        )
        weight_spec_path = getattr(qeff_model, "weight_spec_path", None)
        weight_spec_path_str = str(weight_spec_path) if weight_spec_path is not None else None
        print(
            json.dumps(
                {
                    "event": "weight_free_export_done",
                    "onnx_path": str(onnx_path),
                    "onnx_exists": Path(onnx_path).is_file(),
                    "weight_spec_path": weight_spec_path_str,
                    "weight_spec_exists": bool(weight_spec_path_str and Path(weight_spec_path_str).is_file()),
                }
            ),
            flush=True,
        )
        if args.export_only:
            return
    else:
        install_partial_fp8_dequant_patch()
        hf_model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            config=native_hf_config,
            cache_dir=args.hf_cache,
            torch_dtype=args.torch_dtype,
            device_map="cpu",
        ).eval()

        qeff_source_model = copy.deepcopy(hf_model).eval()
        qeff_source_model.config.layer_types = list(config.layer_types)
        qeff_model = QEFFAutoModelForCausalLM(
            qeff_source_model,
            pretrained_model_name_or_path=args.model_id,
            qaic_config=qaic_config,
        )
        print(
            json.dumps({"event": "qeff_initialized", "model_class": qeff_model.model.__class__.__name__}),
            flush=True,
        )

    compile_dir = Path(args.compile_dir) if args.compile_dir is not None else Path(args.qeff_home) / "compile"
    print(
        "QAIC_COMPILER_OPTS_UNSUPPORTED before compile:",
        os.environ.get("QAIC_COMPILER_OPTS_UNSUPPORTED"),
        flush=True,
    )
    if args.weight_free:
        qpc_path = compile_weight_free_decode_only(
            qeff_model,
            Path(onnx_path),
            compile_dir,
            args.ctx_len,
            args.batch_size,
            args.num_devices,
            args.num_cores,
            args.cache_io_dtype,
            args.user_tiled,
            args.use_onnx_subfunctions,
            args.mdp_num_partitions,
            args.opstats,
            model_dtype=args.dtype,
            mxfp6_matmul=args.mxfp6_matmul,
        )
    else:
        qpc_path = qeff_model.compile(
            compile_dir=str(compile_dir),
            prefill_seq_len=1,
            ctx_len=args.ctx_len,
            batch_size=args.batch_size,
            num_devices=args.num_devices,
            num_cores=args.num_cores,
            mxfp6_matmul=args.mxfp6_matmul,
            use_onnx_subfunctions=args.use_onnx_subfunctions,
            prefill_only=False,
            offload_pt_weights=False,
        )
    print(
        "QAIC_COMPILER_OPTS_UNSUPPORTED after compile:",
        os.environ.get("QAIC_COMPILER_OPTS_UNSUPPORTED"),
        flush=True,
    )
    print(
        json.dumps({"event": "compile_done", "qpc_path": str(qpc_path), "onnx_path": str(qeff_model.onnx_path)}),
        flush=True,
    )
    runner_scripts = generate_qaic_runner_scripts(
        qpc_path,
        ctx_len=args.ctx_len,
        batch_size=args.batch_size,
        vocab_size=int(config.vocab_size),
        dtype=args.dtype,
        device_ids=args.device_id,
    )
    print(
        json.dumps({"event": "qaic_runner_scripts_generated", "scripts": [str(path) for path in runner_scripts]}),
        flush=True,
    )

    if args.opstats:
        opstats_dir = run_decode_opstats(
            Path(qpc_path),
            Path(onnx_path),
            artifact_dir=Path(args.qeff_home),
            batch_size=args.batch_size,
            input_ids=input_ids,
            vocab_size=int(config.vocab_size),
            num_iters=args.opstats_num_iters,
            profile_start_iter=args.opstats_profile_start_iter,
            num_samples=args.opstats_num_samples,
            device_list=(
                ":".join(str(device_id) for device_id in args.device_id) if args.device_id else args.opstats_device_list
            ),
        )
        print(json.dumps({"event": "opstats_done", "opstats_dir": str(opstats_dir)}), flush=True)

    if args.skip_generate:
        print(json.dumps({"event": "skip_generate"}), flush=True)
        return

    exec_info = qeff_model.generate(
        tokenizer,
        prompts=[prompt] * args.batch_size,
        generation_len=generation_len,
        device_ids=args.device_id,
    )
    qeff_generated = tokens_from_qeff_output(exec_info)
    print(json.dumps({"event": "qeff_generate_done", "shape": list(qeff_generated.shape)}), flush=True)
    perf_metrics = serialize_qeff_perf_metrics(exec_info, args.batch_size)
    print(json.dumps({"event": "qeff_perf_metrics", **perf_metrics}), flush=True)

    if args.weight_free:
        install_partial_fp8_dequant_patch()
        hf_model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            config=native_hf_config,
            cache_dir=args.hf_cache,
            torch_dtype=args.torch_dtype,
            device_map="cpu",
        ).eval()
        hf_generated = run_hf_decode_only(hf_model, input_ids, generation_len)
        print(json.dumps({"event": "hf_decode_only_done", "shape": list(hf_generated.shape)}), flush=True)
    else:
        hf_generated = hf_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=generation_len,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        print(json.dumps({"event": "hf_generate_done", "shape": list(hf_generated.shape)}), flush=True)
    hf_completions = tokenizer.batch_decode(hf_generated[:, args.prompt_len :], skip_special_tokens=True)
    for batch, completion in enumerate(hf_completions):
        print(f"HF batch {batch}: {completion}", flush=True)

    result = {"event": "token_compare", **compare_tokens(hf_generated, qeff_generated, args.prompt_len)}
    print(json.dumps(result), flush=True)
    if args.results_json:
        Path(args.results_json).write_text(
            json.dumps(
                {
                    "model_id": args.model_id,
                    "attention_preset": args.attention_preset,
                    "qaic_config": qaic_config,
                    "cache_io_dtype": args.cache_io_dtype,
                    "mxfp6_matmul": args.mxfp6_matmul,
                    "onnx_path": str(qeff_model.onnx_path),
                    "qpc_path": str(qpc_path),
                    "perf_metrics": perf_metrics,
                    "token_comparison": result,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
