#!/usr/bin/env python3
# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""Export and compile a configurable-depth GLM-5.3 prefill graph for disaggregated serving experiments."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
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
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--skip-compile", action="store_true")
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


def main() -> None:
    args = parse_args()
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

    from QEfficient import QEFFAutoModelForCausalLM

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)

    config = AutoConfig.from_pretrained(args.model_id, cache_dir=args.hf_cache)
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
        offload_pt_weights=False,
        dynamo=args.dynamo or args.weight_free,
        use_onnx_subfunctions=args.use_onnx_subfunctions,
        **pipeline_export_kwargs,
    )
    print(json.dumps({"event": "export_done", "onnx_path": str(onnx_path)}), flush=True)
    if args.skip_compile:
        print(json.dumps({"event": "skip_compile"}), flush=True)
        return

    compile_dir = Path(args.compile_dir) if args.compile_dir is not None else Path(args.qeff_home) / "prefill_compile"
    qpc_path = qeff_model.compile(
        onnx_path=str(onnx_path),
        compile_dir=str(compile_dir),
        prefill_seq_len=args.prefill_seq_len,
        ctx_len=ctx_len,
        batch_size=args.batch_size,
        num_devices=args.num_devices,
        num_cores=args.num_cores,
        prefill_only=True,
        offload_pt_weights=False,
        user_tiled=True,
        aic_hw_version=args.hw_version,
        dynamo=args.dynamo or args.weight_free,
        mxfp6_matmul=args.mxfp6_matmul,
        use_onnx_subfunctions=args.use_onnx_subfunctions,
        **pipeline_compile_kwargs,
    )
    print(json.dumps({"event": "compile_done", "qpc_path": str(qpc_path)}), flush=True)


if __name__ == "__main__":
    main()
