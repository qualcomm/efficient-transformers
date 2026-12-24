# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""Compare greedy HF logits with each QPC prefill/decode token for DeepSeek V4."""

import argparse
import os
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

DEFAULT_MODEL_ID = "deepseek-ai/DeepSeek-V4-Flash"
DEFAULT_HF_CACHE = "/home/abhishek/.cache/huggingface/hub"
DEFAULT_QPC_PATH = "/data/abhishek/deepseekv4_6l_2dev_decode_bf16_20261222/compile/qpc-f6a49cfc30d5bed6/qpc"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--hf-cache", type=Path, default=Path(DEFAULT_HF_CACHE))
    parser.add_argument("--qpc-path", type=Path, default=Path(DEFAULT_QPC_PATH))
    parser.add_argument("--device-group", type=lambda value: [int(item) for item in value.split(",")], default=[0, 1])
    parser.add_argument("--num-hidden-layers", type=int, default=6)
    parser.add_argument("--prompt", default="Hello, how are you?")
    parser.add_argument("--generation-len", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["HF_HUB_CACHE"] = str(args.hf_cache)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    config = AutoConfig.from_pretrained(args.model_id, cache_dir=args.hf_cache, local_files_only=True)
    config.num_hidden_layers = args.num_hidden_layers
    config.layer_types = config.layer_types[: args.num_hidden_layers]
    config.mlp_layer_types = config.mlp_layer_types[: args.num_hidden_layers]
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        config=config,
        cache_dir=args.hf_cache,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=args.hf_cache, local_files_only=True)
    state = {"cache": DynamicCache(config=config)}

    from QEfficient.generation.cloud_infer import QAICInferenceSession
    from QEfficient.generation.text_generation_inference import cloud_ai_100_exec_kv

    original_run = QAICInferenceSession.run

    def compare_run(session, inputs):
        outputs = original_run(session, inputs)
        current_ids = torch.as_tensor(inputs["input_ids"], dtype=torch.long)
        position_ids = torch.as_tensor(inputs["position_ids"], dtype=torch.long)
        position = int(position_ids.reshape(-1)[-1])
        with torch.inference_mode():
            reference = model(
                input_ids=current_ids,
                position_ids=position_ids,
                attention_mask=torch.ones((1, position + 1), dtype=torch.long),
                past_key_values=state["cache"],
                use_cache=True,
                return_dict=True,
            )
        state["cache"] = reference.past_key_values
        hf_logits = reference.logits[:, -1].float()
        qpc_logits = torch.as_tensor(outputs["logits"][:, -1]).float()
        difference = (qpc_logits - hf_logits).abs()
        hf_top = torch.topk(hf_logits, k=5, dim=-1)
        qpc_top = torch.topk(qpc_logits, k=5, dim=-1)
        print(
            f"position={position} input={current_ids.tolist()} "
            f"hf_top5={hf_top.indices[0].tolist()} qpc_top5={qpc_top.indices[0].tolist()} "
            f"hf_top1={int(hf_top.indices[0, 0])} qpc_top1={int(qpc_top.indices[0, 0])} "
            f"mad={difference.mean().item():.6g} max_abs={difference.max().item():.6g}",
            flush=True,
        )
        return outputs

    QAICInferenceSession.run = compare_run
    try:
        info = cloud_ai_100_exec_kv(
            tokenizer=tokenizer,
            qpc_path=str(args.qpc_path),
            prompt=[args.prompt],
            device_ids=args.device_group,
            generation_len=args.generation_len,
            stream=False,
        )
    finally:
        QAICInferenceSession.run = original_run

    print("generated_ids:", info.generated_ids[0][0][: args.generation_len].tolist())


if __name__ == "__main__":
    main()
