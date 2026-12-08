"""Reproduce HF versus QEff CPU prefill logits differences for DeepSeek V4."""

import argparse
import copy
import gc
import os
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="deepseek-ai/DeepSeek-V4-Flash")
    parser.add_argument("--hf-cache", default="/data/abhishek/hf_cache")
    parser.add_argument("--prompt", default="Hello, how are you?")
    parser.add_argument("--num-hidden-layers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=32)
    return parser.parse_args()


def _truncated_config(config, num_hidden_layers: int):
    config = copy.deepcopy(config)
    config.num_hidden_layers = num_hidden_layers
    config.layer_types = config.layer_types[:num_hidden_layers]
    config.mlp_layer_types = config.mlp_layer_types[:num_hidden_layers]
    return config


def _capture_layers(model):
    outputs = {}
    handles = []

    def save_output(layer_idx):
        def hook(_module, _inputs, output):
            hidden_states = output[0] if isinstance(output, tuple) else output
            outputs[layer_idx] = hidden_states.detach().float().cpu()

        return hook

    for layer_idx, layer in enumerate(model.layers):
        handles.append(layer.register_forward_hook(save_output(layer_idx)))
    return outputs, handles


def _report_differences(label: str, reference: torch.Tensor, actual: torch.Tensor) -> None:
    difference = (reference.float() - actual.float()).abs()
    print(
        f"{label}: shape={tuple(reference.shape)} MAD={difference.mean().item():.10g} "
        f"max_abs={difference.max().item():.10g}"
    )


def main() -> None:
    args = parse_args()
    os.environ["HF_HUB_CACHE"] = args.hf_cache
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=args.hf_cache, local_files_only=True)
    base_config = AutoConfig.from_pretrained(args.model_id, cache_dir=args.hf_cache, local_files_only=True)
    input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids
    position_ids = torch.arange(input_ids.shape[1], dtype=torch.long).unsqueeze(0)
    print(f"prompt={args.prompt!r}")
    print(f"input_ids={input_ids.tolist()} shape={tuple(input_ids.shape)}")

    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        cache_dir=args.hf_cache,
        config=_truncated_config(base_config, args.num_hidden_layers),
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    ).eval().to("cpu")
    hf_layers, hf_handles = _capture_layers(hf_model.model)
    started = time.perf_counter()
    with torch.inference_mode():
        hf_output = hf_model(input_ids=input_ids, position_ids=position_ids, use_cache=False, return_dict=True)
    hf_logits = hf_output.logits[:, -1, :].float().cpu()
    for handle in hf_handles:
        handle.remove()
    print(f"HF prefill seconds={time.perf_counter() - started:.3f}")
    del hf_output, hf_model
    gc.collect()

    from QEfficient import QEFFAutoModelForCausalLM
    from QEfficient.transformers.models.deepseek_v4.modeling_deepseek_v4 import QEffDeepseekV4Cache

    qeff_config = _truncated_config(base_config, args.num_hidden_layers)
    qeff_config.qeff_swa_prefill_only = True
    qeff_config.qeff_csa_prefill_only = True
    qeff_config.qeff_hca_prefill_only = True
    qeff_config.qeff_sliding_folded_row_cache = True
    qeff_config.qeff_sliding_cache_ctx_len = input_ids.shape[1]

    qeff_wrapper = QEFFAutoModelForCausalLM.from_pretrained(
        args.model_id,
        cache_dir=args.hf_cache,
        config=qeff_config,
        local_files_only=True,
        low_cpu_mem_usage=True,
        fp8_retain_weights=True,
    )
    qeff_model = qeff_wrapper.model.to("cpu").eval()
    qeff_layers, qeff_handles = _capture_layers(qeff_model.model)
    cache = QEffDeepseekV4Cache.get_dummy_cache(
        qeff_model.config,
        batch_size=input_ids.shape[0],
        ctx_len=input_ids.shape[1],
        dtype=torch.bfloat16,
        device="cpu",
    )
    started = time.perf_counter()
    with torch.inference_mode():
        qeff_output = qeff_model(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
    qeff_logits = qeff_output.logits[:, -1, :].float().cpu()
    for handle in qeff_handles:
        handle.remove()
    print(f"QEff prefill seconds={time.perf_counter() - started:.3f}")

    for layer_idx in range(args.num_hidden_layers):
        _report_differences(f"layer_{layer_idx}_hidden", hf_layers[layer_idx], qeff_layers[layer_idx])
    _report_differences("first_generated_token_logits", hf_logits, qeff_logits)
    hf_top = hf_logits.argmax(dim=-1)
    qeff_top = qeff_logits.argmax(dim=-1)
    print(f"hf_top1={hf_top.tolist()} qeff_top1={qeff_top.tolist()}")
    print(f"top1_match={torch.equal(hf_top, qeff_top)}")


if __name__ == "__main__":
    main()
