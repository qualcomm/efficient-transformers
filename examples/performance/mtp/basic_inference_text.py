# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""MTP speculative decoding of a Gemma4 target with its assistant drafter, for a single text prompt."""

import argparse

from transformers import AutoConfig, AutoProcessor, GenerationConfig

from QEfficient import QEFFAutoModelForImageTextToText, QEFFAutoModelForMTPDraft
from QEfficient.generation.cloud_infer import QAICInferenceSession
from QEfficient.generation.dflash_generation import build_input_ids_gemma4
from QEfficient.generation.mtp_generation import run_spd_inference_mtp
from QEfficient.utils.logging_utils import QEFFLogger

logger = QEFFLogger.get_logger("INFRA")


def parse_device_list(value):
    return [int(device) for device in value.split(",") if device.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tlm_hf_path", "--target-model", dest="tlm_hf_path", default="google/gemma-4-e2b-it", help="Target (TLM)."
    )
    parser.add_argument(
        "--dlm_hf_path",
        "--draft-model",
        dest="dlm_hf_path",
        default="google/gemma-4-e2b-it-assistant",
        help="The target's assistant drafter (DLM).",
    )
    parser.add_argument("--prompt", default="Write a code for matrix matrix multiplication.")
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument(
        "--enable-thinking",
        "--enable_thinking",
        action="store_true",
        default=None,
        help="Enable thinking when supported; default: model chat-template setting.",
    )
    thinking.add_argument("--disable-thinking", "--disable_thinking", dest="enable_thinking", action="store_false")
    parser.add_argument("--num_speculative_tokens", type=int, default=7, help="Draft tokens per iteration.")
    parser.add_argument("--prefill_seq_len", type=int, default=128, help="Prompt chunk size of the TLM.")
    parser.add_argument("--ctx_len", type=int, default=2048)
    parser.add_argument("--generation_len", type=int, default=400)
    parser.add_argument("--tlm_devices", type=parse_device_list, default=[0])
    parser.add_argument("--dlm_devices", type=parse_device_list, default=[1])
    parser.add_argument("--tlm_cores", type=int, default=16)
    parser.add_argument("--dlm_cores", type=int, default=16)
    parser.add_argument(
        "--precision", choices=["fp16", "mxfp6"], default="mxfp6", help="Weight precision of both QPCs."
    )
    parser.add_argument(
        "--mxint8-kv-cache",
        "--mxint8_kv_cache",
        dest="mxint8_kv_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="MXINT8 KV cache for the target; the drafter is compiled to read it as-is.",
    )
    parser.add_argument("--tlm_qpc", help="Reuse a compiled target QPC.")
    parser.add_argument("--dlm_qpc", help="Reuse a compiled drafter QPC.")
    parser.add_argument("--compile-only", action="store_true")
    return parser.parse_args()


def compile_tlm(args):
    """The target verifies ``num_speculative_tokens + 1`` tokens per call and exposes the KV the drafter reads."""
    model = QEFFAutoModelForImageTextToText.from_pretrained(
        args.tlm_hf_path,
        config=AutoConfig.from_pretrained(args.tlm_hf_path),
        dtype="float32",
        kv_offload=True,
        ignore_mismatched_sizes=True,
        qaic_config={"mtp_tlm": True},
    )
    qpc = model.compile(
        prefill_seq_len=args.prefill_seq_len,
        num_speculative_tokens=args.num_speculative_tokens,
        ctx_len=args.ctx_len,
        num_cores=args.tlm_cores,
        num_devices=len(args.tlm_devices),
        mxfp6_matmul=args.precision == "mxfp6",
        mxint8_kv_cache=args.mxint8_kv_cache,
        aic_enable_depth_first=True,
        mos=1,
        use_onnx_subfunctions=True,
        split_model_io=True,
        batch_size=1,
        node_precision_info=True,
        skip_vision=True,
    )
    return str(qpc["lang_qpc_path"])


def compile_dlm(args):
    """The drafter reads the target's retained KV, so ctx_len, prefill chunk, speculation depth and KV precision
    must match the target's."""
    drafter = QEFFAutoModelForMTPDraft.from_pretrained(args.dlm_hf_path, qaic_config={"mtp_tlm_repo": args.tlm_hf_path})
    return str(
        drafter.compile(
            batch_size=1,
            ctx_len=args.ctx_len,
            prefill_seq_len=args.prefill_seq_len,
            num_speculative_tokens=args.num_speculative_tokens,
            num_cores=args.dlm_cores,
            num_devices=len(args.dlm_devices),
            mxfp6_matmul=args.precision == "mxfp6",
            mxint8_kv_cache=args.mxint8_kv_cache,
        )
    )


def main():
    args = parse_args()
    tlm_qpc = args.tlm_qpc or compile_tlm(args)
    dlm_qpc = args.dlm_qpc or compile_dlm(args)
    if args.compile_only:
        print({"tlm_qpc": tlm_qpc, "dlm_qpc": dlm_qpc})
        return

    processor = AutoProcessor.from_pretrained(args.tlm_hf_path)
    tokenizer = processor.tokenizer
    input_ids = build_input_ids_gemma4(processor, tokenizer, args.prompt, enable_thinking=args.enable_thinking)
    tlm_session = QAICInferenceSession(tlm_qpc, args.tlm_devices)
    dlm_session = QAICInferenceSession(dlm_qpc, args.dlm_devices)

    config = AutoConfig.from_pretrained(args.tlm_hf_path)
    metrics = run_spd_inference_mtp(
        tlm_session,
        dlm_session,
        input_ids,
        layer_types=config.text_config.layer_types,
        num_speculative_tokens=args.num_speculative_tokens,
        generation_len=args.generation_len,
        eos_token_ids=_eos_token_ids(args.tlm_hf_path, tokenizer),
        pad_token_id=tokenizer.pad_token_id,
    )
    print_generation(metrics, tokenizer, args)


def print_generation(metrics, tokenizer, args):
    """Print the text (tokens accepted from the drafter in blue, tokens produced by the target in black), then the
    speculation metrics."""
    for token_id, source in zip(metrics.generated_ids, metrics.generated_sources):
        print(("\033[34m" if source == "dlm" else "\033[0m") + tokenizer.decode(token_id), end="")
    print("\033[0m")

    k = args.num_speculative_tokens
    # DLM speed: drafted tokens per second of drafter calls. TLM speed: verification calls per second, i.e. the
    # target's tokens/s if every draft were rejected. e2e: generated tokens per second from prefill to the last token.
    dlm_speed = k * metrics.num_total_iters / metrics.dlm_decode_time if metrics.dlm_decode_time else 0.0
    tlm_speed = metrics.num_total_iters / metrics.tlm_decode_time if metrics.tlm_decode_time else 0.0
    e2e_time = metrics.total_prefill_time + metrics.decode_wall_time
    e2e_speed = metrics.total_generated_tokens / e2e_time if e2e_time else 0.0
    print(f"{args.tlm_hf_path} (TLM devices {args.tlm_devices}) + {args.dlm_hf_path} (DLM devices {args.dlm_devices})")
    print(
        f"  DLM speed:              {dlm_speed:7.1f} tok/s ({1e3 / dlm_speed if dlm_speed else 0:.2f} ms per draft step)"
    )
    print(
        f"  TLM speed:              {tlm_speed:7.1f} tok/s ({1e3 / tlm_speed if tlm_speed else 0:.1f} ms per "
        f"{k + 1}-token verification)"
    )
    print(f"  Accepted per iteration: {metrics.acceptance_rate():7.2f} of {k}")
    print(
        f"  e2e speed:              {e2e_speed:7.1f} tok/s ({metrics.total_generated_tokens} tokens in {e2e_time:.2f} s, "
        f"{metrics.num_total_iters} iterations, prefill {metrics.total_prefill_time:.2f} s)"
    )


def _eos_token_ids(model_id, tokenizer):
    eos = GenerationConfig.from_pretrained(model_id).eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    return eos or ([tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else [])


if __name__ == "__main__":
    main()
