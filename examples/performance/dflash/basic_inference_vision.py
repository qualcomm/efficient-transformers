# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""Single-prompt DFlash runner for a VLM text or image prompt."""

import argparse
import os
import sys
import time

import numpy as np
import requests
from PIL import Image
from rich.console import Console
from rich.markup import escape
from transformers import AutoConfig, AutoProcessor, AutoTokenizer
from utils import (
    DEFAULT_TEXT_PROMPT,
    MODEL_MAP,
    HostSelector,
    compile_dflash2_dlm_qpc,
    compile_dflash2_tlm_qpc,
    compile_gemma_vlm_dlm_qpc,
    compile_gemma_vlm_qpcs,
    compile_qwen3vl_vlm_dlm_qpc,
    compile_qwen3vl_vlm_qpcs,
    get_dflash_block_size,
    get_dlm_target_seq_len,
    get_spd_prompt_chunk_size,
    load_spd_session,
    load_spd_sessions,
    read_dflash2_meta,
    resolve_enable_thinking,
    resolve_model_name,
    validate_dlm_target_seq_len,
    validate_spd_decode_specialization,
)

from QEfficient.generation.cloud_infer import QAICInferenceSession
from QEfficient.generation.dflash_generation import (
    build_input_ids_gemma4,
    build_inputs_gemma4,
    run_spd_inference_gemma4,
    run_spd_inference_qwen3_vl,
    run_spd_inference_single,
    run_vision_encoder_gemma4,
)
from QEfficient.utils.logging_utils import QEFFLogger

logger = QEFFLogger.get_logger("INFRA")
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, THIS_DIR)

console = Console()
IMAGE_PROMPT = (
    "The sums of the all the three numbers on each side of the triangle are equal. "
    "Two numbers happened to be stained with ink. How much is the sum of these two numbers?"
    "\n\nSolve the problem carefully. End with the final answer in \\boxed{}."
)
IMAGE_URL = "https://raw.githubusercontent.com/mathllm/MATH-V/a1f5cc3add200c0cd080fad463e500f44ef1fb41/images/8.jpg"


def parse_device_list(value):
    return [int(device) for device in value.split(",") if device.strip()]


def parse_dflash_method(value):
    normalized = value.lower().replace("_", "-")
    if normalized == "dflash":
        return "dflash"
    if normalized in {"dflash2", "dflash-2"}:
        return "dflash-2"
    raise argparse.ArgumentTypeError("--dflash-method must be dflash or dflash-2")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dflash-method",
        type=parse_dflash_method,
        default=None,
        metavar="{dflash,dflash-2}",
        help="Draft technique (default: detected from the draft checkpoint; dflash2 is an alias).",
    )
    parser.add_argument(
        "--model_name",
        default="gemma-4-31B-it",
        type=resolve_model_name,
        help=f"VLM name or full HF repo path. Supported: {', '.join(MODEL_MAP.keys())}",
    )
    parser.add_argument("--tlm_hf_path", "--target-model", dest="tlm_hf_path", default=None)
    parser.add_argument("--dlm_hf_path", "--draft-model", dest="dlm_hf_path", default=None)
    parser.add_argument("--prompt", default=None, help="Custom text-only prompt unless --image is also supplied.")
    parser.add_argument(
        "--image",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use the default image/question when no --prompt is supplied; --no-image uses the coding prompt.",
    )
    parser.add_argument("--image_url", default=None)
    parser.add_argument("--image_prompt", default=None)
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument(
        "--enable-thinking",
        "--enable_thinking",
        action="store_true",
        default=None,
        help="Override thinking (default: enabled for Qwen3.5-family DFlash, disabled otherwise).",
    )
    thinking.add_argument("--disable-thinking", "--disable_thinking", dest="enable_thinking", action="store_false")
    parser.add_argument("--tlm_qpc", default=None)
    parser.add_argument("--vision_qpc", default=None)
    parser.add_argument("--dlm_qpc", default=None)
    parser.add_argument(
        "--disagg-tlm",
        "--disagg_tlm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Separate TLM prefill/verification QPCs (default: enabled for MoE models).",
    )
    parser.add_argument("--tlm-prefill-qpc", "--tlm_prefill_qpc")
    parser.add_argument("--tlm-prefill-devices", "--tlm_prefill_devices", type=parse_device_list)
    parser.add_argument("--tlm_devices", type=parse_device_list, default=[0, 1, 2, 3])
    parser.add_argument("--dlm_devices", type=parse_device_list, default=[0, 1, 2, 3])
    parser.add_argument("--vision_devices", type=parse_device_list, default=[0, 1, 2, 3])
    parser.add_argument("--tlm_cores", type=int, default=8)
    parser.add_argument("--dlm_cores", type=int, default=8)
    parser.add_argument("--ctx_len", type=int, default=4096)
    parser.add_argument("--prefill_seq_len", type=int, default=128)
    parser.add_argument(
        "--dlm-target-seq-len",
        "--dlm_target_seq_len",
        type=int,
        help="DLM target width (default: prefill_seq_len for new QPCs; compiled width for reused QPCs).",
    )
    parser.add_argument("--generation_len", type=int, default=1800)
    parser.add_argument("--iteration", type=int, default=300)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Requested batch size. QEfficient currently supports batch_size=1 only; higher values fall back to 1.",
    )
    parser.add_argument("--hf_token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--precision", choices=["fp16", "fp6"], default="fp6", help="Model precision")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument(
        "--top-k-selector",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use the DFlash-2 host-side top-k candidate selector.",
    )
    parser.add_argument(
        "--dlm-mxint8-kv-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use MXINT8 retained KV-cache I/O for the DFlash-2 draft.",
    )
    args = parser.parse_args()
    if args.image is None:
        args.image = args.prompt is None
    if args.prompt is None:
        args.prompt = DEFAULT_TEXT_PROMPT
    return args


def _resolve_batch_size(batch_size):
    if batch_size < 1:
        raise ValueError("--batch_size must be at least 1.")
    if batch_size > 1:
        logger.warning(
            "QEfficient currently does not support batch sizes greater than 1. "
            "Falling back to batch_size=1; use vLLM for higher batch sizes."
        )
        return 1
    return batch_size


def _get_mask_token_id(config):
    dflash_config = getattr(config, "dflash_config", None) or config.to_dict().get("dflash_config", {})
    if isinstance(dflash_config, dict):
        mask_token_id = dflash_config.get("mask_token_id", getattr(config, "mask_token_id", None))
    else:
        mask_token_id = dflash_config.mask_token_id
    if mask_token_id is None:
        raise ValueError("Draft config must provide mask_token_id.")
    return mask_token_id


def _dflash2_target_auto_class(config):
    architectures = getattr(config, "architectures", None) or []
    if config.model_type in {"qwen3_5", "qwen3_5_moe", "qwen3_vl"} or any(
        "ConditionalGeneration" in architecture for architecture in architectures
    ):
        return "image_text_to_text"
    return "causal_lm"


def _run_dflash2(args, tlm_repo, dlm_repo, tlm_config, batch_size):
    if args.image and tlm_config.model_type not in {"qwen3_vl", "qwen3_5", "qwen3_5_moe"}:
        raise ValueError("DFlash-2 image inference currently supports Qwen VLM targets only.")
    if args.disagg_tlm or args.tlm_prefill_qpc or args.tlm_prefill_devices:
        raise ValueError("This DFlash-2 example uses a combined TLM QPC; omit the split-TLM options.")
    if args.image and args.tlm_qpc and not args.vision_qpc:
        raise ValueError("Reusing an image-capable TLM requires --vision_qpc as well as --tlm_qpc.")
    if args.image:
        if args.height is not None and args.width is not None and args.height != args.width:
            raise ValueError("The DFlash-2 compile helper requires equal --height and --width.")
        args.height = args.width = args.height or args.width or 448

    meta = read_dflash2_meta(dlm_repo, args.hf_token)
    tlm_qpc = args.tlm_qpc or compile_dflash2_tlm_qpc(
        tlm_repo,
        dlm_repo,
        target_auto_class=_dflash2_target_auto_class(tlm_config),
        prefill_seq_len=args.prefill_seq_len,
        ctx_len=args.ctx_len,
        num_cores=args.tlm_cores,
        num_devices=len(args.tlm_devices),
        vision_num_devices=len(args.vision_devices) if args.image else None,
        block_size=meta.block_size,
        mxfp6_matmul=args.precision == "fp6",
        mxint8_kv_cache=True,
        kv_offload=True,
        lang_only=not args.image,
        image_size=args.height if args.image else 56,
        mos=1,
        node_precision_info=True,
        hf_token=args.hf_token,
    )
    vision_qpc = args.vision_qpc
    if isinstance(tlm_qpc, dict):
        vision_qpc = vision_qpc or tlm_qpc.get("vision_qpc_path")
        tlm_qpc = tlm_qpc.get("lang_prefill_qpc_path") or tlm_qpc["lang_qpc_path"]
    dlm_qpc = args.dlm_qpc or compile_dflash2_dlm_qpc(
        tlm_repo,
        dlm_repo,
        ctx_len=args.ctx_len,
        num_cores=args.dlm_cores,
        num_devices=len(args.dlm_devices),
        block_size=meta.block_size,
        mxfp6_matmul=args.precision == "fp6",
        mxint8_kv_cache=args.dlm_mxint8_kv_cache,
        mos=1,
        emit_selector_hidden=args.top_k_selector and meta.selector_top_k > 1,
        node_precision_info=True,
        hf_token=args.hf_token,
    )
    if args.compile_only:
        print({"tlm_qpc": tlm_qpc, "dlm_qpc": dlm_qpc, "vision_qpc": vision_qpc})
        return None, None, None

    logger.info(f"TLM qpc: {tlm_qpc}")
    logger.info(f"DLM qpc: {dlm_qpc}")
    tokenizer = AutoTokenizer.from_pretrained(tlm_repo, token=args.hf_token, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dlm_session, tlm_session = load_spd_sessions(tlm_qpc, dlm_qpc, args.tlm_devices, args.dlm_devices)
    prompt_chunk_size = get_spd_prompt_chunk_size(tlm_session)
    validate_spd_decode_specialization(tlm_session, meta.block_size)

    selector = None
    if args.top_k_selector and meta.selector_top_k > 1:
        if "selector_hidden" not in dlm_session.output_names:
            raise ValueError("The DFlash-2 DLM QPC must expose selector_hidden for --top-k-selector.")
        selector = HostSelector.from_checkpoint(dlm_repo, meta.selector_top_k)
        dlm_session.set_buffers(
            {"selector_hidden": np.zeros((batch_size, meta.block_size, meta.selector_rank), dtype=np.float32)}
        )

    if args.image:
        processor = AutoProcessor.from_pretrained(tlm_repo, token=args.hf_token, trust_remote_code=True)
        config = AutoConfig.from_pretrained(dlm_repo, token=args.hf_token, trust_remote_code=True)
        metrics, output_extra = _run_qwen3_vl(
            args,
            tokenizer,
            processor,
            tlm_config,
            config,
            dlm_session,
            tlm_session,
            prompt_chunk_size,
            vision_qpc,
            batch_size,
            draft_selector=selector,
        )
        return metrics, output_extra, tokenizer

    messages = [{"role": "user", "content": args.prompt}]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **({} if args.enable_thinking is None else {"enable_thinking": args.enable_thinking}),
    )
    metrics = run_spd_inference_single(
        prompt_text=prompt_text,
        tokenizer=tokenizer,
        dlm_session=dlm_session,
        tlm_session=tlm_session,
        mask_token_id=meta.mask_token_id,
        vocab_size=meta.vocab_size,
        prompt_chunk_size=prompt_chunk_size,
        ctx_len=args.ctx_len,
        block_size=meta.block_size,
        max_iterations=args.iteration,
        hidden_size=meta.hidden_size,
        generation_len=args.generation_len,
        batch_size=batch_size,
        draft_selector=selector,
        hybrid=tlm_config.model_type in {"qwen3_5", "qwen3_5_moe"},
    )
    return metrics, {"vision_encode_time_s": None}, tokenizer


def _run_gemma(
    args,
    tokenizer,
    processor,
    config,
    dlm_session,
    tlm_session,
    prompt_chunk_size,
    vision_qpc,
    batch_size,
):
    input_ids = None
    mm_token_type_ids = None
    vision_embeds = None
    vision_encode_time = None

    if args.image:
        if processor is None:
            raise RuntimeError("--image requires a Gemma processor, which failed to load.")
        if not vision_qpc:
            raise ValueError("--image requires the Gemma vision-encoder QPC.")

        image_url = args.image_url or IMAGE_URL
        user_prompt = args.image_prompt or IMAGE_PROMPT
        image = Image.open(requests.get(image_url, stream=True, timeout=60).raw).convert("RGB")
        input_ids, mm_token_type_ids, processor_inputs = build_inputs_gemma4(
            processor, tokenizer, user_prompt, image=image, enable_thinking=args.enable_thinking
        )
        logger.info(f"Image: {image_url}")
        vision_devices = args.vision_devices if args.vision_devices is not None else args.tlm_devices
        vision_session = QAICInferenceSession(vision_qpc, vision_devices)
        vision_start = time.perf_counter()
        vision_embeds = run_vision_encoder_gemma4(vision_session, processor_inputs)
        vision_encode_time = time.perf_counter() - vision_start
        if vision_embeds is None:
            raise RuntimeError("Vision QPC produced no vision_embeds.")
        if "vision_embeds" not in tlm_session.input_names:
            raise ValueError("The supplied Gemma TLM QPC was compiled without the vision path.")
        prompt_text = ""
        logger.info(f"Prompt: {user_prompt} (prompt_len={input_ids.shape[1]})")
    elif processor is not None:
        input_ids = build_input_ids_gemma4(processor, tokenizer, args.prompt, enable_thinking=args.enable_thinking)
        prompt_text = ""
        logger.info(f"Input: {args.prompt[:120].strip()} (prompt_len={input_ids.shape[1]})")
    else:
        messages = [{"role": "user", "content": args.prompt}]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **({} if args.enable_thinking is None else {"enable_thinking": args.enable_thinking}),
        )
        logger.info(f"Input: {args.prompt[:120].strip()}")

    metrics = run_spd_inference_gemma4(
        prompt_text=prompt_text,
        tokenizer=tokenizer,
        dlm_session=dlm_session,
        tlm_session=tlm_session,
        mask_token_id=_get_mask_token_id(config),
        vocab_size=config.vocab_size,
        prompt_chunk_size=prompt_chunk_size,
        ctx_len=args.ctx_len,
        block_size=get_dflash_block_size(config),
        max_iterations=args.iteration,
        hidden_size=config.hidden_size,
        generation_len=args.generation_len,
        input_ids=input_ids,
        mm_token_type_ids=mm_token_type_ids,
        vision_embeds=vision_embeds,
        batch_size=batch_size,
    )
    return metrics, {"vision_encode_time_s": vision_encode_time}


def _run_qwen3_vl(
    args,
    tokenizer,
    processor,
    tlm_config,
    config,
    dlm_session,
    tlm_session,
    prompt_chunk_size,
    vision_qpc,
    batch_size,
    tlm_prefill_session=None,
    draft_selector=None,
):
    if processor is None:
        raise RuntimeError("Qwen3-VL requires a processor, which failed to load.")

    image = None
    vision_session = None
    if args.image:
        if not vision_qpc:
            raise ValueError("--image requires the Qwen3-VL vision-encoder QPC.")
        image_url = args.image_url or IMAGE_URL
        logger.info(f"Image: {image_url}")
        image = Image.open(requests.get(image_url, stream=True, timeout=60).raw).convert("RGB")
        vision_devices = args.vision_devices if args.vision_devices is not None else args.tlm_devices
        vision_session = QAICInferenceSession(vision_qpc, vision_devices)
        prompt_text = args.image_prompt or IMAGE_PROMPT
    else:
        prompt_text = args.prompt
    logger.info(f"Prompt: {prompt_text[:120].strip()}")

    metrics = run_spd_inference_qwen3_vl(
        prompt_text=prompt_text,
        tokenizer=tokenizer,
        processor=processor,
        tlm_config=tlm_config,
        dlm_session=dlm_session,
        tlm_session=tlm_session,
        mask_token_id=_get_mask_token_id(config),
        vocab_size=config.vocab_size,
        prompt_chunk_size=prompt_chunk_size,
        ctx_len=args.ctx_len,
        block_size=get_dflash_block_size(config),
        max_iterations=args.iteration,
        hidden_size=config.hidden_size,
        generation_len=args.generation_len,
        image=image,
        vision_session=vision_session,
        compiled_height=args.height if args.height is not None else 354,
        compiled_width=args.width if args.width is not None else 536,
        batch_size=batch_size,
        tlm_prefill_session=tlm_prefill_session,
        enable_thinking=args.enable_thinking,
        draft_selector=draft_selector,
    )
    return metrics, {"vision_encode_time_s": metrics.vision_prefill_time if args.image else None}


def _print_results(tokenizer, metrics, output_extra, target_model_type):
    output_parts = ["Output: "]
    for token_id, source in zip(metrics.generated_ids, metrics.generated_sources):
        text = escape(tokenizer.decode([token_id], skip_special_tokens=True))
        output_parts.append(f"[blue]{text}[/blue]" if source == "dlm" else f"[white]{text}[/white]")
    console.print("".join(output_parts))

    width = 46
    print("\n" + "=" * width)
    print("  SPD Inference — Metrics")
    print("=" * width)
    print(f"  {'Acceptance Rate (tok/iter)':<30} {metrics.acceptance_rate():>6.2f}")
    print(f"  {'DLM Throughput  (tok/s)':<30} {metrics.dlm_tok_rate():>6.1f}")
    if target_model_type in {"qwen3_5", "qwen3_5_moe"}:
        round_rate = metrics.num_total_iters / metrics.tlm_decode_time if metrics.tlm_decode_time > 0 else 0.0
        print(f"  {'TLM Rounds (round/s)':<30} {round_rate:>6.1f}")
    else:
        print(f"  {'TLM Throughput  (tok/s)':<30} {metrics.tlm_tok_rate():>6.1f}")
    if metrics.tlm_decode_time > 0 and metrics.num_total_iters > 0:
        label = (
            "TLM Replay+Verify (s/call)" if target_model_type in {"qwen3_5", "qwen3_5_moe"} else "TLM Verify (s/call)"
        )
        print(f"  {label:<30} {metrics.tlm_decode_time / metrics.num_total_iters:>8.4f}")
        verified_rate = metrics.block_size * metrics.num_total_iters / metrics.tlm_decode_time
        print(f"  {'TLM Verified positions/s':<30} {verified_rate:>6.1f}")
    wall_speed = metrics.total_generated_tokens / metrics.decode_wall_time if metrics.decode_wall_time else 0.0
    print(f"  {'SPD Wall Speed (tok/s)':<30} {wall_speed:>6.1f}")
    print(f"  {'SPD Model-call Speed (tok/s)':<30} {metrics.spd_tok_rate():>6.1f}")
    print(f"  {'Generated tokens':<30} {metrics.total_generated_tokens:>6}")
    print(f"  {'Iterations':<30} {metrics.num_total_iters:>6}")
    print(f"  {'Prefill time (s)':<30} {metrics.total_prefill_time:>6.3f}")
    if output_extra["vision_encode_time_s"] is not None:
        print(f"  {'Vision Encode (s)':<30} {output_extra['vision_encode_time_s']:>6.3f}")
    print("=" * width + "\n")


def main():
    args = parse_args()
    batch_size = _resolve_batch_size(args.batch_size)
    if not args.image and not args.prompt:
        raise ValueError("Provide --prompt for text mode, or --image for image mode.")

    tlm_repo_default, dlm_repo_default = MODEL_MAP[args.model_name]
    tlm_repo = args.tlm_hf_path or tlm_repo_default
    dlm_repo = args.dlm_hf_path or dlm_repo_default
    if tlm_repo is None:
        raise ValueError(f"No default TLM HF path for '{args.model_name}'. Pass --tlm_hf_path.")

    tlm_config = AutoConfig.from_pretrained(tlm_repo, trust_remote_code=True, token=args.hf_token)
    config = AutoConfig.from_pretrained(dlm_repo, token=args.hf_token, trust_remote_code=True)
    detected_method = "dflash-2" if "DFlash2DraftModel" in (getattr(config, "architectures", None) or []) else "dflash"
    if args.dflash_method is not None and args.dflash_method != detected_method:
        raise ValueError(f"The draft checkpoint uses {detected_method}; select --dflash-method {detected_method}.")
    args.dflash_method = detected_method
    args.enable_thinking = resolve_enable_thinking(tlm_config, config, args.enable_thinking)
    logger.info(f"Thinking: {args.enable_thinking}")
    logger.info(f"Draft technique: {args.dflash_method}")
    if args.dflash_method == "dflash-2":
        metrics, output_extra, tokenizer = _run_dflash2(args, tlm_repo, dlm_repo, tlm_config, batch_size)
        if not args.compile_only:
            _print_results(tokenizer, metrics, output_extra, tlm_config.model_type)
        return

    get_dlm_target_seq_len(get_dflash_block_size(config), args.prefill_seq_len, args.dlm_target_seq_len)
    is_qwen3vl = tlm_config.model_type in {"qwen3_vl", "qwen3_5", "qwen3_5_moe"}
    if args.disagg_tlm is None:
        args.disagg_tlm = tlm_config.model_type == "qwen3_5_moe"
    if args.disagg_tlm and tlm_config.model_type != "qwen3_5_moe":
        raise ValueError("Split VLM TLM is currently supported for Qwen3.5-MoE only.")
    if args.tlm_qpc and args.disagg_tlm and not args.tlm_prefill_qpc:
        raise ValueError("Split TLM requires --tlm-prefill-qpc as well as --tlm_qpc, or use --no-disagg-tlm.")
    if args.tlm_prefill_qpc and not args.disagg_tlm:
        raise ValueError("--tlm-prefill-qpc requires --disagg-tlm.")
    if args.tlm_prefill_qpc and not args.tlm_qpc:
        raise ValueError("Provide both --tlm-prefill-qpc and --tlm_qpc to reuse a split TLM pair.")
    if args.tlm_prefill_devices and len(args.tlm_prefill_devices) != len(args.tlm_devices):
        raise ValueError("Split TLM prefill and verification device groups must have the same device count.")

    if args.tlm_qpc and args.vision_qpc:
        tlm_qpc, vision_qpc = args.tlm_qpc, args.vision_qpc
    else:
        if args.tlm_qpc or args.vision_qpc:
            logger.info("Both --tlm_qpc and --vision_qpc are required to skip the VLM build; rebuilding both.")
        compile_vlm = compile_qwen3vl_vlm_qpcs if is_qwen3vl else compile_gemma_vlm_qpcs
        compile_kwargs = {
            "prefill_seq_len": args.prefill_seq_len,
            "ctx_len": args.ctx_len,
            "num_cores": args.tlm_cores,
            "num_devices": len(args.tlm_devices),
            "hf_token": args.hf_token,
        }
        if is_qwen3vl:
            compile_kwargs.update({"height": args.height, "width": args.width, "disagg_tlm": args.disagg_tlm})
        tlm_qpc, vision_qpc = compile_vlm(tlm_repo, dlm_repo, **compile_kwargs)
        if args.disagg_tlm:
            args.tlm_prefill_qpc, tlm_qpc = tlm_qpc["prefill"], tlm_qpc["decode"]

    if args.dlm_qpc:
        dlm_qpc = args.dlm_qpc
    else:
        compile_dlm = compile_qwen3vl_vlm_dlm_qpc if is_qwen3vl else compile_gemma_vlm_dlm_qpc
        dlm_qpc = compile_dlm(
            tlm_repo,
            dlm_repo,
            prefill_seq_len=args.prefill_seq_len,
            target_seq_len=args.dlm_target_seq_len,
            ctx_len=args.ctx_len,
            num_cores=args.dlm_cores,
            num_devices=len(args.dlm_devices),
            hf_token=args.hf_token,
        )

    logger.info(f"TLM lang qpc: {tlm_qpc}")
    if args.disagg_tlm:
        logger.info(f"TLM prefill qpc: {args.tlm_prefill_qpc}")
    logger.info(f"Vision qpc: {vision_qpc}")
    logger.info(f"DLM qpc: {dlm_qpc}")

    tokenizer = AutoTokenizer.from_pretrained(tlm_repo, token=args.hf_token, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    try:
        processor = AutoProcessor.from_pretrained(tlm_repo, token=args.hf_token, trust_remote_code=True)
    except Exception as error:  # noqa: BLE001
        processor = None
        logger.warning(f"No processor for {tlm_repo} ({error}); using tokenizer template.")

    dlm_session, tlm_session = load_spd_sessions(tlm_qpc, dlm_qpc, args.tlm_devices, args.dlm_devices)
    tlm_prefill_session = (
        load_spd_session(args.tlm_prefill_qpc, args.tlm_prefill_devices or args.tlm_devices)
        if args.disagg_tlm
        else None
    )
    prompt_chunk_size = get_spd_prompt_chunk_size(tlm_prefill_session or tlm_session)
    target_decode_length = get_dflash_block_size(config)
    validate_spd_decode_specialization(tlm_session, target_decode_length)
    validate_dlm_target_seq_len(dlm_session, target_decode_length, prompt_chunk_size, args.dlm_target_seq_len)

    if is_qwen3vl:
        metrics, output_extra = _run_qwen3_vl(
            args,
            tokenizer,
            processor,
            tlm_config,
            config,
            dlm_session,
            tlm_session,
            prompt_chunk_size,
            vision_qpc,
            batch_size,
            tlm_prefill_session,
        )
    else:
        metrics, output_extra = _run_gemma(
            args,
            tokenizer,
            processor,
            config,
            dlm_session,
            tlm_session,
            prompt_chunk_size,
            vision_qpc,
            batch_size,
        )

    _print_results(tokenizer, metrics, output_extra, tlm_config.model_type)


if __name__ == "__main__":
    main()
