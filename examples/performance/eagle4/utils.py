"""Compilation, validation, and inference helpers for dense EAGLE-4."""

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

from QEfficient.generation.eagle4_generation import (
    QAICQwenEagle4Target,
    SessionEagle4Draft,
    TorchEagle4Draft,
    TorchEagle4Target,
    run_eagle4_spd,
)
from QEfficient.transformers.models.eagle4_draft import Eagle4Draft, validate_eagle4_config
from QEfficient.transformers.models.eagle4_draft.modeling_qeff_eagle4 import QEffEagle4Draft


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def build_prompt(tokenizer, prompt):
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="np",
        return_dict=True,
    )
    return np.asarray(encoded["input_ids"], dtype=np.int64)


def validate_benchmark_prompts(cases):
    placeholder = "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH"
    for case in cases:
        prompt = case.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Empty or invalid benchmark prompt: {case.get('task_id')}.")
        if placeholder in prompt.upper():
            raise ValueError(
                f"Unresolved SPEED-Bench placeholder: {case.get('task_id')}. "
                "Reconstruct prompts with the official NVIDIA loader before benchmarking."
            )


def compile_target(arguments):
    from QEfficient import QEFFAutoModelForImageTextToText

    config = AutoConfig.from_pretrained(arguments.target)
    if config.model_type != "qwen3_5":
        raise NotImplementedError("The QAIC target adapter currently supports the dense Qwen3.8/Qwen3.5 family.")
    layer_ids, _ = validate_eagle4_config(AutoConfig.from_pretrained(arguments.draft))
    block_size = arguments.num_draft_tokens + 1
    if block_size < 2 or block_size & (block_size - 1):
        raise ValueError("The Qwen hybrid verification kernel requires num_draft_tokens + 1 to be a power of two.")
    qaic_config = {"target_layer_ids": [index + 1 for index in layer_ids], "eagle4_dlm_repo": arguments.draft}
    model = QEFFAutoModelForImageTextToText.from_pretrained(
        arguments.target,
        dtype="float32",
        kv_offload=True,
        qaic_config=qaic_config,
        ignore_mismatched_sizes=False,
    )
    model.compile(
        compile_dir=str(Path(arguments.output) / "target"),
        prefill_seq_len=arguments.prefill_seq_len,
        ctx_len=arguments.context_length,
        num_cores=arguments.num_cores,
        num_devices=arguments.num_devices,
        mxfp6_matmul=arguments.mxfp6,
        mxint8_kv_cache=arguments.mxint8_kv,
        use_onnx_subfunctions=False,
        split_model_io=True,
        dflash_block_size=block_size,
        prefill_only=True,
        skip_vision=True,
        offload_pt_weights=False,
        mos=1,
    )
    write_json(
        Path(arguments.output) / "target.json",
        {
            "target_checkpoint": arguments.target,
            "draft_checkpoint": arguments.draft,
            "qpc": str(model.lang_model.qpc_path),
            "onnx": str(model.lang_model.onnx_path),
            "block_size": block_size,
            "prefill_seq_len": arguments.prefill_seq_len,
            "context_length": arguments.context_length,
            "target_layer_ids": layer_ids,
            "hf_hidden_state_indices": qaic_config["target_layer_ids"],
            "num_devices": arguments.num_devices,
            "num_cores": arguments.num_cores,
        },
    )


def compile_draft(arguments):
    model = QEffEagle4Draft.from_pretrained(arguments.draft, output_mode=arguments.draft_output_mode)
    onnx_path = model.export(
        export_dir=str(Path(arguments.output) / "draft-onnx"),
        context_length=arguments.context_length,
        sequence_length=arguments.num_draft_tokens + 1,
    )
    qpc_path = None
    if arguments.action == "compile-draft":
        qpc_path = model.compile(
            compile_dir=str(Path(arguments.output) / "draft"),
            context_length=arguments.context_length,
            prefill_seq_len=arguments.prefill_seq_len,
            extend_seq_len=arguments.num_draft_tokens + 1,
            num_devices=arguments.num_devices,
            num_cores=arguments.num_cores,
            mos=1,
            **({"mxfp6_matmul": True} if arguments.mxfp6 else {}),
        )
    write_json(
        Path(arguments.output) / "draft.json",
        {
            "checkpoint": arguments.draft,
            "onnx": str(onnx_path),
            "qpc": str(qpc_path) if qpc_path else None,
            "context_length": arguments.context_length,
            "prefill_seq_len": arguments.prefill_seq_len,
            "extend_seq_len": arguments.num_draft_tokens + 1,
            "output_mode": model.output_mode,
            "num_devices": arguments.num_devices,
            "num_cores": arguments.num_cores,
        },
    )


def compile_baseline(arguments):
    from QEfficient import QEFFAutoModelForImageTextToText

    model = QEFFAutoModelForImageTextToText.from_pretrained(
        arguments.target, dtype="float32", kv_offload=True, ignore_mismatched_sizes=False
    )
    model.compile(
        compile_dir=str(Path(arguments.output) / "baseline"),
        prefill_seq_len=arguments.prefill_seq_len,
        ctx_len=arguments.context_length,
        num_cores=arguments.num_cores,
        num_devices=arguments.num_devices,
        mxfp6_matmul=arguments.mxfp6,
        mxint8_kv_cache=arguments.mxint8_kv,
        use_onnx_subfunctions=False,
        split_model_io=True,
        skip_vision=True,
        offload_pt_weights=False,
        mos=1,
    )
    write_json(
        Path(arguments.output) / "baseline.json",
        {
            "target_checkpoint": arguments.target,
            "qpc": str(model.lang_model.qpc_path),
            "onnx": str(model.lang_model.onnx_path),
            "prefill_seq_len": arguments.prefill_seq_len,
            "context_length": arguments.context_length,
            "num_devices": arguments.num_devices,
            "num_cores": arguments.num_cores,
            "mxfp6_matmul": arguments.mxfp6,
            "mxint8_kv_cache": arguments.mxint8_kv,
            "output": "vocabulary_logits_host_argmax",
        },
    )


def test_cpu(arguments):
    torch.set_num_threads(arguments.cpu_threads)
    tokenizer = AutoTokenizer.from_pretrained(arguments.target)
    prompts = [(prompt, build_prompt(tokenizer, prompt)) for prompt in arguments.prompt]
    draft = Eagle4Draft.from_pretrained(arguments.draft, dtype=torch.float32)
    print("Loaded all 19 official draft tensors.", flush=True)
    target_dtype = torch.bfloat16 if arguments.target_dtype == "bfloat16" else torch.float32
    target_model = AutoModelForImageTextToText.from_pretrained(
        arguments.target,
        dtype=target_dtype,
        attn_implementation="eager",
    ).eval()
    eos = getattr(target_model.generation_config, "eos_token_id", tokenizer.eos_token_id)
    eos = [eos] if isinstance(eos, int) else (eos or [])
    results = []
    for prompt, tokens in prompts:
        baseline_start = time.perf_counter()
        with torch.inference_mode():
            baseline = target_model.generate(
                torch.as_tensor(tokens),
                max_new_tokens=arguments.max_new_tokens,
                do_sample=False,
                eos_token_id=eos or None,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )[0, tokens.shape[1] :].tolist()
        baseline_seconds = time.perf_counter() - baseline_start
        target = TorchEagle4Target(target_model, draft.target_projection(), draft.target_layer_ids)
        drafter = TorchEagle4Draft(draft, arguments.context_length, arguments.prefill_seq_len)
        metrics = run_eagle4_spd(
            tokens,
            target,
            drafter,
            num_draft_tokens=arguments.num_draft_tokens,
            max_new_tokens=arguments.max_new_tokens,
            eos_token_ids=eos,
        )
        result = {
            "prompt": prompt,
            "exact_greedy_match": baseline == metrics.generated_ids,
            "baseline_ids": baseline,
            "eagle4_ids": metrics.generated_ids,
            "text": tokenizer.decode(metrics.generated_ids, skip_special_tokens=True),
            "baseline_seconds": baseline_seconds,
            "metrics": asdict(metrics),
            "acceptance_fraction": metrics.acceptance_fraction,
            "validation_boundary": "Official HF target + official EAGLE-4 draft, CPU PyTorch greedy parity",
        }
        results.append(result)
        print(json.dumps(result, indent=2), flush=True)
        write_json(Path(arguments.output) / "cpu-parity.json", results)
        if not result["exact_greedy_match"]:
            raise AssertionError("Official Qwen3.8 greedy generation and EAGLE-4 SPD diverged.")


def run_qaic(arguments):
    from QEfficient.generation.cloud_infer import QAICInferenceSession

    target_meta = json.loads((Path(arguments.output) / "target.json").read_text())
    draft_meta = json.loads((Path(arguments.output) / "draft.json").read_text())
    config = AutoConfig.from_pretrained(arguments.draft)
    tokenizer = AutoTokenizer.from_pretrained(arguments.target)
    if len(arguments.target_devices) != target_meta["num_devices"]:
        raise ValueError("Target device count must match the compiled QPC.")
    if set(arguments.target_devices) & set(arguments.draft_devices):
        raise ValueError("Target and draft devices must be disjoint.")
    results = []
    for prompt in arguments.prompt:
        tokens = build_prompt(tokenizer, prompt)
        required_context = tokens.shape[1] + arguments.max_new_tokens + target_meta["block_size"]
        if required_context > min(target_meta["context_length"], draft_meta["context_length"]):
            raise ValueError("Request exceeds the compiled target or draft context length.")
        baseline = None
        if arguments.action == "test-qaic":
            baseline_session = QAICInferenceSession(target_meta["qpc"], arguments.target_devices)
            try:
                baseline_target = QAICQwenEagle4Target(
                    baseline_session,
                    block_size=target_meta["block_size"],
                    prefill_seq_len=target_meta["prefill_seq_len"],
                    hidden_size=config.hidden_size,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
                baseline = run_target_greedy(
                    tokens, baseline_target, arguments.max_new_tokens, [tokenizer.eos_token_id]
                )
            finally:
                baseline_session.deactivate()
        target_session = QAICInferenceSession(target_meta["qpc"], arguments.target_devices)
        draft_session = None
        try:
            draft_session = QAICInferenceSession(draft_meta["qpc"], arguments.draft_devices)
            target = QAICQwenEagle4Target(
                target_session,
                block_size=target_meta["block_size"],
                prefill_seq_len=target_meta["prefill_seq_len"],
                hidden_size=config.hidden_size,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            draft = SessionEagle4Draft(
                draft_session,
                config,
                draft_meta["context_length"],
                prefill_seq_len=draft_meta["prefill_seq_len"],
                extend_seq_len=draft_meta["extend_seq_len"],
                attention_context_lengths=draft_meta.get("attention_context_lengths"),
                output_mode=draft_meta.get("output_mode", "all_positions"),
            )
            metrics = run_eagle4_spd(
                tokens,
                target,
                draft,
                num_draft_tokens=target_meta["block_size"] - 1,
                max_new_tokens=arguments.max_new_tokens,
                eos_token_ids=[tokenizer.eos_token_id],
            )
        finally:
            if draft_session is not None:
                draft_session.deactivate()
            target_session.deactivate()
        result = {
            "prompt": prompt,
            "text": tokenizer.decode(metrics.generated_ids, skip_special_tokens=True),
            "metrics": asdict(metrics),
            "acceptance_fraction": metrics.acceptance_fraction,
            "decode_tokens_per_second": metrics.tokens_per_second,
            "target_qpc": target_meta["qpc"],
            "draft_qpc": draft_meta["qpc"],
        }
        if baseline is not None:
            result.update(
                baseline_ids=baseline,
                exact_greedy_match=baseline == metrics.generated_ids,
                validation_boundary="Same quantized target QPC, single-root greedy versus EAGLE-4 SPD",
            )
        results.append(result)
        write_json(Path(arguments.output) / "qaic-result.json", results)
        print(json.dumps(result, indent=2), flush=True)
    if any(result.get("exact_greedy_match") is False for result in results):
        raise AssertionError("QAIC EAGLE-4 output differs from the same target QPC greedy baseline.")


def run_target_greedy(tokens, target, max_new_tokens, eos_token_ids=()):
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative.")
    if max_new_tokens == 0:
        return []
    predictions, _ = target.prefill(tokens)
    generated = [int(predictions[0, -1])]
    while len(generated) < max_new_tokens and generated[-1] not in eos_token_ids:
        root = np.array([[generated[-1]]], dtype=np.int64)
        position = np.array([[tokens.shape[1] + len(generated) - 1]], dtype=np.int64)
        predictions, _ = target.verify(root, position)
        target.commit(root, position, 1)
        generated.append(int(predictions[0, 0]))
    return generated
