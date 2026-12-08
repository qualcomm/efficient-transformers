#!/usr/bin/env python3
"""HumanEval generation benchmark; generated programs are never executed here."""

import argparse
import gzip
import hashlib
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from transformers import AutoConfig, AutoTokenizer

from examples.performance.eagle4.utils import build_prompt, run_target_greedy, write_json
from QEfficient.generation.cloud_infer import QAICInferenceSession
from QEfficient.generation.eagle4_generation import (
    QAICQwenEagle4Target,
    QAICQwenGreedyTarget,
    SessionEagle4Draft,
    run_eagle4_spd,
)


class MeasuredAdapter:
    def __init__(self, adapter, *, first_extend_is_prefill=False):
        self.adapter = adapter
        self.first_extend_is_prefill = first_extend_is_prefill
        self.timings = {}
        self.replayed_tokens = 0

    def __getattr__(self, name):
        method = getattr(self.adapter, name)
        if name not in {
            "prefill",
            "verify",
            "commit",
            "extend",
            "step",
        }:
            return method

        def measured(*args, **kwargs):
            bucket = name
            if bucket == "extend" and self.first_extend_is_prefill:
                bucket = "prefill"
                self.first_extend_is_prefill = False
            count = 1 if name == "step" else args[0].shape[1]
            if name == "commit":
                count = args[2]
            if bucket == "verify" and hasattr(self.adapter, "replay_positions"):
                self.replayed_tokens += int(np.count_nonzero(self.adapter.replay_positions >= 0))
            started = time.perf_counter()
            result = method(*args, **kwargs)
            elapsed = time.perf_counter() - started
            record = self.timings.setdefault(bucket, {"seconds": 0.0, "calls": 0, "tokens": 0})
            record["seconds"] += elapsed
            record["calls"] += 1
            record["tokens"] += count
            return result

        return measured


def load_problems(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        problems = [json.loads(line) for line in stream if line.strip()]
    if len(problems) != 164 or len({item["task_id"] for item in problems}) != 164:
        raise ValueError("HumanEval requires the complete 164-task source dataset.")
    return sorted(problems, key=lambda item: int(item["task_id"].split("/")[-1]))


def aggregate(rows):
    generated = sum(len(row["generated_ids"]) for row in rows)
    decode_tokens = sum(max(len(row["generated_ids"]) - 1, 0) for row in rows)
    decode_seconds = sum(row["decode_seconds"] for row in rows)
    proposed = sum(row.get("proposed_tokens", 0) for row in rows)
    accepted = sum(row.get("accepted_tokens", 0) for row in rows)
    histories = [row.get("metrics", {}).get("acceptance_history", []) for row in rows]
    rounds = sum(len(history) for history in histories)
    covered_rounds = sum(count > 0 for history in histories for count in history)
    components = {}
    for role in ("tlm", "dlm"):
        totals = {}
        for row in rows:
            for method, record in row.get(role, {}).items():
                total = totals.setdefault(method, {"seconds": 0.0, "calls": 0, "tokens": 0})
                for key in total:
                    total[key] += record[key]
        components[role] = totals
    tlm = components["tlm"].get("verify", {})
    dlm_decode_seconds = sum(components["dlm"].get(method, {}).get("seconds", 0.0) for method in ("step", "extend"))
    dlm_decode_tokens = sum(components["dlm"].get(method, {}).get("tokens", 0) for method in ("step", "extend"))

    def safe_rate(count, seconds):
        return count / seconds if seconds else 0.0

    output_parity_passed = bool(rows) and all(row.get("same_qpc_match", False) for row in rows)
    return {
        "task_count": len(rows),
        "generated_tokens": generated,
        "decode_tokens": decode_tokens,
        "decode_seconds": decode_seconds,
        "decode_tokens_per_second": safe_rate(decode_tokens, decode_seconds),
        "accepted_tokens": accepted,
        "proposed_tokens": proposed,
        "acceptance_percentage": 100 * safe_rate(accepted, proposed),
        "acceptance_denominator": "all proposed draft candidate slots",
        "round_count": rounds,
        "accepted_tokens_per_round": safe_rate(accepted, rounds),
        "acceptance_length_including_target": 1.0 + accepted / rounds if rounds else None,
        "first_draft_coverage_percentage": 100 * safe_rate(covered_rounds, rounds),
        "tlm_valid_decode_positions_per_second": safe_rate(tlm.get("tokens", 0), tlm.get("seconds", 0.0)),
        "dlm_decode_positions_per_second": safe_rate(dlm_decode_tokens, dlm_decode_seconds),
        "tlm_replayed_tokens": sum(row.get("replayed_tokens", 0) for row in rows),
        "component_timings": components,
        "same_qpc_checks": sum("same_qpc_match" in row for row in rows),
        "same_qpc_matches": sum(row.get("same_qpc_match", False) for row in rows),
        "correctness_gate_passed": output_parity_passed,
        "acceptance_comparison_valid": output_parity_passed and rounds > 0 and proposed > 0,
        "nonempty_decoding_tasks": sum(len(row["generated_ids"]) > 1 for row in rows),
        "length_capped_tasks": sum(row["length_capped"] for row in rows),
    }


def run(arguments):
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    samples_path = output / "samples.jsonl"
    if samples_path.exists():
        raise FileExistsError("Choose a new output directory; existing benchmark samples are never overwritten.")
    problems = load_problems(arguments.dataset)[: arguments.limit]
    target_meta = json.loads((Path(arguments.qpcs) / "target.json").read_text())
    draft_meta = json.loads((Path(arguments.qpcs) / "draft.json").read_text())
    speculative = arguments.mode == "spd"
    if "tree_nodes" in target_meta or "tree_nodes" in draft_meta:
        raise ValueError("This benchmark supports normal argmax QPCs, not tree QPCs.")
    depth = arguments.draft_depth or min(7, target_meta["block_size"] - 1)
    if speculative and depth > target_meta["block_size"] - 1:
        raise ValueError("Draft depth exceeds the target verification capacity.")
    baseline_meta = None
    if arguments.mode == "native-greedy":
        baseline_meta = json.loads((Path(arguments.qpcs) / "baseline.json").read_text())
    selected_meta = baseline_meta or target_meta
    if len(arguments.target_devices) != selected_meta["num_devices"]:
        raise ValueError("Target device count must match its QPC.")
    if set(arguments.target_devices) & set(arguments.draft_devices):
        raise ValueError("Target and draft devices must be disjoint.")
    tokenizer = AutoTokenizer.from_pretrained(arguments.target)
    draft_config = AutoConfig.from_pretrained(arguments.draft)
    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "mode": arguments.mode,
        "requested_tasks": len(problems),
        "max_new_tokens": arguments.max_new_tokens,
        "target": arguments.target,
        "draft": arguments.draft,
        "target_qpc": selected_meta,
        "draft_qpc": draft_meta if speculative else None,
        "target_devices": arguments.target_devices,
        "draft_devices": arguments.draft_devices,
        "dataset_sha256": hashlib.sha256(Path(arguments.dataset).read_bytes()).hexdigest(),
        "prompt_format": "QEff DFlash HumanEval instruction, chat template, enable_thinking=False",
        "sampling": "greedy",
        "topk": 1,
        "draft_depth": depth,
        "warmup_runs": arguments.warmup_runs,
        "same_qpc_check_every": arguments.check_every,
        "session_policy": "reuse with explicit zero-state DMA before each independent request",
        "timing_boundary": "host wall time; excludes QPC loading, warmup and cache-reset setup; prefill separate",
        "generated_code_executed": False,
        "require_output_parity": arguments.require_output_parity,
        "reference_samples": arguments.reference_samples,
        "attention_context_lengths": draft_meta.get("attention_context_lengths"),
    }
    references = None
    if arguments.reference_samples:
        reference_path = Path(arguments.reference_samples)
        reference_manifest = json.loads((reference_path.parent / "manifest.json").read_text())
        for key in ("dataset_sha256", "prompt_format", "sampling", "max_new_tokens", "target"):
            if reference_manifest[key] != manifest[key]:
                raise ValueError(f"Reference {key} does not match this benchmark.")
        if (
            reference_manifest["mode"] != "same-qpc-greedy"
            or reference_manifest["target_qpc"]["qpc"] != selected_meta["qpc"]
        ):
            raise ValueError("References must use greedy decoding on the exact same target QPC.")
        reference_rows = [json.loads(line) for line in reference_path.read_text().splitlines() if line.strip()]
        references = {row["task_id"]: row["generated_ids"] for row in reference_rows}
        if len(references) != len(reference_rows) or any(problem["task_id"] not in references for problem in problems):
            raise ValueError("Reference samples must contain every selected task exactly once.")
        manifest["reference_samples_sha256"] = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    write_json(output / "manifest.json", manifest)
    target_session = QAICInferenceSession(selected_meta["qpc"], arguments.target_devices)
    draft_session = None
    rows = []
    try:
        target_options = {
            "prefill_seq_len": selected_meta["prefill_seq_len"],
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        }
        if baseline_meta:
            target = QAICQwenGreedyTarget(target_session, **target_options)
        else:
            target = QAICQwenEagle4Target(
                target_session,
                block_size=target_meta["block_size"],
                hidden_size=draft_config.hidden_size,
                **target_options,
            )
        draft = None
        if speculative:
            if len(arguments.draft_devices) != draft_meta["num_devices"]:
                raise ValueError("Draft device count must match its QPC.")
            draft_session = QAICInferenceSession(draft_meta["qpc"], arguments.draft_devices)
            draft = SessionEagle4Draft(
                draft_session,
                draft_config,
                draft_meta["context_length"],
                prefill_seq_len=draft_meta["prefill_seq_len"],
                extend_seq_len=draft_meta["extend_seq_len"],
                attention_context_lengths=draft_meta.get("attention_context_lengths"),
                output_mode=draft_meta.get("output_mode", "all_positions"),
            )

        def speculate(tokens, target, draft, max_new_tokens):
            options = {"max_new_tokens": max_new_tokens, "eos_token_ids": [tokenizer.eos_token_id]}
            return run_eagle4_spd(tokens, target, draft, num_draft_tokens=depth, **options)

        prompt_format = "Write a solution to the following problem and make sure that it passes the tests:\n```python\n{prompt}\n```"
        warmup_tokens = build_prompt(tokenizer, prompt_format.format(**problems[0]))
        warmup_results = []
        for _ in range(arguments.warmup_runs):
            target.reset()
            if draft:
                draft.reset()
                metrics = speculate(warmup_tokens, target, draft, 32)
                warmup_results.append(metrics.generated_ids)
            else:
                warmup_results.append(run_target_greedy(warmup_tokens, target, 32, [tokenizer.eos_token_id]))
        if warmup_results and any(tokens != warmup_results[0] for tokens in warmup_results):
            raise AssertionError("Cache reset did not reproduce identical warmup generation.")
        write_json(output / "warmup.json", {"identical": True, "results": warmup_results})
        for index, problem in enumerate(problems):
            task_id = problem["task_id"]
            tokens = build_prompt(tokenizer, prompt_format.format(**problem))
            if tokens.shape[1] + arguments.max_new_tokens + target_meta["block_size"] > selected_meta["context_length"]:
                raise ValueError(f"{task_id} exceeds the compiled context.")
            target.reset()
            measured_target = MeasuredAdapter(target)
            measured_draft = None
            if draft:
                draft.reset()
                measured_draft = MeasuredAdapter(draft, first_extend_is_prefill=True)
                metrics = speculate(tokens, measured_target, measured_draft, arguments.max_new_tokens)
                generated = metrics.generated_ids
                decode_seconds = metrics.decode_seconds
            else:
                started = time.perf_counter()
                generated = run_target_greedy(
                    tokens, measured_target, arguments.max_new_tokens, [tokenizer.eos_token_id]
                )
                decode_seconds = time.perf_counter() - started - measured_target.timings["prefill"]["seconds"]
            row = {
                "task_id": problem["task_id"],
                "input_tokens": tokens.shape[1],
                "generated_ids": generated,
                "completion": tokenizer.decode(generated, skip_special_tokens=True),
                "decode_seconds": decode_seconds,
                "tlm": measured_target.timings,
                "dlm": measured_draft.timings if measured_draft else {},
                "replayed_tokens": measured_target.replayed_tokens,
                "length_capped": len(generated) == arguments.max_new_tokens and generated[-1] != tokenizer.eos_token_id,
            }
            if draft:
                row.update(
                    accepted_tokens=metrics.accepted_tokens,
                    proposed_tokens=metrics.total_proposed_tokens,
                    metrics=asdict(metrics),
                )
                if (
                    references is not None
                    or arguments.require_output_parity
                    or (arguments.check_every and index % arguments.check_every == 0)
                ):
                    if references is not None:
                        reference = references[task_id]
                    else:
                        target.reset()
                        reference = run_target_greedy(
                            tokens, target, arguments.max_new_tokens, [tokenizer.eos_token_id]
                        )
                    row.update(same_qpc_match=reference == generated, same_qpc_greedy_ids=reference)
                    row["first_output_difference"] = next(
                        (
                            {
                                "output_index": offset,
                                "generated_token": generated[offset] if offset < len(generated) else None,
                                "reference_token": reference[offset] if offset < len(reference) else None,
                            }
                            for offset in range(max(len(generated), len(reference)))
                            if offset >= min(len(generated), len(reference)) or generated[offset] != reference[offset]
                        ),
                        None,
                    )
            rows.append(row)
            with samples_path.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            summary = aggregate(rows)
            summary.update(status="running", requested_tasks=len(problems))
            write_json(output / "summary.json", summary)
            if arguments.require_output_parity and not row.get("same_qpc_match", True):
                raise AssertionError(f"{task_id}: speculative output differs from same-QPC greedy reference.")
            acceptance = summary["acceptance_percentage"]
            print(
                f"{index + 1}/{len(problems)} {task_id}: "
                f"{len(generated)} tokens, {decode_seconds:.2f}s, "
                f"acceptance={acceptance:.2f}%",
                flush=True,
            )
        summary = aggregate(rows)
        summary.update(status="complete", requested_tasks=len(problems))
        write_json(output / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
    except Exception as error:
        summary = aggregate(rows)
        summary.update(status="failed", requested_tasks=len(problems), error=repr(error))
        write_json(output / "summary.json", summary)
        raise
    finally:
        if draft_session is not None:
            draft_session.deactivate()
        target_session.deactivate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["spd", "same-qpc-greedy", "native-greedy"], default="spd")
    parser.add_argument("--target", default="checkpoints/Qwen3.8-27B")
    parser.add_argument("--draft", default="checkpoints/Qwen3.8-27B-EAGLE4")
    parser.add_argument("--dataset", default="artifacts/tests/HumanEval.jsonl.gz")
    parser.add_argument("--qpcs", default="artifacts/qpcs")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=164)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--check-every", type=int, default=16)
    parser.add_argument("--draft-depth", type=int)
    parser.add_argument("--require-output-parity", action="store_true")
    parser.add_argument("--reference-samples")
    parser.add_argument(
        "--target-devices", type=lambda value: [int(item) for item in value.split(",")], default=[0, 1, 2, 3]
    )
    parser.add_argument("--draft-devices", type=lambda value: [int(item) for item in value.split(",")], default=[4])
    arguments = parser.parse_args()
    if (
        not 1 <= arguments.limit <= 164
        or arguments.max_new_tokens < 1
        or min(arguments.warmup_runs, arguments.check_every) < 0
        or (arguments.draft_depth is not None and arguments.draft_depth < 1)
    ):
        parser.error("Invalid task limit, generation length, warmup count or parity-check interval.")
    run(arguments)


if __name__ == "__main__":
    main()
