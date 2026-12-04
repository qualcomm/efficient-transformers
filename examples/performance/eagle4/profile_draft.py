"""Measure eight sequential EAGLE draft tokens; no target, tree, or graph unrolling."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from transformers import AutoConfig

from examples.performance.eagle4.eagle4 import write_json
from QEfficient.generation.eagle4_generation import SessionEagle4Draft, TorchEagle4Draft


def check_idle_devices(devices):
    command = ["/opt/qti-aic/tools/qaic-util", "-q"]
    for device in devices:
        command.extend(["-d", str(device)])
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=30)
    sections = re.split(r"(?m)^\s*QID\s+(\d+)\s*$", result.stdout)
    fields = (r"\bStatus\s*:\s*Ready\b", r"\bNsp Free\s*:\s*16\b", r"\bNetworks Active\s*:\s*0\b")
    for device in devices:
        matches = [sections[index + 1] for index in range(1, len(sections), 2) if int(sections[index]) == device]
        if len(matches) != 1 or not all(re.search(field, matches[0]) for field in fields):
            raise RuntimeError(f"Device {device} is not verified idle; refusing activation without any reset.")
    return result.stdout


def load_inputs(path, config, context_length):
    with np.load(path, allow_pickle=False) as archive:
        inputs = {name: archive[name].copy() for name in archive.files}
    for name in ("token", "position", "root_position"):
        if inputs[name].shape != (1, 1) or inputs[name].dtype != np.int64:
            raise ValueError(f"{name} must be int64[1,1].")
    hidden = inputs["hidden"]
    if hidden.shape != (1, 1, config.hidden_size) or hidden.dtype != np.float32 or not np.isfinite(hidden).all():
        raise ValueError("Recurrent hidden must be finite float32[1,1,H].")
    tokens, features, positions = [inputs[name] for name in ("prefill_tokens", "prefill_hidden", "prefill_positions")]
    if tokens.ndim != 2 or tokens.shape[0] != 1 or not tokens.size or positions.shape != tokens.shape:
        raise ValueError("Captured prefill tokens/positions must have matching nonempty [1,L] shapes.")
    if tokens.dtype != np.int64 or positions.dtype != np.int64 or features.dtype != np.float32:
        raise ValueError("Captured prefill tokens/positions must be int64 and features float32.")
    if features.shape != (*tokens.shape, config.hidden_size) or not np.isfinite(features).all():
        raise ValueError("Captured prefill features must be finite float32[1,L,H].")
    token, position, root_position = [int(inputs[name].item()) for name in ("token", "position", "root_position")]
    if not 0 <= token < config.vocab_size or np.any(tokens < 0) or np.any(tokens >= config.vocab_size):
        raise ValueError("Captured token IDs must lie within the vocabulary.")
    if not 0 <= root_position <= position or position + 8 > context_length:
        raise ValueError("Eight recurrent positions must fit within retained context.")
    if np.any(positions < 1) or np.any(positions >= position):
        raise ValueError("Captured EAGLE prefill positions must be positive and precede recurrence.")
    if not np.array_equal(positions[0], np.arange(1, position)):
        raise ValueError("Captured prefix must include every valid position before recurrence.")
    if not np.any(hidden) or not np.any(features):
        raise ValueError("Supply captured nonzero model features, not a synthetic zero-input benchmark.")
    return inputs


def prepare_trial(draft, inputs):
    draft.reset()
    draft.extend(inputs["prefill_tokens"], inputs["prefill_hidden"], inputs["prefill_positions"])
    if getattr(draft, "backend", None) == "qaic" and draft._output_shape != (1, 1):
        draft.session.set_buffers(
            {
                "next_token": np.zeros((1, 1), dtype=np.int64),
                "hidden_states": np.zeros((1, 1, draft.config.hidden_size), dtype=np.float32),
            }
        )
        draft._output_shape = (1, 1)


def run_eight_tokens(draft, inputs):
    token = int(inputs["token"].item())
    position = int(inputs["position"].item())
    root_position = int(inputs["root_position"].item())
    hidden = inputs["hidden"].copy()
    generated, step_ms = [], []
    started = perf_counter_ns()
    for offset in range(8):
        before = perf_counter_ns()
        token, hidden = draft.step(token, hidden, position + offset, root_position)
        step_ms.append((perf_counter_ns() - before) / 1e6)
        generated.append(int(token))
    return {"token_ids": generated, "step_ms": step_ms, "eight_token_ms": (perf_counter_ns() - started) / 1e6}


def summarize_trials(trials):
    block_ms = np.asarray([trial["eight_token_ms"] for trial in trials])
    step_ms = np.asarray([value for trial in trials for value in trial["step_ms"]])
    if not trials or not np.isfinite(block_ms).all() or np.any(block_ms <= 0):
        raise ValueError("Benchmark trials must have finite positive durations.")
    return {
        "trials": len(trials),
        "tokens_per_trial": 8,
        "eight_token_median_ms": float(np.median(block_ms)),
        "eight_token_p95_ms": float(np.percentile(block_ms, 95)),
        "step_median_ms": float(np.median(step_ms)),
        "pooled_draft_tokens_per_second": float(8000 * len(trials) / block_ms.sum()),
    }


class TimedSDKObject:
    def __init__(self, original, timings, names):
        self.original = original
        self.timings = timings
        self.names = names

    def __getattr__(self, name):
        attribute = getattr(self.original, name)
        if name not in self.names:
            return attribute

        def timed(*arguments, **kwargs):
            normalized = [value.original if isinstance(value, TimedSDKObject) else value for value in arguments]
            started = perf_counter_ns()
            try:
                return attribute(*normalized, **kwargs)
            finally:
                self.timings.setdefault(name, []).append((perf_counter_ns() - started) / 1e6)

        return timed


def driver_stats(session, qaicrt):
    status, stats = session.program.getProfilingStats(True)
    if status != qaicrt.QStatus.QS_SUCCESS or stats.num_samples != 8:
        raise RuntimeError(
            f"SDK profiling must return exactly the eight measured inference samples: status={status}, "
            f"samples={stats.num_samples}."
        )
    names = (
        "preProcessingLatencyStats",
        "submitLatencyStats",
        "execTotalTimeStats",
        "execKernelToVcStats",
        "execKernelToCompletStats",
        "postProcessingLatencyStats",
    )
    return {
        "samples": int(stats.num_samples),
        "boundary": "Host-driver measurements; execution fields include transfers and are NOT pure device compute",
        "mean_ms": {name: float(getattr(stats, name).avg_ns) / 1e6 for name in names},
    }


def create_session(session_factory, runtime, qpc, devices, enable_driver_profiling):
    program_constructor = runtime.Program

    def program(context, device, program_binary, properties):
        if enable_driver_profiling:
            properties.selectMask |= int(runtime.QAicProgramPropertiesBitField.QAIC_PROGRAM_PROPERTIES_ENABLE_PROFILING)
        return program_constructor(context, device, program_binary, properties)

    with patch.object(runtime, "Program", program):
        return session_factory(qpc, devices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--compile-plan", type=Path, required=True)
    parser.add_argument("--devices", type=lambda value: [int(item) for item in value.split(",")], required=True)
    parser.add_argument("--warmup-trials", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--driver-profiling", action="store_true")
    parser.add_argument("--host-stages", action="store_true")
    parser.add_argument("--cpu-reference", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError("Choose a new output file; benchmark evidence is not overwritten.")
    if min(arguments.warmup_trials, arguments.repeats) < 1:
        raise ValueError("Warmup trials and repetitions must be positive.")
    metadata = json.loads(arguments.manifest.read_text())
    compile_plan = json.loads(arguments.compile_plan.read_text())
    if "tree_nodes" in metadata or metadata.get("body_only"):
        raise ValueError("This benchmark requires the complete normal argmax draft, not tree or body-only QPCs.")
    if (
        len(arguments.devices) != metadata["num_devices"]
        or len(set(arguments.devices)) != len(arguments.devices)
        or min(arguments.devices) < 0
    ):
        raise ValueError("Unique device IDs must match the archived QPC allocation.")
    if f"-aic-num-cores={metadata['num_cores']}" not in compile_plan["command"]:
        raise ValueError("Manifest cores must match the archived compiler command.")

    def artifact(name):
        path = Path(metadata[name])
        return path if path.is_absolute() else arguments.artifact_root / path

    checkpoint, qpc = artifact("checkpoint"), artifact("qpc")
    if not (qpc / "programqpc.bin").is_file():
        raise FileNotFoundError("Manifest must point to an existing complete QPC directory.")
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    inputs = load_inputs(arguments.inputs, config, metadata["context_length"])
    cpu_reference = None
    if arguments.cpu_reference:
        import torch

        from QEfficient.transformers.models.eagle4_draft import Eagle4Draft

        torch.set_num_threads(16)
        model = Eagle4Draft.from_pretrained(checkpoint, dtype=torch.float32, output_mode="last_valid")
        reference = TorchEagle4Draft(model, context_length=metadata["context_length"])
        reference.key.zero_()
        reference.value.zero_()
        reference.extend(inputs["prefill_tokens"], inputs["prefill_hidden"], inputs["prefill_positions"])
        cpu_reference = run_eight_tokens(reference, inputs)["token_ids"]
        del model, reference
    from QEfficient.generation.cloud_infer import QAICInferenceSession, qaicrt

    inventory = check_idle_devices(arguments.devices)
    trials, sdk_rows, stage_rows = [], [], []
    session = create_session(QAICInferenceSession, qaicrt, qpc, arguments.devices, arguments.driver_profiling)
    try:
        draft = SessionEagle4Draft(
            session,
            config,
            metadata["context_length"],
            prefill_seq_len=metadata["prefill_seq_len"],
            extend_seq_len=metadata["extend_seq_len"],
            attention_context_lengths=metadata.get("attention_context_lengths"),
            output_mode=metadata.get("output_mode", "all_positions"),
        )
        stage_timings = {}
        if arguments.host_stages:
            session.execObj = TimedSDKObject(
                session.execObj, stage_timings, {"setData", "waitForCompletion", "getData"}
            )
            session.queue = TimedSDKObject(session.queue, stage_timings, {"enqueue"})
        for _ in range(arguments.warmup_trials):
            prepare_trial(draft, inputs)
            run_eight_tokens(draft, inputs)
        for _ in range(arguments.repeats):
            prepare_trial(draft, inputs)
            if arguments.driver_profiling:
                session.program.getProfilingStats(True)
            stage_timings.clear()
            trial = run_eight_tokens(draft, inputs)
            if trials and trial["token_ids"] != trials[0]["token_ids"]:
                raise AssertionError("Repeated identical-prefix runs produce different greedy tokens.")
            trials.append(trial)
            if arguments.driver_profiling:
                try:
                    sdk_rows.append(driver_stats(session, qaicrt))
                except RuntimeError as error:
                    sdk_rows.append({"mean_ms": None, "error": str(error)})
            if arguments.host_stages:
                stage_rows.append({name: list(values) for name, values in stage_timings.items()})
    finally:
        session.deactivate()
    reference_match = trials[0]["token_ids"] == cpu_reference if cpu_reference is not None else None
    result = {
        "scope": "EAGLE-only eight sequential proposals; no target verification, acceptance, or Llama comparison",
        "artifact_provenance": "Archived QPC specified by manifest; not automatically a fresh PR build",
        "manifest": metadata,
        "compile_plan": compile_plan,
        "resolved_qpc": str(qpc.resolve()),
        "resolved_checkpoint": str(checkpoint.resolve()),
        "captured_inputs": str(arguments.inputs.resolve()),
        "captured_inputs_sha256": hashlib.sha256(arguments.inputs.read_bytes()).hexdigest(),
        "devices": arguments.devices,
        "idle_inventory": inventory,
        "retained_context_length": metadata["context_length"],
        "valid_prefix_positions": inputs["prefill_positions"].shape[1],
        "first_recurrent_position": int(inputs["position"].item()),
        "warmup_trials": arguments.warmup_trials,
        "reset_policy": "Restore identical captured prefix before every trial; no device reset",
        "output_binding_policy": "Prebind one-token output buffers outside the timed region; no warmup token or KV position is added",
        "host_timing_boundary": "Eight sequential draft.step calls, including SDK wait and output decoding; excludes cache initialization, prefill, warmup, QPC loading and SDK stats collection",
        "summary": summarize_trials(trials),
        "trials": trials,
        "instrumented_host_stages": arguments.host_stages,
        "host_stage_samples_ms": stage_rows,
        "driver_profiling_requested": arguments.driver_profiling,
        "driver_profiling_valid": bool(sdk_rows) and all("error" not in row for row in sdk_rows),
        "driver_stats": sdk_rows,
        "pure_device_compute_ms": None,
        "pure_device_unavailable_reason": "Installed Python SDK lacks ProfilingHandle; program stats include transfers. Operator timing requires suitable compile-time instrumentation.",
        "cpu_reference_ids": cpu_reference,
        "cpu_reference_exact_match": reference_match,
        "cpu_reference_boundary": "FP32 checkpoint draft versus archived quantized QPC; not identical-precision or target-model acceptance parity",
        "status": "eagle_only_diagnostic_requires_matched_llama_baseline",
    }
    write_json(arguments.output, result)
    print(json.dumps({"summary": result["summary"], "cpu_reference_exact_match": reference_match}), flush=True)


if __name__ == "__main__":
    main()
