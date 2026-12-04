# EAGLE-4 examples

Start with `basic_inference_text.py`: compile/reuse QPCs, validate configuration, and run text speculation with same-QPC greedy checking enabled by default.

```bash
python -m examples.performance.eagle4.basic_inference_text --help
```

Helpers live in `utils.py`; `eagle4.py` retains the advanced CLI. `humaneval.py` supplies strict generation/parity benchmarking. `optimize_qpc.py`, `qpc_optimization.py`, and `profile_draft.py` are separate advanced draft tools.

## Explicit Opt-In, Without Trees

The target transform is enabled only by `qaic_config["eagle4_dlm_repo"]`; this
example supplies that checkpoint-specific selector. Existing DFlash behavior
remains unchanged when the selector is absent. Tree configuration is rejected;
no tree attention, tree draft cache, or tree generation implementation is included.

```bash
python -m examples.performance.eagle4.basic_inference_text \
  --target Qwen/Qwen3.8-27B --draft EAGLE-Corp/Qwen3.8-27B-EAGLE4 \
  --tlm-devices 0,1,2,3 --dlm-devices 4,5,6,7 \
  --tlm-cores 8 --dlm-cores 8 \
  --ctx-len 4096 --prefill-seq-len 128 \
  --num-draft-tokens 7 --max-new-tokens 128 \
  --qpcs qpcs/eagle4-linear-4x8 --output run-results/eagle4-linear.json \
  --prompt 'Write a Python function that adds two integers.'
```

This means **four devices × eight cores per component, on eight disjoint physical
devices in total**, not four total devices. Choose free device IDs; the runner
does not reset devices or manage other workloads. Run with `--compile-only` to
prepare manifests/QPCs without generation. Missing manifests are compiled;
matching artifacts are reused, and mismatched configurations are rejected.
Use a new `--qpcs` directory when changing checkpoint, output mode, or allocation.

Same-QPC greedy checking is enabled by default and stops on mismatch.
`--no-verify` is diagnostic only and must not be used to claim validated performance.
The default `all_positions` output mode matches the archived run; the optional
`last_valid` mode has offline coverage, not a fresh full-model hardware result here.

## Validation And Results

The archived full-model run failed greedy parity at HumanEval/83. This contribution
remains experimental; it is not a validated production decoder. See [RESULTS.md](RESULTS.md)
for partial EAGLE4 results, existing Qwen3.5-4B/DFlash four-device decode results,
an additional Qwen3-4B/DFlash first-token benchmark, and
a separately scoped full-suite DFlash2 throughput measurement.

With an environment matching the repository dependencies:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest tests/unit_test/models/test_model_quickcheck.py \
  tests/unit_test/transforms/test_dflash_transform.py -k eagle4 -q --tb=short
```

These tiny-fixture/mock-session tests do not download checkpoints, compile a full
model, or measure accelerator throughput. See `docs/source/eagle4.md` for the
checkpoint projection contract and the separately deferred tree-attention design.
