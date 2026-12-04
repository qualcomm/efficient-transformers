# Scoped historical EAGLE4 and DFlash results

These are archived device measurements, not fresh hardware measurements of this
current-main PR. The sanitized numeric records are in `results/historical.json`.
No new model download, device compilation, device reset, or full-model run is
performed for this PR. EAGLE4 and DFlash/DFlash2 are different draft architectures.

## EAGLE4: partial HumanEval run, December 2, 2026

Target Qwen3.8-27B; draft EAGLE4; non-thinking greedy decoding; 4K context;
prefill 128; seven sequential proposals; 128 output tokens/task. Target and draft
each use four AI100 devices × eight cores, in disjoint groups: eight total devices.

| Metric | Scope | Result |
| --- | --- | ---: |
| Target-only decode | All 164 tasks | 10.402 output tok/s |
| Target-only decode | Matched 83-task passing prefix | 10.406 output tok/s |
| EAGLE4 decode | Same 83-task passing prefix | 32.798 output tok/s |
| Ratio to same-target-QPC greedy | Partial prefix; extra draft device group | 3.152× |
| Sequential draft call | Host wall time on that prefix | 2.605 ms |
| Target verification plus replay | Host wall time per round on that prefix | 101.637 ms |

**Correctness failed:** 83 tasks matched exactly, then HumanEval/83 diverged at
output index 86. This is not full-suite parity or a validated general speedup.
Programs were not executed and no HumanEval pass@1 was measured. The independently
run baseline uses the same target QPC/allocation on a different physical group.
Decode excludes prefill, loading, warmup, resets, and reference generation.
The hardware result uses `all_positions`, not the optional newer `last_valid` mode.

Source artifact: `eagle4/artifacts/humaneval4x8-20261202/RESULTS.json`; the
already-sanitized record is `eagle4-qefficient/results/humaneval_20261202.json`.
These source artifacts were inspected locally; captures/QPCs are not bundled.

## Another previously benchmarked model: Qwen3.5-4B with DFlash

The corrected November 19 series uses target `Qwen/Qwen3.5-4B` and draft
`z-lab/Qwen3.5-4B-DFlash` on **the same four physical devices**, with eight cores
per device assigned to each component. The compiled context is 16384, exact input
lengths are 4096/8192 tokens, three HumanEval requests are measured per length,
thinking is disabled, selection is argmax, and the output cap is 128.

| Exact input tokens | Median local TTFT | Post-first-token decode TPS |
| ---: | ---: | ---: |
| 4096 | 3.238667 s | 193.974662 tok/s |
| 8192 | 6.444471 s | 214.790935 tok/s |

Decode TPS is aggregate post-first-token output count divided by decode wall time,
not draft proposals/s. Loading, compilation, warmup, initial prefill/first token,
and reset checks are excluded; EOS stopping/counting was corrected. Three requests
do not establish full-suite quality, tail-latency guarantees, or production SLA.
No EAGLE4 checkpoint compatibility or matched EAGLE4 A/B is established for this model.

Source artifacts: `benchmarks/ttft-tps-20261119/runs/4b-dflash-eos-fixed/manifest.json`
and `summary.json`, cross-checked against `RESULTS_CORRECTED.md`.

## Additional first-token archive: Qwen3-4B with DFlash

Target `Qwen/Qwen3-4B`; draft `z-lab/Qwen3-4B-DFlash-b16`; 8192-token context;
prefill chunk 128. Target devices 40–43 and draft devices 44–47 each use eight
cores: four devices per component, eight physical devices total. Five measured
requests per prompt length follow warmup.

| Raw prompt tokens | Physical padded prompt tokens | Mean prefill | Mean wall TTFT |
| ---: | ---: | ---: | ---: |
| 4000 | 4096 | 2.367257 s | 2.429988 s |
| 8000 | 8064 | 4.812500 s | 4.905171 s |

This archive contains **first-token timing**, not a decode-TPS measurement or a
full output-parity/accuracy result. It does not establish EAGLE4 support for this
model. Do not compare these long-prefill timings with EAGLE4's short-prompt decode
TPS or compute a speedup between them.

Source artifact: `dflash-qwen3-4b-main/ttft_results.json` in the local workspace.

## DFlash2: separately scoped full HumanEval throughput

The November 19 benchmark series contains a corrected all-164-task result for
Qwen3.8-27B with DFlash2: **50.206 post-first-token decode tok/s**, 5.692 accepted
draft tokens/round, median local TTFT 0.981 s, and request-wall throughput including
prefill/seed of 42.439 tok/s. Prompts are unpadded, 75–439 tokens; decode cap is
1024 tokens, target context 16384, and draft ring capacity 2056.

Both target and draft use four devices × eight cores **on the same four physical
devices**, unlike the disjoint EAGLE4 allocation. Decode includes drafting,
verification, and host acceptance work but excludes prefill, first token, warmup,
loading, and compilation. EOS/token accounting was corrected; no pass@1 is claimed.
The source does not certify an independent all-task same-QPC greedy parity sweep.

This is useful existing DFlash2 evidence, **not a matched EAGLE4-vs-DFlash2 A/B**:
device sharing, context lengths, token cap, prompt workload, and correctness scope
differ. Do not infer a direct algorithmic speedup from 50.206 versus 32.798.

Source artifacts: `benchmarks/ttft-tps-20261119/HUMANEVAL_DFLASH2_RESULTS.md`
and `benchmarks/ttft-tps-20261119/humaneval-dflash2-verified.json`.

## Required next hardware gate

Resolve EAGLE4 full-checkpoint linear parity first, then rerun all 164 tasks with
fixed checkpoint revisions, QPCs, context, output cap, dtype, and an explicitly
matched physical-device budget. Tree attention is deferred and is not included
in any performance claim for this PR.
