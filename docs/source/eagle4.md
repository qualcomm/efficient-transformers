# EAGLE-4 Argmax Inference

EAGLE-4 is available through a dedicated dense, single-layer draft wrapper,
`QEffEagle4Draft`, and a target-side feature transform. This inference-only path
reuses the Qwen3.5 hybrid target's speculative verification and fused replay
implementation. It does not enable tree attention or change checkpoint weights.

## Target Integration

Pass `eagle4_dlm_repo` and `target_layer_ids` in the target's `qaic_config`.
The layer IDs are Hugging Face post-decoder hidden-state indices: add one to each
zero-based decoder index in the draft checkpoint's
`eagle_aux_hidden_state_layer_ids`. Mismatched indices are rejected.

The target receives the draft's pre-FC norms and unscaled FC, while decoder and
output norms stay on the draft. EAGLE projection metadata participates in the
target artifact hash. Existing DFlash behavior remains the default when no
EAGLE checkpoint is supplied.

For EAGLE targets, conv/recurrent retained state defaults to FP32 independently
of attention-KV compression. The image-text-to-text compile API's explicit
`recurrent_state_dtype` override remains supported.

## Draft And Runtime

The draft uses the checkpoint-provided low-rank candidate shortlist, exact
rescoring within that shortlist, and top-one argmax output. Seven autoregressive
proposals plus the target root produce an eight-position verification block.
A prefill length of 128 does not mean 128 draft proposals.

The clean text CLI defaults to `--draft-output-mode all_positions`, matching the
archived hardware run. Opt in to `--draft-output-mode last_valid` for new exports.
This selects the final non-padding decoder hidden state before the final norm
and unchanged candidate head. Outputs are one token `[batch, 1]` and one recurrent
hidden vector `[batch, 1, hidden_size]`. Decoder computation and retained KV
updates still cover every input position. Candidate rank, shortlist size, sorting,
rescoring and precision are unchanged; no training is required.

The Python model/wrapper defaults remain `output_mode="all_positions"` for
compatibility. Use `QEffEagle4Draft.from_pretrained(..., output_mode="last_valid")`
for the optimized contract. Output mode participates in the export hash and
`draft.json`; runtimes treat old metadata without this field as `all_positions`.
Fresh ONNX/QPC artifacts are required, and mismatched export modes are rejected
before compilation. Each runtime call must contain at least one valid position.

For a 5120-wide FP32 recurrent hidden vector, hidden-output payload shrinks from
2.5 MiB to 20 KiB at sequence length 128 and from 160 KiB to 20 KiB at length 8.
This prunes head work on prefill/extend, not on the decoder. Length-one draft
steps already compute a single head row, so this change alone does not promise
faster autoregressive steps or 500–600 committed tokens/s. Measure freshly
compiled, matched 4×8 QPCs before claiming device speed or acceptance results.

Optional active-attention spans reduce the attended KV prefix while preserving
the full retained-cache shape. Such graphs require `key_positions` as an extra
runtime input. Context scatter, projection fusion and compiler scheduling are
opt-in candidates requiring matched parity and performance measurements.

See `examples/performance/eagle4/README.md` for 4×8
compile commands, the full-cache/active-span contract and strict HumanEval
comparison commands. CPU unit tests are not evidence of large-model on-device
parity; validate freshly compiled QPCs before making speed or acceptance claims.

## Scope And Known Correctness Limit

The opt-in selector is `qaic_config["eagle4_dlm_repo"]`. Without that selector,
the existing DFlash target transform and inference behavior remain unchanged.
This contribution is linear, top-one, batch-size-one text speculation only:
no tree graph inputs, ancestor masks, branched draft caches, or tree acceptance
runtime are included. Setting `eagle4_tree_nodes` is explicitly rejected.

The archived full-checkpoint HumanEval run diverged from same-QPC greedy decoding
at HumanEval/83, output index 86. Its 83-task passing prefix is not a validated
full-suite speedup. See `examples/performance/eagle4/RESULTS.md` for the measured
scope, separate DFlash comparisons, and allocation differences.

## Deferred Tree-Attention Design

Tree support belongs in a separate contribution after linear full-checkpoint
parity is resolved. It needs more than replacing a triangular mask:

1. Represent nodes with token IDs, parent indices, logical depths, and separate
   physical scratch slots. RoPE uses each node's logical position, not its scratch
   array index.
2. Let a query read the committed historical prefix plus itself and its ancestors,
   but not siblings or other rejected branches. Keep tree KV transient and separate
   from chronological committed KV; unused physical slots must be invalid.
3. Branch the autoregressive EAGLE4 draft's KV and recurrent hidden vector from
   the actual parent. This differs from a parallel DFlash block draft, whose
   proposed token rows do not share EAGLE4's sequential recurrence contract.
4. For the hybrid Qwen target, derive convolution and Gated-DeltaNet recurrent
   state from the actual parent path. Do not use one flat chronological state for
   siblings. Commit only the accepted path through canonical accepted-prefix
   replay, leaving rejected speculative state transient.
5. Validate each branch against an independent same-QPC causal run, then test
   empty/partial/full acceptance, rollback, EOS, padding, and long prefixes.
   A tree compile or tiny-model pass alone does not establish full-model correctness.

No DFlash tree kernels or runtime are imported by this linear EAGLE4 contribution.
