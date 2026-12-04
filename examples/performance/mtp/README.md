# MTP Speculative Decoding (Gemma4 + assistant)

Multi-token-prediction (MTP) speculative decoding for Gemma4. The target model (TLM) is paired with its
`*-it-assistant` drafter (DLM). The drafter has **no KV cache of its own**: every draft step reads the target's last
full-attention and last sliding-window KV, plus the previous token's embedding and hidden state, and drafts one token.
One drafter call runs the `k` sequential draft steps on the device, then the target verifies the `k + 1` token block
in a single call.

```bash
python basic_inference_text.py \
    --tlm_hf_path google/gemma-4-e2b-it --dlm_hf_path google/gemma-4-e2b-it-assistant \
    --tlm_devices 0 --dlm_devices 1 \
    --ctx_len 2048 --prefill_seq_len 128 --num_speculative_tokens 7 \
    --prompt "Write a code for matrix matrix multiplication."
```

The flags follow the DFlash examples. Both QPCs use MXFP6 weights (`--precision mxfp6`, the default; `fp16` disables it)
and the target keeps an MXINT8 KV cache that the drafter reads as-is (`--no-mxint8-kv-cache` keeps it in float16).
Pass `--tlm_qpc` / `--dlm_qpc` to reuse compiled artifacts, or `--compile-only` to only build them. For
`google/gemma-4-31b-it` with `google/gemma-4-31b-it-assistant`, compile the target for four devices, e.g.
`--tlm_devices 0,1,2,3 --dlm_devices 4`.

## Image prompts (Gemma4 vision-language, 31B)

`basic_inference_vision.py` runs the same speculation for a prompt with an image. The target is the dual-QPC
vision-language build (a vision-encoder QPC and the language QPC, as for DFlash); the drafter is unchanged, because it
only reads the target's KV and hidden states.

```bash
python basic_inference_vision.py --image \
    --tlm_hf_path google/gemma-4-31b-it --dlm_hf_path google/gemma-4-31b-it-assistant \
    --tlm_devices 0,1,2,3 --dlm_devices 4 --vision_devices 5 \
    --ctx_len 2048 --prefill_seq_len 512 --num_speculative_tokens 7 \
    --image_prompt "Can you Describe this image in detail?"
```

Without `--image` the script answers `--prompt` as a text prompt. `--image_url` selects another image, and `--tlm_qpc`,
`--vision_qpc` and `--dlm_qpc` reuse compiled artifacts.

* **The vision encoder** runs once per prompt on `--vision_devices`; its features are bound while the prompt is
  prefilled and skipped for every verification call. The language QPC takes them as `vision_embeds` with `image_idx` and
  `mm_token_type_ids`, which mark the image tokens.
* **Prefill chunk.** Gemma4 attends bidirectionally inside one image block, so the whole block has to be inside one
  prefill chunk or its tokens would not see each other. A 280-token image needs `--prefill_seq_len` of at least 280
  plus the text before it; the default is 512. `run_spd_inference_mtp` raises a `ValueError` for a prompt whose image
  block crosses a chunk boundary, for image tokens without `vision_embeds`, and for `vision_embeds` of the wrong shape.
* **One image** per prompt is supported (the compiled `vision_embeds` input holds one image's features).
* On `google/gemma-4-31b-it` (target on 4 devices, drafter and vision encoder on one each) the image prompt of the
  example above (296 tokens, 280 of them the image) generated 285 tokens identical to the target's own greedy decoding,
  with 1.77 of 7 drafts accepted per iteration.

## Building the two QPCs

```python
from QEfficient import QEFFAutoModelForImageTextToText, QEFFAutoModelForMTPDraft

target = QEFFAutoModelForImageTextToText.from_pretrained(
    "google/gemma-4-e2b-it", dtype="float32", kv_offload=True, qaic_config={"mtp_tlm": True},
)
target.compile(prefill_seq_len=128, ctx_len=2048, num_speculative_tokens=7, num_cores=16, skip_vision=True, ...)

drafter = QEFFAutoModelForMTPDraft.from_pretrained(
    "google/gemma-4-e2b-it-assistant", qaic_config={"mtp_tlm_repo": "google/gemma-4-e2b-it"},
)
drafter.compile(batch_size=1, ctx_len=2048, prefill_seq_len=128, num_speculative_tokens=7, num_cores=16,
                mxint8_kv_cache=False)  # must equal the target's mxint8_kv_cache
```

`MTPTLMTransform` (`mtp_tlm`) turns the Gemma4 target into an MTP target. As with DFlash's `dflash_block_size`, the
speculation depth is a compile option (`num_speculative_tokens`): the exported graph does not depend on it, and both
QPCs must be compiled with the same value. `QEFFAutoModelForMTPDraft` applies `MTPDLMTransform` and
`MTPDLMTargetEmbeddingTransform`, which injects the target's input embedding so the drafter can embed the token it
sampled without a host round-trip.

## Contract between the two QPCs

| | Target (TLM) | Drafter (DLM) |
|---|---|---|
| Inputs | `input_ids`, `position_ids`, `num_logits_to_keep`, `vision_embeds`, `image_idx`, `mm_token_type_ids`, KV | `inputs_embeds` (`[embedding, hidden]`), `position_ids`, `full_attention_key/value`, `sliding_attention_key/value`, `shared_kv_valid_len` |
| Outputs | `logits`, `on_device_sample`, `target_hidden_states`, `on_device_embedding`, retained KV | `draft_tokens` (`num_speculative_tokens` per call) |
| Decode width | `num_speculative_tokens + 1`, every position kept | `num_speculative_tokens` draft steps per call, unrolled in the graph |
| Prefill | chunks of `prefill_seq_len`, only the last valid position kept | none: the drafter has no cache |

* **Sliding KV.** The target retains its sliding-window KV as a ring buffer (position `p` in slot `p % capacity`) with
  `capacity = min(ctx_len, sliding_window + max(prefill_seq_len, num_speculative_tokens + 1) - 1)`. The extra slots keep a
  prefill chunk or verification block (including rejected drafts) from overwriting keys that the earliest query of that
  chunk still needs. The drafter takes the buffer exactly as retained and derives which slots are in its window on-device
  from `shared_kv_valid_len`, so the host never reshuffles KV. `QEFFAutoModelForMTPDraft.compile` derives the same
  capacity from `ctx_len`, `prefill_seq_len` and `num_speculative_tokens`; pass the target's values.
* **KV precision.** With `mxint8_kv_cache=True` the target retains its KV in MXINT8: a packed int8 buffer whose head
  dimension carries one shared exponent byte per 32 values (e.g. 256 -> 264). The host cannot convert it, so the
  drafter's four shared-KV inputs are compiled with the same custom IO precision as the target's KV cache (pass the
  target's `mxint8_kv_cache` to `QEFFAutoModelForMTPDraft.compile`) and receive the bytes unchanged. Without MXINT8
  both sides use float16. The runtime checks that the bindings match before the first call.
* **Padded prefill chunks.** The last prompt chunk is padded with position `-1`. For MTP targets those writes no longer
  clobber the ring buffer's last slot.
* **Draft position.** As in transformers' `MTPCandidateGenerator`, the drafter embeds the newest confirmed token at
  position `n - 1` (`n` = confirmed tokens) and attends to the KV the target has written, sliced to `n`.

## Runtime

`QEfficient.generation.mtp_generation.run_spd_inference_mtp` drives one request (batch size 1): chunked prefill, then
per iteration one drafter call (all `k` draft steps on the device, so the target KV crosses PCIe once), one verification
call and a greedy accept/reject. Only the four KV tensors the drafter reads are copied back from the target; the other retained
states and the unused logits stay on the device. The output equals the target's own greedy decoding.

`metrics.acceptance_rate()` is the mean number of accepted drafts per iteration (out of `num_speculative_tokens`), and
`metrics.generated_sources` marks which tokens came from the drafter (`dlm`) or the target (`tlm`).
