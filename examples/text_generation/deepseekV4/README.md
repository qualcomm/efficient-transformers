# DeepSeek-V4-Flash

[`deepseek_v4_flash_decode.py`](deepseek_v4_flash_decode.py) is the folder's
export, compile, and runtime entry point. By default it exports and compiles a
one-token decode graph, then runs generation. Add `--prefill-only` to export
and compile a prefill graph; prefill runs stop after compilation.

The companion scripts are also kept here:

- [`deepseek_v4_flash_parity.py`](deepseek_v4_flash_parity.py) compares HF and
  QAIC logits for chunked prefill and decode using precompiled QPCs.
- [`deepseek_v4_prefill_mad.py`](deepseek_v4_prefill_mad.py) compares saved HF
  and QAIC prefill logits and reports mean absolute difference and top-1 match.

Run the commands below from the repository root. Set `MODEL_DIR` to a local
DeepSeek-V4-Flash checkpoint and set `HF_CACHE` and `ARTIFACT_ROOT` to writable
directories:

```bash
MODEL_DIR=/path/to/DeepSeek-V4-Flash
HF_CACHE=/path/to/huggingface-cache
ARTIFACT_ROOT=/path/to/qeff-artifacts
```

## One-token decode

Both 43-layer AI200 decode configurations use batch size 1, attention DP1,
devices 16–31, four cores per device, BF16 weights/cache/attention compute,
MXFP6 MatMul, and ONNX subfunctions. MXFP6 and ONNX subfunctions are enabled
by the runner's defaults; neither command generates NPI.

### 256K context

This layout uses CP16 for CSA attention, the CSA indexer, and HCA attention and
compressed KV, with eight HCA attention blocks. The fresh full-model run
produced finite logits and sensible text.

```bash
python examples/text_generation/deepseekV4/deepseek_v4_flash_decode.py \
    --model-id "$MODEL_DIR" \
    --hf-cache "$HF_CACHE" \
    --local-files-only \
    --artifact-root "$ARTIFACT_ROOT" \
    --ctx-len 262144 \
    --generation-len 20 \
    --num-hidden-layers 43 \
    --model-dtype bfloat16 \
    --kv-cache-type bfloat16 \
    --attention-compute-dtype bfloat16 \
    --num-cores 4 \
    --batch-size 1 \
    --device-group "$(seq -s, 16 31)" \
    --attn-dp 1 \
    --attn-cp 16 \
    --indexer-cp 16 \
    --hca-compressed-kv-cp 16 \
    --hca-attention-cp 16 \
    --hca-attn-blocks 8 \
    --hw-version ai200 \
    --ffn-blocking-mode token \
    --ffn-token-block-size 4 \
    --use-onnx-subfunctions
```

### 2048 context

At this short context, use indexer CP1 so the local indexer capacity remains at
least the model's top-k of 512. Keep CSA and HCA attention CP16; use one HCA
attention block.

```bash
python examples/text_generation/deepseekV4/deepseek_v4_flash_decode.py \
    --model-id "$MODEL_DIR" \
    --hf-cache "$HF_CACHE" \
    --local-files-only \
    --artifact-root "$ARTIFACT_ROOT" \
    --ctx-len 2048 \
    --generation-len 20 \
    --num-hidden-layers 43 \
    --model-dtype bfloat16 \
    --kv-cache-type bfloat16 \
    --attention-compute-dtype bfloat16 \
    --num-cores 4 \
    --batch-size 1 \
    --device-group "$(seq -s, 16 31)" \
    --attn-dp 1 \
    --attn-cp 16 \
    --indexer-cp 1 \
    --hca-compressed-kv-cp 16 \
    --hca-attention-cp 16 \
    --hca-attn-blocks 1 \
    --hw-version ai200 \
    --ffn-blocking-mode token \
    --ffn-token-block-size 4 \
    --use-onnx-subfunctions
```

## Prefill with pipeline-parallel MDP

This 43-layer AI200 configuration uses 16 pipeline partitions across devices
16–31, a context length of 1048576, and a prefill sequence length of 1024. The
CSA prefill gather subchunk size and indexer tile size are configurable from
the runner's CLI:

```bash
python examples/text_generation/deepseekV4/deepseek_v4_flash_decode.py \
    --model-id "$MODEL_DIR" \
    --hf-cache "$HF_CACHE" \
    --artifact-root "$ARTIFACT_ROOT" \
    --prefill-only \
    --ctx-len 2048 \
    --prefill-seq-len 1024 \
    --num-hidden-layers 43 \
    --num-cores 4 \
    --batch-size 1 \
    --device-group "$(seq -s, 16 31)" \
    --attn-dp 1 \
    --indexer-cp 1 \
    --hca-attn-blocks 1 \
    --hw-version ai200 \
    --mdp-num-partitions 16 \
    --mdp-strategy onnx \
    --csa-prefill-attn-gather-sub-qc 4 \
    --csa-prefill-indexer-kv-block-size 512 \
    --use-onnx-subfunctions
```

The runner does not currently expose an HCA prefill query-block-size option;
the former wrapper's `hca_prefill_q_block_size` default was not applied to the
model. Use `--help` to see all supported options. `--export-only` and
`--compile-only` can be used to stop after the respective stage.

### Prefill cache handoff

Prefill retained-state outputs are the updated cache tensors and must be passed
to the next prefill chunk or decode invocation. DeepSeek V4 prefill explicitly
returns each layer's cache state from its decoder subfunction so ONNX export
preserves cache writes across the subfunction boundary. Some transfer or
compression buffers can remain unchanged for a chunk that does not write them;
the sliding-window and local KV caches are expected to contain the current
chunk's KV entries after prefill.
