# Cohere ASR on Cloud AI 100

`cohere_asr_inference.py` compiles a Cohere ASR QPC when no QPC is supplied,
then transcribes a local audio file. It can also reuse an existing QPC without
compiling again.

## Prerequisites

- A Cloud AI 100 host with the Qualcomm AI SDK installed and `qaic-compile` on
  `PATH`.
- A QEfficient release that includes Cohere ASR support.
- An accessible AI 100 device. The examples below use device `0`.
- Access to `CohereLabs/cohere-transcribe-03-2026` on Hugging Face.

Install QEfficient using the standard repository setup:

```bash
git clone https://github.com/quic/efficient-transformers.git
cd efficient-transformers

python3.12 -m venv qeff_env
source qeff_env/bin/activate
pip install -U pip
pip install -e .
```

For an SDK-provided QEff environment, use the activation command supplied by
your Cloud AI SDK installation instead. `QEFF_HOME` is optional: when it is
unset, QEfficient uses its standard cache location.

## Compile and transcribe

This command exports the model, compiles a batch-1 QPC, and transcribes the
specified WAV or FLAC audio file. The generated QPC path is printed as `qpc=`.

```bash
python examples/audio/cohere_asr_inference.py \
  --model-name CohereLabs/cohere-transcribe-03-2026 \
  --language en \
  --audio-path /path/to/audio.wav \
  --compile-dir "$PWD/cohere_asr_compile" \
  --batch-size 1 \
  --num-cores 16 \
  --encoder-ctx-len 438 \
  --ctx-len 512 \
  --generation-len 500
```

The compile configuration above uses one device, batch size 1, 16 QPC cores,
a 438-token encoder context, and a 512-token decoder context. Audio longer
than one processor window is processed as sequential batch-1 chunks.

## Optional MXFP6 compilation

The command above keeps FP16 as the default. To use the tested MXFP6 recipe,
enable `mxfp6_matmul=True`. QEff automatically selects Cohere's packaged
[NPI file](../../QEfficient/transformers/models/cohere_asr/configs/cohere_mxfp6_npi.yaml)
when no `node_precision_info` override is supplied. Run this in the same QEff
environment; an installed QEff package includes the YAML, so no example-tree
file path is required:

```python
import torch

from QEfficient import QEFFAutoModelForSpeechSeq2Seq

model = QEFFAutoModelForSpeechSeq2Seq.from_pretrained(
    "CohereLabs/cohere-transcribe-03-2026",
    torch_dtype=torch.float16,
)
qpc_path = model.compile(
    compile_dir="cohere_asr_mxfp6_compile",
    batch_size=1,
    num_devices=1,
    num_cores=8,
    encoder_ctx_len=438,
    ctx_len=512,
    mxfp6_matmul=True,
    mxint8_kv_cache=False,
    use_onnx_subfunctions=False,
)
print(qpc_path)
```

Reuse the printed QPC with `--qpc-path` as shown below. For Arabic, use
`CohereLabs/cohere-transcribe-arabic-07-2026` and `--language ar`.

This is a mixed-precision recipe, not pure MXFP6. The NPI keeps 98 Conv weight
initializers in FP16: two subsampling weights and two pointwise Conv weights
in each of the 48 encoder layers. It has no FP32 entries; the retained KV
cache stays FP16. All 98 individual removals failed compilation at the omitted
Conv on the tested English graph and SDK 1.23.2.0 compiler. This establishes
single-entry necessity for that configuration, not a global minimum across
other graphs or compiler versions. The same selectors were checked against
the Arabic export and used for its QPC; Arabic removal ablations were not run.
The packaged recipe is selected only for MXFP6 compilation; FP16 defaults are
unchanged. A custom `node_precision_info="/path/to/npi.yaml"` takes precedence.
An explicit `node_precision_info=False` disables the default without changing
MXFP6 to FP16; compilation may then fail on the tested SDK. The existing vLLM
QAIC `--quantization mxfp6` path uses this QEff default without a plugin-specific
NPI rule. Its `override_qaic_config.node_precision_info` can still override it.

## Measured FP16 and MXFP6 corpus results

The following results used Cloud AI SDK 1.23.2.0, Transformers 5.19.0, QEff
`c96a238`, vLLM-QAIC `9b67e4b`, and upstream vLLM `ced6857`. They were measured
through the QAIC vLLM `/v1/audio/transcriptions` endpoint, not the standalone
example's QEff timing output. Both checkpoints used batch size 1, eight cores,
encoder context 438 (3,504 feature frames), decoder context 512, greedy
decoding with a 500-token cap, punctuation ON and FP16 KV.

| Language and corpus | Precision | Clips | WER | Warm aggregate HTTP RTFx |
|---|---|---:|---:|---:|
| English, LibriSpeech test-clean | FP16 | 2,620 | 1.2450% | 23.56x |
| English, LibriSpeech test-clean | MXFP6 with FP16 Conv exceptions | 2,620 | 1.2677% | 28.20x |
| Arabic, Casablanca subset | FP16 | 128 | 45.1908% | 12.89x |
| Arabic, Casablanca subset | MXFP6 with FP16 Conv exceptions | 128 | 45.6489% | 15.93x |

RTFx is total original audio duration divided by summed warm HTTP request
time, including upload, server processing and response parsing. It excludes
audio reads, WAV encoding, scoring, startup, QPC loading and warmup requests.
FP16 timings came from an earlier run on the same recorded software and
corpora, not a fresh interleaved A/B comparison. These are measured task-quality
and performance results. Focused ORT/QPC tensor comparisons did not pass for
either precision, so numerical parity remains unresolved separately.

## Reuse an existing QPC

Pass the QPC directory printed by the compile command to skip export and
compilation:

```bash
python examples/audio/cohere_asr_inference.py \
  --model-name CohereLabs/cohere-transcribe-03-2026 \
  --language en \
  --audio-path /path/to/audio.wav \
  --qpc-path /path/to/generated/qpc \
  --generation-len 500
```

## Optional transcript comparison

Provide a known transcript to print exact and normalized text-match results:

```bash
  --reference-text "expected transcript text"
```

The script prints the QPC path, audio path, processor chunk count, generated
transcript, EOS status, and generated token IDs.
