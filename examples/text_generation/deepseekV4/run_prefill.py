ARTIFACT_ROOT=/data/abhishek/experiments/prefill
mkdir -p "$ARTIFACT_ROOT/tmp"
TMPDIR="$ARTIFACT_ROOT/tmp" \
HF_HUB_CACHE=/data/abhishek/hf_cache \
HF_HOME=/data/abhishek/hf_home \
HF_HUB_ENABLE_HF_TRANSFER=1 \
QEFF_HOME="$ARTIFACT_ROOT" \
QEFF_CHECKPOINT_HOME="$ARTIFACT_ROOT/checkpoints" \
QEFF_LOG_PATH="$ARTIFACT_ROOT/qeff_run.log" \
python deepseek_v4_flash_decode.py \
    --model-id deepseek-ai/DeepSeek-V4-Flash \
    --model-dtype bfloat16 \
    --hf-cache /data/abhishek/hf_cache \
    --artifact-root "$ARTIFACT_ROOT" \
    --prefill-only \
    --prefill-seq-len 64 \
    --num-hidden-layers 43 --ctx-len 2048 --batch-size 1 \
    --num-cores 4 --attn-dp 1 --indexer-cp 1 \
    --hca-attn-blocks 1 \
    --csa-prefill-attn-gather-sub-qc 4 \
    --csa-prefill-indexer-kv-block-size 64 \
    --hw-version ai200 --use-onnx-subfunctions \
    --device-group '[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]' \
    --mdp-num-partitions 16 \
    --mdp-strategy onnx \
    --generation-len 1 \
    --local-files-only \
    --prefill-prompt 'Large language models (LLMs) have demon strated remarkable capabilities in solving complex open-domain tasks, guided by comprehensive instructions and demonstrations provided in the form of prompts. However, these prompts can be lengthy, often comprising hundreds of lines and thousands of tokens, and their design often requires considerable human effort. Recent research has explored automatic prompt engineering for short prompts, typically consisting of one or a few sentences. However, the automatic design of long prompts remains a challenging problem due to its immense search space. In #this paper, we investigate the performance of greedy algorithms and genetic algorithms for automatic long prompt engineering. In this paper, we investigate the performance of greedy algorithms and genetic algorithms for automatic long prompt engineering. The capital of France is'
    #--prefill-prompt 'The capital of France is'
    #--prefill-prompt 'Hello, how are you?'