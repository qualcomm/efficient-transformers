# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    artifact_root = Path("/data/abhishek/experiments/prefill")
    (artifact_root / "tmp").mkdir(parents=True, exist_ok=True)

    environment = os.environ.copy()
    environment.update(
        {
            "TMPDIR": str(artifact_root / "tmp"),
            "HF_HUB_CACHE": "/data/abhishek/hf_cache",
            "HF_HOME": "/data/abhishek/hf_home",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "QEFF_HOME": str(artifact_root),
            "QEFF_CHECKPOINT_HOME": str(artifact_root / "checkpoints"),
            "QEFF_LOG_PATH": str(artifact_root / "qeff_run.log"),
        }
    )
    prompt = (
        "Large language models (LLMs) have demon strated remarkable capabilities in solving complex open-domain tasks, "
        "guided by comprehensive instructions and demonstrations provided in the form of prompts. However, these "
        "prompts can be lengthy, often comprising hundreds of lines and thousands of tokens, and their design often "
        "requires considerable human effort. Recent research has explored automatic prompt engineering for short "
        "prompts, typically consisting of one or a few sentences. However, the automatic design of long prompts "
        "remains "
        "a challenging problem due to its immense search space. In #this paper, we investigate the performance of "
        "greedy algorithms and genetic algorithms for automatic long prompt engineering. In this paper, we investigate "
        "the performance of greedy algorithms and genetic algorithms for automatic long prompt engineering. The "
        "capital "
        "of France is"
    )
    arguments = [
        sys.executable,
        "deepseek_v4_flash_decode.py",
        "--model-id",
        "deepseek-ai/DeepSeek-V4-Flash",
        "--model-dtype",
        "bfloat16",
        "--hf-cache",
        "/data/abhishek/hf_cache",
        "--artifact-root",
        str(artifact_root),
        "--prefill-only",
        "--prefill-seq-len",
        "64",
        "--num-hidden-layers",
        "43",
        "--ctx-len",
        "2048",
        "--batch-size",
        "1",
        "--num-cores",
        "4",
        "--attn-dp",
        "1",
        "--indexer-cp",
        "1",
        "--hca-attn-blocks",
        "1",
        "--csa-prefill-attn-gather-sub-qc",
        "4",
        "--csa-prefill-indexer-kv-block-size",
        "64",
        "--hw-version",
        "ai200",
        "--use-onnx-subfunctions",
        "--device-group",
        "[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]",
        "--mdp-num-partitions",
        "16",
        "--mdp-strategy",
        "onnx",
        "--generation-len",
        "1",
        "--local-files-only",
        "--prefill-prompt",
        prompt,
    ]
    subprocess.run(arguments, check=True, cwd=script_dir, env=environment)


if __name__ == "__main__":
    main()
