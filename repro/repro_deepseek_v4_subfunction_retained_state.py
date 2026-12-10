# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""Reproduce DeepSeek V4 nested retained-state export with ONNX subfunctions."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-id",
        default=(
            "/data/abhishek/hf_cache/models--deepseek-ai--DeepSeek-V4-Flash/snapshots/"
            "60d8d70770c6776ff598c94bb586a859a38244f1"
        ),
    )
    parser.add_argument("--hf-cache", type=Path, default=Path("/data/abhishek/hf_cache"))
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("/data/abhishek/dsv4_6l_2device_decode_subfn_mxfp6_20261210"),
    )
    args = parser.parse_args()

    script_path = (
        Path(__file__).resolve().parents[1] / "examples/text_generation/deepseekV4/deepseek_v4_flash_decode.py"
    )
    args.artifact_root.mkdir(parents=True, exist_ok=True)
    temporary_root = args.artifact_root / "tmp"
    temporary_root.mkdir(parents=True, exist_ok=True)

    environment = os.environ.copy()
    environment.update(
        {
            "TMPDIR": str(temporary_root),
            "HF_HUB_CACHE": str(args.hf_cache),
            "HF_HOME": "/data/abhishek/hf_home",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "QEFF_HOME": str(args.artifact_root),
            "QEFF_CHECKPOINT_HOME": str(args.artifact_root / "checkpoints"),
            "QEFF_LOG_PATH": str(args.artifact_root / "qeff_run.log"),
        }
    )
    command = [
        sys.executable,
        str(script_path),
        "--model-id",
        args.model_id,
        "--hf-cache",
        str(args.hf_cache),
        "--artifact-root",
        str(args.artifact_root),
        "--model-dtype",
        "bfloat16",
        "--kv-cache-type",
        "bfloat16",
        "--ctx-len",
        "2048",
        "--prefill-seq-len",
        "64",
        "--generation-len",
        "8",
        "--num-hidden-layers",
        "6",
        "--num-cores",
        "4",
        "--batch-size",
        "2",
        "--device-group",
        "0,1",
        "--attn-dp",
        "2",
        "--indexer-cp",
        "1",
        "--hw-version",
        "ai200",
        "--use-onnx-subfunctions",
        "--local-files-only",
    ]
    with (args.artifact_root / "terminal.log").open("w", encoding="utf-8") as log_file:
        subprocess.run(
            command,
            check=True,
            cwd=script_path.parents[3],
            env=environment,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )


if __name__ == "__main__":
    main()
