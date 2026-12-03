#!/usr/bin/env bash
# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

# Run the QAIC-facing Jenkins selections locally and retain a log for every
# stage. This intentionally continues after failures so the final summary shows
# all failing stages. It does not install the Dynamo environment; opt into those
# stages only when that environment is already active.

set -uo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/run_local_ci_qaic.sh [options]

Options:
  --profile PROFILE    dummy_layers_model (default), few_layers_model, or full_layers_model
  --stages LIST        Comma-separated stages (default: core)
                       core = export_compile,llm,feature,embedding_audio,multimodal,disagg,reranker,diffusion,cli
                       Optional stages: dynamo,weight_free,all
  --venv PATH          Virtualenv activation script (default: qeff/bin/activate)
  --workers COUNT      QAIC workers per normal stage (default: 1)
  --log-root PATH      Parent directory for timestamped logs (default: <repo>/.ci-local)
  -h, --help           Show this help

Examples:
  scripts/run_local_ci_qaic.sh
  scripts/run_local_ci_qaic.sh --profile full_layers_model --stages all --workers 1
  scripts/run_local_ci_qaic.sh --stages llm,multimodal,disagg
EOF
}

profile="dummy_layers_model"
stages="core"
venv="qeff/bin/activate"
workers=1
log_root=""

while (($#)); do
    case "$1" in
        --profile)
            profile="$2"
            shift 2
            ;;
        --stages)
            stages="$2"
            shift 2
            ;;
        --venv)
            venv="$2"
            shift 2
            ;;
        --workers)
            workers="$2"
            shift 2
            ;;
        --log-root)
            log_root="$2"
            shift 2
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$profile" in
    dummy_layers_model)
        layer_filter="(not full_layers) and (not few_layers)"
        ;;
    few_layers_model)
        layer_filter="(not full_layers) and (not dummy_layers)"
        ;;
    full_layers_model)
        layer_filter="(not dummy_layers) and (not few_layers)"
        ;;
    *)
        echo "Unsupported profile: $profile" >&2
        exit 2
        ;;
esac

if [[ ! -f "$venv" ]]; then
    echo "Virtualenv activation script not found: $venv" >&2
    exit 2
fi

source "$venv"

repo_root=$(git rev-parse --show-toplevel)
cd "$repo_root"

if [[ -z "$log_root" ]]; then
    log_root="$repo_root/.ci-local"
fi

timestamp=$(date +%Y%m%d_%H%M%S)
run_root="$log_root/$timestamp"
mkdir -p "$run_root" "$run_root/logs" "$run_root/artifacts" "$run_root/tmp"

export PYTHONPATH="/opt/qti-aic/dev/lib/x86_64${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/opt/qti-aic/dev/lib/x86_64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export QEFF_LOG_PATH="$run_root/qeff-logs"
export TMPDIR="$run_root/tmp"
export QEFF_ISOLATE_QAIC_WORKERS=1
export QEFF_QAIC_DEVICE_GROUPS="${QEFF_QAIC_DEVICE_GROUPS:-0,1,2,3}"
export QEFF_QAIC_DEVICES_PER_WORKER="${QEFF_QAIC_DEVICES_PER_WORKER:-4}"
mkdir -p "$QEFF_LOG_PATH"

declare -a failed_stages=()

run_stage() {
    local name=$1
    shift
    local stage_home="$run_root/artifacts/$name"
    local stage_log="$run_root/logs/$name.log"

    echo "===== $name =====" | tee "$stage_log"
    (
        export QEFF_HOME="$stage_home"
        mkdir -p "$QEFF_HOME"
        "$@"
    ) 2>&1 | tee -a "$stage_log"
    local status=${PIPESTATUS[0]}
    if ((status)); then
        failed_stages+=("$name (exit $status; $stage_log)")
    fi
}

run_pytest_stage() {
    local name=$1
    local marker=$2
    shift 2
    run_stage "$name" python -m pytest "$@" -m "$marker" -n "$workers" --durations=10
}

run_disagg_stage() {
    local collect_log="$run_root/logs/disagg-collect.log"
    local marker="(on_qaic) and (disagg_dma) and $layer_filter"
    local -a node_ids=()

    echo "===== disagg collection =====" | tee "$collect_log"
    python -m pytest -o addopts='' tests/transformers/disaggregated -m "$marker" --collect-only -q 2>&1 \
        | tee -a "$collect_log"
    local collect_status=${PIPESTATUS[0]}
    if ((collect_status != 0 && collect_status != 5)); then
        failed_stages+=("disagg collection (exit $collect_status; $collect_log)")
        return
    fi

    mapfile -t node_ids < <(rg '^tests/.*::' "$collect_log" || true)
    if ((${#node_ids[@]} == 0)); then
        echo "No disaggregated tests selected" | tee -a "$collect_log"
        return
    fi

    local node_id
    for node_id in "${node_ids[@]}"; do
        local node_name
        node_name=$(printf '%s' "$node_id" | tr '/:[]' '_')
        run_stage "disagg-$node_name" python -m pytest "$node_id" -n 1 --durations=10
    done
}

if [[ "$stages" == "all" ]]; then
    stages="core,dynamo,weight_free"
fi
if [[ "$stages" == *"core"* ]]; then
    stages=${stages/core/export_compile,llm,feature,embedding_audio,multimodal,disagg,reranker,diffusion,cli}
fi

IFS=',' read -r -a selected_stages <<<"$stages"
for stage in "${selected_stages[@]}"; do
    case "$stage" in
        export_compile)
            run_pytest_stage "$stage" "(not reproducer) and (not on_qaic) and (not dynamo) and (not weight_free) and (not finetune) and $layer_filter" tests --ignore tests/vllm --ignore tests/unit_test --ignore tests/nightly_pipeline
            ;;
        llm)
            run_pytest_stage "$stage" "(not reproducer) and (llm_model) and (not dynamo) and (not weight_free) and $layer_filter" tests --ignore tests/vllm --ignore tests/unit_test --ignore tests/nightly_pipeline -k 'not test_per_pr_causal_bf16_subfunction_cb_ccl_compile_only'
            ;;
        feature)
            run_pytest_stage "$stage" "(not reproducer) and (on_qaic) and (feature) and (not multimodal) and $layer_filter" tests --ignore tests/transformers/sampler --ignore tests/vllm --ignore tests/unit_test --ignore tests/nightly_pipeline
            ;;
        embedding_audio)
            run_pytest_stage "$stage" "(not reproducer) and (embedding_audio_model) and $layer_filter" tests --ignore tests/vllm --ignore tests/unit_test --ignore tests/nightly_pipeline
            ;;
        multimodal)
            run_pytest_stage "$stage" "(not reproducer) and (multimodal) and (not weight_free) and $layer_filter" tests --ignore tests/vllm --ignore tests/unit_test --ignore tests/nightly_pipeline --ignore tests/transformers/models/reranker/test_reranker_mad
            ;;
        disagg)
            run_disagg_stage
            ;;
        reranker)
            run_stage "$stage" python -m pytest -q tests/transformers/models/reranker/test_reranker_mad.py -n "$workers" --durations=10
            ;;
        diffusion)
            run_pytest_stage "$stage" "diffusion_models and $layer_filter" tests --ignore tests/vllm --ignore tests/unit_test --ignore tests/nightly_pipeline
            ;;
        cli)
            run_pytest_stage "$stage" "(cli) and (not finetune) and $layer_filter" tests/cloud/test_export_compile_execute.py
            ;;
        dynamo)
            run_pytest_stage "$stage" "(dynamo) and (on_qaic) and $layer_filter" tests/dynamo --ignore tests/dynamo/nightly
            ;;
        weight_free)
            run_pytest_stage "$stage" "(on_qaic) and (not disagg_dma) and (not weight_free_blocking) and $layer_filter" tests/weight_free --dist loadgroup
            ;;
        '')
            ;;
        *)
            echo "Unknown stage: $stage" >&2
            exit 2
            ;;
    esac
done

echo
echo "Logs and artifacts: $run_root"
if ((${#failed_stages[@]})); then
    printf 'Failed stages:\n'
    printf '  - %s\n' "${failed_stages[@]}"
    exit 1
fi
echo "All selected stages passed."
