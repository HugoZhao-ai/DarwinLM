#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/opt/miniconda3/envs/msmm/bin/python}"
HARNESS_ROOT="${HARNESS_ROOT:-/opt/projects/lm-evaluation-harness}"
MMLU_ROOT="${MMLU_ROOT:-/workspace/host_home/MMLU}"
TASK_ROOT="${MMLU_TASK_ROOT:-${MMLU_ROOT}/tasks_local}"
MODEL_PATH="${MODEL_PATH:-}"
CARDS="${CARDS:-0,1,2,3}"
NUM_FEWSHOT="${NUM_FEWSHOT:-5}"
BATCH_SIZE="${BATCH_SIZE:-1}"
OUT_ROOT="${OUT_ROOT:-${MMLU_ROOT}/results/qwen25_base_parallel-$(date +%Y%m%d-%H%M%S)}"

if [[ -z "${MODEL_PATH}" ]]; then echo "[ERROR] Set MODEL_PATH." >&2; exit 2; fi
if [[ ! -x "${PYTHON_BIN}" ]]; then echo "[ERROR] Python not found: ${PYTHON_BIN}" >&2; exit 2; fi
if [[ ! -f "${TASK_ROOT}/mmlu_local/data_utils.py" && ! -f "${MMLU_ROOT}/tasks_local/data_utils.py" ]]; then echo "[ERROR] Missing tasks_local/data_utils.py" >&2; exit 2; fi
if [[ ! -d "${TASK_ROOT}/mmlu_local/subjects" ]]; then echo "[ERROR] Missing MMLU subject data" >&2; exit 2; fi

export PYTHONPATH="${MMLU_ROOT}:${HARNESS_ROOT}:${PYTHONPATH:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

mapfile -t TASKS < <(find "${TASK_ROOT}/mmlu_local" -maxdepth 1 -type f -name 'mmlu_local_*.yaml' -printf '%f\n' | sed 's/\.yaml$//' | sort)
if [[ "${#TASKS[@]}" -ne 57 ]]; then echo "[ERROR] Expected 57 task files, found ${#TASKS[@]}." >&2; exit 2; fi
IFS=',' read -r -a CARD_LIST <<< "${CARDS}"
if [[ "${#CARD_LIST[@]}" -lt 1 ]]; then echo "[ERROR] CARDS is empty." >&2; exit 2; fi
mkdir -p "${OUT_ROOT}"
echo "[MMLU parallel] model=${MODEL_PATH} cards=${CARDS} tasks=${#TASKS[@]} shots=${NUM_FEWSHOT} batch=${BATCH_SIZE}"
echo "[MMLU parallel] output=${OUT_ROOT}"

pids=()
for worker_idx in "${!CARD_LIST[@]}"; do
    card="${CARD_LIST[$worker_idx]}"
    shard_tasks=()
    for task_idx in "${!TASKS[@]}"; do
        if (( task_idx % ${#CARD_LIST[@]} == worker_idx )); then shard_tasks+=("${TASKS[$task_idx]}"); fi
    done
    task_csv="$(IFS=','; printf '%s' "${shard_tasks[*]}")"
    shard_dir="${OUT_ROOT}/shard_${worker_idx}"
    log_file="${OUT_ROOT}/shard_${worker_idx}.log"
    mkdir -p "${shard_dir}"
    (
        export ASCEND_RT_VISIBLE_DEVICES="${card}"
        echo "[worker ${worker_idx}] card=${card} tasks=${task_csv}"
        "${PYTHON_BIN}" "${HARNESS_ROOT}/scripts/run_harness.py" \
            --model hf \
            --model_args "pretrained=${MODEL_PATH},dtype=bfloat16,trust_remote_code=True" \
            --device npu:0 \
            --apply_chat_template \
            --tasks "${task_csv}" \
            --include_path "${TASK_ROOT}" \
            --num_fewshot "${NUM_FEWSHOT}" \
            --batch_size "${BATCH_SIZE}" \
            --output_path "${shard_dir}" \
            --log_samples
        echo "[worker ${worker_idx}] done"
    ) >"${log_file}" 2>&1 &
    pids+=("$!")
done

failed=0
for idx in "${!pids[@]}"; do
    if ! wait "${pids[$idx]}"; then
        echo "[ERROR] worker ${idx} failed. See ${OUT_ROOT}/shard_${idx}.log" >&2
        failed=1
    fi
done
if (( failed )); then exit 1; fi

MERGE_SCRIPT="${HARNESS_ROOT}/scripts/merge_shard_results.py"
if [[ ! -f "${MERGE_SCRIPT}" ]]; then echo "[ERROR] Merge script not found: ${MERGE_SCRIPT}" >&2; exit 2; fi
META="${TASK_ROOT}/mmlu_local/subjects_meta.json"
MERGED="${OUT_ROOT}/merged_per_subject_mmlu.csv"
MERGE_ARGS=("${OUT_ROOT}" --prefix mmlu_local_ --group mmlu_local_subj --output "${MERGED}")
if [[ -f "${META}" ]]; then MERGE_ARGS+=(--expected-meta "${META}"); fi
"${PYTHON_BIN}" "${MERGE_SCRIPT}" "${MERGE_ARGS[@]}"
echo "[SUCCESS] MMLU baseline complete"
echo "CSV: ${MERGED}"

