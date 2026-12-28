#!/usr/bin/env bash
# DarwinLM 一键全流程启动脚本（支持昇腾 NPU / NVIDIA GPU / CPU）
#
# 模式 1：一键冒烟测试（< 1 分钟跑通 [建库 -> 进化搜索 -> 拼接导出] 全闭环，显存占用 < 1GB，支持共用繁忙芯片）
#   bash scripts/run_oneclick.sh smoke
#
# 模式 2：一键跑正式大模型（自动读取模型 config.json 计算对齐昇腾 Cube 的各档剪枝列数，无需手工算维度！）
#   MODEL_PATH="/path/to/Llama-3.1-8B" bash scripts/run_oneclick.sh full
#   # 指定昇腾芯片（如仅用 0 号卡）：
#   ASCEND_RT_VISIBLE_DEVICES=0 MODEL_PATH="./models/Qwen2.5-7B-Instruct" bash scripts/run_oneclick.sh full
#   # 指定 NVIDIA GPU（如仅用 0 号卡）：
#   CUDA_VISIBLE_DEVICES=0 MODEL_PATH="./models/Llama-3.1-8B" bash scripts/run_oneclick.sh full
set -euo pipefail

MODE="${1:-smoke}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# 自动加载昇腾 CANN 环境（若存在且未手动禁用）
if [ "${SKIP_ASCEND_ENV:-0}" != "1" ]; then
    if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
        # shellcheck disable=SC1091
        source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
    fi
    if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then
        # shellcheck disable=SC1091
        source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 || true
    fi
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "${PYTHON_BIN}" ]; then
    if command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
    else
        PYTHON_BIN="python3"
    fi
fi

export DARWINLM_DATA_DIR="${DARWINLM_DATA_DIR:-${REPO_ROOT}/data}"
export TOKENIZERS_PARALLELISM=false

TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/outputs/${MODE}-${TIMESTAMP}}"
DB_DIR="${OUT_ROOT}/db"
SEARCH_DIR="${OUT_ROOT}/search"
EXPORT_DIR="${OUT_ROOT}/exported_model"
mkdir -p "${DB_DIR}" "${SEARCH_DIR}" "${EXPORT_DIR}"

LOG_FILE="${OUT_ROOT}/run.log"
echo "============================================================"
echo "[DarwinLM One-Click] 模式: ${MODE}"
echo "[DarwinLM One-Click] 输出目录: ${OUT_ROOT}"
echo "[DarwinLM One-Click] 日志文件: ${LOG_FILE}"
echo "============================================================"

if [ "${MODE}" = "smoke" ]; then
    MODEL_PATH="${MODEL_PATH:-${REPO_ROOT}/models/tiny-llama-smoke}"
    if [ ! -f "${MODEL_PATH}/config.json" ] || [ ! -f "${DARWINLM_DATA_DIR}/wikitext2_train.jsonl" ]; then
        echo "[0/3] 正在生成本地离线冒烟模型与数据资产..."
        "${PYTHON_BIN}" -u scripts/prepare_assets.py \
            --data-dir "${DARWINLM_DATA_DIR}" \
            --make-smoke-assets \
            --smoke-model-dir "${MODEL_PATH}" 2>&1 | tee -a "${LOG_FILE}"
    fi
    CALIB_DATA="${CALIB_DATA:-wikitext2}"
    EVAL_DATASETS="${EVAL_DATASETS:-wikitext2}"
    SEQ_LEN="${SEQ_LEN:-128}"
    PRUNE_CALIB_TOKENS="${PRUNE_CALIB_TOKENS:-1024}"
    SEARCH_CALIB_TOKENS="${SEARCH_CALIB_TOKENS:-1024}"
    SEARCH_TRAIN_TOKENS="${SEARCH_TRAIN_TOKENS:-1024}"
    SEARCH_EVAL_TOKENS="${SEARCH_EVAL_TOKENS:-1024}"
    NUM_LEVELS="${NUM_LEVELS:-5}"
    TARGET_LEVEL="${TARGET_LEVEL:-2}"
    GENERATIONS="${GENERATIONS:-3}"
    OFFSPRING="${OFFSPRING:-4}"
    SURVIVORS=(2 1)
    SEL_TOKENS=(256 512)
    SEL_TRAIN_TOKENS=(0 256)
    DTYPE="${DTYPE:-float32}"
elif [ "${MODE}" = "full" ] || [ "${MODE}" = "quick-llm" ]; then
    if [ -z "${MODEL_PATH:-}" ]; then
        echo "[ERROR] 正式模式请指定 MODEL_PATH，例如：" >&2
        echo "  MODEL_PATH=./models/Llama-3.1-8B bash scripts/run_oneclick.sh full" >&2
        exit 1
    fi
    if [ -f "${DARWINLM_DATA_DIR}/fineweb_edu_train.jsonl" ]; then
        DEFAULT_CALIB="fineweb_edu"
    else
        DEFAULT_CALIB="wikitext2"
    fi
    CALIB_DATA="${CALIB_DATA:-${DEFAULT_CALIB}}"
    EVAL_DATASETS="${EVAL_DATASETS:-wikitext2}"
    NUM_LEVELS="${NUM_LEVELS:-11}"
    TARGET_LEVEL="${TARGET_LEVEL:-3}"
    DTYPE="${DTYPE:-bfloat16}"

    if [ "${MODE}" = "quick-llm" ]; then
        # 真模型快速验证档（约 15~30 分钟跑完 8B/9B 全流程）
        SEQ_LEN="${SEQ_LEN:-1024}"
        PRUNE_CALIB_TOKENS="${PRUNE_CALIB_TOKENS:-32768}"
        SEARCH_CALIB_TOKENS="${SEARCH_CALIB_TOKENS:-16384}"
        SEARCH_TRAIN_TOKENS="${SEARCH_TRAIN_TOKENS:-32768}"
        SEARCH_EVAL_TOKENS="${SEARCH_EVAL_TOKENS:-16384}"
        GENERATIONS="${GENERATIONS:-10}"
        OFFSPRING="${OFFSPRING:-8}"
        SURVIVORS=(4 2 1)
        SEL_TOKENS=(1024 2048 4096)
        SEL_TRAIN_TOKENS=(0 4096 8192)
    else
        # 论文标准搜索档（可通过环境变量按需覆盖）
        SEQ_LEN="${SEQ_LEN:-2048}"
        PRUNE_CALIB_TOKENS="${PRUNE_CALIB_TOKENS:-524288}"
        SEARCH_CALIB_TOKENS="${SEARCH_CALIB_TOKENS:-65536}"
        SEARCH_TRAIN_TOKENS="${SEARCH_TRAIN_TOKENS:-262144}"
        SEARCH_EVAL_TOKENS="${SEARCH_EVAL_TOKENS:-65536}"
        GENERATIONS="${GENERATIONS:-100}"
        OFFSPRING="${OFFSPRING:-16}"
        SURVIVORS=(8 4 2 1)
        SEL_TOKENS=(1024 2048 4096 8192)
        SEL_TRAIN_TOKENS=(4096 16384 32768 65536)
    fi
else
    echo "[ERROR] 未知模式 '${MODE}'。可选模式: smoke | quick-llm | full" >&2
    exit 1
fi

# 根据模型 config.json 自动计算与 head_dim 及昇腾 Cube 块对齐的剪枝档位
readarray -t LEVEL_LINES < <("${PYTHON_BIN}" - "${MODEL_PATH}" "${NUM_LEVELS}" <<'PY'
import json, math, os, sys
from transformers import AutoConfig

model_path = sys.argv[1]
num_levels = int(sys.argv[2])
cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
hidden = cfg.hidden_size
heads = cfg.num_attention_heads
head_dim = getattr(cfg, "head_dim", None) or (hidden // heads)
attn_total = heads * head_dim
mlp_total = cfg.intermediate_size

# MLP 对齐粒度：大模型对齐 128（贴合昇腾 Cube），极小冒烟模型对齐 16
mlp_align = 128 if mlp_total >= 1024 else 16

attn_cols = []
mlp_cols = []
for idx in range(num_levels):
    ratio = idx / (num_levels - 1)
    if idx == 0:
        a_rm, m_rm = 0, 0
    elif idx == num_levels - 1:
        a_rm, m_rm = attn_total, mlp_total
    else:
        heads_rm = max(1, min(heads - 1, round(heads * ratio)))
        a_rm = heads_rm * head_dim
        blocks_total = mlp_total // mlp_align
        blocks_rm = max(1, min(blocks_total - 1, round(blocks_total * ratio)))
        m_rm = blocks_rm * mlp_align
    attn_cols.append(a_rm)
    mlp_cols.append(m_rm)

# 确保严格单调递增无重复（若层很窄则自动去重收缩档位）
pairs = []
seen_a, seen_m = set(), set()
for a, m in zip(attn_cols, mlp_cols):
    if a not in seen_a and m not in seen_m:
        pairs.append((a, m))
        seen_a.add(a)
        seen_m.add(m)

print(" ".join(str(p[0]) for p in pairs))
print(" ".join(str(p[1]) for p in pairs))
print(str(len(pairs)))
PY
)

COLS_REMOVED_ATTN="${COLS_REMOVED_ATTN:-${LEVEL_LINES[0]}}"
COLS_REMOVED_MLP="${COLS_REMOVED_MLP:-${LEVEL_LINES[1]}}"
ACTUAL_LEVELS="${LEVEL_LINES[2]}"
if [ "${TARGET_LEVEL}" -ge "${ACTUAL_LEVELS}" ]; then
    TARGET_LEVEL=$(( ACTUAL_LEVELS / 2 ))
fi

echo "  -> 模型路径: ${MODEL_PATH}" | tee -a "${LOG_FILE}"
echo "  -> 自动对齐剪枝档位 (${ACTUAL_LEVELS} 档, target_level=${TARGET_LEVEL}):" | tee -a "${LOG_FILE}"
echo "     COLS_REMOVED_ATTN: ${COLS_REMOVED_ATTN}" | tee -a "${LOG_FILE}"
echo "     COLS_REMOVED_MLP : ${COLS_REMOVED_MLP}" | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "[Step 1/3] 构建结构化二阶剪枝候选权重库 (struct_prune.py)..." | tee -a "${LOG_FILE}"
# shellcheck disable=SC2086
"${PYTHON_BIN}" -u struct_prune.py \
    --model_name_or_path "${MODEL_PATH}" \
    --prunable_modules '.*layers.*((q|k|v|o|gate|up|down)_proj)$' \
    --pre_block_modules model.embed_tokens model.rotary_emb \
    --block_modules model.layers \
    --calibration_data "${CALIB_DATA}" \
    --calibration_tokens "${PRUNE_CALIB_TOKENS}" \
    --calibration_sequence_length "${SEQ_LEN}" \
    --cols_removed_attn ${COLS_REMOVED_ATTN} \
    --cols_removed_mlp ${COLS_REMOVED_MLP} \
    --mlp_prune_name "down_proj" \
    --attn_prune_name "o_proj" \
    --low_cpu_mem_usage \
    --cpu_offload_modules \
    --cpu_offload_activations \
    --verbose \
    --dtype "${DTYPE}" \
    --attn_implementation sdpa \
    --save_dir "${DB_DIR}" 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "[Step 2/3] 执行训练感知的多阶段进化架构搜索 (evo_struct_prune_search.py)..." | tee -a "${LOG_FILE}"
# shellcheck disable=SC2086
"${PYTHON_BIN}" -u evo_struct_prune_search.py \
    --model_name_or_path "${MODEL_PATH}" \
    --calibration_data "${CALIB_DATA}" \
    --calibration_tokens "${SEARCH_CALIB_TOKENS}" \
    --training_tokens "${SEARCH_TRAIN_TOKENS}" \
    --eval_tokens "${SEARCH_EVAL_TOKENS}" \
    --eval_datasets ${EVAL_DATASETS} \
    --eval_sequence_length "${SEQ_LEN}" \
    --calibration_sequence_length "${SEQ_LEN}" \
    --sparse_weights_path "${DB_DIR}" \
    --offspring "${OFFSPRING}" \
    --generations "${GENERATIONS}" \
    --eval_every 1 \
    --survivors_per_selection "${SURVIVORS[@]}" \
    --tokens_per_selection "${SEL_TOKENS[@]}" \
    --training_tokens_per_selection "${SEL_TRAIN_TOKENS[@]}" \
    --target_level "${TARGET_LEVEL}" \
    --dtype "${DTYPE}" \
    --attn_implementation sdpa \
    --fitness_fn kl \
    --low_mem_eval \
    --output_dir "${SEARCH_DIR}" 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "[Step 3/3] 拼接最优搜索架构、校验困惑度并导出模型 (export_pruned_model.py)..." | tee -a "${LOG_FILE}"
"${PYTHON_BIN}" -u export_pruned_model.py \
    --model_name_or_path "${MODEL_PATH}" \
    --sparse_weights_path "${DB_DIR}" \
    --sparse_config_path "${SEARCH_DIR}/best_config.txt" \
    --output_dir "${EXPORT_DIR}" \
    --dtype "${DTYPE}" \
    --attn_implementation sdpa \
    --eval_dataset wikitext2 \
    --eval_tokens "${SEARCH_EVAL_TOKENS}" \
    --eval_sequence_length "${SEQ_LEN}" 2>&1 | tee -a "${LOG_FILE}"

echo "============================================================" | tee -a "${LOG_FILE}"
echo "[SUCCESS] 全流程运行成功！" | tee -a "${LOG_FILE}"
echo "  - 候选权重库  : ${DB_DIR}" | tee -a "${LOG_FILE}"
echo "  - 最优架构配置: ${SEARCH_DIR}/best_config.txt" | tee -a "${LOG_FILE}"
echo "  - 搜索结果汇总: ${SEARCH_DIR}/search_summary.json" | tee -a "${LOG_FILE}"
echo "  - 导出模型目录: ${EXPORT_DIR} (见 export_summary.json)" | tee -a "${LOG_FILE}"
echo "============================================================" | tee -a "${LOG_FILE}"
