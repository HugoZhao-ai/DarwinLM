#!/usr/bin/env bash
# 一键下载校准/搜索/评测数据集（以及可选下载开源教师模型）
# 用法示例：
#   1) 仅下载数据集 + 生成冒烟测试小模型：
#      bash scripts/download_data.sh
#   2) 同时下载开源教师模型（如 Qwen2.5-7B-Instruct 或 Llama-3.1-8B）：
#      MODEL_ID="Qwen/Qwen2.5-7B-Instruct" bash scripts/download_data.sh
#   3) 国内服务器可显式指定镜像（脚本也会在直连不通时自动切到 hf-mirror.com）：
#      HF_ENDPOINT="https://hf-mirror.com" MODEL_ID="Qwen/Qwen2.5-3B" bash scripts/download_data.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "${PYTHON_BIN}" ]; then
    if command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
    else
        PYTHON_BIN="python3"
    fi
fi

DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data}"
FINEWEB_DOCS="${FINEWEB_DOCS:-4000}"   # 默认流式拉取 4000 篇（约 4M~5M tokens，仅 ~20MB，避免下载 27GB 全量包）
MODEL_ID="${MODEL_ID:-}"
MODEL_SAVE_DIR="${MODEL_SAVE_DIR:-}"

CMD=("${PYTHON_BIN}" -u scripts/prepare_assets.py --data-dir "${DATA_DIR}" --download-datasets --fineweb-docs "${FINEWEB_DOCS}" --make-smoke-assets)

if [ -n "${MODEL_ID}" ]; then
    CMD+=(--download-model "${MODEL_ID}")
    if [ -n "${MODEL_SAVE_DIR}" ]; then
        CMD+=(--model-save-dir "${MODEL_SAVE_DIR}")
    fi
fi

echo "[download_data] 开始准备数据与模型资产..."
"${CMD[@]}"
echo "[download_data] 全部完成！数据目录: ${DATA_DIR}"
