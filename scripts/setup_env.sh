#!/usr/bin/env bash
# 一键检查与安装 DarwinLM 运行依赖（自动保护已有昇腾 torch_npu 或 CUDA PyTorch 环境）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# 若在昇腾服务器上且尚未加载 CANN 环境变量，自动尝试加载
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
fi
if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 || true
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "${PYTHON_BIN}" ]; then
    if command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="python3"
    else
        echo "[ERROR] 未找到 python 或 python3，请先激活你的 Conda / 虚拟环境。" >&2
        exit 1
    fi
fi

echo "[1/3] 使用 Python 解释器: $(command -v "${PYTHON_BIN}")"
"${PYTHON_BIN}" --version

echo "[2/3] 检查 PyTorch 环境（不覆盖已有 torch / torch_npu）..."
if ! "${PYTHON_BIN}" -c "import torch; print('  -> 已检测到 torch:', torch.__version__)" 2>/dev/null; then
    echo "  -> 当前环境未安装 torch，正在通过 pip 安装默认 torch..."
    "${PYTHON_BIN}" -m pip install torch
fi

echo "[3/3] 安装/补齐其余轻量依赖（transformers, accelerate, datasets, pyyaml, tqdm, huggingface_hub, safetensors, sentencepiece）..."
PIP_INDEX_ARGS=()
if [ -n "${PIP_INDEX_URL:-}" ]; then
    PIP_INDEX_ARGS=(-i "${PIP_INDEX_URL}")
fi

"${PYTHON_BIN}" -m pip install "${PIP_INDEX_ARGS[@]}" --upgrade-strategy only-if-needed \
    transformers accelerate datasets pyyaml tqdm huggingface_hub safetensors sentencepiece

echo "============================================================"
"${PYTHON_BIN}" - <<'PY'
import torch
from src.device_utils import get_backend_type, get_device
backend = get_backend_type()
dev = get_device()
count = (
    torch.npu.device_count() if backend == "npu"
    else (torch.cuda.device_count() if backend == "cuda" else 1)
)
print(f"[OK] 环境就绪! 计算后端={backend} | 默认设备={dev} | 可见加速卡数量={count}")
PY
echo "============================================================"
