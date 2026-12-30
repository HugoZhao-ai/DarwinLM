#!/usr/bin/env bash
set -eo pipefail
MODE="${1:-quick-llm}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/opt/miniconda3/envs/msmm/bin/python}"
MODEL_PATH="${MODEL_PATH:-}"
DATA_DIR="${DARWINLM_DATA_DIR:-${ROOT}/data}"
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then source /usr/local/Ascend/ascend-toolkit/set_env.sh || true; fi
if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 || true; fi
set -u
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
if [ ! -x "${PYTHON_BIN}" ]; then echo "[ERROR] Python not found: ${PYTHON_BIN}" >&2; exit 2; fi
"${PYTHON_BIN}" -c 'import torch; import torch_npu; print("[env] torch=",torch.__version__,"npu=",torch.npu.device_count())'
if [ -z "${MODEL_PATH}" ] && [ "${MODE}" != "smoke" ]; then echo "[ERROR] Set MODEL_PATH to the local Qwen2.5-7B-Instruct directory." >&2; exit 2; fi
cd "${ROOT}"
echo "[DarwinLM] mode=${MODE}"
echo "[DarwinLM] model=${MODEL_PATH:-smoke model}"
echo "[DarwinLM] data=${DATA_DIR}"
echo "[DarwinLM] visible_npu=${ASCEND_RT_VISIBLE_DEVICES}"
if [ "${MODE}" = "smoke" ]; then exec env SKIP_ASCEND_ENV=1 bash scripts/run_oneclick.sh smoke; fi
if [ "${MODE}" = "quick" ] || [ "${MODE}" = "quick-llm" ]; then exec env SKIP_ASCEND_ENV=1 PYTHON_BIN="${PYTHON_BIN}" MODEL_PATH="${MODEL_PATH}" DARWINLM_DATA_DIR="${DATA_DIR}" bash scripts/run_oneclick.sh quick-llm; fi
if [ "${MODE}" = "full" ]; then exec env SKIP_ASCEND_ENV=1 PYTHON_BIN="${PYTHON_BIN}" MODEL_PATH="${MODEL_PATH}" DARWINLM_DATA_DIR="${DATA_DIR}" bash scripts/run_oneclick.sh full; fi
echo "[ERROR] mode must be smoke, quick-llm, or full" >&2; exit 2

