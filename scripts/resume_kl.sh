#!/usr/bin/env bash
# Restart search and export using a complete database from the SAME checkpoint.
# Example: bash scripts/resume_kl.sh outputs/qwen25_7b_kl_test_v3/db
set -eo pipefail
cd "$(dirname "$0")/.."
DB=${1:?Pass the existing db directory as argument 1}
PY=${PYTHON_BIN:-/opt/miniconda3/envs/msmm/bin/python}
MODEL=${MODEL_PATH:-$PWD/models/Qwen2.5-7B-Instruct}
OUT=${RESUME_OUT:-$PWD/outputs/kl-restart-$(date +%Y%m%d-%H%M%S)}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0}
export DARWINLM_DATA_DIR=${DARWINLM_DATA_DIR:-$PWD/data}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then source /usr/local/Ascend/ascend-toolkit/set_env.sh || echo "[warn] check CANN environment"; fi
if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 || echo "[warn] check ATB environment"; fi
set -u
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
echo "[restart] db=$DB output=$OUT"
"$PY" - "$MODEL" "$DB" "${TARGET_LEVEL:-3}" <<'PY'
import json, sys, torch
from pathlib import Path
model, db = map(Path, sys.argv[1:3])
n = json.loads((model / 'config.json').read_text())['num_hidden_layers']
meta = torch.load(db / 'metadata.pth', map_location='cpu', weights_only=True)
levels = len(meta['cols_removed_attn'])
if len(meta['cols_removed_mlp']) != levels or not 0 < int(sys.argv[3]) < levels - 1:
    raise SystemExit('Invalid level count or target level')
for i in range(n):
    for name in ('mlp.down_proj', 'self_attn.o_proj'):
        for level in range(levels):
            p = db / f'model.layers.{i}.{name}' / f'{level}.pth'
            if not p.is_file() or not p.stat().st_size:
                raise SystemExit(f'Missing or empty: {p}')
print(f'[db] {2*n} modules, {levels} levels')
PY
common=(--model_name_or_path "$MODEL" --sparse_weights_path "$DB" --dtype "${DTYPE:-bfloat16}" --attn_implementation sdpa --device npu:0 --eval_sequence_length 512)
echo '[Step 2/3] KL search (2 stages)'
"$PY" -u evo_struct_prune_search.py "${common[@]}" \
  --calibration_data wikitext2 --calibration_sequence_length 512 \
  --calibration_tokens 1024 --training_tokens 1024 --eval_datasets wikitext2 \
  --offspring "${OFFSPRING:-2}" --generations "${GENERATIONS:-1}" --save_freq 1 --eval_every 1 --target_level "${TARGET_LEVEL:-3}" \
  --survivors_per_selection 2 1 --tokens_per_selection 512 1024 \
  --training_tokens_per_selection 0 512 --fitness_fn kl --low_mem_eval \
  --output_dir "$OUT/search"
echo '[Step 3/3] Export'
"$PY" -u export_pruned_model.py "${common[@]}" \
  --sparse_config_path "$OUT/search/best_config.txt" --eval_dataset wikitext2 \
  --output_dir "$OUT/exported_model"
echo "[SUCCESS] $OUT/exported_model"
