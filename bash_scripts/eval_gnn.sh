#!/bin/bash
# Evaluate the GNN/MolCLR models with evaluate.py so their numbers are directly
# comparable to the flat-credit and 500k evaluations.
#
# These live outside the usual layout: configs are flat in configs/rdkit_gnn_test/
# and checkpoints are under gnn_models/ rather than ia2c_models/, so this is a
# small dedicated runner rather than a flag on eval_flat_credit.sh.
#
# Usage:
#   bash_scripts/eval_gnn.sh [out_dir] [--force] [--target d4|fxa|renin]

set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT_DIR="eval_gnn"
FORCE=0
WANT_TARGET=""
K=10
ENV_STEPS=10000
SEED=1

while [ $# -gt 0 ]; do
    case "$1" in
        --force)     FORCE=1 ;;
        --target)    shift; WANT_TARGET="${1:-}" ;;
        --k)         shift; K="${1:-10}" ;;
        --env_steps) shift; ENV_STEPS="${1:-10000}" ;;
        --seed)      shift; SEED="${1:-1}" ;;
        -*)          echo "unknown option: $1" >&2; exit 2 ;;
        *)           OUT_DIR="$1" ;;
    esac
    shift
done

mkdir -p "$OUT_DIR"
MAIN_LOG="${OUT_DIR}/eval_gnn_$(date +%Y%m%d_%H%M%S).log"

# renin's eval set only has 8 molecules; evaluate.py clamps anyway.
n_mols_for() { case "$1" in renin) echo 8 ;; *) echo 40 ;; esac; }

DONE=0
FAILED=()

for CFG in configs/rdkit_gnn_test/*.json; do
    STEM=$(basename "$CFG" .json)
    TARGET=$(echo "$STEM" | sed -E 's/.*no_pretrain_([a-z0-9]+)_gnn.*/\1/')

    if [ -n "$WANT_TARGET" ] && [ "$WANT_TARGET" != "$TARGET" ]; then
        continue
    fi

    OUT_CSV="${OUT_DIR}/eval_${STEM}.csv"
    if [ "$FORCE" -eq 0 ] && [ -f "$OUT_CSV" ]; then
        echo "[$(date)] SKIP   $STEM (csv exists)" | tee -a "$MAIN_LOG"
        continue
    fi

    shopt -s nullglob
    MATCHES=(gnn_models/t_*_"${STEM}")
    shopt -u nullglob
    MODEL_DIR=""
    for d in "${MATCHES[@]}"; do
        [ -f "${d}/models.pt" ] && MODEL_DIR="$d" && break
    done
    if [ -z "$MODEL_DIR" ]; then
        echo "[$(date)] NOMODEL $STEM" | tee -a "$MAIN_LOG"
        FAILED+=("$STEM (no model)")
        continue
    fi

    N_MOLS=$(n_mols_for "$TARGET")
    echo | tee -a "$MAIN_LOG"
    echo "[$(date)] EVAL   $STEM (target=$TARGET n_mols=$N_MOLS)" | tee -a "$MAIN_LOG"

    if python evaluate.py \
            --config "$CFG" \
            --model_dir "$MODEL_DIR" \
            --k "$K" \
            --n_mols "$N_MOLS" \
            --env_steps "$ENV_STEPS" \
            --seed "$SEED" \
            --output_csv "$OUT_CSV" 2>&1 | tee -a "$MAIN_LOG"; then
        DONE=$((DONE + 1))
    else
        echo "[$(date)] FAILED $STEM" | tee -a "$MAIN_LOG"
        FAILED+=("$STEM")
    fi
done

echo | tee -a "$MAIN_LOG"
echo "Evaluated ${DONE}, failed ${#FAILED[@]}; CSVs in ${OUT_DIR}/" | tee -a "$MAIN_LOG"
[ ${#FAILED[@]} -eq 0 ] || { printf '  %s\n' "${FAILED[@]}" | tee -a "$MAIN_LOG"; exit 1; }
