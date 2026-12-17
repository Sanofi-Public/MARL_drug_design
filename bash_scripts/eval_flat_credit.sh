#!/bin/bash
# Run standalone evaluation for every trained flat-credit model and write one
# per-run CSV each (including the per-env unique-target columns used for the
# paired per-starting-molecule comparison).
#
# Usage:
#   bash_scripts/eval_flat_credit.sh [out_dir] [--force] [--prefix configs/<name>] [--target d4|fxa|renin] [--variant central|individual]
#
# Examples:
#   bash_scripts/eval_flat_credit.sh
#   bash_scripts/eval_flat_credit.sh eval_flat --force
#   bash_scripts/eval_flat_credit.sh eval_flat --target renin
#   bash_scripts/eval_flat_credit.sh eval_final_500k --prefix configs/rdkit_final_500k
#
# --force:  re-evaluate even if the output CSV already exists.
# --prefix: config root; <prefix>_central and <prefix>_individual are evaluated.
#
# n_mols is per target because env i is pinned to eval molecule i and the eval
# sets differ in size (renin has only 8). evaluate.py also clamps on its own.

set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

OUT_DIR="eval_flat_credit"
FORCE=0
WANT_TARGET=""
WANT_VARIANT=""
PREFIX="configs/rdkit_flat_credit"
K=10
ENV_STEPS=10000
SEED=1

while [ $# -gt 0 ]; do
    case "$1" in
        --force)   FORCE=1 ;;
        --prefix)  shift; PREFIX="${1:-}" ;;
        --target)  shift; WANT_TARGET="${1:-}" ;;
        --variant) shift; WANT_VARIANT="${1:-}" ;;
        --k)       shift; K="${1:-10}" ;;
        --env_steps) shift; ENV_STEPS="${1:-10000}" ;;
        --seed)    shift; SEED="${1:-1}" ;;
        -*)        echo "unknown option: $1" >&2; exit 2 ;;
        *)         OUT_DIR="$1" ;;
    esac
    shift
done

mkdir -p "$OUT_DIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
MAIN_LOG="${OUT_DIR}/eval_flat_credit_${TIMESTAMP}.log"

# Per-target eval-set sizes: renin's eval set only has 8 molecules.
n_mols_for() {
    case "$1" in
        renin) echo 8 ;;
        *)     echo 40 ;;
    esac
}

# save_models writes ia2c_models/t_<steps>_<envs>_<n_steps>_<max_ep>_<gamma>_<stem>.
model_dir_for() {
    local stem="$1" d
    shopt -s nullglob
    local matches=(ia2c_models/t_*_"${stem}")
    shopt -u nullglob
    for d in "${matches[@]}"; do
        if [ -f "${d}/models.pt" ]; then
            echo "$d"
            return 0
        fi
    done
    return 1
}

echo "==========================================" | tee -a "$MAIN_LOG"
echo "Flat-credit evaluation — started $(date)" | tee -a "$MAIN_LOG"
echo "  out_dir=${OUT_DIR} k=${K} env_steps=${ENV_STEPS} seed=${SEED} force=${FORCE}" | tee -a "$MAIN_LOG"
echo "==========================================" | tee -a "$MAIN_LOG"

DONE=0
SKIPPED=0
MATCHED=0
FAILED=()

# Targets are whatever subdirectories exist, so a new target needs no edit here.
mapfile -t TARGETS < <(
    find "${PREFIX}_central" "${PREFIX}_individual" \
        -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null | sort -u
)

if [ ${#TARGETS[@]} -eq 0 ]; then
    echo "no target directories found under ${PREFIX}_{central,individual}" >&2
    exit 1
fi

echo "Targets available: ${TARGETS[*]}" | tee -a "$MAIN_LOG"

for VARIANT in central individual; do
    if [ -n "$WANT_VARIANT" ] && [ "$WANT_VARIANT" != "$VARIANT" ]; then
        continue
    fi
    for TARGET in "${TARGETS[@]}"; do
        if [ -n "$WANT_TARGET" ] && [ "$WANT_TARGET" != "$TARGET" ]; then
            continue
        fi
        MATCHED=$((MATCHED + 1))

        CFG_DIR="${PREFIX}_${VARIANT}/${TARGET}"
        if [ ! -d "$CFG_DIR" ]; then
            echo "config dir not found, skipping: $CFG_DIR" | tee -a "$MAIN_LOG"
            continue
        fi

        N_MOLS=$(n_mols_for "$TARGET")

        shopt -s nullglob
        CONFIGS=("$CFG_DIR"/*.json)
        shopt -u nullglob

        for CFG in "${CONFIGS[@]}"; do
            STEM=$(basename "$CFG" .json)
            OUT_CSV="${OUT_DIR}/eval_${STEM}.csv"

            if [ "$FORCE" -eq 0 ] && [ -f "$OUT_CSV" ]; then
                echo "[$(date)] SKIP   $STEM  (csv exists)" | tee -a "$MAIN_LOG"
                SKIPPED=$((SKIPPED + 1))
                continue
            fi

            if ! MODEL_DIR=$(model_dir_for "$STEM"); then
                echo "[$(date)] NOMODEL $STEM  (no ia2c_models/t_*_${STEM}/models.pt)" | tee -a "$MAIN_LOG"
                FAILED+=("$STEM (no model)")
                continue
            fi

            echo | tee -a "$MAIN_LOG"
            echo "[$(date)] EVAL   $STEM  (n_mols=${N_MOLS})" | tee -a "$MAIN_LOG"
            echo "         model=${MODEL_DIR}" | tee -a "$MAIN_LOG"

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
    done
done

echo | tee -a "$MAIN_LOG"
echo "==========================================" | tee -a "$MAIN_LOG"
if [ "$MATCHED" -eq 0 ]; then
    echo "no config dirs matched (target='${WANT_TARGET}' variant='${WANT_VARIANT}')" | tee -a "$MAIN_LOG"
    echo "  available targets: ${TARGETS[*]}" | tee -a "$MAIN_LOG"
    echo "==========================================" | tee -a "$MAIN_LOG"
    exit 2
fi
echo "Evaluated ${DONE}, skipped ${SKIPPED}, failed ${#FAILED[@]} at $(date)" | tee -a "$MAIN_LOG"
if [ ${#FAILED[@]} -gt 0 ]; then
    printf '  %s\n' "${FAILED[@]}" | tee -a "$MAIN_LOG"
fi
echo "CSVs in ${OUT_DIR}/" | tee -a "$MAIN_LOG"
echo "==========================================" | tee -a "$MAIN_LOG"

[ ${#FAILED[@]} -eq 0 ]
