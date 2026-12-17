#!/bin/bash
# Run evaluate.py over every trained model, across all experiment sets, with one
# identical protocol so the numbers are comparable between sets.
#
# Model checkpoints live under different roots (ia2c_models, gnn_models, ...), so
# each config stem is resolved against all of them.
#
# Usage:
#   bash_scripts/eval_all_models.sh [out_dir] [--set NAME] [--target T] [--force]
#                                   [--k N] [--env_steps N] [--seed N] [--list]
#
# Examples:
#   bash_scripts/eval_all_models.sh                      # everything -> eval_all/
#   bash_scripts/eval_all_models.sh --list               # show what would run
#   bash_scripts/eval_all_models.sh --set molclr
#   bash_scripts/eval_all_models.sh --set gnn --target d4
#
# Output: <out_dir>/<set>/eval_<stem>.csv  (per-run rows + average + per-env cols)

set -uo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "${SCRIPT_DIR}/.." && pwd)"

# set name -> config glob
SET_NAMES=(rdkit_500k coord_300k molclr gnn rdkit_pretrain adme5_500k adme5_pretrain fxa_phased)
SET_GLOBS=(
    "configs/rdkit_final_500k_*/*/*.json"
    "configs/rdkit_flat_credit_*/*/*.json"
    "configs/rdkit_molclr_*/*/*.json"
    "configs/rdkit_gnn_test/*.json"
    "configs/rdkit_final_pretrain_individual/*/*.json"
    "configs/adme5_final_500k_individual/*/*.json"
    "configs/adme5_final_pretrain_individual/*/*.json"
    "configs/fxa_final_phased_individual/*/*.json"
)
MODEL_ROOTS=(ia2c_models gnn_models ma2c_models ia2c_models_old)

OUT_DIR="eval_all"
WANT_SET=""
WANT_TARGET=""
FORCE=0
LIST=0
K=10
ENV_STEPS=10000
SEED=1

while [ $# -gt 0 ]; do
    case "$1" in
        --set)       shift; WANT_SET="${1:-}" ;;
        --target)    shift; WANT_TARGET="${1:-}" ;;
        --force)     FORCE=1 ;;
        --list)      LIST=1 ;;
        --k)         shift; K="${1:-10}" ;;
        --env_steps) shift; ENV_STEPS="${1:-10000}" ;;
        --seed)      shift; SEED="${1:-1}" ;;
        -*)          echo "unknown option: $1" >&2; exit 2 ;;
        *)           OUT_DIR="$1" ;;
    esac
    shift
done

mkdir -p "$OUT_DIR"
MAIN_LOG="${OUT_DIR}/eval_all_$(date +%Y%m%d_%H%M%S).log"

# renin's eval set only holds 8 molecules; evaluate.py clamps anyway.
n_mols_for() { case "$1" in *renin*) echo 8 ;; *) echo 40 ;; esac; }

find_model() {
    local stem="$1" root d
    for root in "${MODEL_ROOTS[@]}"; do
        shopt -s nullglob
        for d in "${root}"/t_*_"${stem}"; do
            if [ -f "${d}/models.pt" ]; then shopt -u nullglob; echo "$d"; return 0; fi
        done
        shopt -u nullglob
    done
    return 1
}

TOTAL=0; DONE=0; SKIP=0; NOMODEL=0; FAILED=()

for i in "${!SET_NAMES[@]}"; do
    SET="${SET_NAMES[$i]}"
    [ -n "$WANT_SET" ] && [ "$WANT_SET" != "$SET" ] && continue

    shopt -s nullglob
    CONFIGS=(${SET_GLOBS[$i]})
    shopt -u nullglob
    [ ${#CONFIGS[@]} -eq 0 ] && continue

    mkdir -p "${OUT_DIR}/${SET}"
    echo "" | tee -a "$MAIN_LOG"
    echo "=== set: ${SET}  (${#CONFIGS[@]} configs) ===" | tee -a "$MAIN_LOG"

    for CFG in "${CONFIGS[@]}"; do
        STEM="$(basename "$CFG" .json)"
        [ -n "$WANT_TARGET" ] && [[ "$STEM" != *"$WANT_TARGET"* ]] && continue
        TOTAL=$((TOTAL + 1))

        OUT_CSV="${OUT_DIR}/${SET}/eval_${STEM}.csv"
        if [ "$FORCE" -eq 0 ] && [ -f "$OUT_CSV" ]; then
            echo "  SKIP     $STEM (csv exists)" | tee -a "$MAIN_LOG"
            SKIP=$((SKIP + 1)); continue
        fi

        if ! MODEL_DIR="$(find_model "$STEM")"; then
            echo "  NOMODEL  $STEM" | tee -a "$MAIN_LOG"
            NOMODEL=$((NOMODEL + 1)); continue
        fi

        N_MOLS="$(n_mols_for "$STEM")"
        if [ "$LIST" -eq 1 ]; then
            echo "  WOULD RUN $STEM  n_mols=$N_MOLS  model=$MODEL_DIR" | tee -a "$MAIN_LOG"
            continue
        fi

        echo "" | tee -a "$MAIN_LOG"
        echo "  [$(date)] EVAL $STEM  (n_mols=$N_MOLS)" | tee -a "$MAIN_LOG"
        echo "           model=$MODEL_DIR" | tee -a "$MAIN_LOG"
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
            echo "  FAILED   $STEM" | tee -a "$MAIN_LOG"
            FAILED+=("${SET}/${STEM}")
        fi
    done
done

echo "" | tee -a "$MAIN_LOG"
echo "==========================================" | tee -a "$MAIN_LOG"
echo "considered ${TOTAL}; evaluated ${DONE}; skipped ${SKIP}; no model ${NOMODEL}; failed ${#FAILED[@]}" | tee -a "$MAIN_LOG"
[ ${#FAILED[@]} -gt 0 ] && printf '  %s\n' "${FAILED[@]}" | tee -a "$MAIN_LOG"
echo "CSVs under ${OUT_DIR}/<set>/" | tee -a "$MAIN_LOG"
echo "next: python -m plot_utils.merge_eval_counts --eval-dir ${OUT_DIR}" | tee -a "$MAIN_LOG"
echo "==========================================" | tee -a "$MAIN_LOG"

[ ${#FAILED[@]} -eq 0 ]
