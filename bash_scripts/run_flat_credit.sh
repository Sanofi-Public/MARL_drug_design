#!/bin/bash
# Train the flat-credit sweeps (env.shared_credit_scheme = "fixed_team") across
# both critic variants and all three targets.
#
# This is a thin wrapper: each <variant>/<target> directory is handed to the
# existing single-directory sweep script, so the completed-model skip logic and
# per-config logging are exactly the same as the other sweeps.
#
# Usage:
#   bash_scripts/run_flat_credit.sh [log_dir] [--force] [--prefix configs/<name>] [--variant central|individual] [--target d4|fxa|renin]
#
# Examples:
#   bash_scripts/run_flat_credit.sh
#   bash_scripts/run_flat_credit.sh training_logs --force
#   bash_scripts/run_flat_credit.sh training_logs --variant central --target fxa
#   bash_scripts/run_flat_credit.sh training_logs --prefix configs/rdkit_final_500k
#
# --force:   rerun every config even if a completed model dir exists.
# --prefix:  config root; <prefix>_central and <prefix>_individual are swept.
# --variant: restrict to one critic variant (default: both).
# --target:  restrict to one target (default: all three).
#
# A failing config does not abort the sweep; the exit status is non-zero if any
# directory failed.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

LOGDIR="training_logs"
FORCE=()
WANT_VARIANT=""
WANT_TARGET=""
PREFIX="configs/rdkit_flat_credit"

while [ $# -gt 0 ]; do
    case "$1" in
        --force)
            FORCE=(--force)
            ;;
        --prefix)
            shift
            PREFIX="${1:-}"
            ;;
        --variant)
            shift
            WANT_VARIANT="${1:-}"
            ;;
        --target)
            shift
            WANT_TARGET="${1:-}"
            ;;
        -*)
            echo "unknown option: $1" >&2
            exit 2
            ;;
        *)
            LOGDIR="$1"
            ;;
    esac
    shift
done

mkdir -p "$LOGDIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
MAIN_LOG="${LOGDIR}/run_flat_credit_${TIMESTAMP}.log"
FAILED=()
MATCHED=0

echo "==========================================" | tee -a "$MAIN_LOG"
echo "Flat-credit sweep (fixed_team) — started $(date)" | tee -a "$MAIN_LOG"
echo "  log_dir=${LOGDIR} force=${#FORCE[@]} variant=${WANT_VARIANT:-all} target=${WANT_TARGET:-all}" | tee -a "$MAIN_LOG"
echo "==========================================" | tee -a "$MAIN_LOG"

run_variant() {
    local variant="$1"
    local parent="$2"
    local runner="$3"

    if [ -n "$WANT_VARIANT" ] && [ "$WANT_VARIANT" != "$variant" ]; then
        return 0
    fi
    if [ ! -d "$parent" ]; then
        echo "config dir not found, skipping: $parent" | tee -a "$MAIN_LOG"
        return 0
    fi

    local sub tgt
    for sub in "$parent"/*/; do
        tgt="$(basename "$sub")"
        if [ -n "$WANT_TARGET" ] && [ "$WANT_TARGET" != "$tgt" ]; then
            continue
        fi
        if ! compgen -G "${sub}*.json" > /dev/null; then
            echo "no configs in ${sub}, skipping" | tee -a "$MAIN_LOG"
            continue
        fi
        MATCHED=$((MATCHED + 1))

        echo | tee -a "$MAIN_LOG"
        echo "##########################################" | tee -a "$MAIN_LOG"
        echo "[$(date)] SWEEP  ${variant}/${tgt}" | tee -a "$MAIN_LOG"
        echo "##########################################" | tee -a "$MAIN_LOG"

        if bash "$runner" "${sub%/}" "$LOGDIR" ${FORCE[@]+"${FORCE[@]}"} 2>&1 | tee -a "$MAIN_LOG"; then
            :
        else
            echo "[$(date)] FAILED ${variant}/${tgt}" | tee -a "$MAIN_LOG"
            FAILED+=("${variant}/${tgt}")
        fi
    done
}

run_variant "central" \
    "${PREFIX}_central" \
    "${SCRIPT_DIR}/run_central_coord.sh"

run_variant "individual" \
    "${PREFIX}_individual" \
    "${SCRIPT_DIR}/run_coord_ablation.sh"

echo | tee -a "$MAIN_LOG"
echo "==========================================" | tee -a "$MAIN_LOG"
if [ "$MATCHED" -eq 0 ]; then
    echo "no config dirs matched (prefix='${PREFIX}' target='${WANT_TARGET}' variant='${WANT_VARIANT}')" | tee -a "$MAIN_LOG"
    shopt -s nullglob
    avail=("${PREFIX}"_*/*/)
    shopt -u nullglob
    if [ ${#avail[@]} -gt 0 ]; then
        echo "  available:" | tee -a "$MAIN_LOG"
        printf '    %s\n' "${avail[@]%/}" | tee -a "$MAIN_LOG"
    fi
    echo "==========================================" | tee -a "$MAIN_LOG"
    exit 2
fi
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "All flat-credit runs complete at $(date)" | tee -a "$MAIN_LOG"
    echo "==========================================" | tee -a "$MAIN_LOG"
else
    echo "Flat-credit sweep finished with ${#FAILED[@]} failed dir(s) at $(date)" | tee -a "$MAIN_LOG"
    printf '  %s\n' "${FAILED[@]}" | tee -a "$MAIN_LOG"
    echo "==========================================" | tee -a "$MAIN_LOG"
    exit 1
fi
