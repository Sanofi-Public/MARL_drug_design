#!/bin/bash
# Train every BRICS+MolCLR config in a directory sequentially. Same
# completion-marker skip logic as the other sweep scripts.
#
# Usage:
#   bash_scripts/run_brics_molclr.sh <config_dir> [log_dir] [--force]
#
# Example:
#   bash_scripts/run_brics_molclr.sh configs/brics_molclr_zinc
#
# Data prep (the train/eval SMILES split and the BRICS vocabularies named in the
# configs) runs automatically below and skips anything already on disk. Pass
# --skip-prep to bypass it, or run it standalone:
#   python -m encoders.prepare_brics_data --config-dir <config_dir>

set -euo pipefail

# Scoring-dependent runs use REST_UWSGI and REST_UWSGI_INI from the environment.

if [ $# -lt 1 ]; then
    echo "Usage: $0 <config_dir> [log_dir] [--force]" >&2
    exit 2
fi

CONFIG_DIR="$1"
LOGDIR="${2:-training_logs}"
FORCE=0
SKIP_PREP=0
for arg in "$@"; do
    if [ "$arg" = "--force" ]; then
        FORCE=1
    elif [ "$arg" = "--skip-prep" ]; then
        SKIP_PREP=1
    fi
done

if [ ! -d "$CONFIG_DIR" ]; then
    echo "config_dir not found: $CONFIG_DIR" >&2
    exit 1
fi

mkdir -p "$LOGDIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TAG=$(basename "$CONFIG_DIR")
MAIN_LOG="${LOGDIR}/run_brics_${TAG}_${TIMESTAMP}.log"

echo "==========================================" | tee -a "$MAIN_LOG"
echo "BRICS+MolCLR sweep: $CONFIG_DIR — started $(date) (force=$FORCE)" | tee -a "$MAIN_LOG"
echo "==========================================" | tee -a "$MAIN_LOG"

mapfile -t CONFIGS < <(find "$CONFIG_DIR" -maxdepth 1 -name '*.json' -type f | sort)

if [ ${#CONFIGS[@]} -eq 0 ]; then
    echo "no configs found in $CONFIG_DIR" | tee -a "$MAIN_LOG"
    exit 1
fi

echo "Found ${#CONFIGS[@]} configs:" | tee -a "$MAIN_LOG"
printf '  %s\n' "${CONFIGS[@]}" | tee -a "$MAIN_LOG"

if [ "$SKIP_PREP" -eq 0 ]; then
    echo | tee -a "$MAIN_LOG"
    echo "[$(date)] PREP   data split + BRICS vocabularies" | tee -a "$MAIN_LOG"
    python -m encoders.prepare_brics_data --config-dir "$CONFIG_DIR" 2>&1 | tee -a "$MAIN_LOG"
fi

already_done() {
    local stem="$1"
    shopt -s nullglob
    local matches=(ia2c_models/t_*_"${stem}")
    shopt -u nullglob
    for d in "${matches[@]}"; do
        if [ -f "${d}/models.pt" ]; then
            return 0
        fi
    done
    return 1
}

for CFG in "${CONFIGS[@]}"; do
    STEM=$(basename "$CFG" .json)
    RUN_LOG="${LOGDIR}/${STEM}_${TIMESTAMP}.log"

    if [ "$FORCE" -eq 0 ] && already_done "$STEM"; then
        echo | tee -a "$MAIN_LOG"
        echo "[$(date)] SKIP   $STEM  (model already saved)" | tee -a "$MAIN_LOG"
        continue
    fi

    echo | tee -a "$MAIN_LOG"
    echo "==========================================" | tee -a "$MAIN_LOG"
    echo "[$(date)] TRAIN  $CFG" | tee -a "$MAIN_LOG"
    echo "==========================================" | tee -a "$MAIN_LOG"

    python train.py --config "$CFG" 2>&1 | tee "$RUN_LOG"
done

echo | tee -a "$MAIN_LOG"
echo "==========================================" | tee -a "$MAIN_LOG"
echo "All BRICS+MolCLR runs complete at $(date)" | tee -a "$MAIN_LOG"
echo "==========================================" | tee -a "$MAIN_LOG"
