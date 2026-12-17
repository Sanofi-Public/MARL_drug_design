#!/bin/bash
# Train every JSON config in a given directory sequentially, for INDIVIDUAL
# actor-critic runs (independent critics). Skips any config whose completed model already
# exists at `ia2c_models/t_*_<stem>/models.pt` — the marker `_save_results`
# writes at the end of a successful run.
#
# Usage:
#   bash_scripts/run_coord_ablation.sh <config_dir> [log_dir] [--force]
#
# Examples:
#   bash_scripts/run_coord_ablation.sh configs/rdkit_coord_ablation/fxa
#   bash_scripts/run_coord_ablation.sh configs/rdkit_coord_ablation/renin training_logs
#   bash_scripts/run_coord_ablation.sh configs/rdkit_coord_ablation/d4 training_logs --force
#
# --force: rerun every config even if a completed model dir exists.

set -euo pipefail

# Scoring-dependent runs use REST_UWSGI and REST_UWSGI_INI from the environment.
# Override in your shell if you have a different setup.

if [ $# -lt 1 ]; then
    echo "Usage: $0 <config_dir> [log_dir] [--force]" >&2
    exit 2
fi

CONFIG_DIR="$1"
LOGDIR="${2:-training_logs}"
FORCE=0
for arg in "$@"; do
    if [ "$arg" = "--force" ]; then
        FORCE=1
    fi
done

if [ ! -d "$CONFIG_DIR" ]; then
    echo "config_dir not found: $CONFIG_DIR" >&2
    exit 1
fi

mkdir -p "$LOGDIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TAG=$(basename "$CONFIG_DIR")
MAIN_LOG="${LOGDIR}/run_ablation_${TAG}_${TIMESTAMP}.log"

echo "==========================================" | tee -a "$MAIN_LOG"
echo "Ablation sweep (independent critics): $CONFIG_DIR — started $(date) (force=$FORCE)" | tee -a "$MAIN_LOG"
echo "==========================================" | tee -a "$MAIN_LOG"

mapfile -t CONFIGS < <(find "$CONFIG_DIR" -maxdepth 1 -name '*.json' -type f | sort)

if [ ${#CONFIGS[@]} -eq 0 ]; then
    echo "no configs found in $CONFIG_DIR" | tee -a "$MAIN_LOG"
    exit 1
fi

echo "Found ${#CONFIGS[@]} configs:" | tee -a "$MAIN_LOG"
printf '  %s\n' "${CONFIGS[@]}" | tee -a "$MAIN_LOG"

# Return 0 iff a completed model directory exists for this config stem.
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
echo "All ablation runs complete at $(date)" | tee -a "$MAIN_LOG"
echo "==========================================" | tee -a "$MAIN_LOG"
