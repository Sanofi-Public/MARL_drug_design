#!/bin/bash
# Final-results pipeline: single agents -> combined checkpoint -> pretrained MARL -> fxa phased.
#
# The stages are ordered because they depend on each other: `combine` needs the
# single-agent checkpoints, and `pretrain`/`phased` need the combined one at
# `algorithm.pre_train_path`.
#
# Usage:
#   bash_scripts/run_final_pipeline.sh [log_dir] [--stage single|combine|pretrain|phased] [--force]
#
# Examples:
#   bash_scripts/run_final_pipeline.sh                          # all stages in order
#   bash_scripts/run_final_pipeline.sh --stage single           # just the 10 single agents
#   bash_scripts/run_final_pipeline.sh --stage combine
#   bash_scripts/run_final_pipeline.sh training_logs --force
#
# --force: retrain/rebuild even when outputs already exist.

set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

SINGLE_DIR="configs/rdkit_final_single_agents"
PRETRAIN_PREFIX="configs/rdkit_final_pretrain"
PHASED_PREFIX="configs/fxa_final_phased"
COMBINE_TARGET="configs/rdkit_final_pretrain_individual/d4/combined_pretrain_500k_d4_rdkit_s16_individual.json"
COMBINE_OUT="ia2c_models/combined_mpo_rdkit_final"

LOGDIR="training_logs"
STAGE="all"
FORCE=()

while [ $# -gt 0 ]; do
    case "$1" in
        --force) FORCE=(--force) ;;
        --stage) shift; STAGE="${1:-all}" ;;
        -*)      echo "unknown option: $1" >&2; exit 2 ;;
        *)       LOGDIR="$1" ;;
    esac
    shift
done

mkdir -p "$LOGDIR"
MAIN_LOG="${LOGDIR}/run_final_pipeline_$(date +%Y%m%d_%H%M%S).log"

banner() {
    echo | tee -a "$MAIN_LOG"
    echo "==========================================" | tee -a "$MAIN_LOG"
    echo "[$(date)] $*" | tee -a "$MAIN_LOG"
    echo "==========================================" | tee -a "$MAIN_LOG"
}

run_stage() { [ "$STAGE" = "all" ] || [ "$STAGE" = "$1" ]; }

# ─── 1. single agents ──────────────────────────────────────────────────────
if run_stage single; then
    banner "STAGE single — $(ls -1 ${SINGLE_DIR}/*.json | wc -l) configs in ${SINGLE_DIR}"
    bash "${SCRIPT_DIR}/run_coord_ablation.sh" "$SINGLE_DIR" "$LOGDIR" \
        ${FORCE[@]+"${FORCE[@]}"} 2>&1 | tee -a "$MAIN_LOG"
fi

# ─── 2. combine into the pretrained checkpoint ─────────────────────────────
if run_stage combine; then
    banner "STAGE combine — ${COMBINE_OUT}"
    if [ -d "$COMBINE_OUT" ] && [ ${#FORCE[@]} -eq 0 ]; then
        echo "already present, skipping (use --force to rebuild)" | tee -a "$MAIN_LOG"
    else
        # Source order must follow properties.names in the target config, so resolve it
        # from the configs rather than hardcoding.
        mapfile -t RESOLVED < <(python - "$COMBINE_TARGET" "$SINGLE_DIR" <<'PY'
import glob, json, os, sys
target, single_dir = sys.argv[1], sys.argv[2]

names = json.load(open(target))["properties"]["names"]
by_prop = {}
for p in sorted(glob.glob(f"{single_dir}/*.json")):
    cfg = json.load(open(p))
    n = cfg["properties"]["names"]
    if len(n) == 1:
        by_prop[n[0]] = p

models, configs = [], []
for n in names:
    cfg_path = by_prop.get(n)
    if cfg_path is None:
        sys.exit(f"no single-agent config for property '{n}' in {single_dir}")
    stem = os.path.basename(cfg_path)[:-5]
    hits = [d for d in glob.glob(f"ia2c_models/t_*_{stem}")
            if os.path.isfile(f"{d}/models.pt")]
    if not hits:
        sys.exit(f"no trained model for '{n}' (expected ia2c_models/t_*_{stem}/models.pt)")
    models.append(hits[0])
    configs.append(cfg_path)

print(" ".join(models))
print(" ".join(configs))
PY
        )
        echo "  properties: $(python -c "import json,sys;print(', '.join(json.load(open(sys.argv[1]))['properties']['names']))" "$COMBINE_TARGET")" | tee -a "$MAIN_LOG"
        echo "  models : ${RESOLVED[0]}" | tee -a "$MAIN_LOG"
        echo "  configs: ${RESOLVED[1]}" | tee -a "$MAIN_LOG"
        python utils/combine_single_agents.py \
            --source_models ${RESOLVED[0]} \
            --source_configs ${RESOLVED[1]} \
            --target_config "$COMBINE_TARGET" \
            --output "$COMBINE_OUT" 2>&1 | tee -a "$MAIN_LOG"
    fi
fi

# ─── 3. pretrained MARL ────────────────────────────────────────────────────
if run_stage pretrain; then
    banner "STAGE pretrain — ${PRETRAIN_PREFIX}_individual"
    if [ ! -d "$COMBINE_OUT" ]; then
        echo "missing ${COMBINE_OUT}; run --stage combine first" | tee -a "$MAIN_LOG"
        exit 1
    fi
    bash "${SCRIPT_DIR}/run_flat_credit.sh" "$LOGDIR" \
        --prefix "$PRETRAIN_PREFIX" --variant individual \
        ${FORCE[@]+"${FORCE[@]}"} 2>&1 | tee -a "$MAIN_LOG"
fi

# ─── 4. fxa phased ─────────────────────────────────────────────────────────
if run_stage phased; then
    banner "STAGE phased — ${PHASED_PREFIX}_individual"
    bash "${SCRIPT_DIR}/run_flat_credit.sh" "$LOGDIR" \
        --prefix "$PHASED_PREFIX" --variant individual \
        ${FORCE[@]+"${FORCE[@]}"} 2>&1 | tee -a "$MAIN_LOG"
fi

banner "pipeline finished (stage=${STAGE})"
