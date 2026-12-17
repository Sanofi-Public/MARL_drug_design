#!/bin/bash
# Cascading fXa phased optimisation.
#
# Each phase trains, then its target molecules are filtered and ranked, and the
# surviving compounds become the starting set for the next phase:
#
#   phase1  (3 agents)  leads            -> pick -> data/results/fxa_phases/phase1_results.csv
#   phase2  (4 agents)  phase1_results   -> pick -> data/results/fxa_phases/phase2_results.csv
#   phase3  (6 agents)  phase2_results   -> pick -> data/results/fxa_phases/phase3_results.csv  (final set)
#
# Selection per phase (plot_utils/pick_compounds.py): drop structural alerts
# (data/filters/sma_passed.tsv), keep SA score <= cutoff, then rank by the primary
# property and pick diversely.
#
# The phase2/3 configs read data/results/fxa_phases/phase{1,2}_results.csv, so the phases MUST run
# in order -- running phase2 alone reuses whatever selection is already on disk.
#
# Usage:
#   bash_scripts/run_fxa_phased_cascade.sh [--variant pre|nopre] [--k 100]
#                                          [--sa_cutoff 5.0] [--from-phase N]
#                                          [--force] [--dry-run]
#
# Examples:
#   bash_scripts/run_fxa_phased_cascade.sh                      # pretrained, all 3 phases
#   bash_scripts/run_fxa_phased_cascade.sh --variant nopre
#   bash_scripts/run_fxa_phased_cascade.sh --from-phase 2       # resume
#   bash_scripts/run_fxa_phased_cascade.sh --dry-run

set -uo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "${SCRIPT_DIR}/.." && pwd)"

VARIANT="pre"
K=100
SA_CUTOFF=5.0
PRIMARY_PROP="fxa-pic50"
FROM_PHASE=1
FORCE=0
DRY=0
LOGDIR="training_logs"

while [ $# -gt 0 ]; do
    case "$1" in
        --variant)    shift; VARIANT="${1:-pre}" ;;
        --k)          shift; K="${1:-100}" ;;
        --sa_cutoff)  shift; SA_CUTOFF="${1:-5.0}" ;;
        --primary)    shift; PRIMARY_PROP="${1:-}" ;;
        --from-phase) shift; FROM_PHASE="${1:-1}" ;;
        --force)      FORCE=1 ;;
        --dry-run)    DRY=1 ;;
        -*)           echo "unknown option: $1" >&2; exit 2 ;;
        *)            LOGDIR="$1" ;;
    esac
    shift
done

mkdir -p "$LOGDIR"
MAIN_LOG="${LOGDIR}/fxa_cascade_${VARIANT}_$(date +%Y%m%d_%H%M%S).log"

say() { echo "$@" | tee -a "$MAIN_LOG"; }
run() { if [ "$DRY" -eq 1 ]; then say "    DRY: $*"; else "$@" 2>&1 | tee -a "$MAIN_LOG"; return "${PIPESTATUS[0]}"; fi; }

find_model() {
    local stem="$1" d
    shopt -s nullglob
    for d in ia2c_models/t_*_"${stem}"; do
        [ -f "${d}/models.pt" ] && { shopt -u nullglob; echo "$d"; return 0; }
    done
    shopt -u nullglob
    return 1
}

say "=========================================="
say "fXa cascade  variant=${VARIANT}  k=${K}  SA<=${SA_CUTOFF}  from phase ${FROM_PHASE}"
say "started $(date)"
say "=========================================="

for PHASE in 1 2 3; do
    [ "$PHASE" -lt "$FROM_PHASE" ] && continue

    STEM="fxa_phase${PHASE}_${VARIANT}_individual"
    CFG="configs/fxa_final_phased_individual/phase${PHASE}/${STEM}.json"
    RESULTS="ia2c_results/${STEM}"
    PICKED="data/results/fxa_phases/phase${PHASE}_results.csv"

    say ""
    say "########## PHASE ${PHASE} ##########"
    if [ ! -f "$CFG" ]; then
        say "  config not found: $CFG"; exit 1
    fi

    # A pretrained phase needs its own combined checkpoint: the phases differ in
    # both property set and agent count, so one shared checkpoint cannot serve them.
    if [ "$VARIANT" = "pre" ]; then
        CKPT="$(python -c "import json,sys;print(json.load(open('$CFG'))['algorithm']['pre_train_path'])")"
        if [ ! -d "$CKPT" ]; then
            say "  missing pre_train checkpoint: $CKPT"
            say "  build it with utils/combine_single_agents.py before running this phase"
            exit 1
        fi
        say "  checkpoint: $CKPT"
    fi

    # ---- train -------------------------------------------------------------
    if [ "$FORCE" -eq 0 ] && find_model "$STEM" >/dev/null; then
        say "  [$(date)] SKIP train (model exists)"
    else
        say "  [$(date)] TRAIN $CFG"
        if ! run python train.py --config "$CFG"; then
            say "  training FAILED for phase ${PHASE}"; exit 1
        fi
    fi

    # Phase 3 feeds nothing downstream, but its selection IS the final deliverable,
    # so it goes through the same alert / SA / ranking filter as the others.

    # ---- extract molecules -------------------------------------------------
    say "  [$(date)] EXTRACT molecules from ${RESULTS}"
    if [ "$DRY" -eq 0 ] && [ ! -d "$RESULTS" ]; then
        say "  results dir not found: $RESULTS"; exit 1
    fi
    if ! run python -m plot_utils.extract_phase_molecules \
            --data_dir "$RESULTS" --config "$CFG"; then
        say "  extraction FAILED for phase ${PHASE}"; exit 1
    fi

    # ---- select ------------------------------------------------------------
    say "  [$(date)] PICK up to ${K} (no alerts, SA<=${SA_CUTOFF}) -> ${PICKED}"
    if [ "$FORCE" -eq 0 ] && [ -f "$PICKED" ] && [ "$DRY" -eq 0 ]; then
        say "  NOTE ${PICKED} exists and will be overwritten"
    fi
    if ! run python plot_utils/pick_compounds.py \
            --csv "${RESULTS}/unique_target_molecules.csv" \
            --props_csv "${RESULTS}/unique_target_molecules_with_props.csv" \
            --k "$K" \
            --sa_cutoff "$SA_CUTOFF" \
            --alert_path data/filters/sma_passed.tsv \
            --primary_prop "$PRIMARY_PROP" \
            --output "$PICKED"; then
        say "  selection FAILED for phase ${PHASE}"; exit 1
    fi

    if [ "$DRY" -eq 0 ]; then
        N_PICKED=$(($(wc -l < "$PICKED") - 1))
        if [ "$PHASE" -eq 3 ]; then
            say "  -> ${N_PICKED} final compounds in ${PICKED}"
        else
            say "  -> ${N_PICKED} compounds carried into phase $((PHASE + 1))"
        fi
    fi
done

say ""
say "=========================================="
say "cascade finished $(date)"
say "=========================================="
