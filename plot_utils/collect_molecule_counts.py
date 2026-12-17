"""CLI: record unique target / non-target counts for a set of experiments.

Matches the counts `marl_component_plots.py` reports via
`compute_unique_molecules_over_steps`, but reads only the two columns it needs and
streams in chunks -- the training CSVs run ~230 MB per agent, so loading them whole
costs ~12 GB for a single 18-run set.

Usage
-----
python -m plot_utils.collect_molecule_counts \\
    --configs "configs/rdkit_final_500k_*/*/*.json" \\
    --output analysis/counts_rdkit_500k.csv --set-name rdkit_500k
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from marl_plot_utils import detect_agent_files  # noqa: E402

RESULT_ROOTS = ["ia2c_results", "gnn_results", "ma2c_results",
                "ia2c_results_old", "clearance_results"]
USECOLS = ["End_Smiles", "Target"]
CHUNK = 500_000
KNOWN_TARGETS = ("d4", "fxa", "renin")


def infer_target(cfg_path, stem):
    """Parent directory for nested sets, else the target token inside the stem."""
    parent = os.path.basename(os.path.dirname(cfg_path))
    if parent in KNOWN_TARGETS:
        return parent
    for t in KNOWN_TARGETS:
        if re.search(rf"(^|_){t}(_|$)", stem):
            return t
    return parent


def find_results_dir(stem, extra_roots=()):
    for root in list(extra_roots) + RESULT_ROOTS:
        d = os.path.join(root, stem)
        if os.path.isdir(d) and detect_agent_files(d):
            return d
    return None


def counts_for(data_dir):
    """Unique target / non-target End_Smiles pooled over this run's agents.

    Mirrors compute_unique_molecules_over_steps: the two sets are counted
    independently, and blank / 'nan' SMILES are dropped.
    """
    files = detect_agent_files(data_dir)
    if not files:
        return None, None
    targets, non_targets = set(), set()
    for fname in files:
        path = os.path.join(data_dir, fname)
        if not os.path.isfile(path):
            continue
        for chunk in pd.read_csv(path, usecols=USECOLS, chunksize=CHUNK,
                                 dtype={"End_Smiles": str}):
            smi = chunk["End_Smiles"].astype(str).str.strip()
            ok = smi.notna() & (smi != "") & (smi != "nan")
            tgt = chunk["Target"].astype(str).str.lower().isin(["true", "1"])
            targets.update(smi[ok & tgt])
            non_targets.update(smi[ok & ~tgt])
    if not targets and not non_targets:
        return None, None
    return len(targets), len(non_targets)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", required=True,
                   help="One or more globs matching the experiment config JSONs")
    p.add_argument("--output", required=True)
    p.add_argument("--set-name", default=None)
    p.add_argument("--results-root", nargs="*", default=())
    p.add_argument("--skip-train", action="store_true",
                   help="Only read the *_eval dirs (much faster)")
    args = p.parse_args()

    cfg_paths = sorted({c for g in args.configs for c in glob.glob(g)})
    if not cfg_paths:
        raise SystemExit(f"no configs matched: {args.configs}")
    set_name = args.set_name or args.configs[0].split("/")[1].rstrip("*")

    rows = []
    for cfg_path in cfg_paths:
        stem = os.path.basename(cfg_path)[:-5]
        cfg = json.load(open(cfg_path))
        a, e = cfg["algorithm"], cfg["env"]

        train_dir = find_results_dir(stem, args.results_root)
        eval_dir = None
        if train_dir:
            cand = train_dir + "_eval"
            if os.path.isdir(cand) and detect_agent_files(cand):
                eval_dir = cand

        tt, tn = (None, None)
        if train_dir and not args.skip_train:
            tt, tn = counts_for(train_dir)
        et, en = counts_for(eval_dir) if eval_dir else (None, None)

        rows.append({
            "set": set_name,
            "stem": stem,
            "target": infer_target(cfg_path, stem),
            "seed": cfg.get("seed"),
            "n_agents": a["model"]["n_agents"],
            "centralized_critic": a["model"].get("centralized_critic", False),
            "num_env_steps": a["num_env_steps"],
            "shared_credit": e.get("shared_credit"),
            "shared_credit_scheme": e.get("shared_credit_scheme"),
            "pre_train": a.get("pre_train"),
            "train_unique_targets": tt,
            "train_unique_non_targets": tn,
            "train_total_molecules": None if tt is None else tt + tn,
            "eval_unique_targets": et,
            "eval_unique_non_targets": en,
            "eval_total_molecules": None if et is None else et + en,
            "results_dir": train_dir or "",
        })
        print(f"  {stem:<58} train={tt} eval={et}", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nwrote {args.output}: {len(df)} rows")


if __name__ == "__main__":
    main()
