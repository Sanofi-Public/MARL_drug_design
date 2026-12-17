"""CLI: fold evaluate.py results into the counts CSVs and build a cross-set summary.

`collect_molecule_counts.py` reports the counts logged *during* training, which are
not comparable across runs: the periodic eval is a few episodes of a stochastic
policy against whatever buffer state exists at that moment. evaluate.py instead
runs a fixed protocol (pinned start molecules, fixed step budget, k repeats, fixed
seed), so those are the numbers to compare on.

Usage
-----
python -m plot_utils.merge_eval_counts --eval-dir eval_all
python -m plot_utils.merge_eval_counts --eval-dir eval_all --counts analysis/counts_molclr.csv
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd


def read_eval_csv(path):
    """Mean/sd over the per-run rows; the trailing 'average' row is recomputed."""
    df = pd.read_csv(path)
    runs = df[df["run"].astype(str).str.lower() != "average"].copy()
    for c in runs.columns:
        if c != "run":
            runs[c] = pd.to_numeric(runs[c], errors="coerce")
    if runs.empty:
        return None
    env_cols = [c for c in runs.columns if c.startswith("env_")]
    tgt = runs["unique_targets"]
    tot = runs["total_molecules"]
    return {
        "evalpy_k": len(runs),
        "evalpy_n_mols": len(env_cols),
        "evalpy_mean_unique_targets": round(float(tgt.mean()), 2),
        "evalpy_sd_unique_targets": round(float(tgt.std(ddof=1)), 2) if len(runs) > 1 else np.nan,
        "evalpy_min_unique_targets": int(tgt.min()),
        "evalpy_max_unique_targets": int(tgt.max()),
        "evalpy_mean_total_molecules": round(float(tot.mean()), 2),
        "evalpy_hit_rate_pct": round(100 * float((tgt / tot).mean()), 3),
        "evalpy_csv": path,
    }


def index_eval_dir(eval_dirs):
    """stem -> metrics, over <dir>/**/eval_<stem>.csv for every given directory."""
    out = {}
    for eval_dir in eval_dirs:
        for path in sorted(glob.glob(os.path.join(eval_dir, "**", "eval_*.csv"),
                                      recursive=True)):
            stem = os.path.basename(path)[len("eval_"):-len(".csv")]
            rec = read_eval_csv(path)
            if rec:
                out[stem] = rec
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", nargs="+",
                   default=["eval_all", "eval_flat_credit", "eval_gnn"],
                   help="Directories written by evaluate.py / eval_all_models.sh")
    p.add_argument("--counts", nargs="*", default=None,
                   help="counts_*.csv files to update (default: analysis/counts_*.csv)")
    p.add_argument("--summary", default="analysis/eval_summary_all.csv",
                   help="Combined cross-set table to write")
    args = p.parse_args()

    evals = index_eval_dir(args.eval_dir)
    if not evals:
        raise SystemExit(f"no eval_*.csv found under {args.eval_dir}")
    print(f"found {len(evals)} evaluate.py results under {', '.join(args.eval_dir)}\n")

    counts_files = args.counts or sorted(glob.glob("analysis/counts_*.csv"))
    NEW = ["evalpy_k", "evalpy_n_mols", "evalpy_mean_unique_targets",
           "evalpy_sd_unique_targets", "evalpy_min_unique_targets",
           "evalpy_max_unique_targets", "evalpy_mean_total_molecules",
           "evalpy_hit_rate_pct", "evalpy_csv"]

    merged = []
    for cf in counts_files:
        df = pd.read_csv(cf)
        if "stem" not in df.columns:
            print(f"  skip {cf} (no 'stem' column)")
            continue
        for col in NEW:
            df[col] = df["stem"].map(lambda s: evals.get(s, {}).get(col))
        df.to_csv(cf, index=False)
        hit = df["evalpy_mean_unique_targets"].notna().sum()
        print(f"  {cf:<44} {hit}/{len(df)} rows matched")
        merged.append(df)

    if merged:
        allcols = pd.concat(merged, ignore_index=True)
        allcols = allcols[allcols["evalpy_mean_unique_targets"].notna()]
        os.makedirs(os.path.dirname(args.summary) or ".", exist_ok=True)
        allcols.to_csv(args.summary, index=False)
        print(f"\nwrote {args.summary}: {len(allcols)} evaluated runs")

        show = ["set", "target", "seed", "num_env_steps", "centralized_critic",
                "evalpy_n_mols", "evalpy_mean_unique_targets",
                "evalpy_sd_unique_targets", "evalpy_hit_rate_pct"]
        show = [c for c in show if c in allcols.columns]
        print("\n=== evaluate.py means (comparable within a target) ===")
        print(allcols.sort_values(["target", "set"])[show].to_string(index=False))

        if {"set", "target", "evalpy_mean_unique_targets"} <= set(allcols.columns):
            print("\n=== mean unique targets by set x target ===")
            piv = allcols.pivot_table(index="set", columns="target",
                                      values="evalpy_mean_unique_targets", aggfunc="mean")
            print(piv.round(1).to_string())


if __name__ == "__main__":
    main()
