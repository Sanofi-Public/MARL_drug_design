"""CLI: create the data files a BRICS+MolCLR config directory expects.

For every ``*.json`` in a config dir this reads ``deepfmpo.{lead,train,eval}_file``
and ``deepfmpo.brics_vocab_path``, then:

1. Builds the train/eval SMILES split from ``lead_file`` if either is missing.
2. Builds every missing BRICS vocabulary. All sizes sharing a train file come from
   a single fragmentation pass, since a top-V vocab is the first V ranked fragments.

Usage
-----
python -m encoders.prepare_brics_data --config-dir configs/brics_molclr_zinc
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from encoders.brics_vocab import iter_smiles_csv, rank_brics_fragments, save_vocab


def _write_smiles_csv(path: str | Path, smiles: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["smiles"])
        for s in smiles:
            w.writerow([s])


def _vocab_size(cfg: dict, vocab_path: str) -> int:
    size = cfg.get("representation", {}).get("brics", {}).get("vocab_size")
    if size:
        return int(size)
    raise ValueError(
        f"cannot determine vocabulary size for {vocab_path}: "
        "set representation.brics.vocab_size in the config"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-dir", required=True, help="Directory of BRICS+MolCLR configs")
    p.add_argument("--subset-size", type=int, default=100_000,
                   help="Seed molecules drawn from lead_file for the split (default: 100000)")
    p.add_argument("--eval-frac", type=float, default=0.1,
                   help="Fraction of the subset held out for evaluation (default: 0.1)")
    p.add_argument("--seed", type=int, default=0, help="Shuffle seed for the split")
    p.add_argument("--force", action="store_true", help="Rebuild files that already exist")
    args = p.parse_args()

    # Recursive so both flat config dirs and <variant>/<target>/ layouts work.
    configs = sorted(Path(args.config_dir).rglob("*.json"))
    if not configs:
        raise SystemExit(f"no configs found in {args.config_dir}")

    # train_file -> (eval_file, lead_file); train_file -> {vocab_path: size}
    splits: Dict[str, Tuple[str, str]] = {}
    vocabs: Dict[str, Dict[str, int]] = defaultdict(dict)

    for cfg_path in configs:
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("representation", {}).get("type") != "brics_molclr":
            continue
        dfm = cfg["deepfmpo"]
        train_file = dfm["train_file"]
        splits[train_file] = (dfm["eval_file"], dfm["lead_file"])
        vocab_path = dfm.get("brics_vocab_path")
        if vocab_path:
            vocabs[train_file][vocab_path] = _vocab_size(cfg, vocab_path)

    for train_file, (eval_file, lead_file) in splits.items():
        if args.force or not (Path(train_file).exists() and Path(eval_file).exists()):
            if not Path(lead_file).exists():
                raise SystemExit(f"lead_file not found: {lead_file}")
            print(f"[prep] building split from {lead_file}", flush=True)
            pool = list(iter_smiles_csv(lead_file))
            random.Random(args.seed).shuffle(pool)
            pool = pool[:args.subset_size]
            n_eval = int(len(pool) * args.eval_frac)
            _write_smiles_csv(eval_file, pool[:n_eval])
            _write_smiles_csv(train_file, pool[n_eval:])
            print(f"[prep] wrote {len(pool) - n_eval} -> {train_file}, "
                  f"{n_eval} -> {eval_file}", flush=True)
        else:
            print(f"[prep] split present: {train_file}, {eval_file}", flush=True)

        missing = {
            path: size for path, size in vocabs[train_file].items()
            if args.force or not Path(path).exists()
        }
        if not missing:
            print(f"[prep] all vocabularies present for {train_file}", flush=True)
            continue

        print(f"[prep] building {len(missing)} vocabularies from {train_file}: "
              f"{sorted(missing.values())}", flush=True)
        smiles: List[str] = list(iter_smiles_csv(train_file))
        ranked = rank_brics_fragments(smiles, verbose=True)
        print(f"[prep] {len(ranked)} unique fragments found", flush=True)
        for path, size in sorted(missing.items(), key=lambda kv: kv[1]):
            vocab = ranked[:size]
            if len(vocab) < size:
                print(f"[prep] WARNING: only {len(vocab)} fragments available "
                      f"for requested top-{size} ({path})", flush=True)
            save_vocab(vocab, path)
            print(f"[prep] wrote {len(vocab)} rows to {path}", flush=True)


if __name__ == "__main__":
    main()
