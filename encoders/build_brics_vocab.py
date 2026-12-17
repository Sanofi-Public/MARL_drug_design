"""CLI: build a BRICS fragment vocabulary from a SMILES CSV.

Usage
-----
python -m encoders.build_brics_vocab \\
    --input data/inputs/zinc/zinc250k.csv \\
    --output data/vocabularies/brics/brics_vocab_500.csv \\
    --top-v 500 \\
    --limit 100000

For the ZINC250k experiment (100k seed molecules × {250, 500, 1000, 5000}
fragment vocabularies), run this four times with different --top-v.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

from encoders.brics_vocab import build_brics_vocab, iter_smiles_csv, save_vocab


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="SMILES CSV path")
    p.add_argument("--column", default="smiles", help="SMILES column name (default: smiles)")
    p.add_argument("--output", required=True, help="Output vocab CSV path")
    p.add_argument("--top-v", type=int, required=True, help="Vocabulary size cap")
    p.add_argument("--limit", type=int, default=None,
                   help="Limit input to first N SMILES (useful for large corpora)")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    src = iter_smiles_csv(args.input, column=args.column)
    if args.limit:
        src = itertools.islice(src, args.limit)
    smiles = list(src)
    print(f"[vocab] scanning {len(smiles)} SMILES from {args.input}", flush=True)

    vocab = build_brics_vocab(smiles, top_v=args.top_v, verbose=args.verbose)
    print(f"[vocab] top-{args.top_v} fragments → {args.output}")
    save_vocab(vocab, args.output)
    print(f"[vocab] wrote {len(vocab)} rows to {args.output}")


if __name__ == "__main__":
    main()
