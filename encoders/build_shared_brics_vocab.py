"""CLI: build one shared BRICS vocabulary for the rdkit MPO targets.

deepFMPO pools its fragment library across all three target datasets, so a
per-target BRICS vocabulary is not the matched control -- and renin alone yields
only ~50 fragments. This pools the targets, then tops up from a broad corpus
(e.g. ZINC) to a requested size.

Target fragments are kept first regardless of frequency; the top-up corpus only
fills whatever remains. Ranking the concatenation instead would let the large
corpus dominate the counts and evict the target-specific fragments.

Usage
-----
python -m encoders.build_shared_brics_vocab \\
    --targets data/inputs/targets/solo_d4_train.csv data/inputs/targets/solo_fxa_train.csv data/inputs/targets/solo_renin_train.csv \\
    --topup data/inputs/zinc/zinc100k_train.csv \\
    --topup-limit 20000 \\
    --top-v 715 \\
    --output data/vocabularies/brics/brics_vocab_rdkit_shared_715.csv
"""
from __future__ import annotations

import argparse
import itertools

from encoders.brics_vocab import iter_smiles_csv, rank_brics_fragments, save_vocab


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--targets", nargs="+", required=True,
                   help="Target SMILES CSVs; all their fragments are kept")
    p.add_argument("--topup", default=None,
                   help="Broad corpus CSV used to fill the remaining slots")
    p.add_argument("--topup-limit", type=int, default=20000,
                   help="Max SMILES read from the top-up corpus (default: 20000)")
    p.add_argument("--top-v", type=int, required=True, help="Final vocabulary size")
    p.add_argument("--column", default="smiles")
    p.add_argument("--output", required=True)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    pooled = []
    for path in args.targets:
        smiles = list(iter_smiles_csv(path, column=args.column))
        print(f"[vocab] {len(smiles)} SMILES from {path}", flush=True)
        pooled.extend(smiles)

    print(f"[vocab] fragmenting {len(pooled)} pooled target SMILES...", flush=True)
    vocab = rank_brics_fragments(pooled, verbose=args.verbose)
    print(f"[vocab] {len(vocab)} unique fragments from targets", flush=True)

    if len(vocab) < args.top_v and args.topup:
        have = set(vocab)
        src = iter_smiles_csv(args.topup, column=args.column)
        topup_smiles = list(itertools.islice(src, args.topup_limit))
        print(f"[vocab] fragmenting {len(topup_smiles)} SMILES from {args.topup} "
              f"to fill {args.top_v - len(vocab)} slots...", flush=True)
        added = 0
        for frag in rank_brics_fragments(topup_smiles, verbose=args.verbose):
            if len(vocab) >= args.top_v:
                break
            if frag not in have:
                vocab.append(frag)
                have.add(frag)
                added += 1
        print(f"[vocab] added {added} fragments from top-up corpus", flush=True)

    vocab = vocab[:args.top_v]
    save_vocab(vocab, args.output)
    print(f"[vocab] wrote {len(vocab)} rows to {args.output}")
    if len(vocab) < args.top_v:
        print(f"[vocab] WARNING: only {len(vocab)} available for requested {args.top_v}")


if __name__ == "__main__":
    main()
