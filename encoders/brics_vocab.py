"""BRICS fragment vocabulary construction and persistence.

Feeds the BRICS+MolCLR pipeline (see environment/brics_molclr_env.py). The
vocabulary is a fixed list of BRICS fragment SMILES (each carrying dummy
attachment atoms with isotopes encoding BRICS environment types) sorted by
frequency across a seed corpus (typically ZINC250k). The env's swap action
picks (BRICS bond in current mol, incoming vocab fragment).

This is intentionally lightweight — no featurization, no encoding, just
strings and counts. Featurization is done by MolCLR at runtime.

Example
-------
>>> from encoders.brics_vocab import build_brics_vocab, save_vocab, load_vocab
>>> smiles = ["c1ccccc1Cn2ccnc2", "CN(C)CCN", ...]
>>> vocab = build_brics_vocab(smiles, top_v=500)
>>> save_vocab(vocab, "data/vocabularies/brics/brics_vocab_500.csv")
>>> vocab2 = load_vocab("data/vocabularies/brics/brics_vocab_500.csv")
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Sequence

from rdkit import Chem
from rdkit.Chem import BRICS


def _fragment_one(smiles: str) -> List[str]:
    """Return BRICS-decomposed fragment SMILES for one input mol (empty on failure)."""
    if not smiles:
        return []
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    try:
        frags = BRICS.BRICSDecompose(mol, returnMols=False)
    except Exception:
        return []
    # BRICSDecompose returns a set of SMILES with [n*] dummy atoms
    return [f for f in frags if f]


def rank_brics_fragments(
    smiles_list: Sequence[str], *, verbose: bool = False,
) -> List[str]:
    """Return every BRICS fragment SMILES seen in `smiles_list`, ranked by frequency.

    Fragments are canonicalized before counting so isomeric duplicates collapse.
    Ties broken by SMILES string ordering for determinism. Because the ranking is
    fixed, a top-`V` vocabulary is just the first `V` entries — several vocab sizes
    can be derived from one pass.
    """
    counter: Counter = Counter()
    for i, s in enumerate(smiles_list):
        for f in _fragment_one(s):
            m = Chem.MolFromSmiles(f)
            if m is None:
                continue
            canon = Chem.MolToSmiles(m)
            counter[canon] += 1
        if verbose and (i + 1) % 10_000 == 0:
            print(f"  fragmented {i+1}/{len(smiles_list)} mols, "
                  f"vocab so far = {len(counter)}", flush=True)
    ranked = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    return [smi for smi, _ct in ranked]


def build_brics_vocab(
    smiles_list: Sequence[str], top_v: int, *, verbose: bool = False,
) -> List[str]:
    """Return the top-`top_v` BRICS fragment SMILES by frequency across `smiles_list`."""
    return rank_brics_fragments(smiles_list, verbose=verbose)[:top_v]


def save_vocab(vocab: Sequence[str], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "smiles"])
        for i, s in enumerate(vocab):
            w.writerow([i, s])


def load_vocab(path: str | Path) -> List[str]:
    path = Path(path)
    with path.open() as f:
        r = csv.DictReader(f)
        return [row["smiles"] for row in r]


def iter_smiles_csv(path: str | Path, column: str = "smiles") -> Iterable[str]:
    """Streaming SMILES iterator over a CSV file with a `smiles`-like column."""
    path = Path(path)
    with path.open() as f:
        r = csv.DictReader(f)
        col = column if column in r.fieldnames else r.fieldnames[0]  # type: ignore[operator]
        for row in r:
            s = row.get(col)
            if s:
                yield s
