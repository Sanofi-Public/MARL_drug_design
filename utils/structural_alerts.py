"""Structural-alert filtering (PAINS / toxicity SMARTS).

Vendored from the older framework's ``plots/filter.py`` so this repo is
self-contained, with three changes:

* the SMARTS table is parsed and compiled once and cached, instead of being
  re-read and re-compiled for every molecule;
* matches are counted directly, rather than recorded with ``mol.SetProp`` and
  counted via ``GetPropNames`` -- which also picked up unrelated properties
  already present on the molecule;
* the unused ``ref`` branch is dropped (it called ``warnings.filters``, a list,
  as if it were a function).

The table is TSV with a ``Name``/``SMARTS`` header -- see ``data/filters/sma_passed.tsv``.
"""
from __future__ import annotations

import csv
from functools import lru_cache

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DEFAULT_ALERT_PATH = "data/filters/sma_passed.tsv"


@lru_cache(maxsize=8)
def load_alerts(path: str = DEFAULT_ALERT_PATH):
    """[(name, compiled SMARTS)] for every parsable row; cached per path."""
    out = []
    with open(path) as fh:
        for i, row in enumerate(csv.reader(fh, delimiter="\t")):
            if i == 0 or len(row) < 2:
                continue
            patt = Chem.MolFromSmarts(row[1])
            if patt is not None:
                out.append((row[0], patt))
    return tuple(out)


def matching_alerts(mol, path: str = DEFAULT_ALERT_PATH):
    """Names of every alert this molecule matches."""
    if mol is None:
        return []
    return [name for name, patt in load_alerts(path) if mol.HasSubstructMatch(patt)]


def alerts(mol, args=None):
    """0 if the molecule raises no structural alert, 1 otherwise.

    Signature kept compatible with the original ``plots.filter.alerts``.
    """
    path = (args or {}).get("alert_collection_path", DEFAULT_ALERT_PATH)
    return int(bool(matching_alerts(mol, path)))
