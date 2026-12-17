"""MolCLR-style atom/bond featurization (atomic-number + chirality nodes; bond type +
direction edges), matching yuyangw/MolCLR's dataset encoding so its pretrained GIN loads.

Added as extra fields (x_molclr, edge_attr_molclr) on our graph Data objects so a MolCLR
encoder can consume them while keeping OUR motif structure (BRICS positions) for the pointer.
Atom order is RDKit GetAtoms() order — identical to our featurizer — so BRICS position indices
still line up with the MolCLR node embeddings.
"""
from __future__ import annotations
import torch
from rdkit import Chem
from rdkit.Chem.rdchem import BondType as BT

_ATOM = {n: i for i, n in enumerate(range(1, 119))}          # atomic number -> index (0..117)
_CHI = {Chem.rdchem.ChiralType.CHI_UNSPECIFIED: 0, Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW: 1,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW: 2, Chem.rdchem.ChiralType.CHI_OTHER: 0}   # clamp OTHER->0 (Embedding(3))
_BOND = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2, BT.AROMATIC: 3}
_BDIR = {Chem.rdchem.BondDir.NONE: 0, Chem.rdchem.BondDir.ENDUPRIGHT: 1, Chem.rdchem.BondDir.ENDDOWNRIGHT: 2}


def molclr_feats(mol):
    """Return (x_molclr (N,2) long, edge_attr_molclr (2*E,2) long) in the SAME edge order our
    featurizers build (each bond appended for both directions)."""
    x = [[_ATOM.get(a.GetAtomicNum(), 0), _CHI.get(a.GetChiralTag(), 0)] for a in mol.GetAtoms()]
    ea = []
    for b in mol.GetBonds():
        f = [_BOND.get(b.GetBondType(), 0), _BDIR.get(b.GetBondDir(), 0)]
        ea += [f, f]
    x = torch.tensor(x, dtype=torch.long) if x else torch.zeros((1, 2), dtype=torch.long)
    ea = torch.tensor(ea, dtype=torch.long) if ea else torch.zeros((0, 2), dtype=torch.long)
    return x, ea
