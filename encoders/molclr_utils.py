"""SMILES → PyG Data helper for MolCLR embedding.

Bridges the fragment-swap env (which speaks SMILES) and the MolCLR encoder
(which expects a PyG Batch carrying x_molclr, edge_index, edge_attr_molclr).

Intended use is a frozen MolCLR encoder producing a molecular context vector
concatenated into the observation, replacing the ad-hoc SharedGNNEncoder path.
"""
from __future__ import annotations
from typing import List
import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data, Batch

from encoders.molclr_feats import molclr_feats


def smiles_to_data(smiles: str) -> Data | None:
    """Build a PyG Data with MolCLR-style featurization, or None on parse failure."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    x_molclr, edge_attr_molclr = molclr_feats(mol)
    # bidirectional edge index in the same order molclr_feats produced edge_attr
    src, dst = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        src += [i, j]
        dst += [j, i]
    edge_index = (torch.tensor([src, dst], dtype=torch.long)
                  if src else torch.zeros((2, 0), dtype=torch.long))
    return Data(
        x_molclr=x_molclr,
        edge_index=edge_index,
        edge_attr_molclr=edge_attr_molclr,
        num_nodes=int(x_molclr.size(0)),
    )


def smiles_to_batch(smiles_list: List[str], device: str = "cpu") -> Batch:
    """Batch multiple SMILES for a single forward pass. Skips unparseable strings by using an empty placeholder."""
    datas = []
    for s in smiles_list:
        d = smiles_to_data(s)
        if d is None:
            # placeholder single-atom node so PyG batching stays well-formed.
            # num_nodes must be explicit because our node features live on x_molclr,
            # not the standard x attribute PyG uses to infer count.
            d = Data(
                x_molclr=torch.zeros((1, 2), dtype=torch.long),
                edge_index=torch.zeros((2, 0), dtype=torch.long),
                edge_attr_molclr=torch.zeros((0, 2), dtype=torch.long),
                num_nodes=1,
            )
        datas.append(d)
    batch = Batch.from_data_list(datas)
    return batch.to(device)


def molclr_delta(in_smiles: str, out_smiles: str, encoder, device: str = "cpu") -> np.ndarray:
    """Return z_after - z_before as a 1D numpy vector.

    Mirrors the SharedGNNEncoder pattern used by wrappers.py: a single fixed-size delta
    embedding appended to the observation.
    """
    with torch.no_grad():
        batch = smiles_to_batch([in_smiles, out_smiles], device=device)
        mol, _atom_x, _atom_batch = encoder.encode_full(batch)  # (2, E)
        delta = mol[1] - mol[0]
    return delta.detach().cpu().numpy().reshape(-1)
