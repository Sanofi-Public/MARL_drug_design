"""MolCLR-backed encoder that drops into our pointer/edit heads in place of HierEncoder.

MolCLR (yuyangw/MolCLR) is a graph-contrastive SSL GIN pretrained on ~10M molecules. We reuse its
ATOM-level message passing as the encoder, while KEEPING our BRICS motif structure for the pointer
(a "position" is still a BRICS bond, indexed into the atom features). Atoms are in RDKit order in
both featurizations, so `pos_bond_atoms` still lines up with these node embeddings.

Measured 2026-08-14 on 4000 goal-pool molecules, linear probe z_mol -> property R^2 (details and the
readout ablation in documentation/preprocessing/ARTEFACT_STATS.md D2):

                                    logP     MolWt      TPSA
    MolCLR, this readout           +0.802    +0.948    +0.866
    hier_encoder_prop.pt           +0.643    +0.648    +0.667

So raw SSL beats the property-fine-tuned HierEncoder on all three, with no property supervision --
but only with the readout below; with MolCLR's own mean-pool it loses badly on MolWt. The earlier
docstring here claimed "0.65-0.80 vs 0.13-0.20"; the second figure was HierEncoder BEFORE property
fine-tuning, so it compared against the wrong baseline.

NOT established: no operator has been trained on this. Probe R^2 is a property of the representation,
not evidence that solve rate or the swap pointer improves.

Interface mirrors HierEncoder: encode_full -> (mol, atom_x, atom_batch); encode_fragments ->
(F, H); attributes atom_hidden == embed_dim == emb_dim (we use the pooled pre-projection node
embedding as the molecule context, so H == E). The GIN backbone (x_embedding{1,2}, gnns,
batch_norms) matches MolCLR's checkpoint keys and loads with strict=False (its feat_lin/out_lin
projection head is dropped — we pool node embeddings ourselves).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_add_pool, global_mean_pool
from torch_geometric.utils import add_self_loops
from utils.resource_paths import resolve_molclr_checkpoint

NUM_ATOM_TYPE = 119        # atomic numbers 1..118 + mask token
NUM_CHIRALITY = 3
NUM_BOND_TYPE = 5          # single/double/triple/aromatic + self-loop
NUM_BOND_DIR = 3
POOL_REF_ATOMS = 24.0      # molecule readout denominator; ~mean heavy atoms in the ZINC250k pool
#                            (23.2). See encode_full -- it is a CONSTANT on purpose.


class GINEConv(MessagePassing):
    """MolCLR's edge-conditioned GIN convolution (verbatim architecture so weights load)."""

    def __init__(self, emb_dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(emb_dim, 2 * emb_dim), nn.ReLU(),
                                 nn.Linear(2 * emb_dim, emb_dim))
        self.edge_embedding1 = nn.Embedding(NUM_BOND_TYPE, emb_dim)
        self.edge_embedding2 = nn.Embedding(NUM_BOND_DIR, emb_dim)

    def forward(self, x, edge_index, edge_attr):
        edge_index = add_self_loops(edge_index, num_nodes=x.size(0))[0]
        self_loop_attr = torch.zeros(x.size(0), 2, device=edge_attr.device, dtype=edge_attr.dtype)
        self_loop_attr[:, 0] = 4                                   # self-loop bond type
        edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)
        edge_emb = self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(edge_attr[:, 1])
        return self.propagate(edge_index, x=x, edge_attr=edge_emb)

    def message(self, x_j, edge_attr):
        return x_j + edge_attr

    def update(self, aggr_out):
        return self.mlp(aggr_out)


class MolCLREncoder(nn.Module):
    def __init__(self, num_layer: int = 5, emb_dim: int = 300):
        super().__init__()
        self.num_layer = num_layer
        self.atom_hidden = emb_dim            # per-atom feature width (pointer sites)
        self.embed_dim = emb_dim              # molecule context = pooled node embeddings
        self.x_embedding1 = nn.Embedding(NUM_ATOM_TYPE, emb_dim)
        self.x_embedding2 = nn.Embedding(NUM_CHIRALITY, emb_dim)
        self.gnns = nn.ModuleList([GINEConv(emb_dim) for _ in range(num_layer)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(emb_dim) for _ in range(num_layer)])

    def _nodes(self, x_molclr, edge_index, edge_attr_molclr):
        """Per-atom embeddings (N, H) from MolCLR features."""
        h = self.x_embedding1(x_molclr[:, 0]) + self.x_embedding2(x_molclr[:, 1])
        for i in range(self.num_layer):
            h = self.gnns[i](h, edge_index, edge_attr_molclr)
            h = self.batch_norms[i](h)
            if i != self.num_layer - 1:
                h = F.relu(h)
        return h

    def encode_full(self, batch):
        """(mol_emb (B, E), atom_x (N, H), atom_batch (N,)). atom_x is indexed by the motif
        graph's `pos_bond_atoms` + `ptr` exactly as HierEncoder's atom-GIN output was.

        READOUT: sum over atoms, divided by a GLOBAL constant rather than by each molecule's own
        atom count. Mean-pooling is intensive -- it discards molecule SIZE, and MolWt is a sum over
        atoms, so no mean of node embeddings can represent it. Measured on 4000 goal-pool molecules
        (documentation/preprocessing/ARTEFACT_STATS.md D2), linear probe R^2:

            global_mean_pool   logP +0.663   MolWt +0.377   TPSA +0.705
            this readout       logP +0.802   MolWt +0.948   TPSA +0.866

        The constant denominator is what makes it usable rather than just correct: a raw sum has
        per-row L2 ~148 against the atom features' ~6.6, and the heads consume [site || mol || ...]
        through one Linear with no standardisation, so the mol block would dominate at init by ~22x.
        Dividing by a FIXED reference count restores that scale while keeping the extensive signal
        (bigger molecule -> bigger vector), which normalising per-molecule or by LayerNorm destroys.
        """
        h = self._nodes(batch.x_molclr, batch.edge_index, batch.edge_attr_molclr)
        mol = global_add_pool(h, batch.batch) / POOL_REF_ATOMS
        return mol, h, batch.batch

    def encode_fragments(self, frag_batch):
        """Standalone fragment embedding via the SAME GIN + mean pool -> (F, H).

        Deliberately still MEAN, unlike `encode_full`. These are the swap pointer's KEYS, and the
        same measurement is a wash here rather than a win: add-pooling moves fragment-property R^2
        MolWt +0.862 -> +0.951 but logP +0.707 -> +0.678 and TPSA +0.912 -> +0.848. A key is about
        which fragment this is, not how much molecule there is, so the intensive readout stays.
        """
        h = self._nodes(frag_batch.x_molclr, frag_batch.edge_index, frag_batch.edge_attr_molclr)
        return global_mean_pool(h, frag_batch.batch)

    def forward(self, batch):
        return self.encode_full(batch)[0]

    # --- persistence ---
    def save(self, path: str) -> None:
        torch.save({"state_dict": self.state_dict(), "emb_dim": self.atom_hidden,
                    "num_layer": self.num_layer, "molclr": True}, path)

    @classmethod
    def load(cls, path: str, device="cpu", **overrides) -> "MolCLREncoder":
        path = resolve_molclr_checkpoint(path)
        ckpt = torch.load(path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:          # our fine-tuned checkpoint
            m = cls(num_layer=ckpt.get("num_layer", 5), emb_dim=ckpt.get("emb_dim", 300),
                    **overrides).to(device)
            m.load_state_dict(ckpt["state_dict"])
        else:                                                        # raw MolCLR GIN checkpoint
            m = cls(**overrides).to(device)
            miss = m.load_state_dict(ckpt, strict=False)
            unexpected = [k for k in miss.unexpected_keys if not k.startswith(("feat_lin", "out_lin"))]
            assert not miss.missing_keys and not unexpected, \
                f"MolCLR load mismatch: missing={miss.missing_keys} unexpected={unexpected}"
        return m
