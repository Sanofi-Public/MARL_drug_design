"""Shared deepFMPO chemistry-aware action mask helpers used by both legacy and modular envs.

Layer 1: code-lookup mask (per-slot: does the flipped code exist in decodings?)
Layer 2: attachment-count filter (join_fragments always fails on mismatched counts)
Layer 3: bond-order signature filter (connect_fragments rejects mismatched bond types)
Layer 4: learn-from-failure cache (state, action) -> known-invalid, populated at step time

All caches are per-fragment-code (or per-molecular-state), so a single instance can be shared
across every parallel env sharing the same decodings dict.
"""
from __future__ import annotations
import re
from typing import Iterable
import numpy as np
from rdkit import Chem
from rdkit.Chem.rdchem import BondType

# Rare-element markers used by deepFMPO fragmentation (see mol_utils.PSE), plus [n*]-style markers.
_RARE_MARKERS = re.compile(r"\[(Yb|Lu|Tm|Er|Ho|Dy|Tb|Gd)\]")
_NUM_MARKER = re.compile(r"\[(\d+)\*(?::\d+)?\]")

# Atomic number 70 = Yb (PSE[MOL_SPLIT_START]); markers are at MOL_SPLIT_START..MOL_SPLIT_START+MAX_FREE-1.
MOL_SPLIT_START = 70

# Process-wide learn-from-failure cache. Key = tuple of active codes in slot order; value = set(action).
_KNOWN_BAD: "dict[tuple, set[int]]" = {}
_KNOWN_BAD_MAX = 200_000


def build_attach_count_cache(decodings: dict) -> dict:
    """count of attachment-point markers per fragment code."""
    out: dict = {}
    for code, mol_bytes in decodings.items():
        try:
            smi = Chem.MolToSmiles(Chem.Mol(mol_bytes))
            out[code] = len(_RARE_MARKERS.findall(smi)) + len(_NUM_MARKER.findall(smi))
        except Exception:
            out[code] = -1
    return out


def build_bond_sig_cache(decodings: dict, mol_split_start: int = MOL_SPLIT_START) -> dict:
    """per-fragment ordered tuple of dangling bond types, in MOL_SPLIT_START+i order."""
    out: dict = {}
    for code, mol_bytes in decodings.items():
        try:
            mol = Chem.Mol(mol_bytes)
            sites = []
            for atom in mol.GetAtoms():
                z = atom.GetAtomicNum()
                if z >= mol_split_start and atom.GetDegree() == 1:
                    nbr = atom.GetNeighbors()[0]
                    bond = mol.GetBondBetweenAtoms(atom.GetIdx(), nbr.GetIdx())
                    sites.append((z, bond.GetBondType()))
            sites.sort(key=lambda t: t[0])
            out[code] = tuple(bt for _z, bt in sites)
        except Exception:
            out[code] = None
    return out


def state_key(curr_mol: np.ndarray) -> tuple:
    """Ordered tuple of active fragment codes; identifies pre-action molecular state."""
    return tuple(
        "".join(str(int(y)) for y in row[1:])
        for row in curr_mol if row[0] == 1
    )


def flip_bit(code: str, bit_pos: int) -> str:
    """Flip bit at position (from right) in binary code string."""
    idx = -(1 + bit_pos)
    bit = "1" if code[idx] == "0" else "0"
    return code[:idx] + bit + (code[idx + 1:] if idx != -1 else "")


def compute_mask(
    curr_mol: np.ndarray,
    n_actions: int,
    max_swap: int,
    valid_action_cache: dict,
    attach_count: dict,
    bond_sig: dict,
    freeze_encodings: Iterable[str] = (),
) -> np.ndarray:
    """Chemistry-aware valid-action mask combining all four filter layers."""
    valid = np.zeros(n_actions, dtype=bool)
    valid[-1] = True  # no-op always valid

    if curr_mol is None:
        return valid

    freeze = set(freeze_encodings) if freeze_encodings else set()

    for frag_idx in range(curr_mol.shape[0]):
        if curr_mol[frag_idx, 0] != 1:
            continue
        code = "".join(str(int(y)) for y in curr_mol[frag_idx, 1:])
        if code in freeze:
            continue
        outg_c = attach_count.get(code, -1)
        outg_s = bond_sig.get(code)
        for swap_bit in valid_action_cache.get(code, set()):
            flipped = flip_bit(code, swap_bit)
            if attach_count.get(flipped, -1) != outg_c:
                continue
            if outg_s is None or bond_sig.get(flipped) != outg_s:
                continue
            valid[frag_idx * max_swap + swap_bit] = True

    bad = _KNOWN_BAD.get(state_key(curr_mol))
    if bad:
        for a in bad:
            if 0 <= a < n_actions:
                valid[a] = False
        valid[-1] = True  # never mask no-op

    return valid


def record_invalid(pre_state_key: tuple, action: int) -> None:
    """Populate _KNOWN_BAD from an observed (state, action) failure."""
    bucket = _KNOWN_BAD.setdefault(pre_state_key, set())
    bucket.add(int(action))
    if len(_KNOWN_BAD) >= _KNOWN_BAD_MAX:
        for k in list(_KNOWN_BAD)[: _KNOWN_BAD_MAX // 10]:
            _KNOWN_BAD.pop(k, None)


def cache_size() -> int:
    return len(_KNOWN_BAD)
