"""
Deterministic BRICS-style fragment joining via direct atom surgery.

WHY THIS EXISTS
---------------
`rdkit.Chem.BRICS.BRICSBuild` is an exhaustive *generator*: it enumerates ALL
possible recombinations of a fragment set and can explode combinatorially
(profiling showed individual calls ranging from ~5ms to >700ms depending on the
molecule). We never need all recombinations — we need ONE specific join at a
chosen attachment point. This module does that join directly with RWMol surgery:
O(number of atoms), no enumeration, no recursion, no variance.

BRICS FRAGMENT ENCODING
-----------------------
A BRICS fragment marks each attachment point with a dummy atom (atomic number 0)
whose ISOTOPE encodes the BRICS environment label. E.g. `[16*]c1ccccc1` is a
benzene with one attachment of environment type 16; the `*` atom has
GetAtomicNum()==0 and GetIsotope()==16.

We still use BRICS for the cheap, non-explosive operations:
  - FindBRICSBonds  : single SMARTS pass to locate breakable bonds
  - BreakBRICSBonds : break specific given bonds (O(bonds))
Only the BUILD step is replaced.
"""
from __future__ import annotations
from rdkit import Chem


def get_dummies(mol) -> list[tuple[int, int, int]]:
    """
    For each dummy atom ([n*]) in `mol`, return (dummy_idx, env_label, neighbor_idx).
    env_label is the BRICS environment type (the dummy's isotope).
    neighbor_idx is the single real atom the dummy is attached to.
    """
    out = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:  # dummy
            nbrs = atom.GetNeighbors()
            if len(nbrs) == 1:
                out.append((atom.GetIdx(), int(atom.GetIsotope()), nbrs[0].GetIdx()))
    return out


def join_on_dummies(molA, dummyA: int, neighborA: int,
                    molB, dummyB: int, neighborB: int):
    """
    Combine molA + molB, form a single bond between neighborA and neighborB,
    and delete both dummy atoms. Returns a sanitized mol, or None on failure.

    Indices dummyA/neighborA refer to molA; dummyB/neighborB refer to molB
    (in their own coordinate spaces — molB indices are offset internally).
    """
    nA = molA.GetNumAtoms()
    combo = Chem.CombineMols(molA, molB)
    rw = Chem.RWMol(combo)

    nbrB_off = neighborB + nA
    dummyB_off = dummyB + nA

    # Form the real bond first (these atoms survive dummy removal).
    rw.AddBond(neighborA, nbrB_off, Chem.BondType.SINGLE)

    # Remove both dummies, highest index first so the lower index stays valid.
    for d in sorted([dummyA, dummyB_off], reverse=True):
        rw.RemoveAtom(d)

    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol


def join_host_fragment(host_mol, frag_mol, compat: dict[int, set[int]]):
    """
    Attach `frag_mol` to the FIRST open dummy of `host_mol`, using the first
    BRICS-compatible dummy on the fragment. Returns (mol, used_host_env) or None.

    `compat` maps a BRICS env label -> set of compatible env labels.
    """
    host_dummies = get_dummies(host_mol)
    frag_dummies = get_dummies(frag_mol)
    if not host_dummies or not frag_dummies:
        return None
    hd_idx, h_env, h_nbr = host_dummies[0]
    allowed = compat.get(h_env, ())
    for fd_idx, f_env, f_nbr in frag_dummies:
        if f_env in allowed:
            joined = join_on_dummies(host_mol, hd_idx, h_nbr, frag_mol, fd_idx, f_nbr)
            if joined is not None:
                return joined, h_env
    return None


def smiles_has_open_dummy(smi: str) -> bool:
    return "*" in smi
