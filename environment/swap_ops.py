"""
Standalone BRICS fragment-swap surgery — the swap action, extracted from
SwapBRICSEnvironment._exact_swap so the hybrid (atom + fragment) env can call it
in-process without the subprocess VecEnv machinery.

exact_swap(smiles, bond_idx, new_fragment_smiles): break BRICS bond `bond_idx`,
drop the smaller side, attach `new_fragment_smiles` at the matching attachment
environment. Returns new canonical SMILES or None if invalid.
"""
from __future__ import annotations
from functools import lru_cache
from rdkit import Chem
from rdkit.Chem import BRICS

from environment.brics_ops import get_dummies, join_on_dummies
from environment.brics_compat import BRICS_COMPAT


_BRICS_BOND_CACHE: dict = {}


def find_brics_bonds(smiles: str) -> list:
    """BRICS bonds of `smiles`, MEMOISED.

    This is a pure function of the molecule, but it was being recomputed per ACTION: profiling the
    similarity proposer (planning/context.py sim_children, ~350 swap actions from one parent) showed
    66,144 FindBRICSBonds calls for 9,803 swaps -- ~6.7 per swap, all on the same handful of parents,
    and 81% of the proposer's total runtime. `exact_swap` calls it once per candidate fragment and the
    env's action mask calls it again per step, so a cache pays across the whole system, not just here.

    Returns a COPY so callers cannot mutate the cached list.
    """
    hit = _BRICS_BOND_CACHE.get(smiles)
    if hit is not None:
        return list(hit)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    try:
        out = list(BRICS.FindBRICSBonds(mol))
    except Exception:
        out = []
    if len(_BRICS_BOND_CACHE) > 50000:
        _BRICS_BOND_CACHE.clear()
    _BRICS_BOND_CACHE[smiles] = out
    return list(out)


def frag_key(frag) -> str | None:
    """Structure-only identity of a fragment: canonical SMILES with the BRICS dummy LABELS erased.

    Two fragments with different attachment labels but the same structure (`[8*]CC` vs `[4*]CC`) graft to
    the SAME product, so label-sensitive comparison would miss a self-swap. Accepts a SMILES or a Mol."""
    m = Chem.MolFromSmiles(frag) if isinstance(frag, str) else frag
    if m is None:
        return None
    try:
        m = Chem.Mol(m)
        for a in m.GetAtoms():
            if a.GetAtomicNum() == 0:
                a.SetIsotope(0)
        return Chem.MolToSmiles(m)
    except Exception:
        return None


@lru_cache(maxsize=200000)
def position_info(smiles: str) -> tuple:
    """Per-BRICS-position (kept-side attachment env, DROPPED-fragment key), in FindBRICSBonds order.

    `kd_env` is the BRICS label a swapped-in fragment must be COMPATIBLE with for `exact_swap` to succeed
    (mirrors its keep-bigger-side + single-dummy logic); None where indeterminate.
    The dropped-fragment key identifies the fragment `exact_swap` would REMOVE at this position — grafting
    the same structure back is a legal but IDENTITY swap, which the mask must exclude.
    Cached: the action mask calls this for every molecule every step."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ()
    try:
        bonds = list(BRICS.FindBRICSBonds(mol))
    except Exception:
        return ()
    out = []
    for b in bonds:
        try:
            frag_mols = Chem.GetMolFrags(BRICS.BreakBRICSBonds(mol, bonds=[b]), asMols=True, sanitizeFrags=False)
            if len(frag_mols) != 2:
                out.append((None, None)); continue
            big = frag_mols[0].GetNumHeavyAtoms() >= frag_mols[1].GetNumHeavyAtoms()
            keep, drop = (frag_mols[0], frag_mols[1]) if big else (frag_mols[1], frag_mols[0])
            kd = get_dummies(keep)
            out.append((kd[0][1] if len(kd) == 1 else None, frag_key(drop)))
        except Exception:
            out.append((None, None))
    return tuple(out)


def position_envs(smiles: str) -> tuple:
    """Per-BRICS-position kept-side attachment environment (see `position_info`)."""
    return tuple(e for e, _ in position_info(smiles))


def fragment_envs(frag_smiles: str) -> frozenset:
    """The set of BRICS attachment environments a vocab fragment presents (its [n*] dummy labels)."""
    m = Chem.MolFromSmiles(frag_smiles)
    return frozenset(de for _, de, _ in get_dummies(m)) if m is not None else frozenset()


def n_attachment_points(frag_smiles: str) -> int:
    """Number of BRICS attachment points (dummy atoms) a fragment has. `exact_swap` is a SINGLE-point graft:
    it bonds ONE dummy and leaves the rest as dangling `*` -> the swap is rejected (canonical BRICS keeps all
    attachment points meaningful; we don't H-cap). So the valid-swap mask offers only fragments with ==1."""
    m = Chem.MolFromSmiles(frag_smiles)
    return sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 0) if m is not None else 0


def exact_swap(smiles: str, bond_idx: int, new_frag_smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    bonds = find_brics_bonds(smiles)
    if bond_idx >= len(bonds):
        return None
    # Convention: never edit at a formally charged atom. FindBRICSBonds yields ((i, j), (env_i, env_j));
    # refuse if either endpoint of the bond being broken carries a formal charge in the parent.
    bi, bj = bonds[bond_idx][0]
    if mol.GetAtomWithIdx(bi).GetFormalCharge() != 0 or mol.GetAtomWithIdx(bj).GetFormalCharge() != 0:
        return None
    try:
        fragmented = BRICS.BreakBRICSBonds(mol, bonds=[bonds[bond_idx]])
    except Exception:
        return None
    frag_mols = Chem.GetMolFrags(fragmented, asMols=True, sanitizeFrags=False)
    if len(frag_mols) != 2:
        return None
    keep = frag_mols[0] if frag_mols[0].GetNumHeavyAtoms() >= frag_mols[1].GetNumHeavyAtoms() else frag_mols[1]
    keep_dummies = get_dummies(keep)
    if len(keep_dummies) != 1:
        return None
    kd_idx, kd_env, kd_nbr = keep_dummies[0]

    new_frag = Chem.MolFromSmiles(new_frag_smiles)
    if new_frag is None:
        return None
    # incoming fragment must be neutral -- belt-and-braces if the vocab CSV predates cleanup.
    if any(a.GetFormalCharge() != 0 for a in new_frag.GetAtoms() if a.GetAtomicNum() != 0):
        return None
    compat = BRICS_COMPAT.get(kd_env, set())
    chosen = next(((di, dn) for di, de, dn in get_dummies(new_frag) if de in compat), None)
    if chosen is None:
        return None
    nd_idx, nd_nbr = chosen

    joined = join_on_dummies(keep, kd_idx, kd_nbr, new_frag, nd_idx, nd_nbr)
    if joined is None:
        return None
    new_smi = Chem.MolToSmiles(joined)
    if not new_smi or "*" in new_smi:
        return None
    return new_smi
