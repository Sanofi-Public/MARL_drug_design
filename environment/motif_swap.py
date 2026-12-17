"""TWO-POINT (linker/core) BRICS swaps -- replacing a motif that has a bond on each side.

WHY THIS EXISTS. `environment/swap_ops.exact_swap` breaks ONE BRICS bond, keeps the larger side and
grafts a SINGLE-attachment fragment. `HybridVecEnv._compat_vec` therefore ends in `& self._frag_single`,
and the consequence is larger than it looks:

  * 141 of the 300 vocab fragments (every multi-attachment one) are legal in ZERO states, so
    1128 of the 2400 swap actions (47%) are permanently dead
  * measured over 1482 ZINC molecules, only 40.4% of BRICS motifs are degree-1. **56.6% are
    degree-2** -- the linkers and cores -- and none of them can be replaced at all

So the action space can only decorate a molecule's periphery; it can never touch its scaffold. For a
property like logP that is largely decorative this costs little. For similarity to a large reference
it is binding: fexofenadine's own core fragments (para-phenylene, 4-substituted piperidine) are both
2-attachment, hence legal in 0.0% of states.

THE CONVENTION, established empirically rather than assumed. `BreakBRICSBonds` labels each dummy with
its OWN side's BRICS label, and `exact_swap` requires the incoming fragment's label to be COMPATIBLE
with the RETAINED side's label. So for a motif attached by a bond with labels (own=l1, partner=l2),
the socket presents `l2` and a replacement needs a dummy label in `BRICS_COMPAT[l2]`. The motif's own
l1 satisfies this by construction, which is the identity-swap case.

DEGREE IS A PARAMETER, NOT A CONSTANT. The splice below was always general in `d` -- it loops over
the site's sockets and reconnects each retained piece -- so "degree 3+ costs disproportionate splice
complexity" was never true of this file; only two hard gates (`assignments`, `motif_swap`) and the
env's `_frag_two` mask enforced d <= 2. The real cost is PERMUTATION: d! assignments of the
fragment's dummies onto the site's sockets, which is 2 at d=2 and 6 at d=3, both negligible. The
gates are now `MAX_MOTIF_DEGREE`.

Degree-3 motifs are ~3.0% of BRICS motifs, so this is not a large share of the action space -- but
share is the wrong measure when the target is fixed. Fexofenadine's tertiary carbinol
`[8*]C([8*])([8*])O` is degree-3, and no amount of degree-2 coverage can install it.

PERMUTATION. For a degree-2 site the fragment's two dummies can be assigned to the two sockets two
ways. Measured on the vocab's 128 two-attachment fragments: 32 have identical labels AND symmetric
attachment points (both assignments give the SAME molecule), 70 have different labels (only one
assignment is usually label-legal), and **26 are same-label but asymmetric -- genuinely two different
products**, which is regiochemistry (ortho vs meta on a substituted ring). This module returns the
assignment as an explicit argument rather than choosing, so the caller can expose those 26 as extra
vocabulary entries instead of hiding a chemical decision inside the transition.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import permutations

from rdkit import Chem

from environment.brics_compat import BRICS_COMPAT
from environment.swap_ops import find_brics_bonds, frag_key

# Largest motif degree the splice will attempt. `assignments` enumerates d! dummy->socket mappings
# inside the action mask, so this bounds a factorial in the hot path: d=3 -> 6, d=4 -> 24.
# `HybridVecEnv(max_swap_degree=...)` clamps to this and defaults to 2, which is the behaviour every
# property operator was trained under.
MAX_MOTIF_DEGREE = 3


@lru_cache(maxsize=200_000)
def _motif_sites_cached(smiles: str):
    """Every BRICS motif of `smiles`, as (atom_indices, [(socket_atom, socket_label), ...]).

    A motif is a connected component of the molecule graph with the BRICS bonds removed; its DEGREE
    is the number of BRICS bonds incident to it, and equals the attachment count a replacement
    fragment must have. Sites are ordered by their lowest atom index so the indexing is stable.
    """
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return []
    bonds = find_brics_bonds(smiles)
    if not bonds:
        return []
    cut = {tuple(sorted(b[0])) for b in bonds}

    parent = list(range(mol.GetNumAtoms()))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if tuple(sorted((i, j))) in cut:
            continue
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    groups, sockets = {}, {}
    for a in range(mol.GetNumAtoms()):
        groups.setdefault(find(a), []).append(a)
    for (a1, a2), (l1, l2) in bonds:
        # motif of a1 attaches to atom a2, which presents ITS OWN label l2 as the socket
        sockets.setdefault(find(a1), []).append((a2, int(l2)))
        sockets.setdefault(find(a2), []).append((a1, int(l1)))

    out = []
    for root in sorted(groups, key=lambda r: min(groups[r])):
        out.append((tuple(sorted(groups[root])), tuple(sockets.get(root, ()))))
    return tuple(out)


def motif_sites(smiles: str):
    """Cached. The action mask calls this for every molecule every step."""
    return _motif_sites_cached(smiles)


@lru_cache(maxsize=200_000)
def motif_site_keys(smiles: str):
    """Per site, a canonical key for the substructure being REPLACED.

    Used to exclude IDENTITY 2-point swaps the same way `exclude_self_swap` does for 1-point ones:
    grafting back what we just removed succeeds and returns the same molecule, which live-locks a
    greedy policy (the state cannot change, so the same action is re-chosen forever).

    THE KEY KEEPS THE ATTACHMENT DUMMIES, and both sides of the comparison go through `frag_key`.
    Deleting the dummies instead (what this did before, via a now-removed `frag_strip_key`) silently
    failed to match in three ways, because removing an attachment point changes the neighbour's
    valence: the site said `CC` where the fragment said `[CH]C`, `O=S(=O)c1ccccc1` where the fragment
    said `O=[SH](=O)c1ccccc1`, and an aromatic ring that lost a substituent failed to sanitise so its
    fragment key was None and matched NOTHING. Measured over 120 ZINC molecules that admitted 29
    identity motif swaps as legal -- mask-legal actions returning the parent unchanged, i.e. a free
    no-op paying exactly 0 reward, which is precisely what a greedy policy collapses onto.
    """
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return ()
    return tuple(_site_frag_key(mol, atoms, socks) for atoms, socks in motif_sites(smiles))


def _site_frag_key(mol, atoms, socks):
    """`frag_key` of the motif at one site, rebuilt standalone with a dummy per socket bond."""
    aset = set(atoms)
    rw, idx = Chem.RWMol(), {}
    for a in atoms:
        idx[a] = rw.AddAtom(Chem.Atom(mol.GetAtomWithIdx(a)))
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in aset and j in aset:
            rw.AddBond(idx[i], idx[j], b.GetBondType())
    for ext, _lab in socks:                      # one dummy per socket, on the motif-side atom
        for nb in mol.GetAtomWithIdx(ext).GetNeighbors():
            if nb.GetIdx() in aset:
                d = rw.AddAtom(Chem.Atom(0))
                rw.AddBond(idx[nb.GetIdx()], d,
                           mol.GetBondBetweenAtoms(ext, nb.GetIdx()).GetBondType())
                break
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        return frag_key(m)
    except Exception:
        return None


@lru_cache(maxsize=200_000)
def nostereo_key(key):
    """`key` with stereochemistry erased. Two fragments sharing this may still differ ONLY by stereo.

    That distinction cannot be settled by the keys: `motif_swap` installs the incoming fragment's
    stereo faithfully (grafting `[4*][C@H]([8*])C` and `[4*][C@@H]([8*])C` gives genuinely different
    molecules), so erasing stereo from the exclusion key would forbid real stereo-inversion moves --
    but rebuilding a site's motif as a standalone fragment does NOT always recover the parent's tag,
    because a centre whose only other neighbours are two identical dummies stops being a stereocentre
    and RDKit drops the tag. Callers therefore use this to find the few AMBIGUOUS candidates and
    settle them by actually running the graft. Measured at 0.46 candidates per molecule.
    """
    if not key:
        return None
    m = Chem.MolFromSmiles(key)
    return None if m is None else Chem.MolToSmiles(m, isomericSmiles=False)


def frag_dummies(frag_mol):
    """[(dummy_idx, label, neighbour_idx)] for a vocab fragment."""
    out = []
    for a in frag_mol.GetAtoms():
        if a.GetAtomicNum() == 0:
            nbrs = list(a.GetNeighbors())
            if len(nbrs) != 1:
                return []
            out.append((a.GetIdx(), a.GetIsotope(), nbrs[0].GetIdx()))
    return out


def assignments(site_sockets, dummies):
    """Every label-legal way to map this fragment's dummies onto this site's sockets.

    Degree 1 -> at most 1; degree 2 -> at most 2 (the regiochemical pair); degree 3 -> at most 6.
    Returns a list of tuples aligned with `site_sockets`, each entry a (dummy_idx, neighbour_idx).

    The enumeration is `d!` permutations, which is why `MAX_MOTIF_DEGREE` exists as a bound rather
    than the function being unrestricted: d=4 is 24 and d=5 is 120 assignments PER (site, fragment)
    pair, evaluated inside the action mask for every molecule every step.
    """
    d = len(site_sockets)
    if d != len(dummies) or not (1 <= d <= MAX_MOTIF_DEGREE):
        return []
    orders = permutations(range(d))
    out = []
    for order in orders:
        ok = True
        for (_socket_atom, slab), di in zip(site_sockets, order):
            if dummies[di][1] not in BRICS_COMPAT.get(slab, set()):
                ok = False
                break
        if ok:
            out.append(tuple((dummies[di][0], dummies[di][2]) for di in order))
    return out


def motif_swap(smiles: str, site_idx: int, frag_smiles: str, perm: int = 0) -> str | None:
    """Replace motif `site_idx` of `smiles` with `frag_smiles`, using label-legal assignment `perm`.

    Generalises `exact_swap` from one severed bond to `d`: break the motif's `d` bonds, discard it,
    and join each retained piece to the incoming fragment. The BRICS motif graph is a tree (BRICS
    only cuts acyclic single bonds), so removing a degree-`d` motif always leaves exactly `d` pieces
    and the splice reconnects them THROUGH the new fragment -- which for d=2 is scaffold hopping and
    for d=3 replaces a branch point.

    Returns None if the site does not exist, the degrees disagree, no label-legal assignment exists,
    `perm` is out of range, or the spliced molecule does not sanitize.
    """
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    sites = motif_sites(smiles)
    if not (0 <= site_idx < len(sites)):
        return None
    motif_atoms, site_sockets = sites[site_idx]
    if not (1 <= len(site_sockets) <= MAX_MOTIF_DEGREE):
        return None

    frag = Chem.MolFromSmiles(frag_smiles) if frag_smiles else None
    if frag is None:
        return None
    dummies = frag_dummies(frag)
    if not dummies:
        return None
    opts = assignments(site_sockets, dummies)
    if perm >= len(opts):
        return None
    chosen = opts[perm]

    combo = Chem.RWMol(Chem.CombineMols(mol, frag))
    off = mol.GetNumAtoms()
    for (socket_atom, _slab), (_di, nbr) in zip(site_sockets, chosen):
        combo.AddBond(int(socket_atom), off + int(nbr), Chem.BondType.SINGLE)

    # delete the replaced motif and the fragment's dummy atoms, high index first so the
    # earlier indices stay valid
    drop = sorted([int(a) for a in motif_atoms] + [off + int(d[0]) for d in dummies], reverse=True)
    for i in drop:
        combo.RemoveAtom(i)

    out = combo.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return None
    smi = Chem.MolToSmiles(out)
    if not smi or "*" in smi or "." in smi:      # "." = the splice left it disconnected
        return None
    return smi
