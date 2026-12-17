"""Project generated molecules and reference drugs into 2D chemical space.

Reads the cleaned ChEMBL reference (`data/references/chembl_drugs_11k_clean.csv`) and
every `molecules_with_properties.csv` found under `analysis/`, computes ECFP4
Morgan fingerprints, then plots a t-SNE and (optionally) a UMAP projection
colored by source. Any extra CSV placed directly under `analysis/` that has a
`smiles` column (e.g. a DrugBank export) is picked up automatically.

Usage (from repo root, inside the `marlenv` conda env):
    python utils/chemspace_projection.py
    python utils/chemspace_projection.py --method both --max-per-group 3000
    python utils/chemspace_projection.py --comparison-dir analysis/libinvent_vs_molclr --method tsne

Comparison mode makes one plot per target (D4, FXa, renin), using
`MolCLR eval.csv` and `LIBINVENT.csv` in each target subfolder. Titles and
legends identify the methods as MARL-MolCLR and LibINVENT. These are ECFP4
projections of the generated molecules, not MolCLR embedding projections.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = REPO_ROOT / "analysis"
DATA_DIR = REPO_ROOT / "data"
REFERENCE_FILE = DATA_DIR / "references" / "chembl_drugs_11k_clean.csv"
LEADS_FILE = DATA_DIR / "inputs" / "targets" / "fxa_leads.csv"
LEADS_LABEL = "FXa leads (start)"
GENERATED_FILENAME = "molecules_with_properties.csv"
PHASE_RESULT_GLOB = "phase*_results.csv"

FP_RADIUS = 2
FP_N_BITS = 2048


@dataclass
class MoleculeSet:
    label: str
    smiles: list[str]
    fingerprints: np.ndarray  # shape (n, FP_N_BITS), dtype=uint8


def _canonicalize(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def _fingerprint(smiles: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, nBits=FP_N_BITS)
    arr = np.zeros((FP_N_BITS,), dtype=np.uint8)
    from rdkit.DataStructs import ConvertToNumpyArray

    ConvertToNumpyArray(bv, arr)
    return arr


def _load_smiles(path: Path) -> list[str]:
    df = pd.read_csv(path)
    col_map = {c.lower(): c for c in df.columns}
    if "smiles" not in col_map:
        raise ValueError(f"{path} has no 'smiles' column (case-insensitive)")
    return df[col_map["smiles"]].dropna().astype(str).tolist()


def _build_set(
    label: str,
    smiles: Iterable[str],
    max_size: int | None,
    rng: np.random.Generator,
) -> MoleculeSet:
    seen: set[str] = set()
    canon: list[str] = []
    for s in smiles:
        c = _canonicalize(s)
        if c is None or c in seen:
            continue
        seen.add(c)
        canon.append(c)

    if max_size is not None and len(canon) > max_size:
        idx = rng.choice(len(canon), size=max_size, replace=False)
        canon = [canon[i] for i in idx]

    fps: list[np.ndarray] = []
    kept: list[str] = []
    for s in canon:
        fp = _fingerprint(s)
        if fp is None:
            continue
        fps.append(fp)
        kept.append(s)

    if not fps:
        raise ValueError(f"No valid molecules for group '{label}' from source data")

    return MoleculeSet(label=label, smiles=kept, fingerprints=np.stack(fps))


def _discover_sources(analysis_dir: Path, data_dir: Path) -> list[tuple[str, Path]]:
    sources: list[tuple[str, Path]] = []

    if REFERENCE_FILE.exists():
        sources.append(("ChEMBL drugs (reference)", REFERENCE_FILE))
    else:
        print(f"[warn] reference file not found: {REFERENCE_FILE}")

    # Any extra top-level CSV under analysis/ with a `smiles` column
    # (e.g. drugbank.csv). Skip the ChEMBL files we already handle.
    known = {REFERENCE_FILE.name, "chembl_drugs_11k.csv"}
    if analysis_dir.exists():
        for csv in sorted(analysis_dir.glob("*.csv")):
            if csv.name in known:
                continue
            try:
                head = pd.read_csv(csv, nrows=1)
            except Exception:
                continue
            if any(c.lower() == "smiles" for c in head.columns):
                sources.append((csv.stem, csv))

        # Legacy layout: per-phase subfolders with molecules_with_properties.csv.
        for sub in sorted(p for p in analysis_dir.iterdir() if p.is_dir()):
            gen = sub / GENERATED_FILENAME
            if gen.exists():
                sources.append((sub.name, gen))

    if data_dir.exists():
        leads = data_dir / "inputs" / "targets" / LEADS_FILE.name
        if leads.exists():
            sources.append((LEADS_LABEL, leads))
        for csv in sorted((data_dir / "results" / "fxa_phases").glob(PHASE_RESULT_GLOB)):
            sources.append((csv.stem, csv))

    return sources


def _embed_tsne(fps: np.ndarray, seed: int, pca_components: int) -> np.ndarray:
    n_samples, n_features = fps.shape
    x = fps.astype(np.float32)
    if pca_components and n_features > pca_components and n_samples > pca_components:
        x = PCA(n_components=pca_components, random_state=seed).fit_transform(x)
    if n_samples < 2:
        raise ValueError("t-SNE requires at least two molecules")
    perplexity = float(min(n_samples - 1, 30, max(5, (n_samples - 1) // 3)))
    # Numeric equivalent of sklearn>=1.2's learning_rate="auto"; older sklearn
    # rejects the string and errors during gradient descent.
    learning_rate = max(n_samples / 48.0, 50.0)
    return TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate=learning_rate,
        metric="euclidean",
        random_state=seed,
    ).fit_transform(x)


def _embed_umap(fps: np.ndarray, seed: int) -> np.ndarray | None:
    try:
        import umap  # type: ignore
    except ImportError:
        print("[info] umap-learn not installed; skipping UMAP. "
              "Install with: pip install umap-learn")
        return None
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric="jaccard",
        random_state=seed,
    )
    return reducer.fit_transform(fps.astype(bool))


def _plot(
    coords: np.ndarray,
    labels: np.ndarray,
    label_order: list[str],
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = plt.get_cmap("tab10")
    for i, name in enumerate(label_order):
        mask = labels == name
        # Draw reference set first with low alpha so it forms a background.
        alpha = 0.35 if i == 0 else 0.55
        size = 6 if i == 0 else 8
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=size,
            alpha=alpha,
            color={"LibINVENT": cmap(0), "MARL-MolCLR": cmap(1)}.get(
                name, cmap(i % 10)
            ),
            label=f"{name} (n={int(mask.sum())})",
            linewidths=0,
        )
    ax.set_title(title)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.legend(loc="best", fontsize=8, frameon=True)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[ok]   wrote {output_path}")


def run(
    analysis_dir: Path,
    data_dir: Path,
    output_dir: Path,
    method: str,
    max_per_group: int,
    seed: int,
    pca_components: int,
    sources: list[tuple[str, Path]] | None = None,
    title_prefix: str = "Chemical space",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if sources is None:
        sources = _discover_sources(analysis_dir, data_dir)
    if len(sources) < 2:
        raise SystemExit(
            "Need at least 2 sources (reference + generated). "
            f"Found: {[s[0] for s in sources]}"
        )

    sets: list[MoleculeSet] = []
    for label, path in sources:
        print(f"[load] {label}: {path}")
        smiles = _load_smiles(path)
        ms = _build_set(label, smiles, max_per_group, rng)
        print(f"       kept {len(ms.smiles)} unique valid molecules")
        sets.append(ms)

    fps = np.concatenate([ms.fingerprints for ms in sets], axis=0)
    labels = np.concatenate(
        [np.array([ms.label] * len(ms.smiles)) for ms in sets]
    )
    label_order = [ms.label for ms in sets]
    print(f"[info] total points: {fps.shape[0]}")

    if method in ("tsne", "both"):
        print("[run]  t-SNE ...")
        coords = _embed_tsne(fps, seed=seed, pca_components=pca_components)
        _plot(
            coords,
            labels,
            label_order,
            title=f"{title_prefix}\nECFP4 -> t-SNE"
            + (" (PCA pre-reduction)" if pca_components else ""),
            output_path=output_dir / "chemspace_tsne.png",
        )

    if method in ("umap", "both"):
        print("[run]  UMAP ...")
        coords = _embed_umap(fps, seed=seed)
        if coords is not None:
            _plot(
                coords,
                labels,
                label_order,
                title=f"{title_prefix}\nECFP4 -> UMAP (Jaccard)",
                output_path=output_dir / "chemspace_umap.png",
            )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis-dir", type=Path, default=ANALYSIS_DIR)
    p.add_argument(
        "--data-dir", type=Path, default=DATA_DIR,
        help="Data root containing inputs/targets/ and results/fxa_phases/.",
    )
    p.add_argument(
        "--comparison-dir",
        type=Path,
        help="Plot MARL-MolCLR vs LibINVENT for d4, fxa and renin subfolders; "
        "save plots in those subfolders.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ANALYSIS_DIR / "chemspace",
        help="Directory to write PNGs into.",
    )
    p.add_argument("--method", choices=["tsne", "umap", "both"], default="both")
    p.add_argument(
        "--max-per-group",
        type=int,
        default=5000,
        help="Cap the number of unique molecules per source (t-SNE scales poorly).",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--pca-components",
        type=int,
        default=50,
        help="PCA pre-reduction dim before t-SNE (0 to disable).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.comparison_dir is not None:
        comparisons = [
            (
                target,
                args.comparison_dir / target,
                [
                    ("MARL-MolCLR", args.comparison_dir / target / "MolCLR eval.csv"),
                    ("LibINVENT", args.comparison_dir / target / "LIBINVENT.csv"),
                ],
            )
            for target in ("d4", "fxa", "renin")
        ]
        missing = [
            str(path)
            for _, _, sources in comparisons
            for _, path in sources
            if not path.is_file()
        ]
        if missing:
            raise SystemExit("Missing comparison CSVs:\n" + "\n".join(missing))
        for target, output_dir, sources in comparisons:
            target_label = {"d4": "D4", "fxa": "FXa", "renin": "Renin"}[target]
            run(
                analysis_dir=args.analysis_dir,
                data_dir=args.data_dir,
                output_dir=output_dir,
                method=args.method,
                max_per_group=args.max_per_group,
                seed=args.seed,
                pca_components=args.pca_components,
                sources=sources,
                title_prefix=f"{target_label}: MARL-MolCLR vs LibINVENT",
            )
    else:
        run(
            analysis_dir=args.analysis_dir,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            method=args.method,
            max_per_group=args.max_per_group,
            seed=args.seed,
            pca_components=args.pca_components,
        )
