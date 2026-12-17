"""Compute drug-likeness / synthesizability metrics per source.

Reports QED, SAscore, RAscore (Reymond group XGB model), and nearest-neighbor
Tanimoto similarity to the ChEMBL reference for every source discovered by
`chemspace_projection`: `data/references/chembl_drugs_11k_clean.csv`, any top-level
`analysis/*.csv` with a `smiles` column (e.g. `drugbank.csv`), and
`data/results/fxa_phases/phase*_results.csv`.

Writes two CSVs to `analysis/chem_metrics/`:
    chem_metrics_per_molecule.csv   one row per canonical SMILES
    chem_metrics_summary.csv        one row per source (n, mean/median/std)

Usage (from repo root, inside the env where RAscore is installed):
    python utils/chem_metrics.py
    python utils/chem_metrics.py --skip-rascore          # if package missing
    python utils/chem_metrics.py --max-per-group 5000    # cap ChEMBL for speed
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, QED, RDConfig

RDLogger.DisableLog("rdApp.*")

# SAscore ships with RDKit under Contrib/SA_Score but is not on sys.path by default.
_SA_PATH = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _SA_PATH not in sys.path:
    sys.path.append(_SA_PATH)
import sascorer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = REPO_ROOT / "analysis"
DATA_DIR = REPO_ROOT / "data"
REFERENCE_FILE = DATA_DIR / "references" / "chembl_drugs_11k_clean.csv"
REFERENCE_LABEL = "ChEMBL drugs (reference)"
LEADS_FILE = DATA_DIR / "inputs" / "targets" / "fxa_leads.csv"
PHASE_RESULTS_DIR = DATA_DIR / "results" / "fxa_phases"
LEADS_LABEL = "FXa leads (start)"
PHASE_RESULT_GLOB = "phase*_results.csv"

FP_RADIUS = 2
FP_N_BITS = 2048


def _canonicalize(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def _load_smiles(path: Path) -> list[str]:
    df = pd.read_csv(path)
    col_map = {c.lower(): c for c in df.columns}
    if "smiles" not in col_map:
        raise ValueError(f"{path} has no 'smiles' column (case-insensitive)")
    return df[col_map["smiles"]].dropna().astype(str).tolist()


def _discover_sources() -> list[tuple[str, Path]]:
    sources: list[tuple[str, Path]] = []

    if REFERENCE_FILE.exists():
        sources.append((REFERENCE_LABEL, REFERENCE_FILE))
    else:
        raise SystemExit(f"[fatal] reference file not found: {REFERENCE_FILE}")

    known = {REFERENCE_FILE.name, "chembl_drugs_11k.csv"}
    if ANALYSIS_DIR.exists():
        for csv in sorted(ANALYSIS_DIR.glob("*.csv")):
            if csv.name in known:
                continue
            try:
                head = pd.read_csv(csv, nrows=1)
            except Exception:
                continue
            if any(c.lower() == "smiles" for c in head.columns):
                sources.append((csv.stem, csv))

    if DATA_DIR.exists():
        if LEADS_FILE.exists():
            sources.append((LEADS_LABEL, LEADS_FILE))
        for csv in sorted(PHASE_RESULTS_DIR.glob(PHASE_RESULT_GLOB)):
            sources.append((csv.stem, csv))

    return sources


def _prep_group(
    label: str,
    smiles: list[str],
    max_size: int | None,
    rng: np.random.Generator,
) -> tuple[list[str], list[Chem.Mol]]:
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
        canon = [canon[i] for i in sorted(idx.tolist())]

    mols: list[Chem.Mol] = []
    kept: list[str] = []
    for s in canon:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        mols.append(m)
        kept.append(s)

    if not mols:
        raise ValueError(f"No valid molecules for group '{label}'")

    print(f"       kept {len(kept)} unique valid molecules")
    return kept, mols


def _fp_from_mol(mol: Chem.Mol):
    return AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, nBits=FP_N_BITS)


def _load_rascore(skip: bool, model_path: Path | None):
    if skip:
        return None
    try:
        from RAscore import RAscore_XGB  # type: ignore
    except ImportError:
        print("[warn] RAscore not installed; skipping RA_Score column. "
              "Install with: pip install RAScore xgboost")
        return None
    try:
        if model_path is not None:
            return RAscore_XGB.RAScorerXGB(model_path=str(model_path))
        return RAscore_XGB.RAScorerXGB()
    except Exception as e:
        print(f"[warn] failed to initialize RAscore ({e}); skipping. "
              "Pass --rascore-model-path /path/to/model.pkl if the bundled "
              "weights are missing.")
        return None


def _score_ra(scorer, smiles_list: list[str]) -> np.ndarray:
    """Score a list of SMILES with RAscore_XGB, one at a time."""
    out = np.full(len(smiles_list), np.nan, dtype=np.float64)
    for i, s in enumerate(smiles_list):
        try:
            out[i] = float(scorer.predict(s))
        except Exception:
            pass
    return out


def _nn_tanimoto(query_fps, reference_fps) -> np.ndarray:
    out = np.zeros(len(query_fps), dtype=np.float64)
    for i, fp in enumerate(query_fps):
        sims = DataStructs.BulkTanimotoSimilarity(fp, reference_fps)
        out[i] = max(sims) if sims else float("nan")
    return out


def _summarize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for source, sub in df.groupby("source", sort=False):
        row = {"source": source, "n": len(sub)}
        for c in cols:
            vals = sub[c].dropna()
            row[f"{c}_n"] = int(vals.size)
            row[f"{c}_mean"] = float(vals.mean()) if vals.size else float("nan")
            row[f"{c}_median"] = float(vals.median()) if vals.size else float("nan")
            row[f"{c}_std"] = float(vals.std(ddof=0)) if vals.size else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def run(
    output_dir: Path,
    max_per_group: int | None,
    seed: int,
    skip_rascore: bool,
    rascore_model_path: Path | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    sources = _discover_sources()
    if len(sources) < 2:
        raise SystemExit(
            f"Need at least 2 sources. Found: {[s[0] for s in sources]}"
        )

    ra_scorer = _load_rascore(skip=skip_rascore, model_path=rascore_model_path)

    groups: list[tuple[str, list[str], list[Chem.Mol]]] = []
    for label, path in sources:
        print(f"[load] {label}: {path.relative_to(REPO_ROOT)}")
        smiles = _load_smiles(path)
        kept, mols = _prep_group(label, smiles, max_per_group, rng)
        groups.append((label, kept, mols))

    # Fingerprints (needed for NN-Tanimoto).
    print("[calc] computing Morgan fingerprints ...")
    group_fps: dict[str, list] = {
        label: [_fp_from_mol(m) for m in mols] for label, _, mols in groups
    }
    ref_fps = group_fps[REFERENCE_LABEL]

    per_mol_frames: list[pd.DataFrame] = []
    for label, smiles_list, mols in groups:
        print(f"[calc] scoring {label} (n={len(mols)}) ...")

        qed_vals = np.array([QED.qed(m) for m in mols], dtype=np.float64)
        sa_vals = np.array([sascorer.calculateScore(m) for m in mols], dtype=np.float64)

        if ra_scorer is not None:
            ra_vals = _score_ra(ra_scorer, smiles_list)
        else:
            ra_vals = np.full(len(mols), np.nan, dtype=np.float64)

        if label == REFERENCE_LABEL:
            # Reference vs itself has trivially NN=1; skip.
            nn_vals = np.full(len(mols), np.nan, dtype=np.float64)
        else:
            nn_vals = _nn_tanimoto(group_fps[label], ref_fps)

        per_mol_frames.append(
            pd.DataFrame({
                "source": label,
                "smiles": smiles_list,
                "qed": qed_vals,
                "sa_score": sa_vals,
                "ra_score": ra_vals,
                "nn_tanimoto_vs_chembl": nn_vals,
            })
        )

    per_mol = pd.concat(per_mol_frames, ignore_index=True)
    per_mol_path = output_dir / "chem_metrics_per_molecule.csv"
    per_mol.to_csv(per_mol_path, index=False)
    print(f"[ok]   wrote {per_mol_path}")

    metric_cols = ["qed", "sa_score", "ra_score", "nn_tanimoto_vs_chembl"]
    summary = _summarize(per_mol, metric_cols)
    summary_path = output_dir / "chem_metrics_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"[ok]   wrote {summary_path}")

    print("\n[summary]")
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(summary.to_string(index=False))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ANALYSIS_DIR / "chem_metrics",
    )
    p.add_argument(
        "--max-per-group",
        type=int,
        default=None,
        help="Optional cap per source. Default: use all molecules.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--skip-rascore",
        action="store_true",
        help="Skip RAscore even if the package is installed.",
    )
    p.add_argument(
        "--rascore-model-path",
        type=Path,
        default=None,
        help="Path to XGB model.pkl if the bundled weights are missing "
             "(e.g. /tmp/RAscore/RAscore/models/XGB_chembl_ecfp_counts/model.pkl).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(
        output_dir=args.output_dir,
        max_per_group=args.max_per_group,
        seed=args.seed,
        skip_rascore=args.skip_rascore,
        rascore_model_path=args.rascore_model_path,
    )
