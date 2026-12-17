"""CLI: extract the unique target molecules (and their properties) from a run.

`marl_component_plots.py` writes these as a side effect of plotting; the phased
cascade only needs the two CSVs, so this calls the same two functions directly
and skips the figures.

Writes into <data_dir>:
    unique_target_molecules.csv             SMILES, MPO_Score
    unique_target_molecules_with_props.csv  + one column per property

Usage
-----
python -m plot_utils.extract_phase_molecules \\
    --data_dir ia2c_results/fxa_phase1_pre_individual \\
    --config configs/fxa_final_phased_individual/phase1/fxa_phase1_pre_individual.json
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from marl_plot_utils import (  # noqa: E402
    compute_unique_molecules_over_steps,
    detect_agent_files,
    extract_molecule_properties,
    get_property_bounds_from_config,
    get_property_names_from_config,
    load_agent_csv,
    load_config,
)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True, help="Run results dir with agent_*.csv")
    p.add_argument("--config", required=True, help="Config used for the run")
    p.add_argument("--out_dir", default=None, help="Defaults to --data_dir")
    args = p.parse_args()

    out_dir = args.out_dir or args.data_dir
    cfg = load_config(args.config)
    names = get_property_names_from_config(cfg)
    bounds = get_property_bounds_from_config(cfg)

    files = detect_agent_files(args.data_dir)
    if not files:
        raise SystemExit(f"no agent_*.csv in {args.data_dir}")
    frames = {f"agent_{i}": load_agent_csv(os.path.join(args.data_dir, f))
              for i, f in enumerate(files)}

    # side effect: writes unique_target_molecules.csv into out_dir
    summary = compute_unique_molecules_over_steps(
        frames, save_dir=out_dir, property_names=names, property_bounds=bounds,
    )
    if summary.empty:
        raise SystemExit(f"no molecules found in {args.data_dir}")
    print(f"unique targets: {int(summary['unique_targets'].iloc[-1])}")

    props_out = os.path.join(out_dir, "unique_target_molecules_with_props.csv")
    extract_molecule_properties(args.data_dir, property_names=names,
                                output_path=props_out)
    print(f"wrote {props_out}")


if __name__ == "__main__":
    main()
