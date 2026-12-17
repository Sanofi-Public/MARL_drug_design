import pandas as pd
import numpy as np
from rdkit import Chem 
import json
import argparse
import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.analyse_properties import *
from find_common_mols import *
from marl_plot_utils import compute_target_quality_score, compute_target_quality_for_dataframe

# Fallback colours per property (key = config property name)
prop_color_dict = {
    "fxa_pIC50": "#E63946",           # Red - primary activity
    "fxa-pic50": "#E63946",
    "logD_74": "#457B9D",              # Blue - lipophilicity
    "molweight": "#2A9D8F",            # Teal - molecular weight
    "caco2_permeability": "#E9C46A",   # Gold - permeability
    "hERG_pIC50": "#F4A261",           # Orange - cardiac safety
    "hlm_clearance": "#9B5DE5",        # Purple - metabolic stability
}
plot_bounds=[[5,10],[-0.5,4],[380,660],[0,4],[3,7],[0,100]]


def create_violin_plots(df, prop_names, prop_bounds, output_dir):
    """Create violin plots for each property with bound markers."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Individual plots for each property
    for i, prop in enumerate(prop_names):
        if prop not in df.columns:
            continue
        
        fig, ax = plt.subplots(figsize=(6, 5))
        color = prop_color_dict.get(prop, "#666666")
        
        # Add shaded rectangle for acceptable range (draw first so violin is on top)
        lower, upper = prop_bounds[i]
        ax.axhspan(lower, upper, alpha=0.2, color='green', label=f'Target range: [{lower}, {upper}]')
        ax.axhline(y=lower, color='green', linestyle='-', linewidth=1.5)
        ax.axhline(y=upper, color='green', linestyle='-', linewidth=1.5)
        
        # Violin plot
        sns.violinplot(y=df[prop], color=color, ax=ax, inner="box")
        
        # Use plot_bounds for y-axis limits
        ax.set_ylim(plot_bounds[i][0], plot_bounds[i][1])
        
        ax.set_ylabel(prop, fontsize=12)
        ax.set_title(f'Distribution of {prop}', fontsize=14)
        ax.legend(loc='best')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'violin_{prop.replace("/", "_")}.png'), dpi=150)
        plt.close()
    
    # Combined plot with all properties (normalized)
    fig, axes = plt.subplots(1, len(prop_names), figsize=(4 * len(prop_names), 5))
    if len(prop_names) == 1:
        axes = [axes]
    
    for i, (prop, ax) in enumerate(zip(prop_names, axes)):
        if prop not in df.columns:
            continue
        color = prop_color_dict.get(prop, "#666666")
        
        # Add shaded rectangle for acceptable range
        lower, upper = prop_bounds[i]
        ax.axhspan(lower, upper, alpha=0.2, color='green')
        ax.axhline(y=lower, color='green', linestyle='-', linewidth=1.5)
        ax.axhline(y=upper, color='green', linestyle='-', linewidth=1.5)
        
        sns.violinplot(y=df[prop], color=color, ax=ax, inner="box")
        
        # Use plot_bounds for y-axis limits
        ax.set_ylim(plot_bounds[i][0], plot_bounds[i][1])
        
        ax.set_ylabel(prop, fontsize=10)
        ax.set_title(prop.split('-')[0], fontsize=11)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'violin_all_properties.png'), dpi=150)
    plt.close()
    
    print(f"Violin plots saved to {output_dir}")


def create_progression_plots(phase_frames, phase_labels, prop_names, prop_bounds, output_dir, phase_targets=None):
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(
        len(phase_frames), len(prop_names),
        figsize=(3 * len(prop_names), 2.5 * len(phase_frames)),
        sharey=True, squeeze=False,
    )
    colors = sns.color_palette("colorblind", len(phase_frames))
    property_labels = {
        "fxa-pic50": "Predicted FXa pIC50",
        "logD_74": "logD",
        "molweight": "Molecular weight",
        "caco2_permeability": "Caco2 permeability",
        "hERG_pIC50": "hERG",
        "hlm_clearance": "HLM lability",
    }
    for column, (prop, bound) in enumerate(zip(prop_names, prop_bounds)):
        pooled = pd.concat([frame[prop] for frame in phase_frames])
        finite = pooled.replace([np.inf, -np.inf], np.nan).dropna()
        if finite.empty:
            plt.close(fig)
            raise ValueError(f"No finite scores available for {prop}")
        minimum = finite.min()
        span = finite.max() - minimum
        if span == 0:
            span = max(abs(minimum) * 0.1, 1.0)
            minimum -= span / 2
        normalized_bounds = [(value - minimum) / span for value in bound]
        for row, (frame, label) in enumerate(zip(phase_frames, phase_labels)):
            axis = axes[row, column]
            targets = phase_targets[row] if phase_targets is not None else None
            targeted = phase_targets is None or (targets is not None and prop in targets)
            color = colors[row] if targeted else "#B8BEC5"
            scores = frame[prop].replace([np.inf, -np.inf], np.nan).dropna()
            if not scores.empty:
                sns.violinplot(y=(scores - minimum) / span, color=color, inner="box", cut=0, ax=axis)
            for spine in axis.spines.values():
                spine.set_color(color if targeted else "#D5D9DD")
                spine.set_linewidth(2 if targeted else 0.8)
            axis.set_xlabel("")
            axis.set_xticks([])
            axis.set_ylabel(label if column == 0 else "")
            if row == 0:
                name = property_labels.get(prop, prop)
                axis.set_title(f"{name}\nFinal bounds: {bound[0]:g} to {bound[1]:g}", fontsize=11)
        for axis in axes[:, column]:
            axis.axhspan(*normalized_bounds, alpha=0.15, color="green")
            axis.axhline(normalized_bounds[0], color="green", linewidth=1)
            axis.axhline(normalized_bounds[1], color="green", linewidth=1)
            axis.set_ylim(-0.05, 1.05)
            axis.set_yticks([0, 0.5, 1])
    fig.supylabel("Relative property value (pooled minimum = 0, maximum = 1)", fontsize=11)
    if phase_targets is not None:
        fig.text(
            0.5, 0.015,
            "Phase color + border: targeted property    Gray: baseline or not targeted    Green band: final target range",
            ha="center", fontsize=10,
        )
    fig.tight_layout(rect=(0.02, 0.04, 1, 1))
    for extension in ("png", "pdf"):
        fig.savefig(os.path.join(output_dir, f"violin_progression.{extension}"), dpi=200)
    plt.close(fig)


def evaluate_progression(smiles_files, phase_labels, cfg, output_dir, phase_targets=None, baseline_file=None):
    score_names = [f"phase{phase}_final_scores.csv" for phase in range(1, len(smiles_files) + 1)]
    if baseline_file:
        smiles_files = [baseline_file, *smiles_files]
        phase_labels = ["Leads", *phase_labels]
        score_names = ["leads_final_scores.csv", *score_names]
        if phase_targets is not None:
            phase_targets = [None, *phase_targets]
    input_frames = [pd.read_csv(path) for path in smiles_files]
    smiles_lists = [
        frame["SMILES" if "SMILES" in frame.columns else "smiles"].tolist()
        for frame in input_frames
    ]
    if any(not smiles for smiles in smiles_lists):
        raise ValueError("Each phase must contain at least one molecule.")
    results = smiles_analysis([smile for smiles in smiles_lists for smile in smiles], cfg)
    os.makedirs(output_dir, exist_ok=True)
    phase_frames = []
    offset = 0
    for score_name, smiles in zip(score_names, smiles_lists):
        frame = results.iloc[offset:offset + len(smiles)].copy()
        frame.to_csv(os.path.join(output_dir, score_name), index=False)
        phase_frames.append(frame)
        offset += len(smiles)
    create_progression_plots(
        phase_frames, phase_labels, cfg["properties"]["names"],
        cfg["properties"]["bounds"], output_dir, phase_targets,
    )
    print(f"Progression plots and final-config scores saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate molecular properties using RDKit and ML models.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--smiles_file", type=str, help="Path to the file containing SMILES strings.")
    inputs.add_argument("--phase_files", nargs="+", help="Phase SMILES CSVs in order, all scored using --config_file.")
    parser.add_argument("--config_file", type=str, required=True, help="Path to the configuration JSON file.")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save plots and results.")
    parser.add_argument("--phase_labels", nargs="+", help="Labels for the input phases, in order.")
    parser.add_argument("--baseline_file", help="Leads SMILES CSV to score and display before the phase rows.")
    parser.add_argument("--phase_configs", nargs="+", help="One config per phase, used only to identify targeted properties.")
    parser.add_argument("--violin", action="store_true", help="Create violin plots for a single input file.")
    args = parser.parse_args()
    if args.phase_labels and (not args.phase_files or len(args.phase_labels) != len(args.phase_files)):
        parser.error("Provide one phase label per input file.")
    if args.baseline_file and not args.phase_files:
        parser.error("--baseline_file requires --phase_files.")
    if args.phase_configs and (not args.phase_files or len(args.phase_configs) != len(args.phase_files)):
        parser.error("Provide one phase config per phase input file.")

    # Load configuration
    with open(args.config_file, 'r') as f:
        cfg = json.load(f)

    if args.phase_files:
        labels = args.phase_labels or [f"Phase {phase + 1}" for phase in range(len(args.phase_files))]
        phase_targets = None
        if args.phase_configs:
            phase_targets = []
            for path in args.phase_configs:
                with open(path) as phase_config:
                    targets = set(json.load(phase_config)["properties"]["names"])
                if not targets.issubset(cfg["properties"]["names"]):
                    parser.error(f"Phase config {path} targets properties absent from --config_file.")
                phase_targets.append(targets)
        evaluate_progression(
            args.phase_files, labels, cfg, args.output_dir or "analysis/phase_violins/progression",
            phase_targets, args.baseline_file,
        )
        sys.exit(0)

    #load csv file with SMILES strings    smiles_df = pd.read_csv(args.smiles_file)
    input_df = pd.read_csv(args.smiles_file)
    if 'SMILES' in input_df.columns:
        smiles_list = input_df['SMILES'].tolist()
    else:
        smiles_list = input_df['smiles'].tolist()

    # Analyze SMILES and get scores
    results_df = smiles_analysis(smiles_list, cfg)
    prop_dict = cfg["properties"]
    prop_names=prop_dict["names"]
    prop_bounds=prop_dict["bounds"]
    out_name = args.smiles_file.split("/")[-1].split(".")[0]
    
    # Use output_dir if provided, else use input file directory
    if args.output_dir:
        out_dir = args.output_dir
        os.makedirs(out_dir, exist_ok=True)
    else:
        out_dir = "/".join(args.smiles_file.split("/")[:-1])
    
    results_df.to_csv(f"{out_dir}/{out_name}_analysis_results.csv", index=False)

    # Create violin plots for all molecules
    if args.violin:
        create_violin_plots(results_df, prop_names, prop_bounds, out_dir)

    # Compute binary MPO: fraction of bounds satisfied per molecule
    k = len(prop_bounds)
    bounds_satisfied = np.zeros(len(results_df))
    for i, (prop, bound) in enumerate(zip(prop_names, prop_bounds)):
        if prop in results_df.columns:
            bounds_satisfied += ((results_df[prop] >= bound[0]) & (results_df[prop] <= bound[1])).astype(int)
    results_df['binary_mpo'] = bounds_satisfied / k

    # Diversity for all molecules
    all_smiles = results_df['smiles'].to_list()
    all_canonical = [canonicalize_smiles(x) for x in all_smiles]
    print(f"\n--- All molecules (n={len(results_df)}) ---")
    print(f"Average binary MPO (fraction of {k} bounds satisfied): {results_df['binary_mpo'].mean():.4f}")
    div_all = analyze_diversity(all_canonical, 'deepfmpo_all', out_dir)

    # Targets: molecules with all scores in bounds
    targ_df = results_df[results_df['all_scores_in_bounds'] == True]
    targ_df["Quality_Score"]=compute_target_quality_for_dataframe(targ_df,prop_names,prop_bounds)
    targ_smiles = targ_df['smiles'].to_list()
    targ_canonical = [canonicalize_smiles(x) for x in targ_smiles]
    targ_df['smiles'].to_csv(f"{out_dir}/{out_name}_targets.csv", index=False)

    print(f"\n--- Target molecules (n={len(targ_df)}, all {k} bounds satisfied) ---")
    print(f"Average target quality: {targ_df['Quality_Score'].mean():.4f}")
    div_targ = analyze_diversity(targ_canonical, 'deepfmpo_targets', out_dir)