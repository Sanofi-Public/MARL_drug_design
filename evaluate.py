"""
Standalone MARL evaluation.

Loads a saved model, runs `TrainingRunner._evaluate` K times against a config,
and reports the per-run unique targets found and total unique molecules made
(unique targets + unique non-targets), plus the average across runs.

The evaluation set is pinned: env ``i`` always starts from eval molecule ``i``
(``--n_mols`` molecules in ``--n_mols`` parallel environments) and every RNG is
seeded from ``--seed``, so a repeated invocation reproduces the same numbers.

Pipeline (mirrors train.py):
    1. DataPipeline    → load CSVs, fragment, encode molecules
    2. TrainingRunner  → init model + eval env, restore weights
    3. Repeat _evaluate K times, aggregate per-run stats
    4. Write per-run + average row to CSV
"""

import os
import json
import random
import signal
import argparse
import warnings
import subprocess
from collections import OrderedDict

import numpy as np
import pandas as pd
import requests
import torch

from pipeline import DataPipeline, TrainingRunner
from pipeline.env_factory import EnvironmentFactory
from independent_marl.run_logging import RunLogger
from utils.train_utils import start_rest_uwsgi, wait_for_rest_api
from utils.proc_utils import add_to_df
from plot_utils.marl_plot_utils import compute_unique_molecules_over_steps


warnings.filterwarnings("ignore", category=UserWarning, module="gymnasium.core")

torch.set_num_threads(1)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def _prepare_data(cfg, logger):
    """Mirror train.py: run DataPipeline and populate cfg fields the runner needs."""
    repr_type = cfg.get('representation', {}).get('type', 'fragment')
    backend = 'brics_molclr' if repr_type == 'brics_molclr' else 'legacy'
    data = DataPipeline(cfg, backend=backend).run()

    if backend == 'brics_molclr':
        cfg.setdefault('representation', {}).setdefault('brics', {})['vocab_size'] = len(data.vocab_smiles)
        logger.info(
            f"Dataset: {len(data.train_smiles)} train, {len(data.eval_smiles)} eval SMILES; "
            f"BRICS vocab: {len(data.vocab_smiles)} fragments"
        )
        return data.train_smiles, data.eval_smiles, data.vocab_smiles

    cfg['deepfmpo']['MAX_FRAGMENTS'] = data.max_frag
    cfg['deepfmpo']['MAX_SWAP'] = data.num_bits
    cfg['deepfmpo']['freeze_encodings'] = data.freeze_encodings
    logger.info("Dataset: {} train, {} eval molecules".format(
        len(data.train_codes), len(data.eval_codes)
    ))
    return data.train_codes, data.eval_codes, data.decodings


def _maybe_start_rest(cfg, logger):
    prop_types = cfg['properties'].get('types', [None] * len(cfg['properties']['names']))
    needs_rest = cfg['properties']['use_scorer'] or any(t is not None for t in prop_types)
    if not needs_rest:
        return None, None
    logger.info("Starting scoring function REST API...")
    rest_process = start_rest_uwsgi()
    wait_for_rest_api(url="http://localhost:2000", timeout=30)
    return rest_process, 'rest'


def _stop_rest(rest_process, logger):
    if rest_process is None:
        return
    logger.info("Shutting down REST API...")
    rest_process.send_signal(signal.SIGTERM)
    try:
        rest_process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        rest_process.terminate()


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _per_env_unique_targets(agent_frames):
    """Unique target SMILES per ``Env_Index``, pooled across agents.

    Uniqueness is resolved within each env, so these counts can sum to more than
    the pooled total when two envs reach the same molecule. Env ``i`` is pinned to
    eval molecule ``i``, which makes these columns a paired per-starting-molecule
    sample across configs.
    """
    cols = {'Env_Index', 'End_Smiles', 'Target'}
    frames = [
        df.loc[:, ['Env_Index', 'End_Smiles', 'Target']]
        for df in agent_frames.values()
        if cols.issubset(df.columns)
    ]
    if not frames:
        return {}

    combined = pd.concat(frames, ignore_index=True)
    combined = combined[combined['Target'] == True]
    smiles = combined['End_Smiles'].astype(str).str.strip()
    combined = combined[smiles.notna() & (smiles != '') & (smiles != 'nan')]
    if combined.empty:
        return {}
    return combined.groupby('Env_Index')['End_Smiles'].nunique().to_dict()


def _run_one_eval(runner, cfg, scorer, env_steps=None):
    """Run one evaluation pass → (unique_targets, total_molecules, per_env_targets).

    ``env_steps`` (if set) is a cap on the number of individual env.step calls,
    counted as ``n_agents * parallel_envs`` per macro-step.
    """
    if env_steps is not None:
        per_macro = runner.n_agents * runner.eval_env.num_envs
        max_steps = max(1, env_steps // per_macro)
        episodes_target = 10 ** 12
    else:
        max_steps = None
        episodes_target = None
    _, eval_dict = runner._evaluate(max_steps=max_steps, episodes_target=episodes_target)
    df_list = [pd.DataFrame(columns=['Step']) for _ in range(runner.n_agents)]
    ordered = OrderedDict(sorted(eval_dict.items()))
    df_list = add_to_df(df_list, ordered, 1, cfg, scorer)

    agent_frames = {f'agent_{i}': df_list[i] for i in range(runner.n_agents)}
    per_env = _per_env_unique_targets(agent_frames)
    summary = compute_unique_molecules_over_steps(agent_frames)
    if summary.empty:
        return 0, 0, per_env
    tgt = int(summary['unique_targets'].iloc[-1])
    non = int(summary['unique_non_targets'].iloc[-1])
    return tgt, tgt + non, per_env


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved MARL model K times")
    parser.add_argument('--config', type=str, required=True,
                        help='Path to the config JSON file (same one used at train time)')
    parser.add_argument('--model_dir', type=str, required=True,
                        help='Directory containing models.pt (e.g. ma2c_models/t_500000_.../)')
    parser.add_argument('--k', type=int, default=10,
                        help='Number of evaluation runs to average over')
    parser.add_argument('--n_mols', type=int, default=10,
                        help='Number of eval molecules; env i is pinned to molecule i, '
                             'so this also sets the number of parallel environments')
    parser.add_argument('--env_steps', type=int, default=10000,
                        help='Cap each run at ~this many individual env.step calls '
                             '(counted as n_agents * parallel_envs per macro-step). '
                             'Overrides episodes_per_eval.')
    parser.add_argument('--seed', type=int, default=1,
                        help='Seed for python/numpy/torch and the per-env RNGs')
    parser.add_argument('--output_csv', type=str, default=None,
                        help='Where to write per-run + average CSV '
                             '(default: eval_summary_<config_name>.csv)')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    cfg['name'] = os.path.basename(args.config).split('.')[0]
    cfg['seed'] = args.seed
    _seed_everything(args.seed)

    logger = RunLogger(cfg, cfg["logdir"])
    logger.info(
        f"Standalone MARL evaluation: config={args.config}, model_dir={args.model_dir}, "
        f"k={args.k}, n_mols={args.n_mols}, env_steps={args.env_steps}, seed={args.seed}"
    )

    train_mols, eval_mols, decodings_arg = _prepare_data(cfg, logger)
    # Some targets have fewer eval molecules than requested (e.g. renin has 8).
    n_mols = min(args.n_mols, len(eval_mols))
    if n_mols < args.n_mols:
        logger.info(
            f"Only {len(eval_mols)} eval molecules available; using n_mols={n_mols}"
        )
    eval_mols = eval_mols[:n_mols]
    cfg['env']['parallel_envs'] = n_mols
    rest_process, scorer = _maybe_start_rest(cfg, logger)

    runner = TrainingRunner(
        cfg=cfg,
        train_mols=train_mols,
        eval_mols=eval_mols,
        decodings=decodings_arg,
        train_logger=logger,
        scorer=scorer,
    )
    # Reuse the runner's init helpers so model shapes/spaces match training exactly.
    runner._init_params()
    # Only the eval env is needed; pin one molecule per env for a fixed eval set.
    runner.rest_session = requests.Session()
    env_factory = EnvironmentFactory(cfg, scorer=scorer, rest_session=runner.rest_session)
    runner.eval_env = env_factory.create_envs(
        eval_mols, decodings_arg, per_env_molecules=True,
    )
    runner.model.restore(args.model_dir, reset_optimizer=True)
    logger.info(f"Restored model weights from {args.model_dir}")

    rows = []
    try:
        for i in range(args.k):
            tgt, total, per_env = _run_one_eval(runner, cfg, scorer, env_steps=args.env_steps)
            logger.info(f"Run {i + 1}/{args.k}: unique_targets={tgt}, total_molecules={total}")
            row = {'run': i + 1, 'unique_targets': tgt, 'total_molecules': total}
            for e in range(n_mols):
                row[f'env_{e}_unique_targets'] = int(per_env.get(e, 0))
            rows.append(row)
    finally:
        runner.eval_env.close()
        _stop_rest(rest_process, logger)

    df = pd.DataFrame(rows)
    avg_tgt = df['unique_targets'].mean()
    avg_total = df['total_molecules'].mean()
    avg_row = df.drop(columns=['run']).mean().to_dict()
    avg_row['run'] = 'average'
    df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

    out_path = args.output_csv or f"eval_summary_{cfg['name']}.csv"
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info(f"Wrote per-run + average results to {out_path}")
    logger.info(f"Average unique_targets={avg_tgt:.2f}, average total_molecules={avg_total:.2f}")


if __name__ == "__main__":
    main()
