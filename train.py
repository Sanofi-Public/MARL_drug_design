"""
MARL Training Entry Point.

Pipeline:
    1. DataPipeline    → load CSVs, fragment, encode molecules
    2. TrainingRunner   → init model, create envs, train, evaluate, save
"""

import os
import random
import warnings
import json
import argparse
import subprocess

import numpy as np
import torch

from pipeline import DataPipeline, TrainingRunner
from independent_marl.run_logging import RunLogger
from utils.train_utils import start_rest_uwsgi, wait_for_rest_api

# Suppress specific warning
warnings.filterwarnings("ignore", category=UserWarning, module="gymnasium.core")

# Single-threaded torch for parallelization via SubprocVecEnv
torch.set_num_threads(1)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def _seed_everything(seed):
    """Seed network init and action sampling; env RNGs are seeded in EnvironmentFactory."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train MARL model with DEEPFMPO framework")
    parser.add_argument('--config', type=str, required=True, help='Path to the config JSON file')
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)

    cfg['name'] = os.path.basename(args.config).split('.')[0]
    _seed_everything(cfg.get('seed', 1))
    logger = RunLogger(cfg, cfg["logdir"])
    logger.info("Starting the MARL training with the DEEPFMPO framework")
    logger.info(f"Seed: {cfg.get('seed', 1)}")

    # ─── Data Pipeline ─────────────────────────────────────────
    repr_type = cfg.get('representation', {}).get('type', 'fragment')
    backend = 'brics_molclr' if repr_type == 'brics_molclr' else 'legacy'
    dp = DataPipeline(cfg, backend=backend)
    data = dp.run()

    if backend == 'brics_molclr':
        # Vocabulary size drives action space; expose in the same slot that
        # initialize_training_params reads.
        cfg.setdefault('representation', {}).setdefault('brics', {})['vocab_size'] = len(data.vocab_smiles)
        logger.info(
            f"Dataset: {len(data.train_smiles)} train, {len(data.eval_smiles)} eval SMILES; "
            f"BRICS vocab: {len(data.vocab_smiles)} fragments"
        )
        # Runner still expects `train_mols` / `eval_mols` / `decodings` as its
        # positional carriers — repurpose them for the BRICS path.
        train_mols = data.train_smiles
        eval_mols = data.eval_smiles
        decodings_arg = data.vocab_smiles
    else:
        cfg['deepfmpo']['MAX_FRAGMENTS'] = data.max_frag
        cfg['deepfmpo']['MAX_SWAP'] = data.num_bits
        cfg['deepfmpo']['freeze_encodings'] = data.freeze_encodings
        logger.info("Dataset: {} train, {} eval molecules".format(
            len(data.train_codes), len(data.eval_codes)
        ))
        logger.info("Agents can swap {} bits".format(data.num_bits))
        if data.freeze_encodings:
            logger.info("Frozen scaffold: {} fragment codes protected".format(
                len(data.freeze_encodings)
            ))
        train_mols = data.train_codes
        eval_mols = data.eval_codes
        decodings_arg = data.decodings

    # ─── Scorer Setup ──────────────────────────────────────────
    prop_types = cfg['properties'].get('types', [None] * len(cfg['properties']['names']))
    needs_rest = cfg['properties']['use_scorer'] or any(t is not None for t in prop_types)
    rest_process = None

    if needs_rest:
        logger.info("Starting scoring function REST API...")
        my_scorer = 'rest'
        rest_process = start_rest_uwsgi()
        wait_for_rest_api(url="http://localhost:2000", timeout=30)
    else:
        warnings.warn("No scoring function. Agents evaluated on RDKit properties only.")
        my_scorer = None

    # ─── Training ──────────────────────────────────────────────
    runner = TrainingRunner(
        cfg=cfg,
        train_mols=train_mols,
        eval_mols=eval_mols,
        decodings=decodings_arg,
        train_logger=logger,
        scorer=my_scorer,
    )
    runner.run()

    # ─── Cleanup ───────────────────────────────────────────────
    if rest_process is not None:
        logger.info("Shutting down REST API...")
        import signal
        rest_process.send_signal(signal.SIGTERM)
        try:
            rest_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            rest_process.terminate()
