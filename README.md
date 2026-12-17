# MARL Drug Design

Code for the publication *"In silico drug design with multi agent reinforcement learning"*.

Software archive (Zenodo): [10.5281/zenodo.25277256](https://doi.org/10.5281/zenodo.25277256).

## Setup

```bash
conda env create -f environment.yml
conda activate marlenv
```

Run commands from the repository root. Datasets are in [data/](data/) and experiment settings are in [configs/](configs/); check each config's input paths before training.

RDKit property runs need no external scoring service. ADME and Factor Xa prediction models are **not included**; configs using `graphpredict` require your own scoring API and matching `REST_UWSGI` / `REST_UWSGI_INI` settings.

### Data layout

| Directory under [data/](data/) | Contents |
|---|---|
| [inputs/shared/](data/inputs/shared/) | Shared molecule pools and pretraining inputs |
| [inputs/targets/](data/inputs/targets/) | D4, FXa and renin train/evaluation sets and FXa starting leads |
| [inputs/zinc/](data/inputs/zinc/) | ZINC250k source and the ZINC100k train/evaluation split |
| [vocabularies/brics/](data/vocabularies/brics/) | BRICS fragment vocabularies |
| [references/](data/references/) | Cleaned reference molecules |
| [filters/](data/filters/) | Locally supplied structural-alert tables |
| [results/fxa_phases/](data/results/fxa_phases/) | Phase selections, also used as inputs to later phases |

Configs and analysis tools use this layout. Generated run outputs remain outside
these curated inputs/results; optional local filters and generated ZINC
vocabularies are not distributed.

### Locked environment (Linux x86_64)

[conda-lock.yml](conda-lock.yml) resolves [environment.yml](environment.yml) to
exact package URLs and hashes for `linux-64`, including its pip dependencies.
It preserves the declared versions and Conda builds. The lock targets Python 3.13
and glibc 2.28 or newer, and retains the CUDA dependencies already in the source
environment; GPU execution still requires a compatible NVIDIA driver.

With `conda-lock` installed in a separate tooling environment, create the runtime
environment without solving dependencies again:

```bash
conda-lock install --conda "$CONDA_EXE" --name marlenv conda-lock.yml
conda activate marlenv
```

The lockfile is for reproducible installation; GitHub dependency analysis requires
a separately supported manifest or dependency-submission integration.

External scoring services should accept the property names used in the configs.
For services with different identifiers, `SCORER_MODEL_MAP_FILE` can point to a JSON
object mapping config property names to service identifiers. Analysis tools that
launch a server script use `REST_APP_PATH` and optionally `REST_PYTHON`.

## Training

Learners, networks, observation wrappers and run logging live in
[independent_marl/](independent_marl/): independent critics
(`IndependentActorCritic`) or, with `centralized_critic: true`, critics on the
joint observation (`CentralCriticActorCritic`, `per_agent` or `shared`).
New checkpoints (`models.pt`) store tensors only and load with
`torch.load(weights_only=True)`. Existing `models.pt` checkpoints, including
pretrained composites, are still read through an allow-listed loader, so
evaluation and pretrained fine-tuning work with previously trained models.

Launch any experiment with [train.py](train.py) by passing `--config`:

```bash
python train.py --config <path/to/config.json>
```

| Experiment | Config directory |
|---|---|
| Single-property agents | [configs/rdkit_final_single_agents/](configs/rdkit_final_single_agents/) |
| RDKit multi-agent, from scratch | [configs/rdkit_final_500k_individual/](configs/rdkit_final_500k_individual/) |
| RDKit multi-agent, pretrained | [configs/rdkit_final_pretrain_individual/](configs/rdkit_final_pretrain_individual/) |
| BRICS + MolCLR | [configs/rdkit_molclr_individual/](configs/rdkit_molclr_individual/), [configs/rdkit_molclr_central/](configs/rdkit_molclr_central/) |
| Legacy fragment editing + MolCLR | [configs/rdkit_gnn_test/](configs/rdkit_gnn_test/) |

For example, train a D4 RDKit composite from scratch:

```bash
python train.py --config configs/rdkit_final_500k_individual/d4/combined_no_pretrain_d4_logp_molweight_tpsa_final500k_s16_individual.json
```

For pretrained runs, first train the required single-property agents, then merge their checkpoints with [utils/combine_single_agents.py](utils/combine_single_agents.py) using `--source_models`, `--source_configs`, `--target_config` and `--output`. Set the output directory to the composite config's `algorithm.pre_train_path`, then train with `pre_train: true`. From-scratch runs skip this step.

`BBLOCKS_ROOT` is optional. Set it to the parent directory of `BBlocks/` and
`Scaffolds/` to use a local fragment library. Otherwise, fragment encodings
are built from the inputs specified in the config.

## MolCLR Runs

The [MolCLR encoder source](encoders/molclr_encoder.py) and feature helpers are included; **pretrained weights are not**. Obtain a trusted, compatible GIN checkpoint (five layers, 300-dimensional embeddings) from [MolCLR](https://github.com/yuyangw/MolCLR), following its licensing terms. Install PyTorch Geometric:

```bash
python -m pip install torch-geometric
```

Configs use the repository-relative checkpoint path
`models/frozen_encoders/molclr_gin.pth`. Either place your trusted weights there,
set `MOLCLR_CHECKPOINT` to use an existing local file without editing configs,
or change `representation.brics.molclr_checkpoint` (BRICS runs) /
`gnn.checkpoint` (legacy GNN runs). The environment variable takes precedence.
Missing weights produce an actionable error only when a MolCLR encoder is loaded.
Checkpoint binaries are not included or downloaded automatically.

### BRICS + MolCLR

These runs use BRICS fragment swaps and frozen MolCLR observations. With the configured target splits and vocabulary present:

```bash
python train.py --config configs/rdkit_molclr_individual/d4/molclr_v1000_d4_individual_s16.json
bash bash_scripts/run_brics_molclr.sh configs/rdkit_molclr_individual/d4 training_logs --skip-prep
bash bash_scripts/run_brics_molclr.sh configs/rdkit_molclr_central/d4 training_logs --skip-prep
```

Use the `fxa` or `renin` subdirectory for other targets. Sweeps run sequentially and skip completed models; append `--force` to rerun them.

For the [ZINC experiments](configs/brics_molclr_zinc/), use the included source
and train/evaluation split, then run:

```bash
bash bash_scripts/run_brics_molclr.sh configs/brics_molclr_zinc training_logs
```

This prepares missing train/eval splits and vocabularies automatically. The ZINC250k source and the existing ZINC100k train/evaluation split are included
under [data/inputs/zinc/](data/inputs/zinc/). Missing vocabularies are generated
from the configured training split; nothing is downloaded automatically.

### Legacy GNN Augmentation

These configs keep the original fragment-editing backend and append MolCLR features (`gnn.use_gnn: true`, `gnn.encoder_type: "molclr"`):

```bash
bash bash_scripts/run_gnn_test.sh configs/rdkit_gnn_test training_logs
```

## Results

Checkpoints are saved under `ia2c_models/`; per-agent training and evaluation CSVs are under `ia2c_results/<config_name>/` and `ia2c_results/<config_name>_eval/`. Sweep logs go to `training_logs/`.

Extract unique molecules and plot reward components with [plot_utils/marl_component_plots.py](plot_utils/marl_component_plots.py):

```bash
python plot_utils/marl_component_plots.py \
    --data_dir ia2c_results/<config_name> \
    --save_dir outputs/<config_name> \
    --config <path/to/config.json>
```

The phase result tables use `fxa-pic50` for **predicted** FXa pIC50, not measured
activity. Compound-selection exports use this same column name; an optional local
mapping translates public property names to your scoring-service identifiers.

### Chemical-space comparisons

These optional analysis commands additionally require scikit-learn in the
analysis environment.

Generate three separate t-SNE plots comparing **MARL-MolCLR vs LibINVENT**
for D4, FXa and renin:

```bash
python utils/chemspace_projection.py \
    --comparison-dir analysis/libinvent_vs_molclr --method tsne
```

Each target subfolder (`d4`, `fxa`, `renin`) must contain `MolCLR eval.csv`
and `LIBINVENT.csv`, with a case-insensitive `SMILES` column. The command
saves `chemspace_tsne.png` in each target subfolder, with explicit target
and method labels (LibINVENT in blue, MARL-MolCLR in orange).
Molecules are canonicalized and deduplicated per set;
up to 5,000 unique valid molecules per set are sampled by default (seed 0).
Both sets share one ECFP4 -> PCA -> t-SNE projection per target; these are
not projections of the MolCLR encoder embeddings. Use `--max-per-group`
to change the sample cap or `--pca-components 0` to disable PCA.

The release archive excludes model binaries, generated run outputs and plots.
