# GNN models for OH* + H* adsorption on Ni nanoclusters and periodic surfaces

This repository contains the data, trained model checkpoints, training and
inference code, external test systems, and analysis workflows accompanying the
paper. Starting from a MACE-relaxed **bare Ni structure**, the workflow
enumerates candidate OH* + H* adsorption-site pairs across the exposed
surface. The trained models then assign to each candidate:

1. a predicted DFT adsorption energy for dissociated water, referenced to
   H₂O(g); and
2. a motif-retention score indicating whether the initial O and H anchor sets
   and their combined adsorption motif are expected to be retained after
   relaxation.

The adsorption-site labels used throughout are top (`T`), bridge (`B`),
threefold hollow (`H`), and fourfold/folded (`F`). A two-letter motif gives the
O site first and the H* site second; for example, `BH` denotes O on a bridge
and H* in a threefold hollow.

> **Versions.** This version of the repository contains the final models and data of the
> manuscript submitted for publication. The models and results reported in the current
> arXiv version ([arXiv:2611.20706](https://doi.org/10.48550/arXiv.2611.20706)) are available
> under the release tag [`v2.0`](https://github.com/mmonti00/adsorbate-free_GNN_Ni_NPs/tree/v2.0).

## Repository contents

| Path | Contents |
|---|---|
| `datasets/` | Energy and retention datasets in extxyz format, plus the notebook used to construct initial OH* + H* configurations. |
| `ML_relaxed_bare_geom/MACE/` | MACE-MH-1 geometry-optimization examples and the relaxed bare Ni geometries used for training and testing. |
| `models_checkpoints/` | Released M5 and M6 energy checkpoints, the M6 model trained from scratch (baseline control), the retention checkpoint, and the exact M6 train/validation structures associated with the released M6 model. |
| `training_scripts/` | M5/M6 energy training, retention training, model analyses, screening/inference, and exact paper/checkpoint split manifests. |
| `test_systems/` | Ranked candidates, DFT initial and optimized structures, reference energies, and validation analyses for the five external test systems; it also contains prediction-only results for larger Ni nanoclusters. |
| `baselines/` | Self-contained Ridge and XGBoost datasets, training code, model files, and reference results. |
| `ni_cutoff_sensitivity_scan/` | Sensitivity analysis for the hybrid Ni–O/Ni–H adsorption-site definitions. |
| `QuantumESPRESSO/` | Representative Quantum ESPRESSO input files showing the DFT settings used in the work. |

Here and in the code, `NP` denotes a finite Ni nanocluster/nanoparticle and
`SLAB` denotes a periodic surface.

## Released models

Both GNNs build their input graph from the bare Ni structure and the O/H anchor
sets only. Ni–Ni edges are weighted with a smooth cosine cutoff: the weight is 1
below r_edge (4.0 Å for nanoclusters, 4.5 Å for periodic surfaces) and decays to 0
at r_edge + 0.5 Å. It is added as an edge feature, multiplies each message, and
defines the coordination-number node feature. The local environment is selected
with a hard cutoff of 5.5 Å (nanoclusters) or 6.0 Å (surfaces).

| Checkpoint (`models_checkpoints/`) | Model |
|---|---|
| `M5_energy_model.pt` | Nanocluster-only energy model (Ni25–Ni50), MACE-relaxed inputs, training seed 20. |
| `M6_energy_model.pt` | Final adsorption-energy model (M6-MACE): fine-tuned from M5 on nanocluster and Ni(111)/Ni(100) surface data; three edge-gated message-passing layers, hidden dimension 128, global plus O/H-centred pooling; training seed 20; checkpoint selected from epoch 30 onward on the mean of the nanocluster and surface validation MAEs. |
| `M6_energy_model_from_scratch.pt` | Same architecture and split as M6, trained without M5 initialization (baseline control). |
| `retention_model.pt` | Motif-retention classifier: same encoder with hidden dimension 64, O/H-centred pooling (σ = 1.0 Å, anchor boost 0.5), separate nanocluster and surface heads; MACE-relaxed inputs; training seed 32; checkpoint selected on the nanocluster F1 at the screening threshold s_ret = 0.80. |

## Installation

Python 3.10 or newer is recommended. A basic environment can be created from
the repository root with:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch and PyTorch Geometric may require platform- or CUDA-specific wheels;
follow their official installation instructions if the generic installation
does not match the local hardware. CPU execution is supported by the GNN
scripts but is substantially slower than GPU execution.

Two external components are not installed by this repository:

- **MACE-MH-1** is required only to regenerate the relaxed bare Ni structures.
  Download the public model and set `model_path` in
  `ML_relaxed_bare_geom/MACE/geo_opt_MACE_NPs.py` or
  `geo_opt_MACE_SLABs.py`. The supplied relaxed bare structures allow the GNN
  workflows to be used without rerunning these optimizations.
- **Quantum ESPRESSO** is required to rerun the DFT calculations. The files in
  `QuantumESPRESSO/` are calculation inputs, not a bundled QE installation.
  Supply compatible pseudopotentials under the directory specified by
  `pseudo_dir` and run them with an appropriate QE executable and computing
  environment.

The Python requirements are intentionally not hardware-pinned. Exact bitwise
agreement after retraining is not guaranteed across PyTorch/PyG, CUDA, or
hardware versions; the released checkpoints and reference outputs are supplied
for direct comparison.

## Released datasets and fixed splits

### Adsorption-energy models

| Dataset | Configurations |
|---|---:|
| M5 nanoclusters | 1,749 |
| M6 nanoclusters | 1,861 |
| M6 periodic surfaces | 216 |
| M6 total | 2,077 |

All splits are grouped: configurations whose model-input graphs agree within
0.02 Å (maximum deviation of node features and inter-node distances after node
matching, evaluated with both the DFT- and the MACE-relaxed geometries) are
always placed in the same subset, so no validation configuration has a
near-duplicate in the training set.

The exact M6 split used for the released paper checkpoint is:

| Domain | Training | Validation | Total |
|---|---:|---:|---:|
| Nanoclusters | 1,485 | 376 | 1,861 |
| Periodic surfaces | 178 | 38 | 216 |
| **All** | **1,663** | **414** | **2,077** |

The M5 checkpoint uses the same nanocluster split restricted to the M5 frames
(1,393 training, 356 validation;
`training_scripts/paper_splits/M5_energy_model_paper_split.json`).

This membership is stored in
`training_scripts/paper_splits/M6_energy_model_paper_split.json`. The matching
structures are also distributed as
`models_checkpoints/M6_energy_model_all_train_data.extxyz` and
`models_checkpoints/M6_energy_model_all_valid_data.extxyz`.

### Retention model

The raw paired initial/relaxed datasets contain 5,670 nanocluster pairs and 269
slab pairs. After the validity filters used by the model, the released
checkpoint split contains:

| Domain | Training | Validation | Valid total |
|---|---:|---:|---:|
| Nanoclusters | 4,500 | 1,158 | 5,658 |
| Periodic surfaces | 210 | 58 | 268 |
| **All** | **4,710** | **1,216** | **5,926** |

The exact membership is stored in
`training_scripts/paper_splits/retention_checkpoint_split.json`.

## Reproducing model training

The training files use paths relative to `training_scripts/`, so run them from
that directory:

```bash
cd training_scripts
```

### M5 energy model

```bash
python train_M5_energy_model.py
```

This trains the nanoparticle-only M5 model from scratch.

### M6 energy model

To reproduce the paper, use the provided split. This is the default setting
near the top of `train_M6_energy_model.py`:

```python
FIXED_SPLIT_JSON = "paper_splits/M6_energy_model_paper_split.json"
```

For a new seeded split, set `FIXED_SPLIT_JSON = None`. Then run:

```bash
python train_M6_energy_model.py
```

By default, M6 is fine-tuned from the released M5 checkpoint. Nanocluster and
surface samples have regression weights of 1 and 4, respectively. Both M6 runs
select checkpoints from epoch 30 onward using the equal-weight mean of the
unweighted nanocluster and slab validation MAEs, with an early-stopping
patience of 25 epochs.

Setting `FINE_TUNE = False` trains the same architecture from scratch on the
same split. The released from-scratch run selected epoch 132 and stopped at
epoch 157. Its checkpoint is `models_checkpoints/M6_energy_model_from_scratch.pt`.

### Retention model

To reproduce the paper, use the provided split. This is the default setting
near the top of `train_retention_classifier.py`:

```python
FIXED_SPLIT_FILE = "paper_splits/retention_checkpoint_split.json"
USE_FIXED_SPLIT = True
```

Then run:

```bash
python train_retention_classifier.py
```

With `USE_FIXED_SPLIT = False`, the script instead creates a new grouped split
using the configured seed. The training scripts save new checkpoints and
statistics in `training_scripts/`; they do not overwrite the released files in
`models_checkpoints/` unless paths are changed explicitly.

The corresponding post-training analyses can be run, from the same directory,
with:

```bash
python analysis_train_M5_energy_model.py
python analysis_train_M6_energy_model.py
python analysis_train_retention_model.py
```

By default (`MODEL_PATH`), each analysis script evaluates the corresponding
released checkpoint in `models_checkpoints/`, so running it directly
reproduces the reported validation metrics. To evaluate a model trained in this
directory instead, set `MODEL_PATH = MODEL_OUT` (`tr.MODEL_OUT` in
`analysis_train_M6_energy_model.py`).

## Screening adsorption-site pairs

`training_scripts/prediction.py` enumerates top, bridge, threefold-hollow, and
fourfold-hollow O/H site pairs on a relaxed bare Ni structure, predicts their
adsorption energies, optionally predicts exact-site retention, and writes a
ranked CSV.

Before running it, review the **USER SETTINGS** block. At minimum, set:

- `SYSTEM_NAME` and the bare-structure path;
- the output CSV path (`OUT_CSV_ALL`, by default
  `predictions/<SYSTEM_NAME>/`);
- `MIN_SITE_DIST` and `MAX_SITE_DIST` for the system being screened;
- `USE_PBC` and `TOP_SURFACE_ONLY` for the intended finite or periodic
  geometry;
- `SCORE_NEAR_ONLY`, depending on whether only near O/H site pairs or all pairs
  should be scored; and
- `USE_RETENTION_MODEL`, depending on whether retention scores are
  required.

The defaults are those used for the nanoclusters. For both periodic test
surfaces, the paper used `SURFACE_METHOD = "cn"`,
`INCLUDE_SQUARE_DERIVED_HOLLOW = False`, `MIN_SITE_DIST = 1.4`,
`MAX_SITE_DIST = 6.5`, and `SCORE_NEAR_ONLY = True`.

| Surface | `INCLUDE_HOLLOW4` | `PAIR_DISTANCE_SPLIT` (Å) | Scored O/H site separation (Å) |
|---|---|---:|---:|
| Ni(111)-4×3 | `False` | 5.0 | 1.4–5.0 |
| Ni(100)-4×4 | `True` | 5.1 | 1.4–5.1 |

With near-only screening enabled, `PAIR_DISTANCE_SPLIT` sets the upper limit
for scored pairs. The domain used by the GNN is
determined from the structure's PBC flags. For periodic surfaces, an O/H site
pair whose separation lies exactly at half a lattice vector has two equally
close periodic images; when these give different local graphs, the bare anchor
indices do not define a unique candidate, and the pair is skipped by default
(`SKIP_PBC_AMBIGUOUS = True`).

From the repository root, run:

```bash
python training_scripts/prediction.py
```

The ranked CSV files contain the candidate predictions. New rankings are
written to `predictions/<SYSTEM_NAME>/`; the reference rankings in
`test_systems/` used in the paper are never overwritten. Each new run also
writes a `*_settings.json` sidecar beside its CSV, recording the checkpoint
hashes, graph cutoffs, candidate-generation options, geometric filters, and
retention thresholds used for that run. Predictions screen candidate pairs on
a bare Ni geometry; they do not replace structural relaxation or DFT
validation.

## Constructing initial OH* + H* geometries

Open `datasets/build_initial_configurations.ipynb` in JupyterLab. It supports:

- `enumerate` mode, which generates allowed O/H site pairs on a complete
  surface or around a selected local environment; and
- `ranking` mode, which constructs selected candidates from a ranked CSV for
  subsequent DFT validation.

The notebook and `prediction.py` use the same site-catalog construction. Review
the settings in the first notebook section before execution.

## External test systems and paper analyses

The five DFT-validated external systems are Ni55, Ni91, Ni130,
Ni(111)-4x3, and Ni(100)-4x4. Their folders contain the ranked predictions,
initial and DFT-optimized structures, and reference energies.

From the repository root, reproduce the energy/ranking and retention analyses
with:

```bash
python test_systems/analysis_energy_test_systems.py
python test_systems/analysis_retention_test_systems.py
```

The first command writes `absolute_relative_energies.pdf`, `rankings.pdf` and
`rankings_tied_5meV.pdf` (energies within 5 meV treated as ties) in
`test_systems/`; the second writes `retention_confusion_matrix.pdf`.

`test_systems/NPs_prediction_only/` contains prediction-only ranked candidates
for larger Ni nanoclusters. The notebook
`test_systems/structural_analysis.ipynb` reproduces the structural and
generalized-coordination-number analyses based on the ranked candidates. Its
introductory cell lists the output associated with each section.

The surface-coordination and bond-orientational-order descriptors of the bare
structures (surface atomic GCN and $\bar{q}_6$ distributions, Figure S13) are
computed with:

```bash
python test_systems/analyze_bare_Ni_for_paper.py
```

Outputs are written to `test_systems/bare_Ni_structural_analysis/`; the
combined figure for all systems is
`surface_environment_SI_figure_all_systems.pdf`.

### Ni-contact cutoff sensitivity

From the repository root, run:

```bash
python ni_cutoff_sensitivity_scan/cutoff_scan.py
python ni_cutoff_sensitivity_scan/ni_cutoff_extended.py
```

The first script scans the standard Ni–O/Ni–H cutoffs; the second scans the
extended fourfold cutoffs. Both use the M6 datasets and write into
`ni_cutoff_sensitivity_scan/`. See `ni_cutoff_sensitivity_scan/REPORT.md` for
the protocol and reference results.

## Descriptor-based baselines

The baseline directory contains the exact M6 training and validation split
represented as structural descriptors, the saved predictions of M6-MACE and of
M6-MACE trained from scratch, and the Ridge/XGBoost reference models and
results. Training uses only files in this directory; the descriptor builder,
the external prediction script, and the figure script also read the released
structures, checkpoints, bare geometries, and external test systems elsewhere
in the repository.

```bash
cd baselines
python train_descriptor_baselines.py
python predict_external_M6_from_scratch.py   # optional
python make_baseline_figures.py
```

New outputs are written to `baselines/reproduced_results/`; the results used in
the paper remain under `baselines/reference_results/`. See
`baselines/README.md` for descriptor definitions, selected hyperparameters, and
reference metrics.

## Important conventions

- Adsorption energies are reported in eV and are referenced to H2O(g).
- Standard relaxed-site contact cutoffs are 2.20 Å for Ni–O and 2.00 Å for
  Ni–H. Fourfold assignments use extended cutoffs of 2.30 and 2.20 Å,
  respectively, together with the hybrid contact-count rule implemented in the
  code.
- The external optimized-structure analyses use a 1.90 Å short Ni–H convention;
  the rationale is documented in the test-analysis scripts.
- Periodic distances are evaluated with minimum-image conventions, and slab
  GNNs include the required periodic images in the local graph.
- Configuration indices in the fixed-split manifests refer to the order of
  frames in the corresponding extxyz files. Do not reorder those files before
  using the manifests.

## Citation

If you use these data, models, or scripts, please cite the accompanying paper.

|   |              [https://doi.org/10.48550/arXiv.2611.20706](https://doi.org/10.48550/arXiv.2611.20706) |
| - | -------------------------------------------------------------------------------------------------- |

## License

The code and materials are released under the MIT License; see `LICENSE`.
