# Descriptor-based baselines

This folder reproduces the Ridge and XGBoost comparisons in Section S5 of the Supporting Information. It also includes the predictions of the fine-tuned M6-MACE model and the same GNN architecture trained from scratch.

## Data and models

| Split | Nanoclusters | Periodic surfaces | Total |
|---|---:|---:|---:|
| Training | 1,485 | 178 | 1,663 |
| Validation | 376 | 38 | 414 |

All four models use the same M6 split. The descriptor models predict the DFT adsorption energy from the co-adsorption motif, the O- and H-site generalized coordination numbers, and the distance between the anchor centroids. Final motifs and anchor indices come from the DFT-relaxed adsorbate configurations. The numerical descriptors are evaluated on the corresponding MACE-relaxed bare Ni geometry. GCN uses a 3.0 Å Ni–Ni cutoff and site normalizations of 12, 18, 22, and 26 for top, bridge, threefold, and fourfold sites.

The training weights are 1 for nanoclusters and 4 for surfaces. Ridge and XGBoost hyperparameters are selected by the equal-weight mean of the unweighted nanocluster and slab validation MAEs. The selected Ridge regularization is `alpha=0.01`. The selected XGBoost settings are depth 4, learning rate 0.03, and L2 regularization 1. The XGBoost seed is 20.

Both GNNs use seed 20 and the smooth edge cutoff. The fine-tuned model starts from M5-MACE. The from-scratch control uses the same M6 split and checkpoint-selection rule, which uses the mean of the nanocluster and slab validation MAEs from epoch 30 onward. To retrain the control, use `../training_scripts/train_M6_energy_model.py` with `FINE_TUNE = False`.

- `datasets/baseline_dataset.csv` contains the descriptors, target energies, frame identifiers, split assignments, and sample weights. `datasets/baseline_dataset_audit.json` records the source counts and descriptor protocol.
- `datasets/M6_energy_model_predictions.csv` and `datasets/M6_from_scratch_predictions.csv` contain the GNN predictions on the M6 train and validation split.
- `datasets/external_test_sites.csv` contains the final O/H anchor indices, motifs, descriptors, and DFT and fine-tuned M6-MACE energies for 203 configurations across the five external test systems, including 35 for Ni130 and 27 for Ni(111)-4×3. Anchors are zero-based indices into the corresponding bare Ni structures.
- `reference_results/` contains the released portable models, preprocessing, hyperparameter trials, and per-configuration predictions and metrics.

## Reproducing the comparisons

Install the dependencies listed in the repository's `requirements.txt`. From this folder, run:

```bash
python build_baseline_dataset.py
python train_descriptor_baselines.py
python predict_external_M6_from_scratch.py
python make_baseline_figures.py
```

Each script writes its outputs to `reproduced_results/`. The training script uses the supplied descriptor table by default. Pass `--dataset reproduced_results/baseline_dataset.csv` to fit from the rebuilt table. The descriptor builder reads the released M6 train/validation structures and bare geometries from the repository. For slabs, it counts GCN neighbors by atom and periodic image relative to the compact set of anchor images.

The external prediction script uses the bundled test-site table, the released from-scratch checkpoint, and the bare MACE test geometries. The figure script uses the reference models and predictions by default and creates `figure_S08.pdf` and `figure_S09.pdf`. Pass `--results-dir reproduced_results` to use your fitted models and newly generated from-scratch predictions. To recompute the external descriptors from the raw external configurations and fine-tuned rankings, pass `--validation-root ../test_systems`.

## Reference results

| Model | All validation MAE (eV) | Nanocluster MAE (eV) | Surface MAE (eV) |
|---|---:|---:|---:|
| Ridge | 0.111 | 0.116 | 0.060 |
| XGBoost | 0.097 | 0.099 | 0.082 |
| M6-MACE from scratch | 0.057 | 0.058 | 0.046 |
| M6-MACE | 0.054 | 0.051 | 0.081 |

These are absolute-energy MAEs. The full internal and external results are in `reference_results/internal_validation_metrics.csv` and `reference_results/baseline_external_metrics.csv`. For relative energies, both the DFT and predicted energies are shifted by their respective values for the same configuration, the DFT minimum within that system.
