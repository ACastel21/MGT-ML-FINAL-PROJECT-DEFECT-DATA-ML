# MGT 661 — AI4I Manufacturing Failure Prediction
Andrey Castel | Extension of MGT 665 (Andrey Castel and James O'Dell, 2025)

## Objective
Extend the original research in two stages. Phase 1 holds the original defect-severity dataset and historical split constant to test whether adding a 64/32-neuron multilayer perceptron (MLP) improves the Decision Tree and 100-tree Random Forest baselines. Phase 2 repeats the model-family comparison on AI4I, a larger synthetic sensor dataset with both normal and failed observations. The two datasets have different targets; scores are compared within each dataset, not treated as a controlled cross-dataset gain.

## Phase 1 — Preliminary hypothesis and original-data benchmark
The original report concluded that the roughly balanced severity classes were difficult to predict and that only defective records were available. H1: adding the MLP improves critical-defect recall, F1 and precision-recall performance over the no-ID Random Forest. H0: meaningful improvement is not demonstrated. This is a retrospective pilot, not an independent validation set for AI4I. The original 70/30 split (seed 42) is retained, with 700 training and 300 test observations. Critical class: 97 test rows. The no-ID comparison is primary; with-ID results are a sensitivity check. Repair cost/inspection details are retained for historical comparison, not necessarily available before failure.

| Model | Accuracy | Macro F1 | Critical recall | Critical F1 | Critical AP | Critical PR-AUC | Critical ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 29.33% | 29.13% | 25.77% | 24.75% | 30.14% | 36.79% | 43.18% |
| Random Forest | 32.33% | 31.49% | 39.18% | 36.19% | 31.29% | 30.62% | 48.05% |
| MLP | 30.00% | 19.21% | 0.00% | 0.00% | 32.00% | 31.50% | 50.54% |

The MLP detected no critical defects at multiclass argmax, and its AP was below the 32.33% critical prevalence. The most-frequent-class baseline achieved 38.33% accuracy. The hypothesis was not supported; adding complexity alone did not solve the original data limitation. This motivates the richer AI4I benchmark. AP and trapezoidal PR-AUC are reported separately because tied probabilities can inflate trapezoidal area. No significance test or independent external validation is claimed. The no-ID RF reproduces the historical no-ID result; the original notebook's first RF also used no-ID features, so the new notebook explicitly fits both configurations. See [Phase 1 notebook](notebooks/MGT661_Phase1_Original_Defect_MLP.ipynb) and [metrics](legacy_results/legacy_model_metrics.csv).

![Phase 1 comparison](legacy_results/legacy_model_comparison.svg)

![Phase 1 confusion matrices](legacy_results/legacy_confusion_matrices.svg)

## Phase 2 — Run in Codespaces
From the repository root: `pip install -r MGT661/requirements.txt`, then run `MGT661/notebooks/MGT661_Phase1_Original_Defect_MLP.ipynb` first and `MGT661/notebooks/MGT661_AI4I_MLP_Comparison.ipynb` second. The included CSV is the supplied AI4I 2020 dataset (UCI, https://doi.org/10.24432/C5HS5C; CC BY 4.0). Results export to `MGT661/ai4i_results/`.

## Phase 2 — AI4I results
10,000 rows, 339 failures (3.39%), no missing values or exact duplicate rows. Seed 42; stratified 56% training, 14% validation, 30% held-out test. Identifiers and failure-mode flags excluded. Thresholds maximize positive-class F1 on validation; model selection uses validation AP. All models use the same raw features; MLP receives scaled numeric inputs. No resampling. Python/scikit-learn 1.8.0 benchmark.

| Model | Recall | F1 | AP | PR-AUC (trapezoidal) | ROC-AUC | Missed failures | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 66.67% | 68.00% | 47.39% | 68.59% | 82.82% | 34 | 30 |
| Random Forest | 66.67% | 70.47% | 72.39% | 72.82% | 97.29% | 34 | 23 |
| MLP | 61.76% | 57.53% | 61.17% | 60.75% | 96.62% | 39 | 54 |

MLP versus Random Forest: recall −4.90 percentage points, F1 −12.93, AP −11.22, PR-AUC −12.07, ROC-AUC −0.67. MLP improved AP and ROC-AUC versus the single tree but not recall, F1 or trapezoidal PR-AUC. AP and trapezoidal PR-AUC differ, especially for the tree's discrete probabilities. Random Forest is the validation-selected model (AP 0.7532 versus MLP 0.7309). The proposed five-point recall improvement was not met. On the held-out set, RF caught five more failures with 31 fewer false alarms than MLP. This is a valid negative finding, not evidence that neural networks generally underperform. Further study should compare class weighting/oversampling within training folds, repeated seeds and time-forward validation on actual factory data. No production deployment or savings claim is supported.

## Outputs
The `legacy_results/` folder contains the original-data metrics and MLP deltas; running the Phase 1 notebook creates comparison charts, confusion matrices and critical-class precision-recall curves. The AI4I results folder contains metrics at both default and validation-selected thresholds, improvement deltas, validation permutation importance and plots (class distribution, sensor distributions, confusion matrices, ROC, precision-recall and model comparison). The code cells were executed as Python to generate the benchmark; notebook output cells are not prepopulated. Run All in Codespaces to reproduce.
