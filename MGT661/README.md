# MGT 661 — AI4I Manufacturing Failure Prediction
Andrey Castel | Extension of MGT 665 (Andrey Castel and James O'Dell, 2025)

## Objective
Compare the original Decision Tree and 100-tree Random Forest methods with a 64/32-neuron multilayer perceptron (MLP) on the same AI4I observations. Unlike the original severity classification project, this is binary machine-failure classification on synthetic sensor data, not forecasting at a defined lead time.

## Run in Codespaces
From the repository root: `pip install -r MGT661/requirements.txt`, then open `MGT661/notebooks/MGT661_AI4I_MLP_Comparison.ipynb` and Run All. The included CSV is the supplied AI4I 2020 dataset (UCI, https://doi.org/10.24432/C5HS5C; CC BY 4.0). Results export to `MGT661/ai4i_results/`.

## Results
10,000 rows, 339 failures (3.39%), no missing values or exact duplicate rows. Seed 42; stratified 56% training, 14% validation, 30% held-out test. Identifiers and failure-mode flags excluded. Thresholds maximize positive-class F1 on validation; model selection uses validation AP. All models use the same raw features; MLP receives scaled numeric inputs. No resampling. Python/scikit-learn 1.8.0 benchmark.

| Model | Recall | F1 | AP | PR-AUC (trapezoidal) | ROC-AUC | Missed failures | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 66.67% | 68.00% | 47.39% | 68.59% | 82.82% | 34 | 30 |
| Random Forest | 66.67% | 70.47% | 72.39% | 72.82% | 97.29% | 34 | 23 |
| MLP | 61.76% | 57.53% | 61.17% | 60.75% | 96.62% | 39 | 54 |

MLP versus Random Forest: recall −4.90 percentage points, F1 −12.93, AP −11.22, PR-AUC −12.07, ROC-AUC −0.67. MLP improved AP and ROC-AUC versus the single tree but not recall, F1 or trapezoidal PR-AUC. AP and trapezoidal PR-AUC differ, especially for the tree's discrete probabilities. Random Forest is the validation-selected model (AP 0.7532 versus MLP 0.7309). The proposed five-point recall improvement was not met. On the held-out set, RF caught five more failures with 31 fewer false alarms than MLP. This is a valid negative finding, not evidence that neural networks generally underperform. Further study should compare class weighting/oversampling within training folds, repeated seeds and time-forward validation on actual factory data. No production deployment or savings claim is supported.

## Outputs
The results folder contains metrics at both default and validation-selected thresholds, improvement deltas, validation permutation importance and plots (class distribution, sensor distributions, confusion matrices, ROC, precision-recall and model comparison). The code cells were executed as Python to generate the benchmark; notebook output cells are not prepopulated. Run All in Codespaces to reproduce.
