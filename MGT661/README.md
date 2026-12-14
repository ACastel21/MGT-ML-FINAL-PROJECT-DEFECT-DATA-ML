# MGT 661 Final Project
Andrey Castel

## Objective

Extend the MGT 665 project by comparing Decision Tree, Random Forest and Multilayer Perceptron (MLP) models for manufacturing defect and failure prediction.

## Phase 1 - Original Defect Data

The original 1,000-record dataset and 70/30 split are used to compare defect severity models. The primary comparison excludes defect ID.

[Phase 1 notebook](notebooks/MGT661_Phase1_Original_Defect_MLP.ipynb) | [Results](legacy_results/legacy_model_metrics.csv)

| Model | Critical Recall | Critical F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|
| Decision Tree | 25.77% | 24.75% | 36.79% | 43.18% |
| Random Forest | 39.18% | 36.19% | 30.62% | 48.05% |
| MLP | 0.00% | 0.00% | 31.50% | 50.54% |

The MLP did not improve critical defect recall or F1. The original dataset contains only defective observations.

## Phase 2 - AI4I Dataset

The [AI4I 2020 predictive maintenance dataset](https://doi.org/10.24432/C5HS5C) (UCI, CC BY 4.0) contains 10,000 synthetic records, including 339 machine failures. The models use the same stratified training, validation and test splits (56/14/30). Identifiers and failure-mode flags are excluded. Classification thresholds are selected using validation F1.

[Phase 2 notebook](notebooks/MGT661_AI4I_MLP_Comparison.ipynb) | [Results](ai4i_results/model_metrics.csv)

| Model | Recall | F1 | AP | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 66.67% | 68.00% | 47.39% | 68.59% | 82.82% |
| Random Forest | 66.67% | 70.47% | 72.39% | 72.82% | 97.29% |
| MLP | 61.76% | 57.53% | 61.17% | 60.75% | 96.62% |

Random Forest was selected using validation average precision (AP). The MLP did not meet the proposed five-percentage-point recall improvement. The two datasets have different targets, so results are compared within each phase. The AI4I results classify the recorded failure flag and do not establish future failure prediction on actual plant data.

## How to Run

From the repository root:
```bash
pip install -r MGT661/requirements.txt
```

Run Phase 1 and then Phase 2 in Codespaces. Charts and metric tables are saved in the respective results folders.
