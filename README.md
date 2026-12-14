# Manufacturing Defect Data - Machine Learning

This repository is used for two graduate machine learning projects at Northwood University. The MGT 661 project builds on the original MGT 665 manufacturing defect analysis.

## MGT 665 Final Project (2025)
Andrey Castel and James O'Dell

Predicting Manufacturing Defects Using Various Models

The original project used manufacturing defect data from Kaggle to predict defect severity and identify patterns in the data.

- Decision Tree
- Random Forest
- Apriori
- K-means clustering

The original notebooks and data are maintained on the main branch.

## MGT 661 Final Project (2026)
Andrey Castel

Manufacturing Defect and Failure Prediction Using Neural Networks

This project extends the original analysis by adding a Multilayer Perceptron (MLP) and comparing it with the Decision Tree and Random Forest models.

- Phase 1: Compare the three models using the original defect severity dataset.
- Phase 2: Compare the same model types using the AI4I 2020 predictive maintenance dataset, which includes both normal and failed observations.

Model performance is compared using Recall, F1, Precision-Recall AUC and ROC-AUC. The Random Forest performed better than the MLP on the primary recall and F1 comparisons in both phases.

[MGT 661 project, notebooks and results](https://github.com/ACastel21/MGT-ML-FINAL-PROJECT-DEFECT-DATA-ML/tree/MGT661-AI4I-Neural-Network/MGT661)

## How to Run

Open the appropriate branch in GitHub Codespaces.

MGT 665:
```bash
pip install -r requirements.txt
```

MGT 661 (MGT661-AI4I-Neural-Network branch):
```bash
pip install -r MGT661/requirements.txt
```

Run the Jupyter notebooks in order.
