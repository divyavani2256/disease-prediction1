# 🧑‍⚕️ Disease Prediction Toolkit

## Overview
This repository implements a Disease Prediction Toolkit following the Bootcamp PDF:
- Preprocess healthcare data
- Train three ML models (Logistic Regression, Decision Tree, Random Forest)
- Evaluate with Accuracy, Precision, Recall, F1, ROC-AUC
- Visualize Confusion Matrices and ROC Curves

## How to Use (Google Colab)
1. Open `notebooks/Disease_Prediction_Toolkit.ipynb` in Google Colab.
2. Upload `heart.csv` (UCI) or `diabetes.csv` when prompted.
3. Run all cells to train, evaluate, and save `model_results.csv`.

## Local Sample Outputs
Included sample outputs generated on the Breast Cancer dataset (for demonstration):
- `results/model_results_sample.csv`
- `results/*_CM.png`
- `results/ROC_Curves.png`

## Folder Structure
```
DiseasePrediction_Submission/
  ├─ data/                         # place heart.csv or diabetes.csv here (if running locally)
  ├─ notebooks/
  │   └─ Disease_Prediction_Toolkit.ipynb
  ├─ scripts/
  │   └─ disease_prediction.py
  ├─ results/
  │   ├─ model_results_sample.csv  # sample results (breast cancer dataset)
  │   ├─ Logistic_Regression_CM.png
  │   ├─ Decision_Tree_CM.png
  │   └─ Random_Forest_CM.png
  │   └─ ROC_Curves.png
  └─ docs/
      └─ Disease_Prediction_Project.pptx
```

## Requirements
- Python 3.x
- pandas, numpy, scikit-learn, matplotlib, seaborn

## Credits
- Datasets: UCI Heart / PIMA Diabetes (Kaggle)
- Author: Your Name
