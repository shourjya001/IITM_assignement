# House Price Prediction Pipeline

This repository contains a complete, reproducible machine learning pipeline for predicting house prices using the King County House Sales dataset. 
It uses DVC for data tracking and pipeline reproducibility.

**Note on Fair Use of AI:**
This code was created with the assistance of Antigravity (AI). All AI-assisted code blocks are marked with `# Assisted by Antigravity`. However, the overall experimentation design and DVC pipeline structure were independently structured.

## Dataset
We are using the King County House Sales dataset.
Source: [Kaggle](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction)
(Downloaded via public mirror in `src/download_data.py`).

## Setup Instructions

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Initialize Git and DVC:**
   ```bash
   git init
   dvc init
   ```
3. **Run the pipeline:**
   ```bash
   python src/download_data.py
   dvc add data/raw/kc_house_data.csv
   git add .
   git commit -m "Add raw dataset"
   git tag -a data-v1 -m "Raw dataset version 1"
   
   dvc repro
   
   # After repro, models are generated. We should track them with Git LFS.
   git lfs install
   git lfs track "models/*.pkl"
   git add .gitattributes models/
   git commit -m "Add models and pipeline outputs"
   ```

## Experiment Report

**Goal**: Predict house prices using a Traditional ML model and an Advanced tabular model.

**Preprocessing (`prepare.py` & `transform.py`)**:
- Target (`price`) was log-transformed (`log_price`) to handle right skewness, improving model performance.
- `house_age` was synthesized using `yr_built` and `yr_renovated`.
- Numerical features were standardized using `StandardScaler`.
- The dataset was split 90% Training/Validation and 10% Testing.

**Modeling (`train.py`)**:
- **Traditional ML**: Ridge Regression (L2 Regularization). Alpha=1.0. Chose Ridge over simple Linear Regression to handle multicollinearity among housing features.
- **Advanced Model**: LightGBM. n_estimators=200, learning_rate=0.1. Chose LightGBM for its speed and gradient boosting efficiency on tabular data.

**Evaluation (`evaluate.py`)**:
- The models were evaluated on the held-out 10% test set. Results are saved in `metrics.json`.
- A scatter plot for LightGBM's true vs predicted prices is generated in `lgbm_predictions.png`.
