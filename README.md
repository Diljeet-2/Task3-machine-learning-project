# Customer Churn Prediction & Retention Scoring System

## Overview
This repository contains an end-to-end Machine Learning pipeline to identify at-risk customers, assign churn probabilities, explain predictions, and generate actionable retention recommendations. This project addresses the core requirements of TEYZIX CORE for Task DS-3.

## Project Structure
- `data/`: Contains synthetic dataset and the SQLite database for mock PostgreSQL scoring records.
- `src/`: Core Python pipeline.
  - `data_generator.py`: Generates the synthetic telecom customer dataset.
  - `features.py`: Feature engineering rules.
  - `train.py`: Trains Logistic Regression, XGBoost, and LightGBM models, comparing them and outputting the best one.
  - `scoring.py`: Weekly batch scoring simulation with SHAP values for explainability.
- `models/`: Saved models, scalers, and metadata.
- `reports/`: Generates logs, comparison reports, and business impact analysis.
- `dashboard/`: Streamlit app for real-time risk segment monitoring.

## Setup & Running the Pipeline
It is recommended to run this in a virtual environment.
```bash
pip install -r requirements.txt
```

### 1. Generate Data
```bash
python src/data_generator.py
```

### 2. Train and Evaluate Models
```bash
python src/train.py
```
This produces a markdown report `reports/model_comparison_report.md` comparing LogisticRegression, XGBoost, and LightGBM.

### 3. Run Weekly Batch Scoring
```bash
python src/scoring.py
```
Outputs the predictions and SHAP explanations to `data/churn_predictions.db` and generates `reports/anonymized_call_list.csv`.

### 4. Launch Dashboard
```bash
streamlit run dashboard/app.py
```
Navigate to the provided `localhost` URL to view risk segments, distributions, and the retention action desk.

## Key Features
- **Explainable AI:** Uses SHAP to generate localized explanations per customer prediction ("Why are they churning?").
- **Automated Retention Recommendations:** Translates highest SHAP driving features into actionable recommendations to the retention team.
- **Robust Pipeline:** Contains reproducible feature engineering and batch scoring.
