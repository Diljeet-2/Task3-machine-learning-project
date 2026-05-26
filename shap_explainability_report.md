# SHAP Explainability Report

## Overview
Black-box machine learning models (like XGBoost and LightGBM) are powerful but lack intrinsic transparency. In a business context, predicting *that* a customer will churn is less valuable than explaining *why* they will churn, as the latter enables targeted interventions. We utilize **SHAP (SHapley Additive exPlanations)** to interpret model predictions globally and locally.

## Global Explanations (Feature Importance)
The structural importance of the variables is consistently shown by SHAP values across the entire dataset. In our analysis, key drivers of the churn prediction typically are:
- **`data_usage_ratio`**: A severe drop in data usage compared to personal historical average is the single highest predictor of abandonment.
- **`late_payments` & `charge_variance`**: Billing issues and sudden price spikes heavily drive up churn probability.
- **`support_ticket_density`**: High frequency of complaints/tickets in recent months pushes users out.

## Local Explanations (Per-Customer Level)
During the weekly batch scoring pipeline (`src/scoring.py`), SHAP values are calculated individually for **every single customer**.

### How we interpret it:
Each prediction generates an array of SHAP values matching the feature array. 
- A **positive** SHAP value pushes the probability of churn *higher*.
- A **negative** SHAP value pushes the probability *lower* (retention).

### Translating to the Business:
We extract the Top 3 positive SHAP driver features for any given customer and translate them into pure business actions:
- If SHAP highlights `support_ticket_density`, the UI shows: **"Assign priority support follow-up"**.
- If SHAP highlights `charge_variance`, the UI shows: **"Payment flexibility plan or review charges"**.

This guarantees that non-technical teams (like call center representatives) immediately understand why the risk score is HIGH and what exact intervention script to use, without needing to understand machine learning algorithms.
