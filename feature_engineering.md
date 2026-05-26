# Feature Engineering Documentation

This document explains the feature transformations applied to the raw telecom customer data. These features were engineered to increase predictive power for the churn classification model.

## 1. Financial Features
- **`avg_monthly_charge`**: 
  - *Formula:* `total_charges / tenure_months`
  - *Rationale:* Identifies inconsistencies between expected overall cost and actual running cost. Customers with high running costs compared to tenure tend to be less satisfied.
- **`charge_variance`**:
  - *Formula:* `monthly_charges - avg_monthly_charge`
  - *Rationale:* Pinpoints sudden spikes or drops in monthly bills. A positive, high variance indicates a recent billing spike, which is a known major churn trigger.

## 2. Usage Pattern Features
- **`data_usage_ratio`**:
  - *Formula:* `current_month_data_gb / data_usage_gb` (historical monthly average)
  - *Rationale:* Extracts relative behavioral changes. A drop below 1 indicates reducing engagement.
- **`low_usage_flag`**:
  - *Formula:* Binary flag (1 if `data_usage_ratio < 0.5` else 0)
  - *Rationale:* Represents a sharp detachment, usually indicating a customer who has already mentally churned or transitioned to a competitor.

## 3. Experience & Support Features
- **`support_ticket_density`**:
  - *Formula:* `support_tickets / tenure_months`
  - *Rationale:* Raw support tickets lack context of time. 5 tickets in 1 month is extremely high risk compared to 5 tickets over 5 years. This captures intensity of friction.

## 4. Lifecycle Stage Indicators
- **`is_new_customer`**: Binary flag for `tenure_months <= 3`. New customers have high flight risk due to onboarding issues.
- **`is_long_term_customer`**: Binary flag for `tenure_months >= 24`. Represents established base customers where churn is generally lower.

These logically grouped features transform the raw, absolute numbers into scalable relative indicators that ML models (especially linear models) can leverage effectively.
