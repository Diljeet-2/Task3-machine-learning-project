import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def generate_telecom_data(n_samples=10000, save_path="data/raw_customers.csv"):
    np.random.seed(42)
    
    customer_ids = [f"CUST_{i:06d}" for i in range(1, n_samples + 1)]
    
    # Base features
    tenure_months = np.random.randint(1, 72, n_samples)
    
    # Usage patterns
    monthly_calls_made = np.random.normal(150, 50, n_samples)
    data_usage_gb = np.random.gamma(2, 5, n_samples)
    activity_frequency_days = np.random.randint(1, 30, n_samples)
    
    # Trend based features (last month compared to average)
    usage_drop_ratio = np.random.beta(5, 2, n_samples) # higher means usage remained, lower means dropped
    current_month_data_gb = data_usage_gb * usage_drop_ratio
    
    # Billing history
    monthly_charges = 20 + data_usage_gb * 2 + np.random.normal(0, 5, n_samples)
    total_charges = monthly_charges * tenure_months * np.random.uniform(0.9, 1.1, n_samples)
    late_payments = np.random.poisson(0.5, n_samples)
    billing_spikes = np.random.binomial(1, 0.15, n_samples)
    
    # Support interactions
    support_tickets = np.random.poisson(1, n_samples)
    complaints = np.random.binomial(1, 0.2, n_samples)
    
    # Simulate Churn target (1 = Churned, 0 = Retained)
    # Higher risk if: usage dropped, high late payments, high complaints, recent billing spike, low tenure
    churn_prob = (
        0.3 * (1 - usage_drop_ratio) +
        (late_payments > 2) * 0.15 +
        (complaints == 1) * 0.2 +
        (billing_spikes == 1) * 0.15 +
        (tenure_months < 6) * 0.1 +
        np.random.normal(0, 0.05, n_samples)
    )
    
    churn = (churn_prob > 0.45).astype(int)
    
    df = pd.DataFrame({
        "customer_id": customer_ids,
        "tenure_months": tenure_months,
        "monthly_calls_made": np.clip(monthly_calls_made, 0, None).astype(int),
        "data_usage_gb": np.clip(data_usage_gb, 0, None).round(2),
        "current_month_data_gb": np.clip(current_month_data_gb, 0, None).round(2),
        "activity_frequency_days": activity_frequency_days,
        "monthly_charges": np.clip(monthly_charges, 10, None).round(2),
        "total_charges": np.clip(total_charges, monthly_charges, None).round(2),
        "late_payments": late_payments,
        "billing_spikes": billing_spikes,
        "support_tickets": support_tickets,
        "complaints": complaints,
        "churn": churn
    })
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Generated {n_samples} records and saved to {save_path}")
    print(df['churn'].value_counts(normalize=True))
    
    return df

if __name__ == "__main__":
    generate_telecom_data()
