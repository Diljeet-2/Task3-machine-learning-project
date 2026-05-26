import pandas as pd
import numpy as np

def create_features(df):
    """
    Creates engineered features from the raw telecom customer data.
    """
    df_feat = df.copy()
    
    # Financial features
    df_feat['avg_monthly_charge'] = df_feat['total_charges'] / df_feat['tenure_months'].replace(0, 1)
    df_feat['charge_variance'] = df_feat['monthly_charges'] - df_feat['avg_monthly_charge']
    
    # Usage features
    df_feat['data_usage_ratio'] = df_feat['current_month_data_gb'] / df_feat['data_usage_gb'].replace(0, 1)
    df_feat['low_usage_flag'] = (df_feat['data_usage_ratio'] < 0.5).astype(int)
    
    # Support & Experience
    df_feat['support_ticket_density'] = df_feat['support_tickets'] / df_feat['tenure_months'].replace(0, 1)
    
    # Lifecycle stage
    df_feat['is_new_customer'] = (df_feat['tenure_months'] <= 3).astype(int)
    df_feat['is_long_term_customer'] = (df_feat['tenure_months'] >= 24).astype(int)
    
    return df_feat

def get_feature_columns(df):
    drop_cols = ['customer_id', 'churn']
    return [c for c in df.columns if c not in drop_cols]

if __name__ == "__main__":
    import os
    
    # Quick test execution if the script is run directly
    sample_data_path = "data/raw_customers.csv"
    if os.path.exists(sample_data_path):
        print(f"Loading sample data from {sample_data_path}...")
        df = pd.read_csv(sample_data_path)
        
        print("Engineering features...")
        df_feat = create_features(df)
        
        new_cols = [c for c in df_feat.columns if c not in df.columns]
        print(f"\nSuccessfully generated {len(new_cols)} new features:")
        for col in new_cols:
            print(f" - {col}")
            
        print("\nSample Output (first 2 rows of new features):")
        print(df_feat[new_cols].head(2).to_string())
    else:
        print(f"To test this script, please generate '{sample_data_path}' first.")
