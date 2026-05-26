import pandas as pd
import numpy as np
import shap
import joblib
import json
import sqlite3
import os
from datetime import datetime
from features import create_features, get_feature_columns

def segmentation_logic(prob):
    if prob >= 0.7:
        return 'HIGH'
    elif prob >= 0.4:
        return 'MEDIUM'
    else:
        return 'LOW'

def generate_recommendation(top_features):
    # Based on top driving features for probability
    # examples: ['data_usage_ratio', 'late_payments', 'support_tickets']
    actions = []
    for feat in top_features:
        if 'support' in feat or 'complaint' in feat:
            actions.append("Assign priority support follow-up")
        elif 'usage' in feat:
            actions.append("Offer discounted data bundle or engagement campaign")
        elif 'billing' in feat or 'late' in feat or 'charge' in feat:
            actions.append("Payment flexibility plan or review charges")
    
    if not actions:
        actions.append("General check-in call")
        
    # remove duplicates
    return " | ".join(list(set(actions))[:2])

def score_batch(batch_file="data/raw_customers.csv", db_path="data/churn_predictions.db"):
    print("Loading model...")
    model = joblib.load('models/best_model.pkl')
    
    with open('models/metadata.json', 'r') as f:
        meta = json.load(f)
        features = meta['features']
        best_model_name = meta['best_model_name']
        
    print("Loading batch data...")
    df = pd.read_csv(batch_file)
    
    # Process features
    df_feat = create_features(df)
    X = df_feat[features]
    
    # In practice we'd usually use only active customers here, 
    # but we will just pass all simulating a batch
    
    # Scaling if LogisticRegression was picked
    if best_model_name == 'LogisticRegression':
        scaler = joblib.load('models/scaler.pkl')
        X_pred = scaler.transform(X)
    else:
        X_pred = X
        
    print("Predicting...")
    probs = model.predict_proba(X_pred)[:, 1]
    
    print("Calculating SHAP values...")
    if best_model_name == 'LogisticRegression':
        explainer = shap.LinearExplainer(model, X_pred)
    elif best_model_name == 'LightGBM':
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.TreeExplainer(model)
        
    shap_values = explainer.shap_values(X_pred)
    
    # shap_values could be a list for multi-class or single array.
    if isinstance(shap_values, list):
        shap_values = shap_values[1] # get positive class
        
    # Create results dataframe
    results = []
    
    print("Generating explanations & recommendations...")
    for i in range(len(df)):
        cust_id = df.iloc[i]['customer_id']
        prob = float(probs[i])
        risk_level = segmentation_logic(prob)
        
        # Top 3 features pushing prob higher
        cust_shap = shap_values[i]
        top_idx = np.argsort(cust_shap)[-3:][::-1] # indices of top 3 features with highest pos SHAP value
        
        top_features = [features[idx] for idx in top_idx if cust_shap[idx] > 0]
        
        if top_features:
            recommendation = generate_recommendation(top_features)
            explanation = f"Risk driven by: {', '.join(top_features)}"
        else:
            recommendation = "No action required"
            explanation = "Low risk or no clear positive drivers"
            
        results.append({
            'scoring_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'customer_id': cust_id,
            'churn_probability': prob,
            'risk_level': risk_level,
            'top_churn_reasons': explanation,
            'recommended_action': recommendation
        })
        
    res_df = pd.DataFrame(results)
    
    # Save to SQLite
    print(f"Saving to {db_path}...")
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    res_df.to_sql('weekly_scores', conn, if_exists='append', index=False)
    conn.close()
    
    # Generate anonymized call list for HIGH risk
    call_list = res_df[res_df['risk_level'] == 'HIGH'].copy()
    call_list.to_csv("reports/anonymized_call_list.csv", index=False)
    
    print("Scoring complete. Results saved and call list generated.")

if __name__ == "__main__":
    score_batch()
