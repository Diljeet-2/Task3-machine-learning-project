import pandas as pd
import numpy as np
import os
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
from features import create_features, get_feature_columns

def evaluate_model(y_true, y_pred, y_prob):
    return {
        'roc_auc': roc_auc_score(y_true, y_prob),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
    }

def train_models():
    # Load data
    df = pd.read_csv("data/raw_customers.csv")
    
    # Feature Engineering
    df_feat = create_features(df)
    features = get_feature_columns(df_feat)
    
    X = df_feat[features]
    y = df_feat['churn']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
        'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
        'LightGBM': lgb.LGBMClassifier(random_state=42)
    }
    
    results = {}
    best_model_name = None
    best_f1 = -1
    best_model = None
    
    for name, model in models.items():
        print(f"Training {name}...")
        if name == 'LogisticRegression':
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            
        metrics = evaluate_model(y_test, y_pred, y_prob)
        results[name] = metrics
        print(f"{name} Results: {metrics}")
        
        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1']
            best_model_name = name
            best_model = model
            
    print(f"\nBest Model: {best_model_name} with F1-Score: {best_f1:.4f}")
    
    # Save the pipeline artifacts
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports', exist_ok=True)
    
    joblib.dump(best_model, f'models/best_model.pkl')
    # Save scaler for LR if needed, but since we are picking best maybe we don't always need scaler if tree based
    joblib.dump(scaler, 'models/scaler.pkl')
    with open('models/metadata.json', 'w') as f:
        json.dump({'best_model_name': best_model_name, 'features': features}, f)
        
    with open('reports/model_comparison.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    # Generate a markdown report
    with open('reports/model_comparison_report.md', 'w') as f:
        f.write("# Model Comparison Report\n\n")
        f.write("| Model | ROC-AUC | Precision | Recall | F1 Score |\n")
        f.write("|---|---|---|---|---|\n")
        for name, metrics in results.items():
            f.write(f"| {name} | {metrics['roc_auc']:.4f} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} |\n")
        f.write("\n\n")
        f.write(f"**Selected Model:** {best_model_name} (based on highest F1-Score)\n")
        
if __name__ == "__main__":
    train_models()
