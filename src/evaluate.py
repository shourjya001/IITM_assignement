import pandas as pd
import json
import os
import pickle
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# Assisted by Antigravity
def evaluate_models():
    test_df = pd.read_csv('data/processed/test_transformed.csv')
    
    X_test = test_df.drop('log_price', axis=1)
    y_test = test_df['log_price']
    
    with open('models/ridge_model.pkl', 'rb') as f:
        ridge_model = pickle.load(f)
        
    with open('models/hgbr_model.pkl', 'rb') as f:
        hgbr_model = pickle.load(f)
        
    def get_metrics(y_true, y_pred):
        # We need to inverse transform the log_price to get actual price metrics
        y_true_exp = np.expm1(y_true)
        y_pred_exp = np.expm1(y_pred)
        
        rmse = np.sqrt(mean_squared_error(y_true_exp, y_pred_exp))
        mae = mean_absolute_error(y_true_exp, y_pred_exp)
        r2 = r2_score(y_true_exp, y_pred_exp)
        return {'rmse': float(rmse), 'mae': float(mae), 'r2': float(r2)}
        
    ridge_preds = ridge_model.predict(X_test)
    hgbr_preds = hgbr_model.predict(X_test)
    
    ridge_metrics = get_metrics(y_test, ridge_preds)
    hgbr_metrics = get_metrics(y_test, hgbr_preds)
    
    metrics = {
        'ridge': ridge_metrics,
        'hist_gradient_boosting': hgbr_metrics
    }
    
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # Generate a plot for HGBR true vs predicted
    plt.figure(figsize=(10, 6))
    plt.scatter(np.expm1(y_test), np.expm1(hgbr_preds), alpha=0.3)
    plt.plot([0, 8000000], [0, 8000000], color='red', linestyle='--')
    plt.xlabel('True Price')
    plt.ylabel('Predicted Price')
    plt.title('HGBR: True vs Predicted Prices')
    plt.tight_layout()
    plt.savefig('hgbr_predictions.png')
    
    print("Evaluation complete. Metrics saved to metrics.json")

if __name__ == "__main__":
    evaluate_models()
