import pandas as pd
import yaml
import os
import pickle
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

# Assisted by Antigravity
def train_models():
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)
    
    alpha = params['train']['ridge_alpha']
    max_iter = params['train']['hgbr_max_iter']
    learning_rate = params['train']['hgbr_learning_rate']
    
    train_df = pd.read_csv('data/processed/train_transformed.csv')
    
    X_train = train_df.drop('log_price', axis=1)
    y_train = train_df['log_price']
    
    # Train Traditional ML Model: Ridge Regression
    print("Training Ridge Regression...")
    ridge_model = Ridge(alpha=alpha)
    ridge_model.fit(X_train, y_train)
    
    # Train Advanced Model: HistGradientBoostingRegressor
    print("Training HistGradientBoostingRegressor...")
    hgbr_model = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=learning_rate, random_state=42)
    hgbr_model.fit(X_train, y_train)
    
    # Save models
    os.makedirs('models', exist_ok=True)
    with open('models/ridge_model.pkl', 'wb') as f:
        pickle.dump(ridge_model, f)
        
    with open('models/hgbr_model.pkl', 'wb') as f:
        pickle.dump(hgbr_model, f)
        
    print("Models trained and saved to models/")

if __name__ == "__main__":
    train_models()
