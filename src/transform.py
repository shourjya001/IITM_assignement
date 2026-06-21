import pandas as pd
import yaml
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle

# Assisted by Antigravity
def transform_data():
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)
    
    target_col = params['transform']['target_col']
    
    train_df = pd.read_csv('data/prepared/train.csv')
    test_df = pd.read_csv('data/prepared/test.csv')
    
    def apply_feature_engineering(df):
        # Calculate effective age of the house
        # If renovated, consider the renovation year as the 'built' year for age
        current_year = 2026 
        df['house_age'] = current_year - np.where(df['yr_renovated'] > 0, df['yr_renovated'], df['yr_built'])
        
        # Log transform price to reduce right-skewness
        if target_col in df.columns:
            df['log_price'] = np.log1p(df[target_col])
            df = df.drop(target_col, axis=1)
            
        return df

    train_df = apply_feature_engineering(train_df)
    test_df = apply_feature_engineering(test_df)
    
    # Identify numerical columns for scaling
    num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    if 'log_price' in num_cols:
        num_cols.remove('log_price')
        
    scaler = StandardScaler()
    train_df[num_cols] = scaler.fit_transform(train_df[num_cols])
    test_df[num_cols] = scaler.transform(test_df[num_cols])
    
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    train_df.to_csv('data/processed/train_transformed.csv', index=False)
    test_df.to_csv('data/processed/test_transformed.csv', index=False)
    
    # Save the scaler
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
        
    print("Data transformation complete. Saved to data/processed/")

if __name__ == "__main__":
    transform_data()
