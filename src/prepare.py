import pandas as pd
import yaml
import os
from sklearn.model_selection import train_test_split

# Assisted by Antigravity
def prepare_data():
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)
    
    split_ratio = params['prepare']['split_ratio']
    random_state = params['prepare']['random_state']
    
    df = pd.read_csv('data/raw/kc_house_data.csv')
    
    # Cleaning: drop useless columns like id and date
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
    if 'date' in df.columns:
        df = df.drop('date', axis=1)
    
    # The requirement is 90% Training/Validation, 10% Test
    train_df, test_df = train_test_split(df, test_size=(1 - split_ratio), random_state=random_state)
    
    os.makedirs('data/prepared', exist_ok=True)
    train_df.to_csv('data/prepared/train.csv', index=False)
    test_df.to_csv('data/prepared/test.csv', index=False)
    print("Data preparation complete. Saved to data/prepared/")

if __name__ == "__main__":
    prepare_data()
