import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

def load_and_clean_data():
    base_path = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_path, '../data/raw_data.csv')

    if not os.path.exists(data_path):
        print(f"Error: File not found at {data_path}")
        return
    
    df = pd.read_csv(data_path, sep=';')

    df['passed'] = df['G3'].apply(lambda x: 1 if x >= 10 else 0)
    X = df.drop(['G1', 'G2', 'G3', 'passed'], axis=1)
    y = df['passed']

    le = LabelEncoder()
    for col in X.select_dtypes(include=['object']).columns:
        X[col] = le.fit_transform(X[col])

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale Data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save
    save_path = os.path.join(base_path, '../data/processed_data.npz')
    np.savez(save_path, X_train=X_train_scaled, X_test=X_test_scaled, y_train=y_train, y_test=y_test)
    print(f"✅ Success! Processed data saved to {save_path}")

if __name__ == "__main__":
    load_and_clean_data()
    