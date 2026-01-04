import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def train_model():
    base_path = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_path, '../data/processed_data.npz')
    
    if not os.path.exists(data_path):
        print("Error: Processed data not found. Run preprocess.py first.")
        return
    
    data = np.load(data_path)
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']

    print("🤖 Training Random Forest Model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n🏆 Model Accuracy: {acc:.2%}")
    print("\nDetailed Report:")
    print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    train_model()