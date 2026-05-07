
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os
import json

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_classes=3):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return torch.softmax(self.fc3(x), dim=1)

def get_metrics():
    X_test = pd.read_csv('artifacts/X_test.csv')
    y_test = pd.read_csv('artifacts/y_test.csv').values.ravel()
    feature_names = json.load(open('artifacts/feature_names.json'))

    model_paths = {
        'Logistic Regression': 'models/logistic_regression.pkl',
        'Random Forest': 'models/random_forest.pkl',
        'XGBoost': 'models/xgboost.pkl',
        'MLP (PyTorch)': 'models/mlp.pth'
    }

    results = []
    
    for name, path in model_paths.items():
        if not os.path.exists(path):
            continue
            
        if name == 'MLP (PyTorch)':
            model = MLP(len(feature_names))
            model.load_state_dict(torch.load(path, map_location='cpu'))
            model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_test.values)
                out = model(X_tensor)
                y_pred = torch.argmax(out, dim=1).numpy()
        else:
            model = joblib.load(path)
            y_pred = model.predict(X_test)
            
        results.append({
            'Model': name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, average='macro'),
            'Recall': recall_score(y_test, y_pred, average='macro'),
            'F1-Score': f1_score(y_test, y_pred, average='macro')
        })

    return pd.DataFrame(results)

if __name__ == "__main__":
    df = get_metrics()
    print(df.to_markdown(index=False))
