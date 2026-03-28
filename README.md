# heart-disease-prediction
# heart_disease_prediction.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Sample dataset (you can replace with real dataset)
data = {
    'age': [52, 53, 70, 61, 62, 58],
    'sex': [1, 1, 1, 1, 0, 0],
    'cp': [0, 0, 0, 0, 0, 0],
    'trestbps': [125, 140, 145, 148, 130, 120],
    'chol': [212, 203, 174, 203, 204, 236],
    'fbs': [0, 1, 0, 0, 0, 0],
    'target': [0, 0, 1, 1, 1, 0]   # 1 = disease, 0 = no disease
}

df = pd.DataFrame(data)

# Split data
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

# Test with new data
# Example: age, sex, cp, trestbps, chol, fbs
new_data = [[60, 1, 0, 130, 250, 0]]
prediction = model.predict(new_data)

if prediction[0] == 1:
    print("⚠️ High chance of Heart Disease")
else:
    print("✅ Low chance of Heart Disease")
