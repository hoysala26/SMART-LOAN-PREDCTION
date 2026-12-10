
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
import joblib

df = pd.read_csv("data/farmer_data.csv")
X = df.drop(columns=['Loan_Approved'])
y = df['Loan_Approved']

categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

sensitive_feature = df['Gender']  

X_train, X_test, y_train, y_test, sf_train, sf_test = train_test_split(
    X, y, sensitive_feature, test_size=0.2, random_state=42
)

base_model = RandomForestClassifier(n_estimators=100, random_state=42)
base_model.fit(X_train, y_train)

fair_model = ExponentiatedGradient(
    estimator=RandomForestClassifier(n_estimators=100, random_state=42),
    constraints=DemographicParity()
)
fair_model.fit(X_train, y_train, sensitive_features=sf_train)

import os
os.makedirs("models", exist_ok=True)
joblib.dump(base_model, "models/base_model.pkl")
joblib.dump(fair_model, "models/fair_model.pkl")

print("✅ Models trained and saved in 'models/' folder!")
