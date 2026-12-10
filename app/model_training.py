

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


df = pd.read_csv("../data/farmer_data.csv")


X = df.drop(columns=['Loan_Approved'])
y = df['Loan_Approved']
sensitive_feature = df['Gender']  


X_train, X_test, y_train, y_test, sf_train, sf_test = train_test_split(
    X, y, sensitive_feature, test_size=0.2, random_state=42
)


base_model = RandomForestClassifier(n_estimators=100, random_state=42)
base_model.fit(X_train, y_train)

print("Base Model trained successfully")
