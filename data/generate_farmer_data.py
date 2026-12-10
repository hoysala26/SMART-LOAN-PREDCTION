import pandas as pd
import numpy as np

np.random.seed(42)

n = 1000  # Number of farmers

# Create synthetic dataset
data = {
    "Age": np.random.randint(21, 65, n),
    "Gender": np.random.choice(["Male", "Female"], n),
    "Land_Size": np.round(np.random.uniform(0.5, 15, n), 2),
    "Crop_Type": np.random.choice(["Rice", "Wheat", "Maize", "Sugarcane", "Cotton"], n),
    "Annual_Income": np.random.randint(30000, 500000, n),
    "Credit_Score": np.random.randint(300, 900, n),
    "Previous_Loan": np.random.choice(["Yes", "No"], n),
    "Current_Debt": np.random.randint(0, 200000, n),
    "Region": np.random.choice(["North", "South", "East", "West", "Central"], n),
    "Subsidy_Access": np.random.choice(["Yes", "No"], n),
    "Dependents": np.random.randint(0, 6, n)
}

df = pd.DataFrame(data)

# Create target variable (Loan Approval)
df["Loan_Approved"] = (
    (df["Annual_Income"] > 100000)
    & (df["Credit_Score"] > 600)
    & (df["Current_Debt"] < 100000)
    & (df["Land_Size"] > 1)
).astype(int)

# Save dataset
df.to_csv("data/farmer_data.csv", index=False)
print("✅ farmer_data.csv generated successfully!")
