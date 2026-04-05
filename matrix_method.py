import numpy as np
import pandas as pd

# 🔹 Step 1: Load historical data
data = pd.read_csv("data.csv")

# 🔹 Step 2: Separate X (features) and y (target)
X = data[[
    "Age",
    "Income_LPA",
    "Loan_Amount_LPA",
    "Credit_Score",
    "Loan_Tenure_Months",
    "Existing_Loans_Count"
]].values

y = data["Repayment_Probability"].values

# 🔹 Step 3: Add intercept column (column of 1s)
ones = np.ones((X.shape[0], 1))
X_b = np.hstack([ones, X])

# 🔹 Step 4: Apply matrix formula
# β = (XᵀX)^(-1) Xᵀy
beta = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y

# 🔹 Step 5: Print coefficients
print("\nMatrix Coefficients (beta):")
print(beta)

print("\nIntercept (a):", beta[0])
print("Feature Coefficients:", beta[1:])

# 🔹 Step 6: Load new data for prediction
new_data = pd.read_csv("new_data.csv")

X_new = new_data[[
    "Age",
    "Income_LPA",
    "Loan_Amount_LPA",
    "Credit_Score",
    "Loan_Tenure_Months",
    "Existing_Loans_Count"
]].values

# 🔹 Step 7: Add intercept column to new data
ones_new = np.ones((X_new.shape[0], 1))
X_new_b = np.hstack([ones_new, X_new])

# 🔹 Step 8: Predict using matrix multiplication
predictions = X_new_b @ beta

# 🔹 Step 9: Print predictions
print("\nMatrix Predictions:")
print(predictions)

# 🔹 Step 10: Attach predictions to dataframe (for clarity)
new_data["Predicted_Repayment_Probability"] = predictions

print("\nFinal Output:")
print(new_data)