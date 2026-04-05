import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# 🔹 Step 1: Load historical data
data = pd.read_csv("data.csv")

# 🔹 Step 2: Separate features (X) and target (y)
X = data[[
    "Age",
    "Income_LPA",
    "Loan_Amount_LPA",
    "Credit_Score",
    "Loan_Tenure_Months",
    "Existing_Loans_Count"
]]

y = data["Repayment_Probability"]

# 🔹 Step 3: Create and train model
model = LinearRegression()
model.fit(X, y)

# 🔹 Step 4: Print coefficients
print("\nSklearn Intercept (a):", model.intercept_)
print("Sklearn Feature Coefficients:", model.coef_)

# 🔹 Step 5: Load new data
new_data = pd.read_csv("new_data.csv")

# 🔹 Step 6: Predict
predictions = model.predict(new_data)

# 🔹 Step 7: Print predictions
print("\nSklearn Predictions:")
print(predictions)

# 🔹 Step 8: Attach predictions to dataframe
new_data["Predicted_Repayment_Probability"] = predictions

# 🔹 Step 9: Final output
print("\nFinal Output:")
print(new_data)

# 🔹 Step 10: (Optional) Save model
joblib.dump(model, "sklearn_model.pkl")
