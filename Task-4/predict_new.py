import pandas as pd
import numpy as np
import joblib

# Load saved model
model = joblib.load("best_churn_model.pkl")

# Load new customer data
new_data = pd.read_csv("new_customers.csv")

# Convert TotalCharges
new_data["TotalCharges"] = pd.to_numeric(
    new_data["TotalCharges"], errors="coerce"
)

# Feature engineering
def create_features(data):

    data = data.copy()

    data["TenureGroup"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["New", "Short", "Medium", "Long"]
    )

    data["SpendPerMonth"] = (
        data["TotalCharges"] /
        data["tenure"].replace(0, np.nan)
    )

    service_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    data["ServiceCount"] = (
        data[service_columns] == "Yes"
    ).sum(axis=1)

    data["HighMonthlyCharges"] = (
        data["MonthlyCharges"] > 70
    ).astype(int)

    return data

# Keep customer IDs
if "customerID" in new_data.columns:
    customer_ids = new_data["customerID"]
else:
    customer_ids = pd.Series(
        range(1, len(new_data) + 1),
        name="Customer_Row"
    )

# Prepare data
features = create_features(new_data)

features.drop(
    columns=["customerID"],
    inplace=True,
    errors="ignore"
)

# Predict probabilities
probabilities = model.predict_proba(features)[:, 1]

# Predict churn
predictions = (probabilities >= 0.5).astype(int)

# Create results
results = pd.DataFrame({
    "CustomerID": customer_ids,
    "Churn_Probability": probabilities,
    "Predicted_Churn": [
        "Yes" if value == 1 else "No"
        for value in predictions
    ]
})

# Save predictions
results.to_csv("predictions.csv", index=False)

print("\nCUSTOMER PREDICTIONS")
print(results)

print("\npredictions.csv saved successfully!")