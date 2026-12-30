import pandas as pd

# Load original dataset
df = pd.read_csv("Telco-Customer-Churn.csv")

# Create sample customer data without target column
new_customers = df.drop(columns=["Churn"]).head(5)

# Save sample input file
new_customers.to_csv("new_customers.csv", index=False)

print("new_customers.csv created successfully!")
print(new_customers.head())