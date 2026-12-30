import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier

# 1. Load dataset
df = pd.read_csv("Telco-Customer-Churn.csv")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# 2. Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"].map({"No": 0, "Yes": 1})

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Feature engineering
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

X_train = create_features(X_train)
X_test = create_features(X_test)

X_train.drop(columns=["customerID"], inplace=True)
X_test.drop(columns=["customerID"], inplace=True)

# 5. Identify columns
numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# 6. Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 7. Handle imbalance
negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

scale_pos_weight = negative / positive

# 8. Build final XGBoost pipeline
final_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    ))
])

# 9. Train model
final_model.fit(X_train, y_train)

print("XGBoost model trained successfully!")

# 10. Evaluate once on test data
probabilities = final_model.predict_proba(X_test)[:, 1]

predictions = (probabilities >= 0.5).astype(int)

roc_auc = roc_auc_score(y_test, probabilities)
f1 = f1_score(y_test, predictions)
cm = confusion_matrix(y_test, predictions)

print("\nFINAL TEST RESULTS")
print("------------------")
print("ROC-AUC:", round(roc_auc, 4))
print("F1 Score:", round(f1, 4))
print("Confusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 11. Save model
joblib.dump(final_model, "best_churn_model.pkl")

print("\nModel saved successfully!")