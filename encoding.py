"""Encode the cleaned data using the same mappings as the notebook."""
import json
import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("cleaned_churn.csv")
label_columns = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]
encoders = {}

# LabelEncoder preserves the notebook's binary encoding behavior.
for column in label_columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column])
    encoders[column] = {str(value): int(code) for code, value in enumerate(encoder.classes_)}

df.drop(columns="customerID", inplace=True)
dummy_columns = ["MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
df = pd.get_dummies(df, columns=dummy_columns, drop_first=True, dtype=int)
df = pd.get_dummies(df, columns=["InternetService"], drop_first=True, dtype=int)
df["Contract"] = df["Contract"].map({"Month-to-month": 0, "Two year": 2, "One year": 1})
df = pd.get_dummies(df, columns=["PaymentMethod"], drop_first=True, dtype=int)

df.to_csv("encoded_churn.csv", index=False)
with open("feature_columns.json", "w", encoding="utf-8") as file:
    json.dump(list(df.drop(columns="Churn").columns), file, indent=2)
print("Saved encoded_churn.csv and feature_columns.json")
