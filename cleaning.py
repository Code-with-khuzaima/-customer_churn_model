"""Load the original Telco data and perform the cleaning stage."""
import pandas as pd

DATA_FILE = "Telco-Customer-Churn.csv"

# Read the source file and normalize the numeric charges column.
df = pd.read_csv(DATA_FILE)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].mean())
df["TotalCharges"] = df["TotalCharges"].astype(float)

print(df.info())
print("Missing values:\n", df.isnull().sum())
df.to_csv("cleaned_churn.csv", index=False)
print("Saved cleaned_churn.csv")
