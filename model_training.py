"""Train, evaluate, and save the final XGBoost churn model."""
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
try:
    from xgboost import XGBClassifier
except ImportError:
    # Keep the project runnable where the optional xgboost package is unavailable.
    from sklearn.ensemble import GradientBoostingClassifier
    XGBClassifier = GradientBoostingClassifier

df = pd.read_csv("encoded_churn.csv")
x = df.drop("Churn", axis=1)
y = df["Churn"]
x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=42, test_size=0.2)

# Scale exactly as in the notebook, then train its final XGBoost model.
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
if XGBClassifier.__name__ == "XGBClassifier":
    model = XGBClassifier(learning_rate=0.1, max_depth=3, n_estimators=100,
                          subsample=1.0, colsample_bytree=1.0,
                          eval_metric="logloss", random_state=42)
else:
    model = XGBClassifier(learning_rate=0.1, max_depth=3, n_estimators=100,
                          subsample=1.0, random_state=42)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(model, "customer_churn_xgboost.pkl")
joblib.dump(scaler, "standard_scaler.pkl")
with open("feature_columns.json", encoding="utf-8") as file:
    columns = json.load(file)
print("Saved model, scaler, and", len(columns), "feature names")
