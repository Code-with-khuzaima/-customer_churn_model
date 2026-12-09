"""Small web interface for the trained customer-churn model."""
from pathlib import Path
import json
import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
model = joblib.load(BASE_DIR / "customer_churn_xgboost.pkl")
scaler = joblib.load(BASE_DIR / "standard_scaler.pkl")
with open(BASE_DIR / "feature_columns.json", encoding="utf-8") as file:
    feature_columns = json.load(file)

@app.route("/", methods=["GET", "POST"])
def predict():
    result = None
    if request.method == "POST":
        try:
            values = {column: float(request.form.get(column, 0)) for column in feature_columns}
            features = pd.DataFrame([values], columns=feature_columns)
            prediction = int(model.predict(scaler.transform(features))[0])
            result = "Likely to churn" if prediction == 1 else "Not likely to churn"
        except ValueError:
            result = "Please enter a valid number in every field."
    return render_template("index.html", columns=feature_columns, result=result)

if __name__ == "__main__":
    app.run(debug=True)
