import json
import os
import joblib
import pandas as pd
from flask import Flask, render_template, request

from model.train_model import train_and_evaluate

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "house_price_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")


def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(METRICS_PATH):
        train_and_evaluate()
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics


@app.route("/", methods=["GET", "POST"])
def index():
    model, metrics = load_artifacts()
    prediction = None
    form_data = {
        "area": 1500,
        "bedrooms": 3,
        "age": 4,
        "location": metrics["locations"][0] if metrics.get("locations") else "Kolkata",
    }
    error = None

    if request.method == "POST":
        try:
            area = float(request.form.get("area", 1500))
            bedrooms = int(request.form.get("bedrooms", 3))
            age = float(request.form.get("age", 4))
            location = request.form.get("location", "Kolkata").strip()

            form_data = {
                "area": int(area) if area.is_integer() else area,
                "bedrooms": bedrooms,
                "age": int(age) if age.is_integer() else age,
                "location": location,
            }

            if area <= 0 or bedrooms <= 0 or age < 0:
                error = "Please enter valid positive values for area, bedrooms, and non-negative age."
            else:
                input_df = pd.DataFrame(
                    [
                        {
                            "Area (sq ft)": area,
                            "Bedrooms": bedrooms,
                            "Age (years)": age,
                            "Location": location,
                        }
                    ]
                )
                predicted_value = float(model.predict(input_df)[0])
                prediction = max(0.0, predicted_value)
        except (ValueError, TypeError):
            error = "Invalid input. Please enter numeric values for area, bedrooms, and age."

    return render_template(
        "index.html",
        locations=metrics.get("locations", ["Delhi", "Kolkata", "Mumbai"]),
        metrics=metrics,
        prediction=prediction,
        form_data=form_data,
        error=error,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
