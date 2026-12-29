import json
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "house_prices.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "house_price_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")


def load_and_clean_data(filepath):
    df = pd.read_csv(filepath)

    print("Dataset Shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nDataset Info:")
    print(df.info())
    print("\nSummary Statistics:")
    print(df.describe())

    missing_count = df.isnull().sum()
    print("\nMissing values per column:")
    print(missing_count)

    duplicate_count = df.duplicated().sum()
    print("\nDuplicate rows:", duplicate_count)

    if duplicate_count > 0:
        df = df.drop_duplicates()

    if missing_count.sum() > 0:
        df = df.dropna()

    return df


def train_and_evaluate():
    df = load_and_clean_data(DATA_PATH)

    # Drop 'Price per sq ft (INR)' to avoid data leakage since it is derived from the target
    feature_cols = ["Area (sq ft)", "Bedrooms", "Age (years)", "Location"]
    target_col = "Price (INR)"

    X = df[feature_cols]
    y = df[target_col]

    numeric_features = ["Area (sq ft)", "Bedrooms", "Age (years)"]
    categorical_features = ["Location"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    # Using test_size=0.4 so the test set has 2 samples (required for R-squared calculation)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n--- Model Evaluation ---")
    print(f"Mean Absolute Error (MAE): {mae:,.2f} INR")
    print(f"R-squared Score: {r2:.4f}")

    # Sample prediction: 1500 sq ft, 3 bedrooms, 4 years old, Kolkata
    sample_house = pd.DataFrame(
        [
            {
                "Area (sq ft)": 1500,
                "Bedrooms": 3,
                "Age (years)": 4,
                "Location": "Kolkata",
            }
        ]
    )
    predicted_price = model.predict(sample_house)[0]
    print("\n--- Sample Prediction ---")
    print(
        f"Predicted price for 1500 sq ft, 3 bedrooms, 4 years old in Kolkata: "
        f"INR {predicted_price:,.2f}"
    )

    joblib.dump(model, MODEL_PATH)

    metrics = {
        "mae": round(float(mae), 2),
        "r2_score": round(float(r2), 4),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "locations": sorted(df["Location"].unique().tolist()),
        "sample_prediction": {
            "area": 1500,
            "bedrooms": 3,
            "age": 4,
            "location": "Kolkata",
            "predicted_price": round(float(predicted_price), 2),
        },
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    train_and_evaluate()
