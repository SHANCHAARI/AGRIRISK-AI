"""
Train ML models on a synthetic agricultural dataset.

Usage (from backend directory):
    python -m app.ml.train_models

This script:
- Generates a small but realistic synthetic dataset
- Trains the main AgriRisk models (yield, income, default)
- Trains an additional tiny RandomForest model saved to app/ml/model.pkl
  which is used by the generic /predict endpoint.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
import joblib

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor
    HAS_XGBOOST = False
    print("[WARN] xgboost not found, using GradientBoostingRegressor as fallback")

MODELS_DIR = Path(__file__).parent / "models"
DATASET_PATH = Path(__file__).parent / "dataset.csv"
SIMPLE_MODEL_PATH = Path(__file__).parent / "model.pkl"

np.random.seed(42)


def generate_dataset(n=500):
    """Generate synthetic but realistic Indian agricultural dataset."""
    crops = ["rice", "wheat", "cotton", "sugarcane", "maize", "soybean", "groundnut", "mustard"]
    irrigations = ["rainfed", "borewell", "canal", "drip", "sprinkler"]
    states = ["Punjab", "Haryana", "Maharashtra", "Karnataka", "Andhra Pradesh",
              "Tamil Nadu", "Uttar Pradesh", "Madhya Pradesh", "Rajasthan", "Gujarat"]

    crop_base_yields = {
        "rice": 25, "wheat": 22, "cotton": 5, "sugarcane": 350,
        "maize": 30, "soybean": 10, "groundnut": 12, "mustard": 8,
    }
    crop_prices = {
        "rice": 2040, "wheat": 2275, "cotton": 6620, "sugarcane": 315,
        "maize": 2090, "soybean": 4600, "groundnut": 5850, "mustard": 5650,
    }
    irr_factors = {"rainfed": 0.85, "borewell": 1.10, "canal": 1.15, "drip": 1.20, "sprinkler": 1.12}

    records = []
    for _ in range(n):
        crop = np.random.choice(crops)
        irrigation = np.random.choice(irrigations)
        state = np.random.choice(states)
        land_size = round(np.random.uniform(0.5, 15), 1)

        base_yield = crop_base_yields[crop]
        rainfall_dev = np.random.normal(0, 20)  # % deviation
        temp_anomaly = np.random.normal(0, 3)   # °C anomaly

        irr_mult = irr_factors[irrigation]
        rain_factor = 1.0 + (rainfall_dev / 100) * 0.5
        rain_factor = max(0.4, min(1.5, rain_factor))
        temp_factor = 1.0 - abs(temp_anomaly) * 0.02
        temp_factor = max(0.7, min(1.1, temp_factor))

        noise = np.random.normal(1.0, 0.08)
        actual_yield = base_yield * rain_factor * irr_mult * temp_factor * noise
        actual_yield = max(0.5, actual_yield)

        price = crop_prices[crop] * np.random.uniform(0.85, 1.15)
        income = actual_yield * land_size * price
        cost = income * np.random.uniform(0.28, 0.45)
        net_income = income - cost

        prev_loan = np.random.choice([0, 20000, 50000, 100000, 200000, 500000])
        repayment = np.random.choice([1.0, 0.9, 0.5, 0.0, 0.7], p=[0.4, 0.15, 0.15, 0.1, 0.2])

        # Default: 1 if defaulted on loan
        risk_score = abs(rainfall_dev) * 0.5 + abs(temp_anomaly) * 3
        default_prob = 0.05 + (risk_score / 100) * 0.3 + (1 - repayment) * 0.3
        default_prob = min(0.95, max(0.01, default_prob + np.random.normal(0, 0.05)))
        defaulted = 1 if default_prob > 0.5 else 0

        crop_risk = {"rice": 0.15, "wheat": 0.12, "cotton": 0.30, "sugarcane": 0.10,
                     "maize": 0.18, "soybean": 0.22, "groundnut": 0.25, "mustard": 0.20}[crop]

        records.append({
            "crop": crop, "irrigation": irrigation, "state": state,
            "land_size": land_size,
            "avg_past_yield": round(base_yield * np.random.uniform(0.85, 1.15), 2),
            "rainfall_deviation": round(rainfall_dev, 2),
            "temperature_anomaly": round(temp_anomaly, 2),
            "irrigation_multiplier": irr_mult,
            "crop_risk": crop_risk,
            "num_past_seasons": np.random.randint(1, 8),
            "actual_yield": round(actual_yield, 2),
            "market_price": round(price, 2),
            "net_income": round(net_income, 2),
            "previous_loan": prev_loan,
            "repayment_score": repayment,
            "weather_risk": round(risk_score, 2),
            "health_score": round(max(0, min(100, 80 - risk_score * 0.3 + repayment * 20)), 2),
            "defaulted": defaulted,
        })

    df = pd.DataFrame(records)
    df.to_csv(DATASET_PATH, index=False)
    print(f"[DATA] Generated {len(df)} records → {DATASET_PATH}")
    return df


def train_yield_model(df):
    """Train Random Forest for yield prediction."""
    features = ["avg_past_yield", "rainfall_deviation", "temperature_anomaly",
                "irrigation_multiplier", "crop_risk", "num_past_seasons"]
    X = df[features].values
    y = df["actual_yield"].values

    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X, y)

    score = model.score(X, y)
    path = MODELS_DIR / "yield_rf.joblib"
    joblib.dump(model, path)
    print(f"[MODEL] Yield RF saved → {path} (R²={score:.4f})")
    return model


def train_income_model(df):
    """Train XGBoost (or GBR fallback) for income prediction."""
    features = ["actual_yield", "land_size", "market_price", "irrigation_multiplier", "crop_risk"]
    X = df[features].values
    y = df["net_income"].values

    if HAS_XGBOOST:
        model = XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    else:
        model = GradientBoostingRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)

    model.fit(X, y)
    score = model.score(X, y)
    path = MODELS_DIR / "income_xgb.joblib"
    joblib.dump(model, path)
    print(f"[MODEL] Income {'XGB' if HAS_XGBOOST else 'GBR'} saved → {path} (R²={score:.4f})")
    return model


def train_default_model(df):
    """Train Logistic Regression for loan default probability."""
    features = ["net_income", "health_score", "weather_risk", "previous_loan", "repayment_score"]
    X = df[features].values
    y = df["defaulted"].values

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X, y)

    score = model.score(X, y)
    path = MODELS_DIR / "default_logreg.joblib"
    joblib.dump(model, path)
    print(f"[MODEL] Default LogReg saved → {path} (Accuracy={score:.4f})")
    return model


def train_simple_model(df):
    """
    Train a very small RandomForestRegressor on a few numeric features and
    save it as app/ml/model.pkl.

    This model is intentionally simple and fast to load, making it ideal
    for the generic /predict endpoint and Railway free tier.
    """
    # Use a compact set of features that are always present
    features = ["avg_past_yield", "rainfall_deviation", "temperature_anomaly"]
    X = df[features].values
    y = df["actual_yield"].values

    model = RandomForestRegressor(
        n_estimators=50,
        max_depth=6,
        random_state=42,
    )
    model.fit(X, y)

    SIMPLE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, SIMPLE_MODEL_PATH)
    score = model.score(X, y)
    print(f"[MODEL] Simple RF saved → {SIMPLE_MODEL_PATH} (R²={score:.4f})")
    return model


if __name__ == "__main__":
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 50)
    print("AgriRisk AI - Model Training Pipeline")
    print("=" * 50)

    df = generate_dataset(500)
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}\n")

    train_yield_model(df)
    train_income_model(df)
    train_default_model(df)
    train_simple_model(df)

    print("\n✅ All models (including simple model.pkl) trained and saved successfully!")
