"""
Simple prediction helper used by the top-level /predict endpoint.

This module is intentionally minimal:
- Loads a single small model from app/ml/model.pkl
- Exposes a typed request schema and a pure prediction function
"""

from pathlib import Path
from typing import List

import joblib
import numpy as np
from pydantic import BaseModel


MODEL_PATH = Path(__file__).parent / "model.pkl"
_MODEL = None


class SimplePredictRequest(BaseModel):
  """
  Generic numeric feature vector for the dummy model.

  In this project we train the model on 3 features derived from the synthetic
  agricultural dataset, but the API keeps it generic:
  - features[0]: average past yield proxy
  - features[1]: rainfall deviation %
  - features[2]: temperature anomaly
  """

  features: List[float]


def load_model():
  """
  Load the model from disk once and cache it in memory.

  Raises FileNotFoundError if the model has not been trained yet.
  """
  global _MODEL
  if _MODEL is not None:
    return _MODEL

  if not MODEL_PATH.exists():
    raise FileNotFoundError(
      f"Model file not found at {MODEL_PATH}. "
      "Run `python -m app.ml.train_models` before starting the API."
    )

  _MODEL = joblib.load(MODEL_PATH)
  return _MODEL


def run_prediction(features: List[float]) -> float:
  """
  Run a single prediction given a list of numeric features.
  """
  model = load_model()
  X = np.array(features, dtype=float).reshape(1, -1)
  y_pred = model.predict(X)[0]
  return float(y_pred)

