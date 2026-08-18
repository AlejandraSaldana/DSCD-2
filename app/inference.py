from pathlib import Path

import joblib
import pandas as pd

from app.schemas import CustomerFeatures

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "bank_marketing_pipeline.joblib"

pipeline = joblib.load(MODEL_PATH)

def predict(features: CustomerFeatures) -> dict:
    input_df = pd.DataFrame([features.model_dump()])

    prediction = pipeline.predict(input_df)[0]          # 0 o 1
    probabilities = pipeline.predict_proba(input_df)[0]  # [prob_no, prob_yes]
    probability_yes = probabilities[1]

    return {
        "prediction": "yes" if prediction == 1 else "no",
        "probability": round(float(probability_yes), 4),
        "classification": "Potencialmente interesado" if prediction == 1 else "Baja propensión",
    }