# -*- coding: utf-8 -*-
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/bank-full.csv"
MODEL_PATH = "models/bank_marketing_pipeline.joblib"

NUMERIC_FEATURES = ["age", "balance", "campaign"]
CATEGORICAL_FEATURES = ["job", "marital", "education", "housing", "loan"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "y"

def load_data():
    df = pd.read_csv(DATA_PATH, sep=";", quotechar='"')
    return df

df = load_data()

X = df[FEATURES]                        # las variables predictoras
y = (df[TARGET] == "yes").astype(int)   # convierte "yes"/"no" a 1/0

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ]
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced",
    )),
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print()
print(classification_report(y_test, y_pred, target_names=["no", "yes"]))

joblib.dump(pipeline, "models/bank_marketing_pipeline.joblib")
