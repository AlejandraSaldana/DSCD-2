from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.inference import predict
from app.schemas import CustomerFeatures, PredictionResponse

app = FastAPI(title="Bank Marketing Predictor API")

# Permite que el frontend pueda llamar a esta API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "ok", "message": "Bank Marketing Predictor API"}


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(features: CustomerFeatures):
    result = predict(features)
    return result