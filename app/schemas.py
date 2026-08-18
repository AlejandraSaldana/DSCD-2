from pydantic import BaseModel, Field
from typing import Literal


class CustomerFeatures(BaseModel):
    age: int = Field(ge=18, le=100, description="Edad del cliente")
    job: str
    marital: str
    education: str
    balance: int
    housing: Literal["yes", "no"]
    loan: Literal["yes", "no"]
    campaign: int = Field(ge=1, le=100, description="Número de contactos en la campaña")


class PredictionResponse(BaseModel):
    prediction: str          # "yes" o "no"
    probability: float       # probabilidad de "yes"
    classification: str     