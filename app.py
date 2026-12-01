from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
model = load_model(str(MODEL_PATH))

app = FastAPI(
    title="Heart Disease Prediction API",
    description="A learning demo that predicts from the heart.csv features.",
)


class PredictionInput(BaseModel):
    Age: int
    Sex: str
    ChestPainType: str
    RestingBP: int
    Cholesterol: int
    FastingBS: int
    RestingECG: str
    MaxHR: int
    ExerciseAngina: str
    Oldpeak: float
    ST_Slope: str


@app.get("/")
def home():
    return {"message": "Heart Disease Prediction API. Open /docs to try it."}


@app.post("/predict")
def predict_endpoint(patient: PredictionInput):
    try:
        return predict(model, patient.model_dump())
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the API terminal for details.",
        ) from exc
