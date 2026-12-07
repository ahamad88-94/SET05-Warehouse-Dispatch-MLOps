from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List

MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "best_model.joblib"
app = FastAPI(title="Warehouse Dispatch Risk API", version="1.0")

class DispatchInput(BaseModel):
    open_orders: int = Field(ge=0, le=500)
    items_per_order: int = Field(ge=1, le=18)
    robot_availability: float = Field(ge=0, le=100)
    picker_availability: float = Field(ge=0, le=100)
    packing_queue: int = Field(ge=0, le=180)
    minutes_to_cutoff: float = Field(ge=0, le=240)
    aisle_congestion: float = Field(ge=0, le=100)
    priority_batch: int = Field(ge=0, le=1)

def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError("Model not found. Run: python src/generate_data.py && python src/train.py")
    return joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "ok", "model_exists": MODEL_PATH.exists()}

@app.post("/predict")
def predict(payload: DispatchInput):
    if payload.open_orders < 0:
        raise HTTPException(status_code=422, detail="open_orders must be non-negative")
    if not 40 <= payload.robot_availability <= 100:
        raise HTTPException(status_code=422, detail="robot_availability must be between 40 and 100")
    model = load_model()
    x = pd.DataFrame([payload.model_dump()])
    pred = int(model.predict(x)[0])
    return {"prediction": pred,
            "dispatch_status": "Dispatch at Risk" if pred == 1 else "Dispatch on Track"}
