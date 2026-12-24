"""FastAPI service that scores loan applications with the trained pipeline."""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "lightgbm_pipeline.joblib"))
FEATURES = [
    "person_age", "person_income", "person_emp_length", "loan_amnt",
    "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
    "person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file",
]

state = {"model": None, "meta": {}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        state["model"] = joblib.load(MODEL_PATH)
        meta_path = MODEL_PATH.with_name(MODEL_PATH.stem + ".metadata.json")
        if meta_path.exists():
            state["meta"] = json.loads(meta_path.read_text())
    yield
    state["model"] = None


app = FastAPI(
    title="Credit Risk API",
    description="Scores a loan application with a tuned LightGBM pipeline. "
                "The score is a model score, not a calibrated probability of default.",
    version="1.0.0",
    lifespan=lifespan,
)


class Loan(BaseModel):
    person_age: int = Field(..., ge=18, le=100, examples=[28])
    person_income: float = Field(..., gt=0, examples=[55000])
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"] = "RENT"
    person_emp_length: float | None = Field(None, ge=0, le=60, description="Years employed")
    loan_intent: Literal[
        "PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"
    ] = "PERSONAL"
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"] = "C"
    loan_amnt: float = Field(..., gt=0, examples=[10000])
    loan_int_rate: float | None = Field(None, ge=0, le=40, description="Interest rate in %")
    loan_percent_income: float | None = Field(
        None, ge=0, description="Loan amount / income. Computed from the two fields if omitted."
    )
    cb_person_default_on_file: Literal["Y", "N"] = "N"
    cb_person_cred_hist_length: int = Field(..., ge=0, le=60, examples=[5])

    @model_validator(mode="after")
    def fill_percent_income(self):
        if self.loan_percent_income is None:
            self.loan_percent_income = round(self.loan_amnt / self.person_income, 4)
        return self


class Prediction(BaseModel):
    risk_score: float = Field(..., description="Model score between 0 and 1. Higher means riskier.")
    predicted_default: bool
    threshold: float


def _model():
    if state["model"] is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded. Expected a file at {MODEL_PATH}.")
    return state["model"]


def _threshold() -> float:
    return float(os.environ.get("RISK_THRESHOLD", state["meta"].get("threshold", 0.5)))


def _score(loans: list[Loan]) -> list[Prediction]:
    frame = pd.DataFrame([loan.model_dump() for loan in loans])[FEATURES]
    scores = _model().predict_proba(frame)[:, 1]
    cut = _threshold()
    return [Prediction(risk_score=round(float(s), 4), predicted_default=bool(s >= cut), threshold=cut)
            for s in scores]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["model"] is not None}


@app.get("/model-info")
def model_info():
    _model()
    return {"model_path": MODEL_PATH.name, "threshold": _threshold(), **state["meta"]}


@app.post("/predict", response_model=Prediction)
def predict(loan: Loan):
    return _score([loan])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(loans: list[Loan]):
    if not 0 < len(loans) <= 1000:
        raise HTTPException(status_code=422, detail="Send between 1 and 1000 loans per request.")
    return _score(loans)
