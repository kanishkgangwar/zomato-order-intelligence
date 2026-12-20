import json
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator, ConfigDict

from src.serving import load_artifacts, feature_names, RAW_FEATURES, eta_quality, columns_used
from mlops.monitoring import record, metrics

REFUSAL = "I don't have information about that. Please contact support."


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    restaurant_id: int = Field(ge=1)
    order_ts: str
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(gt=0)
    prep_time_min: float = Field(ge=0)
    rider_load: float = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]

    @field_validator("order_ts")
    @classmethod
    def parse_time(cls, value):
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is not None:
            raise ValueError("Use a local timestamp without timezone")
        return dt.isoformat(sep=" ")


class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=1000)


@asynccontextmanager
async def lifespan(app):
    app.state.models, app.state.versions, app.state.threshold = load_artifacts()
    app.state.eta_quality = eta_quality()
    # Reuse Part D's recorded backend unless explicitly overridden.
    path = Path("app/partD_config.json")
    if path.exists():
        config = json.loads(path.read_text(encoding="utf-8"))
        for name, setting in [("STUB", config["stub"]), ("TFIDF", config["embedding"] == "TF-IDF"),
                              ("SKIP_RERANK", config["skip"])]:
            os.environ.setdefault("PARTD_" + name, str(int(setting)))
    yield


app = FastAPI(title="Zomato order intelligence", lifespan=lifespan)


@app.middleware("http")
async def log_predictions(request: Request, call_next):
    endpoint = request.url.path
    if request.method != "POST" or endpoint not in ("/predict/eta", "/predict/cancel-risk"):
        return await call_next(request)
    start = perf_counter()
    name = "eta" if endpoint.endswith("/eta") else "cancel"
    request.state.event = dict(prediction=None, confidence=None)
    error = True
    try:
        response = await call_next(request)
        error = response.status_code >= 400
        return response
    finally:
        event = request.state.event
        record(endpoint, request.app.state.versions[name],
               event["prediction"], event["confidence"], (perf_counter()-start)*1000,
               flag=event.get("flag"), error=error)


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    # Avoid echoing user input on validation errors.
    return JSONResponse(status_code=422, content={"detail": "Invalid request fields"})


@app.get("/")
def welcome():
    return {"message": "Welcome to Zomato Order Intelligence"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    state = request.app.state
    return {"models": {
        name: dict(name=type(pipeline.steps[-1][1]).__name__,
                   version=state.versions[name], raw_features=RAW_FEATURES,
                   engineered_features=columns_used(pipeline),
                   encoded_features=feature_names(pipeline))
        for name, pipeline in state.models.items()},
        "cancel_threshold": state.threshold,
        "confidence": {"eta": "Global clipped test R2 quality proxy, not per-order confidence",
                       "cancel": "Score of flagged/unflagged class; may not be calibrated"}}


@app.get("/metrics")
def get_metrics():
    return metrics()


@app.post("/predict/eta")
def predict_eta(order: OrderRequest, request: Request):
    state = request.app.state
    raw = pd.DataFrame([order.model_dump()])
    prediction = float(state.models["eta"].predict(raw)[0])
    if not math.isfinite(prediction) or prediction <= 0:
        raise HTTPException(503, "Invalid model prediction")
    request.state.event = dict(prediction=prediction, confidence=state.eta_quality)
    return dict(eta_minutes=prediction, model_version=state.versions["eta"])


@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderRequest, request: Request):
    state = request.app.state
    raw = pd.DataFrame([order.model_dump()])
    p = float(state.models["cancel"].predict_proba(raw)[0, 1])
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise HTTPException(503, "Invalid model probability")
    flag = int(p >= state.threshold)
    request.state.event = dict(prediction=p, confidence=p if flag else 1-p, flag=flag)
    return dict(cancel_probability=p, flag=flag, threshold=state.threshold,
                model_version=state.versions["cancel"])


@app.post("/support/ask")
def support(body: SupportRequest):
    if not Path("chroma_store").is_dir():
        return dict(answer=REFUSAL, refused=True, sources=[],
                    guardrails={"service": "index unavailable", "input": "skipped",
                                "threshold": "skipped", "output": "clear"})
    from app.rag import answer
    return answer(body.question)