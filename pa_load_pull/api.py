"""FastAPI design exploration for a trained PA surrogate."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from .search import recommendation
from .surrogate import Surrogate
from .sweep import INPUTS, TARGETS, impedance, in_domain

DEFAULT_MODEL = Path(__file__).parent / "results" / "behavioral_surrogate.pt"


class Conditions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    frequency_ghz: FiniteFloat
    input_power_dbm: FiniteFloat
    supply_v: FiniteFloat


class OperatingPoint(Conditions):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "frequency_ghz": 2.45,
                "input_power_dbm": 4,
                "supply_v": 4,
                "gamma_real": 0.24,
                "gamma_imag": -0.15,
            }
        },
    )
    gamma_real: FiniteFloat
    gamma_imag: FiniteFloat


class SearchRequest(Conditions):
    count: Annotated[int, Field(ge=1, le=32)] = 8
    objective: Literal["gain_db", "pae_pct", "output_power_dbm"] = "pae_pct"
    beta: Annotated[FiniteFloat, Field(ge=0, le=10)] = 1.5
    min_output_power_dbm: FiniteFloat | None = None
    min_gain_db: FiniteFloat | None = None


def create_app(model_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        artifact = model_path or Path(os.environ.get("PA_MODEL_PATH", str(DEFAULT_MODEL)))
        app.state.surrogate = Surrogate.read(artifact)
        yield

    app = FastAPI(
        title="PA Load-Pull Design Explorer",
        description="Predict gain, power-added efficiency, and RF output power for a passive load.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/", include_in_schema=False)
    def home():
        return RedirectResponse("/docs")

    @app.get("/v1/model")
    def model_info():
        return app.state.surrogate.metadata

    def predictions(requests: list[OperatingPoint]) -> list[dict]:
        surrogate: Surrogate = app.state.surrogate
        points = np.asarray([[getattr(item, name) for name in INPUTS] for item in requests])
        outliers = np.flatnonzero(~in_domain(points, surrogate.metadata["domain"]))
        if len(outliers):
            raise HTTPException(
                422,
                detail={
                    "message": "Operating point is outside the trained sweep domain",
                    "point_indices": outliers.tolist(),
                    "domain": surrogate.metadata["domain"],
                },
            )
        values, _, interval = surrogate.predict(points)
        gamma = points[:, 3] + 1j * points[:, 4]
        loads = impedance(gamma)
        return [
            {
                "load_r_ohm": load.real,
                "load_x_ohm": load.imag,
                "predicted": dict(zip(TARGETS, row.tolist(), strict=True)),
                "empirical_intervals": {
                    name: {"low": float(value - delta), "high": float(value + delta)}
                    for name, value, delta in zip(TARGETS, row, error, strict=True)
                },
                "interval_nominal_coverage": surrogate.metadata["training"][
                    "interval_nominal_coverage"
                ],
                "dataset_id": surrogate.metadata["dataset_id"],
                "model_backend": surrogate.metadata["provenance"]["backend"],
            }
            for load, row, error in zip(loads.tolist(), values, interval, strict=True)
        ]

    @app.post("/v1/predict")
    def predict(point: OperatingPoint):
        return predictions([point])[0]

    @app.post("/v1/predict-batch")
    def predict_batch(points: Annotated[list[OperatingPoint], Field(min_length=1, max_length=512)]):
        return predictions(points)

    @app.post("/v1/recommend")
    def recommend(request: SearchRequest):
        surrogate: Surrogate = app.state.surrogate
        try:
            candidates = recommendation(surrogate, **request.model_dump())
        except ValueError as error:
            raise HTTPException(422, detail=str(error)) from error
        return {
            "objective": request.objective,
            "dataset_id": surrogate.metadata["dataset_id"],
            "model_backend": surrogate.metadata["provenance"]["backend"],
            "candidates": candidates,
        }

    return app


app = create_app()
