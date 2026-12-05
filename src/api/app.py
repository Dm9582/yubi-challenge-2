"""FastAPI service exposing the calibrated valuation engine.

The service loads the persisted artifact once at startup and then serves
requests from a read-only model.  Inference is serialized with a lock because
the feature builder keeps small point-in-time caches; that keeps repeated calls
deterministic under concurrent HTTP traffic without sacrificing correctness.
"""

from __future__ import annotations

import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from ..config import REPO_ROOT, AppConfig, json_safe
from ..data.loader import load_market
from ..model.engine import PricingEngine
from ..model.ensemble import load_bundle
from ..schemas import (
    BatchPriceRequest,
    DataValidationError,
    ErrorResponse,
    HealthResponse,
    PriceRequest,
    PriceResponse,
)
from .console import API_CONSOLE_HTML


class ServiceState:
    """Mutable container for the process-wide model and its configuration."""

    def __init__(self) -> None:
        self.config: AppConfig | None = None
        self.engine: PricingEngine | None = None
        self.load_error: str | None = None
        self.lock = threading.Lock()


def create_app(config_source: AppConfig | str | Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state = ServiceState()
        try:
            if isinstance(config_source, AppConfig):
                config = config_source
            else:
                path = Path(
                    config_source
                    or os.environ.get("YUBI_CONFIG")
                    or (REPO_ROOT / "configs" / "sample.json")
                )
                config = AppConfig.load(path)
            state.config = config
            bundle = load_bundle(config.reports_dir / "model.pkl")
            market = load_market(
                config.data_dir,
                date.fromisoformat(config.as_of),
                config.lookback_days,
            )
            state.engine = PricingEngine(bundle, market)
        except Exception as exc:
            state.load_error = f"{type(exc).__name__}: {exc}"
        app.state.service = state
        yield

    app = FastAPI(
        title="Illiquid Asset Valuation API",
        version="1.0.0",
        description=(
            "Point estimates, conformal intervals and abstention signals for "
            "non-actively traded fixed-income instruments."
        ),
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )

    @app.exception_handler(DataValidationError)
    async def _validation_handler(
        _request: Request, exc: DataValidationError
    ) -> JSONResponse:
        body = ErrorResponse(error="data_validation", detail=str(exc), row=exc.row, field=exc.field)
        return JSONResponse(status_code=422, content=body.model_dump(mode="json"))

    @app.exception_handler(ValueError)
    async def _value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        body = ErrorResponse(error="invalid_request", detail=str(exc))
        return JSONResponse(status_code=400, content=body.model_dump(mode="json"))

    @app.get("/", include_in_schema=False)
    def index() -> dict[str, Any]:
        return {
            "service": "illiquid-asset-valuation",
            "version": "1.0.0",
            "docs": "/api/docs",
            "health": "/api/health",
            "endpoints": [
                "/health",
                "/model",
                "/predict",
                "/predict/batch",
                "/openapi.json",
            ],
        }

    @app.get("/docs", include_in_schema=False)
    def console() -> HTMLResponse:
        return HTMLResponse(API_CONSOLE_HTML)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        state = _state(request)
        engine = state.engine
        return HealthResponse(
            status="ok" if engine is not None else "degraded",
            model_loaded=engine is not None,
            model_version=engine.bundle.version if engine else "unavailable",
            as_of=(
                date.fromisoformat(state.config.as_of)
                if state.config is not None
                else None
            ),
        )

    @app.get("/model")
    def model_info(request: Request) -> dict[str, Any]:
        state = _state(request)
        engine = state.engine
        if engine is None or state.config is None:
            raise HTTPException(status_code=503, detail=state.load_error or "model not loaded")
        bundle = engine.bundle
        return cast(
            dict[str, Any],
            json_safe(
                {
                    "model_version": bundle.version,
                    "as_of": bundle.as_of,
                    "seed": bundle.seed,
                    "n_features": len(bundle.feature_names),
                    "train_stats": bundle.train_stats,
                    "point_calibration": bundle.point_calibration,
                    "regime_threshold_bps": bundle.regime_threshold_bps,
                    "regime_fallback": bundle.regime_fallback,
                    "calibration_levels": list(bundle.config.calibration.levels),
                }
            ),
        )

    @app.post("/predict", response_model=PriceResponse)
    def predict(request: Request, payload: PriceRequest) -> PriceResponse:
        engine = _require_engine(request)
        with _state(request).lock:
            return engine.predict_requests([payload])[0]

    @app.post("/predict/batch", response_model=list[PriceResponse])
    def predict_batch(request: Request, payload: BatchPriceRequest) -> list[PriceResponse]:
        engine = _require_engine(request)
        with _state(request).lock:
            return engine.predict_requests(payload.requests)

    return app


def _state(request: Request) -> ServiceState:
    state: ServiceState = request.app.state.service
    return state


def _require_engine(request: Request) -> PricingEngine:
    state = _state(request)
    if state.engine is None:
        raise HTTPException(
            status_code=503,
            detail=state.load_error
            or "model artifact missing; run `python -m src.cli run` first",
        )
    return state.engine


app = create_app()
