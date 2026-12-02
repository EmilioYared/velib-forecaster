"""The Vélib' Forecaster web service."""

from __future__ import annotations

import hmac
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.live import LiveFeed, LiveFeedError, StationState
from app.model_loader import (
    LoadedModel,
    LocalBackend,
    ModelBackend,
    ModelLoadError,
    RegistryBackend,
)
from app.settings import Settings

logger = logging.getLogger("velib.app")

HORIZON_MINUTES = 60
MAX_STATION_SIZE = 150


def backend_from_settings(settings: Settings) -> ModelBackend:
    if settings.model_source == "local":
        assert settings.model_path is not None
        return LocalBackend(path=settings.model_path, name=settings.model_name)
    assert settings.mlflow_tracking_uri is not None
    return RegistryBackend(
        tracking_uri=settings.mlflow_tracking_uri,
        name=settings.model_name,
        alias=settings.model_alias,
    )


class StationSource(Protocol):
    def station(self, station_id: int) -> StationState | None: ...


class ModelState:
    """Holds the loaded model. The app is ready only after a test prediction has worked."""

    def __init__(self, backend: ModelBackend) -> None:
        self._backend = backend
        self._lock = threading.Lock()
        self._model: LoadedModel | None = None
        self.last_error: str | None = "model not loaded yet"

    @property
    def model(self) -> LoadedModel | None:
        return self._model

    def load(self) -> bool:
        """Load the model and prove it can predict. Keeps the previous model on failure."""
        with self._lock:
            try:
                candidate = self._backend.load()
                station = min(candidate.station_ids)
                candidate.predict(station, bikes=5, docks=5, ts=datetime.now(UTC))
            except Exception as exc:
                self.last_error = str(exc) if isinstance(exc, ModelLoadError) else repr(exc)
                logger.error("model load failed: %s", self.last_error)
                return False
            self._model = candidate
            self.last_error = None
            logger.info("model loaded: %s version %s", candidate.name, candidate.version)
            return True


class PredictRequest(BaseModel):
    """Give only `station_id` to use the station's live state, or add both counts for a what-if."""

    model_config = ConfigDict(extra="forbid", strict=True)

    station_id: int = Field(gt=0, description="Vélib' station identifier")
    bikes: int | None = Field(default=None, ge=0, le=MAX_STATION_SIZE)
    docks: int | None = Field(default=None, ge=0, le=MAX_STATION_SIZE)

    @model_validator(mode="after")
    def _counts_come_together(self) -> PredictRequest:
        if (self.bikes is None) != (self.docks is None):
            raise ValueError("give both bikes and docks, or neither")
        if self.bikes is not None and self.docks is not None and self.bikes + self.docks == 0:
            raise ValueError("a station needs at least one bike or one free dock")
        return self


class ModelRef(BaseModel):
    name: str
    version: str


class PredictResponse(BaseModel):
    station_id: int
    current_bikes: int
    capacity: int
    predicted_bikes: float
    horizon_minutes: int
    predicted_for: datetime
    input_source: str
    model: ModelRef


def create_app(
    settings: Settings | None = None,
    backend: ModelBackend | None = None,
    live: StationSource | None = None,
) -> FastAPI:
    settings = settings or Settings()
    logging.basicConfig(level=settings.log_level.upper())
    state = ModelState(backend or backend_from_settings(settings))
    feed = live or LiveFeed(settings.gbfs_base_url, settings.live_cache_seconds)
    stop = threading.Event()

    def keep_trying() -> None:
        while not stop.wait(settings.model_retry_seconds):
            if state.load():
                return

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if not state.load():
            threading.Thread(target=keep_trying, name="model-retry", daemon=True).start()
        yield
        stop.set()

    app = FastAPI(title="Vélib' Forecaster", version="0.1.0", lifespan=lifespan)
    app.state.model_state = state

    def ready_model() -> LoadedModel:
        model = state.model
        if model is None:
            raise HTTPException(status_code=503, detail="model not ready")
        return model

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/health")
    def health() -> dict[str, str]:
        """The process is alive. Says nothing about the model."""
        return {"status": "ok", "revision": settings.app_revision}

    @app.get("/ready")
    def ready() -> JSONResponse:
        """200 only when the approved model is loaded and has made a test prediction."""
        model = state.model
        if model is None:
            return JSONResponse({"status": "not_ready", "reason": state.last_error}, 503)
        return JSONResponse({"status": "ready", "model_version": model.version})

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        return ready_model().info()

    @app.post("/admin/reload")
    def reload(x_admin_token: str | None = Header(default=None)) -> JSONResponse:
        """Load the current champion next to the serving model and switch only if it predicts.

        Called by the training and rollback workflows after the alias moves. When the new model
        cannot be loaded the previous one keeps serving and the answer is 502 with the reason.
        """
        expected = settings.admin_token
        if expected is None:
            raise HTTPException(status_code=403, detail="reload is disabled: no admin token set")
        given = (x_admin_token or "").encode()
        secret = expected.get_secret_value().encode()
        if not given or not hmac.compare_digest(given, secret):
            raise HTTPException(status_code=401, detail="invalid admin token")

        previous = state.model.version if state.model else None
        loaded = state.load()
        serving = state.model.version if state.model else None
        body = {"previous_version": previous, "model_version": serving}
        if not loaded:
            return JSONResponse(
                {"status": "reload_failed", "reason": state.last_error, **body}, 502
            )
        return JSONResponse({"status": "reloaded", **body})

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        model = ready_model()
        if request.station_id not in model.station_ids:
            raise HTTPException(status_code=404, detail=f"unknown station {request.station_id}")

        if request.bikes is not None and request.docks is not None:
            bikes, docks, source = request.bikes, request.docks, "request"
        else:
            try:
                current = feed.station(request.station_id)
            except LiveFeedError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            if current is None or current.bikes + current.docks == 0:
                raise HTTPException(
                    status_code=409,
                    detail=f"station {request.station_id} is not reporting in the live feed",
                )
            bikes, docks, source = current.bikes, current.docks, "live"

        now = datetime.now(UTC)
        predicted = model.predict(request.station_id, bikes, docks, now)
        return PredictResponse(
            station_id=request.station_id,
            current_bikes=bikes,
            capacity=bikes + docks,
            predicted_bikes=round(predicted, 1),
            horizon_minutes=HORIZON_MINUTES,
            predicted_for=now + timedelta(minutes=HORIZON_MINUTES),
            input_source=source,
            model=ModelRef(name=model.name, version=model.version),
        )

    return app
