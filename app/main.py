"""The Vélib' Forecaster web service."""

from __future__ import annotations

import hmac
import math
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import structlog
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from app.accuracy import AccuracyMonitor, AzureSnapshots, SnapshotStore
from app.live import LiveFeed, LiveFeedError, StationInfo, StationState
from app.model_loader import (
    LoadedModel,
    LocalBackend,
    ModelBackend,
    ModelLoadError,
    RegistryBackend,
)
from app.observability import DriftMonitor, Metrics, clean_request_id, configure_logging, trend
from app.settings import Settings

log = structlog.get_logger("velib.app")

HORIZON_MINUTES = 60
STATIC = Path(__file__).parent / "static"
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

    def catalog(self) -> list[StationInfo]: ...


class ModelState:
    """Holds the loaded model. The app is ready only after a test prediction has worked."""

    def __init__(
        self, backend: ModelBackend, on_loaded: Callable[[LoadedModel], None] | None = None
    ) -> None:
        self._backend = backend
        self._on_loaded = on_loaded
        self._lock = threading.Lock()
        self._model: LoadedModel | None = None
        # A second model scored in the shadow of the champion. Its answers are never returned.
        self.challenger: LoadedModel | None = None
        self.last_error: str | None = "model not loaded yet"

    @property
    def model(self) -> LoadedModel | None:
        return self._model

    def load(self) -> bool:
        """Load the model and prove it can predict. Keeps the previous model on failure."""
        with self._lock:
            previous = self._model.version if self._model else None
            try:
                candidate = self._backend.load()
                station = min(candidate.station_ids)
                candidate.predict(station, bikes=5, docks=5, ts=datetime.now(UTC))
            except Exception as exc:
                self.last_error = str(exc) if isinstance(exc, ModelLoadError) else repr(exc)
                log.error("model_load_failed", reason=self.last_error, still_serving=previous)
                return False
            self._model = candidate
            self.last_error = None
            self.challenger = self._load_challenger(candidate)
            if self._on_loaded:
                self._on_loaded(candidate)
            log.info(
                "model_loaded",
                model_name=candidate.name,
                model_version=candidate.version,
                previous_version=previous,
                dataset_version=candidate.dataset_version,
                source=candidate.source,
                drift_reference=candidate.profile is not None,
                challenger_version=self.challenger.version if self.challenger else None,
            )
            return True

    def _load_challenger(self, champion: LoadedModel) -> LoadedModel | None:
        """Shadow mode is optional. Any problem with the challenger leaves the champion alone."""
        load = getattr(self._backend, "load_challenger", None)
        if load is None:
            return None
        try:
            challenger: LoadedModel | None = load()
            if challenger is None or challenger.version == champion.version:
                return None
            challenger.predict(min(challenger.station_ids), bikes=5, docks=5, ts=datetime.now(UTC))
            return challenger
        except Exception as exc:
            log.warning("challenger_load_failed", reason=str(exc))
            return None


class PredictRequest(BaseModel):
    """Give only `station_id` to use the station's live state, or add both counts for a what-if.

    A what-if may also set `ts` to ask about another moment, for example a Monday at 8:00.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    station_id: int = Field(gt=0, description="Vélib' station identifier")
    bikes: int | None = Field(default=None, ge=0, le=MAX_STATION_SIZE)
    docks: int | None = Field(default=None, ge=0, le=MAX_STATION_SIZE)
    ts: AwareDatetime | None = Field(
        default=None, strict=False, description="Time of the what-if, with a UTC offset"
    )

    @field_validator("ts", mode="before")
    @classmethod
    def _ts_is_text(cls, value: object) -> object:
        """A bare number would be read as seconds since 1970. Only ISO text is accepted."""
        if value is not None and not isinstance(value, str):
            raise ValueError("ts must be an ISO 8601 date-time string with a UTC offset")
        return value

    @model_validator(mode="after")
    def _counts_come_together(self) -> PredictRequest:
        if (self.bikes is None) != (self.docks is None):
            raise ValueError("give both bikes and docks, or neither")
        if self.bikes is not None and self.docks is not None and self.bikes + self.docks == 0:
            raise ValueError("a station needs at least one bike or one free dock")
        if self.ts is not None and self.bikes is None:
            raise ValueError("ts is only for a what-if: give bikes and docks with it")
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
    snapshots: SnapshotStore | None = None,
) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level)
    metrics = Metrics()
    drift = DriftMonitor(metrics)

    def model_changed(model: LoadedModel) -> None:
        metrics.set_model(model.version)
        drift.reset(model.profile)

    state = ModelState(backend or backend_from_settings(settings), on_loaded=model_changed)
    feed = live or LiveFeed(settings.gbfs_base_url, settings.live_cache_seconds)
    stop = threading.Event()

    if snapshots is None and (
        settings.azure_storage_account
        and settings.azure_storage_container
        and settings.azure_storage_sas_token
    ):
        snapshots = AzureSnapshots(
            settings.azure_storage_account,
            settings.azure_storage_container,
            settings.azure_storage_sas_token.get_secret_value(),
        )
    accuracy = (
        AccuracyMonitor(
            snapshots,
            lambda: state.model,
            metrics,
            settings.accuracy_interval_seconds,
            current_challenger=lambda: state.challenger,
        )
        if snapshots is not None
        else None
    )

    def keep_trying() -> None:
        while not stop.wait(settings.model_retry_seconds):
            if state.load():
                return

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        log.info("startup", revision=settings.app_revision, model_source=settings.model_source)
        if not state.load():
            threading.Thread(target=keep_trying, name="model-retry", daemon=True).start()
        if accuracy is not None:
            accuracy.start()
        yield
        stop.set()
        if accuracy is not None:
            accuracy.stop()

    app = FastAPI(title="Vélib' Forecaster", version="0.1.0", lifespan=lifespan)
    app.state.model_state = state
    app.state.metrics = metrics
    app.state.drift = drift
    app.state.accuracy = accuracy

    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """One request id per request, in every log line and in the response."""
        request_id = clean_request_id(request.headers.get("x-request-id")) or uuid.uuid4().hex[:12]
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.error("unhandled_error", exc_info=True)
            response = JSONResponse({"detail": "internal error", "request_id": request_id}, 500)
        seconds = time.perf_counter() - started
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        status = response.status_code
        metrics.requests.labels(method=request.method, path=path, status=str(status)).inc()
        metrics.duration.labels(path=path).observe(seconds)
        emit = log.error if status >= 500 else log.warning if status >= 400 else log.info
        emit(
            "request",
            method=request.method,
            path=path,
            status=status,
            duration_ms=round(seconds * 1000, 2),
        )
        response.headers["X-Request-ID"] = request_id
        return response

    def ready_model() -> LoadedModel:
        model = state.model
        if model is None:
            raise HTTPException(status_code=503, detail="model not ready")
        return model

    @app.get("/", include_in_schema=False)
    def root() -> FileResponse:
        """The web page: pick a station, get a forecast, see how the model is doing."""
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/stations")
    def stations() -> list[dict[str, Any]]:
        """Stations the serving model knows, with their name, position and size."""
        model = ready_model()
        try:
            catalog = feed.catalog()
        except LiveFeedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return [asdict(info) for info in catalog if info.station_id in model.station_ids]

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
        challenger = state.challenger.version if state.challenger else None
        return {**ready_model().info(), "challenger_version": challenger}

    @app.get("/accuracy")
    def live_accuracy() -> dict[str, Any]:
        """How the serving model did on the latest live data: its error, and the naive error."""
        if accuracy is None:
            return {"status": "disabled", "reason": "no snapshot store configured"}
        if accuracy.latest is None:
            return {"status": "unavailable", "reason": accuracy.last_error}
        shadow = accuracy.challenger_latest
        challenger = {"version": shadow.model_version, "mae": shadow.mae} if shadow else None
        return {"status": "ok", **accuracy.latest.to_dict(), "challenger": challenger}

    @app.get("/metrics", include_in_schema=False)
    def metrics_endpoint() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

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
    def predict(
        request: PredictRequest, x_simulate_failure: str | None = Header(default=None)
    ) -> PredictResponse:
        model = ready_model()
        if settings.fault_injection and x_simulate_failure:
            raise RuntimeError("simulated failure requested by X-Simulate-Failure")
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

        at = request.ts.astimezone(UTC) if request.ts else datetime.now(UTC)
        started = time.perf_counter()
        predicted, features = model.explain(request.station_id, bikes, docks, at)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        shadow: dict[str, Any] = {}
        challenger = state.challenger
        if challenger is not None and request.station_id in challenger.station_ids:
            # The challenger sees the same request. Whatever happens here, the user gets the
            # champion's answer.
            try:
                other = challenger.predict(request.station_id, bikes, docks, at)
                metrics.shadow_predictions.labels(
                    champion_version=model.version, challenger_version=challenger.version
                ).inc()
                metrics.shadow_difference.observe(abs(other - predicted))
                shadow = {
                    "challenger_version": challenger.version,
                    "challenger_predicted_bikes": round(other, 2),
                }
            except Exception as exc:
                log.warning("challenger_prediction_failed", reason=repr(exc))

        direction = trend(predicted - bikes)
        metrics.predictions.labels(prediction=direction, model_version=model.version).inc()
        drift.add(features)
        # The input row itself is never logged, only what describes the prediction.
        log.info(
            "prediction_made",
            model_version=model.version,
            station_id=request.station_id,
            prediction=direction,
            predicted_bikes=round(predicted, 2),
            predicted_change=round(predicted - bikes, 2),
            input_source=source,
            latency_ms=latency_ms,
            n_features=len(features),
            n_missing=sum(1 for value in features.values() if math.isnan(value)),
            **shadow,
        )
        return PredictResponse(
            station_id=request.station_id,
            current_bikes=bikes,
            capacity=bikes + docks,
            predicted_bikes=round(predicted, 1),
            horizon_minutes=HORIZON_MINUTES,
            predicted_for=at + timedelta(minutes=HORIZON_MINUTES),
            input_source=source,
            model=ModelRef(name=model.name, version=model.version),
        )

    return app
