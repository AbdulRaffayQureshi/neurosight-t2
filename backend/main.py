"""FastAPI app: lifespan-managed InferenceService, CORS, /health, /api/predict, /api/metrics."""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, List, Optional, Protocol

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from backend.config import get_settings
from backend.inference import InferenceService, ModelNotLoadedError
from backend.schemas import ErrorResponse, HealthResponse, PredictResponse
from shared.gradcam_utils import CheckpointError
from shared.preprocessing import (
    CorruptImageError,
    InvalidSliceIndexError,
    PreprocessConfigError,
    UnsupportedFormatError,
)

logger = logging.getLogger("neurosight.api")

MAX_UPLOAD_BYTES: int = 100 * 1024 * 1024  # 100 MB
_CHUNK_BYTES: int = 1024 * 1024


class SettingsLike(Protocol):
    preprocess_config_path: Path
    model_weights_path: Path
    metrics_json_path: Path
    cors_origins_list: List[str]


def _service(request: Request) -> InferenceService:
    service: Optional[InferenceService] = getattr(request.app.state, "inference", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Inference service is not initialised.")
    return service


async def _read_limited(file: UploadFile) -> bytes:
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds maximum size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(settings: Optional[SettingsLike] = None) -> FastAPI:
    cfg: SettingsLike = settings if settings is not None else get_settings()  # type: ignore[assignment]

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        service = InferenceService(
            preprocess_config_path=Path(cfg.preprocess_config_path),
            model_weights_path=Path(cfg.model_weights_path),
        )
        service.load()
        app.state.inference = service
        try:
            yield
        finally:
            service.close()

    app = FastAPI(title="NeuroSight-T2 Inference API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins_list),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        service = _service(request)
        return HealthResponse(
            status="ok",
            model_loaded=service.model_loaded,
            backbone=service.backbone,
            device=service.device_name,
        )

    @app.post(
        "/api/predict",
        response_model=PredictResponse,
        responses={
            400: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            415: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    async def predict(
        request: Request,
        file: UploadFile = File(...),
        slice_index: Optional[int] = Form(default=None),
    ) -> PredictResponse:
        service = _service(request)
        if not service.model_loaded:
            raise HTTPException(
                status_code=503,
                detail="Model weights are not loaded. Place the trained checkpoint at "
                "MODEL_WEIGHTS_PATH and restart the service.",
            )

        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES + 1024 * 1024:
            raise HTTPException(status_code=413, detail="Upload exceeds maximum size of 100 MB.")

        data = await _read_limited(file)
        if not data:
            raise HTTPException(status_code=422, detail="Uploaded file is empty.")

        filename = file.filename or ""
        try:
            return await run_in_threadpool(service.predict, data, filename, slice_index)
        except UnsupportedFormatError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except CorruptImageError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except InvalidSliceIndexError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ModelNotLoadedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (PreprocessConfigError, CheckpointError) as exc:
            logger.exception("Server-side configuration failure")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unhandled inference failure")
            raise HTTPException(status_code=500, detail="Internal inference error.") from exc
        finally:
            await file.close()

    @app.get("/api/metrics", responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
    async def metrics() -> Response:
        path = Path(cfg.metrics_json_path)
        if not path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Metrics not generated yet. Run ml/train_resnet.py to produce test_metrics.json.",
            )
        raw = path.read_bytes()
        try:
            json.loads(raw)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=500, detail="Metrics file is not valid JSON.") from exc
        return Response(content=raw, media_type="application/json")

    return app


app: FastAPI = create_app()