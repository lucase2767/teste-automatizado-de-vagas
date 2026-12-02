"""HTTP API of the core (nucleo), as specified in openapi/nucleo.yaml.

Run with `vagamatch-nucleo` (see core_main.py). Binds to 127.0.0.1 and requires the local
token that the GUI generates when it starts the processes.
"""

from __future__ import annotations

import secrets
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .core_schemas import (
    AckRequest,
    CoreStatus,
    CvAccepted,
    CvInput,
    IngestAccepted,
    IngestBatch,
    KeysRequest,
    KeyStates,
    LlmConfig,
    ResultsPage,
)
from .core_service import CoreService, ServiceError

_bearer = HTTPBearer(auto_error=False)


def _error(status: int, error: str, detail: object = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": error, "detail": detail})


def create_app(token: str, service: CoreService | None = None, *, worker: bool = True) -> FastAPI:
    """Build the app. `worker=False` leaves evaluation to explicit `process_pending()` calls,
    which is what the tests use."""
    if not token:
        raise ValueError("A non-empty local token is required.")
    service = service or CoreService(version=__version__)
    expected = token.encode("utf-8")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if worker:
            service.start()
        try:
            yield
        finally:
            if worker:
                service.stop()

    app = FastAPI(
        title="vagamatch - nucleo",
        version="1.0.0",
        description="Core API. Contract: openapi/nucleo.yaml.",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    app.state.service = service

    def require_token(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    ) -> None:
        given = credentials.credentials.encode("utf-8") if credentials else b""
        if not secrets.compare_digest(given, expected):
            raise ServiceError(401, "unauthorized", "Missing or wrong local token.")

    @app.exception_handler(ServiceError)
    async def _service_error(_: Request, exc: ServiceError) -> JSONResponse:
        return _error(exc.status, exc.error, exc.detail)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Drop the offending input from each error: it may contain an API key.
        detail = [{k: v for k, v in e.items() if k != "input"} for e in exc.errors()]
        return _error(422, "validation", jsonable_encoder(detail))

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, "http_error", exc.detail)

    auth = [Depends(require_token)]

    @app.get("/v1/status", dependencies=auth)
    def get_status() -> CoreStatus:
        return service.status()

    @app.put("/v1/cv", dependencies=auth)
    def put_cv(cv: CvInput) -> CvAccepted:
        return service.set_cv(cv)

    @app.put("/v1/llm-config", status_code=204, dependencies=auth)
    def put_llm_config(config: LlmConfig) -> Response:
        service.set_llm(config)
        return Response(status_code=204)

    @app.post("/v1/ingest", status_code=202, dependencies=auth)
    def ingest_jobs(batch: IngestBatch) -> IngestAccepted:
        return service.ingest(batch)

    @app.post("/v1/ingest/status", dependencies=auth)
    def get_ingest_status(request: KeysRequest) -> KeyStates:
        return service.key_states(request.keys)

    @app.get("/v1/results", dependencies=auth)
    def list_results(
        since: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ) -> ResultsPage:
        return service.results(since, limit)

    @app.post("/v1/results/ack", status_code=204, dependencies=auth)
    def ack_results(request: AckRequest) -> Response:
        service.ack(request.result_ids)
        return Response(status_code=204)

    return app
