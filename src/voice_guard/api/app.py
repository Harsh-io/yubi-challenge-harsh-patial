"""FastAPI application factory with auth, size limits, and masked JSON logging."""

import hmac
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError

from voice_guard.api.live import (
    LiveSessionManager,
    SessionConflictError,
    SessionNotFoundError,
)
from voice_guard.api.logging_utils import configure_structured_logging, mask_log_payload
from voice_guard.api.schemas import (
    AuditRejectionDetail,
    BatchAuditRequest,
    CallResultLookupResponse,
    CloseSessionResponse,
    CreateSessionRequest,
    CreateSessionResponse,
    HealthResponse,
    ReviewQueueResponse,
    TurnDecisionResponse,
    TurnSubmissionRequest,
)
from voice_guard.domain import AuditResult
from voice_guard.engine import AuditEngine, BatchAuditSummary, EngineConfig
from voice_guard.llm import Clock, InMemoryLLMCache, LLMCache, LLMClient, SystemClock
from voice_guard.policy import Policy
from voice_guard.storage import AuditReport, AuditStorage, build_report

logger = logging.getLogger("voice_guard.api")


def create_app(
    *,
    policy: Policy,
    storage: AuditStorage,
    api_key: str,
    llm_client: LLMClient | None = None,
    clock: Clock | None = None,
    cache: LLMCache | None = None,
    max_request_bytes: int = 2_000_000,
    live_turn_timeout_seconds: float = 2.0,
    engine_config: EngineConfig | None = None,
    log_level: str = "INFO",
) -> FastAPI:
    """Create a configured FastAPI instance with injected dependencies."""
    configure_structured_logging(log_level)

    resolved_clock: Clock = clock if clock is not None else SystemClock()
    resolved_cache: LLMCache = cache if cache is not None else InMemoryLLMCache()
    engine = AuditEngine(
        policy=policy,
        storage=storage,
        llm_client=llm_client,
        clock=resolved_clock,
        cache=resolved_cache,
        config=engine_config,
    )
    sessions = LiveSessionManager(
        policy=policy,
        storage=storage,
        engine=engine,
        llm_client=llm_client,
        cache=resolved_cache,
        clock=resolved_clock,
        turn_timeout_seconds=live_turn_timeout_seconds,
    )
    configured_key = api_key.strip()

    @asynccontextmanager
    async def _lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        _ = app_instance
        yield

    app = FastAPI(
        title="voice-guard",
        version=policy.version,
        lifespan=_lifespan,
    )

    @app.middleware("http")
    async def _request_guard_and_logging(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        started = time.perf_counter()
        content_length_raw = request.headers.get("content-length")
        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw)
            except ValueError:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "Invalid Content-Length header."},
                )
            if content_length > max_request_bytes:
                return JSONResponse(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    content={
                        "detail": f"Request body exceeds limit of {max_request_bytes} bytes."
                    },
                )

        body = await request.body()
        if len(body) > max_request_bytes:
            return JSONResponse(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                content={
                    "detail": f"Request body exceeds limit of {max_request_bytes} bytes."
                },
            )

        response = await call_next(request)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        logger.info(
            "http_request",
            extra={
                "method": request.method,
                "path": mask_log_payload(request.url.path),
                "status_code": response.status_code,
                "latency_ms": latency_ms,
            },
        )
        return response

    def _require_api_key(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> None:
        if not configured_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="API authentication key is not configured.",
            )
        token = x_api_key
        if token is None and authorization is not None and authorization.startswith("Bearer "):
            token = authorization[len("Bearer ") :].strip()
        if token is None or not hmac.compare_digest(token, configured_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key.",
            )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        verification = storage.verify_audit_log()
        return HealthResponse(
            status="ok" if verification.valid else "degraded",
            policy_version=policy.version,
            policy_hash=policy.content_hash,
            audit_log_valid=verification.valid,
            total_audit_log_entries=verification.total_entries,
        )

    @app.post(
        "/audit",
        response_model=AuditResult,
        dependencies=[Depends(_require_api_key)],
    )
    async def audit_single(payload: dict[str, object]) -> AuditResult | JSONResponse:
        summary = await engine.audit_batch([payload])
        if summary.rejected_records:
            detail = AuditRejectionDetail(rejected=summary.rejected_records[0])
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                content=detail.model_dump(mode="json"),
            )
        return summary.results[0]

    @app.post(
        "/audit/batch",
        response_model=BatchAuditSummary,
        dependencies=[Depends(_require_api_key)],
    )
    async def audit_batch(req: BatchAuditRequest) -> BatchAuditSummary:
        return await engine.audit_batch(req.items, batch_id=req.batch_id)

    @app.get(
        "/results/{call_id}",
        response_model=CallResultLookupResponse,
        dependencies=[Depends(_require_api_key)],
    )
    async def get_result(
        call_id: str,
        input_hash: str | None = Query(default=None),
    ) -> CallResultLookupResponse:
        matches = [
            rec
            for rec in storage.list_active_audits()
            if rec.key.call_id == call_id
            and (input_hash is None or rec.key.input_hash == input_hash)
        ]
        if not matches:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No audit result found for call_id={call_id!r}.",
            )
        latest = matches[-1]
        return CallResultLookupResponse(
            call_id=call_id,
            revision=latest.revision,
            is_retryable=latest.is_retryable,
            total_matches=len(matches),
            result=latest.result,
            variants=tuple(rec.result for rec in matches),
        )

    @app.get(
        "/review-queue",
        response_model=ReviewQueueResponse,
        dependencies=[Depends(_require_api_key)],
    )
    async def get_review_queue(
        limit: int = Query(default=100, ge=1, le=10_000),
    ) -> ReviewQueueResponse:
        report = build_report(storage)
        items = tuple(item.model_dump(mode="json") for item in report.review_queue[:limit])
        return ReviewQueueResponse(count=len(report.review_queue), items=items)

    @app.get(
        "/metrics",
        response_model=AuditReport,
        dependencies=[Depends(_require_api_key)],
    )
    async def get_metrics() -> AuditReport:
        return build_report(storage)

    @app.post(
        "/sessions",
        response_model=CreateSessionResponse,
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(_require_api_key)],
    )
    async def create_session(req: CreateSessionRequest) -> CreateSessionResponse:
        try:
            return await sessions.create_session(req)
        except SessionConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

    @app.post(
        "/sessions/{session_id}/turns",
        response_model=TurnDecisionResponse,
        dependencies=[Depends(_require_api_key)],
    )
    async def submit_turn(
        session_id: str,
        req: TurnSubmissionRequest,
    ) -> TurnDecisionResponse:
        try:
            return await sessions.submit_turn(session_id, req)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except SessionConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except (ValidationError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

    @app.post(
        "/sessions/{session_id}/close",
        response_model=CloseSessionResponse,
        dependencies=[Depends(_require_api_key)],
    )
    async def close_session(session_id: str) -> CloseSessionResponse:
        try:
            return await sessions.close_session(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return app
