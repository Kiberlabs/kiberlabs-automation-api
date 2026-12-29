"""FastAPI application factory with API-Key auth, sliding-window rate limiting, and SQLite WAL audit."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders

from kiberlabs_api.config import GatewaySettings
from kiberlabs_api.security import SlidingWindowRateLimiter, verify_api_key
from kiberlabs_api.services import (
    LeadWebhookRequest,
    RagDocumentRequest,
    RagQueryRequest,
    SieveBatchRequest,
    evaluate_sieve_batch,
    handle_lead_webhook,
    index_rag_document,
    query_rag_citations,
)
from kiberlabs_api.storage import GatewayStore

logger = logging.getLogger(__name__)
_MAX_REQUEST_BODY_BYTES = 1_048_576


class _RequestBodyTooLarge(Exception):
    """Internal signal raised when a streamed HTTP request body exceeds the gateway limit."""


class _AuditASGIMiddleware:
    """Zero-stream ASGI middleware attaching X-Request-ID, bounding body size, and persisting SQLite audit telemetry."""

    def __init__(self, app: Any, store: GatewayStore, max_body_bytes: int = _MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.store = store
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        req_id = os.urandom(6).hex()
        start = time.perf_counter()
        status_code = 500
        response_started = False
        body_too_large = False
        method, path = scope.get("method", "GET"), scope.get("path", "/")

        async def send_with_rid(message: dict[str, Any]) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = req_id
            await send(message)

        async def send_wrapper(message: dict[str, Any]) -> None:
            if body_too_large and not response_started:
                return
            await send_with_rid(message)

        try:
            cl_values = [v for k, v in (scope.get("headers") or ()) if k.lower() == b"content-length"]
            if cl_values:
                if len(set(cl_values)) > 1:
                    resp = JSONResponse(status_code=400, content={"detail": "Conflicting Content-Length headers"})
                    await resp(scope, receive, send_with_rid)
                    return
                try:
                    content_length = int(cl_values[0].decode("ascii").strip())
                except (UnicodeDecodeError, ValueError):
                    resp = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
                    await resp(scope, receive, send_with_rid)
                    return
                if content_length < 0:
                    resp = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
                    await resp(scope, receive, send_with_rid)
                    return
                if content_length > self.max_body_bytes:
                    resp = JSONResponse(status_code=413, content={"detail": "Request body too large"})
                    await resp(scope, receive, send_with_rid)
                    return

            bytes_read = 0
            max_body_bytes = self.max_body_bytes

            async def receive_wrapper() -> dict[str, Any]:
                nonlocal bytes_read, body_too_large
                message = await receive()
                if message.get("type") == "http.request":
                    bytes_read += len(message.get("body", b""))
                    if bytes_read > max_body_bytes:
                        body_too_large = True
                        raise _RequestBodyTooLarge()
                return message

            try:
                await self.app(scope, receive_wrapper, send_wrapper)
            except _RequestBodyTooLarge:
                if response_started:
                    raise
            if body_too_large and not response_started:
                resp = JSONResponse(status_code=413, content={"detail": "Request body too large"})
                await resp(scope, receive, send_with_rid)
        finally:
            if path != "/health":
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                logged_path = path[:256]
                try:
                    await asyncio.to_thread(self.store.log_request, req_id, method, logged_path, status_code, elapsed_ms)
                except Exception as exc:
                    logger.warning("Failed to persist audit log for %s %s: %s", method, logged_path, exc)


def create_app(settings: GatewaySettings | None = None) -> FastAPI:
    """Assemble and configure the production KiberLabs FastAPI gateway.

    Wires request-ID/latency audit middleware, timing-safe X-API-Key authentication,
    per-key sliding-window rate limiting, and all /v1 domain endpoints.
    """
    cfg = settings or GatewaySettings.from_env()
    store = GatewayStore(cfg.db_path)
    limiter = SlidingWindowRateLimiter(cfg.rate_limit_requests, cfg.rate_limit_window_sec)
    auth_fail_limiter = SlidingWindowRateLimiter(max(10, cfg.rate_limit_requests), cfg.rate_limit_window_sec)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            store.close()

    application = FastAPI(
        title="KiberLabs B2B Automation API Gateway",
        version="0.1.0",
        description=(
            "Production-ready FastAPI boilerplate exposing deterministic price/margin sieving, "
            "idempotent 24/7 lead webhooks, and zero-hallucination SQLite FTS5 RAG citations."
        ),
        lifespan=lifespan,
    )
    application.state.store = store
    application.state.limiter = limiter
    application.state.settings = cfg

    def _sanitize_non_finite(obj: Any) -> Any:
        if isinstance(obj, float) and not math.isfinite(obj):
            return str(obj)
        if isinstance(obj, dict):
            return {k: _sanitize_non_finite(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_non_finite(v) for v in obj]
        return obj

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        try:
            detail: Any = _sanitize_non_finite(jsonable_encoder(exc.errors()))
        except RecursionError:
            detail = "Validation error: payload nesting too deep"
        return JSONResponse(status_code=422, content={"detail": detail})

    application.add_middleware(_AuditASGIMiddleware, store=store)

    def require_auth_and_quota(
        request: Request,
        response: Response,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> str:
        """Authenticate X-API-Key in constant time and enforce per-key sliding-window quota."""
        client_ip = request.client.host if request.client else "unknown"
        blocked, retry_fail = auth_fail_limiter.is_blocked(f"authfail:{client_ip}")
        if blocked:
            raise HTTPException(
                status_code=429,
                detail="Too many failed auth attempts",
                headers={"Retry-After": str(retry_fail)},
            )
        if not verify_api_key(x_api_key, cfg.api_keys):
            ok_fail, _, retry_fail = auth_fail_limiter.allow(f"authfail:{client_ip}")
            if not ok_fail:
                raise HTTPException(
                    status_code=429,
                    detail="Too many failed auth attempts",
                    headers={"Retry-After": str(retry_fail)},
                )
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
        assert x_api_key is not None
        allowed, remaining, retry_after = limiter.allow(x_api_key)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded",
                headers={"Retry-After": str(retry_after)},
            )
        return x_api_key

    @application.get("/health", tags=["system"])
    def healthcheck() -> dict[str, str]:
        """Unauthenticated liveness probe verifying SQLite WAL availability."""
        return {"status": "ok", "journal_mode": store.journal_mode(), "version": "0.1.0"}

    @application.post("/v1/sieve/evaluate", tags=["sieve"])
    def post_sieve_evaluate(
        payload: SieveBatchRequest,
        _: str = Depends(require_auth_and_quota),
    ) -> dict[str, object]:
        """Evaluate supplier SKUs through SSRF and net-margin unit-economics gates."""
        return evaluate_sieve_batch(payload)

    @application.post("/v1/leads/webhook", tags=["leads"])
    def post_lead_webhook(
        payload: LeadWebhookRequest,
        _: str = Depends(require_auth_and_quota),
    ) -> dict[str, object]:
        """Ingest WhatsApp/Telegram/Web webhooks with atomic SQLite WAL deduplication."""
        return handle_lead_webhook(payload, store)

    @application.post("/v1/rag/documents", tags=["rag"])
    def post_rag_document(
        payload: RagDocumentRequest,
        _: str = Depends(require_auth_and_quota),
    ) -> dict[str, object]:
        """Index a structured regulatory/policy document into SQLite FTS5 by Article/Section."""
        try:
            return index_rag_document(payload, store)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.post("/v1/rag/query", tags=["rag"])
    def post_rag_query(
        payload: RagQueryRequest,
        _: str = Depends(require_auth_and_quota),
    ) -> dict[str, object]:
        """Retrieve BM25-ranked citations or deterministically abstain on insufficient evidence."""
        return query_rag_citations(payload, store)

    @application.get("/v1/audit/recent", tags=["system"])
    def get_recent_audit(
        limit: int = 20,
        _: str = Depends(require_auth_and_quota),
    ) -> dict[str, object]:
        """Return recent authenticated/public API request telemetry from SQLite WAL."""
        bounded = max(1, min(limit, 100))
        return {"items": store.recent_audit(limit=bounded)}

    return application


def __getattr__(name: str) -> Any:
    if name == "app":
        application = create_app()
        globals()["app"] = application
        return application
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
