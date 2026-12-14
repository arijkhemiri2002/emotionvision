"""Structured logging + request-ID / HTTP-metrics middleware.

- Every request gets an ID: the caller's `X-Request-ID` if it is safe (to avoid log
  injection), otherwise a new uuid4 hex. It is returned in the `X-Request-ID` response
  header and attached to every log record emitted while the request is processed.
- One log line per request (method, path, route, status, duration). Probes and
  `/metrics` scrapes are logged at DEBUG so they do not flood the logs.
- Logs go to stdout (12-factor), as JSON by default (LOG_FORMAT=json|text, LOG_LEVEL).

Env:
    LOG_LEVEL   (default INFO)
    LOG_FORMAT  (default json)
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime

from api import metrics

LOGGER_NAME = "emotionvision"
REQUEST_ID_HEADER = "x-request-id"
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
QUIET_ROUTES = {"/metrics", "/health", "/health/live", "/health/ready"}

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
log = logging.getLogger(LOGGER_NAME)

# Attributes of a bare LogRecord: anything else was passed through `extra=`
_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": getattr(record, "request_id", request_id_var.get()),
        }
        entry.update({k: v for k, v in vars(record).items() if k not in _RESERVED and k not in entry})
        if record.exc_info:
            entry["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = request_id_var.get()
        return True


def setup_logging(level: str | None = None, fmt: str | None = None) -> logging.Logger:
    """Configure the `emotionvision` logger (idempotent: safe when api.main is reloaded)."""
    level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    fmt = (fmt or os.getenv("LOG_FORMAT", "json")).lower()
    for h in [h for h in log.handlers if getattr(h, "_emotionvision", False)]:
        log.removeHandler(h)
    handler = logging.StreamHandler(sys.stdout)
    handler._emotionvision = True
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(JsonFormatter() if fmt == "json" else logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s"))
    log.addHandler(handler)
    log.setLevel(level)
    log.propagate = False
    return log


def resolve_request_id(incoming: str | None) -> str:
    if incoming and _SAFE_REQUEST_ID.match(incoming):
        return incoming
    return uuid.uuid4().hex


def route_template(scope: dict) -> str:
    """Route path template set by FastAPI routing (bounded label), never the raw URL."""
    route = scope.get("route")
    return getattr(route, "path", None) or "unmatched"


class ObservabilityMiddleware:
    """Pure ASGI middleware: request ID, access log and HTTP RED metrics."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        rid = resolve_request_id(headers.get(REQUEST_ID_HEADER))
        token = request_id_var.set(rid)
        method = scope["method"]
        status = {"code": 500}  # stays 500 if the app raises before sending a response
        t0 = time.perf_counter()
        metrics.HTTP_IN_PROGRESS.labels(method).inc()

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                message.setdefault("headers", [])
                message["headers"] = [*message["headers"], (b"x-request-id", rid.encode())]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            elapsed = time.perf_counter() - t0
            route = route_template(scope)
            metrics.HTTP_IN_PROGRESS.labels(method).dec()
            metrics.HTTP_REQUESTS.labels(method, route, str(status["code"])).inc()
            metrics.HTTP_LATENCY.labels(method, route).observe(elapsed)
            level = logging.DEBUG if route in QUIET_ROUTES and status["code"] < 400 else logging.INFO
            if status["code"] >= 500:
                level = logging.ERROR
            log.log(level, "request", extra={
                "method": method, "path": scope.get("path", ""), "route": route,
                "status": status["code"], "duration_ms": round(elapsed * 1000, 2),
            })
            request_id_var.reset(token)
