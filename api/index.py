"""Vercel Python entrypoint for the FastAPI inference service.

Vercel serves this file at ``/api``.  The rewrite in ``vercel.json`` forwards
``/api/<route>`` here with a ``__route`` query parameter; the wrapper restores
the FastAPI path (and also strips a literal ``/api`` prefix as a fallback).
"""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.app import app as fastapi_app  # noqa: E402


async def app(scope, receive, send):  # type: ignore[no-untyped-def]
    if scope["type"] != "http":
        await fastapi_app(scope, receive, send)
        return

    query = parse_qsl(scope.get("query_string", b"").decode(), keep_blank_values=True)
    route = None
    kept: list[tuple[str, str]] = []
    for key, value in query:
        if key == "__route":
            route = value
        else:
            kept.append((key, value))

    if route is not None:
        scope = dict(scope)
        scope["path"] = "/" + route.lstrip("/")
        scope["raw_path"] = scope["path"].encode()
        scope["query_string"] = urlencode(kept).encode()
    else:
        path = str(scope.get("path", ""))
        if path == "/api" or path.startswith("/api/"):
            scope = dict(scope)
            scope["path"] = path[4:] or "/"
            scope["raw_path"] = scope["path"].encode()

    await fastapi_app(scope, receive, send)


__all__ = ["app"]
