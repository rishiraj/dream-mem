"""Loopback REST server with a separate, optional scope-pinned agent surface."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from urllib.parse import urlsplit

import yaml
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..client import DreamMem
from ..heartbeat import rules
from ..models import HeartbeatEvent, tokens
from ..storage.scope_guard import digest


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope: str = "main"


class DreamArgs(Input):
    dry_run: bool = False
    lookback_days: int | None = Field(None, ge=1, le=3650)


class QueryArgs(Input):
    query: str = Field(max_length=8192)
    top_k: int = Field(8, ge=1, le=200)
    alpha: float = Field(0.7, ge=0, le=1)
    mmr_lambda: float = Field(0.7, ge=0, le=1)
    decay_days: float = Field(30, gt=0)


class Privacy(Input):
    query: str = Field(max_length=8192)
    group: str = "group:team-eng"


class Edit(Input):
    path: str
    content: str = Field(max_length=2_000_000)
    sha256: str


class Write(Input):
    content: str = Field(min_length=1, max_length=100000)
    target: str = "daily"
    tags: list[str] = Field(default_factory=list)


class Check(Input):
    events: list[HeartbeatEvent] = Field(max_length=1000)


class Distill(Input):
    session_id: str = "release-review"
    min_tool_calls: int = Field(10, ge=1)


class Turn(Input):
    role: str
    content: str = Field(max_length=1_000_000)
    token_count: int | None = Field(None, ge=0)
    parent_id: str | None = None
    tool_calls: list[dict] = Field(default_factory=list)
    tool_call_id: str | None = None
    success: bool | None = None


class Flush(Input):
    force: bool = False


def create_app(workspace=".dream-mem", *, client=None, cdn=False):
    client = client or DreamMem(workspace)
    owner = client.bound_scope is None
    app = FastAPI(title="Dream Observatory", docs_url=None, redoc_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"]
    )

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Cross-origin access denied"}, 403)
        if request.method in {"POST", "PUT"} and "application/json" not in request.headers.get(
            "content-type", ""
        ):
            return JSONResponse({"detail": "Expected application/json"}, 415)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        sources = " https://cdn.jsdelivr.net https://cdn.tailwindcss.com" if cdn else ""
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'"
            + sources
            + "; connect-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'"
        )
        return response

    @app.exception_handler(PermissionError)
    async def denied(request, exc):
        return JSONResponse({"detail": str(exc)}, 403)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)}, 400)

    @app.exception_handler(FileNotFoundError)
    async def missing(request, exc):
        return JSONResponse({"detail": "File not found"}, 404)

    @app.exception_handler(RuntimeError)
    async def conflict(request, exc):
        return JSONResponse({"detail": str(exc)}, 409)

    @app.get("/", response_class=HTMLResponse)
    def index():
        if not owner:
            raise PermissionError("Agent endpoint only")
        html = (Path(__file__).parent / "static/index.html").read_text("utf-8")
        return html.replace(
            "<!-- optional-cdn -->",
            '<script defer src="https://cdn.tailwindcss.com/3.4.17"></script>'
            '<script defer src="https://cdn.jsdelivr.net/npm/chart.js@4.4.9/dist/chart.umd.min.js"></script>'
            if cdn
            else "",
        )

    @app.get("/api/status")
    def status(scope: str = "main"):
        boot = client.boot_context(scope)
        store = client.store(scope)
        with client.db.connect() as sql:
            total = len(store.guard.chunks(sql))
            space = store.guard.space(sql)
        last = client.history(scope, 1)
        return {
            "workspace": str(client.workspace) if owner else None,
            "scope": scope,
            "token_count": boot["token_count"],
            "window_limit": client.config.window_limit,
            "active_chunks": total,
            "provider": space.split(":")[0],
            "last_dream": last[0].started_at if last else None,
            "retrieval": client.config.retrieval.model_dump(),
        }

    @app.get("/api/boot")
    def boot(scope: str = "main"):
        return client.boot_context(scope)

    @app.get("/api/search")
    def search(
        query: str,
        scope: str = "main",
        top_k: int = Query(8, ge=1, le=200),
        alpha: float = Query(0.7, ge=0, le=1),
        mmr_lambda: float = Query(0.7, ge=0, le=1),
        decay_days: float = Query(30, gt=0),
    ):
        return client.search(query, scope, top_k, alpha, mmr_lambda, decay_days)

    @app.post("/api/search")
    def search_post(body: QueryArgs):
        return client.search(**body.model_dump())

    @app.post("/api/write")
    def write(body: Write):
        return client.write(**body.model_dump())

    @app.post("/api/dream")
    def dream(body: DreamArgs):
        return client.dream(**body.model_dump())

    @app.get("/api/dream")
    def history(scope: str = "main", limit: int = Query(20, ge=1, le=100)):
        return client.history(scope, limit)

    @app.post("/api/dream/stream")
    def stream(body: DreamArgs):
        client.store(body.scope)

        def generate():
            queue = Queue()

            def emit(stage, data):
                queue.put((stage, data))

            def run():
                try:
                    client.dream(**body.model_dump(), emit=emit)
                except Exception as exc:  # noqa: BLE001 - close an already opened event stream
                    emit("error", {"detail": str(exc)})
                finally:
                    queue.put(None)

            with ThreadPoolExecutor(max_workers=1) as executor:
                executor.submit(run)
                while (item := queue.get()) is not None:
                    yield f"event: {item[0]}\ndata: {json.dumps(item[1])}\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    @app.post("/api/privacy-test")
    def privacy(body: Privacy):
        if not owner or body.scope != "main" or not body.group.startswith("group:"):
            raise PermissionError("Owner comparison only")
        main = client.search(body.query, record=False)
        group = client.search(body.query, body.group, record=False)
        return {
            "main": main,
            "group": group,
            "group_scope": body.group,
            "leaked_hits": sum(
                h.scope != body.group or h.source_file == "USER.md" for h in group
            ),
        }

    @app.get("/api/files")
    def files(scope: str = "main", path: str | None = None, raw: bool = False):
        store = client.store(scope)
        if path is None:
            return store.guard.files()
        text = store.read(path)
        if raw:
            return PlainTextResponse(text)
        return {"path": path, "content": text, "sha256": digest(text)}

    @app.put("/api/files")
    def save(body: Edit):
        if not owner:
            raise PermissionError("Owner editor only")
        store = client.store(body.scope)
        store.guard.path(body.path, write=True, human=True)
        store.commit({body.path: body.content}, human=True, expected={body.path: body.sha256})
        return {"sha256": digest(body.content)}

    @app.get("/api/skills")
    def skills(scope: str = "main", name: str | None = None):
        if not client.store(scope).guard.main:
            raise PermissionError("Personal skills only")
        if name:
            text = client.skill_view(name)
            return {"content": text, "tokens": tokens(text)}
        return [
            {**meta, "tokens": tokens(yaml.safe_dump(meta, allow_unicode=True))}
            for meta in client.skill_list()
        ]

    @app.post("/api/skills")
    def distill(body: Distill):
        if not client.store(body.scope).guard.main:
            raise PermissionError("Personal skills only")
        return client.skill_distill_trace(body.session_id, body.min_tool_calls)

    @app.get("/api/heartbeat")
    def timeline(scope: str = "main"):
        store = client.store(scope)
        threshold, _ = rules(store, client.config.notify_threshold)
        return {"threshold": threshold, "events": store.guard.heartbeat()}

    @app.post("/api/heartbeat")
    def heartbeat(body: Check):
        return client.heartbeat_check(body.events, body.scope)

    @app.post("/api/sessions/{session_id}/turn")
    def turn(session_id: str, body: Turn):
        if body.role not in ("user", "assistant", "tool", "system"):
            raise HTTPException(400, "Invalid role")
        return client.session(session_id, body.scope).append(**body.model_dump(exclude={"scope"}))

    @app.post("/api/sessions/{session_id}/compact")
    def compact(session_id: str, body: Flush):
        return client.compact(session_id, body.scope, body.force)

    @app.get("/api/sessions/{session_id}")
    def lineage(session_id: str, scope: str = "main", head: str | None = None):
        return client.session(session_id, scope).lineage(head)

    return app
