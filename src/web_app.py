"""동일 출처 웹 UI/API. 브라우저 웹캠 프레임은 메모리에서만 처리한다."""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import time
from typing import Literal

import anyio
import cv2

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config.settings import FACE_LANDMARKER_MODEL, PROJECT_ROOT
from src.landmarks import FaceLandmarkDetector
from src.web_runtime import WebRuntime
from src.web_store import StoreError, WebStore

COOKIE_NAME = "perfume_session"


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=40, pattern=r"^[a-zA-Z0-9_.-]+$")
    password: str = Field(min_length=10, max_length=128)


class Registration(Credentials):
    name: str = Field(min_length=1, max_length=60)
    role: Literal["candidate", "supervisor"]


class ExamInput(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    seconds: int = Field(ge=30, le=14400)
    mode: Literal["auto", "live"] = "auto"


class AttemptInput(BaseModel):
    code: str | None = Field(
        default=None, min_length=8, max_length=8, pattern=r"^[A-Fa-f0-9]{8}$"
    )
    seconds: int = Field(default=300, ge=30, le=14400)


def same_origin(connection):
    origin = connection.headers.get("origin")
    scheme = "https" if connection.url.scheme in ("https", "wss") else "http"
    expected = f"{scheme}://{connection.url.netloc}"
    return not origin or origin == expected


def create_app(
    data_dir=None, secret=None, detector_factory=None, runtime_factory=WebRuntime
):
    """테스트에서는 임시 DB와 가짜 검출기를 주입한다. 전역 생성 시 파일을 쓰지 않는다."""
    directory = Path(
        data_dir
        or os.environ.get("PERFUME_WEB_DATA_DIR", PROJECT_ROOT / "logs" / "web")
    )
    factory = detector_factory or (lambda: FaceLandmarkDetector(FACE_LANDMARKER_MODEL))
    active = set()
    auth_requests = defaultdict(deque)

    @asynccontextmanager
    async def lifespan(app):
        app.state.store = WebStore(directory, secret)
        # In-memory VIDEO states cannot survive restart; record interrupted sessions explicitly.
        with app.state.store.connect() as con:
            orphaned = list(
                con.execute(
                    "SELECT a.id FROM attempts a WHERE a.footer IS NULL AND (a.status='active' OR EXISTS (SELECT 1 FROM audit_events e WHERE e.attempt_id=a.id))"
                )
            )
        for row in orphaned:
            app.state.store.append(
                row["id"],
                dict(kind="connection_lost", start_ms=0, reason="server_restarted"),
            )
            app.state.store.finalize(
                row["id"],
                dict(
                    level="review",
                    level_label="검토 필요",
                    note="서버 재시작으로 측정 중단",
                ),
                "server_restarted",
            )
        yield

    app = FastAPI(title="Perfume Exam", lifespan=lifespan)
    app.state.active = active
    app.state.detector_factory = factory

    @app.exception_handler(StoreError)
    async def store_error(_request, exc):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status)

    @app.middleware("http")
    async def protect(request, call_next):
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and not same_origin(
            request
        ):
            return JSONResponse(
                {"detail": "다른 사이트에서 보낸 요청은 허용하지 않습니다."},
                status_code=403,
            )
        if (
            request.url.path in ("/api/auth/login", "/api/auth/register")
            and request.method == "POST"
        ):
            now = time.monotonic()
            bucket = auth_requests[request.client.host if request.client else "unknown"]
            while bucket and bucket[0] < now - 60:
                bucket.popleft()
            if len(bucket) >= 15:
                return JSONResponse(
                    {"detail": "잠시 뒤 다시 시도하세요."}, status_code=429
                )
            bucket.append(now)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Permissions-Policy"] = "camera=(self), microphone=()"
        ws_scheme = "wss" if request.url.scheme == "https" else "ws"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self' "
            + f"{ws_scheme}://{request.url.netloc}; frame-ancestors 'none'"
        )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def current(request):
        user = app.state.store.user_for_token(request.cookies.get(COOKIE_NAME))
        if not user:
            raise HTTPException(401, "로그인이 필요합니다.")
        return user

    @app.get("/api/health")
    def health():
        return {"status": "ok", "storage": "server", "video_saved": False}

    @app.post("/api/auth/register", status_code=201)
    def register(body: Registration):
        return app.state.store.register(
            body.username, body.name, body.password, body.role
        )

    @app.post("/api/auth/login")
    def login(body: Credentials):
        user, token = app.state.store.login(body.username, body.password)
        response = JSONResponse(user)
        response.set_cookie(
            COOKIE_NAME,
            token,
            max_age=43200,
            httponly=True,
            samesite="strict",
            secure=os.environ.get("PERFUME_SECURE_COOKIES") == "1",
        )
        return response

    @app.post("/api/auth/logout")
    def logout(request: Request):
        app.state.store.logout(request.cookies.get(COOKIE_NAME))
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE_NAME)
        return response

    @app.get("/api/auth/me")
    def me(request: Request):
        return current(request)

    @app.get("/api/exams")
    def exams(request: Request):
        return app.state.store.list_exams(current(request))

    @app.post("/api/exams", status_code=201)
    def create_exam(body: ExamInput, request: Request):
        if not body.title.strip():
            raise HTTPException(422, "시험 이름을 입력하세요.")
        return app.state.store.create_exam(
            current(request), body.title, body.seconds, body.mode
        )

    @app.post("/api/exams/{exam_id}/close")
    def close_exam(exam_id: str, request: Request):
        app.state.store.close_exam(current(request), exam_id)
        return {"ok": True}

    @app.get("/api/attempts")
    def attempts(request: Request):
        return app.state.store.list_attempts(current(request))

    @app.post("/api/attempts", status_code=201)
    def create_attempt(body: AttemptInput, request: Request):
        return app.state.store.create_attempt(current(request), body.code, body.seconds)

    @app.get("/api/attempts/{attempt_id}")
    def detail(attempt_id: str, request: Request):
        return app.state.store.detail(current(request), attempt_id)

    @app.get("/api/attempts/{attempt_id}/export")
    def export(attempt_id: str, request: Request):
        record = app.state.store.detail(current(request), attempt_id)
        return JSONResponse(
            record,
            headers={
                "Content-Disposition": f'attachment; filename="perfume-{attempt_id}.json"'
            },
        )

    @app.websocket("/ws/attempts/{attempt_id}")
    async def stream(websocket: WebSocket, attempt_id: str):
        if not websocket.headers.get("origin") or not same_origin(websocket):
            await websocket.close(code=1008)
            return
        user = app.state.store.user_for_token(websocket.cookies.get(COOKIE_NAME))
        if not user:
            await websocket.close(code=1008)
            return
        try:
            attempt = app.state.store.attempt(user, attempt_id)
            if (
                user["id"] != attempt["candidate_id"]
                or attempt["status"] != "preparing"
                or attempt_id in active
            ):
                raise StoreError(409, "다른 연결에서 응시 중이거나 종료한 기록입니다.")
            if len(active) >= 6:
                raise StoreError(503, "동시 처리 한도입니다. 잠시 뒤 다시 시도하세요.")
        except StoreError:
            await websocket.close(code=1008)
            return
        active.add(attempt_id)
        runtime = None
        await websocket.accept()
        try:
            runtime = await anyio.to_thread.run_sync(
                runtime_factory, app.state.store, attempt, app.state.detector_factory
            )
            await websocket.send_json(runtime.status())
            while True:
                message = await asyncio.wait_for(websocket.receive(), timeout=8)
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    state = await anyio.to_thread.run_sync(
                        runtime.process, message["bytes"]
                    )
                elif message.get("text") is not None:
                    if len(message["text"]) > 2048:
                        raise ValueError("명령 크기 제한을 넘었습니다.")
                    command = json.loads(message["text"])
                    if not isinstance(command, dict):
                        raise ValueError("명령은 JSON 객체여야 합니다.")
                    kind = command.get("type")
                    if kind == "start":
                        state = await anyio.to_thread.run_sync(runtime.start)
                    elif kind == "recalibrate":
                        state = await anyio.to_thread.run_sync(runtime.recalibrate)
                    elif kind == "finish":
                        state = await anyio.to_thread.run_sync(runtime.finish)
                    else:
                        raise ValueError("알 수 없는 명령입니다.")
                else:
                    continue
                await websocket.send_json(state)
                if state["phase"] == "finished":
                    await websocket.close(code=1000)
                    break
        except (ValueError, RuntimeError, OSError, StoreError, cv2.error) as exc:
            await websocket.send_json({"type": "error", "detail": str(exc)})
            await websocket.close(code=1011)
        except (WebSocketDisconnect, asyncio.TimeoutError):
            pass
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    if runtime:
                        await anyio.to_thread.run_sync(runtime.close)
                finally:
                    active.discard(attempt_id)

    static = PROJECT_ROOT / "web"
    app.mount("/assets", StaticFiles(directory=static, check_dir=False), name="assets")

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    return app


app = create_app()
