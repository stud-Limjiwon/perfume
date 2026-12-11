"""동일 출처 웹 UI/API. 브라우저 웹캠 프레임은 메모리에서만 처리한다."""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import json
import mimetypes
import os
from pathlib import Path
import time
from threading import Lock
from typing import Annotated

import anyio
import cv2

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config.settings import FACE_LANDMARKER_MODEL, PROJECT_ROOT
from src.landmarks import FaceLandmarkDetector
from src.web_runtime import WebRuntime
from src.web_store import SESSION_SECONDS, StoreError, WebStore, token_digest

# 한 브라우저에서 감독 탭과 응시 탭을 함께 열어도 서로 덮어쓰지 않도록 쿠키를 나눈다.
SUPERVISOR_COOKIE = "perfume_supervisor"
CANDIDATE_COOKIE = "perfume_candidate"
# 응시자에게는 부정행위 의심 정황(단계·이탈 횟수)을 보내지 않는다.
CANDIDATE_HIDDEN = (
    "auxiliary",
    "level",
    "level_label",
    "suspicious",
    "gaze",
    "seat",
    "current_kind",
    "current_out_ms",
    "criteria",
)

# Windows 레지스트리가 .js를 text/plain으로 등록한 PC가 있다. nosniff 헤더와 겹치면
# 브라우저가 app.js 실행을 거부하므로 정적 파일 MIME 타입을 고정한다.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


ExamNumber = Annotated[str, Field(pattern=r"^\d{8}$")]
CandidatePassword = Annotated[str, Field(pattern=r"^\d{6}$")]


class ExamInput(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    seconds: int = Field(ge=60, le=14400)
    candidate_password: CandidatePassword
    supervisor_password: str = Field(min_length=6, max_length=64)


class SupervisorLogin(BaseModel):
    number: ExamNumber
    password: str = Field(min_length=1, max_length=64)


class JoinInput(BaseModel):
    number: ExamNumber
    password: CandidatePassword
    name: str = Field(min_length=1, max_length=40)


def same_origin(connection):
    origin = connection.headers.get("origin")
    scheme = "https" if connection.url.scheme in ("https", "wss") else "http"
    expected = f"{scheme}://{connection.url.netloc}"
    return not origin or origin == expected


def create_app(
    data_dir=None,
    secret=None,
    detector_factory=None,
    runtime_factory=WebRuntime,
    secure_cookies=None,
):
    """테스트에서는 임시 DB와 가짜 검출기를 주입한다. 전역 생성 시 파일을 쓰지 않는다."""
    directory = Path(
        data_dir
        or os.environ.get("PERFUME_WEB_DATA_DIR", PROJECT_ROOT / "logs" / "web")
    )
    factory = detector_factory or (lambda: FaceLandmarkDetector(FACE_LANDMARKER_MODEL))
    active = set()
    failed_auth = defaultdict(deque)
    creation_requests = defaultdict(deque)
    rate_lock = Lock()
    revocations = defaultdict(set)

    def check_limit(bucket):
        now = time.monotonic()
        while bucket and bucket[0] <= now - 60:
            bucket.popleft()
        if len(bucket) >= 15:
            raise StoreError(429, "시도 횟수가 많습니다. 잠시 뒤 다시 시도하세요.")

    def authenticate(request, number, operation):
        # 정상 입장은 집계하지 않는다. 같은 공유기/IP의 응시자가 함께 입장할 수 있다.
        key = (
            request.client.host if request.client else "unknown",
            request.url.path,
            number,
        )
        with rate_lock:
            check_limit(failed_auth[key])
        try:
            result = operation()
        except StoreError as exc:
            if exc.status == 401:
                with rate_lock:
                    failed_auth[key].append(time.monotonic())
            raise
        with rate_lock:
            failed_auth.pop(key, None)
        return result

    async def receive_or_revoked(websocket, revoked, timeout):
        incoming = asyncio.create_task(websocket.receive())
        cancelled = asyncio.create_task(revoked.wait())
        try:
            done, _ = await asyncio.wait(
                (incoming, cancelled),
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                raise asyncio.TimeoutError
            if incoming in done and incoming.result()["type"] == "websocket.disconnect":
                return incoming.result()
            return None if revoked.is_set() else incoming.result()
        finally:
            for task in (incoming, cancelled):
                if not task.done():
                    task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(incoming, cancelled, return_exceptions=True)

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

    app = FastAPI(title="온라인 시험 감독 시스템", lifespan=lifespan)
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
        else:
            # 화면(HTML)과 app.js 버전이 어긋나면 버튼이 동작하지 않는다. 매번 재검증한다.
            response.headers["Cache-Control"] = "no-cache"
        return response

    def set_cookie(response, name, token):
        response.set_cookie(
            name,
            token,
            max_age=SESSION_SECONDS,
            httponly=True,
            samesite="strict",
            secure=(
                secure_cookies
                if secure_cookies is not None
                else os.environ.get("PERFUME_SECURE_COOKIES") == "1"
            ),
        )
        return response

    def supervisor(request):
        session = app.state.store.session(
            request.cookies.get(SUPERVISOR_COOKIE), "supervisor"
        )
        if not session:
            raise HTTPException(401, "시험번호와 감독관 비밀번호로 입장하세요.")
        return session

    def candidate(request):
        session = app.state.store.session(
            request.cookies.get(CANDIDATE_COOKIE), "candidate"
        )
        if not session:
            raise HTTPException(401, "시험번호와 응시 비밀번호로 입장하세요.")
        return session

    def candidate_view(attempt):
        """응시자용 응답. 정황 단계·이탈 기록은 감독관에게만 제공한다."""
        return {
            key: attempt[key]
            for key in ("id", "title", "seconds", "status", "candidate_name")
        }

    async def end_session(request, name):
        token = request.cookies.get(name)
        await anyio.to_thread.run_sync(app.state.store.end_session, token)
        for signal in tuple(revocations.get(token_digest(token), ())):
            signal.set()
        response = JSONResponse({"ok": True})
        response.delete_cookie(name)
        return response

    @app.get("/api/health")
    def health():
        return {"status": "ok", "storage": "server", "video_saved": False}

    # ── 감독하기 ──────────────────────────────────────────────
    @app.post("/api/exams", status_code=201)
    def create_exam(body: ExamInput, request: Request):
        if not body.title.strip():
            raise HTTPException(422, "시험 이름을 입력하세요.")
        host = request.client.host if request.client else "unknown"
        with rate_lock:
            check_limit(creation_requests[host])
            creation_requests[host].append(time.monotonic())
        exam, token = app.state.store.create_exam(
            body.title,
            body.seconds,
            body.candidate_password,
            body.supervisor_password,
        )
        return set_cookie(JSONResponse(exam, status_code=201), SUPERVISOR_COOKIE, token)

    @app.post("/api/supervisor/login")
    def supervisor_login(body: SupervisorLogin, request: Request):
        exam, token = authenticate(
            request,
            body.number,
            lambda: app.state.store.supervisor_login(body.number, body.password),
        )
        return set_cookie(JSONResponse(exam), SUPERVISOR_COOKIE, token)

    @app.post("/api/supervisor/logout")
    async def supervisor_logout(request: Request):
        return await end_session(request, SUPERVISOR_COOKIE)

    @app.get("/api/supervisor")
    def supervisor_overview(request: Request):
        exam_id = supervisor(request)["exam_id"]
        return {
            "exam": app.state.store.exam(exam_id),
            "attempts": app.state.store.list_attempts(exam_id),
        }

    @app.post("/api/supervisor/end")
    def end_exam(request: Request):
        return app.state.store.end_exam(supervisor(request)["exam_id"])

    @app.get("/api/supervisor/attempts/{attempt_id}")
    def attempt_detail(attempt_id: str, request: Request):
        return app.state.store.detail(attempt_id, supervisor(request)["exam_id"])

    @app.get("/api/supervisor/chains.txt")
    def chain_report(request: Request):
        exam_id = supervisor(request)["exam_id"]
        number = app.state.store.exam(exam_id)["number"]
        return PlainTextResponse(
            app.state.store.chain_report(exam_id),
            headers={
                "Content-Disposition": f'attachment; filename="perfume-{number}-chains.txt"'
            },
        )

    # ── 응시하기 ──────────────────────────────────────────────
    @app.post("/api/candidate/join", status_code=201)
    def join(body: JoinInput, request: Request):
        attempt, token = authenticate(
            request,
            body.number,
            lambda: app.state.store.join(body.number, body.password, body.name),
        )
        return set_cookie(
            JSONResponse(candidate_view(attempt), status_code=201),
            CANDIDATE_COOKIE,
            token,
        )

    @app.get("/api/candidate")
    def candidate_status(request: Request):
        return candidate_view(app.state.store.attempt(candidate(request)["attempt_id"]))

    @app.post("/api/candidate/logout")
    async def candidate_logout(request: Request):
        return await end_session(request, CANDIDATE_COOKIE)

    @app.websocket("/ws/attempts/{attempt_id}")
    async def stream(websocket: WebSocket, attempt_id: str):
        if not websocket.headers.get("origin") or not same_origin(websocket):
            await websocket.close(code=1008)
            return
        token = websocket.cookies.get(CANDIDATE_COOKIE)
        session = app.state.store.session(token, "candidate")
        if not session or session["attempt_id"] != attempt_id:
            await websocket.close(code=1008)
            return
        try:
            attempt = app.state.store.attempt(attempt_id)
            if attempt["status"] != "preparing" or attempt_id in active:
                raise StoreError(409, "다른 연결에서 응시 중이거나 종료한 기록입니다.")
            if len(active) >= 6:
                raise StoreError(503, "동시 처리 한도입니다. 잠시 뒤 다시 시도하세요.")
        except StoreError:
            await websocket.close(code=1008)
            return

        def visible(state):
            return {k: v for k, v in state.items() if k not in CANDIDATE_HIDDEN}

        active.add(attempt_id)
        runtime = None
        revoked = asyncio.Event()
        token_key = token_digest(token)
        revocations[token_key].add(revoked)
        try:
            await websocket.accept()
            runtime = await anyio.to_thread.run_sync(
                runtime_factory, app.state.store, attempt, app.state.detector_factory
            )
            if revoked.is_set() or not app.state.store.session(token, "candidate"):
                await websocket.close(code=1008)
                return
            await websocket.send_json(visible(runtime.status()))
            while True:
                remaining = session["expires"] - time.time()
                if remaining <= 0:
                    await anyio.to_thread.run_sync(runtime.finish, "session_expired")
                    await websocket.close(code=1008)
                    break
                message = await receive_or_revoked(
                    websocket, revoked, min(8, remaining)
                )
                if message is not None and message["type"] == "websocket.disconnect":
                    break
                current = app.state.store.session(token, "candidate")
                if (
                    message is None
                    or revoked.is_set()
                    or not current
                    or current["attempt_id"] != attempt_id
                ):
                    await anyio.to_thread.run_sync(runtime.finish, "session_revoked")
                    await websocket.close(code=1008)
                    break
                session = current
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
                await websocket.send_json(visible(state))
                if state["phase"] == "finished":
                    await websocket.close(code=1000)
                    break
        except asyncio.TimeoutError:
            if runtime:
                reason = (
                    "session_expired"
                    if time.time() >= session["expires"]
                    else "frame_timeout"
                )
                await anyio.to_thread.run_sync(runtime.finish, reason)
            await websocket.close(
                code=1008 if time.time() >= session["expires"] else 1001
            )
        except (ValueError, RuntimeError, OSError, StoreError, cv2.error) as exc:
            await websocket.send_json({"type": "error", "detail": str(exc)})
            await websocket.close(code=1011)
        except WebSocketDisconnect:
            pass
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    if runtime:
                        await anyio.to_thread.run_sync(runtime.close)
                finally:
                    active.discard(attempt_id)
                    revocations[token_key].discard(revoked)
                    if not revocations[token_key]:
                        revocations.pop(token_key, None)

    static = PROJECT_ROOT / "web"
    app.mount("/assets", StaticFiles(directory=static, check_dir=False), name="assets")

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    return app


app = create_app()
