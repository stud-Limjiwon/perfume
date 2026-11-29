"""웹 인증·역할·실제 프레임 경로·연결 수명과 저장 무결성 검증."""

import json
from types import SimpleNamespace

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from src.attention_detection import (
    DetectionCriteria,
    DetectionSummary,
    FocusZone,
    KindSummary,
)
from src.web_app import create_app
from src.web_runtime import WebRuntime, risk_level
from src.web_store import WebStore
from tests.test_features_calibration import face

PASSWORD = "test-password-123"
ORIGIN = {"origin": "http://testserver"}


class FakeDetector:
    def __init__(self):
        self.closed = False

    def detect(self, frame, _timestamp):
        value = int(frame[0, 0, 0])
        points = [] if value == 0 else [face((0.95 if value > 180 else 0.5, 0.5))]
        return SimpleNamespace(face_landmarks=points)

    def close(self):
        self.closed = True


class FastCalibrator:
    targets = ((0.5, 0.5),) * 5

    def __init__(self):
        self.index = 0
        self.retries = 0

    @property
    def done(self):
        return self.index >= 5

    @property
    def target(self):
        return None if self.done else self.targets[self.index]

    @property
    def progress(self):
        return 0.5

    def add(self, sample):
        if sample.x is not None:
            self.index += 1

    def zone(self):
        return FocusZone(0.3, 0.7, 0.3, 0.7)


def jpeg(value=100):
    ok, data = cv2.imencode(".jpg", np.full((120, 160, 3), value, np.uint8))
    assert ok
    return data.tobytes()


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setattr("src.web_runtime.Calibrator", FastCalibrator)
    created = []
    ticks = [0]

    def clock():
        ticks[0] += 500_000_000
        return ticks[0]

    def detector():
        engine = FakeDetector()
        created.append(engine)
        return engine

    def runtime(store, attempt, factory):
        return WebRuntime(store, attempt, factory, clock=clock)

    app = create_app(
        tmp_path / "server",
        secret=b"k" * 32,
        detector_factory=detector,
        runtime_factory=runtime,
    )
    with TestClient(app) as client:
        yield client, app, created


def signup(client, username="candidate1", role="candidate"):
    response = client.post(
        "/api/auth/register",
        json=dict(
            username=username, password=PASSWORD, name=f"{username} 이름", role=role
        ),
    )
    assert response.status_code == 201, response.text
    login(client, username)
    return response.json()


def login(client, username):
    response = client.post(
        "/api/auth/login", json=dict(username=username, password=PASSWORD)
    )
    assert response.status_code == 200, response.text
    return response


def prepare(ws):
    assert ws.receive_json()["phase"] == "calibrating"
    for _ in range(5):
        ws.send_bytes(jpeg())
        result = ws.receive_json()
    assert result["phase"] == "ready"
    return result


def test_static_and_health(web):
    client, _, _ = web
    assert client.get("/").status_code == 200
    assert "perfume" in client.get("/").text
    assert client.get("/assets/app.js").status_code == 200
    assert client.get("/api/health").json()["video_saved"] is False
    assert client.get("/api/attempts").status_code == 401


def test_account_cookie_and_logout(web):
    client, app, _ = web
    user = signup(client)
    assert user["role"] == "candidate"
    response = login(client, "candidate1")
    assert "HttpOnly" in response.headers["set-cookie"]
    assert "SameSite=strict" in response.headers["set-cookie"]
    assert client.get("/api/auth/me").json()["id"] == user["id"]
    with app.state.store.connect() as con:
        stored = con.execute("SELECT password FROM users").fetchone()[0]
    assert PASSWORD not in stored
    client.post("/api/auth/logout")
    assert client.get("/api/auth/me").status_code == 401


def test_wrong_password_and_duplicate_account(web):
    client, _, _ = web
    signup(client)
    assert (
        client.post(
            "/api/auth/login",
            json=dict(username="candidate1", password="wrong-password"),
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/auth/register",
            json=dict(
                username="candidate1", password=PASSWORD, name="이름", role="candidate"
            ),
        ).status_code
        == 409
    )
    assert (
        client.post(
            "/api/auth/register",
            json=dict(username="badrole", password=PASSWORD, name="이름", role="admin"),
        ).status_code
        == 422
    )


def test_roles_exams_join_and_privacy(web):
    client, _, _ = web
    signup(client, "teacher1", "supervisor")
    exam = client.post(
        "/api/exams", json=dict(title="자동 시험", seconds=60, mode="auto")
    ).json()
    assert len(exam["code"]) == 8
    assert client.post("/api/attempts", json={}).status_code == 403
    signup(client)
    assert (
        client.post("/api/exams", json=dict(title="금지", seconds=60)).status_code
        == 403
    )
    attempt = client.post("/api/attempts", json=dict(code=exam["code"])).json()
    assert attempt["mode"] == "auto"
    assert attempt["seconds"] == 60
    signup(client, "stranger1")
    assert client.get(f"/api/attempts/{attempt['id']}").status_code == 404
    assert client.get(f"/api/attempts/{attempt['id']}/export").status_code == 404
    assert client.get("/api/attempts").json() == []
    signup(client, "teacher2", "supervisor")
    assert client.get(f"/api/attempts/{attempt['id']}").status_code == 404
    assert client.post(f"/api/exams/{exam['id']}/close").status_code == 404
    login(client, "teacher1")
    assert client.get(f"/api/attempts/{attempt['id']}").status_code == 200
    assert client.post(f"/api/exams/{exam['id']}/close").status_code == 200
    login(client, "candidate1")
    assert client.post("/api/attempts", json=dict(code=exam["code"])).status_code == 404


def test_websocket_requires_auth_origin_and_owner(web):
    client, _, _ = web
    signup(client)
    attempt = client.post("/api/attempts", json={}).json()
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(
            f"/ws/attempts/{attempt['id']}",
            headers={"origin": "https://attacker.invalid"},
        ),
    ):
        pass
    signup(client, "stranger1")
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(f"/ws/attempts/{attempt['id']}", headers=ORIGIN),
    ):
        pass
    client.post("/api/auth/logout")
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(f"/ws/attempts/{attempt['id']}", headers=ORIGIN),
    ):
        pass


def test_csrf_origin_is_rejected(web):
    client, _, _ = web
    signup(client)
    assert (
        client.post(
            "/api/attempts", json={}, headers={"origin": "https://attacker.invalid"}
        ).status_code
        == 403
    )


def test_practice_calibrate_recalibrate_start_and_finish(web):
    client, _, created = web
    signup(client)
    attempt = client.post("/api/attempts", json=dict(seconds=60)).json()
    assert attempt["mode"] == "practice"
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        ready = prepare(ws)
        assert ready["zone"]["x_min"] == 0.3
        ws.send_json({"type": "recalibrate"})
        assert ws.receive_json()["phase"] == "calibrating"
        for _ in range(5):
            ws.send_bytes(jpeg())
            result = ws.receive_json()
        assert result["phase"] == "ready"
        ws.send_json({"type": "start"})
        assert ws.receive_json()["phase"] == "exam"
        for _ in range(4):
            ws.send_bytes(jpeg(220))
            ws.receive_json()
        ws.send_bytes(jpeg())
        assert ws.receive_json()["gaze"]["count"] == 1
        ws.send_json({"type": "finish"})
        assert ws.receive_json()["phase"] == "finished"
    assert created[0].closed
    detail = client.get(f"/api/attempts/{attempt['id']}").json()
    assert detail["status"] == "finished"
    assert detail["integrity"] == dict(valid=True, complete=True, problems=[])
    assert [entry["payload"]["kind"] for entry in detail["events"]] == [
        "session_started",
        "gaze",
    ]
    exported = client.get(f"/api/attempts/{attempt['id']}/export")
    assert "attachment" in exported.headers["content-disposition"]
    assert "password" not in exported.text
    assert "secret" not in exported.text


def test_disconnect_is_separate_from_seat_departure(web):
    client, app, created = web
    signup(client)
    attempt = client.post("/api/attempts", json={}).json()
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        prepare(ws)
        ws.send_json({"type": "start"})
        ws.receive_json()
    assert created[0].closed
    detail = client.get(f"/api/attempts/{attempt['id']}").json()
    assert detail["status"] == "interrupted"
    assert detail["integrity"]["valid"]
    assert detail["events"][-1]["payload"]["kind"] == "connection_lost"
    assert not any(e["payload"]["kind"] == "seat" for e in detail["events"])
    assert attempt["id"] not in app.state.active


def test_invalid_frame_returns_error_and_releases_model(web):
    client, app, created = web
    signup(client)
    attempt = client.post("/api/attempts", json={}).json()
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        ws.receive_json()
        ws.send_bytes(b"invalid JPEG")
        assert ws.receive_json()["type"] == "error"
    assert created[0].closed
    assert not app.state.active


def test_cannot_start_before_calibration(web):
    client, _, _ = web
    signup(client)
    attempt = client.post("/api/attempts", json={}).json()
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        ws.receive_json()
        ws.send_json({"type": "start"})
        assert ws.receive_json()["type"] == "error"


def test_chain_detects_edit_and_tail_deletion(web):
    client, app, _ = web
    user = signup(client)
    store = app.state.store
    attempt = store.create_attempt(user)
    store.append(
        attempt["id"], dict(kind="gaze", start_ms=0, end_ms=2000, duration_ms=2000)
    )
    store.append(
        attempt["id"], dict(kind="seat", start_ms=3000, end_ms=5000, duration_ms=2000)
    )
    store.finalize(attempt["id"], dict(level="notice"), "submitted")
    assert store.detail(user, attempt["id"])["integrity"]["valid"]
    with store.connect() as con:
        con.execute(
            "UPDATE audit_events SET payload=? WHERE attempt_id=? AND seq=1",
            (json.dumps(dict(seq=1, kind="gaze", duration_ms=1)), attempt["id"]),
        )
    assert not store.detail(user, attempt["id"])["integrity"]["valid"]
    with store.connect() as con:
        con.execute(
            "DELETE FROM audit_events WHERE attempt_id=? AND seq=2", (attempt["id"],)
        )
    assert not store.detail(user, attempt["id"])["integrity"]["valid"]


@pytest.mark.parametrize(
    "count,total,current,expected",
    [
        (0, 0, None, "normal"),
        (1, 2000, None, "notice"),
        (0, 0, "gaze", "notice"),
        (5, 0, None, "review"),
        (0, 30000, None, "review"),
        (10, 0, None, "high"),
        (0, 60000, None, "high"),
    ],
)
def test_risk_levels_explain_thresholds(count, total, current, expected):
    criteria = DetectionCriteria()
    summary = DetectionSummary(
        KindSummary(count, total, criteria), KindSummary(0, 0, criteria), current, 100
    )
    assert risk_level(summary) == expected


def test_server_restart_and_secret_persistence(tmp_path):
    directory = tmp_path / "server"
    store = WebStore(directory)
    user = store.register("candidate1", "응시자", PASSWORD, "candidate")
    attempt = store.create_attempt(user)
    store.append(attempt["id"], dict(kind="session_started", start_ms=0))
    store.set_live(attempt["id"], "active", {})
    second = WebStore(directory)
    assert second.detail(user, attempt["id"])["integrity"]["valid"]
    app = create_app(directory)
    with TestClient(app):
        record = app.state.store.detail(user, attempt["id"])
    assert record["status"] == "interrupted"
    assert record["integrity"]["valid"]
    assert record["footer"]["reason"] == "server_restarted"


def test_duplicate_connection_is_rejected_without_closing_owner(web):
    client, _, engines = web
    signup(client)
    attempt = client.post("/api/attempts", json={}).json()
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        ws.receive_json()
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(f"/ws/attempts/{attempt['id']}", headers=ORIGIN),
        ):
            pass
        ws.send_bytes(jpeg())
        assert ws.receive_json()["type"] == "state"
    assert len(engines) == 1 and engines[0].closed


def test_recalibration_during_exam_is_rejected(web):
    client, _, engines = web
    signup(client)
    attempt = client.post("/api/attempts", json={}).json()
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        prepare(ws)
        ws.send_json({"type": "start"})
        ws.receive_json()
        ws.send_json({"type": "recalibrate"})
        assert ws.receive_json()["type"] == "error"
    assert engines[0].closed


def test_time_limit_finishes_without_supervisor(web):
    client, _, engines = web
    signup(client)
    attempt = client.post("/api/attempts", json=dict(seconds=30)).json()
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        prepare(ws)
        ws.send_json({"type": "start"})
        ws.receive_json()
        for _ in range(65):
            ws.send_bytes(jpeg())
            reply = ws.receive_json()
            if reply["phase"] == "finished":
                break
        else:
            pytest.fail("Time limit did not finish the exam")
    record = client.get(f"/api/attempts/{attempt['id']}").json()
    assert record["footer"]["reason"] == "time_limit"
    assert record["integrity"]["valid"]
    assert engines[0].closed


def test_malformed_record_reports_integrity_error(web):
    client, app, _ = web
    user = signup(client)
    attempt = app.state.store.create_attempt(user)
    app.state.store.append(attempt["id"], dict(kind="gaze", duration_ms=2000))
    app.state.store.finalize(attempt["id"], dict(level="notice"), "submitted")
    with app.state.store.connect() as con:
        con.execute(
            "UPDATE audit_events SET payload='broken json' WHERE attempt_id=?",
            (attempt["id"],),
        )
    response = client.get(f"/api/attempts/{attempt['id']}")
    assert response.status_code == 200
    assert not response.json()["integrity"]["valid"]
    assert "JSON" in " ".join(response.json()["integrity"]["problems"])


@pytest.mark.parametrize(
    "extension,shape", [(".png", (120, 160, 3)), (".jpg", (800, 2000, 3))]
)
def test_image_header_limits_before_native_decode(web, extension, shape):
    client, _, engines = web
    signup(client)
    attempt = client.post("/api/attempts", json={}).json()
    _, encoded = cv2.imencode(extension, np.zeros(shape, np.uint8))
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        ws.receive_json()
        ws.send_bytes(encoded.tobytes())
        assert ws.receive_json()["type"] == "error"
    assert engines[0].closed


def test_restart_finalizes_start_record_before_live_snapshot(tmp_path):
    directory = tmp_path / "server"
    store = WebStore(directory)
    user = store.register("candidate1", "응시자", PASSWORD, "candidate")
    attempt = store.create_attempt(user)
    store.append(attempt["id"], dict(kind="session_started", start_ms=0))
    app = create_app(directory)
    with TestClient(app):
        record = app.state.store.detail(user, attempt["id"])
    assert record["status"] == "interrupted"
    assert record["integrity"]["valid"]


@pytest.mark.parametrize("target", ["header", "event"])
def test_non_hex_chain_corruption_is_reported_without_crashing(web, target):
    client, app, _ = web
    user = signup(client)
    attempt = app.state.store.create_attempt(user)
    app.state.store.append(attempt["id"], dict(kind="gaze", duration_ms=2000))
    app.state.store.finalize(attempt["id"], dict(level="notice"), "submitted")
    with app.state.store.connect() as con:
        if target == "header":
            con.execute(
                "UPDATE attempts SET header_chain='not-a-hex-chain' WHERE id=?",
                (attempt["id"],),
            )
        else:
            con.execute(
                "UPDATE audit_events SET chain='not-a-hex-chain' WHERE attempt_id=?",
                (attempt["id"],),
            )
    response = client.get(f"/api/attempts/{attempt['id']}")
    assert response.status_code == 200
    assert not response.json()["integrity"]["valid"]
