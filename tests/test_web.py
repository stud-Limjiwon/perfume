"""계정 없는 시험 입장·감독/응시 권한·실제 프레임 경로·연결 수명과 저장 무결성 검증."""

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
from tests.test_oculomotor import full_face

CANDIDATE_PW = "123456"
SUPERVISOR_PW = "supervisor-pw"
ORIGIN = {"origin": "http://testserver"}


class FakeDetector:
    def __init__(self):
        self.closed = False

    def detect(self, frame, _timestamp):
        value = int(frame[0, 0, 0])
        points = (
            []
            if value == 0
            else [
                full_face(
                    iris=(0.95 if value > 180 else 0.5, 0.5),
                    opening=0.02 if value == 50 else 0.3,
                    yaw=40 if value == 150 else 0,
                )
            ]
        )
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


def create_exam(client, seconds=60, candidate_pw=CANDIDATE_PW):
    response = client.post(
        "/api/exams",
        json=dict(
            title="중간고사",
            seconds=seconds,
            candidate_password=candidate_pw,
            supervisor_password=SUPERVISOR_PW,
        ),
    )
    assert response.status_code == 201, response.text
    return response.json()


def join(client, exam, name="응시자1"):
    response = client.post(
        "/api/candidate/join",
        json=dict(number=exam["number"], password=CANDIDATE_PW, name=name),
    )
    assert response.status_code == 201, response.text
    return response.json()


def exam_and_attempt(client, seconds=60):
    exam = create_exam(client, seconds)
    return exam, join(client, exam)


def supervisor_detail(client, attempt):
    response = client.get(f"/api/supervisor/attempts/{attempt['id']}")
    assert response.status_code == 200, response.text
    return response.json()


def store_attempt(app):
    store = app.state.store
    exam, _ = store.create_exam("시험", 60, CANDIDATE_PW, SUPERVISOR_PW)
    attempt, _ = store.join(exam["number"], CANDIDATE_PW, "응시자")
    return store, exam, attempt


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
    assert "온라인 시험 감독 시스템" in client.get("/").text
    script = client.get("/assets/app.js")
    assert script.status_code == 200
    # nosniff 상태에서 text/plain이면 브라우저가 스크립트를 실행하지 않는다.
    assert "javascript" in script.headers["content-type"]
    # 예전 app.js가 캐시에 남아 새 HTML과 어긋나지 않도록 재검증을 강제한다.
    assert script.headers["cache-control"] == "no-cache"
    assert client.get("/").headers["cache-control"] == "no-cache"
    assert (
        client.get("/assets/styles.css").headers["content-type"].startswith("text/css")
    )
    assert client.get("/api/health").json()["video_saved"] is False
    assert client.get("/api/supervisor").status_code == 401
    assert client.get("/api/candidate").status_code == 401
    # 계정 API는 더 이상 없다.
    assert client.post("/api/auth/register", json={}).status_code in (404, 405)


def test_create_exam_issues_number_and_supervisor_cookie(web):
    client, app, _ = web
    response = client.post(
        "/api/exams",
        json=dict(
            title="중간고사",
            seconds=600,
            candidate_password=CANDIDATE_PW,
            supervisor_password=SUPERVISOR_PW,
        ),
    )
    assert response.status_code == 201
    exam = response.json()
    assert len(exam["number"]) == 8 and exam["number"].isdigit()
    cookie = response.headers["set-cookie"]
    assert "perfume_supervisor=" in cookie
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie
    assert "password" not in json.dumps(exam)
    overview = client.get("/api/supervisor").json()
    assert overview["exam"]["number"] == exam["number"]
    assert overview["attempts"] == []
    with app.state.store.connect() as con:
        stored = con.execute(
            "SELECT candidate_password, supervisor_password FROM exams"
        ).fetchone()
    assert CANDIDATE_PW not in stored[0] and SUPERVISOR_PW not in stored[1]


@pytest.mark.parametrize(
    "candidate_pw,supervisor_pw",
    [
        ("12345", SUPERVISOR_PW),  # 6자리 아님
        ("12345a", SUPERVISOR_PW),  # 숫자 아님
        (CANDIDATE_PW, "short"),  # 감독관 비밀번호 6자 미만
        (CANDIDATE_PW, CANDIDATE_PW),  # 두 비밀번호가 같음
    ],
)
def test_exam_password_rules(web, candidate_pw, supervisor_pw):
    client, _, _ = web
    response = client.post(
        "/api/exams",
        json=dict(
            title="시험",
            seconds=600,
            candidate_password=candidate_pw,
            supervisor_password=supervisor_pw,
        ),
    )
    assert response.status_code == 422


def test_supervisor_reenters_with_number_and_password(web):
    client, _, _ = web
    exam = create_exam(client)
    client.post("/api/supervisor/logout")
    assert client.get("/api/supervisor").status_code == 401
    wrong = client.post(
        "/api/supervisor/login", json=dict(number=exam["number"], password="nope")
    )
    assert wrong.status_code == 401
    # 응시 비밀번호로는 감독 화면에 들어갈 수 없다.
    assert (
        client.post(
            "/api/supervisor/login",
            json=dict(number=exam["number"], password=CANDIDATE_PW),
        ).status_code
        == 401
    )
    ok = client.post(
        "/api/supervisor/login",
        json=dict(number=exam["number"], password=SUPERVISOR_PW),
    )
    assert ok.status_code == 200
    assert client.get("/api/supervisor").json()["exam"]["id"] == exam["id"]


def test_candidate_join_rules_and_hidden_results(web):
    client, _, _ = web
    exam = create_exam(client)
    bad = client.post(
        "/api/candidate/join",
        json=dict(number=exam["number"], password="000000", name="홍길동"),
    )
    assert bad.status_code == 401
    missing = client.post(
        "/api/candidate/join",
        json=dict(number="00000000", password=CANDIDATE_PW, name="홍길동"),
    )
    assert missing.status_code == 401
    assert bad.json()["detail"] == missing.json()["detail"]
    assert (
        client.post(
            "/api/candidate/join",
            json=dict(number=exam["number"], password=CANDIDATE_PW, name="  "),
        ).status_code
        == 422
    )
    attempt = join(client, exam, "홍길동")
    assert attempt["candidate_name"] == "홍길동"
    assert attempt["seconds"] == 60
    assert "live" not in attempt
    assert client.get("/api/candidate").json()["status"] == "preparing"
    # 응시자 쿠키로는 감독 기록에 접근할 수 없다.
    client.cookies.delete("perfume_supervisor")
    assert client.get(f"/api/supervisor/attempts/{attempt['id']}").status_code == 401
    assert client.get("/api/supervisor/chains.txt").status_code == 401


def test_supervisor_cannot_see_other_exam(web):
    client, app, _ = web
    first, attempt = exam_and_attempt(client)
    create_exam(client)  # 감독 쿠키가 두 번째 시험으로 바뀐다.
    assert client.get(f"/api/supervisor/attempts/{attempt['id']}").status_code == 404
    assert client.get("/api/supervisor").json()["attempts"] == []
    client.post(
        "/api/supervisor/login",
        json=dict(number=first["number"], password=SUPERVISOR_PW),
    )
    assert supervisor_detail(client, attempt)["candidate_name"] == "응시자1"


def test_end_exam_blocks_new_candidates(web):
    client, _, _ = web
    exam = create_exam(client)
    ended = client.post("/api/supervisor/end").json()
    assert ended["accepting"] == 0 and ended["ended"]
    response = client.post(
        "/api/candidate/join",
        json=dict(number=exam["number"], password=CANDIDATE_PW, name="지각생"),
    )
    assert response.status_code == 403


def test_websocket_requires_candidate_session_origin_and_owner(web):
    client, app, _ = web
    exam, attempt = exam_and_attempt(client)
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(
            f"/ws/attempts/{attempt['id']}",
            headers={"origin": "https://attacker.invalid"},
        ),
    ):
        pass
    other = TestClient(app)
    join(other, exam, "다른 응시자")
    with (
        pytest.raises(WebSocketDisconnect),
        other.websocket_connect(f"/ws/attempts/{attempt['id']}", headers=ORIGIN),
    ):
        pass
    client.post("/api/candidate/logout")
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(f"/ws/attempts/{attempt['id']}", headers=ORIGIN),
    ):
        pass


def test_csrf_origin_is_rejected(web):
    client, _, _ = web
    exam = create_exam(client)
    assert (
        client.post(
            "/api/candidate/join",
            json=dict(number=exam["number"], password=CANDIDATE_PW, name="이름"),
            headers={"origin": "https://attacker.invalid"},
        ).status_code
        == 403
    )


def test_calibrate_recalibrate_start_finish_and_chain_report(web):
    client, _, created = web
    exam, attempt = exam_and_attempt(client)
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
            reply = ws.receive_json()
            # 응시자에게는 이탈 정황·단계를 보내지 않는다.
            assert not {"level", "gaze", "seat", "current_kind"} & reply.keys()
        ws.send_bytes(jpeg())
        ws.receive_json()
        ws.send_json({"type": "finish"})
        finished = ws.receive_json()
        assert finished["phase"] == "finished"
        assert "level" not in finished
    assert created[0].closed
    candidate = client.get("/api/candidate").json()
    assert candidate["status"] == "finished"
    assert "live" not in candidate
    detail = supervisor_detail(client, attempt)
    assert detail["status"] == "finished"
    assert detail["live"]["gaze"]["count"] == 1
    assert detail["integrity"] == dict(valid=True, complete=True, problems=[])
    assert [entry["payload"]["kind"] for entry in detail["events"]] == [
        "session_started",
        "gaze",
    ]
    report = client.get("/api/supervisor/chains.txt")
    assert report.status_code == 200
    assert report.headers["content-type"].startswith("text/plain")
    assert (
        f"perfume-{exam['number']}-chains.txt" in report.headers["content-disposition"]
    )
    text = report.text
    assert exam["number"] in text and "응시자1" in text
    assert detail["header_chain"] in text
    assert detail["events"][1]["chain"] in text
    assert detail["final_chain"] in text
    assert "서버 검증: 통과" in text
    assert SUPERVISOR_PW not in text and CANDIDATE_PW not in text
    assert "pbkdf2" not in text


def test_risk_group_is_sorted_first(web):
    client, app, _ = web
    store, exam, calm = store_attempt(app)
    risky, _ = store.join(exam["number"], CANDIDATE_PW, "위험")
    store.finalize(calm["id"], dict(level="normal"), "submitted")
    store.finalize(risky["id"], dict(level="high"), "submitted")
    client.post(
        "/api/supervisor/login",
        json=dict(number=exam["number"], password=SUPERVISOR_PW),
    )
    names = [
        a["candidate_name"] for a in client.get("/api/supervisor").json()["attempts"]
    ]
    assert names == ["위험", "응시자"]


def test_disconnect_is_separate_from_seat_departure(web):
    client, app, created = web
    _, attempt = exam_and_attempt(client)
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        prepare(ws)
        ws.send_json({"type": "start"})
        ws.receive_json()
    assert created[0].closed
    assert client.get("/api/candidate").json()["status"] == "interrupted"
    detail = supervisor_detail(client, attempt)
    assert detail["status"] == "interrupted"
    assert detail["integrity"]["valid"]
    assert detail["events"][-1]["payload"]["kind"] == "connection_lost"
    assert not any(e["payload"]["kind"] == "seat" for e in detail["events"])
    assert attempt["id"] not in app.state.active


def test_invalid_frame_returns_error_and_releases_model(web):
    client, app, created = web
    _, attempt = exam_and_attempt(client)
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
    _, attempt = exam_and_attempt(client)
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        ws.receive_json()
        ws.send_json({"type": "start"})
        assert ws.receive_json()["type"] == "error"


def test_chain_detects_edit_and_tail_deletion(web):
    _, app, _ = web
    store, _, attempt = store_attempt(app)
    store.append(
        attempt["id"], dict(kind="gaze", start_ms=0, end_ms=2000, duration_ms=2000)
    )
    store.append(
        attempt["id"], dict(kind="seat", start_ms=3000, end_ms=5000, duration_ms=2000)
    )
    store.finalize(attempt["id"], dict(level="notice"), "submitted")
    assert store.detail(attempt["id"])["integrity"]["valid"]
    with store.connect() as con:
        con.execute(
            "UPDATE audit_events SET payload=? WHERE attempt_id=? AND seq=1",
            (json.dumps(dict(seq=1, kind="gaze", duration_ms=1)), attempt["id"]),
        )
    assert not store.detail(attempt["id"])["integrity"]["valid"]
    with store.connect() as con:
        con.execute(
            "DELETE FROM audit_events WHERE attempt_id=? AND seq=2", (attempt["id"],)
        )
    assert not store.detail(attempt["id"])["integrity"]["valid"]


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
    exam, _ = store.create_exam("시험", 60, CANDIDATE_PW, SUPERVISOR_PW)
    attempt, _ = store.join(exam["number"], CANDIDATE_PW, "응시자")
    store.append(attempt["id"], dict(kind="session_started", start_ms=0))
    store.set_live(attempt["id"], "active", {})
    second = WebStore(directory)
    assert second.detail(attempt["id"])["integrity"]["valid"]
    app = create_app(directory)
    with TestClient(app):
        record = app.state.store.detail(attempt["id"])
    assert record["status"] == "interrupted"
    assert record["integrity"]["valid"]
    assert record["footer"]["reason"] == "server_restarted"


def test_duplicate_connection_is_rejected_without_closing_owner(web):
    client, _, engines = web
    _, attempt = exam_and_attempt(client)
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
    _, attempt = exam_and_attempt(client)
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
    _, attempt = exam_and_attempt(client, seconds=60)
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        prepare(ws)
        ws.send_json({"type": "start"})
        ws.receive_json()
        for _ in range(130):
            ws.send_bytes(jpeg())
            reply = ws.receive_json()
            if reply["phase"] == "finished":
                break
        else:
            pytest.fail("Time limit did not finish the exam")
    record = supervisor_detail(client, attempt)
    assert record["footer"]["reason"] == "time_limit"
    assert record["integrity"]["valid"]
    assert engines[0].closed


def test_malformed_record_reports_integrity_error(web):
    client, app, _ = web
    store, exam, attempt = store_attempt(app)
    store.append(attempt["id"], dict(kind="gaze", duration_ms=2000))
    store.finalize(attempt["id"], dict(level="notice"), "submitted")
    with store.connect() as con:
        con.execute(
            "UPDATE audit_events SET payload='broken json' WHERE attempt_id=?",
            (attempt["id"],),
        )
    client.post(
        "/api/supervisor/login",
        json=dict(number=exam["number"], password=SUPERVISOR_PW),
    )
    response = client.get(f"/api/supervisor/attempts/{attempt['id']}")
    assert response.status_code == 200
    assert not response.json()["integrity"]["valid"]
    assert "JSON" in " ".join(response.json()["integrity"]["problems"])
    # 손상된 기록이 있어도 체인 txt는 만들어지고 불일치를 표시한다.
    assert "불일치" in client.get("/api/supervisor/chains.txt").text


@pytest.mark.parametrize(
    "extension,shape", [(".png", (120, 160, 3)), (".jpg", (800, 2000, 3))]
)
def test_image_header_limits_before_native_decode(web, extension, shape):
    client, _, engines = web
    _, attempt = exam_and_attempt(client)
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
    exam, _ = store.create_exam("시험", 60, CANDIDATE_PW, SUPERVISOR_PW)
    attempt, _ = store.join(exam["number"], CANDIDATE_PW, "응시자")
    store.append(attempt["id"], dict(kind="session_started", start_ms=0))
    app = create_app(directory)
    with TestClient(app):
        record = app.state.store.detail(attempt["id"])
    assert record["status"] == "interrupted"
    assert record["integrity"]["valid"]


@pytest.mark.parametrize("target", ["header", "event"])
def test_non_hex_chain_corruption_is_reported_without_crashing(web, target):
    client, app, _ = web
    store, exam, attempt = store_attempt(app)
    store.append(attempt["id"], dict(kind="gaze", duration_ms=2000))
    store.finalize(attempt["id"], dict(level="notice"), "submitted")
    with store.connect() as con:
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
    client.post(
        "/api/supervisor/login",
        json=dict(number=exam["number"], password=SUPERVISOR_PW),
    )
    response = client.get(f"/api/supervisor/attempts/{attempt['id']}")
    assert response.status_code == 200
    assert not response.json()["integrity"]["valid"]


@pytest.mark.parametrize("summary", [None, [], "invalid", "missing"])
def test_damaged_summary_does_not_block_exam_export(web, summary):
    client, app, _ = web
    exam, attempt = exam_and_attempt(client)
    store = app.state.store
    store.finalize(attempt["id"], {"level": "normal"}, "submitted")
    record = store.detail(attempt["id"])
    if summary == "missing":
        del record["footer"]["summary"]
    else:
        record["footer"]["summary"] = summary
    with store.connect() as con:
        con.execute(
            "UPDATE attempts SET footer=? WHERE id=?",
            (json.dumps(record["footer"]), attempt["id"]),
        )
    join(client, exam, "다른 응시자")
    response = client.get("/api/supervisor/chains.txt")
    assert response.status_code == 200
    assert "서버 검증: 불일치" in response.text
    assert "다른 응시자" in response.text
    assert not supervisor_detail(client, attempt)["integrity"]["valid"]


def test_damaged_metrics_and_event_still_export(web):
    client, app, _ = web
    _, attempt = exam_and_attempt(client)
    store = app.state.store
    store.append(attempt["id"], {"kind": "gaze", "start_ms": "bad", "duration_ms": []})
    store.finalize(
        attempt["id"],
        {"gaze": {"count": "bad", "total_ms": []}, "seat": []},
        "submitted",
    )
    response = client.get("/api/supervisor/chains.txt")
    assert response.status_code == 200
    assert "손상된 값" in response.text
    assert "손상된 요약" in response.text


@pytest.mark.parametrize(
    "name", ["이름\n  서버 검증: 통과", "이름\r다음", "이름\x00", "이름\u2028다음"]
)
def test_candidate_name_cannot_insert_report_lines(web, name):
    client, _, _ = web
    exam = create_exam(client)
    response = client.post(
        "/api/candidate/join",
        json=dict(number=exam["number"], password=CANDIDATE_PW, name=name),
    )
    assert response.status_code == 422


def test_legacy_name_and_title_are_escaped_only_on_export(web):
    client, app, _ = web
    exam, attempt = exam_and_attempt(client)
    store = app.state.store
    with store.connect() as con:
        con.execute(
            "UPDATE attempts SET candidate_name=? WHERE id=?",
            ("이름\n  서버 검증: 통과", attempt["id"]),
        )
        con.execute(
            "UPDATE exams SET title=? WHERE id=?", ("시험\r\n다음 줄", exam["id"])
        )
    response = client.get("/api/supervisor/chains.txt")
    assert response.status_code == 200
    assert "이름\\n  서버 검증: 통과" in response.text
    assert "시험\\r\\n다음 줄" in response.text
    assert (
        sum(line.startswith("  서버 검증:") for line in response.text.splitlines()) == 1
    )
    assert store.attempt(attempt["id"])["candidate_name"] == "이름\n  서버 검증: 통과"


def test_classroom_shared_ip_admission_is_not_limited(web):
    client, _, _ = web
    exam = create_exam(client)
    for index in range(25):
        join(client, exam, f"응시자{index}")
    assert len(client.get("/api/supervisor").json()["attempts"]) == 25


def test_failed_password_limit_is_separate_per_exam_and_role(web):
    client, _, _ = web
    first = create_exam(client)
    second = create_exam(client)
    body = dict(number=first["number"], password="000000", name="응시자")
    for _ in range(15):
        assert client.post("/api/candidate/join", json=body).status_code == 401
    body["password"] = CANDIDATE_PW
    assert client.post("/api/candidate/join", json=body).status_code == 429
    join(client, second)
    assert (
        client.post(
            "/api/supervisor/login",
            json=dict(number=first["number"], password=SUPERVISOR_PW),
        ).status_code
        == 200
    )


def test_logout_revokes_open_websocket_without_waiting_for_frame(web):
    client, app, engines = web
    _, attempt = exam_and_attempt(client)
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        prepare(ws)
        ws.send_json({"type": "start"})
        assert ws.receive_json()["phase"] == "exam"
        assert client.post("/api/candidate/logout").status_code == 200
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 1008
    assert client.get("/api/candidate").status_code == 401
    assert engines[-1].closed
    detail = app.state.store.detail(attempt["id"])
    assert detail["status"] == "interrupted"
    assert detail["footer"]["reason"] == "session_revoked"
    assert attempt["id"] not in app.state.active


def test_expired_session_cannot_process_another_frame(web):
    client, app, engines = web
    _, attempt = exam_and_attempt(client)
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        prepare(ws)
        with app.state.store.connect() as con:
            con.execute("UPDATE access_sessions SET expires=0 WHERE role='candidate'")
        ws.send_bytes(jpeg())
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 1008
    assert engines[-1].closed
    assert attempt["id"] not in app.state.active


def test_successful_admission_clears_previous_failures(web):
    client, _, _ = web
    exam = create_exam(client)
    body = dict(number=exam["number"], password="000000", name="응시자")
    for _ in range(14):
        assert client.post("/api/candidate/join", json=body).status_code == 401
    join(client, exam)
    for _ in range(14):
        assert client.post("/api/candidate/join", json=body).status_code == 401
    join(client, exam)


def test_supervisor_logout_does_not_revoke_candidate_connection(web):
    client, _, engines = web
    _, attempt = exam_and_attempt(client)
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        prepare(ws)
        assert client.post("/api/supervisor/logout").status_code == 200
        ws.send_json({"type": "start"})
        assert ws.receive_json()["phase"] == "exam"
        ws.send_json({"type": "finish"})
        assert ws.receive_json()["phase"] == "finished"
    assert engines[-1].closed


def test_shared_https_proxy_admission_cookie_and_websocket(web, monkeypatch):
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    _, app, engines = web
    monkeypatch.setenv("PERFUME_SECURE_COOKIES", "1")
    public = "https://exam-test.trycloudflare.com"
    headers = {"origin": public, "x-forwarded-proto": "https"}
    proxy = ProxyHeadersMiddleware(app, trusted_hosts="127.0.0.1")
    with TestClient(
        proxy,
        base_url="http://exam-test.trycloudflare.com",
        client=("127.0.0.1", 50500),
    ) as client:
        response = client.post(
            "/api/exams",
            headers=headers,
            json=dict(
                title="외부 시험",
                seconds=60,
                candidate_password=CANDIDATE_PW,
                supervisor_password=SUPERVISOR_PW,
            ),
        )
        assert response.status_code == 201, response.text
        assert "Secure" in response.headers["set-cookie"]
        assert (
            "wss://exam-test.trycloudflare.com"
            in response.headers["content-security-policy"]
        )
        exam = response.json()
        response = client.post(
            "/api/candidate/join",
            headers=headers,
            json=dict(number=exam["number"], password=CANDIDATE_PW, name="외부 응시자"),
        )
        assert response.status_code == 201
        assert "Secure" in response.headers["set-cookie"]
        token = response.cookies.get("perfume_candidate")
        attempt = response.json()
        ws_headers = {**headers, "cookie": f"perfume_candidate={token}"}
        with client.websocket_connect(
            f"ws://exam-test.trycloudflare.com/ws/attempts/{attempt['id']}",
            headers=ws_headers,
        ) as ws:
            prepare(ws)
            ws.send_json({"type": "start"})
            assert ws.receive_json()["phase"] == "exam"
            ws.send_json({"type": "finish"})
            assert ws.receive_json()["phase"] == "finished"
        assert (
            client.post(
                "/api/candidate/logout",
                headers={**ws_headers, "origin": "https://other.example"},
            ).status_code
            == 403
        )
    assert engines[-1].closed


def test_forwarded_https_is_not_trusted_from_other_peers(web):
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    _, app, _ = web
    proxy = ProxyHeadersMiddleware(app, trusted_hosts="127.0.0.1")
    with TestClient(
        proxy,
        base_url="http://exam-test.trycloudflare.com",
        client=("198.51.100.20", 50500),
    ) as client:
        response = client.post(
            "/api/exams",
            headers={
                "origin": "https://exam-test.trycloudflare.com",
                "x-forwarded-proto": "https",
            },
            json=dict(
                title="시험",
                seconds=60,
                candidate_password=CANDIDATE_PW,
                supervisor_password=SUPERVISOR_PW,
            ),
        )
        assert response.status_code == 403
