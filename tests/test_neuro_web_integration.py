"""보조 지표가 판정·권한·서명 기록에 안전하게 연결되는지 검증한다."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.attention_detection import DepartureDetector, FocusZone, PupilSample
from src.neuro_metrics import (
    CalibrationResult,
    NeuroSession,
    PerclosMeter,
    DriftMonitor,
)
from src.oculomotor import BlinkDetector, HeadPose, head_pose
from src.web_runtime import WebRuntime
from src.web_store import WebStore
from tests.test_oculomotor import S, full_face
from tests.test_web import (
    FakeDetector,
    FastCalibrator,
    jpeg,
    web,
    exam_and_attempt,
    prepare,
    supervisor_detail,
    ORIGIN,
)


@pytest.fixture
def running(tmp_path, monkeypatch):
    monkeypatch.setattr("src.web_runtime.Calibrator", FastCalibrator)
    store = WebStore(tmp_path, b"n" * 32)
    exam, _ = store.create_exam("통합 검증", 600, "123456", "supervisor-test")
    attempt, _ = store.join(exam["number"], "123456", "합성 응시자")
    ticks = [0]
    engine = FakeDetector()
    runtime = WebRuntime(
        store, attempt, lambda: engine, clock=lambda: ticks[0] * 1_000_000
    )
    for t in range(0, 1000, 200):
        ticks[0] = t
        runtime.process(jpeg())
    assert runtime.phase == "ready"
    runtime.neuro_result = replace(
        runtime.neuro_result,
        head_baseline=head_pose(full_face(), 160, 120),
        ear_baseline=0.225,
        scale_baseline=0.2,
    )
    ticks[0] = 1000
    runtime.start()

    def feed(value, start, end, step=100):
        result = None
        for t in range(start, end + 1, step):
            ticks[0] = t
            result = runtime.process(jpeg(value))
        return result

    yield runtime, store, attempt, feed
    runtime.close()
    assert engine.closed


def test_eye_closure_is_auxiliary_not_gaze_or_face_departure(running):
    runtime, store, attempt, feed = running
    feed(100, 1100, 1400)
    state = feed(50, 1500, 3000)
    assert state["tracking"] == "eyes_closed"
    feed(100, 3100, 3500)
    runtime.finish()
    detail = store.detail(attempt["id"])
    summary = detail["footer"]["summary"]
    assert summary["gaze"]["count"] == summary["seat"]["count"] == 0
    assert summary["level"] == "normal"
    assert summary["auxiliary"]["long_eye_closures"] == 1
    assert [e["payload"]["kind"] for e in detail["events"]].count("eye_closure") == 1
    assert detail["integrity"]["valid"]
    policy = detail["events"][0]["payload"]["auxiliary_policy"]
    assert policy["risk_score_affected"] is False
    assert policy["hmm_enabled"] is False


def test_missing_face_does_not_inflate_closed_eye_duration(running):
    runtime, store, attempt, feed = running
    feed(50, 1100, 1300)
    feed(0, 1400, 3400)
    feed(100, 3500, 3800)
    runtime.finish()
    summary = store.detail(attempt["id"])["footer"]["summary"]
    assert summary["auxiliary"]["long_eye_closures"] == 0
    assert summary["seat"]["count"] == 1  # 얼굴 미검출은 별도 관측


def test_head_and_posture_events_do_not_raise_risk_level(running):
    runtime, store, attempt, feed = running
    feed(100, 1100, 1300)
    state = feed(150, 1400, 7600)
    assert state["posture_check"]
    feed(100, 7700, 8000)
    runtime.finish()
    detail = store.detail(attempt["id"])
    assert detail["footer"]["summary"]["level"] == "normal"
    kinds = [e["payload"]["kind"] for e in detail["events"]]
    assert "head_turn" in kinds and "posture_change" in kinds
    assert detail["integrity"]["valid"]


def test_live_snapshot_does_not_split_fixations():
    cal = CalibrationResult(
        FocusZone(0.2, 0.8, 0.2, 0.8), None, None, None, None, 0.3, None, 1
    )
    session = NeuroSession(cal)
    for t in range(0, 2100, 100):
        session.update(full_face(), t, S, S)
        session.snapshot()
    assert session.summary()["fixation_count"] == 1
    assert session.summary()["fixation_count"] == 1


def test_time_weighting_is_independent_of_frame_density():
    meter = PerclosMeter(baseline_ear=1)
    for t in range(0, 1000, 20):
        meter.update(t, 0.1)
    for t in range(1000, 10001, 1000):
        meter.update(t, 1)
    assert meter.observed_ms == 10000
    assert meter.value == pytest.approx(0.1)
    meter.update(11000, None)
    meter.update(20000, 1)
    assert meter.observed_ms == 10000  # 결측 공백을 분모에 추가하지 않음


def test_missing_and_sparse_frames_interrupt_eye_and_posture_intervals():
    blink = BlinkDetector()
    blink.update(0.1, 0)
    blink.update(None, 100)
    assert blink.update(0.3, 5000) is None
    assert not blink.long_closures
    drift = DriftMonitor(HeadPose(0, 0, 0), 0.2)
    drift.update(0, HeadPose(30, 0, 0), 0.2)
    drift.update(100, None, None)
    assert not drift.update(10000, HeadPose(30, 0, 0), 0.2)


def test_pause_excludes_unobserved_time_from_departure():
    detector = DepartureDetector(FocusZone(0.2, 0.8, 0.2, 0.8))
    for t in (0, 500, 1000, 1500, 2000):
        detector.update(PupilSample(t, True, 0.95, 0.5))
    event = detector.pause(2500)
    assert event.duration_ms == 2000
    detector.update(PupilSample(8000, True, 0.5, 0.5))
    assert detector.summary().gaze.total_ms == 2000


def test_degenerate_head_points_are_unavailable_instead_of_crashing():
    points = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    assert head_pose(points, 640, 480) is None


def test_candidate_never_receives_auxiliary_but_supervisor_can_export_it(web):
    client, _, _ = web
    _, attempt = exam_and_attempt(client, seconds=600)
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        ready = prepare(ws)
        assert "auxiliary" not in ready
        ws.send_json({"type": "start"})
        assert "auxiliary" not in ws.receive_json()
        for value in (100, 50, 50, 50, 100):
            ws.send_bytes(jpeg(value))
            assert "auxiliary" not in ws.receive_json()
        ws.send_json({"type": "finish"})
        assert "auxiliary" not in ws.receive_json()
    record = supervisor_detail(client, attempt)
    assert record["footer"]["summary"]["auxiliary"]["long_eye_closures"] == 1
    text = client.get("/api/supervisor/chains.txt").text
    assert "보조 측정" in text and "긴 눈 감음: 1회" in text
    assert record["integrity"]["valid"]
    assert "mean_p_off_task" not in json.dumps(record)


def test_frame_timeout_closes_socket_and_releases_model(web):
    from starlette.websockets import WebSocketDisconnect

    client, app, engines = web
    _, attempt = exam_and_attempt(client)
    with client.websocket_connect(
        f"/ws/attempts/{attempt['id']}", headers=ORIGIN
    ) as ws:
        assert ws.receive_json()["phase"] == "calibrating"
        with pytest.raises(WebSocketDisconnect) as error:
            ws.receive_json()
        assert error.value.code == 1001
    assert engines[-1].closed
    assert attempt["id"] not in app.state.active
    assert app.state.store.detail(attempt["id"])["footer"]["reason"] == "frame_timeout"
