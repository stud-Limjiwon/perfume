"""시선 엔진이 실제 WebRuntime·저장·권한 경로에서 동작하는지 검증한다 (합성 입력)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from config import gaze_settings as gs
from src.calibration import TARGETS, CalibrationError
from src.gaze_engine import CalibrationCollector, GazeEngine, Measurement, measure
from src.gaze_geometry import EyeImageQuality
from src.gaze_model import GazeEstimate, default_model
from src.gaze_state import GazeState
from src.web_app import CANDIDATE_HIDDEN
from src.web_runtime import WebRuntime
from src.web_store import WebStore
from tests.test_oculomotor import full_face
from tests.test_web import ORIGIN, exam_and_attempt, jpeg, prepare, web  # noqa: F401

MODEL = default_model()


def plane_point(uv):
    """사전분포 평균 화면에서 uv를 볼 때의 카메라 평면 교점."""
    c = MODEL.p["prior_mean"]
    return np.linalg.solve(c[:, :2], np.asarray(uv, float) - c[:, 2])


def seen(t, uv=None, *, face=True, closed=False, sigma=0.05, extreme=False):
    estimate = None
    if uv is not None:
        estimate = GazeEstimate(
            np.array([0, 0, -1.0]), sigma, plane_point(uv), (True, True), extreme
        )
    return Measurement(t, face, (0.1 if closed else 0.3,) * 2, closed, estimate)


class Scene:
    """시간에 따라 바뀌는 가상 응시자. 얼굴 검출과 시선 측정이 같은 장면을 본다."""

    def __init__(self):
        self.uv, self.closed, self.face = (0.5, 0.5), False, True

    def detect(self, _frame, _timestamp):
        x, y = np.clip(np.array(self.uv) * 0.4 + 0.3, 0.05, 0.95)
        points = [full_face(iris=(x, y), opening=0.02 if self.closed else 0.3)]
        return SimpleNamespace(face_landmarks=points if self.face else [])

    def measure(self, _model, _result, _frame, now, _baseline=None):
        if not self.face or self.closed:
            return seen(now, face=self.face, closed=self.closed)
        return seen(now, self.uv)

    def close(self):
        pass


class Exam:
    def __init__(self, tmp_path, mode, scene=None):
        self.scene, self.now = scene or Scene(), 0
        self.store = WebStore(tmp_path, b"g" * 32)
        self.exam, _ = self.store.create_exam("엔진", 600, "123456", "supervisor-test")
        self.attempt, _ = self.store.join(self.exam["number"], "123456", "합성 응시자")
        self.runtime = WebRuntime(
            self.store,
            self.attempt,
            lambda: self.scene,
            clock=lambda: self.now * 1_000_000,
            gaze_engine=mode,
        )

    def feed(self, ms, step=100, **scene):
        for k, v in scene.items():
            setattr(self.scene, k, v)
        state = None
        for _ in range(0, ms, step):
            self.now += step
            state = self.runtime.process(jpeg())
        return state

    def calibrate(self):
        state = self.runtime.status()
        for _ in range(400):
            if state["phase"] != "calibrating":
                break
            state = self.feed(100, uv=state["calibration"]["target"])
        return state

    def start(self):
        assert self.calibrate()["phase"] == "ready"
        self.runtime.start()
        self.feed(1000, uv=(0.5, 0.5))

    def kinds(self):
        events = self.store.detail(self.attempt["id"])["events"]
        return [e["payload"]["kind"] for e in events]


@pytest.fixture
def exam(tmp_path, monkeypatch):
    def make(mode, scene=None):
        e = Exam(tmp_path, mode, scene)
        monkeypatch.setattr("src.web_runtime.measure", e.scene.measure)
        made.append(e)
        return e

    made = []
    yield make
    for e in made:
        e.runtime.close()


def away_with_blinks(e, seconds=18, every=3500, blink=200):
    """화면 밖을 계속 보면서 주기적으로 깜빡인다."""
    for _ in range(0, seconds * 1000, every):
        e.feed(every - blink, uv=(1.8, 0.5), closed=False)
        e.feed(blink, closed=True)
    e.feed(2000, uv=(0.5, 0.5), closed=False)


@pytest.mark.parametrize("mode", gs.GAZE_ENGINE_MODES)
def test_blinking_does_not_turn_one_departure_into_many(exam, mode):
    """재현: 18초 이탈 한 번이 깜빡임 때문에 6회로 기록되어 '검토 필요'가 됐던 문제."""
    e = exam(mode)
    e.start()
    away_with_blinks(e)
    summary = e.runtime.judge.summary(e.runtime.last_ms)
    assert summary.gaze.count == 1
    assert summary.gaze.total_ms > 17_000
    assert e.runtime.status()["level"] == "notice"


def test_long_eye_closure_still_ends_the_legacy_departure(exam):
    """깜빡임만 이어 준다. 오래 감은 시간은 기존처럼 이탈에 넣지 않는다."""
    e = exam("legacy")
    e.start()
    e.feed(3000, uv=(1.8, 0.5))
    e.feed(4000, closed=True)
    e.feed(1000, uv=(0.5, 0.5), closed=False)
    (event,) = e.runtime.detector.events
    assert event.duration_ms == pytest.approx(3000, abs=200)


def test_enhanced_mode_judges_and_records_both_methods(exam):
    e = exam("enhanced")
    e.start()
    away_with_blinks(e)
    state = e.runtime.finish()
    assert e.kinds().count("gaze") == 1 and "compare_gaze" in e.kinds()
    detail = e.store.detail(e.attempt["id"])
    gaze = next(x["payload"] for x in detail["events"] if x["payload"]["kind"] == "gaze")
    assert gaze["engine"] == "enhanced" and gaze["blinks"] >= 4
    started = detail["events"][0]["payload"]["gaze_engine"]
    assert started["mode"] == "enhanced" and len(started["model_sha256"]) == 64
    assert detail["integrity"] == {**detail["integrity"], "valid": True, "complete": True}
    engine = detail["footer"]["summary"]["auxiliary"]["gaze_engine"]
    assert engine["enhanced"]["gaze"]["count"] == state["gaze"]["count"] == 1
    assert "새 엔진" in e.store.chain_report(e.exam["id"])


def test_shadow_mode_leaves_the_legacy_judgement_alone(exam):
    e = exam("shadow")
    e.start()
    e.feed(4000, uv=(1.8, 0.5))
    e.feed(2000, uv=(0.5, 0.5))
    e.runtime.finish()
    detail = e.store.detail(e.attempt["id"])
    by_kind = {x["payload"]["kind"]: x["payload"] for x in detail["events"]}
    assert "engine" not in by_kind["gaze"]
    assert by_kind["compare_gaze"]["reference_only"] is True
    assert detail["footer"]["summary"]["gaze"]["count"] == 1


def test_legacy_mode_does_not_run_the_engine(exam):
    e = exam("legacy")
    e.start()
    state = e.feed(2000, uv=(1.8, 0.5))
    assert e.runtime.gaze_engine is None and e.runtime.gaze_model is None
    assert state["auxiliary"]["gaze_engine"] is None
    assert not any(k.startswith("compare_") for k in e.kinds())


def test_changed_engine_event_breaks_the_hmac_chain(exam):
    e = exam("enhanced")
    e.start()
    e.feed(4000, uv=(1.8, 0.5))
    e.runtime.finish()
    with e.store.connect() as con:
        rows = con.execute("SELECT seq, payload FROM audit_events").fetchall()
        seq, payload = next(
            (r[0], p) for r in rows if (p := json.loads(r[1]))["kind"] == "gaze"
        )
        assert payload["engine"] == "enhanced"
        payload["duration_ms"] = 1
        con.execute(
            "UPDATE audit_events SET payload=? WHERE seq=?", (json.dumps(payload), seq)
        )
    assert e.store.detail(e.attempt["id"])["integrity"]["valid"] is False


def test_candidate_never_receives_engine_results(exam):
    e = exam("shadow")
    e.start()
    state = e.feed(3000, uv=(1.8, 0.5))
    visible = {k: v for k, v in state.items() if k not in CANDIDATE_HIDDEN}
    assert "enhanced" in json.dumps(state)
    for word in ("gaze_engine", "enhanced", "coverage", "recent"):
        assert word not in json.dumps(visible)


def test_websocket_exam_without_head_pose_keeps_the_legacy_judgement(web):  # noqa: F811
    """머리 자세가 없는 입력에서도 shadow 모드의 시험은 끝까지 진행된다."""
    client, app, _ = web
    _, attempt = exam_and_attempt(client)
    with client.websocket_connect(f"/ws/attempts/{attempt['id']}", headers=ORIGIN) as ws:
        prepare(ws)
        ws.send_json({"type": "start"})
        assert ws.receive_json()["phase"] == "exam"
        ws.send_json({"type": "finish"})
        assert ws.receive_json()["phase"] == "finished"
    detail = app.state.store.detail(attempt["id"])
    assert detail["integrity"]["valid"] and detail["integrity"]["complete"]
    engine = detail["events"][0]["payload"]["gaze_engine"]
    assert engine == {"mode": "shadow", "available": False}


def test_calibration_that_ignores_targets_is_rejected(exam, monkeypatch):
    """점을 따라보지 않으면 enhanced는 다시 보정하게 하고, shadow는 기존 판정만 쓴다."""
    for mode, phase in (("enhanced", "calibrating"), ("shadow", "ready")):
        e = exam(mode)
        monkeypatch.setattr(
            "src.web_runtime.measure", lambda m, r, f, now, b=None: seen(now, (0.5, 0.5))
        )
        state = e.runtime.status()
        while state["phase"] == "calibrating" and "calibration_error" not in state:
            state = e.feed(100, uv=state["calibration"]["target"])
        assert state["phase"] == phase
        if mode == "enhanced":
            assert "다시 보정" in state["calibration_error"]
        else:
            assert e.runtime.gaze_error and e.runtime.gaze_calibration is None


# --- 엔진 단위 ----------------------------------------------------------------


def calibrated():
    c = CalibrationCollector(MODEL)
    for i, target in enumerate(TARGETS):
        for k in range(5):
            c.add(i, target, seen(i * 1000 + k, target))
    return c.result()


def test_engine_separates_inside_outside_and_low_quality():
    engine = GazeEngine(calibrated(), MODEL)
    assert engine.classify(seen(0, (0.5, 0.5))) is GazeState.ON
    engine.filter.reset()
    assert engine.classify(seen(1000, (1.6, 0.5))) is GazeState.OFF
    high = engine.sigma_limit * 1.2
    # 낮은 품질: 애매하면 보류하고, 분명히 벗어났으면 놓치지 않는다.
    assert engine.classify(seen(2000, (1.05, 0.5), sigma=high)) is GazeState.UNCERTAIN
    assert engine.classify(seen(3000, (0.5, 0.5), extreme=True)) is GazeState.UNCERTAIN
    assert engine.classify(seen(4000, (2.5, 0.5), sigma=high)) is GazeState.OFF
    assert engine.classify(seen(5000)) is GazeState.UNCERTAIN
    assert engine.classify(seen(6000, closed=True)) is GazeState.CLOSED
    assert engine.classify(seen(7000, face=False)) is GazeState.MISSING


def test_gaze_that_never_meets_the_screen_plane_is_off_screen():
    engine = GazeEngine(calibrated(), MODEL)
    away = seen(0, (0.5, 0.5))
    away.estimate.point[:] = np.nan
    assert engine.classify(away) is GazeState.OFF


def test_calibration_is_frozen_during_the_exam():
    calibration = calibrated()
    before = calibration.screen.coefficients.copy()
    engine = GazeEngine(calibration, MODEL)
    for t in range(0, 60_000, 100):
        engine.update(seen(t, (1.3, 0.5)))
    assert np.array_equal(engine.calibration.screen.coefficients, before)
    assert engine.events.summary().gaze.count == 1


def test_too_few_calibration_targets_is_an_error():
    c = CalibrationCollector(MODEL)
    for i in range(3):
        for k in range(5):
            c.add(i, TARGETS[i], seen(k, TARGETS[i]))
    with pytest.raises(CalibrationError):
        c.result()


def test_measure_handles_missing_face_pose_and_closed_eyes():
    frame = np.full((120, 160, 3), 100, np.uint8)
    none = SimpleNamespace(face_landmarks=[])
    assert measure(MODEL, none, frame, 0).face is False
    opened = SimpleNamespace(face_landmarks=[full_face()])
    sample = measure(MODEL, opened, frame, 0)
    assert sample.face and not sample.closed and sample.estimate is None
    shut = SimpleNamespace(face_landmarks=[full_face(opening=0.01)])
    assert measure(MODEL, shut, frame, 0).closed


def test_one_bad_eye_is_not_used(monkeypatch):
    """한쪽 눈 영상이 뭉개지면 그 눈을 빼고, 둘 다 뭉개지면 추정하지 않는다."""
    matrix = np.eye(4)
    matrix[:3, 3] = [0, 0, -40]
    result = SimpleNamespace(
        face_landmarks=[full_face()], facial_transformation_matrixes=[matrix]
    )
    frame = np.full((480, 640, 3), 100, np.uint8)
    good, bad = EyeImageQuality(0, 0.3, 0.08, 200), EyeImageQuality(0, 0.001, 0.08, 200)
    for left, right, expected in (
        (good, good, (True, True)),
        (bad, good, (False, True)),
        (bad, bad, None),
    ):
        monkeypatch.setattr(
            "src.gaze_geometry.eye_image_quality",
            lambda gray, points, i, q=(left, right): q[i],
        )
        estimate = measure(MODEL, result, frame, 0).estimate
        assert (estimate.eyes if estimate else None) == expected


def test_mode_is_validated(monkeypatch):
    monkeypatch.delenv(gs.GAZE_ENGINE_ENV, raising=False)
    assert gs.gaze_engine_mode() == "shadow"
    monkeypatch.setenv(gs.GAZE_ENGINE_ENV, "enhanced")
    assert gs.gaze_engine_mode() == "enhanced"
    assert gs.gaze_engine_mode("legacy") == "legacy"
    with pytest.raises(ValueError):
        gs.gaze_engine_mode("nonsense")
