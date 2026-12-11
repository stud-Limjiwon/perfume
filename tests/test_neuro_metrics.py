"""뇌공학 확장 지표(src/neuro_metrics.py)를 합성 데이터로 검증한다."""

import numpy as np
import pytest

from src.attention_detection import FocusZone
from src.calibration import TARGETS
from src.neuro_metrics import (
    DriftMonitor,
    gaze_features,
    GazeMapper,
    NeuroCalibration,
    NeuroSession,
    PerclosMeter,
    ambient_focal_k,
    gaze_entropy,
    grid_cell,
    leave_one_target_out_error,
)
from src.oculomotor import Fixation, HeadPose
from tests.test_oculomotor import S, full_face

# --- 시선 디코더 --------------------------------------------------------------


def linear_data(rng, n_per=20, noise=0.0):
    x, y, g = [], [], []
    for i, (tx, ty) in enumerate(TARGETS):
        for _ in range(n_per):
            px = 0.5 - 0.3 * (tx - 0.5) + rng.normal(0, noise)
            py = 0.35 + 0.3 * ty + rng.normal(0, noise)
            x.append((px, py, rng.normal(0, 1), rng.normal(0, 1)))
            y.append((tx, ty))
            g.append(i)
    return x, y, g


def test_gaze_mapper_recovers_linear_mapping():
    rng = np.random.default_rng(0)
    x, y, g = linear_data(rng)
    mapper = GazeMapper(ridge=1e-6).fit(x, y)
    assert mapper.predict(x) == pytest.approx(np.array(y), abs=1e-3)
    assert leave_one_target_out_error(x, y, g, ridge=1e-6) < 0.01


def test_cross_validation_error_grows_with_noise():
    rng = np.random.default_rng(1)
    clean = leave_one_target_out_error(*linear_data(rng, noise=0.001))
    noisy = leave_one_target_out_error(*linear_data(rng, noise=0.05))
    assert noisy > clean


def test_gaze_mapper_validation():
    with pytest.raises(ValueError):
        GazeMapper(order=3)
    with pytest.raises(ValueError):
        GazeMapper().fit([(0, 0)], [(0, 0)])
    with pytest.raises(RuntimeError):
        GazeMapper().predict([(0, 0)])
    two = GazeMapper(order=2).fit(
        [(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 0), (1, 0), (0, 1), (1, 1)]
    )
    assert two.predict([(1, 1)])[0] == pytest.approx((1, 1), abs=0.05)


# --- 주의 모드 K --------------------------------------------------------------


def fixations(durations, positions):
    t, out = 0, []
    for d, (x, y) in zip(durations, positions):
        out.append(Fixation(t, t + d, x, y))
        t += d + 30
    return out


def test_k_positive_when_long_fixations_precede_short_saccades():
    # 긴 고정 → 짧은 도약, 짧은 고정 → 긴 도약 이 번갈아 나오면 K_i 부호가 번갈아 바뀐다
    durs = [600, 120, 600, 120, 600, 120, 600]
    pos = [
        (0.50, 0.5),
        (0.51, 0.5),
        (0.80, 0.5),
        (0.81, 0.5),
        (0.50, 0.5),
        (0.51, 0.5),
        (0.8, 0.5),
    ]
    k = ambient_focal_k(fixations(durs, pos))
    assert len(k) == 6
    assert all(v > 0 for v in k[0::2]) and all(v < 0 for v in k[1::2])
    assert sum(k) == pytest.approx(0, abs=1e-9)  # z점수 차이의 평균은 0


def test_k_needs_variation():
    assert ambient_focal_k(fixations([200, 200], [(0, 0), (1, 1)])) == []
    assert ambient_focal_k(fixations([200] * 4, [(0, 0), (1, 1), (0, 0), (1, 1)])) == []


# --- 시선 엔트로피 ------------------------------------------------------------

ZONE = FocusZone(0.4, 0.6, 0.4, 0.6)


def test_grid_cells():
    assert grid_cell(ZONE, 0.41, 0.41) == 0
    assert grid_cell(ZONE, 0.59, 0.59) == 8
    assert grid_cell(ZONE, 0.6, 0.6) == 8  # 경계는 마지막 칸
    assert grid_cell(ZONE, 0.9, 0.5) == 9  # 구역 밖


def test_entropy_extremes():
    same = gaze_entropy([4] * 20, 10)
    assert same == {"stationary": 0.0, "transition": 0.0}
    cycle = gaze_entropy(list(range(10)) * 5, 10)
    assert cycle["stationary"] == pytest.approx(1.0)  # 모든 칸을 고르게 봄
    assert cycle["transition"] == pytest.approx(0.0)  # 순서는 완전히 예측 가능
    rng = np.random.default_rng(2)
    random = gaze_entropy(list(rng.integers(0, 10, 2000)), 10)
    assert random["transition"] > 0.9
    assert gaze_entropy([1], 10)["stationary"] is None


# --- PERCLOS ---------------------------------------------------------------


def test_perclos_fraction_and_window():
    meter = PerclosMeter(baseline_ear=0.3, window_ms=1000)
    t = 0
    for ear in [0.3] * 8 + [0.05] * 2:  # 0.05 → 83% 감김
        meter.update(t, ear)
        t += 100
    meter.update(1000, 0.3)  # [0, 800) 뜬 눈 + [800, 1000) 감은 눈
    assert meter.value == pytest.approx(0.2)
    meter.update(t, None)  # 결측은 표본에 넣지 않는다
    for _ in range(11):
        meter.update(t, 0.3)
        t += 100
    assert meter.value == 0
    assert PerclosMeter().update(0, 0.1) is None  # 기준이 없으면 계산하지 않음


# --- 드리프트 ---------------------------------------------------------------


def test_drift_monitor_recommends_once_and_resets():
    monitor = DriftMonitor(HeadPose(0, 0, 0), 0.2, hold_ms=1000)
    assert not monitor.update(0, HeadPose(2, 0, 0), 0.2)
    fired = [monitor.update(t, HeadPose(20, 0, 0), 0.2) for t in range(100, 2000, 100)]
    assert fired.count(True) == 1 and monitor.recalibration_needed
    assert monitor.reasons == ["머리 좌우 각도"]
    assert (
        not monitor.update(2100, None, None) and not monitor.recalibration_needed
    )  # 판단 불가: 지속시간 중단
    monitor.update(2200, HeadPose(0, 0, 0), 0.2)
    assert not monitor.recalibration_needed
    for t in range(2300, 4000, 100):
        monitor.update(t, HeadPose(0, 0, 0), 0.26)  # 30% 가까워짐
    assert monitor.reasons[-1] == "카메라와의 거리" and len(monitor.events) == 2


# --- 보정 + 세션 (통합) ----------------------------------------------------------


def iris_for(target):
    return 0.5 - 0.6 * (target[0] - 0.5), 0.3 + 0.4 * target[1]


def calibrate(step=33):
    calibration = NeuroCalibration()
    t = 0
    while not calibration.done:
        face = full_face(iris=iris_for(calibration.target))
        calibration.add(face, t, S, S)
        t += step
    return calibration, t


def test_calibration_builds_zone_decoder_and_baselines():
    calibration, _ = calibrate()
    result = calibration.result()
    assert result.zone.x_min < 0.5 < result.zone.x_max
    assert result.mapper is not None and result.mapping_error < 0.05
    assert result.mapping_fit_error < result.mapping_error + 1e-9
    assert result.head_baseline.yaw == pytest.approx(0, abs=1)
    assert result.ear_baseline == pytest.approx(0.3, abs=0.01)
    assert result.scale_baseline > 0 and result.samples > 100


def test_session_decodes_gaze_and_summarizes():
    calibration, t = calibrate()
    session = NeuroSession(calibration.result())
    script = (
        [full_face(iris=iris_for((0.5, 0.5)))] * 40
        + [full_face(iris=iris_for((0.94, 0.08)))] * 40
        + [full_face(iris=iris_for((0.06, 0.92)))] * 40
        + [full_face(iris=(0.95, 0.5))] * 45  # 집중 구역 밖
        + [full_face(iris=iris_for((0.5, 0.5)))] * 40
    )
    gazes = []
    for face in script:
        session.update(face, t, S, S)
        gazes.append(session.gaze)
        t += 33
    assert gazes[30] == pytest.approx((0.5, 0.5), abs=0.05)
    assert gazes[70] == pytest.approx((0.94, 0.08), abs=0.05)
    summary = session.summary()
    for key in (
        "k_by_window",
        "gaze_mapping_fit_error",
        "stationary_entropy",
        "transition_entropy",
        "perclos_last",
        "recalibration_recommended",
        "gaze_mapping_error",
    ):
        assert key in summary
    assert summary["departure_directions"]["total"] == 1
    assert 0 <= summary["stationary_entropy"] <= 1
    assert summary["perclos_last"] == 0
    assert summary["recalibration_recommended"] == 0


def test_gaze_features_head_option():
    assert gaze_features((0.4, 0.5), None) == (0.4, 0.5)
    assert gaze_features((0.4, 0.5), HeadPose(3, 4, 0), use_head=True) == (
        0.4,
        0.5,
        3,
        4,
    )
    assert gaze_features((0.4, 0.5), None, use_head=True) is None
    assert gaze_features(None, HeadPose(0, 0, 0)) is None


def test_k_by_window_varies_over_time():
    calibration, t = calibrate()
    session = NeuroSession(calibration.result())
    # 앞 10초: 짧게 보고 멀리 이동(탐색), 뒤 10초: 오래 보고 조금 이동(집중)
    plan = [((0.06, 0.08), 6), ((0.94, 0.92), 6)] * 25 + [
        ((0.5, 0.5), 60),
        ((0.75, 0.5), 60),
    ] * 3
    for target, frames in plan:
        for _ in range(frames):
            session.update(full_face(iris=iris_for(target)), t, S, S)
            t += 33
    windows = session.summary()["k_by_window"]
    assert len(windows) >= 2 and windows[0] < 0 < windows[-1]


def test_unreliable_decoder_is_gated():
    from dataclasses import replace

    calibration, t = calibrate()
    good = calibration.result()
    assert NeuroSession(good).gaze_reliable
    bad = NeuroSession(replace(good, mapping_error=0.6))
    bad.update(full_face(iris=iris_for((0.5, 0.5))), t, S, S)
    assert not bad.gaze_reliable and bad.gaze is None
    assert bad.summary()["gaze_decoder_reliable"] is False
