"""가짜 랜드마크·궤적으로 안구운동 보조 지표(src/oculomotor.py)를 검증한다."""

import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.attention_detection import FocusZone
from src.oculomotor import (
    HEAD_LANDMARKS,
    HEAD_MODEL_POINTS,
    SUBJECT_LEFT_EYE_EAR,
    SUBJECT_RIGHT_EYE_EAR,
    AttentionStateDecoder,
    BlinkDetector,
    DepartureDirectionAnalyzer,
    FixationDetector,
    HeadPose,
    IntervalTracker,
    KalmanGaze,
    OculomotorMonitor,
    SaccadeDetector,
    camera_matrix,
    eye_aspect_ratio,
    fit_emissions,
    head_pose,
    mean_eye_aspect_ratio,
)

W, H = 640, 480


def lm(x, y):
    return SimpleNamespace(x=x, y=y)


def eye_landmarks(points, indices, cx, cy, width=0.06, opening=0.3):
    """EAR = opening 인 눈 하나를 정규화 좌표로 넣는다 (가로 width)."""
    half = width / 2
    v = width * opening / 2  # 위아래 반 높이 → EAR = 2v / width = opening
    p1, p2, p3, p4, p5, p6 = indices
    points[p1] = lm(cx - half, cy)
    points[p4] = lm(cx + half, cy)
    points[p2] = lm(cx - half / 3, cy - v)
    points[p3] = lm(cx + half / 3, cy - v)
    points[p6] = lm(cx - half / 3, cy + v)
    points[p5] = lm(cx + half / 3, cy + v)


def ear_face(opening):
    points = [lm(0.5, 0.5) for _ in range(478)]
    eye_landmarks(points, SUBJECT_RIGHT_EYE_EAR, 0.4, 0.4, opening=opening)
    eye_landmarks(points, SUBJECT_LEFT_EYE_EAR, 0.6, 0.4, opening=opening)
    return points


# --- EAR / 깜빡임 ----------------------------------------------------------


def test_eye_aspect_ratio_matches_construction():
    face = ear_face(0.3)
    assert eye_aspect_ratio(face, SUBJECT_RIGHT_EYE_EAR, W, W) == pytest.approx(0.3)
    assert mean_eye_aspect_ratio(face, W, W) == pytest.approx(0.3)
    assert eye_aspect_ratio(face[:100], SUBJECT_LEFT_EYE_EAR, W, W) is None


def test_blink_and_long_closure_are_separated():
    detector = BlinkDetector(threshold=0.2)
    t = 0
    for ear, frames in ((0.3, 10), (0.05, 5), (0.3, 10), (0.05, 30), (0.3, 3)):
        for _ in range(frames):
            detector.update(ear, t)
            t += 33
    assert len(detector.blinks) == 1  # 165 ms
    assert 100 < detector.blinks[0].duration_ms < 200
    assert len(detector.long_closures) == 1  # 990 ms
    assert not detector.closed


def test_blink_noise_and_missing_frames():
    detector = BlinkDetector(threshold=0.2, min_ms=50)
    detector.update(0.1, 0)
    assert detector.update(0.3, 20) is None  # 20 ms: 잡음
    detector.update(0.1, 100)
    assert (
        detector.update(None, 150) is None and not detector.closed
    )  # 미검출: 구간 중단
    assert detector.update(0.3, 250) is None


def test_blink_calibration_uses_personal_baseline():
    detector = BlinkDetector()
    assert detector.calibrate([0.28, 0.32, 0.30, None]) == pytest.approx(0.225)
    with pytest.raises(ValueError):
        detector.calibrate([])


# --- Kalman ----------------------------------------------------------------


def test_kalman_tracks_constant_velocity_and_predicts_through_gap():
    rng = np.random.default_rng(0)
    kalman = KalmanGaze()
    out = None
    for i in range(60):  # 2초, 0.1/초로 오른쪽 이동
        t = i * 33
        x = 0.4 + 0.1 * t / 1000 + rng.normal(0, 0.003)
        out = kalman.update(t, (x, 0.5))
    (x, y), (vx, vy) = out
    assert vx == pytest.approx(0.1, abs=0.05)
    assert y == pytest.approx(0.5, abs=0.01)
    (px, _), _ = kalman.update(60 * 33, None)  # 깜빡임 프레임: 예측만
    assert px > x


def test_kalman_reinitializes_after_long_gap():
    kalman = KalmanGaze(reset_gap_ms=500)
    kalman.update(0, (0.2, 0.2))
    assert kalman.update(100, None) is not None
    (x, y), (vx, vy) = kalman.update(2000, (0.8, 0.8))
    assert (x, y, vx, vy) == pytest.approx((0.8, 0.8, 0, 0))
    assert KalmanGaze().update(0, None) is None


# --- 고정 / 도약 ----------------------------------------------------------


def test_idt_fixations_split_on_jump_and_blink():
    detector = FixationDetector(dispersion=0.05, min_ms=100)
    t = 0
    for _ in range(10):
        detector.update(t, (0.30, 0.50))
        t += 33
    first = detector.update(t, (0.70, 0.50))  # 큰 점프 → 첫 고정 확정
    assert first is not None and first.x == pytest.approx(0.30)
    for _ in range(10):
        t += 33
        detector.update(t, (0.70, 0.50))
    second = detector.update(t + 33, None)  # 깜빡임 → 고정 종료
    assert second.x == pytest.approx(0.70)
    detector.update(t + 66, (0.5, 0.5))
    assert detector.finish() is None  # 너무 짧음
    assert len(detector.fixations) == 2


def test_adaptive_saccade_threshold_counts_jumps_only():
    rng = np.random.default_rng(1)
    detector = SaccadeDetector()
    t, x = 0, 0.4
    onsets = 0
    for i in range(200):
        if i in (60, 120, 180):
            x += 0.15 if x < 0.5 else -0.15  # 큰 도약
        onsets += detector.update(t, (x + rng.normal(0, 0.002), 0.5))
        t += 33
    assert onsets == 3
    ex, ey = detector.thresholds()
    assert ex > 0 and ey > 0
    assert detector.update(t, None) is False and not detector.in_saccade


# --- 머리 자세 --------------------------------------------------------------


def projected_face(yaw_deg=0.0, pitch_deg=0.0, w=W, h=H):
    # RQDecomp3x3와 같은 순서(R = Ry·Rx)로 회전을 만든다
    rvec = cv2.Rodrigues(
        cv2.Rodrigues(np.array([0.0, math.radians(yaw_deg), 0.0]))[0]
        @ cv2.Rodrigues(np.array([math.radians(pitch_deg), 0.0, 0.0]))[0]
    )[0]
    tvec = np.array([0.0, 0.0, 2000.0])
    image, _ = cv2.projectPoints(
        HEAD_MODEL_POINTS, rvec, tvec, camera_matrix(w, h), np.zeros(4)
    )
    points = [lm(0.5, 0.5) for _ in range(478)]
    for index, (u, v) in zip(HEAD_LANDMARKS, image.reshape(-1, 2)):
        points[index] = lm(u / w, v / h)
    return points


@pytest.mark.parametrize("yaw,pitch", [(0, 0), (30, 0), (-30, 0), (0, 15), (20, -10)])
def test_head_pose_recovers_rotation(yaw, pitch):
    pose = head_pose(projected_face(yaw, pitch), W, H)
    assert pose.yaw == pytest.approx(yaw, abs=1.0)
    assert pose.pitch == pytest.approx(pitch, abs=1.0)
    assert pose.roll == pytest.approx(0, abs=1.5)


def test_head_pose_needs_all_landmarks():
    assert head_pose([lm(0.5, 0.5)] * 10, W, H) is None


def test_interval_tracker_counts_only_long_runs():
    tracker = IntervalTracker(1000)
    tracker.update(0, True)
    assert tracker.update(500, False) is None  # 0.5초
    tracker.update(1000, True)
    assert tracker.update(1500, None) is None and tracker.active  # 판단 불가: 유지
    assert tracker.update(2500, False).duration_ms == 1500
    assert len(tracker.events) == 1


# --- HMM 디코더 -------------------------------------------------------------


def test_decoder_posterior_rises_and_recovers():
    decoder = AttentionStateDecoder()
    t = 0
    for _ in range(30):
        p_on = decoder.update(t, dict(gaze_out=False, head_turned=False))
        t += 33
    assert p_on < 0.05
    for _ in range(30):
        p_off = decoder.update(t, dict(gaze_out=True, head_turned=True))
        t += 33
    assert p_off > 0.95
    for _ in range(60):
        p_back = decoder.update(t, dict(gaze_out=False, head_turned=False))
        t += 33
    assert p_back < 0.1
    assert 0 < decoder.mean_p_off < 1


def test_decoder_ignores_unknown_and_missing_observations():
    decoder = AttentionStateDecoder(prior_off=0.3)
    assert decoder.update(0, dict(gaze_out=None, other=True)) == pytest.approx(0.3)
    with pytest.raises(ValueError):
        AttentionStateDecoder(emissions=dict(gaze_out=(0.0, 0.5)))


def test_fit_emissions_from_labels():
    frames = [(dict(gaze_out=True), True)] * 8 + [(dict(gaze_out=False), True)] * 2
    frames += [(dict(gaze_out=False), False)] * 9 + [(dict(gaze_out=True), False)]
    frames += [(dict(gaze_out=None), False)]
    p_on, p_off = fit_emissions(frames)["gaze_out"]
    assert p_on == pytest.approx(2 / 12)
    assert p_off == pytest.approx(9 / 12)


# --- 이탈 방향 ---------------------------------------------------------------

ZONE = FocusZone(0.4, 0.6, 0.4, 0.6)


def run_departures(analyzer, positions, out_ms=1500):
    t = 0
    for position in positions:
        analyzer.update(t, (0.5, 0.5), True)
        t += out_ms
        analyzer.update(t - out_ms + 1, position, True)
        analyzer.update(t, position, True)
        t += 1
        analyzer.update(t, (0.5, 0.5), True)
        t += 500
    return t


def test_repeated_direction_is_flagged():
    analyzer = DepartureDirectionAnalyzer(ZONE)
    # 영상 x 증가 = 응시자 기준 왼쪽, 영상 y 증가 = 아래
    run_departures(analyzer, [(0.75, 0.70)] * 3 + [(0.5, 0.2)])
    summary = analyzer.summary()
    assert summary["total"] == 4
    assert summary["dominant"] == "왼쪽 아래"
    assert summary["repeated_direction"] is True


def test_scattered_departures_are_not_repeated():
    analyzer = DepartureDirectionAnalyzer(ZONE)
    run_departures(analyzer, [(0.2, 0.5), (0.8, 0.5), (0.5, 0.2), (0.5, 0.8)])
    summary = analyzer.summary()
    assert summary["counts"] == {"오른쪽": 1, "왼쪽": 1, "위": 1, "아래": 1}
    assert summary["repeated_direction"] is False


def test_short_departure_and_blink_handling():
    analyzer = DepartureDirectionAnalyzer(ZONE)
    analyzer.update(0, (0.9, 0.5), True)
    assert analyzer.update(800, (0.5, 0.5), True) is None  # 0.8초: 세지 않음
    analyzer.update(1000, (0.9, 0.5), True)
    analyzer.update(1500, None, True)  # 깜빡임: 유지
    event, _ = analyzer.update(2500, (0.5, 0.5), True)
    assert event.duration_ms == 1500
    assert DepartureDirectionAnalyzer(ZONE).summary()["dominant"] is None


# --- 통합 -------------------------------------------------------------------


S = 640  # 통합 테스트는 정사각 프레임 (EAR·동공 비율이 정규화 좌표와 같게)


def full_face(opening=0.3, iris=(0.5, 0.5), yaw=0.0):
    """머리 자세용 눈꼬리(33, 263)는 투영값을 유지하고 그 옆으로 눈을 그린다."""
    points = projected_face(yaw, w=S, h=S)
    outer_r, outer_l = points[33], points[263]
    eyes = (
        (SUBJECT_RIGHT_EYE_EAR, (33, 133, 159, 145, 468), outer_r.x + 0.03, outer_r.y),
        (SUBJECT_LEFT_EYE_EAR, (362, 263, 386, 374, 473), outer_l.x - 0.03, outer_l.y),
    )
    v = 0.06 * opening / 2
    for ear_indices, (_, _, top, bottom, iris_i), cx, cy in eyes:
        eye_landmarks(points, ear_indices, cx, cy, opening=opening)
        # features.py의 동공 계산용 점 (위 159/386, 아래 145/374, 홍채 468/473)
        points[top] = lm(cx, cy - v)
        points[bottom] = lm(cx, cy + v)
        points[iris_i] = lm(cx - 0.03 + 0.06 * iris[0], cy - v + 2 * v * iris[1])
    return points


def test_monitor_end_to_end_summary():
    monitor = OculomotorMonitor(zone=ZONE)
    monitor.calibrate([0.3] * 10, [HeadPose(0, 0, 0)] * 5)
    t = 0
    script = (
        [full_face()] * 60
        + [full_face(opening=0.02)] * 5  # 깜빡임 165 ms
        + [full_face()] * 30
        + [full_face(iris=(0.9, 0.5))] * 45  # 시선 이탈 1.5초
        + [full_face()] * 30
        + [None] * 10  # 얼굴 미검출
        + [full_face()] * 30
    )
    features = []
    for face in script:
        features.append(monitor.update(face, t, S, S))
        t += 33
    monitor.finish()
    summary = monitor.summary()
    assert summary["blink_count"] == 1
    assert summary["departure_directions"]["total"] == 1
    assert summary["head_turn_count"] == 0
    assert summary["fixation_count"] >= 3
    assert 0 <= summary["mean_p_off_task"] <= 1
    out = [f.p_off_task for f in features[95:140]]
    assert max(out) > 0.9  # 이탈 구간에서 P(이탈) 상승
    assert features[-1].p_off_task < 0.2  # 복귀 후 회복
    assert features[172].face_detected is False


def test_monitor_detects_head_turn_with_centered_eyes():
    monitor = OculomotorMonitor(zone=ZONE, head_baseline=HeadPose(0, 0, 0))
    t = 0
    for face in [full_face()] * 10 + [full_face(yaw=40)] * 45 + [full_face()] * 10:
        monitor.update(face, t, S, S)
        t += 33
    assert monitor.summary()["head_turn_count"] == 1
