"""좌표계 변환, 시선 벡터, 눈 특징의 불변성."""

import math

import numpy as np
import pytest

from src import gaze_geometry as gg
from src import gaze_model as gm

RNG = np.random.default_rng(0)


def rotation(yaw=0.0, pitch=0.0, roll=0.0):
    y, p, r = np.radians([yaw, pitch, roll])
    ry = [[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]]
    rx = [[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]]
    rz = [[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]]
    return np.array(ry) @ rx @ rz


def eye_points(u=0.1, v=-0.05, width=40.0, opening=0.3):
    points = np.zeros((478, 2))
    for index, (left, right, iris, _) in enumerate(gg.EYES):
        center = np.array([200.0 + 100 * index, 150.0])
        points[left], points[right] = center - [width / 2, 0], center + [width / 2, 0]
        points[list(iris)] = center + [u * width, v * width]
        for upper, lower in gg.LID_PAIRS[index]:
            points[upper] = center - [0, opening * width / 2]
            points[lower] = center + [0, opening * width / 2]
    return points


def test_angles_and_vectors_are_inverse_and_follow_the_stated_axes():
    yaw, pitch = RNG.uniform(-1.2, 1.2, (2, 200))
    vector = gg.angles_to_vector(yaw, pitch)
    assert np.allclose(np.linalg.norm(vector, axis=-1), 1)
    assert np.allclose(gg.vector_to_angles(vector), np.column_stack([yaw, pitch]))
    assert np.allclose(gg.angles_to_vector(0.0, 0.0), [0, 0, -1])  # 카메라를 본다
    assert gg.angles_to_vector(0.0, 0.3)[1] < 0  # 위를 보면 y는 음수(영상 위쪽)


def test_angular_error_is_the_angle_between_vectors():
    a = gg.angles_to_vector(0.0, 0.0)
    assert gg.angular_error_deg(a, gg.angles_to_vector(math.radians(10), 0.0)) == (
        pytest.approx(10)
    )
    assert gg.angular_error_deg(a, a) == pytest.approx(0, abs=1e-5)
    assert gg.angular_error_deg(a, -a) == pytest.approx(180)


def test_eye_features_ignore_shift_scale_and_roll():
    points = eye_points()
    base = [gg.measure_eye(points, i) for i in (0, 1)]
    turn = rotation(roll=25)[:2, :2]
    moved = [gg.measure_eye(points @ turn.T * 1.7 + [30, -20], i) for i in (0, 1)]
    for a, b in zip(base, moved):
        assert (a.u, a.v, a.opening) == pytest.approx((b.u, b.v, b.opening))


def test_vertical_eye_feature_does_not_depend_on_eyelids():
    """기존 세로 특징은 눈꺼풀 사이 비율이라 눈꺼풀만 움직여도 변한다."""
    wide = gg.measure_eye(eye_points(opening=0.4), 0)
    narrow = gg.measure_eye(eye_points(opening=0.2), 0)
    assert wide.v == pytest.approx(narrow.v)
    assert narrow.opening == pytest.approx(wide.opening / 2)


def test_head_state_converts_mediapipe_axes_and_rejects_invalid_matrices():
    matrix = np.eye(4)
    matrix[:3, 3] = [2, 3, -50]  # MediaPipe: y 위, 얼굴은 z 음수 쪽
    head = gg.head_state(matrix)
    assert np.allclose(head.translation, [2, -3, 50])
    assert np.allclose(head.angles, 0)
    assert gg.head_state(None) is None
    assert gg.head_state(np.zeros((4, 4))) is None
    assert gg.head_state(np.full((4, 4), np.nan)) is None


def view(head_rotation, center=(320, 180), translation=(0.0, 0.0, 50.0)):
    return gm.normalize_view(
        head_rotation[None], np.array([translation]), np.array([center]), [(640, 360)]
    )


def test_normalized_head_angle_removes_roll_but_keeps_yaw_and_pitch():
    plain = view(rotation(yaw=20, pitch=10)).head[0]
    rolled = view(rotation(roll=30) @ rotation(yaw=20, pitch=10)).head[0]
    assert np.linalg.norm(rolled) == pytest.approx(np.linalg.norm(plain), abs=0.02)
    assert abs(plain[0]) == pytest.approx(math.radians(20), abs=0.01)
    assert view(rotation()).head[0] == pytest.approx([0, 0], abs=1e-9)


def test_normalization_matrix_is_a_rotation_and_round_trips_gaze():
    n = view(rotation(15, -8, 12), center=(400, 120)).matrix[0]
    assert np.allclose(n @ n.T, np.eye(3)) and np.linalg.det(n) == pytest.approx(1)
    gaze = gg.angles_to_vector(0.2, -0.3)
    assert np.allclose(n.T @ (n @ gaze), gaze)


def test_camera_plane_point_compensates_head_movement():
    """머리를 옮겨도 같은 화면 점을 보면 카메라 평면 교점은 같다."""
    target = np.array([5.0, 12.0, 0.0])
    heads = np.array([[0, 0, 50.0], [8, -3, 45], [-10, 2, 60]])
    gaze = target - heads
    gaze /= np.linalg.norm(gaze, axis=1, keepdims=True)
    assert np.allclose(gm.camera_plane_point(heads, gaze), target[:2])
    assert np.isnan(gm.camera_plane_point([0, 0, 50.0], [0, 0, 1.0])).all()
