"""머리 자세와 눈 특징을 같은 좌표계에서 다루는 시선 기하와 영상 기반 측정 품질.

좌표계
- 영상: 픽셀, x 오른쪽, y 아래. 좌우 반전하지 않은 원본이다.
- 카메라: 원점은 카메라 중심, x 오른쪽, y 아래, z 카메라에서 멀어지는 방향.
- 머리: 정면을 볼 때 카메라 좌표축과 나란하다. v_camera = R · v_head + t.
- 시선: 얼굴에서 응시점으로 향하는 단위 벡터 g (카메라를 보면 z < 0).
  yaw = atan2(-g_x, -g_z), pitch = asin(-g_y). 단위는 라디안이다.

홍채의 2D 상대 위치는 시선 벡터가 아니다. 여기서는 특징만 만들고, 시선 각도는
실제 3D 응시 주석으로 학습한 src/gaze_model.py의 회귀 모델만 출력한다.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

# (영상 왼쪽 눈꼬리, 영상 오른쪽 눈꼬리, 홍채 5점, 눈꺼풀 윤곽). 첫째가 영상 왼쪽 눈(피사체 오른눈).
EYES = (
    (33, 133, (468, 469, 470, 471, 472),
     (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)),
    (362, 263, (473, 474, 475, 476, 477),
     (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382)),
)  # fmt: skip
LID_PAIRS = (((160, 144), (158, 153)), ((385, 380), (387, 373)))
LANDMARK_COUNT = 478
PATCH_SIZE = (30, 18)  # 눈꼬리 축으로 정렬한 눈 영상 (가로, 세로)


def angles_to_vector(yaw, pitch) -> np.ndarray:
    yaw, pitch = np.asarray(yaw, float), np.asarray(pitch, float)
    return np.stack(
        [-np.sin(yaw) * np.cos(pitch), -np.sin(pitch), -np.cos(yaw) * np.cos(pitch)],
        axis=-1,
    )


def vector_to_angles(vector) -> np.ndarray:
    """(..., 3) 방향 벡터 → (..., 2) [yaw, pitch] 라디안."""
    v = np.asarray(vector, float)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(v).all() or (norm <= 0).any():
        raise ValueError("시선 벡터는 유한하고 0이 아니어야 합니다.")
    v = v / norm
    return np.stack(
        [np.arctan2(-v[..., 0], -v[..., 2]), np.arcsin(np.clip(-v[..., 1], -1, 1))],
        axis=-1,
    )


def angular_error_deg(a, b) -> np.ndarray:
    """두 3D 벡터 사이 각도. 같은 좌표계일 때만 의미가 있다."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    return np.degrees(np.arctan2(cross, (a * b).sum(axis=-1)))


def landmark_pixels(landmarks, width: int, height: int) -> np.ndarray | None:
    """랜드마크 → (478, 2) 픽셀. 점이 부족하거나 유한하지 않으면 None."""
    if landmarks is None or len(landmarks) < LANDMARK_COUNT:
        return None
    points = np.array([(p.x, p.y) for p in landmarks[:LANDMARK_COUNT]], dtype=float)
    points *= (width, height)
    return points if np.isfinite(points).all() else None


@dataclass(frozen=True)
class EyeMeasurement:
    """한쪽 눈의 특징. u, v, opening은 눈 폭을 1로 둔 무단위 값이다."""

    u: float  # 눈꼬리 중점 기준 홍채 중심의 가로 위치
    v: float  # 눈꼬리 축에 수직인 위치. 눈꺼풀을 기준으로 쓰지 않는다
    opening: float  # 눈꺼풀 벌어짐 / 눈 폭 (EAR)
    width_px: float


def measure_eye(points: np.ndarray, index: int) -> EyeMeasurement | None:
    """눈꼬리 축 좌표계의 홍채 위치.

    a = 오른쪽 눈꼬리 − 왼쪽 눈꼬리, n = a를 90° 돌린 벡터, m = 눈꼬리 중점일 때
    u = (I−m)·a/|a|², v = (I−m)·n/|a|². 평행이동·크기·머리 기울기(roll)에 불변이다.
    윗눈꺼풀은 세로 시선과 함께 움직이므로(Becker & Fuchs, 1988) v의 기준으로 쓰지 않는다.
    """
    left, right, iris, _ = EYES[index]
    a = points[right] - points[left]
    width = float(np.hypot(*a))
    if not math.isfinite(width) or width < 1e-6:
        return None
    offset = points[list(iris)].mean(axis=0) - (points[left] + points[right]) / 2
    normal = np.array([-a[1], a[0]])
    lids = [np.hypot(*(points[p] - points[q])) for p, q in LID_PAIRS[index]]
    return EyeMeasurement(
        float(offset @ a / width**2),
        float(offset @ normal / width**2),
        float(sum(lids) / (2 * width)),
        width,
    )


@dataclass(frozen=True)
class HeadState:
    """MediaPipe 얼굴 변환 행렬에서 얻은 머리 회전·위치 (카메라 좌표계)."""

    rotation: np.ndarray  # 3×3, 머리 → 카메라
    translation: np.ndarray  # cm. 보정하지 않은 카메라라 절대 거리는 근사값

    @property
    def angles(self) -> np.ndarray:
        """머리 정면 방향의 [yaw, pitch]와 roll (라디안)."""
        yaw, pitch = vector_to_angles(self.rotation @ np.array([0.0, 0.0, -1.0]))
        roll = math.atan2(self.rotation[1, 0], self.rotation[0, 0])
        return np.array([yaw, pitch, roll])


_FLIP = np.diag([1.0, -1.0, -1.0])  # MediaPipe(y 위, z 카메라 쪽) → 이 모듈의 좌표축


def head_state(matrix) -> HeadState | None:
    """facial_transformation_matrixes 4×4 → HeadState. 회전이 유효하지 않으면 None."""
    if matrix is None:
        return None
    m = np.asarray(matrix, float)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        return None
    u, s, vt = np.linalg.svd(m[:3, :3])
    if s[-1] < 1e-6 or np.linalg.det(u @ vt) < 0:
        return None
    return HeadState(_FLIP @ (u @ vt) @ _FLIP, _FLIP @ m[:3, 3])


def eye_patch(gray: np.ndarray, points: np.ndarray, index: int) -> np.ndarray:
    """눈꼬리를 고정 위치로 옮기는 닮음 변환으로 정렬한 눈 영상 (uint8)."""
    left, right, _, _ = EYES[index]
    w, h = PATCH_SIZE
    a = points[right] - points[left]
    scale = (0.76 * w) / max(float(np.hypot(*a)), 1e-6)
    angle = math.atan2(a[1], a[0])
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    m = (points[left] + points[right]) / 2
    warp = np.array(
        [[c, s, w / 2 - c * m[0] - s * m[1]], [-s, c, h / 2 + s * m[0] - c * m[1]]]
    )
    return cv2.warpAffine(
        gray, warp, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


@dataclass(frozen=True)
class EyeImageQuality:
    """눈꺼풀 윤곽 다각형 Mask 안에서 잰 영상 품질. 확률이 아니다."""

    glare: float  # 포화에 가까운 화소 비율 (안경 반사 등)
    contrast: float  # 5–95 백분위 밝기 차 / 255
    sharpness: float  # 라플라시안 표준편차 / 255
    pixels: int


def eye_image_quality(gray: np.ndarray, points: np.ndarray, index: int):
    """ROI를 잘라 눈 윤곽 Mask를 만들고 그 안의 화소만 센다. 화면 밖이면 None."""
    polygon = points[list(EYES[index][3])]
    height, width = gray.shape
    x0, y0 = np.floor(polygon.min(axis=0)).astype(int) - 1
    x1, y1 = np.ceil(polygon.max(axis=0)).astype(int) + 2
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height or x1 - x0 < 4 or y1 - y0 < 3:
        return None
    roi = gray[y0:y1, x0:x1]
    mask = np.zeros(roi.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(polygon - (x0, y0)).astype(np.int32)], 1)
    inside = roi[mask > 0]
    if inside.size < 8:
        return None
    low, high = np.percentile(inside, (5, 95))
    laplacian = cv2.Laplacian(roi, cv2.CV_32F)[mask > 0]
    return EyeImageQuality(
        float((inside >= 245).mean()),
        float((high - low) / 255),
        float(laplacian.std() / 255),
        int(inside.size),
    )
