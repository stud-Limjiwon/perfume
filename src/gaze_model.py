"""머리 자세 보정 양안 시선 회귀와 5점 개인 보정.

1. 정규화: 카메라를 얼굴 쪽으로 돌리고 머리 기울기를 없앤 가상 카메라 N에서 계산한다.
   얼굴이 영상 어디에 있는지를 입력으로 주지 않으므로 "학습 사진은 모두 화면을 본다"는
   데이터 편향을 지름길로 쓰지 못한다.
2. 눈별 회귀: 각 눈이 [홍채 위치, 눈꺼풀, 머리 각도]의 2차항과 정렬한 눈 영상으로
   정규화 시선각을 따로 예측한다(ridge). 한쪽 눈을 못 써도 다른 눈으로 계산된다.
3. 융합: 쓸 수 있는 눈의 평균. 오차 분산 역수 가중도 시험했지만 참가자 독립 평가에서
   더 낫지 않아(docs/gaze_engine.md) 단순한 쪽을 쓴다.
4. 보정: 시선과 카메라 평면의 교점 p(cm)를 화면 좌표(0~1)로 바꾸는 아핀 변환을,
   학습 참가자들에게서 얻은 사전분포와 보정점 5개로 MAP 추정한다. 화면 크기도 함께 추정한다.

눈 크기·대비·선명도·머리 각도로 예측한 오차 크기 sigma는 판정 보류에만 쓴다.
교차검증 잔차로 학습한 상대적 불확실성이며 "맞을 확률"이 아니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from config.settings import PROJECT_ROOT
from src import gaze_geometry as gg

MODEL_PATH = PROJECT_ROOT / "config" / "gaze_model_v1.npz"
FOCAL_PER_WIDTH = 0.80  # MPIIFaceGaze 노트북 15대 보정값의 평균. 사용자 웹캠에는 근사
_MEDIAPIPE_FOCAL_PER_HEIGHT = 0.5 / math.tan(math.radians(63.0) / 2)
PATCH_WEIGHT = 1 / 3  # 표준화한 영상 화소와 저차원 특징의 상대 크기


def _frame(ray: np.ndarray, x_axis: np.ndarray) -> np.ndarray:
    """z축이 ray를 향하고 x축이 x_axis에 가장 가까운 회전행렬 (행 = 새 좌표축)."""
    z = ray / np.linalg.norm(ray, axis=-1, keepdims=True)
    y = np.cross(z, x_axis)
    y /= np.linalg.norm(y, axis=-1, keepdims=True)
    return np.stack([np.cross(y, z), y, z], axis=-2)


@dataclass(frozen=True)
class NormalizedView:
    """n개 표본의 정규화 결과. 시선은 g_camera = Nᵀ · g_normalized 로 되돌린다."""

    matrix: np.ndarray  # n×3×3
    head: np.ndarray  # n×2 정규화 좌표계의 머리 [yaw, pitch] (라디안)
    position: np.ndarray  # n×3 얼굴 위치 근사 (cm, 카메라 좌표계)


def normalize_view(rotation, translation, eye_center, frame_size) -> NormalizedView:
    """rotation n×3×3·translation n×3 (HeadState), eye_center n×2 px, frame_size n×2."""
    size = np.asarray(frame_size, float)
    ray = np.concatenate(
        [
            (np.asarray(eye_center, float) - size / 2) / (FOCAL_PER_WIDTH * size[:, :1]),
            np.ones((len(size), 1)),
        ],
        axis=1,
    )
    unit_x = np.broadcast_to([1.0, 0.0, 0.0], ray.shape)
    # MediaPipe는 세로 화각 63°를 가정한다. 시선축 기준 회전만 빼내 실제 화각의 축에 다시 붙인다.
    relative = _frame(np.asarray(translation, float), unit_x) @ rotation
    head = np.swapaxes(_frame(ray, unit_x), -1, -2) @ relative
    matrix = _frame(ray, head[:, :, 0])
    forward = -(matrix @ head)[:, :, 2]
    depth = (
        np.asarray(translation, float)[:, 2]
        * (FOCAL_PER_WIDTH * size[:, 0])
        / (_MEDIAPIPE_FOCAL_PER_HEIGHT * size[:, 1])
    )
    return NormalizedView(matrix, gg.vector_to_angles(forward), ray * depth[:, None])


def low_features(eyes, head, limits=None) -> np.ndarray:
    """한쪽 눈 [u, v, opening]과 머리 [yaw, pitch] → 1·2차항 20개.

    limits(2×5)를 주면 학습 범위로 자른다. 2차항이 범위 밖에서 폭주하지 않게 한다.
    """
    x = np.column_stack([np.asarray(eyes)[:, :3], head])
    if limits is not None:
        x = np.clip(x, limits[0], limits[1])
    pairs = [x[:, i] * x[:, j] for i in range(5) for j in range(i, 5)]
    return np.column_stack([x, *pairs])


def patch_features(patches) -> np.ndarray:
    """눈 영상별 평균 0·표준편차 1. 조명 크기 변화의 영향을 줄인다."""
    x = np.asarray(patches, float).reshape(len(patches), -1)
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 4.0)


def noise_features(eyes, quality, head) -> np.ndarray:
    """오차 분산 회귀의 입력. 모든 열은 클수록 측정 조건이 나쁘다.

    가중치를 0 이상으로 제한해, 흐리거나 고개를 돌렸는데 불확실성이 줄어드는 일을 막는다.
    제약이 없으면 '가까이 앉으면 눈도 크고 시선 범위도 넓다'는 교란 때문에 부호가 뒤집힌다.
    """
    eyes, q = np.asarray(eyes, float), np.nan_to_num(np.asarray(quality, float))
    return np.column_stack(
        [
            -eyes[:, 2],
            -np.log(np.maximum(eyes[:, 3], 1.0)),
            -q[:, 1],
            -np.log(q[:, 2] + 0.01),
            np.minimum(q[:, 0], 0.5),
            np.abs(head[:, 0]),
            np.abs(head[:, 1]),
        ]
    )


def camera_plane_point(position, gaze) -> np.ndarray:
    """얼굴 위치에서 시선을 따라가 카메라 평면(z=0, 노트북 화면과 거의 같음)과 만나는 점 (cm).

    시선이 평면과 거의 나란하거나 반대쪽이면 교점이 없으므로 NaN.
    """
    position, gaze = np.asarray(position, float), np.asarray(gaze, float)
    toward = gaze[..., 2] < -0.1
    step = np.where(toward, -position[..., 2] / np.where(toward, gaze[..., 2], -1), np.nan)
    return position[..., :2] + step[..., None] * gaze[..., :2]


@dataclass(frozen=True)
class GazeEstimate:
    """한 프레임의 시선 추정. 각도는 카메라 좌표계 라디안."""

    vector: np.ndarray
    sigma: float  # 예측한 각도 오차 크기 (라디안, 축별 RMS)
    point: np.ndarray  # 카메라 평면 교점 (cm)
    eyes: tuple[bool, bool]  # 계산에 쓴 눈 (영상 왼쪽, 오른쪽)
    outside_training: bool  # 머리 각도가 학습 데이터 범위를 벗어남


class GazeModel:
    """학습된 가중치로 예측만 한다. 행렬 곱 몇 번이라 CPU에서 바로 계산된다."""

    def __init__(self, parameters: dict) -> None:
        self.p = {k: np.asarray(v) for k, v in parameters.items()}

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> GazeModel:
        with np.load(path, allow_pickle=False) as data:
            return cls({k: data[k] for k in data.files})

    def _eye(self, side, eyes, patches, quality, head):
        p = self.p
        low = (low_features(eyes, head, p["input_range"]) - p["low_mean"][side]) / p["low_std"][side]
        x = np.column_stack([low, PATCH_WEIGHT * patch_features(patches)])
        angles = x @ p["weights"][side] + p["bias"][side]
        z = noise_features(eyes, quality, head)
        z = np.clip((z - p["noise_mean"][side]) / p["noise_std"][side], -3, 3)
        return angles, np.exp(z @ p["noise_weights"][side] + p["noise_bias"][side])

    def predict(self, eyes, patches, quality, view: NormalizedView, usable=None):
        """n×2(눈)×… 배열 입력 → (카메라 시선 n×3, sigma n). 쓸 눈이 없는 행은 NaN·inf."""
        n = len(view.head)
        usable = np.ones((n, 2), bool) if usable is None else np.asarray(usable, bool)
        angles, variance = zip(
            *(
                self._eye(i, eyes[:, i], patches[:, i], quality[:, i], view.head)
                for i in (0, 1)
            )
        )
        count = usable.sum(axis=1, keepdims=True)
        share = np.where(count > 0, usable / np.maximum(count, 1), np.nan)
        fused = np.einsum("ni,nij->nj", share, np.stack(angles, axis=1))
        # 두 눈의 오차는 상관이 커서 개수만큼 줄지 않는다. 평균 분산을 그대로 쓴다.
        sigma = np.sqrt(np.einsum("ni,ni->n", share, np.stack(variance, axis=1)))
        vector = np.einsum("nji,nj->ni", view.matrix, gg.angles_to_vector(*fused.T))
        return vector, np.where(np.isfinite(sigma), sigma, np.inf)

    def quality_ok(self, eye, quality) -> bool:
        """학습 사진의 최저 품질(하위 0.1%)보다 작거나 흐린 눈은 쓰지 않는다."""
        values = (eye.width_px, quality.contrast, quality.sharpness)
        return all(v >= low for v, low in zip(values, self.p["quality_min"]))

    def estimate(self, points, gray, head: gg.HeadState, usable=(True, True)):
        """실시간 한 프레임. 쓸 수 있는 눈이 없으면 None."""
        eyes = [gg.measure_eye(points, i) for i in (0, 1)]
        usable = [bool(u and e is not None) for u, e in zip(usable, eyes)]
        quality = [gg.eye_image_quality(gray, points, i) for i in (0, 1)]
        usable = [
            u and q is not None and self.quality_ok(e, q)
            for u, e, q in zip(usable, eyes, quality)
        ]
        if not any(usable):
            return None
        corners = points[[33, 133, 362, 263]].mean(axis=0)
        height, width = gray.shape
        view = normalize_view(
            head.rotation[None], head.translation[None], corners[None], [(width, height)]
        )
        zero = (0.0, 0.0, 0.0, 1.0)
        e = np.array([[(m.u, m.v, m.opening, m.width_px) if m else zero for m in eyes]])
        q = np.array(
            [[(m.glare, m.contrast, m.sharpness, m.pixels) if m else zero for m in quality]]
        )
        patches = np.stack([gg.eye_patch(gray, points, i) for i in (0, 1)])[None]
        vector, sigma = self.predict(e, patches, q, view, [usable])
        low, high = self.p["input_range"][:, 3:]
        return GazeEstimate(
            vector[0],
            float(sigma[0]),
            camera_plane_point(view.position, vector)[0],
            tuple(usable),
            bool(((view.head[0] < low) | (view.head[0] > high)).any()),
        )


@lru_cache(maxsize=1)
def default_model() -> GazeModel:
    return GazeModel.load()


# 화면 크기 배율 k의 후보와 사전분포. 1 = 학습 자료의 노트북 화면(약 33×20 cm 안팎)
SCREEN_SCALES = np.exp(np.linspace(math.log(0.4), math.log(2.5), 23))
SCREEN_SCALE_LOG_SD = 0.5
CAMERA_OFFSET_SD = (0.1, 0.2)  # 웹캠이 화면 위 가운데에서 벗어난 정도 (화면 비율)


@dataclass(frozen=True)
class ScreenMap:
    """카메라 평면 점 p(cm) → 화면 좌표(왼쪽 위 0, 오른쪽 아래 1)의 개인별 아핀 변환."""

    coefficients: np.ndarray  # 3×2: [p_x, p_y, 1] · C = [u, v]
    residual: np.ndarray  # 보정점 잔차 RMS (화면 비율)
    noise: np.ndarray  # 이 화면에서 예상되는 시선 위치 오차의 표준편차 (화면 비율)
    scale: float  # 추정한 화면 크기 배율

    def to_screen(self, point) -> np.ndarray:
        point = np.asarray(point, float)
        ones = np.ones((*point.shape[:-1], 1))
        return np.concatenate([point, ones], axis=-1) @ self.coefficients


def _scaled_prior(mean, cov, noise_var, k):
    """화면이 k배 크면 같은 cm가 화면 비율로는 1/k배가 된다. 웹캠은 위쪽 가운데로 둔다."""
    anchor = np.array([0.5, 0.0])
    m = np.asarray(mean, float) / k
    m[:, 2] = (np.asarray(mean)[:, 2] - anchor) / k + anchor
    c = np.asarray(cov, float) / k**2
    c[:, 2, 2] += np.square(CAMERA_OFFSET_SD)
    return m, c, np.asarray(noise_var, float) / k**2


def fit_screen_map(points, targets, prior_mean, prior_cov, noise_var) -> ScreenMap:
    """화면 크기 k는 주변가능도 최대화로, 아핀 변환 C는 축마다 MAP으로 추정한다.

    t = [p,1]·C + ε,  C ~ N(C₀(k), Σ₀(k)),  ε ~ N(0, σ²/k²)
    k* = argmax Σ_축 log N(t; X C₀(k), X Σ₀(k) Xᵀ + σ² I) + log N(log k; 0, 0.5²)
    k를 비교할 때는 잡음 σ²을 고정한다. 함께 줄이면 잡음이 작은 큰 화면 쪽으로 치우친다.
    보정점이 적거나 잡음이 크면 학습 참가자 평균 C₀ 쪽으로, 많으면 개인 값 쪽으로 간다.
    """
    x = np.column_stack([np.asarray(points, float), np.ones(len(points))])
    y = np.asarray(targets, float)
    if len(x) < 3 or y.shape != (len(x), 2) or not np.isfinite(x).all():
        raise ValueError("유효한 보정점이 3개 이상 필요합니다.")
    best = None
    for k in SCREEN_SCALES:
        m, c, noise = _scaled_prior(prior_mean, prior_cov, noise_var, k)
        evidence, columns = -0.5 * (math.log(k) / SCREEN_SCALE_LOG_SD) ** 2, []
        for axis in (0, 1):
            signal, eye = x @ c[axis] @ x.T, np.eye(len(x))
            error = y[:, axis] - x @ m[axis]
            s = signal + noise_var[axis] * eye
            evidence -= 0.5 * (error @ np.linalg.solve(s, error))
            evidence -= 0.5 * np.linalg.slogdet(s)[1]
            gain = c[axis] @ x.T @ np.linalg.inv(signal + noise[axis] * eye)
            columns.append(m[axis] + gain @ error)  # 사후평균 = MAP
        if best is None or evidence > best[0]:
            best = evidence, np.column_stack(columns), np.sqrt(noise), float(k)
    _, coefficients, noise, k = best
    residual = np.sqrt(((x @ coefficients - y) ** 2).mean(axis=0))
    return ScreenMap(coefficients, residual, noise, k)


def outside_distance(uv, noise, margin=0.0) -> np.ndarray:
    """화면 사각형 밖으로 나간 정도 − 허용 오차. 단위는 예상 위치 오차의 표준편차.

    0 = 허용 경계, 음수 = 안쪽, 양수 = 바깥. noise는 축별 표준편차(화면 비율).
    """
    uv = np.asarray(uv, float)
    return (np.maximum(-uv, uv - 1) / np.asarray(noise, float)).max(axis=-1) - margin
