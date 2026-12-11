"""안구운동(oculomotor) 신호에서 주의 상태를 해독(decoding)하는 뇌공학 보조 모듈.

웹캠 랜드마크를 "비침습 신경 신호의 대리 지표"로 보고, BCI·신경 해독에서 쓰는
방법을 그대로 적용한다. 기존 이탈 판정(src/attention_detection.py)은 바꾸지 않으며,
여기서 계산한 값은 감독자 검토용 보조 지표다. 근거는 docs/neuro_basis.md.

구성
1. 눈 깜빡임: Eye Aspect Ratio(EAR) 기반 깜빡임·긴 눈 감음 검출
2. Kalman 필터: 동공 위치를 상태공간 모델로 평활화하고 속도를 추정 (BCI 디코더 방식)
3. 고정·도약 분리: I-DT 고정 검출 + 중앙값 기반 적응형 속도 임계값 도약 검출
4. 머리 자세: solvePnP로 yaw/pitch/roll을 추정해 "눈은 가운데, 머리는 돌린" 경우를 잡음
5. 주의 상태 디코더: 2상태 HMM 전방 필터로 P(과제 이탈)을 프레임마다 갱신 (수동형 BCI)
6. 이탈 방향 분석: 같은 방향으로 반복되는 이탈과 흩어진 시선 회피를 구분하는 지표

한계: 웹캠 30 FPS로는 미세도약(microsaccade)과 동공 지름(pupillometry)을 잴 수 없다.
도약 수는 큰 도약만 대략 세며, 이 값만으로 부정행위를 판단하지 않는다.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from statistics import median

import numpy as np

from config import neuro_settings as ns
from config.settings import DEPARTURE_SECONDS
from src.attention_detection import FocusZone
from src.features import pupil_position

# ---------------------------------------------------------------------------
# 1. 눈 깜빡임 (EAR)
# ---------------------------------------------------------------------------

# MediaPipe Face Landmarker 번호. 순서는 EAR 식의 p1..p6 (p1·p4 눈꼬리, p2·p3 위, p6·p5 아래)
SUBJECT_RIGHT_EYE_EAR = (33, 160, 158, 133, 153, 144)
SUBJECT_LEFT_EYE_EAR = (362, 385, 387, 263, 373, 380)


def _xy(landmarks, index: int, width: int, height: int) -> np.ndarray:
    point = landmarks[index]
    return np.array([point.x * width, point.y * height], dtype=float)


def eye_aspect_ratio(landmarks, indices, width: int, height: int) -> float | None:
    """EAR = (|p2-p6| + |p3-p5|) / (2|p1-p4|). 계산할 수 없으면 None."""
    if len(landmarks) <= max(indices):
        return None
    p1, p2, p3, p4, p5, p6 = (_xy(landmarks, i, width, height) for i in indices)
    horizontal = float(np.linalg.norm(p1 - p4))
    if horizontal == 0 or not math.isfinite(horizontal):
        return None
    ear = (float(np.linalg.norm(p2 - p6)) + float(np.linalg.norm(p3 - p5))) / (
        2 * horizontal
    )
    return ear if math.isfinite(ear) else None


def mean_eye_aspect_ratio(landmarks, width: int, height: int) -> float | None:
    """두 눈 EAR 평균. 깜빡임은 양안이 함께 일어나므로 평균이 잡음에 강하다."""
    values = [
        ear
        for eye in (SUBJECT_RIGHT_EYE_EAR, SUBJECT_LEFT_EYE_EAR)
        if (ear := eye_aspect_ratio(landmarks, eye, width, height)) is not None
    ]
    return sum(values) / len(values) if values else None


@dataclass(frozen=True)
class Interval:
    """시작·끝 시각(ms)이 있는 사건 하나."""

    start_ms: int
    end_ms: int

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


class BlinkDetector:
    """EAR이 임계값 아래로 내려갔다 올라오면 깜빡임 1회.

    BLINK_MAX_MS보다 긴 감김은 깜빡임이 아니라 "긴 눈 감음"으로 따로 센다
    (생각할 때 눈을 감는 행동과 졸음을 구분해 보기 위함).
    """

    def __init__(
        self,
        threshold: float = ns.EAR_CLOSED_THRESHOLD,
        min_ms: int = ns.BLINK_MIN_MS,
        max_ms: int = ns.BLINK_MAX_MS,
    ) -> None:
        if not 0 < threshold < 1:
            raise ValueError("EAR 임계값은 0과 1 사이여야 합니다.")
        self.threshold = threshold
        self.min_ms = min_ms
        self.max_ms = max_ms
        self.blinks: list[Interval] = []
        self.long_closures: list[Interval] = []
        self._closed_since: int | None = None
        self._last_valid_ms: int | None = None

    @property
    def closed(self) -> bool:
        return self._closed_since is not None

    def calibrate(self, open_eye_ears, ratio: float = ns.EAR_BASELINE_RATIO) -> float:
        """눈을 뜬 상태의 EAR 표본으로 개인 임계값을 정한다."""
        values = [v for v in open_eye_ears if v is not None and math.isfinite(v)]
        if not values:
            raise ValueError("EAR 표본이 없습니다.")
        self.threshold = median(values) * ratio
        return self.threshold

    def update(self, ear: float | None, timestamp_ms: int) -> Interval | None:
        """깜빡임(또는 긴 감김)이 끝난 프레임에서 그 사건을 반환한다."""
        if ear is None or not math.isfinite(ear):
            self._closed_since = None
            self._last_valid_ms = None
            return None  # 관측 공백은 눈 감음으로 이어 붙이지 않는다.
        if (
            self._last_valid_ms is not None
            and timestamp_ms - self._last_valid_ms > 1000
        ):
            self._closed_since = None
        self._last_valid_ms = timestamp_ms
        if ear < self.threshold:
            if self._closed_since is None:
                self._closed_since = timestamp_ms
            return None
        if self._closed_since is None:
            return None
        event = Interval(self._closed_since, timestamp_ms)
        self._closed_since = None
        if event.duration_ms < self.min_ms:
            return None
        (self.long_closures if event.duration_ms > self.max_ms else self.blinks).append(
            event
        )
        return event


# ---------------------------------------------------------------------------
# 2. Kalman 필터 (등속 모델)
# ---------------------------------------------------------------------------


class KalmanGaze:
    """상태 [x, y, vx, vy]의 등속 Kalman 필터.

    운동피질 BCI에서 손 궤적을 해독할 때 쓰는 Kalman 디코더와 같은 구조다
    (Wu et al., 2006). 관측이 없는 프레임(깜빡임)은 예측만 수행한다.
    """

    def __init__(
        self,
        process_noise: float = ns.KALMAN_PROCESS_NOISE,
        measurement_noise: float = ns.KALMAN_MEASUREMENT_NOISE,
        reset_gap_ms: int = 1000,
    ) -> None:
        self.q = process_noise
        self.r = measurement_noise
        self.reset_gap_ms = reset_gap_ms
        self.state: np.ndarray | None = None
        self.cov: np.ndarray | None = None
        self._t: int | None = None
        self._last_measured: int | None = None

    def update(
        self, timestamp_ms: int, measurement: tuple[float, float] | None
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """((x, y), (vx, vy))를 반환한다. 속도 단위는 동공 비율/초."""
        gap = (
            None if self._last_measured is None else timestamp_ms - self._last_measured
        )
        if self.state is None or (gap is not None and gap > self.reset_gap_ms):
            if measurement is None:
                self.state = None
                return None
            self.state = np.array([*measurement, 0.0, 0.0])
            self.cov = np.diag([self.r, self.r, 1.0, 1.0])
            self._t = self._last_measured = timestamp_ms
            return self._output()

        dt = max((timestamp_ms - self._t) / 1000, 0.0)
        self._t = timestamp_ms
        if dt > 0:
            f = np.eye(4)
            f[0, 2] = f[1, 3] = dt
            g = np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]], dtype=float)
            q = np.zeros((4, 4))
            q[np.ix_([0, 2], [0, 2])] = g
            q[np.ix_([1, 3], [1, 3])] = g
            self.state = f @ self.state
            self.cov = f @ self.cov @ f.T + self.q * q
        if measurement is not None:
            h = np.zeros((2, 4))
            h[0, 0] = h[1, 1] = 1
            s = h @ self.cov @ h.T + self.r * np.eye(2)
            k = self.cov @ h.T @ np.linalg.inv(s)
            self.state = self.state + k @ (np.asarray(measurement) - h @ self.state)
            self.cov = (np.eye(4) - k @ h) @ self.cov
            self._last_measured = timestamp_ms
        return self._output()

    def _output(self):
        x, y, vx, vy = (float(v) for v in self.state)
        return (x, y), (vx, vy)


# ---------------------------------------------------------------------------
# 3. 고정(fixation)·도약(saccade)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fixation(Interval):
    x: float
    y: float


class FixationDetector:
    """I-DT 고정 검출. 긴 정면 응시에서도 프레임 목록을 무한히 복사하지 않는다."""

    def __init__(self, dispersion=ns.FIXATION_DISPERSION, min_ms=ns.FIXATION_MIN_MS):
        self.dispersion, self.min_ms = dispersion, min_ms
        self.fixations = []
        self._count = 0

    def _begin(self, t, x, y):
        self._start = self._end = t
        self._xmin = self._xmax = self._sx = x
        self._ymin = self._ymax = self._sy = y
        self._count = 1

    def _flush(self):
        if not self._count:
            return None
        event = Fixation(
            self._start, self._end, self._sx / self._count, self._sy / self._count
        )
        self._count = 0
        if event.duration_ms < self.min_ms:
            return None
        self.fixations.append(event)
        return event

    def update(self, timestamp_ms, position):
        if position is None:
            return self._flush()
        x, y = position
        if not self._count:
            self._begin(timestamp_ms, x, y)
            return None
        xmin, xmax = min(self._xmin, x), max(self._xmax, x)
        ymin, ymax = min(self._ymin, y), max(self._ymax, y)
        if xmax - xmin + ymax - ymin <= self.dispersion:
            self._xmin, self._xmax, self._ymin, self._ymax = xmin, xmax, ymin, ymax
            self._sx += x
            self._sy += y
            self._count += 1
            self._end = timestamp_ms
            return None
        event = self._flush()
        self._begin(timestamp_ms, x, y)
        return event

    def finish(self):
        return self._flush()


class SaccadeDetector:
    """Engbert & Kliegl(2003) 방식의 적응형 타원 속도 임계값으로 도약 시작을 센다.

    임계값 η = λ·σ, σ = sqrt(median(v²) − median(v)²) (축마다, 최근 표본 기준).
    중앙값을 쓰므로 도약 자체가 표본에 섞여도 임계값이 크게 흔들리지 않는다.
    """

    def __init__(
        self,
        lam: float = ns.SACCADE_LAMBDA,
        window: int = ns.SACCADE_VELOCITY_WINDOW,
        min_velocity: float = ns.SACCADE_MIN_VELOCITY,
        min_samples: int = 10,
    ) -> None:
        self.lam = lam
        self.min_velocity = min_velocity
        self.min_samples = min_samples
        self._vx: deque[float] = deque(maxlen=window)
        self._vy: deque[float] = deque(maxlen=window)
        self._prev: tuple[int, float, float] | None = None
        self.in_saccade = False
        self.onsets: list[int] = []

    def _eta(self, values) -> float:
        arr = np.asarray(values)
        sigma = math.sqrt(
            max(float(np.median(arr**2)) - float(np.median(arr)) ** 2, 0.0)
        )
        return max(self.lam * sigma, self.min_velocity)

    def thresholds(self) -> tuple[float, float] | None:
        if len(self._vx) < self.min_samples:
            return None
        return self._eta(self._vx), self._eta(self._vy)

    def update(self, timestamp_ms: int, position: tuple[float, float] | None) -> bool:
        """이 프레임에서 도약이 시작되었으면 True."""
        if position is None:
            self._prev = None
            self.in_saccade = False
            return False
        previous, self._prev = self._prev, (timestamp_ms, *position)
        if previous is None:
            return False
        dt = (timestamp_ms - previous[0]) / 1000
        if dt <= 0:
            return False
        vx = (position[0] - previous[1]) / dt
        vy = (position[1] - previous[2]) / dt
        eta = self.thresholds()  # 현재 속도를 넣기 전에 계산
        self._vx.append(vx)
        self._vy.append(vy)
        if eta is None:
            return False
        fast = (vx / eta[0]) ** 2 + (vy / eta[1]) ** 2 > 1
        onset = fast and not self.in_saccade
        self.in_saccade = fast
        if onset:
            self.onsets.append(timestamp_ms)
        return onset


# ---------------------------------------------------------------------------
# 4. 머리 자세
# ---------------------------------------------------------------------------

# 일반 얼굴 3D 모델(mm). 카메라 좌표계와 같은 방향(x 오른쪽, y 아래, z 카메라에서 멀어짐)
HEAD_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),  # 코끝
        (0.0, 330.0, 65.0),  # 턱
        (-225.0, -170.0, 135.0),  # 영상 왼쪽 눈꼬리 (피사체 오른눈 바깥)
        (225.0, -170.0, 135.0),  # 영상 오른쪽 눈꼬리 (피사체 왼눈 바깥)
        (-150.0, 150.0, 125.0),  # 영상 왼쪽 입꼬리
        (150.0, 150.0, 125.0),  # 영상 오른쪽 입꼬리
    ]
)
HEAD_LANDMARKS = (1, 152, 33, 263, 61, 291)


@dataclass(frozen=True)
class HeadPose:
    """도 단위. 정면이면 모두 0 근처. yaw: 좌우, pitch: 상하, roll: 기울기."""

    yaw: float
    pitch: float
    roll: float


def camera_matrix(width: int, height: int) -> np.ndarray:
    """보정하지 않은 웹캠 근사: 초점거리 ≈ 영상 폭, 주점 = 영상 중심."""
    return np.array(
        [[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]], dtype=float
    )


def head_pose(landmarks, width: int, height: int) -> HeadPose | None:
    import cv2

    if len(landmarks) <= max(HEAD_LANDMARKS):
        return None
    image_points = np.array(
        [_xy(landmarks, i, width, height) for i in HEAD_LANDMARKS], dtype=float
    )
    if not np.all(np.isfinite(image_points)):
        return None
    if np.linalg.matrix_rank(image_points - image_points.mean(axis=0)) < 2:
        return None
    try:
        ok, rvec, _ = cv2.solvePnP(
            HEAD_MODEL_POINTS,
            image_points,
            camera_matrix(width, height),
            np.zeros(4),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        return None
    if not ok:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    pitch, yaw, roll = cv2.RQDecomp3x3(rotation)[0]
    return HeadPose(float(yaw), float(pitch), float(roll))


class IntervalTracker:
    """조건이 threshold_ms보다 오래 이어진 구간을 사건으로 센다.

    None 입력은 판단할 수 없는 프레임으로 보고 직전 상태를 유지한다
    (기존 DepartureDetector의 깜빡임 처리와 같은 규칙).
    """

    def __init__(self, threshold_ms: int) -> None:
        self.threshold_ms = threshold_ms
        self.events: list[Interval] = []
        self._since: int | None = None

    @property
    def active(self) -> bool:
        return self._since is not None

    def update(self, timestamp_ms: int, condition: bool | None) -> Interval | None:
        if condition is None:
            return None
        if condition:
            if self._since is None:
                self._since = timestamp_ms
            return None
        return self.close(timestamp_ms)

    def close(self, timestamp_ms: int) -> Interval | None:
        if self._since is None:
            return None
        event = Interval(self._since, timestamp_ms)
        self._since = None
        if event.duration_ms <= self.threshold_ms:
            return None
        self.events.append(event)
        return event


# ---------------------------------------------------------------------------
# 5. 주의 상태 디코더 (2상태 HMM 전방 필터)
# ---------------------------------------------------------------------------


class AttentionStateDecoder:
    """숨은 상태 {집중, 이탈}을 관측(이진 특징)으로 추정하는 HMM 전방 필터.

    수동형 BCI(Zander & Kothe, 2011)가 사용자의 의도적 명령 없이 인지 상태를
    추정하는 방식이다. 상태 전이 확률은 프레임 간격에 맞춰 연속시간으로 환산한다.
    반환값 P(이탈)은 판정이 아니라 연속적인 정황 지표다.
    """

    def __init__(
        self,
        on_to_off_per_s: float = ns.HMM_ON_TO_OFF_PER_S,
        off_to_on_per_s: float = ns.HMM_OFF_TO_ON_PER_S,
        emissions: dict[str, tuple[float, float]] | None = None,
        prior_off: float = 0.05,
    ) -> None:
        self.on_to_off = on_to_off_per_s
        self.off_to_on = off_to_on_per_s
        self.emissions = dict(ns.HMM_EMISSIONS if emissions is None else emissions)
        for key, (p_on, p_off) in self.emissions.items():
            if not (0 < p_on < 1 and 0 < p_off < 1):
                raise ValueError(f"{key}: 관측 확률은 0과 1 사이여야 합니다.")
        self.p_off = prior_off
        self._t: int | None = None
        self._start: int | None = None
        self._area = 0.0  # P(이탈)의 시간 적분 (ms)

    def update(self, timestamp_ms: int, observations: dict[str, bool | None]) -> float:
        if self._t is not None:
            dt_ms = max(timestamp_ms - self._t, 0)
            self._area += self.p_off * dt_ms
            dt = dt_ms / 1000
            a = 1 - math.exp(-self.on_to_off * dt)
            b = 1 - math.exp(-self.off_to_on * dt)
            predicted = (1 - self.p_off) * a + self.p_off * (1 - b)
        else:
            self._start = timestamp_ms
            predicted = self.p_off
        self._t = timestamp_ms
        like_on = like_off = 1.0
        for key, value in observations.items():
            if value is None or key not in self.emissions:
                continue
            p_on, p_off = self.emissions[key]
            like_on *= p_on if value else 1 - p_on
            like_off *= p_off if value else 1 - p_off
        numerator = predicted * like_off
        self.p_off = numerator / (numerator + (1 - predicted) * like_on)
        return self.p_off

    @property
    def mean_p_off(self) -> float | None:
        """시험 전체에서 P(이탈)의 시간 평균."""
        if self._start is None or self._t is None or self._t == self._start:
            return None
        return self._area / (self._t - self._start)


def fit_emissions(frames, alpha: float = 1.0) -> dict[str, tuple[float, float]]:
    """라벨이 있는 프레임으로 관측 확률을 추정한다 (라플라스 평활).

    frames: (관측 dict, 이탈 여부 bool) 반복자. 팀 촬영 데이터에 "실제로 화면 밖을
    본 구간" 라벨을 붙이면 사전값(HMM_EMISSIONS)을 데이터 기반 값으로 바꿀 수 있다.
    """
    counts: dict[str, list[float]] = {}
    for observations, off_task in frames:
        for key, value in observations.items():
            if value is None:
                continue
            c = counts.setdefault(key, [0.0, 0.0, 0.0, 0.0])  # on1, on, off1, off
            base = 2 if off_task else 0
            c[base] += bool(value)
            c[base + 1] += 1
    return {
        key: (
            (c[0] + alpha) / (c[1] + 2 * alpha),
            (c[2] + alpha) / (c[3] + 2 * alpha),
        )
        for key, c in counts.items()
    }


# ---------------------------------------------------------------------------
# 6. 이탈 방향 분석
# ---------------------------------------------------------------------------

SECTOR_LABELS_8 = (
    "오른쪽",
    "오른쪽 위",
    "위",
    "왼쪽 위",
    "왼쪽",
    "왼쪽 아래",
    "아래",
    "오른쪽 아래",
)


def subject_direction(zone: FocusZone, x: float, y: float) -> float:
    """집중 구역 중심 대비 시선 방향(라디안, 응시자 기준: 0=오른쪽, π/2=위).

    영상은 좌우 반전하지 않으므로 응시자가 자신의 오른쪽을 보면 홍채가 영상 왼쪽
    (x 감소)으로 움직인다. 위를 보면 y가 감소한다. 따라서 두 축 모두 부호를 바꾼다.
    """
    cx = (zone.x_min + zone.x_max) / 2
    cy = (zone.y_min + zone.y_max) / 2
    dx = -(x - cx) / ((zone.x_max - zone.x_min) / 2)
    dy = -(y - cy) / ((zone.y_max - zone.y_min) / 2)
    return math.atan2(dy, dx)


class DepartureDirectionAnalyzer:
    """시선 이탈 1회마다 평균 방향을 구간(8방향)으로 나눠 센다.

    생각할 때 시선을 피하는 행동(gaze aversion)은 흔하고 방향이 흩어지는 반면,
    화면 밖 자료를 보는 행동은 같은 곳을 반복해서 보게 된다는 가설에 기반한 지표다.
    가설이므로 촬영 데이터로 검증하기 전에는 판정에 쓰지 않는다.
    """

    def __init__(
        self,
        zone: FocusZone,
        sectors: int = ns.DIRECTION_SECTORS,
        threshold_ms: int = round(DEPARTURE_SECONDS * 1000),
    ) -> None:
        self.zone = zone
        self.sectors = sectors
        self.threshold_ms = threshold_ms
        self.counts = [0] * sectors
        self.events: list[tuple[Interval, int]] = []
        self._since: int | None = None
        self._points: list[tuple[float, float]] = []

    def sector_of(self, angle: float) -> int:
        width = 2 * math.pi / self.sectors
        return int(((angle % (2 * math.pi)) + width / 2) // width) % self.sectors

    def label(self, sector: int) -> str:
        if self.sectors == 8:
            return SECTOR_LABELS_8[sector]
        return f"{sector * 360 / self.sectors:.0f}°"

    def update(
        self, timestamp_ms: int, position: tuple[float, float] | None, face: bool
    ) -> tuple[Interval, int] | None:
        if not face:
            return self._close(timestamp_ms)
        if position is None:
            return None  # 깜빡임: 상태 유지
        if not self.zone.contains(*position):
            if self._since is None:
                self._since = timestamp_ms
            self._points.append(position)
            return None
        return self._close(timestamp_ms)

    def _close(self, timestamp_ms: int) -> tuple[Interval, int] | None:
        since, points = self._since, self._points
        self._since, self._points = None, []
        if since is None or not points:
            return None
        event = Interval(since, timestamp_ms)
        if event.duration_ms <= self.threshold_ms:
            return None
        x = sum(p[0] for p in points) / len(points)
        y = sum(p[1] for p in points) / len(points)
        sector = self.sector_of(subject_direction(self.zone, x, y))
        self.counts[sector] += 1
        self.events.append((event, sector))
        return event, sector

    def finish(self, timestamp_ms: int) -> None:
        self._close(timestamp_ms)

    def summary(self) -> dict:
        total = sum(self.counts)
        dominant = max(range(self.sectors), key=self.counts.__getitem__)
        share = self.counts[dominant] / total if total else 0.0
        return dict(
            total=total,
            counts={self.label(i): c for i, c in enumerate(self.counts) if c},
            dominant=self.label(dominant) if total else None,
            dominant_share=round(share, 3),
            repeated_direction=total >= ns.REPEATED_DIRECTION_MIN_EVENTS
            and share >= ns.REPEATED_DIRECTION_SHARE,
        )


# ---------------------------------------------------------------------------
# 통합 모니터
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameFeatures:
    """한 프레임의 안구운동 특징 (화면 표시·기록용)."""

    timestamp_ms: int
    face_detected: bool
    ear: float | None = None
    pupil: tuple[float, float] | None = None
    smoothed: tuple[float, float] | None = None
    velocity: tuple[float, float] | None = None
    head: HeadPose | None = None
    eyes_closed: bool = False
    in_saccade: bool = False
    head_turned: bool | None = None
    gaze_out: bool | None = None
    p_off_task: float = 0.0


class OculomotorMonitor:
    """Face Landmarker 결과를 프레임마다 받아 모든 보조 지표를 갱신한다."""

    def __init__(
        self,
        zone: FocusZone | None = None,
        head_baseline: HeadPose | None = None,
    ) -> None:
        self.zone = zone
        self.head_baseline = head_baseline
        self.blinks = BlinkDetector()
        self.kalman = KalmanGaze()
        self.fixations = FixationDetector()
        self.saccades = SaccadeDetector()
        self.head_turns = IntervalTracker(ns.HEAD_TURN_MS)
        self.decoder = AttentionStateDecoder()
        self.directions = DepartureDirectionAnalyzer(zone) if zone else None
        self._first_ms: int | None = None
        self._last_ms: int | None = None

    def calibrate(self, open_eye_ears, head_poses) -> None:
        """보정 단계(화면 5점 응시)에서 모은 값으로 개인 기준을 정한다."""
        ears = [e for e in open_eye_ears if e is not None]
        if ears:
            self.blinks.calibrate(ears)
        poses = [p for p in head_poses if p is not None]
        if poses:
            self.head_baseline = HeadPose(
                median(p.yaw for p in poses),
                median(p.pitch for p in poses),
                median(p.roll for p in poses),
            )

    def _head_turned(self, pose: HeadPose | None) -> bool | None:
        if pose is None or self.head_baseline is None:
            return None
        return (
            abs(pose.yaw - self.head_baseline.yaw) > ns.HEAD_YAW_LIMIT_DEG
            or abs(pose.pitch - self.head_baseline.pitch) > ns.HEAD_PITCH_LIMIT_DEG
        )

    def update(self, landmarks, timestamp_ms: int, width: int, height: int):
        """landmarks: 얼굴 1개의 랜드마크 목록. 얼굴이 없으면 None."""
        if self._first_ms is None:
            self._first_ms = timestamp_ms
        previous_ms = self._last_ms
        if previous_ms is not None and timestamp_ms - previous_ms > 1000:
            self.blinks.update(None, timestamp_ms)
            self.fixations.finish()
            self.head_turns.close(previous_ms)
            if self.directions:
                self.directions.finish(previous_ms)
        self._last_ms = timestamp_ms
        if not landmarks:
            self.blinks.update(None, timestamp_ms)
            self.fixations.update(timestamp_ms, None)
            self.saccades.update(timestamp_ms, None)
            self.kalman.update(timestamp_ms, None)
            self.head_turns.close(
                previous_ms if previous_ms is not None else timestamp_ms
            )
            if self.directions:
                self.directions.finish(
                    previous_ms if previous_ms is not None else timestamp_ms
                )
            p = self.decoder.update(timestamp_ms, dict(face_missing=True))
            return FrameFeatures(timestamp_ms, False, p_off_task=p)

        ear = mean_eye_aspect_ratio(landmarks, width, height)
        self.blinks.update(ear, timestamp_ms)
        pupil = None if self.blinks.closed else pupil_position(landmarks, width, height)
        kalman = self.kalman.update(timestamp_ms, pupil)
        in_saccade_onset = self.saccades.update(timestamp_ms, pupil)
        self.fixations.update(timestamp_ms, pupil)
        pose = head_pose(landmarks, width, height)
        turned = self._head_turned(pose)
        if turned is None:
            self.head_turns.close(
                previous_ms if previous_ms is not None else timestamp_ms
            )
        else:
            self.head_turns.update(timestamp_ms, turned)
        gaze_out = (
            None
            if pupil is None or self.zone is None
            else not self.zone.contains(*pupil)
        )
        if self.directions:
            if pupil is None:
                self.directions.finish(
                    previous_ms if previous_ms is not None else timestamp_ms
                )
            else:
                self.directions.update(timestamp_ms, pupil, face=True)
        p = self.decoder.update(
            timestamp_ms,
            dict(
                gaze_out=gaze_out,
                head_turned=turned,
                face_missing=False,
                eyes_closed=self.blinks.closed,
            ),
        )
        return FrameFeatures(
            timestamp_ms,
            True,
            ear=ear,
            pupil=pupil,
            smoothed=kalman[0] if kalman else None,
            velocity=kalman[1] if kalman else None,
            head=pose,
            eyes_closed=self.blinks.closed,
            in_saccade=in_saccade_onset or self.saccades.in_saccade,
            head_turned=turned,
            gaze_out=gaze_out,
            p_off_task=p,
        )

    def finish(self) -> None:
        if self._last_ms is None:
            return
        self.fixations.finish()
        if self.blinks.closed and self.blinks._last_valid_ms is not None:
            start = self.blinks._closed_since
            end = self.blinks._last_valid_ms
            if end - start > self.blinks.max_ms:
                self.blinks.long_closures.append(Interval(start, end))
            self.blinks._closed_since = None
        self.head_turns.close(self._last_ms)
        if self.directions:
            self.directions.finish(self._last_ms)

    def summary(self) -> dict:
        """감독자 검토용 요약. 판정값이 아니다."""
        minutes = (
            (self._last_ms - self._first_ms) / 60000
            if self._first_ms is not None and self._last_ms is not None
            else 0
        )

        def per_min(n: int) -> float | None:
            return round(n / minutes, 2) if minutes > 0 else None

        fixations = self.fixations.fixations
        mean_p = self.decoder.mean_p_off
        return dict(
            minutes=round(minutes, 3),
            blink_count=len(self.blinks.blinks),
            blink_rate_per_min=per_min(len(self.blinks.blinks)),
            long_eye_closures=len(self.blinks.long_closures),
            ear_threshold=round(self.blinks.threshold, 4),
            fixation_count=len(fixations),
            mean_fixation_ms=round(
                sum(f.duration_ms for f in fixations) / len(fixations)
            )
            if fixations
            else None,
            saccade_count=len(self.saccades.onsets),
            saccade_rate_per_min=per_min(len(self.saccades.onsets)),
            head_turn_count=len(self.head_turns.events),
            head_turn_total_ms=sum(e.duration_ms for e in self.head_turns.events),
            mean_p_off_task=round(mean_p, 4) if mean_p is not None else None,
            departure_directions=self.directions.summary() if self.directions else None,
        )
