"""웹캠 프레임 → 시선 측정 → 개인 보정 → 시간 상태 → 이벤트를 잇는 실시간 엔진.

기존 판정(src/attention_detection.py)을 대체하지 않고 나란히 둔다. 어느 쪽이 판정할지는
config/gaze_settings.py의 모드가 정한다. 영상은 프레임 계산에만 쓰고 저장하지 않는다.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
from statistics import median

import cv2
import numpy as np

from config import gaze_settings as gs
from src import gaze_geometry as gg
from src.attention_detection import DetectionCriteria
from src.calibration import CalibrationError
from src.gaze_model import (
    MODEL_PATH,
    GazeEstimate,
    GazeModel,
    ScreenMap,
    fit_screen_map,
    outside_distance,
)
from src.gaze_state import (
    CoverageMeter,
    EventReconstructor,
    GazeState,
    SignalFilter,
    TemporalConfig,
)

STATE_CODES = {
    GazeState.ON: "N",
    GazeState.OFF: "F",
    GazeState.CLOSED: "C",
    GazeState.UNCERTAIN: "U",
    GazeState.MISSING: "M",
}


@dataclass(frozen=True)
class Measurement:
    """한 프레임의 측정값. 판정은 하지 않는다."""

    timestamp_ms: int
    face: bool
    openings: tuple[float | None, float | None] = (None, None)
    closed: bool = False
    estimate: GazeEstimate | None = None


def measure(model: GazeModel, result, frame_bgr, timestamp_ms, baseline=None):
    """얼굴 검출 결과와 BGR 영상에서 시선을 잰다. baseline은 뜬 눈의 개인 벌어짐."""
    if not result.face_landmarks:
        return Measurement(timestamp_ms, False)
    height, width = frame_bgr.shape[:2]
    points = gg.landmark_pixels(result.face_landmarks[0], width, height)
    if points is None:
        return Measurement(timestamp_ms, True)
    eyes = [gg.measure_eye(points, i) for i in (0, 1)]
    openings = tuple(e.opening if e else None for e in eyes)
    limits = [
        gs.CLOSED_OPENING_RATIO * b if b else gs.MIN_OPENING
        for b in (baseline or (None, None))
    ]
    is_open = [o is not None and o >= low for o, low in zip(openings, limits)]
    if not any(is_open):
        return Measurement(
            timestamp_ms, True, openings, closed=any(o is not None for o in openings)
        )
    matrices = getattr(result, "facial_transformation_matrixes", None)
    head = gg.head_state(matrices[0]) if matrices is not None and len(matrices) else None
    if head is None:
        return Measurement(timestamp_ms, True, openings)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    estimate = model.estimate(points, gray, head, is_open)
    return Measurement(timestamp_ms, True, openings, False, estimate)


@dataclass(frozen=True)
class GazeCalibration:
    """시험 시작 전에 한 번 정하고 시험 중에는 바꾸지 않는 개인 기준."""

    screen: ScreenMap
    openings: tuple[float | None, float | None]
    targets: int


class CalibrationCollector:
    """기존 5점 보정과 같은 프레임에서 점마다 시선과 눈 벌어짐을 모은다."""

    def __init__(self, model: GazeModel) -> None:
        self.model = model
        self._points: dict[int, list[np.ndarray]] = {}
        self._targets: dict[int, tuple[float, float]] = {}
        self._openings: tuple[list[float], list[float]] = ([], [])

    def add(self, index: int, target, sample: Measurement) -> None:
        if sample.estimate is None or not np.isfinite(sample.estimate.point).all():
            return
        self._points.setdefault(index, []).append(sample.estimate.point)
        self._targets[index] = target
        for store, value in zip(self._openings, sample.openings):
            if value is not None:
                store.append(value)

    def discard(self, index: int) -> None:
        """기존 보정이 한 점을 다시 하면 그 점 표본을 버린다."""
        self._points.pop(index, None)

    def result(self) -> GazeCalibration:
        good = [
            i for i, p in self._points.items() if len(p) >= gs.MIN_CALIBRATION_SAMPLES
        ]
        if len(good) < gs.MIN_CALIBRATION_TARGETS:
            raise CalibrationError(
                "시선 측정이 충분하지 않습니다. 얼굴이 밝게 보이는지 확인하고 다시 보정하세요."
            )
        points = [np.median(self._points[i], axis=0) for i in good]
        targets = [self._targets[i] for i in good]
        p = self.model.p
        prior = p["prior_mean"], p["prior_cov"], p["prior_noise"]
        screen = fit_screen_map(points, targets, *prior)
        if (screen.residual > gs.MAX_RESIDUAL_RATIO * np.std(targets, axis=0)).any():
            raise CalibrationError(
                "보정점을 본 시선이 서로 맞지 않습니다. 점이 움직일 때마다 눈으로 따라가며 "
                "다시 보정하세요."
            )
        openings = tuple(median(v) if v else None for v in self._openings)
        return GazeCalibration(screen, openings, len(good))


class GazeEngine:
    """보정이 끝난 뒤 시험 한 번을 판정한다."""

    def __init__(
        self,
        calibration: GazeCalibration,
        model: GazeModel,
        criteria: DetectionCriteria | None = None,
        config: TemporalConfig | None = None,
    ) -> None:
        self.calibration, self.model = calibration, model
        self.config = config or TemporalConfig(
            median_ms=int(model.p["median_ms"]), leave=float(model.p["leave"])
        )
        self.margin = float(model.p["margin"])
        self.sigma_limit = float(model.p["sigma_limit"])
        self.filter = SignalFilter(self.config)
        self.events = EventReconstructor(criteria, self.config)
        self.coverage = CoverageMeter(gs.UNCERTAIN_RECORD_MS, self.config.frame_gap_ms)
        self.state: GazeState | None = None
        self.distance: float | None = None
        self._recent: deque[tuple[int, str]] = deque()

    def classify(self, sample: Measurement) -> GazeState:
        self.distance = None
        if not sample.face:
            return GazeState.MISSING
        if sample.closed:
            return GazeState.CLOSED
        e = sample.estimate
        if e is None:
            return GazeState.UNCERTAIN
        if np.isfinite(e.point).all():
            screen = self.calibration.screen
            uv = screen.to_screen(e.point)
            distance = min(float(outside_distance(uv, screen.noise, self.margin)), 99.0)
        else:
            distance = 99.0  # 시선이 화면이 있는 평면과 만나지 않는다
        self.distance = distance
        weak = e.sigma > self.sigma_limit or e.outside_training
        if weak and distance < gs.CLEAR_OFF_DISTANCE:
            return GazeState.UNCERTAIN
        return self.filter.update(sample.timestamp_ms, distance)

    def update(self, sample: Measurement):
        """(확정된 이벤트, 확정된 판정 보류 구간) 목록."""
        self.state = self.classify(sample)
        now, known = sample.timestamp_ms, len(self.coverage.uncertain)
        self.coverage.update(now, self.state)
        second = now // 1000
        if not self._recent or self._recent[-1][0] != second:
            self._recent.append((second, STATE_CODES[self.state]))
            while self._recent[0][0] <= second - gs.RECENT_SECONDS:
                self._recent.popleft()
        return self.events.update(now, self.state), self.coverage.uncertain[known:]

    def finish(self):
        known = len(self.coverage.uncertain)
        self.coverage.finish()
        return self.events.finish(), self.coverage.uncertain[known:]

    def report(self) -> dict:
        """감독관 화면과 종료 요약에 넣는 값."""
        totals, coverage = self.coverage.totals, self.coverage.coverage
        return dict(
            state=self.state.value if self.state else None,
            coverage=round(coverage, 4) if coverage is not None else None,
            uncertain_ms=totals[GazeState.UNCERTAIN],
            closed_ms=totals[GazeState.CLOSED],
            unobserved_ms=self.coverage.unobserved_ms,
            recent="".join(code for _, code in self._recent),
        )

    def policy(self) -> dict:
        """판정을 재현하는 데 필요한 설정. 시작 이벤트와 함께 서명된다."""
        return dict(
            model=str(self.model.p["version"]),
            model_sha256=model_digest(),
            temporal=asdict(self.config),
            margin_sd=self.margin,
            position_noise=[round(float(v), 4) for v in self.calibration.screen.noise],
            screen_map=np.round(self.calibration.screen.coefficients, 6).tolist(),
            calibration_residual=[
                round(float(v), 4) for v in self.calibration.screen.residual
            ],
            screen_scale=round(self.calibration.screen.scale, 2),
            calibration_targets=self.calibration.targets,
            closed_opening_ratio=gs.CLOSED_OPENING_RATIO,
        )


def model_digest() -> str:
    return hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
