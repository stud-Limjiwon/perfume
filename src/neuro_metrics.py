"""뇌공학 확장 지표: 시선 디코더·주의 모드·엔트로피·각성·비정상성.

src/oculomotor.py의 기본 안구운동 지표 위에, 신경과학·BCI 연구에서 쓰는 지표를 더한다.
기존 이탈 판정은 바꾸지 않으며 모두 감독자 검토용 참고값이다. 근거: docs/neuro_basis.md

1. GazeMapper: 동공 위치 + 머리 자세 → 화면 좌표(0~1) ridge 회귀 디코더.
   보정 점 하나를 빼고 학습해 그 점을 맞히는 교차검증 오차로 디코더 품질을 잰다.
2. ambient_focal_k: 고정 지속시간과 다음 도약 크기의 z점수 차이 K (K>0 집중, K<0 탐색)
3. gaze_entropy: 정지 엔트로피(시선 분산)와 전이 엔트로피(시선 순서의 예측 불가능성)
4. PerclosMeter: 최근 1분 동안 눈꺼풀이 80% 이상 감긴 시간 비율 (각성·졸음 지표)
5. DriftMonitor: 머리 각도·카메라 거리가 보정 때와 계속 다르면 재보정 권고
6. NeuroCalibration / NeuroSession: 5점 보정에서 위 기준을 모두 정하고 시험 중 함께 갱신
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from statistics import median

import numpy as np

from config import neuro_settings as ns
from src.attention_detection import FocusZone, PupilSample
from src.calibration import SETTLE_MS, CalibrationError, Calibrator
from src.features import pupil_position
from src.oculomotor import (
    Fixation,
    FrameFeatures,
    HeadPose,
    Interval,
    OculomotorMonitor,
    head_pose,
    mean_eye_aspect_ratio,
)

# ---------------------------------------------------------------------------
# 1. 시선 → 화면 좌표 디코더
# ---------------------------------------------------------------------------


def _design(x: np.ndarray, order: int) -> np.ndarray:
    columns = [np.ones(len(x))] + [x[:, i] for i in range(x.shape[1])]
    if order >= 2:
        for i in range(x.shape[1]):
            for j in range(i, x.shape[1]):
                columns.append(x[:, i] * x[:, j])
    return np.column_stack(columns)


def gaze_features(
    pupil: tuple[float, float] | None,
    head: HeadPose | None,
    use_head: bool = ns.GAZE_MAP_USE_HEAD,
) -> tuple[float, ...] | None:
    """디코더 입력: 눈 안 동공 위치(x, y). use_head면 머리 yaw·pitch(도)를 더한다."""
    if pupil is None:
        return None
    if not use_head:
        return pupil[0], pupil[1]
    if head is None:
        return None
    return pupil[0], pupil[1], head.yaw, head.pitch


class GazeMapper:
    """특징 → 화면 좌표 ridge 회귀. 운동 BCI의 선형 디코더와 같은 구조다.

    특징은 표준화한 뒤 학습하고, 절편은 정규화하지 않는다.
    """

    def __init__(
        self, order: int = ns.GAZE_MAP_ORDER, ridge: float = ns.GAZE_MAP_RIDGE
    ) -> None:
        if order not in (1, 2):
            raise ValueError("order는 1 또는 2여야 합니다.")
        self.order = order
        self.ridge = ridge
        self.weights: np.ndarray | None = None
        self._mean = self._std = None

    def fit(self, features, targets) -> GazeMapper:
        x = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float)
        if x.ndim != 2 or y.shape != (len(x), 2) or len(x) < 3:
            raise ValueError("특징 n×d와 화면 좌표 n×2가 3쌍 이상 필요합니다.")
        self._mean = x.mean(axis=0)
        self._std = x.std(axis=0)
        self._std[self._std == 0] = 1.0
        design = _design((x - self._mean) / self._std, self.order)
        penalty = self.ridge * np.eye(design.shape[1])
        penalty[0, 0] = 0.0
        self.weights = np.linalg.solve(design.T @ design + penalty, design.T @ y)
        return self

    def predict(self, features) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("fit()을 먼저 호출하세요.")
        x = np.atleast_2d(np.asarray(features, dtype=float))
        return _design((x - self._mean) / self._std, self.order) @ self.weights


def leave_one_target_out_error(features, targets, groups, **mapper_args) -> float:
    """보정 점 하나씩 빼고 학습해 그 점을 예측한 평균 오차 (화면 대각선 대비가 아닌 0~1 좌표 거리)."""
    x = np.asarray(features, dtype=float)
    y = np.asarray(targets, dtype=float)
    g = np.asarray(groups)
    errors = []
    for group in np.unique(g):
        test = g == group
        if test.all() or len(np.unique(g[~test])) < 2:
            continue
        mapper = GazeMapper(**mapper_args).fit(x[~test], y[~test])
        errors.extend(np.linalg.norm(mapper.predict(x[test]) - y[test], axis=1))
    if not errors:
        raise ValueError("교차검증에는 보정 점이 3개 이상 필요합니다.")
    return float(np.mean(errors))


# ---------------------------------------------------------------------------
# 2. 주의 모드 계수 K
# ---------------------------------------------------------------------------


def ambient_focal_k(fixations: list[Fixation]) -> list[float]:
    """K_i = z(고정 i의 지속시간) − z(고정 i 다음 도약의 크기). 계산할 수 없으면 []."""
    if len(fixations) < 3:
        return []
    durations = np.array([f.duration_ms for f in fixations[:-1]], dtype=float)
    amplitudes = np.array(
        [
            math.dist((a.x, a.y), (b.x, b.y))
            for a, b in zip(fixations[:-1], fixations[1:])
        ]
    )
    if durations.std() == 0 or amplitudes.std() == 0:
        return []
    zd = (durations - durations.mean()) / durations.std()
    za = (amplitudes - amplitudes.mean()) / amplitudes.std()
    return [float(v) for v in zd - za]


# ---------------------------------------------------------------------------
# 3. 시선 엔트로피
# ---------------------------------------------------------------------------


def grid_cell(zone: FocusZone, x: float, y: float, n: int = ns.ENTROPY_GRID) -> int:
    """집중 구역을 n×n 칸으로 나눈 번호. 구역 밖은 n*n번 칸."""
    if not zone.contains(x, y):
        return n * n
    col = min(int((x - zone.x_min) / (zone.x_max - zone.x_min) * n), n - 1)
    row = min(int((y - zone.y_min) / (zone.y_max - zone.y_min) * n), n - 1)
    return row * n + col


def gaze_entropy(cells: list[int], n_cells: int) -> dict[str, float | None]:
    """정지 엔트로피 H_s와 전이 엔트로피 H_t (log2(n_cells)로 나눠 0~1로 정규화)."""
    if len(cells) < 2 or n_cells < 2:
        return dict(stationary=None, transition=None)
    counts = np.bincount(cells, minlength=n_cells).astype(float)
    p = counts / counts.sum()
    nz = p[p > 0]
    stationary = float(-(nz * np.log2(nz)).sum())
    transitions = np.zeros((n_cells, n_cells))
    for a, b in zip(cells[:-1], cells[1:]):
        transitions[a, b] += 1
    rows = transitions.sum(axis=1)
    origin = rows / rows.sum()
    transition = 0.0
    for i in range(n_cells):
        if rows[i] == 0:
            continue
        q = transitions[i][transitions[i] > 0] / rows[i]
        transition -= origin[i] * float((q * np.log2(q)).sum())
    scale = math.log2(n_cells)
    return dict(stationary=stationary / scale, transition=transition / scale)


# ---------------------------------------------------------------------------
# 4. PERCLOS
# ---------------------------------------------------------------------------


class PerclosMeter:
    """관측 가능한 구간만 시간으로 가중한다. 미검출·1초 초과 공백은 분모에서 제외한다."""

    def __init__(
        self,
        baseline_ear=None,
        window_ms=ns.PERCLOS_WINDOW_MS,
        closure=ns.PERCLOS_CLOSURE,
    ):
        self.baseline_ear, self.window_ms, self.closure = (
            baseline_ear,
            window_ms,
            closure,
        )
        self._segments = deque()
        self._last = None
        self._now = 0
        self.history = []

    def update(self, timestamp_ms, ear):
        valid = (
            ear is not None
            and math.isfinite(ear)
            and self.baseline_ear is not None
            and self.baseline_ear > 0
        )
        closed = (1 - ear / self.baseline_ear >= self.closure) if valid else None
        if self._last is not None:
            t, previous = self._last
            if timestamp_ms < t:
                raise ValueError("시각은 줄어들 수 없습니다.")
            if (
                previous is not None
                and closed is not None
                and 0 < timestamp_ms - t <= 1000
            ):
                self._segments.append((t, timestamp_ms, previous))
        self._last = (timestamp_ms, closed)
        self._now = timestamp_ms
        while self._segments and self._segments[0][1] <= timestamp_ms - self.window_ms:
            self._segments.popleft()
        value = self.value
        if value is not None:
            self.history.append(value)
        return value

    @property
    def observed_ms(self):
        cutoff = self._now - self.window_ms
        return sum(end - max(start, cutoff) for start, end, _ in self._segments)

    @property
    def value(self):
        total = self.observed_ms
        if not total:
            return None
        cutoff = self._now - self.window_ms
        return (
            sum(
                end - max(start, cutoff)
                for start, end, closed in self._segments
                if closed
            )
            / total
        )


# ---------------------------------------------------------------------------
# 5. 비정상성(드리프트) 감시
# ---------------------------------------------------------------------------


def face_scale(landmarks, width: int, height: int) -> float | None:
    """두 눈 바깥 꼬리(33, 263) 픽셀 거리 / 영상 폭. 카메라와 멀어지면 작아진다."""
    if len(landmarks) <= 263:
        return None
    a, b = landmarks[33], landmarks[263]
    value = math.hypot((a.x - b.x) * width, (a.y - b.y) * height) / width
    return value if math.isfinite(value) and value > 0 else None


class DriftMonitor:
    """신호 분포가 보정 때와 달라지는 비정상성(non-stationarity)을 감시한다.

    BCI에서 디코더 성능이 떨어지는 주된 원인이 세션 중 신호 분포 변화이며, 이를 감지해
    디코더를 다시 맞추는 것이 적응형 BCI의 기본 전략이다 (Shenoy et al., 2006).
    여기서는 머리 각도와 카메라 거리(얼굴 크기)가 기준에서 오래 벗어나면 재보정을 권고한다.
    """

    def __init__(
        self,
        baseline: HeadPose | None = None,
        baseline_scale: float | None = None,
        yaw_tol: float = ns.DRIFT_YAW_DEG,
        pitch_tol: float = ns.DRIFT_PITCH_DEG,
        scale_tol: float = ns.DRIFT_SCALE,
        hold_ms: int = ns.DRIFT_HOLD_MS,
    ) -> None:
        self.baseline = baseline
        self.baseline_scale = baseline_scale
        self.yaw_tol, self.pitch_tol, self.scale_tol = yaw_tol, pitch_tol, scale_tol
        self.hold_ms = hold_ms
        self.events: list[Interval] = []
        self.reasons: list[str] = []
        self._since: int | None = None
        self._fired = False
        self._last_ms = None

    def _drift(self, pose: HeadPose | None, scale: float | None) -> str | None:
        """벗어난 항목 설명. 벗어나지 않았으면 "", 판단할 수 없으면 None."""
        if pose is None and scale is None:
            return None
        reasons = []
        if pose and self.baseline:
            if abs(pose.yaw - self.baseline.yaw) > self.yaw_tol:
                reasons.append("머리 좌우 각도")
            if abs(pose.pitch - self.baseline.pitch) > self.pitch_tol:
                reasons.append("머리 상하 각도")
        if scale and self.baseline_scale:
            if abs(scale / self.baseline_scale - 1) > self.scale_tol:
                reasons.append("카메라와의 거리")
        return ", ".join(reasons)

    @property
    def recalibration_needed(self) -> bool:
        """지금 기준에서 벗어난 상태가 hold_ms보다 오래 이어지고 있음."""
        return self._fired

    def update(
        self, timestamp_ms: int, pose: HeadPose | None, scale: float | None
    ) -> bool:
        """재보정 권고가 새로 생긴 프레임에서 True."""
        if self._last_ms is not None and timestamp_ms - self._last_ms > 1000:
            self._since, self._fired = None, False
        self._last_ms = timestamp_ms
        reason = self._drift(pose, scale)
        if reason is None:
            self._since, self._fired = None, False
            return False  # 관측 공백은 자세 이탈 지속시간으로 합치지 않는다.
        if not reason:
            self._since, self._fired = None, False
            return False
        if self._since is None:
            self._since = timestamp_ms
        if not self._fired and timestamp_ms - self._since > self.hold_ms:
            self._fired = True
            self.events.append(Interval(self._since, timestamp_ms))
            self.reasons.append(reason)
            return True
        return False


# ---------------------------------------------------------------------------
# 6. 보정과 세션
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationResult:
    zone: FocusZone
    mapper: GazeMapper | None
    mapping_error: float | None  # 보정 점 하나를 뺀 교차검증 평균 오차 (화면 0~1 좌표)
    mapping_fit_error: float | None  # 학습 데이터 자체의 평균 오차
    head_baseline: HeadPose | None
    ear_baseline: float | None
    scale_baseline: float | None
    samples: int


class NeuroCalibration:
    """기존 5점 Calibrator(집중 구역)를 그대로 쓰고, 같은 프레임에서 뇌공학 기준을 함께 모은다."""

    def __init__(self, calibrator: Calibrator | None = None) -> None:
        self.calibrator = calibrator or Calibrator()
        self._rows: list[tuple[int, tuple, tuple[float, float]]] = []
        self._ears: list[float] = []
        self._poses: list[HeadPose] = []
        self._scales: list[float] = []
        self._retries = 0

    @property
    def done(self) -> bool:
        return self.calibrator.done

    @property
    def target(self):
        return self.calibrator.target

    def add(self, landmarks, timestamp_ms: int, width: int, height: int) -> None:
        cal = self.calibrator
        if cal.done:
            return
        index = cal.index
        if not landmarks:
            cal.add(PupilSample(timestamp_ms, False))
        else:
            pupil = pupil_position(landmarks, width, height)
            cal.add(PupilSample(timestamp_ms, True, *(pupil or (None, None))))
            settled = cal.index == index and cal.progress * getattr(
                cal, "point_ms", 2000
            ) >= getattr(cal, "settle_ms", SETTLE_MS)
            if settled and pupil is not None:
                pose = head_pose(landmarks, width, height)
                features = gaze_features(pupil, pose)
                if features is not None:
                    self._rows.append((index, features, cal.targets[index]))
                    if pose is not None:
                        self._poses.append(pose)
                ear = mean_eye_aspect_ratio(landmarks, width, height)
                if ear is not None:
                    self._ears.append(ear)
                scale = face_scale(landmarks, width, height)
                if scale is not None:
                    self._scales.append(scale)
        if (
            cal.retries != self._retries
        ):  # 기존 보정이 한 점을 다시 하면 그 점 표본도 버린다
            self._retries = cal.retries
            self._rows = [r for r in self._rows if r[0] != cal.index]

    def result(self) -> CalibrationResult:
        zone = self.calibrator.zone()  # 실패하면 CalibrationError
        mapper = error = fit_error = None
        groups = {r[0] for r in self._rows}
        if len(groups) >= 3:
            x = [r[1] for r in self._rows]
            y = [r[2] for r in self._rows]
            g = [r[0] for r in self._rows]
            mapper = GazeMapper().fit(x, y)
            error = leave_one_target_out_error(x, y, g)
            fit_error = float(
                np.mean(np.linalg.norm(mapper.predict(x) - np.asarray(y), axis=1))
            )
        poses = self._poses
        return CalibrationResult(
            zone=zone,
            mapper=mapper,
            mapping_error=error,
            mapping_fit_error=fit_error,
            head_baseline=HeadPose(
                median(p.yaw for p in poses),
                median(p.pitch for p in poses),
                median(p.roll for p in poses),
            )
            if poses
            else None,
            ear_baseline=median(self._ears) if self._ears else None,
            scale_baseline=median(self._scales) if self._scales else None,
            samples=len(self._rows),
        )


class NeuroSession:
    """시험(또는 미리보기) 중 모든 뇌공학 지표를 함께 갱신한다."""

    def __init__(self, calibration: CalibrationResult) -> None:
        self.calibration = calibration
        self.monitor = OculomotorMonitor(
            zone=calibration.zone, head_baseline=calibration.head_baseline
        )
        if calibration.ear_baseline:
            self.monitor.blinks.calibrate([calibration.ear_baseline])
        self.perclos = PerclosMeter(calibration.ear_baseline)
        self.drift = DriftMonitor(calibration.head_baseline, calibration.scale_baseline)
        self.gaze: tuple[float, float] | None = None
        error = calibration.mapping_error
        # BCI의 디코더 품질 관문: 교차검증 오차가 크면 시선 좌표를 출력하지 않는다
        self.gaze_reliable = error is not None and error <= ns.GAZE_MAP_MAX_ERROR
        self._finished = False

    def update(self, landmarks, timestamp_ms: int, width: int, height: int):
        frame: FrameFeatures = self.monitor.update(
            landmarks, timestamp_ms, width, height
        )
        self.perclos.update(timestamp_ms, frame.ear)
        scale = face_scale(landmarks, width, height) if landmarks else None
        self.drift.update(timestamp_ms, frame.head, scale)
        mapper = self.calibration.mapper
        features = gaze_features(frame.smoothed, frame.head)
        self.gaze = (
            tuple(float(v) for v in mapper.predict(features)[0])
            if self.gaze_reliable and mapper is not None and features is not None
            else None
        )
        return frame

    def snapshot(self) -> dict:
        return self.summary(finalize=False)

    def summary(self, finalize=True) -> dict:
        if finalize and not self._finished:
            self.monitor.finish()
            self._finished = True
        result = self.monitor.summary()
        fixations = self.monitor.fixations.fixations
        k_values = ambient_focal_k(fixations)
        k_windows: dict[int, list[float]] = {}
        start = fixations[0].start_ms if fixations else 0
        for fixation, k in zip(fixations, k_values):
            k_windows.setdefault(
                (fixation.start_ms - start) // ns.K_WINDOW_MS, []
            ).append(k)
        zone = self.calibration.zone
        cells = [grid_cell(zone, f.x, f.y) for f in fixations]
        entropy = gaze_entropy(cells, ns.ENTROPY_GRID**2 + 1)
        history = self.perclos.history
        result.update(
            k_by_window=[
                round(float(np.mean(k_windows[w])), 3) for w in sorted(k_windows)
            ]
            if len(fixations) >= ns.K_MIN_FIXATIONS and k_values
            else [],
            focal_fixation_share=round(sum(k > 0 for k in k_values) / len(k_values), 3)
            if k_values
            else None,
            stationary_entropy=_round(entropy["stationary"]),
            transition_entropy=_round(entropy["transition"]),
            perclos_last=_round(self.perclos.value),
            perclos_observed_ms=self.perclos.observed_ms,
            perclos_max=_round(max(history)) if history else None,
            perclos_alert=bool(history) and max(history) >= ns.PERCLOS_ALERT,
            recalibration_recommended=len(self.drift.events),
            recalibration_reasons=self.drift.reasons,
            gaze_mapping_error=_round(self.calibration.mapping_error),
            gaze_mapping_fit_error=_round(self.calibration.mapping_fit_error),
            gaze_decoder_reliable=self.gaze_reliable,
        )
        return result


def _round(value: float | None, digits: int = 3) -> float | None:
    return round(value, digits) if value is not None else None


__all__ = [
    "CalibrationError",
    "CalibrationResult",
    "DriftMonitor",
    "GazeMapper",
    "NeuroCalibration",
    "NeuroSession",
    "PerclosMeter",
    "ambient_focal_k",
    "face_scale",
    "gaze_entropy",
    "gaze_features",
    "grid_cell",
    "leave_one_target_out_error",
]
