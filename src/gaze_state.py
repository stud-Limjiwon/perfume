"""프레임별 측정을 행동 상태로 바꾸고, 끊긴 관측을 이어 하나의 이벤트로 재구성한다.

모든 규칙은 프레임 수가 아니라 타임스탬프(ms)로 동작한다.

상태
- on_screen / off_screen : 시선이 화면 허용 영역 안 / 밖
- eyes_closed            : 두 눈이 감김 (깜빡임 포함)
- uncertain              : 얼굴은 있으나 측정 품질이 낮거나 화면 경계의 불감대
- face_missing           : 얼굴 미검출

상태는 관측한 행동의 분류이며 주의력·의도·부정행위를 뜻하지 않는다.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from statistics import median

from src.attention_detection import (
    DepartureKind,
    DetectionCriteria,
    DetectionSummary,
    KindSummary,
)


class GazeState(str, Enum):
    ON = "on_screen"
    OFF = "off_screen"
    CLOSED = "eyes_closed"
    UNCERTAIN = "uncertain"
    MISSING = "face_missing"


OBSERVED_GAZE = (GazeState.ON, GazeState.OFF)


@dataclass(frozen=True)
class TemporalConfig:
    """시간 규칙 (ms). 근거는 docs/gaze_engine.md."""

    median_ms: int = 600  # 이 시간 안의 시선 표본 중앙값. 엔진은 모델 파일에 저장된 값을 쓴다
    return_ms: int = 250  # 이보다 짧은 화면 복귀는 이탈을 끝내지 않는다
    blink_ms: int = 500  # 이보다 짧은 눈 감음은 깜빡임: 시간에 포함해 이어 붙인다
    merge_ms: int = 3000  # 앞뒤가 모두 이탈이면 이 길이까지의 관측 공백을 한 이벤트로 묶는다
    frame_gap_ms: int = 1000  # 프레임 간격이 이보다 길면 그 사이는 관측하지 않은 시간
    enter: float = 0.0  # 화면 경계까지의 부호 있는 거리(예상 오차 표준편차 단위)를 넘으면 이탈
    leave: float = 0.0  # 이탈 상태에서 이 값 아래로 내려와야 복귀 (음수면 hysteresis)


class SignalFilter:
    """시간 창 중앙값 + hysteresis로 화면 안/밖을 정한다.

    도약은 계단 신호에 가까워 EMA·Kalman은 경계에서 중간값을 만들고 오래 끌린다.
    중앙값은 계단을 보존하면서 한 프레임짜리 튐을 없앤다.
    """

    def __init__(self, config: TemporalConfig) -> None:
        self.config = config
        self._window: deque[tuple[int, float]] = deque()
        self._off = False
        self.value: float | None = None

    def reset(self) -> None:
        self._window.clear()
        self._off = False
        self.value = None

    def update(self, timestamp_ms: int, distance: float) -> GazeState:
        self._window.append((timestamp_ms, distance))
        while self._window[0][0] <= timestamp_ms - self.config.median_ms:
            self._window.popleft()
        self.value = median(d for _, d in self._window)
        limit = self.config.leave if self._off else self.config.enter
        self._off = self.value > limit
        return GazeState.OFF if self._off else GazeState.ON


@dataclass(frozen=True)
class BehaviorEvent:
    """재구성한 행동 이벤트 하나. duration_ms는 관측한 시간만 센다."""

    kind: DepartureKind
    start_ms: int
    end_ms: int
    duration_ms: int
    unobserved_ms: int = 0  # 구간 안에서 관측하지 못해 뺀 시간
    blinks: int = 0  # 이벤트를 끊지 않고 이어 붙인 깜빡임 수


@dataclass
class _Open:
    kind: DepartureKind
    start: int
    last: int  # 마지막으로 이 상태가 관측된 시각
    unobserved: int = 0
    blinks: int = 0
    gap_start: int | None = None
    gap_state: GazeState | None = None
    back_since: int | None = None  # 반대 상태가 관측되기 시작한 시각

    def event(self) -> BehaviorEvent:
        return BehaviorEvent(
            self.kind,
            self.start,
            self.last,
            self.last - self.start - self.unobserved,
            self.unobserved,
            self.blinks,
        )


class EventReconstructor:
    """상태열 → 시선 이탈·얼굴 미검출 이벤트.

    한 번의 이탈은 (1) 깜빡임, (2) merge_ms 이하의 관측 공백, (3) return_ms보다 짧은
    복귀로 끊기지 않는다. (2)의 시간은 지속 시간에 넣지 않으므로 보지 못한 시간을
    이탈로 추정해 더하지 않는다. summary()의 형식은 기존 DepartureDetector와 같다.
    """

    def __init__(
        self,
        criteria: DetectionCriteria | None = None,
        config: TemporalConfig | None = None,
    ) -> None:
        self.criteria = criteria or DetectionCriteria()
        self.config = config or TemporalConfig()
        self._events: list[BehaviorEvent] = []
        self._gaze: _Open | None = None
        self._seat: _Open | None = None
        self._last_ms: int | None = None
        self._finished = False

    @property
    def events(self) -> tuple[BehaviorEvent, ...]:
        return tuple(self._events)

    def _close(self, name: str) -> BehaviorEvent | None:
        current: _Open | None = getattr(self, name)
        setattr(self, name, None)
        if current is None:
            return None
        event = current.event()
        if event.duration_ms <= self.criteria.threshold_ms(event.kind):
            return None
        self._events.append(event)
        return event

    def _track(self, name: str, kind, active, returned, state, now):
        """active: 이 행동이 관측됨, returned: 끝났음이 관측됨, 둘 다 아니면 관측 공백."""
        current: _Open | None = getattr(self, name)
        cfg = self.config
        if current is None:
            if active:
                setattr(self, name, _Open(kind, now, now))
            return None
        if active:
            if current.gap_start is not None:
                gap = now - current.last
                if gap > cfg.merge_ms:
                    event = self._close(name)
                    setattr(self, name, _Open(kind, now, now))
                    return event
                if current.gap_state is GazeState.CLOSED and gap <= cfg.blink_ms:
                    current.blinks += 1
                else:
                    current.unobserved += gap
            current.last = now
            current.gap_start = current.gap_state = current.back_since = None
            return None
        if returned:
            if current.back_since is None:
                current.back_since = now
                if current.gap_start is None:
                    # 직전 프레임까지 이어졌으므로 복귀가 관측된 순간을 끝으로 본다.
                    current.last = now
                return None
            if now - current.back_since >= cfg.return_ms:
                return self._close(name)
            return None
        current.back_since = None
        if current.gap_start is None:
            current.gap_start, current.gap_state = now, state
        elif state is not current.gap_state:
            current.gap_state = GazeState.UNCERTAIN
        if now - current.last > cfg.merge_ms:
            return self._close(name)
        return None

    def update(self, timestamp_ms: int, state: GazeState) -> list[BehaviorEvent]:
        """이 프레임에서 확정된 이벤트 목록 (대부분 빈 목록)."""
        if self._finished:
            raise RuntimeError("finish() 이후에는 입력을 받을 수 없습니다.")
        if self._last_ms is not None:
            if timestamp_ms < self._last_ms:
                raise ValueError("시각은 줄어들 수 없습니다.")
            if timestamp_ms - self._last_ms > self.config.frame_gap_ms:
                for current in (self._gaze, self._seat):
                    if current is not None and current.gap_start is None:
                        current.gap_start = self._last_ms
                        current.gap_state = GazeState.UNCERTAIN
                        current.back_since = None
        self._last_ms = timestamp_ms
        missing = state is GazeState.MISSING
        done = [
            self._track(
                "_gaze",
                DepartureKind.GAZE,
                state is GazeState.OFF,
                state is GazeState.ON,
                state,
                timestamp_ms,
            ),
            self._track(
                "_seat",
                DepartureKind.SEAT,
                missing,
                not missing,
                state,
                timestamp_ms,
            ),
        ]
        seat = self._seat
        if (
            self._gaze is not None
            and seat is not None
            and seat.last - seat.start > self.criteria.face_missing_ms
        ):
            done.append(self._close("_gaze"))  # 같은 시간을 두 종류로 세지 않는다.
        return [e for e in done if e is not None]

    def finish(self) -> list[BehaviorEvent]:
        done = [self._close("_gaze"), self._close("_seat")]
        self._finished = True
        return [e for e in done if e is not None]

    def summary(self, now_ms: int | None = None) -> DetectionSummary:
        totals = {kind: [0, 0] for kind in DepartureKind}
        for e in self._events:
            totals[e.kind][0] += 1
            totals[e.kind][1] += e.duration_ms
        current_kind, current_ms = None, 0
        for item in (self._gaze, self._seat):
            if item is None:
                continue
            duration = item.event().duration_ms
            if duration > self.criteria.threshold_ms(item.kind):
                totals[item.kind][0] += 1
                totals[item.kind][1] += duration
            if item.gap_start is None and item.back_since is None:
                current_kind, current_ms = item.kind, duration
        return DetectionSummary(
            gaze=KindSummary(*totals[DepartureKind.GAZE], self.criteria),
            seat=KindSummary(*totals[DepartureKind.SEAT], self.criteria),
            current_kind=current_kind,
            current_out_ms=current_ms,
        )


class CoverageMeter:
    """상태별 관측 시간과, 오래 이어진 측정 불확실 구간을 기록한다."""

    def __init__(self, uncertain_min_ms: int = 1000, frame_gap_ms: int = 1000) -> None:
        self.totals = {state: 0 for state in GazeState}
        self.unobserved_ms = 0
        self.uncertain: list[tuple[int, int]] = []
        self.uncertain_min_ms, self.frame_gap_ms = uncertain_min_ms, frame_gap_ms
        self._last: tuple[int, GazeState] | None = None
        self._since: int | None = None

    def _end(self, now: int) -> None:
        if self._since is not None and now - self._since > self.uncertain_min_ms:
            self.uncertain.append((self._since, now))
        self._since = None

    def update(self, timestamp_ms: int, state: GazeState) -> None:
        if self._last is not None:
            before, previous = self._last
            if timestamp_ms - before > self.frame_gap_ms:
                self.unobserved_ms += timestamp_ms - before
                self._end(before)
            else:
                self.totals[previous] += timestamp_ms - before
        if state is GazeState.UNCERTAIN:
            self._since = timestamp_ms if self._since is None else self._since
        else:
            self._end(timestamp_ms)
        self._last = timestamp_ms, state

    def finish(self) -> None:
        if self._last is not None:
            self._end(self._last[0])

    @property
    def coverage(self) -> float | None:
        """시선 안/밖을 판정한 시간의 비율. 짧은 깜빡임도 판정 못 한 시간에 넣는다."""
        total = sum(self.totals.values()) + self.unobserved_ms
        return sum(self.totals[s] for s in OBSERVED_GAZE) / total if total else None
