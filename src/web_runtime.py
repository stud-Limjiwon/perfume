"""브라우저 프레임을 기존 검출·보정·판정 코드에 순서대로 연결한다."""

from collections import deque
from dataclasses import asdict
from io import BytesIO
import time

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.attention_detection import DepartureDetector, DetectionCriteria
from src.calibration import SETTLE_MS, CalibrationError, Calibrator
from src.features import pupil_sample
from src.gaze_engine import CalibrationCollector, GazeEngine, measure
from src.gaze_model import default_model
from src.neuro_metrics import NeuroCalibration, NeuroSession
from config import neuro_settings as ns
from config.gaze_settings import gaze_engine_mode

LEVEL_LABELS = {
    "normal": "정상",
    "notice": "관찰",
    "review": "검토 필요",
    "high": "높은 의심",
}


def risk_level(summary):
    """기존 판정값을 단계로 표시한다. 확률이나 부정행위 확정값이 아니다."""
    ratio = max(
        summary.gaze.count / summary.gaze.criteria.suspicious_count,
        summary.seat.count / summary.seat.criteria.suspicious_count,
        summary.gaze.total_ms / summary.gaze.criteria.suspicious_total_ms,
        summary.seat.total_ms / summary.seat.criteria.suspicious_total_ms,
    )
    if ratio >= 2:
        return "high"
    if ratio >= 1:
        return "review"
    if ratio > 0 or summary.current_kind is not None:
        return "notice"
    return "normal"


def summary_data(summary):
    level = risk_level(summary)
    return dict(
        level=level,
        level_label=LEVEL_LABELS[level],
        suspicious=summary.suspicious,
        gaze=dict(count=summary.gaze.count, total_ms=summary.gaze.total_ms),
        seat=dict(count=summary.seat.count, total_ms=summary.seat.total_ms),
        current_kind=summary.current_kind.value if summary.current_kind else None,
        current_out_ms=summary.current_out_ms,
    )


class WebRuntime:
    """연결 하나당 모델 하나. 클라이언트가 보낸 시각·판정 결과는 신뢰하지 않는다."""

    def __init__(
        self,
        store,
        attempt,
        detector_factory,
        clock=time.monotonic_ns,
        gaze_engine=None,
    ):
        self.store, self.attempt, self.clock = store, attempt, clock
        self.engine_mode = gaze_engine_mode(gaze_engine)
        self.gaze_model = None if self.engine_mode == "legacy" else default_model()
        self.landmarker = detector_factory()
        self.calibrator = Calibrator()
        self.neuro_calibration = NeuroCalibration(self.calibrator)
        self._reset_gaze_engine()
        self.eyes_lost_ms = None
        self.neuro_result = None
        self.neuro = None
        self.neuro_frame = None
        self.auxiliary = None
        self.frame_times = deque(maxlen=120)
        self.aux_counts = {
            "long_eye_closures": 0,
            "head_turns": 0,
            "posture_changes": 0,
        }
        self.criteria = DetectionCriteria()
        self.zone = None
        self.detector = None
        self.phase = "calibrating"
        self.connection_ns = clock()
        self.exam_start_ms = None
        self.last_ms = -1
        self.last_sample = None
        self.last_saved_ms = -1000
        self.closed = False

    def now_ms(self):
        return max((self.clock() - self.connection_ns) // 1_000_000, self.last_ms + 1)

    def _reset_gaze_engine(self):
        self.gaze_collector = CalibrationCollector(self.gaze_model) if self.gaze_model else None  # fmt: skip
        self.gaze_calibration = None
        self.gaze_engine = None
        self.gaze_error = None

    def _use_gaze_model(self, model):
        """평가용: 특정 참가자를 빼고 학습한 가중치로 바꾼다 (보정 시작 전에만)."""
        self.gaze_model = model
        self._reset_gaze_engine()

    @property
    def judge(self):
        """시선 이탈·얼굴 미검출을 판정하는 쪽. 모드가 enhanced일 때만 새 엔진이다."""
        if self.engine_mode == "enhanced" and self.gaze_engine:
            return self.gaze_engine.events
        return self.detector

    def _record_departure(self, event, engine="legacy"):
        if not event:
            return
        payload = dict(
            kind=event.kind.value,
            start_ms=event.start_ms - self.exam_start_ms,
            end_ms=event.end_ms - self.exam_start_ms,
            duration_ms=event.duration_ms,
        )
        if engine == "enhanced":
            payload.update(
                engine=engine, unobserved_ms=event.unobserved_ms, blinks=event.blinks
            )
        if engine != ("enhanced" if self.engine_mode == "enhanced" else "legacy"):
            # 판정에 쓰지 않는 쪽의 결과는 종류를 나눠 남긴다. 같은 이탈을 두 번 세지 않는다.
            payload.update(kind=f"compare_{event.kind.value}", engine=engine, reference_only=True)  # fmt: skip
        self.store.append(self.attempt["id"], payload)

    def _record_gaze_engine(self, changes):
        events, uncertain = changes
        for event in events:
            self._record_departure(event, "enhanced")
        for start, end in uncertain:
            self.store.append(
                self.attempt["id"],
                dict(
                    kind="gaze_uncertain",
                    start_ms=max(0, start - self.exam_start_ms),
                    end_ms=max(0, end - self.exam_start_ms),
                    duration_ms=end - start,
                    reference_only=True,
                ),
            )

    def start(self):
        if self.phase != "ready":
            raise ValueError("보정을 완료하고 집중 구역을 확인한 뒤 시작하세요.")
        self.exam_start_ms = self.now_ms()
        self.detector = DepartureDetector(self.zone, self.criteria)
        self.eyes_lost_ms = None
        if self.gaze_calibration:
            self.gaze_engine = GazeEngine(
                self.gaze_calibration, self.gaze_model, self.criteria
            )
        self.phase = "exam"
        self.neuro = NeuroSession(self.neuro_result)
        self.neuro_frame = None
        self.auxiliary = None
        self.frame_times.clear()
        self.store.append(
            self.attempt["id"],
            dict(
                kind="session_started",
                start_ms=0,
                zone=asdict(self.zone),
                server_time=time.time(),
                gaze_engine=dict(
                    mode=self.engine_mode,
                    available=self.gaze_engine is not None,
                    **(self.gaze_engine.policy() if self.gaze_engine else {}),
                ),
                auxiliary_policy={
                    "version": 1,
                    "use": "supervisor_reference_only",
                    "risk_score_affected": False,
                    "gaze_decoder_enabled": False,
                    "hmm_enabled": False,
                    "head_yaw_deg": ns.HEAD_YAW_LIMIT_DEG,
                    "head_pitch_deg": ns.HEAD_PITCH_LIMIT_DEG,
                    "head_min_ms": ns.HEAD_TURN_MS,
                    "long_eye_closure_ms": ns.BLINK_MAX_MS,
                    "ear_threshold": self.neuro.monitor.blinks.threshold,
                    "perclos": "time_weighted_observed_intervals",
                    "measurement_gap_ms": 1000,
                },
            ),
        )
        self.store.set_live(self.attempt["id"], "active", self.status())
        return self.status()

    def recalibrate(self):
        if self.phase not in ("ready", "calibrating"):
            raise ValueError("시험 중에는 집중 구역을 바꿀 수 없습니다.")
        self.calibrator = Calibrator()
        self.neuro_calibration = NeuroCalibration(self.calibrator)
        self._reset_gaze_engine()
        self.neuro_result = self.neuro = self.neuro_frame = self.auxiliary = None
        self.zone = None
        self.phase = "calibrating"
        return self.status()

    def process(self, encoded):
        if self.closed or self.phase == "finished":
            raise ValueError("이미 종료한 연결입니다.")
        if not encoded or len(encoded) > 350_000:
            raise ValueError("웹캠 프레임은 350KB 이하여야 합니다.")
        try:
            with Image.open(BytesIO(encoded)) as header:
                if (
                    header.format != "JPEG"
                    or header.width > 1280
                    or header.height > 720
                ):
                    raise ValueError("1280×720 이하의 JPEG 프레임을 보내세요.")
        except (UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise ValueError("올바른 JPEG 프레임을 보내세요.") from exc
        frame = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[0] > 720 or frame.shape[1] > 1280:
            raise ValueError("1280×720 이하의 JPEG 프레임을 보내세요.")
        now = self.now_ms()
        result = self.landmarker.detect(frame, now)
        previous_ms = self.last_ms
        self.last_ms = now
        face = result.face_landmarks[0] if result.face_landmarks else None
        self.last_sample = pupil_sample(result, now, frame.shape[1], frame.shape[0])
        calibration_error = None
        if self.phase == "calibrating":
            self._collect_calibration(result, face, frame, now)
            if self.calibrator.done:
                try:
                    self._finish_gaze_calibration()
                    self.neuro_result = self.neuro_calibration.result()
                    self.zone = self.neuro_result.zone
                    self.neuro = NeuroSession(self.neuro_result)
                    self.phase = "ready"
                except CalibrationError as exc:
                    calibration_error = str(exc)
                    self.calibrator = Calibrator()
                    self.neuro_calibration = NeuroCalibration(self.calibrator)
                    self._reset_gaze_engine()
        elif self.phase in ("ready", "exam"):
            self.neuro_frame = self.neuro.update(
                face, now, frame.shape[1], frame.shape[0]
            )
            self.frame_times.append(now)
            if self.phase == "exam":
                self._update_legacy(face, now, previous_ms)
                if self.gaze_engine:
                    sample = measure(
                        self.gaze_model,
                        result,
                        frame,
                        now,
                        self.gaze_calibration.openings,
                    )
                    self._record_gaze_engine(self.gaze_engine.update(sample))
                self._record_auxiliary()
            if (
                self.phase == "exam"
                and now - self.exam_start_ms >= self.attempt["seconds"] * 1000
            ):
                return self.finish("time_limit")
        if self.neuro and (self.auxiliary is None or now - self.last_saved_ms >= 1000):
            self.auxiliary = self._auxiliary_summary()
        state = self.status()
        if calibration_error:
            state["calibration_error"] = calibration_error
        if result.face_landmarks:
            face = result.face_landmarks[0]
            state["iris"] = [
                [face[i].x, face[i].y] for i in (468, 473) if i < len(face)
            ]
        if now - self.last_saved_ms >= 1000:
            saved = {
                k: v
                for k, v in state.items()
                if k not in ("pupil", "iris", "calibration")
            }
            self.store.set_live(
                self.attempt["id"],
                "active" if self.phase == "exam" else "preparing",
                saved,
            )
            self.last_saved_ms = now
        return state

    def _collect_calibration(self, result, face, frame, now):
        """기존 5점 보정에 프레임을 넣고, 안정된 구간이면 새 엔진의 표본도 모은다."""
        cal = self.calibrator
        index, target, retries = cal.index, cal.target, cal.retries
        height, width = frame.shape[:2]
        self.neuro_calibration.add(face, now, width, height)
        if not self.gaze_collector:
            return
        if cal.retries != retries:
            self.gaze_collector.discard(index)
        elapsed = cal.progress * getattr(cal, "point_ms", 2000)
        if cal.index == index and elapsed >= getattr(cal, "settle_ms", SETTLE_MS):
            self.gaze_collector.add(
                index, target, measure(self.gaze_model, result, frame, now)
            )

    def _finish_gaze_calibration(self):
        if not self.gaze_collector:
            return
        try:
            self.gaze_calibration = self.gaze_collector.result()
        except CalibrationError as exc:
            if self.engine_mode == "enhanced":
                raise
            self.gaze_error = str(exc)  # shadow: 기존 판정은 그대로 진행한다

    def _update_legacy(self, face, now, previous_ms):
        """기존 집중 구역 판정. 깜빡임은 진행 중인 이탈을 끊지 않는다."""
        if previous_ms >= 0 and now - previous_ms > 1000:
            self._record_departure(self.detector.pause(now))
        if face and (
            self.neuro_frame.eyes_closed
            or self.last_sample.x is None
            or self.last_sample.y is None
        ):
            if self.eyes_lost_ms is None:
                self.eyes_lost_ms = now
            # 짧은 감음은 직전 상태를 유지하고, 길어지면 마지막 관측 시각에서 닫는다.
            if now - self.eyes_lost_ms > ns.BLINK_MAX_MS:
                self._record_departure(self.detector.pause(now))
        else:
            self.eyes_lost_ms = None
            self._record_departure(self.detector.update(self.last_sample))

    def _gaze_engine_summary(self):
        if self.engine_mode == "legacy":
            return None
        data = dict(
            mode=self.engine_mode,
            available=self.gaze_engine is not None or self.gaze_calibration is not None,
            error=self.gaze_error,
        )
        if self.gaze_engine:
            data.update(self.gaze_engine.report())
            for name, source in (
                ("legacy", self.detector),
                ("enhanced", self.gaze_engine.events),
            ):
                summary = source.summary(self.last_ms)
                data[name] = dict(
                    gaze=dict(count=summary.gaze.count, total_ms=summary.gaze.total_ms),
                    seat=dict(count=summary.seat.count, total_ms=summary.seat.total_ms),
                )
        return data

    def _record_auxiliary(self):
        if self.phase != "exam" or not self.neuro:
            return
        monitor = self.neuro.monitor
        sources = (
            ("long_eye_closures", monitor.blinks.long_closures, "eye_closure"),
            ("head_turns", monitor.head_turns.events, "head_turn"),
            ("posture_changes", self.neuro.drift.events, "posture_change"),
        )
        for key, events, kind in sources:
            for index in range(self.aux_counts[key], len(events)):
                event = events[index]
                payload = dict(
                    kind=kind,
                    start_ms=max(0, event.start_ms - self.exam_start_ms),
                    end_ms=max(0, event.end_ms - self.exam_start_ms),
                    duration_ms=event.duration_ms,
                    reference_only=True,
                )
                if kind == "posture_change":
                    payload["reason"] = self.neuro.drift.reasons[index]
                self.store.append(self.attempt["id"], payload)
            self.aux_counts[key] = len(events)

    def _auxiliary_summary(self, finalize=False):
        result = self.neuro.summary(finalize=finalize)
        allowed = (
            "blink_count",
            "blink_rate_per_min",
            "long_eye_closures",
            "ear_threshold",
            "fixation_count",
            "mean_fixation_ms",
            "saccade_count",
            "head_turn_count",
            "head_turn_total_ms",
            "departure_directions",
            "perclos_last",
            "perclos_observed_ms",
            "recalibration_recommended",
            "recalibration_reasons",
        )
        output = {key: result.get(key) for key in allowed}
        fps = None
        if len(self.frame_times) > 1 and self.frame_times[-1] > self.frame_times[0]:
            fps = round(
                1000
                * (len(self.frame_times) - 1)
                / (self.frame_times[-1] - self.frame_times[0]),
                1,
            )
        output.update(
            version=1,
            reference_only=True,
            measurement_fps=fps,
            low_sample_rate=fps is None or fps < 10,
            gaze_decoder_enabled=False,
            hmm_enabled=False,
            gaze_engine=self._gaze_engine_summary(),
        )
        if output["low_sample_rate"]:
            output["blink_rate_per_min"] = None
        return output

    def status(self):
        sample = self.last_sample
        tracking = (
            "waiting"
            if sample is None
            else "no_face"
            if not sample.face_detected
            else "eyes_closed"
            if self.neuro_frame and self.neuro_frame.eyes_closed
            else "eyes_unavailable"
            if sample.x is None or sample.y is None
            else "tracking"
        )
        state = dict(
            type="state",
            phase=self.phase,
            tracking=tracking,
            pupil=[sample.x, sample.y]
            if sample and sample.x is not None and sample.y is not None
            else None,
            zone=asdict(self.zone) if self.zone else None,
            remaining_seconds=max(
                0,
                self.attempt["seconds"]
                - (
                    (max(self.last_ms, 0) - self.exam_start_ms) / 1000
                    if self.exam_start_ms is not None
                    else 0
                ),
            ),
            criteria=self.criteria.as_dict(),
        )
        if self.detector:
            state.update(summary_data(self.judge.summary(self.last_ms)))
        else:
            state.update(
                level="normal",
                level_label=LEVEL_LABELS["normal"],
                gaze=dict(count=0, total_ms=0),
                seat=dict(count=0, total_ms=0),
            )
        if self.auxiliary is not None:
            state["auxiliary"] = self.auxiliary
        state["posture_check"] = bool(
            self.neuro and self.neuro.drift.recalibration_needed
        )
        if self.phase == "calibrating":
            state["calibration"] = dict(
                index=self.calibrator.index,
                total=len(self.calibrator.targets),
                target=self.calibrator.target,
                progress=self.calibrator.progress,
                retries=self.calibrator.retries,
            )
        return state

    def finish(self, reason="submitted"):
        if self.phase == "finished":
            return self.status()
        if self.detector:
            # Only observed time contributes to gaze/seat counters. A missing connection is a separate event.
            end_ms = max(self.last_ms, self.exam_start_ms)
            self._record_departure(self.detector.finish(end_ms))
            if self.gaze_engine:
                self._record_gaze_engine(self.gaze_engine.finish())
            if reason not in ("submitted", "time_limit"):
                self.store.append(
                    self.attempt["id"],
                    dict(
                        kind="connection_lost",
                        start_ms=max(0, end_ms - self.exam_start_ms),
                        reason=reason,
                    ),
                )
            summary = summary_data(self.judge.summary(end_ms))
        else:
            summary = dict(
                level="normal",
                level_label=LEVEL_LABELS["normal"],
                gaze=dict(count=0, total_ms=0),
                seat=dict(count=0, total_ms=0),
                note="시험 시작 전 종료",
            )
        if self.neuro and self.detector:
            self.auxiliary = self._auxiliary_summary(finalize=True)
            self._record_auxiliary()
            summary["auxiliary"] = self.auxiliary
        self.store.finalize(self.attempt["id"], summary, reason)
        self.phase = "finished"
        return self.status()

    def close(self):
        if not self.closed:
            try:
                if self.phase != "finished":
                    self.finish(
                        "connection_lost" if self.detector else "calibration_cancelled"
                    )
            finally:
                self.landmarker.close()
                self.closed = True
