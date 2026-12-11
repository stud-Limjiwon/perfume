"""뇌공학 보조 지표 미리보기 (5점 보정 → 실시간 지표 → 종료 요약).

1. 전체 화면에 기존과 같은 5개 점이 차례로 나온다. 고개를 고정하고 눈으로 점을 본다.
   이 단계에서 집중 구역(기존 Calibrator), 시선 디코더, EAR·머리·거리 기준을 함께 정한다.
2. 웹캠 화면 위에 EAR·깜빡임·머리 자세·도약/고정·P(과제 이탈)·PERCLOS·재보정 권고와
   추정 시선 위치(화면 축소 지도)를 표시한다.
3. Q로 끝내면 요약(JSON)을 출력한다. 기존 시험 판정과 기록에는 영향을 주지 않는다.

    .\\.venv\\Scripts\\python.exe neuro_preview.py
    .\\.venv\\Scripts\\python.exe neuro_preview.py --json logs\\neuro_summary.json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from config import neuro_settings as ns
from config.settings import CAMERA_INDEX, FACE_LANDMARKER_MODEL
from src.camera import run_preview
from src.landmarks import FaceLandmarkDetector, draw_landmarks
from src.neuro_metrics import CalibrationError, NeuroCalibration, NeuroSession

CALIBRATION_WINDOW = "Neuro calibration - look at the dot"
CANVAS = (720, 1280)  # 보정 화면 (높이, 폭). 전체 화면으로 늘려 표시한다
YELLOW = (0, 255, 255)
RED = (0, 0, 255)


def draw_target(target, progress: float, retries: int) -> np.ndarray:
    height, width = CANVAS
    canvas = np.full((height, width, 3), 30, np.uint8)
    x, y = round(target[0] * width), round(target[1] * height)
    cv2.circle(canvas, (x, y), 22, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), 6, RED, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (x, y), (30, 30), -90, 0, 360 * progress, YELLOW, 3)
    text = "Keep your head still and follow the dot with your eyes"
    if retries:
        text += f"  (retry {retries})"
    cv2.putText(canvas, text, (40, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (220, 220, 220), 2, cv2.LINE_AA)
    return canvas


class NeuroPreview:
    """run_preview의 프레임 처리 콜백. display=False면 보정 창을 띄우지 않는다."""

    def __init__(self, detector, display: bool = True) -> None:
        self.detector = detector
        self.display = display
        self.calibration = NeuroCalibration()
        self.session: NeuroSession | None = None
        self.message = ""
        self._window_open = False

    def _calibrate(self, face, timestamp_ms, width, height):
        self.calibration.add(face, timestamp_ms, width, height)
        if self.calibration.done:
            try:
                self.session = NeuroSession(self.calibration.result())
                err = self.session.calibration.mapping_error
                if err is None:
                    self.message = "calibrated"
                elif self.session.gaze_reliable:
                    self.message = f"calibrated (gaze decoder CV error {err:.2f})"
                else:
                    self.message = f"calibrated / gaze decoder unreliable (CV {err:.2f})"
            except CalibrationError as exc:
                print(f"보정 실패, 다시 시작합니다: {exc}", flush=True)
                self.calibration = NeuroCalibration()
            if self.session and self._window_open:
                cv2.destroyWindow(CALIBRATION_WINDOW)
                self._window_open = False
        cal = self.calibration.calibrator
        if self.display and self.session is None and cal.target is not None:
            if not self._window_open:
                cv2.namedWindow(CALIBRATION_WINDOW, cv2.WINDOW_NORMAL)
                cv2.setWindowProperty(
                    CALIBRATION_WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
                )
                self._window_open = True
            cv2.imshow(CALIBRATION_WINDOW, draw_target(cal.target, cal.progress, cal.retries))
        return [f"Calibration {cal.index + 1}/{len(cal.targets)}"] if cal.target else []

    def _overlay(self, frame) -> list[str]:
        s = self.session
        m = s.monitor
        head = f"yaw {frame.head.yaw:+.0f} pitch {frame.head.pitch:+.0f}" if frame.head else "-"
        perclos = s.perclos.value
        lines = [
            f"EAR {frame.ear:.3f}" if frame.ear is not None else "EAR -",
            f"blinks {len(m.blinks.blinks)}{'  [closed]' if frame.eyes_closed else ''}",
            f"head {head}{'  [turned]' if frame.head_turned else ''}",
            f"saccades {len(m.saccades.onsets)}  fixations {len(m.fixations.fixations)}",
            f"P(off-task) {frame.p_off_task:.2f}"
            + ("  [gaze out]" if frame.gaze_out else ""),
            f"PERCLOS {perclos:.2f}" if perclos is not None else "PERCLOS -",
        ]
        if s.drift.recalibration_needed:
            lines.append("RECALIBRATION RECOMMENDED")
        if self.message:
            lines.append(self.message)
        return lines

    def _draw_gaze_map(self, output) -> None:
        """오른쪽 아래에 화면 축소 지도와 추정 시선 위치를 그린다."""
        height, width = output.shape[:2]
        mw, mh = 160, 90
        x0, y0 = width - mw - 10, height - mh - 40
        cv2.rectangle(output, (x0, y0), (x0 + mw, y0 + mh), (255, 255, 255), 1)
        gaze = self.session.gaze
        if not self.session.gaze_reliable:
            cv2.line(output, (x0, y0), (x0 + mw, y0 + mh), (128, 128, 128), 1)
            cv2.putText(output, "gaze map off", (x0 + 5, y0 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
        elif gaze is not None:
            gx = int(np.clip(gaze[0], -0.1, 1.1) * mw) + x0
            gy = int(np.clip(gaze[1], -0.1, 1.1) * mh) + y0
            cv2.circle(output, (gx, gy), 5, RED, -1, cv2.LINE_AA)

    def __call__(self, frame, timestamp_ms: int):
        height, width = frame.shape[:2]
        result = self.detector.detect(frame, timestamp_ms)
        face = result.face_landmarks[0] if result.face_landmarks else None
        output = draw_landmarks(frame, result)
        if self.session is None:
            lines = self._calibrate(face, timestamp_ms, width, height)
        else:
            features = self.session.update(face, timestamp_ms, width, height)
            lines = self._overlay(features)
            self._draw_gaze_map(output)
        for i, text in enumerate(lines):
            color = RED if text.startswith("RECAL") else YELLOW
            cv2.putText(output, text, (10, 90 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, color, 1, cv2.LINE_AA)
        return output

    def summary(self) -> dict | None:
        return self.session.summary() if self.session else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Neuro-engineering gaze metrics preview")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--camera-index", type=int, default=CAMERA_INDEX)
    parser.add_argument("--model-path", type=Path, default=FACE_LANDMARKER_MODEL)
    parser.add_argument("--json", type=Path, help="save the summary as JSON")
    args = parser.parse_args()
    preview = None
    try:
        with FaceLandmarkDetector(args.model_path) as detector:
            preview = NeuroPreview(detector)
            run_preview(
                max_frames=args.max_frames,
                frame_processor=preview,
                camera_index=args.camera_index,
            )
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"실행 실패: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    summary = preview.summary() if preview else None
    if summary is None:
        print("보정을 마치지 못해 요약이 없습니다.")
        return 1
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding="utf-8")
    print(f"(PERCLOS 참고 기준 {ns.PERCLOS_ALERT}, 모든 값은 판정이 아닌 참고 지표)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
