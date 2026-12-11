"""neuro_preview.py의 보정 → 측정 흐름을 가짜 검출기로 검증한다 (웹캠·창 불필요)."""

from types import SimpleNamespace

import numpy as np

from neuro_preview import NeuroPreview, draw_target
from tests.test_neuro_metrics import iris_for
from tests.test_oculomotor import S, full_face


class ScriptedDetector:
    """보정 중에는 화면에 뜬 점을 보는 얼굴을, 이후에는 정해진 얼굴을 돌려준다."""

    def __init__(self, preview_ref, after):
        self.preview_ref = preview_ref
        self.after = iter(after)

    def detect(self, frame, timestamp_ms):
        preview = self.preview_ref[0]
        if preview.session is None:
            target = preview.calibration.target or (0.5, 0.5)
            face = full_face(iris=iris_for(target))
        else:
            face = next(self.after)
        return SimpleNamespace(face_landmarks=[face] if face else [])


def test_preview_calibrates_then_tracks():
    after = [full_face(iris=iris_for((0.5, 0.5)))] * 30
    after += [full_face(opening=0.02)] * 5 + [full_face()] * 20 + [None] * 3
    ref = [None]
    preview = NeuroPreview(ScriptedDetector(ref, after), display=False)
    ref[0] = preview
    frame = np.zeros((S, S, 3), np.uint8)
    t = 0
    for _ in range(400):  # 5점 × 2초 ≈ 303 프레임
        assert preview(frame, t).shape == frame.shape
        t += 33
        if preview.session:
            break
    assert preview.session is not None
    assert "calibrated" in preview.message
    for _ in range(len(after)):
        preview(frame, t)
        t += 33
    summary = preview.summary()
    assert summary["blink_count"] == 1
    assert summary["gaze_mapping_error"] is not None


def test_calibration_target_drawing():
    canvas = draw_target((0.5, 0.5), 0.5, retries=1)
    assert canvas.shape == (720, 1280, 3)
    assert tuple(canvas[360, 640]) == (0, 0, 255)  # 빨간 점 중심
