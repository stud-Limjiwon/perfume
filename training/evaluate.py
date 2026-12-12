"""MPIIFaceGaze 표본으로 같은 MediaPipe 가중치의 정지영상 검출 성능을 평가한다.

3D 시선 각도·화면 응시 좌표 정확도·시험 부정행위 정확도를 평가하지 않는다.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
import numpy as np

from config.settings import (
    FACE_LANDMARKER_MODEL,
    PROJECT_ROOT,
    MIN_FACE_DETECTION_CONFIDENCE,
    MIN_FACE_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
)
from src.features import pupil_position

POSE_BINS = ("0–<10°", "10–<20°", "20–<30°", "≥30°")
CORNER_INDICES = (33, 133, 362, 263)


def reference_yaw(rotation):
    """데이터셋 카메라 좌표계의 Rodrigues 회전에서 법선 축의 좌우 회전 크기를 구한다."""
    vector = np.asarray(rotation, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("유효한 회전 벡터가 아닙니다.")
    matrix, _ = cv2.Rodrigues(vector)
    return abs(math.degrees(math.atan2(matrix[0, 2], matrix[2, 2])))


def pose_bin(yaw):
    if not math.isfinite(yaw) or yaw < 0:
        raise ValueError("유효하지 않은 각도")
    return POSE_BINS[0 if yaw < 10 else 1 if yaw < 20 else 2 if yaw < 30 else 3]


def eye_corner_nme(predicted, reference):
    """4개 눈꼬리 평균 거리 / 양쪽 눈꼬리 중점 간 거리. 동공 정답 오차가 아니다."""
    a = np.asarray(predicted, dtype=float)
    b = np.asarray(reference, dtype=float)
    if (
        a.shape != (4, 2)
        or b.shape != (4, 2)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        return None
    a = a[np.lexsort((a[:, 1], a[:, 0]))]
    b = b[np.lexsort((b[:, 1], b[:, 0]))]
    distance = float(np.linalg.norm(b[:2].mean(axis=0) - b[2:].mean(axis=0)))
    if distance <= 1e-8:
        return None
    return float(np.linalg.norm(a - b, axis=1).mean() / distance)


def summarize(rows):
    n = len(rows)
    values = np.asarray(
        [r["eye_corner_nme"] for r in rows if r["eye_corner_nme"] is not None],
        dtype=float,
    )
    latency = np.asarray(
        [r["inference_ms"] for r in rows if r["inference_ms"] is not None], dtype=float
    )
    result = dict(n=n, participants=len({r["subject"] for r in rows}))
    for key in (
        "image_readable",
        "face_detected",
        "iris_centers_available",
        "pupil_feature_available",
    ):
        count = sum(bool(r[key]) for r in rows)
        result[key + "_count"] = count
        result[key + "_rate"] = count / n if n else None
    result.update(
        eye_corner_nme_n=len(values),
        eye_corner_nme_mean=float(values.mean()) if len(values) else None,
        eye_corner_nme_median=float(np.median(values)) if len(values) else None,
        eye_corner_nme_p95=float(np.percentile(values, 95)) if len(values) else None,
        inference_ms_mean=float(latency.mean()) if len(latency) else None,
        inference_ms_median=float(np.median(latency)) if len(latency) else None,
        inference_ms_p95=float(np.percentile(latency, 95)) if len(latency) else None,
    )
    return result


class IndependentDetector:
    """같은 가중치를 IMAGE 모드로 실행해 서로 다른 사진 사이의 추적 상태를 제거한다."""

    def __init__(self, model_path):
        self.model = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_buffer=Path(model_path).read_bytes(),
                    delegate=mp.tasks.BaseOptions.Delegate.CPU,
                ),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=MIN_FACE_DETECTION_CONFIDENCE,
                min_face_presence_confidence=MIN_FACE_PRESENCE_CONFIDENCE,
                min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
        )

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    def close(self):
        self.model.close()


def image_frame(path):
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("영상 디코딩 실패")
    h, w = frame.shape[:2]
    scale = min(1, 640 / w, 480 / h)
    if scale < 1:
        frame = cv2.resize(
            frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
    return frame, (w, h)


def evaluate_one(sample, base, detector):
    row = dict(
        subject=sample["subject"],
        image=sample["image"],
        reference_abs_yaw_deg=reference_yaw(sample["rotation"]),
        image_readable=False,
        face_detected=False,
        iris_centers_available=False,
        pupil_feature_available=False,
        eye_corner_nme=None,
        inference_ms=None,
        error="",
    )
    row["pose_bin"] = pose_bin(row["reference_abs_yaw_deg"])
    path = (base / sample["image"]).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError("영상 경로가 평가 폴더 밖입니다.")
    try:
        frame, (original_w, original_h) = image_frame(path)
        row["image_readable"] = True
        height, width = frame.shape[:2]
        before = time.perf_counter_ns()
        result = detector.detect(frame)
        row["inference_ms"] = (time.perf_counter_ns() - before) / 1e6
        if not result.face_landmarks:
            return row
        row["face_detected"] = True
        landmarks = result.face_landmarks[0]
        if len(landmarks) > 473:
            row["iris_centers_available"] = all(
                math.isfinite(landmarks[i].x)
                and math.isfinite(landmarks[i].y)
                and 0 <= landmarks[i].x <= 1
                and 0 <= landmarks[i].y <= 1
                for i in (468, 473)
            )
            row["pupil_feature_available"] = (
                pupil_position(landmarks, width, height) is not None
            )
        if len(landmarks) > max(CORNER_INDICES):
            reference = np.asarray(sample["landmarks"][:4], dtype=float) * [
                width / original_w,
                height / original_h,
            ]
            if ((reference >= [0, 0]) & (reference <= [width, height])).all():
                predicted = np.asarray(
                    [
                        [landmarks[i].x * width, landmarks[i].y * height]
                        for i in CORNER_INDICES
                    ]
                )
                row["eye_corner_nme"] = eye_corner_nme(predicted, reference)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        row["error"] = type(exc).__name__ + ": " + str(exc)
    return row


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data/raw/MPIIFaceGaze/subset-100-seed42/manifest.json",
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs/mpiifacegaze-evaluation"
    )
    parser.add_argument("--model", type=Path, default=FACE_LANDMARKER_MODEL)
    args = parser.parse_args()
    if (args.output / "summary.json").exists():
        parser.error("기존 평가 결과를 덮어쓰지 않습니다. 다른 --output을 지정하세요.")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    base = args.manifest.parent
    samples = manifest["samples"]
    # A single lower-priority worker preserves capacity for the live team-test server.
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(
            ctypes.windll.kernel32.GetCurrentProcess(), 0x4000
        )
    detector = IndependentDetector(args.model)
    rows = []
    try:
        warmup, _ = image_frame(base / samples[0]["image"])
        for _ in range(3):
            detector.detect(warmup)
        for i, sample in enumerate(samples, 1):
            path = base / sample["image"]
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != manifest["sha256"][sample["image"]]:
                raise ValueError("표본 SHA-256 불일치: " + sample["image"])
            rows.append(evaluate_one(sample, base, detector))
            if i % 100 == 0:
                print(f"평가 {i}/{len(samples)}", flush=True)
            time.sleep(0.002)
    finally:
        detector.close()
    groups = [
        dict(group=label, **summarize([r for r in rows if r["pose_bin"] == label]))
        for label in POSE_BINS
    ]
    subjects = [
        dict(subject=subject, **summarize([r for r in rows if r["subject"] == subject]))
        for subject in sorted({r["subject"] for r in rows})
    ]
    summary = dict(
        dataset="MPIIFaceGaze",
        doi=manifest["doi"],
        license=manifest["license"],
        seed=manifest["seed"],
        per_person=manifest["per_person"],
        created_utc=datetime.now(timezone.utc).isoformat(),
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        environment=dict(
            python=sys.version.split()[0],
            opencv=cv2.__version__,
            mediapipe=mp.__version__,
            platform=platform.platform(),
            processor=platform.processor(),
        ),
        protocol=dict(
            mode="IMAGE",
            max_image_size=[640, 480],
            warmup=3,
            face_threshold=MIN_FACE_DETECTION_CONFIDENCE,
            presence_threshold=MIN_FACE_PRESENCE_CONFIDENCE,
            reference_pose="abs atan2(R[0,2],R[2,2]) degrees from provided estimated rotation vector",
            pose_bins=list(POSE_BINS),
            nme="mean 4 eye-corner distances / reference inter-eye-center distance; fixed x ordering",
            timing="RGB conversion + single-image MediaPipe CPU inference; image IO, resizing, feature calculation and network excluded",
            scope="detection robustness and eye-corner localization only; no gaze-angle, screen-coordinate or cheating accuracy",
        ),
        overall=summarize(rows),
        by_pose=groups,
        by_subject=subjects,
    )
    write_csv(args.output / "per_image.csv", rows)
    write_csv(args.output / "by_pose.csv", groups)
    write_csv(args.output / "by_subject.csv", subjects)
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2), flush=True)
    print("RESULT", args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
