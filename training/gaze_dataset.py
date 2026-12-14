"""공식 MPIIFaceGaze Data.zip에서 시선 정답과 웹 서비스와 같은 입력 특징을 추출한다.

영상은 압축 파일에서 메모리로만 읽고 풀어 두지 않는다. 결과 캐시에는 얼굴 특징이 들어
있으므로 Git 제외 경로(data/features)에만 저장한다.

주석(공식 readme): 2~3열 화면 응시 픽셀, 4~15열 6개 얼굴 점, 16~21열 추정 머리 자세,
22~24열 얼굴 중심 fc, 25~27열 응시 목표 gt. 시선 = gt − fc (카메라 좌표계, mm).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np

from config.settings import FACE_LANDMARKER_MODEL, PROJECT_ROOT
from src import gaze_geometry as gg
from src.features import pupil_position
from src.oculomotor import head_pose
from training.mpiifacegaze_data import ARCHIVE_MD5, parse_annotations

ARCHIVE = PROJECT_ROOT / "data/raw/MPIIFaceGaze/Data.zip"
CACHE = PROJECT_ROOT / "data/features/mpiifacegaze_gaze_v1.npz"


def ground_truth(raw):
    """28열 주석 한 줄 → 시선 단위 벡터, 얼굴 중심, 응시 목표, 화면 픽셀, 머리 회전 벡터."""
    n = np.asarray(raw[1:27], dtype=float)
    center, target = n[20:23], n[23:26]
    gaze = target - center
    return dict(
        gaze=gaze / np.linalg.norm(gaze),
        center=center,
        target=target,
        screen=n[0:2],
        head_rvec=n[14:17],
    )


def screen_sizes(archive):
    from scipy.io import loadmat

    sizes = {}
    for i in range(15):
        m = loadmat(
            io.BytesIO(archive.read(f"Data/p{i:02d}/Calibration/screenSize.mat"))
        )
        sizes[f"p{i:02d}"] = [
            float(m[k].squeeze())
            for k in ("width_pixel", "height_pixel", "width_mm", "height_mm")
        ]
    return sizes


def resize_like_service(frame):
    h, w = frame.shape[:2]
    scale = min(1, 640 / w, 480 / h)
    if scale < 1:
        frame = cv2.resize(
            frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
    return frame


def frame_features(frame, detector):
    """검출 실패면 None. 학습과 실시간 경로가 같은 gaze_geometry 함수를 쓴다."""
    result = detector.detect(frame)
    if not result.face_landmarks:
        return None
    h, w = frame.shape[:2]
    face = result.face_landmarks[0]
    points = gg.landmark_pixels(face, w, h)
    matrices = result.facial_transformation_matrixes
    head = gg.head_state(matrices[0] if matrices else None)
    if points is None or head is None:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    eyes, quality, patches = [], [], []
    for i in (0, 1):
        e = gg.measure_eye(points, i)
        if e is None:
            return None
        q = gg.eye_image_quality(gray, points, i)
        eyes.append((e.u, e.v, e.opening, e.width_px))
        quality.append(
            (q.glare, q.contrast, q.sharpness, q.pixels) if q else (np.nan,) * 4
        )
        patches.append(gg.eye_patch(gray, points, i))
    legacy = pupil_position(face, w, h) or (np.nan, np.nan)
    pnp = head_pose(face, w, h)
    return dict(
        eyes=eyes,
        quality=quality,
        patches=patches,
        rotation=head.rotation,
        translation=head.translation,
        points=np.array([(p.x, p.y, p.z) for p in face], np.float32),
        legacy=legacy,
        pnp=(pnp.yaw, pnp.pitch, pnp.roll) if pnp else (np.nan,) * 3,
    )


def _subject(args):
    archive_path, subject, limit = args
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    cv2.setNumThreads(1)

    class Detector:
        def __init__(self):
            self.model = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_buffer=FACE_LANDMARKER_MODEL.read_bytes()
                    ),
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=1,
                    output_facial_transformation_matrixes=True,
                )
            )

        def detect(self, frame):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return self.model.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            )

    detector, rows = Detector(), []
    with zipfile.ZipFile(archive_path) as archive:
        text = archive.read(f"Data/{subject}/{subject}.txt").decode("utf-8-sig")
        samples = parse_annotations(text, subject)[:limit]
        for s in samples:
            data = np.frombuffer(archive.read(s.image), np.uint8)
            frame = resize_like_service(cv2.imdecode(data, cv2.IMREAD_COLOR))
            row = dict(subject=subject, image=s.image, **ground_truth(s.raw))
            f = frame_features(frame, detector)
            row["detected"] = f is not None
            row["frame_size"] = frame.shape[1], frame.shape[0]
            row.update(
                f
                or dict(
                    eyes=np.full((2, 4), np.nan),
                    quality=np.full((2, 4), np.nan),
                    patches=np.zeros((2, *gg.PATCH_SIZE[::-1]), np.uint8),
                    rotation=np.full((3, 3), np.nan),
                    translation=np.full(3, np.nan),
                    points=np.full((gg.LANDMARK_COUNT, 3), np.nan, np.float32),
                    legacy=(np.nan, np.nan),
                    pnp=(np.nan,) * 3,
                )
            )
            rows.append(row)
    detector.model.close()
    return rows


def extract(archive_path=ARCHIVE, cache=CACHE, workers=4, limit=None):
    md5 = hashlib.md5()
    with open(archive_path, "rb") as f:
        while block := f.read(1 << 22):
            md5.update(block)
    if md5.hexdigest() != ARCHIVE_MD5:
        raise RuntimeError("Data.zip이 공식 MD5와 다릅니다.")
    with zipfile.ZipFile(archive_path) as archive:
        sizes = screen_sizes(archive)
    started, rows = time.time(), []
    jobs = [(archive_path, f"p{i:02d}", limit) for i in range(15)]
    with ProcessPoolExecutor(workers) as pool:
        for (_, subject, _), part in zip(jobs, pool.map(_subject, jobs)):
            rows += part
            print(
                subject,
                len(part),
                sum(r["detected"] for r in part),
                f"{time.time() - started:.0f}s",
                flush=True,
            )
    arrays = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        **arrays,
        meta=json.dumps(
            dict(
                archive_md5=ARCHIVE_MD5,
                screen_sizes=sizes,
                model_sha256=hashlib.sha256(
                    FACE_LANDMARKER_MODEL.read_bytes()
                ).hexdigest(),
            )
        ),
    )
    print("CACHE", cache, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="참가자별 앞부분만 (점검용)")
    a = parser.parse_args()
    extract(a.archive, a.cache, a.workers, a.limit)
