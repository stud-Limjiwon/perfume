"""공개 데이터 평가의 표본·좌표계·분모·무결성 계산을 검증한다."""

import io
import math
import zipfile

import numpy as np
import pytest

from training.evaluate import (
    eye_corner_nme,
    pose_bin,
    reference_yaw,
    summarize,
    POSE_BINS,
)
from training.mpiifacegaze_data import parse_annotations, balanced_sample, decode_member


def line(image="day01/0001.jpg", yaw=0):
    values = [
        100,
        100,
        10,
        20,
        20,
        20,
        60,
        20,
        70,
        20,
        25,
        55,
        55,
        55,
        0,
        yaw,
        0,
        0,
        0,
        500,
        0,
        0,
        500,
        100,
        100,
        0,
    ]
    return image + " " + " ".join(map(str, values)) + " left"


def test_annotation_columns_and_duplicate_images():
    rows = parse_annotations(line(yaw=0.3) + "\n" + line(yaw=0.3), "p00")
    assert len(rows) == 1
    assert rows[0].rotation == pytest.approx((0, 0.3, 0))
    assert rows[0].landmarks[:2] == ((10, 20), (20, 20))
    assert rows[0].image == "Data/p00/day01/0001.jpg"


@pytest.mark.parametrize(
    "text", [line("../escape.jpg"), "invalid 1 2", line().replace("500", "nan", 1)]
)
def test_invalid_annotation_fails_instead_of_silent_skipping(text):
    with pytest.raises(ValueError):
        parse_annotations(text, "p00")


def test_sampling_is_participant_balanced_and_reproducible():
    samples = []
    for subject in ("p00", "p01", "p02"):
        samples.extend(
            parse_annotations(
                "\n".join(line(f"day01/{i:04d}.jpg") for i in range(20)), subject
            )
        )
    first = balanced_sample(samples, 5, 42)
    assert first == balanced_sample(list(reversed(samples)), 5, 42)
    assert len(first) == 15
    assert all(sum(s.subject == p for s in first) == 5 for p in ("p00", "p01", "p02"))
    assert first != balanced_sample(samples, 5, 43)


@pytest.mark.parametrize(
    "yaw,group", [(0, 0), (9.99, 0), (10, 1), (19.99, 1), (20, 2), (30, 3), (75, 3)]
)
def test_pose_strata_use_reference_rotation_and_fixed_boundaries(yaw, group):
    value = reference_yaw((0, math.radians(yaw), 0))
    assert value == pytest.approx(yaw)
    # Floating representation of exact 30 degrees may be just below the boundary.
    assert pose_bin(yaw) == POSE_BINS[group]


def test_corner_error_is_scale_invariant_and_has_known_denominator():
    reference = np.array([[10, 20], [20, 20], [60, 20], [70, 20]], float)
    predicted = reference + [5, 0]
    assert eye_corner_nme(predicted, reference) == pytest.approx(0.1)
    assert eye_corner_nme(predicted * 3, reference * 3) == pytest.approx(0.1)
    assert eye_corner_nme(predicted[::-1], reference) == pytest.approx(0.1)
    assert eye_corner_nme(reference, reference) == 0
    assert eye_corner_nme(np.zeros((4, 2)), np.zeros((4, 2))) is None


def test_failures_stay_in_detection_denominator():
    rows = [
        dict(
            subject="p00",
            image_readable=True,
            face_detected=True,
            iris_centers_available=True,
            pupil_feature_available=True,
            eye_corner_nme=0.1,
            inference_ms=10,
        ),
        dict(
            subject="p01",
            image_readable=True,
            face_detected=False,
            iris_centers_available=False,
            pupil_feature_available=False,
            eye_corner_nme=None,
            inference_ms=2,
        ),
    ]
    summary = summarize(rows)
    assert summary["n"] == 2 and summary["face_detected_rate"] == 0.5
    assert summary["eye_corner_nme_n"] == 1 and summary["eye_corner_nme_mean"] == 0.1
    assert summary["inference_ms_mean"] == 6
    assert summarize([])["face_detected_rate"] is None


def test_partial_zip_member_rejects_corruption():
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("Data/a.txt", b"public example")
    payload = file.getvalue()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        z = archive.getinfo("Data/a.txt")
        info = dict(
            compression=z.compress_type,
            compressed=z.compress_size,
            size=z.file_size,
            crc=z.CRC,
        )
    assert decode_member(info, payload) == b"public example"
    corrupted = bytearray(payload)
    corrupted[30 + len("Data/a.txt")] = 0
    with pytest.raises(ValueError, match="CRC"):
        decode_member(info, corrupted)
