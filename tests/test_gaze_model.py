"""양안 융합, 측정 품질, 개인 보정, 허용 오차."""

import numpy as np
import pytest

from src import gaze_geometry as gg
from src import gaze_model as gm
from src.calibration import TARGETS

MODEL = gm.default_model()
RNG = np.random.default_rng(1)


def batch(n=4):
    eyes = np.tile([0.02, -0.05, 0.27, 30.0], (n, 2, 1))
    patches = RNG.integers(60, 200, (n, 2, 18, 30)).astype(np.uint8)
    quality = np.tile([0.0, 0.3, 0.08, 200.0], (n, 2, 1))
    view = gm.normalize_view(
        np.tile(np.eye(3), (n, 1, 1)),
        np.tile([0.0, 0.0, 40.0], (n, 1)),
        np.tile([320.0, 180.0], (n, 1)),
        np.tile([640, 360], (n, 1)),
    )
    return eyes, patches, quality, view


def test_weights_are_finite_and_carry_the_dataset_license():
    for key, value in MODEL.p.items():
        if value.dtype.kind == "f":
            assert np.isfinite(value).all(), key
    assert "CC BY-NC-SA" in str(MODEL.p["license"])


def test_fusion_is_the_mean_of_usable_eyes_and_works_with_one_eye():
    data = batch(1)
    both, s = MODEL.predict(*data, [[True, True]])
    left, _ = MODEL.predict(*data, [[True, False]])
    right, _ = MODEL.predict(*data, [[False, True]])
    mean = np.mean([gg.vector_to_angles(v[0]) for v in (left, right)], axis=0)
    assert gg.vector_to_angles(both[0]) == pytest.approx(mean, abs=1e-6)
    assert not np.allclose(left, right)
    assert np.isfinite(s).all()


def test_no_usable_eye_gives_infinite_uncertainty_not_a_guess():
    vector, sigma = MODEL.predict(*batch(1), [[False, False]])
    assert np.isnan(vector).all() and np.isinf(sigma).all()


def test_worse_conditions_never_lower_the_predicted_uncertainty():
    """흐림·반사·작은 눈·큰 머리 각도는 불확실성을 줄일 수 없다 (부호 제약)."""
    assert (MODEL.p["noise_weights"] >= 0).all()
    eyes, patches, quality, view = batch(1)
    good = MODEL.predict(eyes, patches, quality, view)[1]
    small, blurred = eyes.copy(), quality.copy()
    small[:, :, 3] = 16
    blurred[:, :, 2] = 0.01
    assert MODEL.predict(small, patches, quality, view)[1] >= good
    assert MODEL.predict(eyes, patches, blurred, view)[1] > good


def test_features_outside_the_training_range_are_clipped():
    eyes, patches, quality, view = batch(1)
    low, high = MODEL.p["input_range"]
    a, b = eyes.copy(), eyes.copy()
    a[:, :, 0], b[:, :, 0] = high[0], high[0] * 50
    assert np.allclose(
        MODEL.predict(a, patches, quality, view)[0],
        MODEL.predict(b, patches, quality, view)[0],
    )


def affine(p):
    p = np.asarray(p)
    return np.column_stack([0.53 - p[:, 0] / 33, (p[:, 1] - 0.5) / 19])


def fit(points, targets, noise=None):
    p = MODEL.p
    noise = p["prior_noise"] if noise is None else noise
    return gm.fit_screen_map(points, targets, p["prior_mean"], p["prior_cov"], noise)


def plane_points():
    t = np.array(TARGETS)
    return np.column_stack([(0.53 - t[:, 0]) * 33, t[:, 1] * 19 + 0.5])


def test_calibration_recovers_a_personal_mapping():
    points = plane_points()
    screen = fit(points, TARGETS, noise=np.array([1e-6, 1e-6]))
    assert screen.to_screen(points) == pytest.approx(np.array(TARGETS), abs=0.01)
    assert (screen.residual < 0.01).all()


def test_calibration_prior_limits_the_damage_of_one_bad_point():
    """보정점 하나를 잘못 봐도 일반 최소제곱보다 새 시선의 오차가 작다."""
    points, check = plane_points(), RNG.uniform([-12, 2], [12, 18], (200, 2))
    points[1] += [9, 7]
    x = np.column_stack([points, np.ones(5)])
    ols = np.linalg.lstsq(x, np.array(TARGETS), rcond=None)[0]
    error = np.abs(fit(points, TARGETS).to_screen(check) - affine(check)).mean()
    ols_error = np.abs(np.column_stack([check, np.ones(200)]) @ ols - affine(check))
    assert error < ols_error.mean()


def test_calibration_rejects_missing_points():
    with pytest.raises(ValueError):
        fit([[0, 0], [1, 1]], [[0, 0], [1, 1]])
    with pytest.raises(ValueError):
        fit([[0, 0], [1, 1], [np.nan, 2]], [[0, 0], [1, 1], [0, 1]])


def test_outside_distance_is_signed_in_noise_units():
    noise = [0.1, 0.2]
    assert gm.outside_distance([0.5, 0.5], noise) < -1
    assert gm.outside_distance([1.0, 0.5], noise) == pytest.approx(0)
    assert gm.outside_distance([1.1, 0.5], noise) == pytest.approx(1)
    assert gm.outside_distance([0.5, -0.4], noise, 0.5) == pytest.approx(1.5)


@pytest.mark.parametrize("k", [0.5, 1.0, 1.8])
def test_calibration_estimates_the_screen_size(k):
    """노트북보다 작거나 큰 화면에서도 보정점으로 크기를 알아낸다."""
    # k = 1은 학습 참가자의 평균 화면. 화면 위 가운데를 고정하고 k배로 키운다.
    c = MODEL.p["prior_mean"]
    screen_points = np.array([*TARGETS, (0.5, 0.0)])
    *points, top = np.linalg.solve(c[:, :2], (screen_points - c[:, 2]).T).T
    points = (np.array(points) - top) * k + top
    screen = fit(points, TARGETS)
    assert screen.scale == pytest.approx(k, rel=0.25)
    assert screen.to_screen(points) == pytest.approx(np.array(TARGETS), abs=0.08)
    assert screen.noise == pytest.approx(
        np.sqrt(MODEL.p["prior_noise"]) / screen.scale
    )
