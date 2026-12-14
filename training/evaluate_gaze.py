"""시선 엔진의 학습과 참가자 독립 평가 (MPIIFaceGaze).

바깥쪽: 참가자 한 명을 빼는 LOSO. 안쪽: 남은 14명에서 다시 LOSO로 정규화 강도, 오차 분산
모델, 개인 보정 사전분포, 화면 허용 오차를 정한다. 평가 참가자는 어디에도 쓰지 않는다.

    python -m training.gaze_dataset          # 특징 추출 (한 번)
    python -m training.evaluate_gaze         # 평가 + 최종 가중치 저장

정지영상 평가다. 지속시간 기반 이탈 이벤트·깜빡임·부정행위 정확도는 평가하지 않는다.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path
import platform
import time

import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

from config.gaze_settings import CLEAR_OFF_DISTANCE, MAX_RESIDUAL_RATIO
from config.settings import FOCUS_ZONE_MARGIN, PROJECT_ROOT
from src import gaze_geometry as gg
from src import gaze_model as gm
from src.calibration import TARGETS
from src.gaze_state import EventReconstructor, GazeState, SignalFilter, TemporalConfig
from src.neuro_metrics import GazeMapper
from training.evaluate_temporal import exam_plan, score
from training.gaze_dataset import CACHE

OUTPUT = PROJECT_ROOT / "docs/evaluation/gaze-engine-v1"
FOLDS = CACHE.parent / "gaze_folds"
SEED = 42
ALPHAS = (1e-3, 1e-2, 1e-1, 1.0)
YAW_BINS = ((0, 5), (5, 10), (10, 15), (15, 90))  # 오차 계산 전에 분포만 보고 고정
VIRTUAL = 0.25  # 가상 시험 화면 = 실제 화면 가운데 [0.25, 0.75]²
BAND = 0.05  # 가상 화면 바로 바깥(실제 화면 비율)은 정답이 모호해 제외
MIN_DAY = 60  # 하루 표본이 이보다 적으면 5점 보정 + 평가로 나눌 수 없어 제외
TARGET_FPR = 0.05  # 프레임 단위 비교에서 모든 방법을 같은 오탐률로 맞춘다
# 실행 설정 후보: 허용 오차(0 = 화면 테두리) × 중앙값 창(ms) × 복귀 문턱
SETTINGS = list(itertools.product((0.0, 0.15, 0.3, 0.45), (400, 600, 900), (0.0, -0.25)))  # fmt: skip
SIMULATED_EXAM_MS = 180_000
DISTANCES_CM = ((0, 3), (3, 5), (5, 8), (8, 30))  # 화면 테두리에서 시선까지의 거리
BOOTSTRAPS = 10_000

LEGACY = "기존 홍채 비율 (눈꺼풀 기준)"
CORNER = "눈꼬리 축 홍채 위치"
ENGINE = "엔진: 양안 평균"
WEIGHTED = "양안 불확실성 가중"
METHODS = ("legacy_shipped", "legacy_tuned", "engine_adaptive_margin", "engine", "engine_shipped")
NO_MIRROR = "엔진에서 좌우 대칭 학습 제외"
NO_PATCH = "2차항 + 머리, 눈 영상 제외"


class Data:
    def __init__(self, path=CACHE):
        d = np.load(path)
        self.all_subject = d["subject"]
        valid = d["detected"] & np.isfinite(d["quality"]).all(axis=(1, 2))
        # 같은 사진으로 비교하려고 기존 특징이 계산되지 않는 사진도 모든 방법에서 뺀다.
        keep = valid & np.isfinite(d["legacy"]).all(axis=1)
        self.counts = dict(
            images=len(keep),
            face_detected=int(d["detected"].sum()),
            engine_features=int(valid.sum()),
            legacy_features=int((d["detected"] & np.isfinite(d["legacy"]).all(1)).sum()),
            compared=int(keep.sum()),
        )

        def get(key):
            return d[key][keep]

        self.subject, self.image, self.gaze = get("subject"), get("image"), get("gaze")
        self.eyes, self.patches = get("eyes"), get("patches")
        self.quality, self.legacy = get("quality"), get("legacy")
        size = get("frame_size").astype(float)
        points = get("points")[:, :, :2] * size[:, None]
        corners = points[:, [33, 133, 362, 263]].mean(axis=1)
        rotation = get("rotation")
        self.view = gm.normalize_view(rotation, get("translation"), corners, size)
        self.target = gg.vector_to_angles(
            np.einsum("nij,nj->ni", self.view.matrix, self.gaze)
        )
        sizes = json.loads(str(d["meta"]))["screen_sizes"]
        s = np.array([sizes[k] for k in self.subject])
        self.screen, self.screen_mm = get("screen") / s[:, :2], s[:, 2:]
        self.day = np.array([i.split("/")[2] for i in self.image])
        self.head_deg = np.degrees(gg.vector_to_angles(-rotation[:, :, 2]))
        self.subjects = list(np.unique(self.subject))

    def error(self, pred, index=slice(None)):
        return gg.angular_error_deg(
            gg.angles_to_vector(*pred[index].T),
            gg.angles_to_vector(*self.target[index].T),
        )

    def plane_point(self, pred):
        vector = np.einsum(
            "nji,nj->ni", self.view.matrix, gg.angles_to_vector(*np.nan_to_num(pred).T)
        )
        return gm.camera_plane_point(self.view.position, vector)


# --- 회귀 -------------------------------------------------------------------


class Ridge:
    """참가자마다 같은 가중치를 주는 ridge. 참가자별 그람 행렬을 더해 폴드를 빠르게 푼다."""

    def __init__(self, x, data, scale_dims, mirrored=None):
        """mirrored: 좌우를 뒤집은 반대쪽 눈의 (입력, 정답). 학습에만 쓰고 평가하지 않는다."""
        self.x = np.column_stack([x, np.ones(len(x))])
        self.y, self.k = data.target, scale_dims
        self.mask = {s: data.subject == s for s in data.subjects}
        self.gram = {
            s: (
                self.x[m].T @ self.x[m] / m.sum(),
                self.x[m].T @ self.y[m] / m.sum(),
            )
            for s, m in self.mask.items()
        }
        if mirrored is not None:
            x, y = np.column_stack([mirrored[0], np.ones(len(self.x))]), mirrored[1]
            for s, m in self.mask.items():
                a, b = self.gram[s]
                self.gram[s] = (
                    (a + x[m].T @ x[m] / m.sum()) / 2,
                    (b + x[m].T @ y[m] / m.sum()) / 2,
                )

    def solve(self, train, alphas=ALPHAS):
        """저차원 특징 표준화까지 학습 참가자의 1·2차 모멘트로만 계산한다."""
        a = sum(self.gram[s][0] for s in train) / len(train)
        b = sum(self.gram[s][1] for s in train) / len(train)
        d, low = len(a) - 1, np.arange(len(a) - 1) < self.k
        mean = np.where(low, a[-1, :d], 0.0)
        variance = np.maximum(np.diag(a)[:d] - a[-1, :d] ** 2, 1e-12)
        scale = np.where(low, np.sqrt(variance), 1.0)
        t = np.eye(d + 1)
        t[np.arange(d), np.arange(d)] = 1 / scale
        t[-1, :d] = -mean / scale
        a, b = t.T @ a @ t, t.T @ b
        size = (np.diag(a)[:d] - a[-1, :d] ** 2).mean() + 1e-9
        penalty = size * np.eye(d + 1)
        penalty[-1, -1] = 0
        weights = {k: t @ np.linalg.solve(a + k * penalty, b) for k in alphas}
        return weights, (mean, scale)

    def choose(self, predictions, people):
        score = {
            a: np.mean([((p - self.y)[self.mask[v]] ** 2).mean() for v in people])
            for a, p in predictions.items()
        }
        return min(score, key=score.get)


def nested(ridge, subjects):
    """바깥 예측과, 폴드마다 안쪽 예측(학습 참가자 14명의 out-of-fold)을 반환한다."""
    outer, inner, chosen, solved = np.full_like(ridge.y, np.nan), {}, {}, {}
    for s in subjects:
        train = [t for t in subjects if t != s]
        predictions = {a: np.full_like(ridge.y, np.nan) for a in ALPHAS}
        for v in train:
            pair = frozenset((s, v))
            if pair not in solved:
                solved[pair] = ridge.solve([t for t in train if t != v])[0]
            for a in ALPHAS:
                m = ridge.mask[v]
                predictions[a][m] = ridge.x[m] @ solved[pair][a]
        chosen[s] = ridge.choose(predictions, train)
        inner[s] = predictions[chosen[s]]
        m = ridge.mask[s]
        outer[m] = ridge.x[m] @ ridge.solve(train, (chosen[s],))[0][chosen[s]]
    return outer, inner, chosen


def eye_inputs(eyes, patches, head, low, patch):
    parts = []
    if low:
        parts.append(gm.low_features(eyes, head))
    if patch:
        parts.append(gm.PATCH_WEIGHT * gm.patch_features(patches))
    return np.column_stack(parts)


def eye_ridge(data, side, low=True, patch=True, mirror=True):
    """한쪽 눈의 회귀. 거울에 비친 오른쪽 눈은 왼쪽 눈이므로 학습 표본을 두 배로 쓴다."""
    x = eye_inputs(data.eyes[:, side], data.patches[:, side], data.view.head, low, patch)
    mirrored, flip = None, np.array([-1.0, 1.0])
    if mirror:
        eyes = data.eyes[:, 1 - side].copy()
        eyes[:, 0] *= -1
        patches = data.patches[:, 1 - side][:, :, ::-1]
        other = eye_inputs(eyes, patches, data.view.head * flip, low, patch)
        mirrored = other, data.target * flip
    return Ridge(x, data, 20 if low else 0, mirrored)


def centered_residual(pred, data, mask):
    """개인 편향을 뺀 잔차. 편향은 보정으로 없앨 수 있어 프레임 불확실성과 나눈다."""
    r = np.full_like(pred, np.nan)
    for s in np.unique(data.subject[mask]):
        m = mask & (data.subject == s)
        e = (pred - data.target)[m]
        r[m] = e - np.median(e, axis=0)
    return r


def fit_noise(z, residual, mask):
    """log s² = wᵀz + b (w ≥ 0). 제곱 잔차의 로그 회귀 뒤 평균 크기를 잔차 분산에 맞춘다."""
    mean, std = z[mask].mean(axis=0), z[mask].std(axis=0) + 1e-9
    x = np.clip((z - mean) / std, -3, 3)
    square = (residual[mask] ** 2).mean(axis=1)
    one = np.ones((mask.sum(), 1))
    design = np.column_stack([x[mask], one, -one])  # 절편만 부호가 자유롭다
    w = nnls(design.T @ design, design.T @ np.log(square + 1e-5))[0][:-2]
    bias = np.log(square.mean() / np.exp(x[mask] @ w).mean())
    return np.exp(x @ w + bias), (w, bias, mean, std)


def weighted(angles, variances):
    """비교용: 눈마다 예측한 오차 분산의 역수로 가중한 양안 융합."""
    w = 1 / np.stack(variances, axis=1)
    w /= w.sum(axis=1, keepdims=True)
    return np.einsum("ni,nij->nj", w, np.stack(angles, axis=1))


# --- 비교 모델 ----------------------------------------------------------------


def linear_inputs(data):
    """같은 ridge·같은 폴드에서 입력만 바꾼 비교 모델."""
    uv, head = data.eyes[:, :, :2].mean(axis=1), data.view.head
    return {
        "기준: 평균 시선": np.zeros((len(uv), 1)),
        "머리 자세만": head,
        LEGACY: data.legacy,
        CORNER: uv,
        "기존 홍채 비율 + 머리": np.column_stack([data.legacy, head]),
        "눈꼬리 축 + 머리": np.column_stack([uv, head]),
    }


def nonlinear_models(data, rng):
    """같은 저차원 입력의 비선형 모델. 학습 참가자마다 400장만 써서 시간을 제한한다."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    x = np.column_stack([data.eyes[:, 0, :3], data.eyes[:, 1, :3], data.view.head])
    boosting = HistGradientBoostingRegressor(max_depth=4, random_state=SEED)
    mlp = MLPRegressor(
        hidden_layer_sizes=(32,), alpha=1e-2, early_stopping=True, random_state=SEED
    )
    factories = {
        "SVR RBF (저차원)": lambda: make_pipeline(
            StandardScaler(), MultiOutputRegressor(SVR(C=0.3, epsilon=0.03))
        ),
        "부스팅 트리 (저차원)": lambda: MultiOutputRegressor(boosting),
        "MLP 32 (저차원)": lambda: make_pipeline(StandardScaler(), mlp),
    }
    picks = {
        s: rng.choice(np.flatnonzero(data.subject == s), 400, replace=False)
        for s in data.subjects
    }
    out = {}
    for name, make in factories.items():
        pred = np.empty_like(data.target)
        for s in data.subjects:
            train = np.concatenate([picks[t] for t in data.subjects if t != s])
            m = data.subject == s
            pred[m] = make().fit(x[train], data.target[train]).predict(x[m])
        out[name] = pred
    return out


# --- 통계 (참가자가 독립 단위) --------------------------------------------------


def bootstrap_ci(values, rng):
    values = np.asarray(values)
    index = rng.integers(0, len(values), (BOOTSTRAPS, len(values)))
    return [float(v) for v in np.percentile(values[index].mean(axis=1), (2.5, 97.5))]


def paired(a, b, rng):
    """참가자 단위 대응 비교 (a − b; 양수면 b가 더 작다)."""
    d = np.asarray(a) - np.asarray(b)
    return dict(
        mean_difference=float(d.mean()),
        ci95=bootstrap_ci(d, rng),
        relative=float(d.mean() / np.mean(a)),
        cohen_dz=float(d.mean() / d.std(ddof=1)),
        b_smaller_subjects=int((d > 0).sum()),
        subjects=len(d),
        wilcoxon_p=float(wilcoxon(d).pvalue),
    )


def holm(comparisons):
    running = 0.0
    order = sorted(comparisons, key=lambda k: comparisons[k]["wilcoxon_p"])
    for i, k in enumerate(order):
        running = max(running, (len(order) - i) * comparisons[k]["wilcoxon_p"])
        comparisons[k]["holm_p"] = min(running, 1.0)
    return comparisons


# --- 개인 보정과 화면 안/밖 (같은 날짜 안에서 보정 5장 → 나머지 평가) ------------------


def day_groups(data, subjects, minimum=MIN_DAY):
    for s in subjects:
        for day in np.unique(data.day[data.subject == s]):
            index = np.flatnonzero((data.subject == s) & (data.day == day))
            if len(index) >= minimum:
                yield s, day, index


def calibration_indices(uv, index):
    """기존 5점 목표에 가장 가까운 서로 다른 사진 5장."""
    chosen = []
    for target in TARGETS:
        order = np.argsort(np.linalg.norm(uv[index] - target, axis=1))
        chosen.append(next(index[i] for i in order if index[i] not in chosen))
    return np.array(chosen)


def affine_prior(data, points, uv, subjects):
    """학습 참가자의 날짜별 아핀 계수 평균·공분산과 잔차 분산."""
    by_subject, residuals = {}, []
    for s, _, index in day_groups(data, subjects, 30):
        index = index[np.isfinite(points[index]).all(axis=1)]
        x = np.column_stack([points[index], np.ones(len(index))])
        c = np.linalg.solve(x.T @ x + 1e-3 * np.eye(3), x.T @ uv[index])
        by_subject.setdefault(s, []).append(c)
        residuals.append(((x @ c - uv[index]) ** 2).mean(axis=0))
    weights = np.concatenate([[1 / len(v)] * len(v) for v in by_subject.values()])
    c = np.concatenate([np.stack(v) for v in by_subject.values()])
    mean = np.average(c, axis=0, weights=weights).T
    cov = np.stack([np.cov(c[:, :, a].T, aweights=weights) for a in (0, 1)])
    return mean, cov + 1e-9 * np.eye(3), np.mean(residuals, axis=0)


def legacy_outside(legacy, calibration, index):
    """기존 집중 구역 규칙의 부호 있는 거리. FOCUS_ZONE_MARGIN=0.10에서 0."""
    low, high = legacy[calibration].min(axis=0), legacy[calibration].max(axis=0)
    span = np.maximum(high - low, 1e-6)
    x = legacy[index]
    return (np.maximum(low - x, x - high) / span).max(axis=1) - FOCUS_ZONE_MARGIN


def virtual_protocol(data, points, sigma, prior, subjects):
    """날짜마다 가상 화면 5점으로 보정하고 나머지 사진의 거리 점수 재료를 낸다."""
    width = 1 - 2 * VIRTUAL
    uv, rows = (data.screen - VIRTUAL) / width, []
    for number, (s, _, index) in enumerate(day_groups(data, subjects)):
        calibration = calibration_indices(uv, index)
        rest = np.setdiff1d(index, calibration)
        excess = np.maximum(-uv[rest], uv[rest] - 1).max(axis=1) * width
        rest = rest[(excess <= 0) | (excess > BAND)]
        ok = calibration[np.isfinite(points[calibration]).all(axis=1)]
        screen = gm.fit_screen_map(points[ok], uv[ok], *prior)
        rows.append(
            dict(
                subject=np.full(len(rest), s),
                day=np.full(len(rest), number),
                cm=outside_cm(uv[rest] * width + VIRTUAL, data.screen_mm[rest]),
                noise=np.tile(screen.noise, (len(rest), 1)),
                scale=np.full(len(rest), screen.scale),
                off=(np.maximum(-uv[rest], uv[rest] - 1) > 0).any(axis=1),
                legacy=legacy_outside(data.legacy, calibration, rest),
                uv=screen.to_screen(points[rest]),
                sigma=sigma[rest],
            )
        )
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]} | {
        "days": len(rows)
    }


def outside_cm(screen, size_mm):
    """가상 화면 사각형에서 시선까지의 거리 (cm, 안쪽이면 0)."""
    excess = np.maximum(np.maximum(VIRTUAL - screen, screen - 1 + VIRTUAL), 0)
    return np.hypot(*(excess * size_mm / 10).T)


def engine_score(rows, sigma_limit, center=None):
    """예상 오차 표준편차 단위의 부호 있는 거리. 불확실성이 한계를 넘으면 보류(NaN).

    center: 주면 불확실성에 비례해 허용 오차를 0.5~2배로 조절한다 (비교안).
    """
    factor = np.clip(rows["sigma"] / center, 0.5, 2.0)[:, None] if center else 1.0
    value = gm.outside_distance(rows["uv"], rows["noise"] * factor)
    value = np.where(np.isfinite(value), value, 99.0)  # 평면과 만나지 않음 = 바깥
    return np.where(rows["sigma"] > sigma_limit, np.nan, value)


def event_trial(rows, settings, rng):
    """날짜마다 사진을 이어 붙인 짧은 시험을 실행 코드의 시간 처리로 판정한다.

    반환: 참가자 → 설정 → 사건 수. 시선 정답은 실제이고 시간 순서는 합성이다.
    """
    raw = engine_score(rows, np.inf)
    held, table = rows["sigma"] > rows["sigma_limit"], {}
    for number in np.unique(rows["day"]):
        m = rows["day"] == number
        inside, outside = np.flatnonzero(m & ~rows["off"]), np.flatnonzero(m & rows["off"])  # fmt: skip
        if min(len(inside), len(outside)) < 10:
            continue
        frames, truth = [], []
        for a, b, kind in exam_plan(rng, SIMULATED_EXAM_MS):
            if kind == "leave" and b - a > 1300:
                truth.append((a, b))
            t, until = a, a
            while t < b:
                if t >= until:
                    index = rng.choice(inside if kind == "read" else outside)
                    until = t + rng.uniform(250, 600)
                frames.append((t, index))
                t += 100
        subject = str(rows["subject"][m][0])
        for setting in settings:
            margin, window, leave = setting
            config = TemporalConfig(median_ms=window, leave=leave)
            smooth, events = SignalFilter(config), EventReconstructor(config=config)
            for t, i in frames:
                x = raw[i] - margin
                if held[i] and x < CLEAR_OFF_DISTANCE:
                    events.update(t, GazeState.UNCERTAIN)
                else:
                    events.update(t, smooth.update(t, x))
            events.finish()
            result = score([(e.start_ms, e.end_ms) for e in events.events], truth)
            table.setdefault(subject, {}).setdefault(setting, []).append(result)
    return table


def event_f1(results):
    detected, false, duplicates, truth = (sum(r[k] for r in results) for k in ("detected", "false", "duplicates", "truth"))  # fmt: skip
    return 2 * detected / (truth + detected + false + duplicates)


def choose_setting(rows, rng):
    """학습 참가자의 평균 이벤트 F1이 가장 큰 실행 설정."""
    table = event_trial(rows, SETTINGS, rng)
    curve = {k: float(np.mean([event_f1(t[k]) for t in table.values()])) for k in SETTINGS}  # fmt: skip
    return max(curve, key=curve.get), curve


def by_distance(subject, cm, scores):
    """화면 밖으로 벗어난 거리별 프레임 검출률 (참가자 평균)."""
    out = []
    for low, high in DISTANCES_CM:
        m = (cm > low) & (cm <= high)
        rates = [
            (scores[m & (subject == s)] > 0).mean()
            for s in np.unique(subject)
            if (m & (subject == s)).sum() >= 20
        ]
        out.append(
            dict(cm=[low, high], images=int(m.sum()), participants=len(rates), detected=float(np.mean(rates)))  # fmt: skip
        )
    return out


def operating_point(subject, off, scores):
    """참가자별 오탐률·미탐률·균형 정확도와 AUC. 점수 > 0이면 화면 밖."""
    table = {}
    for s in np.unique(subject):
        m = subject == s
        on, out = (m & np.isfinite(scores) & f for f in (~off, off))
        valid = on | out
        fpr, fnr = (scores[on] > 0).mean(), (scores[out] <= 0).mean()
        table[str(s)] = dict(
            n_on=int(on.sum()),
            n_off=int(out.sum()),
            coverage=float(valid.sum() / m.sum()),
            fpr=float(fpr),
            fnr=float(fnr),
            balanced_accuracy=float(1 - (fpr + fnr) / 2),
            auc=float(roc_auc_score(off[valid], scores[valid])),
        )
    return table


def threshold_for(rows, scores):
    return float(np.nanquantile(scores[~rows["off"]], 1 - TARGET_FPR))


def subject_average(subjects, rows):
    """(참가자, 표본 수, 값) 목록 → 참가자별 표본 가중 평균."""
    out = []
    for s in subjects:
        part = [r for r in rows if r[0] == s]
        if part:
            out.append(np.average([r[2] for r in part], weights=[r[1] for r in part]))
    return np.array(out)


def screen_errors(data, fused, point, prior, s, store):
    """보정 5장으로 만든 화면 좌표의 오차(mm)와 각도 편향 보정."""
    for _, _, index in day_groups(data, [s]):
        c = calibration_indices(data.screen, index)
        rest = np.setdiff1d(index, c)
        design = np.column_stack([point, np.ones(len(point))])
        legacy = GazeMapper().fit(data.legacy[c], data.screen[c])
        ok = c[np.isfinite(point[c]).all(axis=1)]
        ols = np.linalg.lstsq(design[ok], data.screen[ok], rcond=None)[0]
        screen = gm.fit_screen_map(point[ok], data.screen[ok], *prior)
        for key, p in (
            ("legacy_decoder", legacy.predict(data.legacy[rest])),
            ("ols", design[rest] @ ols),
            ("map", screen.to_screen(point[rest])),
        ):
            e = np.linalg.norm((p - data.screen[rest]) * data.screen_mm[rest], axis=1)
            # 시선이 카메라 평면과 만나지 않는 사진은 위치가 없어 빼고 따로 센다.
            store[key].append((s, len(rest), np.nanmean(e)))
            store.setdefault("no_position", []).append(int(np.isnan(e).sum()))
        spread = MAX_RESIDUAL_RATIO * data.screen[ok].std(axis=0)
        store.setdefault("rejected", []).append(bool((screen.residual > spread).any()))
        bias = np.mean((fused - data.target)[c], axis=0)
        store["angle_before"].append((s, len(rest), data.error(fused, rest).mean()))
        store["angle_after"].append(
            (s, len(rest), data.error(fused - bias, rest).mean())
        )


def eyelid_analysis(data):
    """화면을 보는 사진에서 기존 EAR 0.75 규칙이 눈 감음으로 보는 비율."""
    ratio, pitch = [], []
    opening = data.eyes[:, :, 2].mean(axis=1)
    for _, _, index in day_groups(data, data.subjects):
        c = calibration_indices(data.screen, index)
        rest = np.setdiff1d(index, c)
        ratio.append(opening[rest] / np.median(opening[c]))
        pitch.append(np.degrees(data.target[rest, 1] - np.median(data.target[c, 1])))
    ratio, pitch = np.concatenate(ratio), np.concatenate(pitch)
    rows = []
    for a, b in ((-90, -10), (-10, -5), (-5, 0), (0, 5), (5, 90)):
        r = ratio[(pitch >= a) & (pitch < b)]
        rows.append(
            dict(
                relative_pitch_deg=[a, b],
                n=len(r),
                median_ratio=float(np.median(r)),
                below_075=float((r < 0.75).mean()),
                below_050=float((r < 0.5).mean()),
            )
        )
    return dict(
        slope_per_degree=float(np.polyfit(pitch, ratio, 1)[0]), by_relative_pitch=rows
    )


# --- 실행 -------------------------------------------------------------------


def run(output=OUTPUT, model_path=gm.MODEL_PATH):
    rng, data, started = np.random.default_rng(SEED), Data(), time.time()
    subjects, n = data.subjects, len(data.subject)

    def log(text):
        print(f"{time.time() - started:5.0f}s {text}", flush=True)

    # 1) 눈별 회귀 → 오차 분산 → 융합
    ridges = [eye_ridge(data, i) for i in (0, 1)]
    side_outer, side_inner, chosen = zip(*(nested(r, subjects) for r in ridges))
    noise = [
        gm.noise_features(data.eyes[:, i], data.quality[:, i], data.view.head)
        for i in (0, 1)
    ]
    fused, by_variance = np.mean(side_outer, axis=0), np.empty((n, 2))
    sigma, inner_sigma = np.empty(n), {}
    inner_fused = {s: np.mean([p[s] for p in side_inner], axis=0) for s in subjects}
    for s in subjects:
        train = data.subject != s
        variance = [
            fit_noise(noise[i], centered_residual(side_inner[i][s], data, train), train)[0]  # fmt: skip
            for i in (0, 1)
        ]
        inner_sigma[s] = np.sqrt(np.mean(variance, axis=0))
        sigma[~train] = inner_sigma[s][~train]
        by_variance[~train] = weighted(
            [o[~train] for o in side_outer], [v[~train] for v in variance]
        )
    log("눈별 회귀와 융합")

    # 2) 비교 모델
    predictions = {
        k: nested(Ridge(x, data, x.shape[1]), subjects)[0]
        for k, x in linear_inputs(data).items()
    }
    for name, args in (
        (NO_PATCH, dict(patch=False)),
        ("눈 영상만 (머리 제외)", dict(low=False)),
        (NO_MIRROR, dict(mirror=False)),
    ):
        predictions[name] = np.mean(
            [nested(eye_ridge(data, i, **args), subjects)[0] for i in (0, 1)], axis=0
        )
    predictions.update(nonlinear_models(data, rng))
    predictions["엔진: 영상 왼쪽 눈만"] = side_outer[0]
    predictions["엔진: 영상 오른쪽 눈만"] = side_outer[1]
    predictions[WEIGHTED] = by_variance
    predictions[ENGINE] = fused
    log("비교 모델")

    errors = {k: data.error(p) for k, p in predictions.items()}
    masks = {s: data.subject == s for s in subjects}
    by_subject = {
        k: np.array([e[m].mean() for m in masks.values()]) for k, e in errors.items()
    }
    angular = {}
    for k, v in by_subject.items():
        axis = np.degrees(np.abs(predictions[k] - data.target))
        angular[k] = dict(
            mean=float(v.mean()),
            ci95=bootstrap_ci(v, rng),
            median=float(np.mean([np.median(errors[k][m]) for m in masks.values()])),
            yaw_mae=float(np.mean([axis[m, 0].mean() for m in masks.values()])),
            pitch_mae=float(np.mean([axis[m, 1].mean() for m in masks.values()])),
        )
    comparisons = {
        "기존 특징 → 눈꼬리 축": (LEGACY, CORNER),
        "눈꼬리 축 → 머리 추가": (CORNER, "눈꼬리 축 + 머리"),
        "눈 영상 추가": (NO_PATCH, ENGINE),
        "좌우 대칭 학습 추가": (NO_MIRROR, ENGINE),
        "한쪽 눈(나은 쪽) → 양안 평균": ("엔진: 영상 오른쪽 눈만", ENGINE),
        "양안 평균 → 불확실성 가중": (ENGINE, WEIGHTED),
        "기존 특징 → 엔진": (LEGACY, ENGINE),
    }
    report = dict(
        dataset="MPIIFaceGaze, DaRUS V1, doi:10.18419/DARUS-3240, CC BY-NC-SA 4.0",
        counts=data.counts,
        seed=SEED,
        protocol="nested leave-one-subject-out, subject-balanced ridge",
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            processor=platform.processor(),
        ),
        angular_error_deg=angular,
        comparisons=holm(
            {
                k: paired(by_subject[a], by_subject[b], rng)
                for k, (a, b) in comparisons.items()
            }
        ),
        chosen_alpha=chosen,
        by_head_yaw=head_bins(data, errors, rng),
        uncertainty=uncertainty_analysis(data, fused, sigma),
    )
    log("각도 오차")

    # 3) 개인 보정과 가상 화면
    point, settings, curves = data.plane_point(fused), [], []
    keys = ("legacy_decoder", "ols", "map", "angle_before", "angle_after")
    store, folds = {k: [] for k in keys}, []
    for s in subjects:
        others = [t for t in subjects if t != s]
        inner_point = data.plane_point(inner_fused[s])
        prior = affine_prior(data, inner_point, data.screen, others)
        screen_errors(data, fused, point, prior, s, store)
        tune = virtual_protocol(data, inner_point, inner_sigma[s], prior, others)
        test = virtual_protocol(data, point, sigma, prior, [s])
        known = inner_sigma[s][data.subject != s]
        sigma_limit, center = np.quantile(known, 0.975), np.median(known)
        tune["sigma_limit"] = test["sigma_limit"] = sigma_limit
        setting, curve = choose_setting(tune, np.random.default_rng(SEED))
        settings.append(setting)
        curves.append(curve)
        fold = dict(subject=test["subject"], off=test["off"], cm=test["cm"], scale=test["scale"], days=test["days"])  # fmt: skip
        fold["legacy_shipped"] = test["legacy"]
        fold["legacy_tuned"] = test["legacy"] - threshold_for(tune, tune["legacy"])
        for name, args in (
            ("engine_adaptive_margin", (sigma_limit, center)),
            ("engine", (sigma_limit,)),
        ):
            limit = threshold_for(tune, engine_score(tune, *args))
            fold[name] = engine_score(test, *args) - limit
        fold["engine_shipped"] = engine_score(test, sigma_limit) - setting[0]
        folds.append(fold)
    report["calibration"] = calibration_summary(subjects, store, rng)
    report["virtual_screen"] = virtual_summary(folds, settings, curves, rng)
    report["eyelid"] = eyelid_analysis(data)
    log("개인 보정과 가상 화면")

    # 참가자를 뺀 실행용 모델. training/replay_exam.py가 실제 서비스 경로를 평가할 때 쓴다.
    FOLDS.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(subjects):
        fold = pack_model(
            data,
            ridges,
            [c[s] for c in chosen],
            [t for t in subjects if t != s],
            noise,
            [p[s] for p in side_inner],
            inner_fused[s],
            inner_sigma[s],
            settings[i],
        )
        np.savez_compressed(FOLDS / f"{s}.npz", **fold)
    alphas = list(choose_alphas(data, ridges))
    best = max(SETTINGS, key=lambda k: np.mean([c[k] for c in curves]))
    report["final_setting"] = best
    final = (data, ridges, alphas, subjects, noise, side_outer, fused, sigma)
    np.savez_compressed(model_path, **pack_model(*final, best))
    report["final_alpha"] = alphas
    report["seconds"] = round(time.time() - started, 1)
    write(Path(output), report, data, by_subject)
    return report


def head_bins(data, errors, rng):
    """직접 측정한 머리 각도로 나눈다. 데이터셋의 추정 자세 라벨은 쓰지 않는다."""
    yaw, rows = np.abs(data.head_deg[:, 0]), []
    for low, high in YAW_BINS:
        m = (yaw >= low) & (yaw < high)
        people = [s for s in data.subjects if (m & (data.subject == s)).sum() >= 20]
        row = dict(bin=[low, high], images=int(m.sum()), participants=len(people))
        for label, key in (("legacy", LEGACY), ("corner", CORNER), ("engine", ENGINE)):
            v = [errors[key][m & (data.subject == s)].mean() for s in people]
            row[label], row[label + "_ci95"] = float(np.mean(v)), bootstrap_ci(v, rng)
        rows.append(row)
    return rows


def uncertainty_analysis(data, fused, sigma):
    """예측한 불확실성이 실제 오차(개인 편향 제거)를 가려내는지 참가자 안에서 본다."""
    residual = centered_residual(fused, data, np.ones(len(sigma), bool))
    error = np.degrees(np.linalg.norm(residual, axis=1))
    rank, rho = np.empty(len(sigma)), []
    for s in data.subjects:
        m = data.subject == s
        rank[m] = np.argsort(np.argsort(sigma[m])) / m.sum()
        rho.append(float(spearmanr(sigma[m], error[m]).statistic))
    tenth = np.minimum((rank * 10).astype(int), 9)
    return dict(
        spearman_mean=float(np.mean(rho)),
        spearman_by_subject=rho,
        deciles=[
            dict(
                decile=i + 1,
                sigma_deg=float(np.degrees(sigma[tenth == i]).mean()),
                error_deg=float(error[tenth == i].mean()),
            )
            for i in range(10)
        ],
        risk_coverage=[
            dict(coverage=c, error_deg=float(error[rank < c].mean()))
            for c in (1.0, 0.95, 0.9, 0.8, 0.7, 0.5)
        ],
    )


def calibration_summary(subjects, store, rng):
    rejected = float(np.mean(store.pop("rejected")))
    no_position = sum(store.pop("no_position"))
    v = {k: subject_average(subjects, rows) for k, rows in store.items()}
    return dict(
        no_position_predictions=no_position,
        days_asked_to_recalibrate=rejected,
        days=len(store["map"]),
        participants=len(v["map"]),
        angle_deg=dict(
            before=float(v["angle_before"].mean()),
            after_bias=float(v["angle_after"].mean()),
            comparison=paired(v["angle_before"], v["angle_after"], rng),
        ),
        screen_error_mm={
            k: dict(mean=float(v[k].mean()), ci95=bootstrap_ci(v[k], rng))
            for k in ("legacy_decoder", "ols", "map")
        },
        comparisons={
            "legacy_decoder_vs_map": paired(v["legacy_decoder"], v["map"], rng),
            "ols_vs_map": paired(v["ols"], v["map"], rng),
        },
    )


def virtual_summary(folds, settings, curves, rng):
    subject, off = (np.concatenate([f[k] for f in folds]) for k in ("subject", "off"))
    methods = {}
    for name in METHODS:
        table = operating_point(subject, off, np.concatenate([f[name] for f in folds]))
        rows = list(table.values())
        metrics = ("fpr", "fnr", "balanced_accuracy", "auc", "coverage")
        methods[name] = {k: float(np.mean([r[k] for r in rows])) for k in metrics}
        for k in ("balanced_accuracy", "auc"):
            methods[name][k + "_ci95"] = bootstrap_ci([r[k] for r in rows], rng)
        methods[name]["by_subject"] = table
    tables = {k: list(m["by_subject"].values()) for k, m in methods.items()}
    return dict(
        rectangle=[VIRTUAL, 1 - VIRTUAL],
        excluded_band=BAND,
        days=sum(f["days"] for f in folds),
        images=len(off),
        images_off=int(off.sum()),
        methods=methods,
        engine_minus_legacy={
            f"{m} vs {k}": paired(
                [r[m] for r in tables["engine"]], [r[m] for r in tables[k]], rng
            )
            for k in ("legacy_shipped", "legacy_tuned", "engine_adaptive_margin")
            for m in ("balanced_accuracy", "auc")
        },
        screen_scale=dict(
            true=1 - 2 * VIRTUAL,
            median=float(np.median(np.concatenate([f["scale"] for f in folds]))),
        ),
        by_distance={
            k: by_distance(
                subject,
                np.concatenate([f["cm"] for f in folds]),
                np.concatenate([f[k] for f in folds]),
            )
            for k in METHODS
        },
        chosen_settings=settings,
        setting_f1=[
            dict(margin=k[0], median_ms=k[1], leave=k[2], f1=float(np.mean([c[k] for c in curves])))  # fmt: skip
            for k in SETTINGS
        ],
    )


def choose_alphas(data, ridges):
    """전체 참가자로 배포 모델을 맞출 때의 정규화 강도 (LOSO)."""
    for ridge in ridges:
        predictions = {a: np.empty_like(ridge.y) for a in ALPHAS}
        for s in data.subjects:
            solved = ridge.solve([t for t in data.subjects if t != s])[0]
            for a in ALPHAS:
                predictions[a][ridge.mask[s]] = ridge.x[ridge.mask[s]] @ solved[a]
        yield ridge.choose(predictions, data.subjects)


def pack_model(data, ridges, alphas, train, noise, sides, fused, sigma, setting):
    """실행용 가중치. sides·fused·sigma는 train 참가자의 out-of-fold 예측이다."""
    mask, columns = np.isin(data.subject, train), {}

    def add(**values):
        for k, v in values.items():
            columns.setdefault(k, []).append(v)

    for side, (ridge, alpha) in enumerate(zip(ridges, alphas)):
        solved, (mean, scale) = ridge.solve(train, (alpha,))
        w = solved[alpha]
        residual = centered_residual(sides[side], data, mask)
        _, (nw, nb, nm, ns) = fit_noise(noise[side], residual, mask)
        add(
            weights=w[:-1] * scale[:, None],
            bias=w[-1] + mean @ w[:-1],
            low_mean=mean[:20],
            low_std=scale[:20],
            noise_weights=nw,
            noise_bias=nb,
            noise_mean=nm,
            noise_std=ns,
        )
    mean, cov, residual = affine_prior(
        data, data.plane_point(fused), data.screen, train
    )
    quality = [np.c_[data.eyes[mask, i, 3], data.quality[mask, i, 1:3]] for i in (0, 1)]
    return {k: np.array(v) for k, v in columns.items()} | dict(
        prior_mean=mean,
        prior_cov=cov,
        prior_noise=residual,
        sigma_limit=np.quantile(sigma[mask], 0.975),
        input_range=input_range(data, mask),
        quality_min=np.quantile(np.concatenate(quality), 0.001, axis=0),
        margin=setting[0],  # 예상 오차 표준편차의 배수
        median_ms=setting[1],
        leave=setting[2],
        version="gaze-v1",
        license="Derived from MPIIFaceGaze, CC BY-NC-SA 4.0",
    )


def input_range(data, mask):
    """한쪽 눈 [u, v, opening]과 머리 [yaw, pitch]의 0.1~99.9% 범위 (좌우 대칭)."""
    x = np.concatenate(
        [np.c_[data.eyes[mask, i, :3], data.view.head[mask]] for i in (0, 1)]
    )
    x = np.concatenate([x, x * [-1, 1, 1, -1, 1]])
    return np.quantile(x, (0.001, 0.999), axis=0)


def write(output, report, data, by_subject):
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    (output / "summary.json").write_text(text, encoding="utf-8")
    with (output / "by_subject.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["participant", "usable_images", "all_images", *by_subject])
        for i, s in enumerate(data.subjects):
            counts = [int((x == s).sum()) for x in (data.subject, data.all_subject)]
            w.writerow([s, *counts, *(f"{v[i]:.4f}" for v in by_subject.values())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--model", type=Path, default=gm.MODEL_PATH)
    a = parser.parse_args()
    run(a.output, a.model)
