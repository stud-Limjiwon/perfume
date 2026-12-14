"""시간 처리 방법 비교. 합성 시계열이며 사람의 실제 행동 자료가 아니다.

정답을 아는 가상 시험(읽기 고정, 짧은 곁눈질, 1초 넘는 이탈, 깜빡임, 프레임 누락, 가변 FPS)을
만들고, 같은 신호를 여러 필터에 넣어 사건 단위로 채점한다. 필터 파라미터는 조정용 시드에서
고르고 다른 시드에서 평가한다. 신호 잡음의 크기는 가정이므로 세 단계로 바꿔 본다.

    python -m training.evaluate_temporal
"""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

from config import neuro_settings as ns
from config.settings import PROJECT_ROOT
from src.attention_detection import (
    DepartureDetector,
    DepartureKind,
    FocusZone,
    PupilSample,
)
from src.gaze_model import GazeModel, outside_distance
from src.gaze_state import EventReconstructor, GazeState, SignalFilter, TemporalConfig

OUTPUT = PROJECT_ROOT / "docs/evaluation/gaze-engine-v1"
SESSION_MS = 120_000
TUNE_SEEDS, TEST_SEEDS = range(1000, 1020), range(2000, 2100)
BLINKS_PER_MIN = 17  # Bentivoglio et al. (1997)의 휴식 시 평균
ON, OFF, CLOSED = GazeState.ON, GazeState.OFF, GazeState.CLOSED


def simulate(seed, noise=1.0, fps=12):
    """(시각, 예상 오차 단위 거리 또는 None=눈 감김) 목록과 정답 이탈 구간."""
    rng = np.random.default_rng(seed)
    p = GazeModel.load().p
    sd, margin = np.sqrt(p["prior_noise"]), float(p["margin"])
    truth, plan, t = [], [], 0
    while t < SESSION_MS:
        kind = rng.choice(["read", "glance", "leave"], p=[0.6, 0.2, 0.2])
        if not plan or plan[-1][2] != "read":
            kind = "read"
        low, high = dict(read=(3000, 12000), glance=(200, 800), leave=(1500, 12000))[kind]  # fmt: skip
        end = min(t + int(rng.uniform(low, high)), SESSION_MS)
        plan.append((t, end, kind))
        if kind == "leave" and end - t > 1300:
            truth.append((t, end))
        t = end
    blinks, t = [], 0
    while (t := t + rng.exponential(60_000 / BLINKS_PER_MIN)) < SESSION_MS:
        blinks.append((t, t + rng.uniform(100, 300)))
    frames, now, piece, gaze_end = [], 0.0, 0, 0.0
    uv = bias = np.zeros(2)
    while now < SESSION_MS:
        while piece < len(plan) - 1 and now >= plan[piece][1]:
            piece, gaze_end = piece + 1, 0.0
        if now >= gaze_end:
            gaze_end = now + rng.uniform(200, 600)  # 새 고정점
            uv = rng.uniform(0.02, 0.98, 2)
            if plan[piece][2] != "read":
                side, sign = rng.integers(2), rng.choice([-1, 1])
                uv[side] = 0.5 + sign * (0.5 + rng.uniform(0.15, 0.7))
            bias = rng.normal(0, 0.4 * noise * sd)
        shut = any(a <= now < b for a, b in blinks)
        value = uv + bias + rng.normal(0, 0.4 * noise * sd)
        if rng.random() < 0.02:
            value = value + rng.normal(0, 4 * sd)  # 랜드마크가 한 프레임 튐
        distance = float(outside_distance(value, sd, margin))
        if rng.random() > 0.03:  # 3% 프레임 누락
            frames.append((int(now), None if shut else distance))
        now += 1000 / fps * rng.uniform(0.6, 1.4)
    return frames, truth


def exam_plan(rng, length_ms):
    """사진 재생용 시간표 (시작, 끝, 종류): 읽기 4~10초 사이에 이탈(2~8초) 또는 짧은 곁눈질(0.3~0.8초)."""
    plan, t = [], 0
    while t < length_ms:
        kind = "read" if not plan or plan[-1][2] != "read" else rng.choice(["leave", "glance"], p=[0.7, 0.3])  # fmt: skip
        low, high = dict(read=(4, 10), leave=(2, 8), glance=(0.3, 0.8))[kind]
        end = min(t + int(1000 * rng.uniform(low, high)), length_ms)
        plan.append((t, end, kind))
        t = end
    return plan


# --- 필터: 거리 → ON/OFF -----------------------------------------------------


class Threshold:
    def __init__(self):
        self.last = None

    def update(self, t, x):
        return OFF if self.smooth(t, x) > 0 else ON

    def smooth(self, t, x):
        return x


class Ema(Threshold):
    def __init__(self, tau_ms):
        super().__init__()
        self.tau, self.y = tau_ms, None

    def smooth(self, t, x):
        if self.y is not None:
            a = 1 - math.exp(-(t - self.last) / self.tau)
            x = self.y + a * (x - self.y)
        self.last, self.y = t, x
        return x


class Kalman(Threshold):
    """등속도 모델. q = 가속도 잡음, r = 측정 분산 (예상 오차 단위)."""

    def __init__(self, q, r):
        super().__init__()
        self.q, self.r, self.s, self.p = q, r, None, np.diag([10.0, 100.0])

    def smooth(self, t, x):
        if self.s is None:
            self.s = np.array([x, 0.0])
        else:
            d = (t - self.last) / 1000
            f = np.array([[1, d], [0, 1]])
            q = self.q * np.array([[d**4 / 4, d**3 / 2], [d**3 / 2, d**2]])
            self.s, self.p = f @ self.s, f @ self.p @ f.T + q
            gain = self.p[:, 0] / (self.p[0, 0] + self.r)
            self.s = self.s + gain * (x - self.s[0])
            self.p = self.p - np.outer(gain, self.p[0])
        self.last = t
        return self.s[0]


class OneEuro(Threshold):
    def __init__(self, cutoff, beta):
        super().__init__()
        self.cutoff, self.beta, self.y, self.dy = cutoff, beta, None, 0.0

    def smooth(self, t, x):
        if self.y is not None:
            d = max((t - self.last) / 1000, 1e-3)

            def alpha(c):
                return 1 / (1 + 1 / (2 * math.pi * c * d))

            self.dy += alpha(1.0) * ((x - self.y) / d - self.dy)
            x = self.y + alpha(self.cutoff + self.beta * abs(self.dy)) * (x - self.y)
        self.last, self.y = t, x
        return x


class TwoStateHmm:
    """거리의 정규 방출과 시간 간격을 반영한 전이율을 쓰는 전방 확률 (인과적)."""

    def __init__(self, dwell_ms, spread):
        self.dwell, self.spread, self.p, self.last = dwell_ms, spread, 0.05, None

    def update(self, t, x):
        if self.last is not None:
            switch = (1 - math.exp(-2 * (t - self.last) / self.dwell)) / 2
            self.p = self.p * (1 - switch) + (1 - self.p) * switch
        self.last = t
        logit = float(np.clip(2 * x / self.spread**2, -8, 8))  # 중심 ±1의 로그 우도비
        odds = self.p / (1 - self.p) * math.exp(logit)
        self.p = min(max(odds / (1 + odds), 1e-6), 1 - 1e-6)
        return OFF if self.p > 0.5 else ON


def median_filter(window, leave):
    return SignalFilter(TemporalConfig(median_ms=window, leave=leave))


CANDIDATES = {
    "필터 없음": (Threshold, [()]),
    "EMA": (Ema, [(60,), (120,), (250,), (400,)]),
    "Kalman": (Kalman, list(itertools.product((100, 1000, 10_000), (0.3, 1.0, 3.0)))),
    "One Euro": (OneEuro, list(itertools.product((0.5, 1.0, 2.0), (0.0, 0.05, 0.3)))),
    "2상태 HMM": (TwoStateHmm, list(itertools.product((500, 2000, 8000), (1, 2, 4)))),
    "중앙값": (median_filter, [(w, 0.0) for w in (150, 250, 400, 600)]),
    "중앙값 + hysteresis": (
        median_filter,
        list(itertools.product((150, 250, 400, 600), (-0.25, -0.5, -0.75))),
    ),
}


def reconstruct(frames, smoother, config=None):
    """필터 → 같은 사건 재구성기. 필터만 바꿔 비교한다."""
    events = EventReconstructor(config=config)
    for t, x in frames:
        events.update(t, CLOSED if x is None else smoother.update(t, x))
    events.finish()
    return [(e.start_ms, e.end_ms) for e in events.events]


def legacy_rule(frames, keep_blink):
    """기존 DepartureDetector. keep_blink=False는 고치기 전 웹 경로(눈 감으면 닫음)."""
    detector, lost = DepartureDetector(FocusZone(-99, 0, -1, 1)), None
    for t, x in frames:
        if x is None:
            lost = t if lost is None else lost
            if not keep_blink or t - lost > ns.BLINK_MAX_MS:
                detector.pause(t)
        else:
            lost = None
            detector.update(PupilSample(t, True, x, 0.0))
    detector.finish()
    return [
        (e.start_ms, e.end_ms) for e in detector.events if e.kind is DepartureKind.GAZE
    ]


def score(events, truth):
    """겹침이 있으면 같은 사건. 한 정답에 겹친 두 번째부터는 중복."""
    hits = [[e for e in events if e[0] < b and e[1] > a] for a, b in truth]
    matched = {e for h in hits for e in h}
    found = [(h, t) for h, t in zip(hits, truth) if h]
    return dict(
        truth=len(truth),
        detected=len(found),
        false=len([e for e in events if e not in matched]),
        duplicates=sum(len(h) - 1 for h, _ in found),
        start_error=[abs(h[0][0] - t[0]) for h, t in found],
        end_error=[abs(h[-1][1] - t[1]) for h, t in found],
        covered=sum(
            max(0, min(e[1], b) - max(e[0], a)) for (a, b), h in zip(truth, hits) for e in h
        ),
        duration=sum(b - a for a, b in truth),
    )  # fmt: skip


def combine(rows):
    total = {k: sum(r[k] for r in rows) for k in ("truth", "detected", "false", "duplicates", "covered", "duration")}  # fmt: skip
    reported = total["detected"] + total["false"] + total["duplicates"]
    precision = total["detected"] / max(reported, 1)
    recall = total["detected"] / total["truth"]
    return dict(
        events=total["truth"],
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / max(precision + recall, 1e-9),
        false_per_hour=total["false"] / (len(rows) * SESSION_MS / 3_600_000),
        duplicate_rate=total["duplicates"] / max(total["detected"], 1),
        time_recall=total["covered"] / total["duration"],
        start_error_ms=float(np.mean(sum((r["start_error"] for r in rows), []) or [0])),
        end_error_ms=float(np.mean(sum((r["end_error"] for r in rows), []) or [0])),
    )


def run(output=OUTPUT):
    tune = [simulate(s) for s in TUNE_SEEDS]
    tests = {n: [simulate(s, n) for s in TEST_SEEDS] for n in (0.5, 1.0, 1.5)}
    report, rows = dict(synthetic=True, session_ms=SESSION_MS, sessions=len(TEST_SEEDS), blinks_per_min=BLINKS_PER_MIN, chosen={}, results={}), []  # fmt: skip
    methods = {
        "기존 판정, 고치기 전 (깜빡임마다 닫힘)": lambda f: legacy_rule(f, False),
        "기존 판정, 깜빡임 수정": lambda f: legacy_rule(f, True),
    }
    for name, (make, grid) in CANDIDATES.items():
        best = max(
            grid,
            key=lambda a: combine(
                [score(reconstruct(f, make(*a)), t) for f, t in tune]
            )["f1"],
        )
        report["chosen"][name] = best
        methods[f"재구성기 + {name}"] = lambda f, m=make, a=best: reconstruct(f, m(*a))
    for name, method in methods.items():
        for noise, sessions in tests.items():
            result = combine([score(method(f), t) for f, t in sessions])
            report["results"].setdefault(name, {})[str(noise)] = result
            rows.append(dict(method=name, noise=noise, **result))
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    (output / "temporal_synthetic.json").write_text(text, encoding="utf-8")
    with (output / "temporal_synthetic.csv").open("w", encoding="utf-8-sig", newline="") as f:  # fmt: skip
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    r = run(parser.parse_args().output)
    print(r["chosen"])
    for name, by_noise in r["results"].items():
        for noise, v in by_noise.items():
            print(f"{noise} {name}: " + " ".join(f"{k}={x:.3g}" for k, x in v.items()))
