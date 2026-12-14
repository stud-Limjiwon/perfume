"""실제 얼굴 사진을 실제 서비스 경로(JPEG → MediaPipe → WebRuntime → 서명 기록)에 재생한다.

참가자마다 사진이 가장 많은 날을 고르고, 실제 화면의 가운데 절반을 "가상 시험 화면"으로
둔다. 가상 화면 5점으로 보정한 뒤 화면 안/밖을 본 사진을 정해진 시간표대로 이어 붙여 시험
하나를 만든다. 시선 정답은 실제이고 시간 순서는 합성이다. 새 엔진은 그 참가자를 뺀 14명으로
학습한 가중치를 쓴다. 깜빡임·연속 동작이 없으므로 실제 응시 행동의 정확도는 아니다.

    python -m training.replay_exam
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
import zipfile

import cv2
import numpy as np

from config.settings import PROJECT_ROOT
from src.gaze_model import GazeModel
from src.landmarks import FaceLandmarkDetector
from src.web_runtime import WebRuntime
from src.web_store import WebStore
from training.evaluate_gaze import (
    BAND,
    FOLDS,
    SEED,
    VIRTUAL,
    Data,
    bootstrap_ci,
    paired,
)
from training.evaluate_temporal import exam_plan, score
from training.gaze_dataset import ARCHIVE, resize_like_service

OUTPUT = PROJECT_ROOT / "docs/evaluation/gaze-engine-v1"
STEP_MS = 80  # 브라우저의 프레임 타이머
EXAM_MS = 180_000
CALIBRATION_IMAGES = 4  # 보정점마다 가장 가까운 사진


class Replay:
    def __init__(self, data, archive, folder, mode="enhanced"):
        self.data, self.archive, self.mode = data, archive, mode
        self.store = WebStore(folder, b"r" * 32)
        self.uv = (data.screen - VIRTUAL) / (1 - 2 * VIRTUAL)
        self.jpeg = {}

    def encoded(self, index):
        if index not in self.jpeg:
            raw = self.archive.read(self._path(index))
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            ok, data = cv2.imencode(
                ".jpg", resize_like_service(frame), [cv2.IMWRITE_JPEG_QUALITY, 65]
            )
            assert ok
            self.jpeg[index] = data.tobytes()
        return self.jpeg[index]

    def _path(self, index):
        name = str(self.data.image[index])
        return next(p for p in (name, f"Data/{name}") if p in self.archive.NameToInfo)

    def run(self, subject, rng):
        data, uv = self.data, self.uv
        days, counts = np.unique(data.day[data.subject == subject], return_counts=True)
        day = days[counts.argmax()]
        pool = np.flatnonzero((data.subject == subject) & (data.day == day))
        excess = np.maximum(-uv[pool], uv[pool] - 1).max(axis=1)
        now, frames, used = [0], [0], set()
        self.jpeg.clear()
        exam, _ = self.store.create_exam(subject, 14400, "123456", "replay-test")
        attempt, _ = self.store.join(exam["number"], "123456", subject)
        runtime = WebRuntime(
            self.store,
            attempt,
            FaceLandmarkDetector,
            clock=lambda: now[0] * 1_000_000,
            gaze_engine=self.mode,
        )
        if runtime.gaze_model:
            runtime._use_gaze_model(GazeModel.load(FOLDS / f"{subject}.npz"))

        def show(index):
            now[0] += STEP_MS
            frames[0] += 1
            return runtime.process(self.encoded(index))

        state, attempts = runtime.status(), 0
        while state["phase"] == "calibrating" and frames[0] < 600:
            target = state["calibration"]["target"]
            near = pool[np.argsort(np.linalg.norm(uv[pool] - target, axis=1))]
            near = near[:CALIBRATION_IMAGES]
            used.update(near.tolist())
            state = show(near[frames[0] // 4 % len(near)])
            attempts += "calibration_error" in state
        if state["phase"] != "ready":
            runtime.close()
            return dict(subject=subject, calibrated=False, calibration_errors=attempts)
        runtime.start()
        free = np.array([i not in used for i in pool])
        inside = pool[free & (excess <= 0)]
        outside = pool[free & (excess * (1 - 2 * VIRTUAL) > BAND)]
        start, plan, truth = now[0], exam_plan(rng, EXAM_MS), []
        for a, b, kind in plan:
            source, until, index = inside if kind == "read" else outside, 0, None
            if kind == "leave" and b - a > 1300:
                truth.append((a, b))
            while now[0] - start < b:
                if now[0] >= until:  # 새 고정점
                    index, until = rng.choice(source), now[0] + rng.uniform(250, 600)
                show(index)
        runtime.finish()
        detail = self.store.detail(attempt["id"])
        assert detail["integrity"]["valid"] and detail["integrity"]["complete"]
        summary = detail["footer"]["summary"]
        payloads = [e["payload"] for e in detail["events"]]

        def events(kind):
            return [(p["start_ms"], p["end_ms"]) for p in payloads if p["kind"] == kind]

        engine = summary["auxiliary"]["gaze_engine"]
        return dict(
            subject=subject,
            calibrated=True,
            calibration_errors=attempts,
            photos=dict(pool=len(pool), inside=len(inside), outside=len(outside)),
            coverage=engine["coverage"],
            legacy=_metrics(events("compare_gaze"), truth),
            enhanced=_metrics(events("gaze"), truth),
        )


def _metrics(events, truth):
    s = score(events, truth)
    reported = s["detected"] + s["false"] + s["duplicates"]
    precision = s["detected"] / reported if reported else 0.0
    recall = s["detected"] / s["truth"]
    total = precision + recall
    off = np.zeros(EXAM_MS // 100, bool)
    flagged = off.copy()
    for target, rows in ((off, truth), (flagged, events)):
        for a, b in rows:
            target[a // 100 : b // 100] = True
    fpr, fnr = float(flagged[~off].mean()), float((~flagged[off]).mean())
    return dict(
        truth=s["truth"],
        detected=s["detected"],
        false=s["false"],
        duplicates=s["duplicates"],
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / total if total else 0.0,
        time_fpr=fpr,
        time_fnr=fnr,
        time_balanced_accuracy=1 - (fpr + fnr) / 2,
        start_delay_ms=float(np.median(s["start_error"])) if s["start_error"] else None,
    )


def replay_subject(job):
    """참가자 하나를 별도 프로세스에서 재생한다. 시드가 참가자마다 고정이라 순서와 무관하다."""
    number, subject = job
    with zipfile.ZipFile(ARCHIVE) as archive, tempfile.TemporaryDirectory() as folder:
        replay = Replay(Data(), archive, Path(folder))
        return replay.run(subject, np.random.default_rng([SEED, number]))


def run(output=OUTPUT, workers=4):
    jobs = [(i, f"p{i:02d}") for i in range(15)]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(replay_subject, jobs))
    rng = np.random.default_rng(SEED)
    good = [r for r in rows if r["calibrated"]]
    report = dict(
        note="시선 정답은 실제 사진, 시간 순서는 합성. 사람의 연속 행동 자료가 아니다.",
        exam_ms=EXAM_MS,
        step_ms=STEP_MS,
        seed=SEED,
        participants=len(good),
        calibration_failed=[r["subject"] for r in rows if not r["calibrated"]],
        coverage=float(np.mean([r["coverage"] for r in good])),
        methods={},
        comparison={},
        by_subject=rows,
    )
    for name in ("legacy", "enhanced"):
        parts = [r[name] for r in good]
        report["methods"][name] = {
            k: float(np.mean([p[k] for p in parts if p[k] is not None]))
            for k in parts[0]
        } | dict(f1_ci95=bootstrap_ci([p["f1"] for p in parts], rng))
    for k in ("f1", "precision", "recall", "time_balanced_accuracy", "time_fpr"):
        report["comparison"][k] = paired(
            [r["enhanced"][k] for r in good], [r["legacy"][k] for r in good], rng
        )
    text = json.dumps(report, ensure_ascii=False, indent=1)
    (Path(output) / "replay.json").write_text(text, encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = run(args.output, args.workers)
    print(json.dumps({k: v for k, v in result.items() if k != "by_subject"}, ensure_ascii=False, indent=1))  # fmt: skip
