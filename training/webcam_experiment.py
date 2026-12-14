"""통제된 웹캠 실험: 지시 화면 실행 → 독립 정답 표시 → 분석.

지시한 시각과 실제로 움직인 시각은 다르다. 그래서 지시 시각을 정답으로 쓰지 않고, 녹화를
보고 사람이 표시한 구간만 정답으로 쓴다. 표시할 때 엔진의 판정은 보여 주지 않는다.

    python -m training.webcam_experiment run --participant A01 --condition normal --consent
    python -m training.webcam_experiment annotate logs/experiment/<세션> --annotator kim
    python -m training.webcam_experiment analyze logs/experiment/<세션>...

run은 실제 서비스의 WebRuntime으로 보정·판정하고, 두 방식의 프레임별 상태를 함께 남긴다.
얼굴 영상은 정답 표시에 필요하므로 동의(--consent)가 있을 때만 logs/ 아래(git 제외)에 저장한다.
이름 대신 가명 번호를 쓰고, 정답 표시가 끝나면 영상을 지운다.
"""

import argparse
import csv
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np

from config.settings import PROJECT_ROOT
from src.gaze_state import GazeState

FOLDER = PROJECT_ROOT / "logs/experiment"
CONDITIONS = ("normal", "glasses", "dim", "backlight", "far", "head_turned")
LABELS = {"1": "on", "2": "off", "3": "closed", "4": "missing", "0": "unclear"}
WINDOW = "PERFUME experiment"

# (지시, 최소 초, 최대 초). 읽기 사이에 무작위 순서로 넣는다.
READ = ("read", 5, 9)
TASKS = (
    ("look_left", 2, 5),
    ("look_right", 2, 5),
    ("look_up", 2, 5),
    ("look_down", 2, 5),
    ("glance_left", 0.5, 0.8),
    ("glance_down", 0.5, 0.8),
    ("look_left_and_blink", 5, 7),
    ("look_down_and_blink", 5, 7),
    ("close_eyes", 2, 3),
    ("turn_head_keep_eyes_on_screen", 3, 5),
    ("screen_corners", 4, 6),
    ("leave_seat", 3, 5),
)
TEXT = {
    "read": "Read this text as usual",
    "look_left": "Look at the LEFT wall",
    "look_right": "Look at the RIGHT wall",
    "look_up": "Look ABOVE the screen",
    "look_down": "Look at the DESK",
    "glance_left": "Quick glance LEFT",
    "glance_down": "Quick glance DOWN",
    "look_left_and_blink": "Look LEFT and blink twice",
    "look_down_and_blink": "Look DOWN and blink twice",
    "close_eyes": "CLOSE your eyes, count to three",
    "turn_head_keep_eyes_on_screen": "Turn your head, KEEP EYES on the screen",
    "screen_corners": "Look at the four screen corners",
    "leave_seat": "LEAVE the camera view",
}


def schedule(seed, repeats=2):
    rng = np.random.default_rng(seed)
    tasks = [TASKS[i] for _ in range(repeats) for i in rng.permutation(len(TASKS))]
    plan, t = [], 0
    for name, low, high in [x for task in tasks for x in (READ, task)] + [READ]:
        end = t + int(1000 * rng.uniform(low, high))
        plan.append(dict(start_ms=t, end_ms=end, instruction=name))
        t = end
    return plan


# --- 실행 -------------------------------------------------------------------


def legacy_state(runtime):
    """기존 방식이 이 프레임을 어떻게 분류했는지 같은 상태 이름으로 바꾼다."""
    sample = runtime.last_sample
    if not sample.face_detected:
        return GazeState.MISSING.value
    if runtime.neuro_frame.eyes_closed:
        return GazeState.CLOSED.value
    if sample.x is None or sample.y is None:
        return GazeState.UNCERTAIN.value
    inside = runtime.zone.contains(sample.x, sample.y)
    return (GazeState.ON if inside else GazeState.OFF).value


def run(participant, condition, seed, camera):
    from src.landmarks import FaceLandmarkDetector
    from src.web_runtime import WebRuntime
    from src.web_store import WebStore

    folder = FOLDER / f"{participant}-{condition}-{time.strftime('%Y%m%d-%H%M%S')}"
    folder.mkdir(parents=True)
    store = WebStore(folder / "server", b"experiment-key-not-for-service!!")
    exam, _ = store.create_exam("experiment", 3600, "123456", "experiment")
    attempt, _ = store.join(exam["number"], "123456", participant)
    runtime = WebRuntime(store, attempt, FaceLandmarkDetector, gaze_engine="enhanced")
    capture = cv2.VideoCapture(camera)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    video, rows, plan, start, aborted = None, [], schedule(seed), None, False
    try:
        state = runtime.status()
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("웹캠 프레임을 읽지 못했습니다.")
            encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 65])[1]
            begin, cpu = time.perf_counter(), time.process_time()
            state = runtime.process(encoded.tobytes())
            wall = 1000 * (time.perf_counter() - begin)
            cpu = 1000 * (time.process_time() - cpu)
            canvas = np.full((720, 1280, 3), 245, np.uint8)
            if state["phase"] == "calibrating":
                x, y = state["calibration"]["target"]
                cv2.circle(canvas, (int(x * 1280), int(y * 720)), 14, (90, 110, 50), -1)
            elif state["phase"] == "ready":
                runtime.start()
                start = runtime.exam_start_ms
                size = frame.shape[1], frame.shape[0]
                codec = cv2.VideoWriter_fourcc(*"mp4v")
                video = cv2.VideoWriter(str(folder / "video.mp4"), codec, 15, size)
            else:
                now = runtime.last_ms - start
                step = next((p for p in plan if now < p["end_ms"]), None)
                if step is None:
                    break
                video.write(frame)
                rows.append(
                    dict(
                        frame=len(rows),
                        time_ms=now,
                        enhanced=runtime.gaze_engine.state.value,
                        legacy=legacy_state(runtime),
                        process_ms=round(wall, 2),
                        cpu_ms=round(cpu, 2),
                    )
                )
                font = cv2.FONT_HERSHEY_SIMPLEX
                text = TEXT[step["instruction"]]
                cv2.putText(canvas, text, (80, 360), font, 1.4, (50, 50, 50), 3)
            cv2.imshow(WINDOW, canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                aborted = True
                break
        runtime.finish()
    finally:
        capture.release()
        if video is not None:
            video.release()
        cv2.destroyAllWindows()
        runtime.close()
    payloads = [e["payload"] for e in store.detail(attempt["id"])["events"]]
    info = dict(
        participant=participant,
        condition=condition,
        seed=seed,
        aborted=aborted,
        instructions=plan,  # 참고용. 정답으로 쓰지 않는다
        events=dict(
            enhanced=[[p["start_ms"], p["end_ms"]] for p in payloads if p["kind"] == "gaze"],  # fmt: skip
            legacy=[[p["start_ms"], p["end_ms"]] for p in payloads if p["kind"] == "compare_gaze"],  # fmt: skip
        ),
    )
    (folder / "session.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    write_csv(folder / "frames.csv", rows)
    print(f"저장: {folder}\n다음: annotate로 두 사람이 따로 정답을 표시하세요.")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, rows[0] if rows else ["empty"])
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# --- 정답 표시 ----------------------------------------------------------------


def annotate(folder, annotator):
    """판정 결과를 보여 주지 않고 프레임마다 상태를 표시한다. 누른 값이 다음 변경까지 유지된다."""
    folder = Path(folder)
    times = [int(r["time_ms"]) for r in read_csv(folder / "frames.csv")]
    video = cv2.VideoCapture(str(folder / "video.mp4"))
    marks, index, playing = {}, 0, False
    while True:
        video.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = video.read()
        if not ok:
            break
        current = next((marks[i] for i in sorted(marks, reverse=True) if i <= index), "-")  # fmt: skip
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 46), (30, 30, 30), -1)
        for y, text in (
            (18, f"{index + 1}/{len(times)}  {times[index] / 1000:.2f}s  label: {current}"),  # fmt: skip
            (38, "1 on 2 off 3 closed 4 missing 0 unclear | a/d frame  space play  s save"),
        ):
            cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,) * 3, 1)  # fmt: skip
        cv2.imshow(WINDOW, frame)
        key = chr(cv2.waitKey(60 if playing else 0) & 0xFF)
        if key in LABELS:
            marks[index] = LABELS[key]
        elif key == " ":
            playing = not playing
        elif key == "a":
            index, playing = max(index - 1, 0), False
        elif key == "s":
            break
        elif key == "d" or playing:
            index = min(index + 1, len(times) - 1)
    cv2.destroyAllWindows()
    edges = sorted(marks)
    rows = [
        dict(start_ms=times[a], end_ms=times[b] if b < len(times) else times[-1] + 1, label=marks[a])  # fmt: skip
        for a, b in zip(edges, [*edges[1:], len(times)])
    ]
    write_csv(folder / f"annotation-{annotator}.csv", rows)
    print(f"표시 구간 {len(rows)}개 저장")


# --- 분석 -------------------------------------------------------------------


def labels_at(times, annotation):
    out = np.full(len(times), "unclear", dtype=object)
    for row in annotation:
        start, end = int(row["start_ms"]), int(row["end_ms"])
        out[(times >= start) & (times < end)] = row["label"]
    return out


def kappa(a, b):
    """두 표시자의 일치도 (Cohen's kappa)."""
    names = np.unique(np.concatenate([a, b]).astype(str))
    observed = float(np.mean(a == b))
    expected = sum(float(np.mean(a == n) * np.mean(b == n)) for n in names)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def intervals(times, mask, minimum_ms):
    """연속된 참 구간 중 minimum_ms보다 긴 것."""
    out, start = [], None
    for i, value in enumerate([*mask, False]):
        if value and start is None:
            start = times[i]
        elif not value and start is not None:
            end = times[min(i, len(times) - 1)]
            if end - start > minimum_ms:
                out.append((int(start), int(end)))
            start = None
    return out


def analyze_session(times, states, events, truth, departure_ms=1000):
    """한 방식의 시간 가중 프레임 지표와 이벤트 지표.

    정답이 on/off인 시간만 채점한다. 판정 보류는 맞은 것으로 치지 않는다: coverage를 따로
    내고, fnr_held는 보류한 이탈 시간까지 놓친 것으로 센다.
    """
    from training.evaluate_temporal import score

    times, states = np.asarray(times), np.asarray(states, dtype=object)
    weight = np.minimum(np.diff(times, append=times[-1]), 1000).astype(float)
    on, off = truth == "on", truth == "off"
    says_on, says_off = states == "on_screen", states == "off_screen"

    def total(mask):
        return float(weight[mask].sum())

    def rate(part, whole):
        return total(part) / total(whole) if total(whole) else None

    judged = says_on | says_off
    fpr = rate(on & says_off, on & judged)
    fnr = rate(off & says_on, off & judged)
    tp, fp = total(off & says_off), total(on & says_off)
    precision = tp / (tp + fp) if tp + fp else None
    recall = 1 - fnr if fnr is not None else None
    # 이탈 중 깜빡임은 같은 이탈이므로 정답 구간도 깜빡임을 건너 잇는다.
    away = off.copy()
    for a, b in intervals(times, truth == "closed", 0):
        i, j = np.searchsorted(times, [a, b])
        if b - a <= 500 and i and j < len(times) and off[i - 1] and off[j]:
            away[i:j] = True
    real = intervals(times, away, departure_ms)
    e = score([tuple(x) for x in events], real)
    reported = e["detected"] + e["false"] + e["duplicates"]
    return dict(
        fpr=fpr,
        fnr=fnr,
        fnr_held=rate(off & ~says_off, off),
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / (precision + recall) if precision and recall else None,  # fmt: skip
        balanced_accuracy=1 - (fpr + fnr) / 2 if None not in (fpr, fnr) else None,
        coverage=rate((on | off) & judged, on | off),
        events=dict(
            true=e["truth"],
            detected=e["detected"],
            missed=e["truth"] - e["detected"],
            false=e["false"],
            duplicates=e["duplicates"],
            duplicate_rate=e["duplicates"] / e["detected"] if e["detected"] else None,
            precision=e["detected"] / reported if reported else None,
            recall=e["detected"] / e["truth"] if e["truth"] else None,
            start_delay_ms=float(np.median(e["start_error"])) if e["start_error"] else None,  # fmt: skip
        ),
    )


def analyze(folders, output):
    sessions = []
    for folder in map(Path, folders):
        info = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        frames = read_csv(folder / "frames.csv")
        times = np.array([int(r["time_ms"]) for r in frames])
        files = sorted(folder.glob("annotation-*.csv"))
        if not files:
            raise SystemExit(f"{folder}: 사람이 표시한 정답이 없습니다. annotate 먼저 실행하세요.")
        labels = [labels_at(times, read_csv(p)) for p in files]
        truth = labels[0].copy()
        for other in labels[1:]:
            truth[truth != other] = "unclear"  # 표시자가 다르면 채점하지 않는다
        sessions.append(
            dict(
                participant=info["participant"],
                condition=info["condition"],
                annotators=len(files),
                kappa=kappa(labels[0], labels[1]) if len(labels) > 1 else None,
                agreed=float(np.mean(truth != "unclear")),
                cpu_ms=float(np.median([float(r["cpu_ms"]) for r in frames])),
                process_ms=float(np.median([float(r["process_ms"]) for r in frames])),
                **{
                    k: analyze_session(
                        times, [r[k] for r in frames], info["events"][k], truth
                    )
                    for k in ("legacy", "enhanced")
                },
            )
        )
    report = dict(
        participants=len({s["participant"] for s in sessions}), sessions=sessions
    )
    text = json.dumps(report, ensure_ascii=False, indent=1)
    Path(output).write_text(text, encoding="utf-8")
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--participant", required=True, help="가명 번호 (예: A01)")
    p.add_argument("--condition", choices=CONDITIONS, default="normal")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--consent", action="store_true", help="참가자가 녹화에 동의함")
    p = sub.add_parser("annotate")
    p.add_argument("folder")
    p.add_argument("--annotator", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("folders", nargs="+")
    p.add_argument("--output", default=str(FOLDER / "report.json"))
    a = parser.parse_args(argv)
    if a.command == "run":
        if not a.consent:
            parser.error("얼굴 영상을 저장하므로 참가자 동의 후 --consent를 붙이세요.")
        if not re.fullmatch(r"[A-Z]\d{2}", a.participant):
            parser.error("이름 대신 A01 같은 가명 번호를 쓰세요.")
        run(a.participant, a.condition, a.seed, a.camera)
    elif a.command == "annotate":
        if not re.fullmatch(r"\w{1,20}", a.annotator):
            parser.error("표시자 이름은 글자와 숫자만 쓰세요.")
        annotate(a.folder, a.annotator)
    else:
        analyze(a.folders, a.output)


if __name__ == "__main__":
    main()
