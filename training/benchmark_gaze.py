"""엔진 모드별 프레임 처리 시간·CPU 시간·메모리. 실제 사진을 실제 WebRuntime에 넣는다.

모드마다 새 프로세스에서 잰다. 네트워크와 브라우저 시간은 들어 있지 않다.

    python -m training.benchmark_gaze
"""

import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import pickle
import platform
import subprocess
import sys
import tempfile
import time
import zipfile

import numpy as np

from config.gaze_settings import GAZE_ENGINE_MODES
from config.settings import PROJECT_ROOT

OUTPUT = PROJECT_ROOT / "docs/evaluation/gaze-engine-v1"
FRAMES, REPEATS = 600, 3


def peak_memory_mb():
    """이 프로세스의 최대 작업 집합. Windows가 아니면 None."""
    if platform.system() != "Windows":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("peak", "now", "a", "b", "c", "d", "e", "f")
        ]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    read = ctypes.windll.psapi.GetProcessMemoryInfo
    read.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    assert read(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.peak / 2**20


def prepare(path):
    """사진을 브라우저와 같은 JPEG로 미리 만들어, 측정 프로세스에는 데이터셋을 올리지 않는다."""
    from src.calibration import TARGETS
    from training.evaluate_gaze import Data
    from training.gaze_dataset import ARCHIVE
    from training.replay_exam import Replay

    data = Data()
    days, counts = np.unique(data.day[data.subject == "p00"], return_counts=True)
    pool = np.flatnonzero((data.subject == "p00") & (data.day == days[counts.argmax()]))
    with zipfile.ZipFile(ARCHIVE) as archive:
        replay = Replay(data, archive, path.parent)
        near = [
            pool[np.argsort(np.linalg.norm(data.screen[pool] - t, axis=1))[:4]]
            for t in TARGETS
        ]
        frames = [[replay.encoded(i) for i in row] for row in near]
        path.write_bytes(pickle.dumps((frames, [replay.encoded(i) for i in pool])))


def measure_mode(mode, path):
    from src import web_runtime as wr
    from src.landmarks import FaceLandmarkDetector
    from src.web_store import WebStore

    calibration, frames = pickle.loads(Path(path).read_bytes())
    engine_ms, original = [], wr.measure

    def timed(*args):
        begin = time.perf_counter()
        value = original(*args)
        engine_ms.append(1000 * (time.perf_counter() - begin))
        return value

    wr.measure = timed
    with tempfile.TemporaryDirectory() as folder:
        store = WebStore(Path(folder), b"b" * 32)
        exam, _ = store.create_exam("bench", 14400, "123456", "benchmark")
        attempt, _ = store.join(exam["number"], "123456", "bench")
        now = [0]
        runtime = wr.WebRuntime(
            store,
            attempt,
            FaceLandmarkDetector,
            clock=lambda: now[0] * 1_000_000,
            gaze_engine=mode,
        )
        state = runtime.status()
        while state["phase"] == "calibrating" and now[0] < 60_000:
            now[0] += 80
            row = calibration[state["calibration"]["index"]]
            state = runtime.process(row[now[0] // 320 % len(row)])
        runtime.start()  # 보정에 실패했으면 여기서 오류
        engine_ms.clear()
        wall, cpu = [], time.process_time()
        for i in range(FRAMES):
            now[0] += 80
            begin = time.perf_counter()
            runtime.process(frames[i % len(frames)])
            wall.append(1000 * (time.perf_counter() - begin))
        cpu = 1000 * (time.process_time() - cpu) / FRAMES
        runtime.close()
    return dict(
        mode=mode,
        frames=FRAMES,
        wall_ms_median=float(np.median(wall)),
        wall_ms_p95=float(np.percentile(wall, 95)),
        cpu_ms_per_frame=cpu,
        engine_ms_median=float(np.median(engine_ms)) if engine_ms else None,
        peak_memory_mb=peak_memory_mb(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=GAZE_ENGINE_MODES)
    parser.add_argument("--frames")
    args = parser.parse_args()
    if args.mode:
        print("RESULT " + json.dumps(measure_mode(args.mode, args.frames)))
        return
    runs = {name: [] for name in GAZE_ENGINE_MODES}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "frames.pickle"
        prepare(path)
        for _ in range(REPEATS):  # 모드를 번갈아 재서 발열·전원 상태의 영향을 나눈다
            for name in GAZE_ENGINE_MODES:
                run = subprocess.run(
                    [sys.executable, "-m", "training.benchmark_gaze", "--mode", name, "--frames", str(path)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    cwd=PROJECT_ROOT,
                    check=True,
                )  # fmt: skip
                line = next(x for x in run.stdout.splitlines() if x.startswith("RESULT "))  # fmt: skip
                runs[name].append(json.loads(line[7:]))
    modes = []
    for name, rows in runs.items():
        keys = [k for k, v in rows[0].items() if isinstance(v, float)]
        modes.append(dict(mode=name, frames=FRAMES, repeats=REPEATS, **{k: float(np.median([r[k] for r in rows])) for k in keys}))  # fmt: skip
        print(modes[-1])
    report = dict(
        processor=platform.processor(), python=platform.python_version(), modes=modes
    )
    (OUTPUT / "benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
