"""시선 엔진 평가 결과(JSON)를 포스터용 그래프와 표로 내보낸다. 얼굴 영상은 쓰지 않는다.

    python -m training.report_gaze
"""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config.settings import PROJECT_ROOT
from training.evaluate_temporal import legacy_rule, reconstruct, simulate
from src.gaze_state import SignalFilter, TemporalConfig

FOLDER = PROJECT_ROOT / "docs/evaluation/gaze-engine-v1"
OLD, NEW, INK, MUTED, LINE = "#f47230", "#257de0", "#191919", "#666666", "#dddddd"
LEGACY, ENGINE = "기존 홍채 비율 (눈꺼풀 기준)", "엔진: 양안 평균"

plt.rcParams.update(
    {
        "font.family": "Malgun Gothic",
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": LINE,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
    }
)


def load(name):
    return json.loads((FOLDER / name).read_text(encoding="utf-8"))


def bars(ax, labels, old, new, text, title, ylabel=None):
    """기존(주황)과 새 엔진(파랑)을 나란히. 값은 막대 위에 적는다."""
    x = np.arange(len(labels))
    for offset, values, color, name in ((-0.19, old, OLD, "기존"), (0.19, new, NEW, "새 엔진")):  # fmt: skip
        ax.bar(x + offset, values, 0.34, color=color, label=name)
        for i, v in enumerate(values):
            ax.text(i + offset, v, text(v), ha="center", va="bottom", color=INK)
    ax.set_xticks(x, labels)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(0, max([*old, *new]) * 1.28)
    ax.set_title(title, pad=12)
    ax.set_ylabel(ylabel or "")
    ax.legend(frameon=False, loc="upper right", ncols=2, fontsize=10)


def ablation(ax, summary):
    names = {
        "기준: 평균 시선": "항상 평균만 답하기",
        LEGACY: "기존 특징 (눈꺼풀 기준)",
        "눈꼬리 축 홍채 위치": "눈꼬리 기준",
        "눈꼬리 축 + 머리": "눈꼬리 + 머리 자세",
        "엔진: 영상 오른쪽 눈만": "눈 영상까지, 한쪽 눈",
        ENGINE: "눈 영상까지, 양쪽 눈 (새 엔진)",
    }
    rows = [summary["angular_error_deg"][k] for k in names]
    y = np.arange(len(rows))[::-1]
    means = [r["mean"] for r in rows]
    error = np.abs(np.array([r["ci95"] for r in rows]).T - means)
    colors = [OLD if k == LEGACY else NEW if k == ENGINE else "#b8bec6" for k in names]
    ax.barh(y, means, 0.62, color=colors, xerr=error, error_kw=dict(ecolor=MUTED, lw=1.2))  # fmt: skip
    for yy, r in zip(y, rows):
        ax.text(r["ci95"][1] + 0.15, yy, f"{r['mean']:.1f}°", va="center", color=INK)
    ax.set_yticks(y, names.values())
    ax.set_xticks([])
    ax.set_xlim(0, 13.5)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("처음 보는 사람의 시선 각도 오차", pad=12)


def head_pose(ax, summary):
    rows = summary["by_head_yaw"]
    x = np.arange(len(rows))
    for key, color, name, dx in (("legacy", OLD, "기존 특징", -0.04), ("engine", NEW, "새 엔진", 0.04)):  # fmt: skip
        mean = np.array([r[key] for r in rows])
        error = np.abs(np.array([r[key + "_ci95"] for r in rows]).T - mean)
        ax.errorbar(x + dx, mean, error, color=color, marker="o", ms=8, lw=2, elinewidth=1.2, label=name)  # fmt: skip
        ax.text(x[-1] + 0.15, mean[-1], f"{name}\n{mean[-1]:.1f}°", color=INK, va="center")  # fmt: skip
        ax.text(x[0] - 0.12, mean[0], f"{mean[0]:.1f}°", color=INK, va="center", ha="right")  # fmt: skip
    labels = [f"{r['bin'][0]}–{r['bin'][1]}°" if r["bin"][1] < 90 else f"{r['bin'][0]}° 이상*" for r in rows]  # fmt: skip
    ax.set_xticks(x, [f"{a}\n{r['images']:,}장·{r['participants']}명" for a, r in zip(labels, rows)])  # fmt: skip
    ax.set_xlim(-0.5, len(rows) - 0.2)
    ax.set_ylim(0, None)
    ax.grid(axis="y", color=LINE, lw=0.8)
    ax.set_ylabel("각도 오차 (°)")
    ax.set_title("고개를 돌린 정도별 오차", pad=12)


def decide(ax, summary):
    old = summary["virtual_screen"]["methods"]["legacy_shipped"]
    new = summary["virtual_screen"]["methods"]["engine_shipped"]
    bars(
        ax,
        ["화면을 보는데\n이탈로 봄", "이탈인데\n화면으로 봄"],
        [100 * old[k] for k in ("fpr", "fnr")],
        [100 * new[k] for k in ("fpr", "fnr")],
        lambda v: f"{v:.1f}%",
        "사진 한 장의 화면 안/밖 판정 오류",
    )


def events(ax, replay):
    """세 사건 종류를 같은 단위(시험 3분당 건수)로 비교한다."""
    old, new = (replay["methods"][k] for k in ("legacy", "enhanced"))
    keys = ("false", "duplicates")
    values = [[m[k] for k in keys] + [m["truth"] - m["detected"]] for m in (old, new)]
    title = f"3분 재생 시험의 사건 오류 (실제 이탈 {new['truth']:.0f}회)"
    bars(ax, ["없는 이탈을\n기록", "한 이탈을\n여러 번 기록", "이탈을\n놓침"], *values, lambda v: f"{v:.1f}", title)  # fmt: skip


def participants(ax, summary):
    rows = summary["virtual_screen"]["methods"]
    old = [r["auc"] for r in rows["legacy_shipped"]["by_subject"].values()]
    new = [r["auc"] for r in rows["engine_shipped"]["by_subject"].values()]
    for a, b in zip(old, new):
        ax.plot([0, 1], [a, b], color="#b8bec6", lw=1.2, zorder=1)
    ax.scatter(np.zeros(len(old)), old, s=52, color=OLD, edgecolor="white", zorder=2)
    ax.scatter(np.ones(len(new)), new, s=52, color=NEW, edgecolor="white", zorder=2)
    ax.axhline(0.5, color=MUTED, lw=1, ls=":")
    ax.text(1.42, 0.505, "동전 던지기", color=MUTED, ha="right", va="bottom", fontsize=10)  # fmt: skip
    ax.text(-0.07, np.mean(old), f"평균 {np.mean(old):.2f}", ha="right", va="center", color=INK)  # fmt: skip
    ax.text(1.07, np.mean(new), f"평균 {np.mean(new):.2f}", va="center", color=INK)
    ax.set_xticks([0, 1], ["기존", "새 엔진"])
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(0.45, 1)
    ax.grid(axis="y", color=LINE, lw=0.8)
    ax.set_title(f"참가자 {len(old)}명 각각의 안/밖 구분 능력 (AUC)", pad=12)


def timeline(ax):
    """깜빡임이 섞인 같은 합성 신호를 두 방식이 어떻게 기록하는지."""
    # 설명용 예시: 앞 60초 안에 깜빡임이 3번 이상 든 이탈이 있는 첫 시드
    end = 60_000
    for seed in range(100):
        frames, truth = simulate(seed)
        shut = [t for t, x in frames if x is None]
        if any(b < end and sum(a < t < b for t in shut) >= 3 for a, b in truth):
            break
    new = reconstruct(frames, SignalFilter(TemporalConfig()))
    rows = (("실제 이탈", truth, "#8a929c"), ("기존", legacy_rule(frames, False), OLD), ("새 엔진", new, NEW))  # fmt: skip
    for y, (name, spans, color) in zip((2, 1, 0), rows):
        spans = [(a, b) for a, b in spans if a < end]
        for a, b in spans:
            ax.barh(y, (min(b, end) - a) / 1000 - 0.12, 0.5, a / 1000, color=color)
        ax.text(end / 1000 + 1, y, f"{len(spans)}회", va="center", color=INK)
    blinks = [t / 1000 for t, x in frames if x is None and t < end]
    ax.scatter(blinks, np.full(len(blinks), 2.55), marker="|", s=70, color=MUTED)
    ax.set_yticks([2.55, 2, 1, 0], ["깜빡임", *(r[0] for r in rows)])
    ax.set_xlim(0, end / 1000 + 5)
    ax.set_ylim(-0.5, 2.9)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("시간 (초)")
    ax.set_title("깜빡임이 이탈을 쪼개지 않음 (합성 신호 예시)", pad=12)


def uncertainty(ax, summary):
    rows = summary["uncertainty"]["deciles"]
    ax.plot([r["decile"] for r in rows], [r["error_deg"] for r in rows], "o-", color=NEW, ms=8, lw=2)  # fmt: skip
    for r in (rows[0], rows[-1]):
        ax.annotate(f"{r['error_deg']:.1f}°", (r["decile"], r["error_deg"]), (0, 10), textcoords="offset points", ha="center", color=INK)  # fmt: skip
    ax.set_ylim(0, 7.5)
    ax.set_xlim(0, 11)
    ax.set_xticks([1, 10], ["확실한 10%", "불확실한 10%"])
    ax.grid(axis="y", color=LINE, lw=0.8)
    ax.set_ylabel("실제 오차 (°, 개인 편향 제외)")
    ax.set_title("엔진이 불확실하다고 한 사진일수록 오차가 큼", pad=12)


def distance(ax, summary):
    data = summary["virtual_screen"]["by_distance"]
    rows = [r for r in data["engine"] if r["participants"] >= 10]
    x = np.arange(len(rows))
    for key, color, name in (("legacy_tuned", OLD, "기존\n(문턱 조정)"), ("engine", NEW, "새 엔진")):
        y = [100 * r["detected"] for r in data[key][: len(rows)]]
        ax.plot(x, y, "o-", color=color, ms=8, lw=2)
        for a, b in zip(x, y):
            ax.annotate(f"{b:.0f}%", (a, b), (0, 9), textcoords="offset points", ha="center", color=INK)  # fmt: skip
        ax.text(x[-1] + 0.15, y[-1], name, va="center", color=INK)
    ax.set_xticks(x, [f"{r['cm'][0]}–{r['cm'][1]} cm" for r in rows])
    ax.set_xlim(-0.3, len(rows) - 0.4)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=LINE, lw=0.8)
    ax.set_xlabel("시선이 화면 테두리를 벗어난 거리")
    ax.set_ylabel("알아챈 비율 (%)")
    ax.set_title("같은 오탐률(5%)에서 알아챈 이탈", pad=12)


def save(fig, name, note):
    fig.text(0.01, 0.005, note, color=MUTED, fontsize=9, va="bottom")
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=3, w_pad=3)
    for suffix in ("png", "svg"):
        fig.savefig(FOLDER / f"{name}.{suffix}", dpi=200)
    plt.close(fig)


def table(summary, replay, benchmark):
    v = summary["virtual_screen"]["methods"]
    old, new = v["legacy_shipped"], v["engine_shipped"]
    r_old, r_new = replay["methods"]["legacy"], replay["methods"]["enhanced"]
    angle = summary["angular_error_deg"]
    modes = {m["mode"]: m for m in benchmark["modes"]}
    rows = [
        ("화면 안/밖 구분 AUC (사진)", old["auc"], new["auc"]),
        ("프레임 오탐률 (사진)", old["fpr"], new["fpr"]),
        ("프레임 미탐률 (사진)", old["fnr"], new["fnr"]),
        ("균형 정확도 (사진)", old["balanced_accuracy"], new["balanced_accuracy"]),
        ("판정한 비율 (사진)", old["coverage"], new["coverage"]),
        ("같은 회귀에 넣은 특징의 시선 각도 오차 (°)", angle[LEGACY]["mean"], angle[ENGINE]["mean"]),
        ("이벤트 정밀도 (사진 재생)", r_old["precision"], r_new["precision"]),
        ("이벤트 재현율 (사진 재생)", r_old["recall"], r_new["recall"]),
        ("이벤트 F1 (사진 재생)", r_old["f1"], r_new["f1"]),
        ("중복 기록 수 / 3분 (사진 재생)", r_old["duplicates"], r_new["duplicates"]),
        ("프레임 처리 시간 중앙값 (ms)", modes["legacy"]["wall_ms_median"], modes["enhanced"]["wall_ms_median"]),
    ]  # fmt: skip
    with (FOLDER / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["지표", "기존", "새 엔진"])
        writer.writerows([(a, f"{b:.3f}", f"{c:.3f}") for a, b, c in rows])
    return rows


def main():
    summary, replay, benchmark = (load(f"{n}.json") for n in ("summary", "replay", "benchmark"))  # fmt: skip
    note = (
        "MPIIFaceGaze 15명 37,565장, 참가자 독립 교차검증(평가 대상은 학습에서 제외). 오차 막대는 참가자 "
        "부트스트랩 95% 구간. 정지 사진 평가이며 실제 응시 행동의 정확도가 아님."
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    ablation(axes[0, 0], summary)
    head_pose(axes[0, 1], summary)
    decide(axes[1, 0], summary)
    events(axes[1, 1], replay)
    save(fig, "poster_main", note + "\n* 15° 이상은 표본이 적음. 오른쪽 아래는 사진을 이어 붙인 합성 시간표를 실제 서비스 경로에 재생한 결과.")  # fmt: skip
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    participants(axes[0, 0], summary)
    distance(axes[0, 1], summary)
    uncertainty(axes[1, 0], summary)
    timeline(axes[1, 1])
    save(fig, "poster_detail", note + "\n오른쪽 아래는 정답을 아는 합성 신호이며 사람 자료가 아님.")  # fmt: skip
    for row in table(summary, replay, benchmark):
        print(f"{row[0]}: {row[1]:.3f} → {row[2]:.3f}")


if __name__ == "__main__":
    main()
