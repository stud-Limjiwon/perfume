"""웹캠 실험 분석 코드. 합성 표시로 계산만 검증한다 (사람 실험 결과가 아님)."""

import json

import numpy as np
import pytest

from training.webcam_experiment import (
    TASKS,
    analyze,
    analyze_session,
    kappa,
    labels_at,
    main,
    schedule,
    write_csv,
)

TIMES = np.arange(0, 20_000, 100)


def states(*rows):
    out = np.full(len(TIMES), "on_screen", dtype=object)
    for a, b, name in rows:
        out[(TIMES >= a) & (TIMES < b)] = name
    return out


def truth(*rows):
    base = [dict(start_ms=0, end_ms=20_000, label="on")]
    return labels_at(
        TIMES, base + [dict(start_ms=a, end_ms=b, label=x) for a, b, x in rows]
    )


def test_schedule_is_reproducible_and_covers_every_task():
    assert schedule(1) == schedule(1) != schedule(2)
    names = [p["instruction"] for p in schedule(1)]
    assert {t[0] for t in TASKS} <= set(names)
    assert names[::2] == ["read"] * (len(names) // 2 + 1)


def test_perfect_prediction():
    r = analyze_session(
        TIMES, states((5000, 9000, "off_screen")), [(5000, 9000)], truth((5000, 9000, "off"))
    )  # fmt: skip
    assert (r["fpr"], r["fnr"], r["f1"], r["coverage"]) == (0, 0, 1, 1)
    assert r["events"]["detected"] == 1 and r["events"]["duplicates"] == 0


def test_holding_judgement_does_not_hide_missed_departures():
    """보류를 늘리면 fnr은 좋아 보이지만 coverage와 fnr_held에 드러난다."""
    held = states((5000, 7000, "off_screen"), (7000, 9000, "uncertain"))
    r = analyze_session(TIMES, held, [(5000, 7000)], truth((5000, 9000, "off")))
    assert r["fnr"] == 0
    assert r["fnr_held"] == pytest.approx(0.5)
    assert r["coverage"] < 1


def test_split_events_are_duplicates_and_blinks_stay_inside_one_truth():
    t = truth((5000, 11000, "off"), (8000, 8200, "closed"))
    r = analyze_session(TIMES, states(), [(5000, 8000), (8200, 11000)], t)["events"]
    assert (r["true"], r["detected"], r["duplicates"]) == (1, 1, 1)


def test_false_and_missed_events():
    r = analyze_session(
        TIMES, states(), [(1000, 3000)], truth((5000, 9000, "off"), (12000, 12500, "off"))
    )["events"]  # fmt: skip
    assert (r["true"], r["missed"], r["false"]) == (1, 1, 1)


def test_kappa():
    a = np.array(["on", "on", "off", "off"], object)
    assert kappa(a, a) == 1
    assert kappa(a, np.array(["on", "off", "on", "off"], object)) == 0


def test_analysis_requires_human_annotation_and_drops_disagreement(tmp_path):
    info = dict(participant="A01", condition="normal", events=dict(enhanced=[[5000, 9000]], legacy=[]))  # fmt: skip
    (tmp_path / "session.json").write_text(json.dumps(info), encoding="utf-8")
    s = states((5000, 9000, "off_screen"))
    write_csv(tmp_path / "frames.csv", [dict(time_ms=t, enhanced=x, legacy="on_screen", cpu_ms=5, process_ms=6) for t, x in zip(TIMES, s)])  # fmt: skip
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit):
        analyze([tmp_path], out)
    for name, end in (("a", 9000), ("b", 8000)):
        rows = [(0, 5000, "on"), (5000, end, "off"), (end, 20_000, "on")]
        write_csv(tmp_path / f"annotation-{name}.csv", [dict(start_ms=a, end_ms=b, label=x) for a, b, x in rows])  # fmt: skip
    analyze([tmp_path], out)
    (session,) = json.loads(out.read_text(encoding="utf-8"))["sessions"]
    assert session["annotators"] == 2 and 0 < session["kappa"] < 1
    assert session["agreed"] == pytest.approx(0.95)
    assert session["enhanced"]["fpr"] == 0 and session["legacy"]["fnr"] == 1


def test_recording_needs_consent_and_a_pseudonym():
    with pytest.raises(SystemExit):
        main(["run", "--participant", "A01"])
    with pytest.raises(SystemExit):
        main(["run", "--participant", "홍길동", "--consent"])
