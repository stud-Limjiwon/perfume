"""상태 전이, 이벤트 재구성, 중복 방지, 가변 FPS와 프레임 누락, 관측 비율."""

import numpy as np
import pytest

from src.attention_detection import DepartureKind
from src.gaze_state import (
    CoverageMeter,
    EventReconstructor,
    GazeState,
    SignalFilter,
    TemporalConfig,
)
from training.evaluate_temporal import legacy_rule, score, simulate

N, F, C, U, M = (
    GazeState.ON,
    GazeState.OFF,
    GazeState.CLOSED,
    GazeState.UNCERTAIN,
    GazeState.MISSING,
)


def play(plan, step=100, times=None):
    """plan: (끝 시각, 상태) 목록."""
    r = EventReconstructor()
    for t in times if times is not None else range(0, plan[-1][0], step):
        r.update(int(t), next(s for end, s in plan if t < end))
    r.finish()
    return r


def test_one_departure_is_one_event_with_observed_boundaries():
    e = play([(1000, N), (4000, F), (6000, N)]).events
    assert [(x.kind, x.start_ms, x.end_ms) for x in e] == [
        (DepartureKind.GAZE, 1000, 4000)
    ]


def test_blinks_do_not_split_a_departure():
    plan = [(1000, N), (3000, F), (3200, C), (6000, F), (6300, C), (9000, F), (11000, N)]
    (event,) = play(plan).events
    assert (event.duration_ms, event.blinks, event.unobserved_ms) == (8000, 2, 0)


def test_unobserved_gap_joins_the_event_but_is_not_counted_as_departure():
    (event,) = play([(1000, N), (3000, F), (5000, U), (7000, F), (9000, N)]).events
    assert (event.start_ms, event.end_ms) == (1000, 7000)
    assert event.unobserved_ms == pytest.approx(2100, abs=100)
    assert event.duration_ms == event.end_ms - event.start_ms - event.unobserved_ms


def test_long_gap_closes_at_the_last_observation():
    events = play([(1000, N), (3000, F), (9000, U), (12000, F), (14000, N)]).events
    assert [(e.start_ms, e.end_ms) for e in events] == [(1000, 2900), (9000, 12000)]


def test_gap_ending_on_screen_does_not_extend_the_departure():
    (event,) = play([(1000, N), (3000, F), (5000, U), (7000, N)]).events
    assert event.end_ms == 2900


def test_short_return_does_not_split_but_real_return_does():
    short = play([(1000, N), (3000, F), (3200, N), (6000, F), (8000, N)]).events
    assert len(short) == 1
    real = play([(1000, N), (3000, F), (4000, N), (6000, F), (8000, N)]).events
    assert len(real) == 2


def test_uncertain_alone_is_never_a_departure():
    assert play([(1000, N), (30000, U)]).events == ()


def test_short_glance_is_ignored():
    assert play([(1000, N), (1900, F), (5000, N)]).events == ()


def test_missing_face_is_not_also_counted_as_gaze():
    r = play([(1000, N), (3000, F), (8000, M), (10000, N)])
    assert [e.kind for e in r.events] == [DepartureKind.GAZE, DepartureKind.SEAT]
    gaze, seat = r.events
    assert gaze.end_ms <= seat.start_ms


def test_variable_frame_rate_and_drops_keep_the_same_event():
    plan = [(2000, N), (7000, F), (10000, N)]
    rng = np.random.default_rng(3)
    for fps in (5, 8, 15, 30):
        times = np.cumsum(1000 / fps * rng.uniform(0.6, 1.4, 12 * fps))
        times = [t for t in times if t < 10000 and rng.random() > 0.1]
        (event,) = play(plan, times=times).events
        assert abs(event.start_ms - 2000) < 700
        assert abs(event.duration_ms - 5000) < 900


def test_stalled_connection_is_unobserved_time():
    times = [*range(0, 3000, 100), *range(5500, 9000, 100)]
    (event,) = play([(1000, N), (7000, F), (9000, N)], times=times).events
    assert event.unobserved_ms == 5500 - 2900
    assert event.duration_ms == 6000 - event.unobserved_ms


def test_live_summary_matches_the_final_one():
    r = EventReconstructor()
    for t in range(0, 4000, 100):
        r.update(t, F)
    live = r.summary()
    assert live.gaze.count == 1 and live.current_kind is DepartureKind.GAZE
    r.finish()
    assert r.summary().gaze == live.gaze


def test_time_cannot_go_backwards_and_finish_is_final():
    r = EventReconstructor()
    r.update(100, N)
    with pytest.raises(ValueError):
        r.update(50, N)
    r.finish()
    with pytest.raises(RuntimeError):
        r.update(200, N)


def test_filter_removes_one_frame_spikes():
    f = SignalFilter(TemporalConfig())
    states = [f.update(t, 3.0 if t == 500 else -1.0) for t in range(0, 1500, 100)]
    assert set(states) == {N}


def test_optional_hysteresis_holds_the_state_at_the_border():
    f = SignalFilter(TemporalConfig(median_ms=400, leave=-0.25))
    for t in range(0, 1000, 100):
        f.update(t, 1.0)
    held = [f.update(t, -0.1) for t in range(1000, 2400, 100)]
    assert held[-1] is F
    back = [f.update(t, -0.6) for t in range(2400, 3400, 100)]
    assert back[-1] is N


def test_coverage_separates_uncertain_time_and_records_long_intervals():
    meter = CoverageMeter(uncertain_min_ms=3000)
    for t in range(0, 10001, 100):
        meter.update(t, U if 2000 <= t < 6000 else N)
    meter.finish()
    assert meter.uncertain == [(2000, 6000)]
    assert meter.coverage == pytest.approx(0.6)


def test_synthetic_exam_has_fewer_duplicates_than_the_legacy_rule():
    old = new = 0
    for seed in range(5):
        frames, truth = simulate(seed)
        old += score(legacy_rule(frames, False), truth)["duplicates"]
        f, r = SignalFilter(TemporalConfig()), EventReconstructor()
        for t, x in frames:
            r.update(t, C if x is None else f.update(t, x))
        r.finish()
        s = score([(e.start_ms, e.end_ms) for e in r.events], truth)
        assert s["detected"] == s["truth"]
        new += s["duplicates"]
    assert new < old / 5
