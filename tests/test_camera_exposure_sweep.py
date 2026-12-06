"""Tests for the fine-grained exposure sweep (pure selection logic, no camera)."""

import numpy as np
import pytest

from openflight.camera.auto_exposure import (
    EXPOSURE_STEPS,
    ExposureObservation,
    ExposureStep,
    exposure_steps_for_fps,
    fine_exposure_steps,
    measure_exposure,
    measure_exposure_from_frames,
    run_exposure_sweep,
    SWEEP_MAX_EXPOSURE_US,
    SWEEP_MAX_GAIN,
    select_sweep_setting,
    sweep_steps_for_fps,
)


def obs(status, *, peak=200.0, median=100.0, p90=110.0, clipped_pct=0.0):
    """One deterministic observation."""
    return ExposureObservation(
        sample_available=status != "unavailable",
        status=status,
        recommendation="hold" if status == "good" else "brighter",
        message=status,
        p10=50.0,
        median=median,
        p90=p90,
        contrast=p90 - 50.0,
        clipped_pct=clipped_pct,
        dark_pct=0.0,
        peak=peak,
    )


def points_for(statuses, *, exposure_us=None):
    """(step, observation) pairs along a synthetic ladder, one status per step."""
    steps = fine_exposure_steps(exposure_steps_for_fps(488.0))
    pairs = []
    for index, status in enumerate(statuses):
        step = steps[index]
        if exposure_us is not None:
            step = ExposureStep(exposure_us[index], step.gain)
        pairs.append((step, obs(status)))
    return pairs


# --- fine_exposure_steps ----------------------------------------------------------------


def test_fine_steps_keep_every_original_step():
    original = exposure_steps_for_fps(488.0)
    fine = fine_exposure_steps(original)

    fine_pairs = {(step.exposure_us, step.gain) for step in fine}
    assert all((step.exposure_us, step.gain) in fine_pairs for step in original)
    assert len(fine) > 2 * len(original)


def test_fine_steps_are_strictly_brighter_each_step_and_never_a_big_jump():
    fine = fine_exposure_steps(exposure_steps_for_fps(488.0))
    signals = [step.signal for step in fine]

    assert all(later > earlier for earlier, later in zip(signals, signals[1:]))
    # The coarse ladder allows up to 2.0x; the sweep exists to be finer than that.
    assert max(later / earlier for earlier, later in zip(signals, signals[1:])) <= 1.35


def test_fine_steps_stay_inside_the_ladder_range_and_frame_period():
    original = exposure_steps_for_fps(488.0)
    fine = fine_exposure_steps(original)

    assert min(step.exposure_us for step in fine) >= min(s.exposure_us for s in original)
    assert max(step.exposure_us for step in fine) <= max(s.exposure_us for s in original)
    assert min(step.gain for step in fine) >= min(s.gain for s in original)
    assert max(step.gain for step in fine) <= max(s.gain for s in original)
    assert all(isinstance(step.exposure_us, int) for step in fine)
    assert fine[0] == original[0]
    assert fine[-1] == original[-1]


def test_fine_steps_follow_the_ladders_exposure_gain_tradeoff():
    # Between two ladder steps the intermediate pairs must lie between them on both axes, so the
    # sweep keeps the validated short-exposure / low-gain tradeoff instead of inventing a new one.
    original = exposure_steps_for_fps(488.0)
    fine = fine_exposure_steps(original)
    for low, high in zip(original, original[1:]):
        between = [s for s in fine if low.signal < s.signal < high.signal]
        for step in between:
            assert low.exposure_us <= step.exposure_us <= high.exposure_us
            assert low.gain <= step.gain <= high.gain


def test_fine_steps_with_one_subdivision_is_the_original_ladder():
    original = exposure_steps_for_fps(488.0)

    assert fine_exposure_steps(original, subdivisions=1) == original


def test_fine_steps_reject_invalid_subdivisions():
    with pytest.raises(ValueError, match="subdivisions"):
        fine_exposure_steps(EXPOSURE_STEPS, subdivisions=0)


# --- measure_exposure_from_frames -------------------------------------------------------


def _lit_scene(background=120, ball=240):
    image = np.full((200, 320), background, dtype=np.uint8)
    yy, xx = np.mgrid[:200, :320]
    image[(xx - 160) ** 2 + (yy - 130) ** 2 <= 8 * 8] = ball
    return image


def test_measure_from_frames_matches_a_single_clean_frame():
    frames = [_lit_scene() for _ in range(5)]

    assert measure_exposure_from_frames(frames) == measure_exposure(frames[0])


def test_measure_from_frames_ignores_a_one_frame_flicker_outlier():
    frames = [_lit_scene() for _ in range(5)]
    frames[2] = np.full((200, 320), 255, dtype=np.uint8)

    assert measure_exposure_from_frames(frames).status == "good"


def test_measure_from_frames_without_frames_is_unavailable():
    result = measure_exposure_from_frames([])

    assert result.sample_available is False
    assert result.status == "unavailable"


# --- select_sweep_setting ---------------------------------------------------------------


def test_selection_prefers_the_good_step_with_the_best_score_then_adds_one_step_of_margin():
    # too_dark x3, good x4, too_bright x2. The first good step is the darkest (best score),
    # and the next step is also good, so one step of margin is added.
    pairs = points_for(
        ["too_dark"] * 3 + ["good"] * 4 + ["too_bright"] * 2,
    )

    result = select_sweep_setting(pairs, margin_steps=1)

    assert result.status == "selected"
    assert result.chosen is not None
    assert result.chosen.step == pairs[4][0]  # first good (index 3) + one step of margin


def test_selection_without_margin_takes_the_best_scoring_good_step():
    pairs = points_for(["too_dark"] * 3 + ["good"] * 4 + ["too_bright"] * 2)

    result = select_sweep_setting(pairs, margin_steps=0)

    assert result.chosen.step == pairs[3][0]


def test_margin_is_not_added_when_the_next_step_is_not_good():
    pairs = points_for(["too_dark"] * 3 + ["good"] + ["too_bright"] * 2)

    result = select_sweep_setting(pairs, margin_steps=1)

    assert result.chosen.step == pairs[3][0]


def test_selection_never_runs_the_margin_past_the_end_of_the_sweep():
    pairs = points_for(["too_dark"] * 3 + ["good"])

    result = select_sweep_setting(pairs, margin_steps=2)

    assert result.chosen.step == pairs[3][0]


def test_selection_prefers_shorter_exposure_between_equally_good_frames():
    # Two good steps that look identical to the camera; the shorter exposure must win.
    steps = fine_exposure_steps(exposure_steps_for_fps(488.0))
    long_step = ExposureStep(600, 5.0)
    short_step = ExposureStep(300, 10.0)
    pairs = [
        (steps[0], obs("too_dark")),
        (long_step, obs("good")),
        (short_step, obs("good")),
    ]

    result = select_sweep_setting(pairs, margin_steps=0)

    assert result.chosen.step == short_step


def test_selection_with_no_good_step_uses_the_best_marginal_one():
    pairs = [
        *points_for(["too_dark"] * 2),
    ]
    steps = fine_exposure_steps(exposure_steps_for_fps(488.0))
    pairs += [
        (steps[2], obs("marginal", peak=120.0, p90=70.0)),
        (steps[3], obs("marginal", peak=145.0, p90=92.0)),
        (steps[4], obs("too_bright", clipped_pct=30.0, median=230.0)),
    ]

    result = select_sweep_setting(pairs)

    assert result.status == "best_effort"
    assert result.chosen.step == steps[3]


def test_selection_with_nothing_usable_requires_lighting():
    pairs = points_for(["too_dark"] * 4)

    result = select_sweep_setting(pairs)

    assert result.status == "lighting_required"
    assert result.chosen is None
    assert len(result.points) == 4


def test_selection_ignores_unavailable_observations():
    pairs = points_for(["unavailable", "good", "unavailable"])

    result = select_sweep_setting(pairs, margin_steps=1)

    assert result.status == "selected"
    assert result.chosen.step == pairs[1][0]


def test_selection_rejects_negative_margin():
    with pytest.raises(ValueError, match="margin"):
        select_sweep_setting(points_for(["good"]), margin_steps=-1)


# --- run_exposure_sweep -----------------------------------------------------------------


def _synthetic_measure(calls):
    """Brightness grows with exposure x gain: dark -> good -> too bright."""

    def measure(step):
        calls.append(step)
        signal = step.signal
        if signal < 4000:
            return obs("too_dark")
        if signal < 12000:
            return obs("good")
        return obs("too_bright", clipped_pct=40.0, median=230.0)

    return measure


def test_sweep_stops_after_consecutive_too_bright_steps():
    calls = []
    steps = fine_exposure_steps(exposure_steps_for_fps(488.0))

    result = run_exposure_sweep(steps, _synthetic_measure(calls), stop_after_too_bright=3)

    assert result.status == "selected"
    assert len(calls) < len(steps)
    tail = [step.signal >= 12000 for step in calls]
    assert tail[-3:] == [True, True, True]
    assert sum(tail) == 3  # stopped as soon as the third consecutive too_bright step was seen


def test_sweep_selects_a_good_step_with_margin():
    steps = fine_exposure_steps(exposure_steps_for_fps(488.0))

    result = run_exposure_sweep(steps, _synthetic_measure([]))

    assert 4000 <= result.chosen.step.signal < 12000
    assert result.chosen.observation.status == "good"


def test_sweep_reports_progress_for_every_step_it_measures():
    steps = fine_exposure_steps(exposure_steps_for_fps(488.0))
    progress = []

    run_exposure_sweep(
        steps,
        _synthetic_measure([]),
        on_progress=lambda done, total, step: progress.append((done, total, step)),
    )

    assert [item[0] for item in progress] == list(range(1, len(progress) + 1))
    assert all(item[1] == len(steps) for item in progress)


def test_sweep_goes_through_the_entire_ladder_when_it_never_gets_too_bright():
    steps = fine_exposure_steps(exposure_steps_for_fps(488.0))
    calls = []

    def measure(step):
        calls.append(step)
        return obs("too_dark")

    result = run_exposure_sweep(steps, measure)

    assert len(calls) == len(steps)
    assert result.status == "lighting_required"


def test_sweep_propagates_a_measurement_failure():
    steps = fine_exposure_steps(exposure_steps_for_fps(488.0))

    def measure(_step):
        raise RuntimeError("camera went away")

    with pytest.raises(RuntimeError, match="camera went away"):
        run_exposure_sweep(steps, measure)


# --- sweep_steps_for_fps ----------------------------------------------------------------


def test_sweep_steps_never_ask_for_more_gain_than_the_sensor_has():
    steps = sweep_steps_for_fps(450.0)

    assert max(step.gain for step in steps) == SWEEP_MAX_GAIN
    assert SWEEP_MAX_GAIN == 15.9375


def test_sweep_steps_stop_at_1500us():
    steps = sweep_steps_for_fps(450.0)

    assert steps[-1].exposure_us == 1500
    assert max(step.exposure_us for step in steps) == SWEEP_MAX_EXPOSURE_US == 1500


def test_sweep_steps_extend_past_the_ladder_top_and_stay_strictly_brighter():
    steps = sweep_steps_for_fps(450.0)

    assert steps[-1].signal > exposure_steps_for_fps(450.0)[-1].signal * 0.9
    assert all(later.signal > earlier.signal for earlier, later in zip(steps, steps[1:]))
    assert max(b.signal / a.signal for a, b in zip(steps, steps[1:])) <= 1.35


def test_sweep_steps_never_exceed_the_frame_period():
    shorter = sweep_steps_for_fps(600.0)  # frame period 1667us

    assert all(step.exposure_us < 1667 for step in shorter)
    assert shorter[-1].exposure_us == 1500
    longer_period = sweep_steps_for_fps(1000.0)  # 1000us frame period
    assert all(step.exposure_us < 1000 for step in longer_period)


def test_sweep_steps_leave_the_startup_ladder_untouched():
    assert max(step.exposure_us for step in EXPOSURE_STEPS) == 1250
    assert max(step.gain for step in EXPOSURE_STEPS) == 20.0
