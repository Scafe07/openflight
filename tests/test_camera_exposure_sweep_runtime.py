"""Runtime tests for the exposure sweep and the saved-sweep startup path."""

import json
import threading
import time

import numpy as np
import pytest

from openflight.camera.auto_exposure import REFINE_MAX_STEPS, AutoExposurePolicy
from openflight.camera.capture_runtime import CameraCaptureRuntime, CameraCaptureSettings
from openflight.camera.triggered_buffer import CameraFrame

MODE = {"width": 320, "height": 200, "fps": 488.0}


class FakeCamera:
    """Records control changes."""

    def __init__(self):
        self.controls = []

    def set_controls(self, controls):
        self.controls.append(controls)


def scene_image(exposure_us, gain, *, dim=False):
    """A scene whose brightness grows with exposure x gain.

    Good (strictly) from a signal of about 9,300 up to about 17,500; too bright above that.
    With ``dim`` the scene never gets bright enough to be good.
    """
    signal = exposure_us * gain
    background = min(255.0, 0.0108 * signal)
    ball = min(255.0, 0.0235 * signal)
    if dim:
        background, ball = min(background, 60.0), min(ball, 140.0)
    image = np.full((200, 320), round(background), dtype=np.uint8)
    yy, xx = np.mgrid[:200, :320]
    image[(xx - 160) ** 2 + (yy - 130) ** 2 <= 8 * 8] = round(ball)
    return image


def write_state(path, *, source=None, exposure_us=650, gain=15.0, **mode):
    payload = {"version": 1, **(mode or MODE), "exposure_us": exposure_us, "gain": gain}
    if source is not None:
        payload["source"] = source
    path.write_text(json.dumps(payload), encoding="utf-8")


def make_runtime(tmp_path, *, state_path=None, exposure_us=250, gain=4.0, **settings):
    runtime = CameraCaptureRuntime(
        output_dir=tmp_path,
        settings=CameraCaptureSettings(
            **MODE,
            exposure_us=exposure_us,
            gain=gain,
            auto_exposure_state_path=state_path,
            **settings,
        ),
    )
    runtime._camera = FakeCamera()
    runtime._running = True
    runtime._sweep_settle_s = 0.0
    return runtime


def add_frame(runtime, image, index=1, *, exposure_us=500, gain=12.0):
    runtime._ring.add_frame(
        CameraFrame(
            image=image,
            sensor_timestamp_ns=index,
            host_timestamp_ns=index + 1,
            exposure_us=exposure_us,
            analogue_gain=gain,
        )
    )


def patch_scene(runtime, monkeypatch, **scene):
    """Make every sweep measurement see the scene at the camera's current controls."""

    def collect(count):
        return [
            scene_image(runtime.settings.exposure_us, runtime.settings.gain, **scene)
            for _ in range(count)
        ]

    monkeypatch.setattr(runtime, "_collect_sweep_frames", collect)


# --- startup policy depends on how the saved setting was found --------------------------


def test_saved_sweep_setting_is_restored_and_only_verified_at_startup(tmp_path):
    state_path = tmp_path / "camera-exposure.json"
    write_state(state_path, source="sweep")

    runtime = make_runtime(tmp_path, state_path=state_path)

    assert (runtime.settings.exposure_us, runtime.settings.gain) == (650, 15.0)
    assert runtime._auto_exposure_policy.refine_max_steps == 0


@pytest.mark.parametrize("source", [None, "ladder"])
def test_saved_ladder_setting_still_gets_full_startup_refinement(tmp_path, source):
    state_path = tmp_path / "camera-exposure.json"
    write_state(state_path, source=source)

    runtime = make_runtime(tmp_path, state_path=state_path)

    assert runtime._auto_exposure_policy.refine_max_steps == REFINE_MAX_STEPS


def test_saved_sweep_from_a_different_camera_mode_is_ignored(tmp_path):
    state_path = tmp_path / "camera-exposure.json"
    write_state(state_path, source="sweep", width=640, height=400, fps=300.0)

    runtime = make_runtime(tmp_path, state_path=state_path)

    assert (runtime.settings.exposure_us, runtime.settings.gain) == (250, 4.0)
    assert runtime._auto_exposure_policy.refine_max_steps == REFINE_MAX_STEPS


def test_saved_sweep_setting_is_kept_when_the_startup_check_is_acceptable(tmp_path):
    state_path = tmp_path / "camera-exposure.json"
    write_state(state_path, source="sweep", exposure_us=650, gain=15.0)
    runtime = make_runtime(tmp_path, state_path=state_path)
    add_frame(runtime, scene_image(650, 15.0))

    decision = runtime._run_auto_exposure_cycle()

    assert decision.status == "ready"
    assert runtime._camera.controls == []  # nothing was changed
    assert json.loads(state_path.read_text())["source"] == "sweep"


def test_saved_sweep_setting_falls_back_to_the_ladder_when_lighting_changed(tmp_path):
    state_path = tmp_path / "camera-exposure.json"
    write_state(state_path, source="sweep", exposure_us=650, gain=15.0)
    runtime = make_runtime(tmp_path, state_path=state_path)
    add_frame(runtime, np.full((200, 320), 18, dtype=np.uint8))  # far too dark now

    first = runtime._run_auto_exposure_cycle()

    assert first.status == "adjusting"
    assert runtime._camera.controls  # the ladder moved the camera
    assert runtime.settings.exposure_us * runtime.settings.gain > 650 * 15.0

    # The ladder then finds a good setting: it is saved as a ladder result, not a sweep result.
    add_frame(runtime, scene_image(900, 15.0), index=2)  # a good frame at the new brightness
    second = runtime._run_auto_exposure_cycle()
    assert second.status == "ready"
    assert json.loads(state_path.read_text())["source"] == "ladder"


def test_ladder_result_is_saved_with_the_ladder_source(tmp_path):
    state_path = tmp_path / "camera-exposure.json"
    runtime = make_runtime(tmp_path, state_path=state_path, exposure_us=700, gain=15.0)
    runtime._auto_exposure_policy = AutoExposurePolicy(fps=488.0, refine_max_steps=0)
    add_frame(runtime, scene_image(700, 15.0))

    decision = runtime._run_auto_exposure_cycle()

    assert decision.status == "ready"
    assert json.loads(state_path.read_text(encoding="utf-8"))["source"] == "ladder"


# --- the sweep itself ------------------------------------------------------------------


def test_sweep_applies_the_best_setting_saves_it_and_marks_analysis_ready(tmp_path, monkeypatch):
    state_path = tmp_path / "camera-exposure.json"
    runtime = make_runtime(tmp_path, state_path=state_path)
    patch_scene(runtime, monkeypatch)

    runtime._run_exposure_sweep()

    signal = runtime.settings.exposure_us * runtime.settings.gain
    assert 9300 <= signal <= 17500
    assert runtime._camera.controls[-1] == {
        "ExposureTime": runtime.settings.exposure_us,
        "AnalogueGain": runtime.settings.gain,
    }
    status = runtime.auto_exposure_status()
    assert status["status"] == "ready"
    assert status["analysis_eligible"] is True
    assert status["observation"]["status"] == "good"
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["source"] == "sweep"
    assert (saved["exposure_us"], saved["gain"]) == (
        runtime.settings.exposure_us,
        runtime.settings.gain,
    )
    assert saved["width"] == 320


def test_sweep_prefers_a_short_exposure_at_the_required_brightness(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path, state_path=tmp_path / "state.json")
    patch_scene(runtime, monkeypatch)

    runtime._run_exposure_sweep()

    # Anything good needs a signal above ~9,300; the ladder reaches that with exposure <= 800us.
    assert runtime.settings.exposure_us <= 900


def test_sweep_stops_measuring_once_the_scene_is_too_bright(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path, state_path=tmp_path / "state.json")

    def collect(count):
        signal = runtime.settings.exposure_us * runtime.settings.gain
        image = (
            np.full((200, 320), 255, dtype=np.uint8)
            if signal >= 5000
            else scene_image(runtime.settings.exposure_us, runtime.settings.gain)
        )
        return [image] * count

    monkeypatch.setattr(runtime, "_collect_sweep_frames", collect)

    runtime._run_exposure_sweep()

    # The fine ladder has 49 steps. Everything from a signal of 5,000 is blown out, so the sweep
    # stops three steps in rather than walking to the end (plus one final apply of the choice).
    assert len(runtime._camera.controls) <= 38
    assert not (tmp_path / "state.json").exists()  # nothing good was found, so nothing is saved


def test_sweep_in_a_dark_room_requires_lighting_and_saves_nothing(tmp_path, monkeypatch):
    state_path = tmp_path / "camera-exposure.json"
    runtime = make_runtime(tmp_path, state_path=state_path)
    monkeypatch.setattr(
        runtime,
        "_collect_sweep_frames",
        lambda count: [np.zeros((200, 320), dtype=np.uint8) for _ in range(count)],
    )

    runtime._run_exposure_sweep()

    status = runtime.auto_exposure_status()
    assert status["status"] == "lighting_required"
    assert status["analysis_eligible"] is False
    assert not state_path.exists()


def test_sweep_with_only_a_marginal_scene_is_used_but_not_saved(tmp_path, monkeypatch):
    state_path = tmp_path / "camera-exposure.json"
    runtime = make_runtime(tmp_path, state_path=state_path)
    patch_scene(runtime, monkeypatch, dim=True)

    runtime._run_exposure_sweep()

    status = runtime.auto_exposure_status()
    assert status["status"] == "ready"
    assert status["analysis_eligible"] is True
    assert status["observation"]["status"] == "marginal"
    assert not state_path.exists()


def test_sweep_keeps_analysis_ineligible_while_it_is_running(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path, state_path=tmp_path / "state.json")
    seen = []

    def collect(count):
        seen.append(runtime.auto_exposure_status())
        return [scene_image(runtime.settings.exposure_us, runtime.settings.gain)] * count

    monkeypatch.setattr(runtime, "_collect_sweep_frames", collect)

    runtime._run_exposure_sweep()

    assert seen
    assert all(status["analysis_eligible"] is False for status in seen[1:])
    assert any("sweep" in status["message"].lower() for status in seen[1:])


def test_sweep_waits_for_an_in_progress_capture_before_changing_controls(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path, state_path=tmp_path / "state.json")
    patch_scene(runtime, monkeypatch)
    runtime._ring._capturing = True  # a shot's post-impact tail is still being collected
    changed = threading.Event()
    original = runtime.update_image_controls

    def spy(**kwargs):
        changed.set()
        return original(**kwargs)

    monkeypatch.setattr(runtime, "update_image_controls", spy)
    thread = threading.Thread(target=runtime._run_exposure_sweep)
    thread.start()

    time.sleep(0.1)
    assert not changed.is_set()
    runtime._ring._capturing = False
    thread.join(timeout=5)

    assert changed.is_set()


def test_sweep_stops_when_the_camera_is_stopped(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path, state_path=tmp_path / "state.json")
    patch_scene(runtime, monkeypatch)
    runtime._sweep_settle_s = 1.0
    runtime._auto_exposure_stop.set()

    with pytest.raises(RuntimeError, match="stopped"):
        runtime._run_exposure_sweep()


# --- startup wiring --------------------------------------------------------------------


def test_sweep_flag_runs_the_sweep_instead_of_the_ladder(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path, exposure_sweep_on_start=True)
    calls = []
    monkeypatch.setattr(runtime, "_run_exposure_sweep", lambda: calls.append("sweep"))
    monkeypatch.setattr(runtime, "_auto_exposure_loop", lambda: calls.append("ladder"))

    runtime._start_auto_exposure()

    assert calls == ["sweep"]


def test_without_the_sweep_flag_startup_uses_the_ladder(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path)
    calls = []
    monkeypatch.setattr(runtime, "_run_exposure_sweep", lambda: calls.append("sweep"))
    monkeypatch.setattr(runtime, "_auto_exposure_loop", lambda: calls.append("ladder"))

    runtime._start_auto_exposure()

    assert calls == ["ladder"]


def test_failed_sweep_falls_back_to_the_ladder(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path, exposure_sweep_on_start=True)
    calls = []

    def broken():
        raise RuntimeError("sweep exploded")

    monkeypatch.setattr(runtime, "_run_exposure_sweep", broken)
    monkeypatch.setattr(runtime, "_auto_exposure_loop", lambda: calls.append("ladder"))

    runtime._start_auto_exposure()

    assert calls == ["ladder"]


# --- frame collection ------------------------------------------------------------------


def test_collect_sweep_frames_returns_distinct_new_frames(tmp_path):
    runtime = make_runtime(tmp_path)
    stop = threading.Event()

    def producer():
        index = 1
        while not stop.is_set():
            add_frame(runtime, np.full((4, 4), index % 250, dtype=np.uint8), index=index)
            index += 1
            time.sleep(0.002)

    thread = threading.Thread(target=producer)
    thread.start()
    try:
        frames = runtime._collect_sweep_frames(5)
    finally:
        stop.set()
        thread.join()

    assert len(frames) == 5
    assert len({int(frame[0, 0]) for frame in frames}) == 5


def test_collect_sweep_frames_gives_up_when_no_new_frames_arrive(tmp_path):
    runtime = make_runtime(tmp_path)
    runtime._sweep_frame_timeout_s = 0.05
    add_frame(runtime, np.zeros((4, 4), dtype=np.uint8))

    frames = runtime._collect_sweep_frames(5)

    assert len(frames) == 1
