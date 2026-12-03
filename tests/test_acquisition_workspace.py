"""Quality, original-data integrity, configuration and new UI behaviour."""
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import threading
import zipfile
import numpy as np
import pytest
from scipy.signal import welch
from src.acquisition.settings import AcquisitionSettings, PRESETS
from src.acquisition.quality import assess_quality
from src.acquisition.monitor import AcquisitionMonitor, ContinuousFilter, read_recording
from src.acquisition.calibration_job import CalibrationJob

ROOT = Path(__file__).resolve().parents[1]


def configured(**kw):
    return replace(AcquisitionSettings(), placement_confirmed=True, input_unit="V", units_confirmed=True, **kw).validate()


def recording(seconds=4, rate=500):
    t = np.arange(int(seconds * rate)) / rate
    rng = np.random.default_rng(71)
    x = np.asarray([20e-6 * np.sin(2 * np.pi * (9 + i) * t) for i in range(6)])
    return x + rng.normal(0, .2e-6, x.shape), t


def test_settings_roundtrip_and_frozen_separation():
    s = AcquisitionSettings()
    assert AcquisitionSettings.from_json(s.to_json()) == s
    frozen = (ROOT / "configs/phase1_config.yaml").read_text()
    assert "filter: [8, 30]" in frozen and "CSP" not in s.to_json()


@pytest.mark.parametrize("changes", [
    {"expected_rate": 0}, {"expected_rate": float("nan")}, {"filter_order": 0},
    {"preset": "Custom", "low_hz": 40, "high_hz": 10},
    {"preset": "Custom", "high_hz": 250}, {"channel_positions": ("C3",) * 6},
    {"adc_min": 0}, {"adc_min": 10, "adc_max": 0},
    {"subject_id": "../bad"}, {"session_id": "CON"},
    {"line_hz": 51}, {"notch_hz": 55}, {"units_confirmed": "true"},
    {"trials_per_class": 0}, {"expected_channels": True}, {"imagery_seconds": 1},
])
def test_invalid_settings(changes):
    with pytest.raises(ValueError):
        replace(AcquisitionSettings(), **changes).validate()


def test_profile_rejects_unrecognised_fields_and_oversize():
    for text in ['{"model_path":"other.joblib"}', '[]', ' ' * 64001]:
        with pytest.raises(ValueError):
            AcquisitionSettings.from_json(text)


def test_causal_filter_preserves_state_and_original_values():
    raw, _ = recording()
    original = raw.copy()
    s = configured(notch_hz=50)
    expected = ContinuousFilter(s, 500).apply(raw)
    live = ContinuousFilter(s, 500)
    chunks = [live.apply(x) for x in np.array_split(raw, [17, 241, 877], axis=1)]
    np.testing.assert_allclose(np.concatenate(chunks, axis=1), expected, atol=1e-18)
    np.testing.assert_array_equal(raw, original)


def test_filter_attenuates_out_of_band_and_raw_mode_is_exact():
    t = np.arange(3000) / 500
    raw = (np.sin(2 * np.pi * 12 * t) + np.sin(2 * np.pi * 80 * t))[None].repeat(6, axis=0)
    filtered = ContinuousFilter(configured(), 500).apply(raw)
    f, p = welch(filtered[0, 1000:], 500, nperseg=1000)
    assert p[np.argmin(abs(f - 12))] > 1000 * p[np.argmin(abs(f - 80))]
    s = replace(configured(), preset="Original samples · no software filter", low_hz=None, high_hz=None)
    np.testing.assert_array_equal(ContinuousFilter(s, 500).apply(raw), raw)


def test_quality_flags_interference_flat_and_amplitude():
    x, t = recording()
    s = configured()
    assert assess_quality(x, t, 500, s)["passes_configured_checks"]
    x[0] = 0
    x[1] += 150e-6 * np.sin(2 * np.pi * 50 * t)
    report = assess_quality(x, t, 500, s)
    assert report["channels"][0]["status"] == "REJECT"
    assert any("50 Hz" in reason for reason in report["channels"][1]["reasons"])
    assert not report["passes_configured_checks"]


def test_no_false_units_impedance_or_authenticity_claim():
    x, t = recording()
    report = assess_quality(x * 1e6, t, 500, AcquisitionSettings())
    assert not report["passes_configured_checks"]
    assert all(c["peak_to_peak_uv"] is None for c in report["channels"])
    assert all("Incoming units not confirmed" in c["reasons"] for c in report["channels"])
    assert "impedance" not in json.dumps(report["channels"])


def test_gaps_missing_timestamps_short_clipping_and_nan():
    x, t = recording()
    bad_t = t.copy(); bad_t[500:] += .1
    assert assess_quality(x, bad_t, 500, configured())["timestamp_gaps"] == 1
    assert not assess_quality(x, [], 500, configured())["passes_configured_checks"]
    assert assess_quality(x[:, :100], t[:100], 500, configured())["channels"][0]["status"] == "INSUFFICIENT DATA"
    s = replace(configured(), input_unit="ADC counts", adc_min=0, adc_max=4095)
    counts = 2000 + x * 1e6; counts[2, 500] = 4095
    assert assess_quality(counts, t, 500, s)["channels"][2]["status"] == "REJECT"
    x[3, 10] = np.nan
    assert assess_quality(x, t, 500, configured())["channels"][3]["status"] == "REJECT"


class FakeSource:
    def __init__(self, chunks=None, rate=500):
        self.sampling_rate = rate
        self.channel_names = tuple(f"CH{i}" for i in range(1, 7))
        self.channel_units = ("V",) * 6
        self.chunks = list(chunks or [])
        self.last_timestamps = np.array([])
        self.stopped = False
    def start(self): self.stopped = False
    def stop(self): self.stopped = True
    def discard_pending(self): pass
    def get_samples(self):
        if not self.chunks:
            raise TimeoutError("LSL stream timeout: no samples received.")
        value = self.chunks.pop(0)
        if isinstance(value, Exception): raise value
        x, self.last_timestamps = value
        return x
    def get_window(self, seconds):
        x, t = recording(seconds, self.sampling_rate)
        self.last_timestamps = t + getattr(self, "offset", 0)
        self.offset = self.last_timestamps[-1] + 1 / self.sampling_rate
        return x


def test_monitor_export_preserves_originals_and_marks_events():
    x, t = recording()
    source = FakeSource([(x, t)])
    m = AcquisitionMonitor(configured(), source, clock=lambda: 1.5)
    m.start(background=False); m.start_recording(); m.poll()
    m.add_marker("BLINK")
    m.recording = False
    output = m.export()
    with zipfile.ZipFile(io.BytesIO(output)) as z:
        with np.load(io.BytesIO(z.read("recording.npz")), allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["eeg"], x)
            np.testing.assert_array_equal(saved["timestamps"], t)
        meta = json.loads(z.read("metadata.json"))
        assert meta["events"][-1]["label"] == "BLINK"
        assert meta["channel_names"][0] == "CH1"
        assert meta["declared_positions"][0] == "FC3"
        assert not np.array_equal(m.filtered, x)
    m.stop()


def test_monitor_rejects_rate_mismatch_and_cross_chunk_gap():
    m = AcquisitionMonitor(configured(), FakeSource(rate=160))
    with pytest.raises(ValueError, match="does not reprogram hardware"):
        m.start(background=False)
    x, t = recording()
    m = AcquisitionMonitor(configured(), FakeSource([(x, t), (x, t + 10)]))
    m.start(background=False); m.poll(); m.poll()
    assert not m.connected and "between chunks" in m.error


def test_diagnostic_limit_and_timeout_fail_closed():
    x, t = recording(6)
    source = FakeSource([(x, t), TimeoutError("samples stopped arriving")])
    m = AcquisitionMonitor(configured(max_record_seconds=5), source, clock=lambda: 0)
    m.start(background=False); m.start_recording(); m.poll()
    assert not m.recording and m.recorded_samples == 2500
    m.poll()
    assert not m.connected and source.stopped
    assert json.loads(zipfile.ZipFile(io.BytesIO(m.export())).read("metadata.json"))["incomplete_or_interrupted"]


def test_npz_and_csv_review_does_not_guess_timestamps_or_scale():
    x, t = recording()
    data = io.BytesIO()
    np.savez_compressed(data, eeg=x, timestamps=t, sampling_rate=500, channel_names=[f"CH{i}" for i in range(6)])
    loaded, stamps, rate, _, _ = read_recording(data.getvalue(), ".npz", configured())
    np.testing.assert_array_equal(loaded, x)
    csv = "Counter," + ",".join(f"CH{i}" for i in range(6)) + "\n0,1,2,3,4,5,6\n2,2,3,4,5,6,7\n"
    loaded, stamps, _, names, meta = read_recording(csv.encode(), ".csv", configured())
    assert loaded.shape == (6, 2) and not len(stamps) and "Counter" not in names
    assert meta["counter_discontinuities"] == 1


class FakePairedSource(FakeSource):
    def __init__(self, problem=None):
        super().__init__()
        self.attempts = 0
        self.problem = problem

    def clock(self):
        return 10.0 * (self.attempts + 1)

    def get_cued_windows(self, cue, rest_count, imagery_count, cancel_event):
        self.attempts += 1
        rest, _ = recording(rest_count / self.sampling_rate, self.sampling_rate)
        imagery, _ = recording(imagery_count / self.sampling_rate, self.sampling_rate)
        rt = cue + np.arange(-rest_count, 0) / self.sampling_rate
        it = cue + np.arange(imagery_count) / self.sampling_rate
        error = None
        if self.attempts == 1:
            if self.problem == "flat rest":
                rest[2] = 0
            elif self.problem == "disconnect":
                imagery, it, error = imagery[:, :100], it[:100], "LSL disconnected"
        return (rest, rt), (imagery, it), error


def test_calibration_reuses_runner_balances_and_stores_quality():
    s = configured(trials_per_class=1, rest_seconds=.2, imagery_seconds=2, quality_seconds=2)
    with tempfile.TemporaryDirectory() as folder:
        job = CalibrationJob(s, folder, FakePairedSource())
        # No artificial hardware is used by the UI: this source is test-only.
        job.start(); job.thread.join(12)
        assert not job.running and job.state == "complete", job.error
        path = Path(folder) / s.subject_id / s.session_id
        labels = [str(np.load(p, allow_pickle=False)["label"]) for p in path.glob("trial*.npz")]
        assert sorted(labels) == ["LEFT", "RIGHT"]
        for file in path.glob("trial*.npz"):
            with np.load(file, allow_pickle=False) as saved:
                meta = json.loads(str(saved["metadata_json"]))
                assert saved["rest_eeg"].shape == (6, 100)
                assert saved["eeg"].shape == (6, 1000)
                assert saved["rest_timestamps"][-1] < meta["cue_lsl_timestamp"] <= saved["timestamps"][0]
                assert set(meta["quality_by_phase"]) == {"rest", "imagery"}
        assert len(json.loads((path / "acquisition_quality.json").read_text())["trial_quality"]) == 2
        with pytest.raises(FileExistsError): CalibrationJob(s, folder, FakePairedSource()).start()


@pytest.mark.parametrize("problem", ["flat rest", "disconnect"])
def test_calibration_pauses_and_repeats_only_rejected_attempt(problem):
    import time
    with tempfile.TemporaryDirectory() as folder:
        with pytest.raises(ValueError, match="Confirm"):
            CalibrationJob(AcquisitionSettings(), folder, FakePairedSource()).start()
        source = FakePairedSource(problem)
        s = configured(trials_per_class=1, rest_seconds=.2, imagery_seconds=2, quality_seconds=2)
        job = CalibrationJob(s, folder, source)
        job.start()
        try:
            deadline = time.monotonic() + 5
            while job.running and job.state != "awaiting retry" and time.monotonic() < deadline:
                time.sleep(.01)
            assert job.state == "awaiting retry", job.error
            pending = job.pending_retry
            path = Path(folder) / s.subject_id / s.session_id
            rejected = path / "rejected" / pending["file"]
            assert not list(path.glob("trial*.npz"))
            with np.load(rejected, allow_pickle=False) as saved:
                meta = json.loads(str(saved["metadata_json"]))
                assert not meta["accepted_trial"] and meta["attempt"] == 1
                assert saved["rest_eeg"].shape == (6, 100)
                if problem == "flat rest":
                    assert not saved["rest_eeg"][2].any()
                    assert not meta["quality_by_phase"]["rest"]["passes_configured_checks"]
                else:
                    assert saved["eeg"].shape == (6, 100)
                    assert meta["capture_error"] == "LSL disconnected"
            original = rejected.read_bytes()
            job.request_repeat()
            job.thread.join(8)
            assert job.state == "complete", job.error
            assert source.attempts == 3
            assert rejected.read_bytes() == original
            accepted = [json.loads(file.with_suffix(".json").read_text()) for file in job.paths]
            assert [(r["trial_id"], r["attempt"]) for r in accepted] == [(1, 2), (2, 1)]
            assert accepted[0]["label"] == pending["label"]
            assert len((path / "manifest.csv").read_text().splitlines()) == 3
            assert json.loads((path / "session.json").read_text())["rejected_attempts"] == 1
        finally:
            if job.running:
                job.request_stop()
                job.thread.join(4)


def test_new_ui_navigation_settings_and_no_hardware_state():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "ui/acquisition_app.py"), default_timeout=20).run()
    assert not app.exception
    assert app.button(key="acq_preview_toggle").label == "Preview demo"
    app.button(key="acq_preview_toggle").click().run()
    assert app.session_state.acq_preview and app.button(key="acq_preview_toggle").label == "Exit demo"
    assert "acq_monitor" not in app.session_state
    app.button(key="acq_preview_toggle").click().run()
    app.radio(key="acquisition_navigation").set_value("Acquisition Setup").run()
    assert app.number_input(key="acq_rate").value == 500
    assert app.selectbox(key="acq_preset").value == AcquisitionSettings().preset
    app.selectbox(key="acq_preset").set_value("Research · 12–30 Hz").run()
    app.button(key="acq_apply").click().run()
    assert app.session_state.acq_settings.low_hz == 12
    app.radio(key="acquisition_navigation").set_value("Signal Quality").run()
    assert app.button(key="acq_disconnect").disabled
    app.radio(key="acquisition_navigation").set_value("Record & Review").run()
    assert app.button(key="acq_record").disabled
    app.radio(key="acquisition_navigation").set_value("Calibration Setup").run()
    assert app.button(key="acq_start_calibration").disabled
    app.radio(key="acquisition_navigation").set_value("Profiles & Guide").run()
    assert not app.exception


def test_ui_invalid_configuration_is_not_applied():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "ui/acquisition_app.py"), default_timeout=20).run()
    app.radio(key="acquisition_navigation").set_value("Acquisition Setup").run()
    app.text_input(key="acq_positions").set_value("C3, C3").run()
    app.button(key="acq_apply").click().run()
    assert app.error and app.session_state.acq_settings == AcquisitionSettings()
    assert not app.exception


def test_calibration_ui_flags_then_repeats_a_manually_rejected_attempt(tmp_path):
    from streamlit.testing.v1 import AppTest

    entered, release = threading.Event(), threading.Event()

    class PausedSource(FakePairedSource):
        def get_cued_windows(self, *args):
            if not self.attempts:
                entered.set()
                if not release.wait(15):
                    raise TimeoutError("Test did not release the first capture")
            return super().get_cued_windows(*args)

    app = AppTest.from_file(str(ROOT / "ui/acquisition_app.py"), default_timeout=20).run()
    app.radio(key="acquisition_navigation").set_value("Calibration Setup").run()
    s = configured(trials_per_class=1, rest_seconds=.2, imagery_seconds=2, quality_seconds=2)
    job = CalibrationJob(s, tmp_path, PausedSource())
    app.session_state.acq_job = job
    job.start()
    try:
        assert entered.wait(5)
        app.run()
        app.button(key="acq_flag_1_1").click().run()
        assert any("Flagged." in message.value for message in app.info)
        release.set()
        job.thread.join(.5)
        assert job.state == "awaiting retry", job.error
        app.run()
        assert any("needs a repeat" in message.value for message in app.warning)
        app.button(key="acq_repeat").click().run()
        job.thread.join(5)
        assert job.state == "complete" and len(job.paths) == 2
        assert not app.exception
    finally:
        release.set()
        if job.running:
            job.request_stop()
            job.thread.join(5)
