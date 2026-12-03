"""Known EEG-like responses and confounds for the acquisition verifier."""
from dataclasses import replace
import io
from pathlib import Path
import zipfile

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.acquisition.monitor import AcquisitionMonitor
from src.acquisition.settings import AcquisitionSettings
from src.acquisition.verification import BLOCKS, BLOCK_SECONDS, END, MARKER_PREFIX, verify_eeg
from tests.test_acquisition_workspace import FakeSource


RATE = 500
SETTINGS = replace(AcquisitionSettings(), channel_positions=("O1", "O2", "C3", "C4", "CP3", "CP4"),
                   placement_confirmed=True)


def synthetic_recording(reactive=True):
    rng = np.random.default_rng(19)
    times = np.arange(len(BLOCKS) * BLOCK_SECONDS * RATE) / RATE
    values = rng.normal(0, 2e-6, (6, len(times)))
    events = []
    for i, label in enumerate(BLOCKS):
        onset = i * BLOCK_SECONDS
        events.append({"label": MARKER_PREFIX + label, "timestamp": float(onset)})
        inside = (times >= onset) & (times < onset + BLOCK_SECONDS)
        t = times[inside]
        # O1 has repeatable reactivity; O2 has a fixed alpha-band tone in all states.
        amplitude = 18e-6 if reactive and label == "EYES_CLOSED" else 4e-6
        values[0, inside] += amplitude * np.sin(2 * np.pi * 10 * t)
        values[1, inside] += 9e-6 * np.sin(2 * np.pi * 11 * t)
        if label == "BLINK_CONTROL":
            values[2, inside] += 40e-6 * np.sin(2 * np.pi * 3 * t)
        if label == "JAW_CONTROL":
            values[2, inside] += 40e-6 * np.sin(2 * np.pi * 68 * t)
    events.append({"label": END, "timestamp": float(len(BLOCKS) * BLOCK_SECONDS)})
    return values, times, events


def test_reactivity_is_separate_from_noise_and_contact_checks():
    values, times, events = synthetic_recording()
    values[3] = 0
    values[4] += 100e-6 * np.sin(2 * np.pi * 50 * times)
    values[5] = values[4]
    report = verify_eeg(values, times, events, RATE, SETTINGS, ("O1", "O2"))
    o1, o2, c3, c4, cp3, cp4 = report["channels"]
    assert report["alpha_evidence_detected"]
    assert not report["all_channels_have_usable_quiet_windows"]
    assert o1["status"] == "REPEATABLE ALPHA DETECTED"
    assert o2["status"] == "ALPHA INCONCLUSIVE"
    assert all(c4["usable_quiet_windows_by_block"][i] == 0 for i in range(7))
    assert "Strong 50 Hz interference" in cp3["rejected_window_reasons"]
    assert "Exact duplicate channel values. Check wiring and stream mapping." in cp4["rejected_window_reasons"]
    assert c3["blink_low_frequency_ratio"] > 10
    assert c3["jaw_high_frequency_ratio"] > 10
    assert report["flagged_quiet_windows"][0]["start_seconds"] >= 2


def test_missing_response_and_broad_amplitude_change_remain_inconclusive():
    values, times, events = synthetic_recording(reactive=False)
    for event in events:
        if event["label"] == "VERIFY_EYES_CLOSED":
            start = event["timestamp"]
            values[:, (times >= start) & (times < start + BLOCK_SECONDS)] *= 3
    report = verify_eeg(values, times, events, RATE, SETTINGS, ("O1", "O2"))
    assert not report["alpha_evidence_detected"]
    assert report["all_channels_have_usable_quiet_windows"]
    assert not verify_eeg(values, times, events, RATE, SETTINGS, ())["alpha_evidence_detected"]
    with pytest.raises(ValueError, match="O/PO"):
        verify_eeg(values, times, events, RATE, SETTINGS, ("C3",))


def test_truncated_and_interrupted_recordings_have_no_positive_result():
    values, times, events = synthetic_recording()
    with pytest.raises(ValueError, match="incomplete"):
        verify_eeg(values, times, events[:-1], RATE, SETTINGS, ("O1",))
    with pytest.raises(ValueError, match="missing samples"):
        verify_eeg(values[:, :-RATE * 7], times[:-RATE * 7], events, RATE, SETTINGS, ("O1",))
    times[2000:] += .2
    with pytest.raises(ValueError, match="timestamp gap"):
        verify_eeg(values, times, events, RATE, SETTINGS, ("O1",))


def test_guided_ui_records_markers_and_preserves_original_values():
    values, times, _ = synthetic_recording()
    clock = [0.]
    source = FakeSource()
    monitor = AcquisitionMonitor(SETTINGS, source=source, clock=lambda: clock[0])
    monitor.start(background=False)
    path = Path(__file__).resolve().parents[1] / "ui" / "acquisition_app.py"
    app = AppTest.from_file(str(path)).run()
    app.radio(key="acquisition_navigation").set_value("EEG Verifier").run()
    assert any("Connect your Chords" in message.value for message in app.info)
    app.session_state.acq_monitor = monitor
    app.run()
    next(button for button in app.button if button.label == "Begin with eyes open").click().run()
    assert next(button for button in app.button if button.label == "Next block").disabled
    for index in range(len(BLOCKS)):
        clock[0] = (index + 1) * BLOCK_SECONDS
        start, end = index * BLOCK_SECONDS * RATE, int(clock[0] * RATE)
        source.chunks.append((values[:, start:end], times[start:end]))
        monitor.poll()
        app.run()
        label = "Finish and analyse" if index + 1 == len(BLOCKS) else "Next block"
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception
    report = app.session_state.eeg_verification["report"]
    assert report["alpha_evidence_detected"]
    with zipfile.ZipFile(io.BytesIO(monitor.export(report))) as archive:
        assert "eeg_verification.json" in archive.namelist()
        with np.load(io.BytesIO(archive.read("recording.npz")), allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["eeg"], values)
            np.testing.assert_array_equal(saved["timestamps"], times)
    monitor.stop()
