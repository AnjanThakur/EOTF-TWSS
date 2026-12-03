"""Explicit synthetic publisher: exercises LSL -> monitor -> original-data export."""
from dataclasses import replace
import io
import json
import threading
import time
import uuid
import zipfile
import numpy as np
import pylsl
from src.acquisition.beast_stream import BeastStreamer
from src.acquisition.calibration import CalibrationRunner
from src.acquisition.monitor import AcquisitionMonitor
from src.acquisition.settings import AcquisitionSettings


def test_calibration_stores_contiguous_lsl_samples_around_the_cue(tmp_path):
    name = "TWSS paired calibration MOCK " + uuid.uuid4().hex
    rate = 100
    info = pylsl.StreamInfo(name, "EEG", 6, rate, "float32", name)
    outlet = pylsl.StreamOutlet(info)
    source = BeastStreamer(stream_name=name, source_id=name, resolve_timeout=3)
    stop = threading.Event()

    def publish():
        origin = pylsl.local_clock()
        offset = 0
        while not stop.is_set():
            point = origin + (offset + 9) / rate
            if stop.wait(max(0, point - pylsl.local_clock())):
                break
            samples = (np.arange(offset, offset + 10)[:, None] + np.arange(6))
            outlet.push_chunk(samples.tolist(), timestamp=point)
            offset += 10

    thread = threading.Thread(target=publish, daemon=True)
    thread.start()
    try:
        runner = CalibrationRunner(source, "P001", "mock", 1, labels=("LEFT",), output_root=tmp_path,
                                   rest_duration=.5, imagery_duration=.6, capture_rest=True)
        path, = runner.run()
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata_json"]))
            cue = metadata["cue_lsl_timestamp"]
            assert saved["rest_eeg"].shape == (6, 50)
            assert saved["eeg"].shape == (6, 60)
            assert saved["rest_timestamps"][-1] < cue <= saved["timestamps"][0]
            combined = np.concatenate((saved["rest_eeg"], saved["eeg"]), axis=1)
            np.testing.assert_array_equal(np.diff(combined, axis=1), 1)
    finally:
        stop.set()
        thread.join(2)
        source.stop()


def test_mock_lsl_recording_background_collection_and_disconnection():
    name = "TWSS quality integration MOCK " + uuid.uuid4().hex
    info = pylsl.StreamInfo(name, "EEG", 6, 500, "float32", name)
    channels = info.desc().append_child("channels")
    for i in range(6):
        c = channels.append_child("channel")
        c.append_child_value("label", f"CH{i + 1}")
        c.append_child_value("unit", "V")
    outlet = pylsl.StreamOutlet(info)
    source = BeastStreamer(stream_name=name, source_id=name, sample_timeout=.7, resolve_timeout=3)
    settings = replace(AcquisitionSettings(), stream_name=name, source_id=name,
                       placement_confirmed=True, input_unit="V", units_confirmed=True)
    monitor = AcquisitionMonitor(settings, source)
    published, stop = [], threading.Event()
    def publish():
        origin = pylsl.local_clock()
        offset = 0
        while not stop.is_set():
            t = np.arange(offset, offset + 25) / 500
            samples = np.asarray([20e-6 * np.sin(2 * np.pi * (9 + i) * t) for i in range(6)], dtype=np.float32)
            stop.wait(max(0, origin + (offset + 25) / 500 - pylsl.local_clock()))
            if stop.is_set():
                break
            outlet.push_chunk(samples.T.tolist(), timestamp=origin + (offset + 24) / 500)
            published.append(samples)
            offset += 25
    thread = threading.Thread(target=publish, daemon=True)
    try:
        monitor.start()
        monitor.start_recording()
        thread.start()
        # Do not call poll: background collection must work without UI redraws.
        deadline = time.monotonic() + 7
        while monitor.recorded_samples < 1600 and time.monotonic() < deadline and monitor.connected:
            time.sleep(.05)
        assert monitor.connected, monitor.error
        assert monitor.recorded_samples >= 1600
        assert monitor.quality()["passes_configured_checks"]
        monitor.add_marker("EYES_CLOSED")
        monitor.finish_recording()
        with zipfile.ZipFile(io.BytesIO(monitor.export())) as z:
            with np.load(io.BytesIO(z.read("recording.npz")), allow_pickle=False) as saved:
                expected = np.concatenate(published, axis=1)[:, :saved["eeg"].shape[1]]
                np.testing.assert_array_equal(saved["eeg"], expected)
                assert np.all(np.diff(saved["timestamps"]) > 0)
            assert json.loads(z.read("events.json"))[-1]["label"] == "EYES_CLOSED"
        stop.set(); thread.join(2)
        deadline = time.monotonic() + 4
        while monitor.connected and time.monotonic() < deadline:
            time.sleep(.1)
        assert not monitor.connected and "stopped arriving" in monitor.error
    finally:
        stop.set()
        if thread.is_alive():
            thread.join(2)
        monitor.stop()
