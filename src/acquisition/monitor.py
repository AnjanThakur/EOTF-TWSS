"""Shared streaming/filtering/diagnostic-export orchestration for the UI."""
from dataclasses import asdict
from datetime import datetime, timezone
import io
import json
import time
import threading
import zipfile
import numpy as np
from scipy.signal import butter, iirnotch, tf2sos, sosfilt, sosfilt_zi
from .beast_stream import BeastStreamer, _pylsl
from .quality import assess_quality
from .settings import AcquisitionSettings


class ContinuousFilter:
    """Causal display filter. Keeps state across chunks; never filters stored originals."""
    def __init__(self, settings, rate):
        settings.validate(rate)
        sections = []
        if settings.notch_hz:
            sections.append(tf2sos(*iirnotch(settings.notch_hz, 30, fs=rate)))
        lo, hi = settings.low_hz, settings.high_hz
        if lo is not None or hi is not None:
            limits, kind = ([lo, hi], "bandpass") if lo is not None and hi is not None else (lo or hi, "highpass" if lo is not None else "lowpass")
            sections.append(butter(settings.filter_order, limits, btype=kind, fs=rate, output="sos"))
        self.sos = np.vstack(sections) if sections else None
        self.state = None

    def apply(self, samples):
        if not np.isfinite(samples).all():
            raise ValueError("Cannot filter non-finite samples.")
        if self.sos is None:
            return samples.copy()
        if not samples.shape[1]:
            return samples.copy()
        if self.state is None:
            self.state = sosfilt_zi(self.sos)[:, None, :] * samples[None, :, :1]
        output, self.state = sosfilt(self.sos, samples, axis=1, zi=self.state)
        return output


class AcquisitionMonitor:
    def __init__(self, settings, source=None, clock=None):
        self.settings = settings.validate()
        self.source = source or BeastStreamer(stream_name=settings.stream_name or None,
                                             stream_type=settings.stream_type or None,
                                             source_id=settings.source_id or None,
                                             expected_channels=settings.expected_channels)
        self.clock = clock or (lambda: _pylsl().local_clock())
        self.connected = False
        self.raw = np.empty((settings.expected_channels, 0))
        self.filtered = self.raw.copy()
        self.timestamps = np.array([])
        self.recording = False
        self.recorded_chunks, self.recorded_times, self.events = [], [], []
        self.recorded_samples = 0
        self.error = ""
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._worker = None
        self._heartbeat = time.monotonic()

    def start(self, background=True):
        try:
            self.source.start()
            self.rate = float(self.source.sampling_rate)
            self.settings.validate(self.rate)
            if not np.isclose(self.rate, self.settings.expected_rate):
                raise ValueError(f"Stream reports {self.rate:g} Hz; expected {self.settings.expected_rate:g} Hz. Change the expectation after verifying the source. This control does not reprogram hardware.")
            if len(self.source.channel_names) != self.settings.expected_channels:
                raise ValueError("Source channel count differs from configured count.")
            self.filter = ContinuousFilter(self.settings, self.rate)
            self.connected = True
            if background:
                self._stop.clear()
                self._worker = threading.Thread(target=self._collect, name="twss-monitor", daemon=True)
                self._worker.start()
        except Exception:
            self.source.stop()
            raise

    def stop(self):
        self._stop.set()
        with self._lock:
            self.recording = False
            self.connected = False
            self.source.stop()

    def touch(self):
        self._heartbeat = time.monotonic()

    def _collect(self):
        # Recording does not depend on Streamlit redraws or which menu is open.
        while not self._stop.wait(.1):
            if time.monotonic() - self._heartbeat > 300:
                self.error = "Closed after five minutes without UI activity. Any captured clip remains available."
                self.stop()
                return
            self.poll()

    def snapshot(self):
        with self._lock:
            return self.raw.copy(), self.filtered.copy(), self.timestamps.copy()

    def poll(self):
        with self._lock:
            self._poll()

    def _poll(self):
        if not self.connected:
            return
        try:
            try:
                chunk = np.asarray(self.source.get_samples(), dtype=float)
            except TimeoutError as exc:
                # The existing source distinguishes an empty pending queue from a stalled stream.
                if "no samples received" in str(exc):
                    return
                raise
            stamps = np.asarray(self.source.last_timestamps, dtype=float).copy()
            if (chunk.ndim != 2 or chunk.shape[0] != self.settings.expected_channels
                    or stamps.shape != (chunk.shape[1],) or not np.isfinite(chunk).all()
                    or not np.isfinite(stamps).all()):
                raise ValueError("Malformed/non-finite acquisition data or timestamps.")
            if not chunk.shape[1]:
                return
            if len(stamps) > 1 and (np.any(np.diff(stamps) <= 0) or np.any(np.diff(stamps) > 2.5 / self.rate)):
                raise ValueError("Timestamp gap in acquisition data.")
            if len(self.timestamps) and not 0 < stamps[0] - self.timestamps[-1] <= 2.5 / self.rate:
                raise ValueError("Timestamp gap between chunks; reconnect before continuing.")
            viewed = self.filter.apply(chunk)
            capacity = int(round(self.rate * self.settings.window_seconds))
            self.raw = np.concatenate((self.raw, chunk), axis=1)[:, -capacity:]
            self.filtered = np.concatenate((self.filtered, viewed), axis=1)[:, -capacity:]
            self.timestamps = np.concatenate((self.timestamps, stamps))[-capacity:]
            if self.recording:
                remaining = int(self.settings.max_record_seconds * self.rate) - self.recorded_samples
                take = min(remaining, chunk.shape[1])
                if take:
                    self.recorded_chunks.append(chunk[:, :take].copy())
                    self.recorded_times.append(stamps[:take].copy())
                    self.recorded_samples += take
                if take == remaining:
                    self.recording = False
        except Exception as exc:
            self.error = str(exc)
            self.stop()

    def quality(self):
        with self._lock:
            count = int(np.ceil(self.rate * self.settings.quality_seconds))
            return assess_quality(self.raw[:, -count:], self.timestamps[-count:], self.rate, self.settings)

    def start_recording(self, first_marker=None):
        with self._lock:
            self._start_recording()
            if first_marker is not None:
                self.add_marker(first_marker)

    def _start_recording(self):
        if not self.connected:
            raise RuntimeError("Connect a stream before recording.")
        if self.recording or self.recorded_samples:
            raise ValueError("Export and clear the previous diagnostic clip before recording another.")
        # Exclude queued samples from before the recording click, using the source boundary.
        if hasattr(self.source, "discard_pending"):
            self.source.discard_pending()
        self.raw = self.raw[:, :0]
        self.filtered = self.filtered[:, :0]
        self.timestamps = self.timestamps[:0]
        self.filter = ContinuousFilter(self.settings, self.rate)
        self.recording = True
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.events = []
        self.add_marker("RECORDING_START")

    def add_marker(self, label):
        with self._lock:
            if not self.recording:
                raise RuntimeError("Start a diagnostic recording before adding markers.")
            self.events.append({"timestamp": float(self.clock()), "label": label,
                                "origin": "operator_UI_click; timing is not a precision stimulus trigger"})

    def finish_recording(self):
        with self._lock:
            self._poll()
            self.recording = False

    def recording_snapshot(self):
        with self._lock:
            if self.recording:
                raise RuntimeError("Stop recording before export.")
            if not self.recorded_samples:
                raise ValueError("There are no recorded samples to export.")
            return (np.concatenate(self.recorded_chunks, axis=1),
                    np.concatenate(self.recorded_times), [dict(event) for event in self.events])

    def clear_recording(self):
        with self._lock:
            if self.recording:
                raise RuntimeError("Stop recording before clearing the clip.")
            self.recorded_chunks, self.recorded_times, self.events = [], [], []
            self.recorded_samples = 0

    def export(self, verification_report=None):
        with self._lock:
            return self._export(verification_report)

    def _export(self, verification_report):
        samples, stamps, events = self.recording_snapshot()
        metadata = {"format_version": 1, "subject_id": self.settings.subject_id,
                    "session_id": self.settings.session_id, "started_at": self.started_at,
                    "sampling_rate": self.rate, "channel_names": list(self.source.channel_names),
                    "declared_positions": list(self.settings.channel_positions),
                    "publisher_units": list(getattr(self.source, "channel_units", [])),
                    "declared_input_unit": self.settings.input_unit,
                    "samples_kind": "original_LSL_values_no_UI_filter_or_scaling",
                    "timestamp_basis": "LSL local clock after inlet clock synchronisation",
                    "events": events, "settings": asdict(self.settings),
                    "incomplete_or_interrupted": bool(self.error), "error": self.error,
                    "quality": assess_quality(samples, stamps, self.rate, self.settings)}
        array = io.BytesIO()
        np.savez_compressed(array, eeg=samples, timestamps=stamps, sampling_rate=self.rate,
                            channel_names=np.asarray(self.source.channel_names), metadata_json=json.dumps(metadata))
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("recording.npz", array.getvalue())
            z.writestr("metadata.json", json.dumps(metadata, indent=2))
            z.writestr("events.json", json.dumps(events, indent=2))
            if verification_report is not None:
                z.writestr("eeg_verification.json", json.dumps(verification_report, indent=2, allow_nan=False))
        return output.getvalue()


def read_recording(content, suffix, settings):
    """Review supported original NPZ/CSV recordings without loading pickle objects."""
    if len(content) > 25 * 1024 * 1024:
        raise ValueError("Review files are limited to 25 MB.")
    if suffix.lower() == ".npz":
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            if sum(x.file_size for x in z.infolist()) > 100 * 1024 * 1024:
                raise ValueError("Expanded NPZ exceeds 100 MB.")
        with np.load(io.BytesIO(content), allow_pickle=False) as saved:
            samples = np.asarray(saved["eeg"], dtype=float)
            rate = float(saved["sampling_rate"])
            stamps = np.asarray(saved["timestamps"], dtype=float) if "timestamps" in saved else np.array([])
            labels = tuple(str(x) for x in saved["channel_names"]) if "channel_names" in saved else ()
            metadata = json.loads(str(saved["metadata_json"])) if "metadata_json" in saved else {}
    elif suffix.lower() == ".csv":
        import pandas as pd
        frame = pd.read_csv(io.BytesIO(content))
        lookup = {str(c).strip().lower(): c for c in frame.columns}
        stamp_key = next((lookup[x] for x in ("timestamp", "timestamps", "time") if x in lookup), None)
        counter_key = lookup.get("counter")
        columns = [c for c in frame.columns if c not in (stamp_key, counter_key)]
        samples = frame[columns].to_numpy(dtype=float).T
        rate, labels = settings.expected_rate, tuple(columns)
        stamps = frame[stamp_key].to_numpy(dtype=float) if stamp_key else np.array([])
        metadata = {"rate_source": "operator-declared CSV rate; not hardware-verified",
                    "counter_present": counter_key is not None,
                    "timestamp_note": "No timestamps invented when absent."}
        if counter_key is not None:
            counter = frame[counter_key].to_numpy(dtype=float)
            # Wrap modulus is device-specific: report discontinuities rather than guessing it.
            metadata["counter_discontinuities"] = int(np.sum(np.diff(counter) != 1))
    else:
        raise ValueError("Select an NPZ or CSV recording.")
    settings.validate(rate)
    if samples.ndim != 2 or samples.shape[0] != settings.expected_channels or not samples.shape[1]:
        raise ValueError("Recording must be a nonempty channels-by-samples array matching the configured channel count.")
    if labels and len(labels) != samples.shape[0]:
        raise ValueError("Recording channel metadata does not match sample count.")
    if len(stamps) and stamps.shape != (samples.shape[1],):
        raise ValueError("Timestamp count differs from sample count.")
    if not np.isfinite(samples).all():
        raise ValueError("Recording contains non-finite samples.")
    return samples, stamps, rate, labels, metadata
