"""Cue-locked calibration with raw samples, provenance and session protection."""
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from threading import Event
import time
import numpy as np

VALID_LABELS = ("REST", "LEFT", "RIGHT")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


@dataclass
class TrialCapture:
    samples: np.ndarray
    timestamps: np.ndarray
    cue_timestamp: str
    rest: tuple | None = None
    cue_lsl: float | None = None
    error: str | None = None


def _valid_id(value, name):
    reserved = {"CON", "PRN", "AUX", "NUL"} | {f"{prefix}{i}" for prefix in ("COM", "LPT") for i in range(1, 10)}
    if not isinstance(value, str) or not ID_RE.fullmatch(value) or value.upper() in reserved:
        raise ValueError(f"Invalid {name}: use 1-64 letters, numbers, '_' or '-'; avoid reserved device names.")
    return value


class CalibrationRunner:
    def __init__(self, source, subject_id, session_id, trials_per_class=5,
                 sampling_rate=None, channel_names=(), rest_duration=2.0,
                 imagery_duration=4.0, output_root="data/own", seed=None,
                 simulation=False, labels=("LEFT", "RIGHT"), cue_callback=print,
                 *, capture_rest=False, quality_check=None, retry_callback=None,
                 stop_event=None, attempt_started=None, operator_flagged=None):
        self.subject_id = _valid_id(subject_id, "subject ID")
        self.session_id = _valid_id(session_id, "session ID")
        if trials_per_class < 1 or int(trials_per_class) != trials_per_class:
            raise ValueError("trials_per_class must be a positive integer.")
        self.trials_per_class = int(trials_per_class)
        self.sampling_rate = sampling_rate
        if sampling_rate is not None and (not np.isfinite(sampling_rate) or sampling_rate <= 0):
            raise ValueError("sampling_rate must be finite and positive.")
        self.channel_names = tuple(channel_names)
        self.rest_duration, self.imagery_duration = float(rest_duration), float(imagery_duration)
        if not np.isfinite([self.rest_duration, self.imagery_duration]).all() or min(self.rest_duration, self.imagery_duration) <= 0:
            raise ValueError("rest_duration and imagery_duration must be finite and positive.")
        self.source, self.output_root = source, Path(output_root)
        self.session_folder = None
        self.seed, self.rng = seed, np.random.default_rng(seed)
        self.simulation, self.cue_callback = simulation, cue_callback
        self.capture_rest = capture_rest
        self.quality_check, self.retry_callback = quality_check, retry_callback
        self.attempt_started, self.operator_flagged = attempt_started, operator_flagged
        self.stop_event = stop_event if stop_event is not None else Event()
        self.cancellable = stop_event is not None
        self.labels = tuple(labels)
        if not self.labels or len(set(self.labels)) != len(self.labels) or any(label not in VALID_LABELS for label in self.labels):
            raise ValueError(f"labels must be distinct and drawn from {VALID_LABELS}.")

    def _check_metadata(self):
        rate = float(self.source.sampling_rate)
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("Source sampling_rate must be finite and positive.")
        if self.sampling_rate is not None and self.sampling_rate != rate:
            raise ValueError(f"Configured sampling rate {self.sampling_rate} differs from source rate {rate}.")
        self.sampling_rate = rate
        self.channel_names = self.channel_names or tuple(self.source.channel_names)
        if not self.channel_names or len(set(self.channel_names)) != len(self.channel_names):
            raise ValueError("Channel names must be nonempty and unique.")
        if len(self.channel_names) != len(self.source.channel_names):
            raise ValueError("Wrong channel count in configured channel names.")

    def _capture(self, seconds):
        data = np.asarray(self.source.get_window(seconds), dtype=float)
        required = int(round(seconds * self.sampling_rate))
        if required < 1:
            raise ValueError("Trial is shorter than one sample.")
        if data.ndim != 2 or data.shape[0] != len(self.channel_names):
            raise ValueError(f"Wrong channel count: expected {len(self.channel_names)}, got shape {data.shape}.")
        if data.shape[1] != required:
            raise ValueError(f"Incomplete trial: expected {required} samples, got {data.shape[1]}.")
        if not np.isfinite(data).all():
            raise ValueError("Missing samples: EEG contains non-finite values.")
        return data

    def _save(self, folder, trial_id, label, capture, attempt, quality, problems):
        samples, timestamps = capture.samples, capture.timestamps
        stem = f"trial_{trial_id:04d}_{label.lower()}"
        accepted = not problems
        if not accepted:
            folder = folder / "rejected"
            folder.mkdir(exist_ok=True)
            stem += f"_attempt_{attempt:03d}"
        metadata = {"subject_id": self.subject_id, "session_id": self.session_id,
                    "trial_id": trial_id, "label": label, "timestamp": capture.cue_timestamp,
                    "saved_at": datetime.now(timezone.utc).isoformat(),
                    "sampling_rate": self.sampling_rate, "channel_names": list(self.channel_names),
                    "publisher_channels": list(self.source.channel_names),
                    "stream_identity": getattr(self.source, "identity", None),
                    "channel_units": list(getattr(self.source, "channel_units", ("unknown",) * len(self.channel_names))),
                    "shape": list(samples.shape), "samples_file": f"{stem}.npz",
                    "simulation": self.simulation, "source": getattr(self.source, "source", type(self.source).__name__),
                    "samples_kind": getattr(self.source, "samples_kind", "raw_lsl_native_units"),
                    "rest_duration": self.rest_duration, "imagery_duration": self.imagery_duration,
                    "seed": self.seed, "attempt": attempt, "accepted_trial": accepted,
                    "rejection_reasons": problems, "quality_by_phase": quality,
                    "capture_error": capture.error,
                    "trial_format": "paired_rest_imagery" if capture.rest is not None else "imagery_only"}
        extra = {}
        if capture.rest is not None:
            rest, rest_timestamps = capture.rest
            extra = {"rest_eeg": rest, "rest_timestamps": rest_timestamps}
            metadata.update(cue_lsl_timestamp=capture.cue_lsl, rest_shape=list(rest.shape),
                            timestamp_basis="LSL local clock with stream clock correction",
                            cue_timing="Server cue. Browser rendering may occur later.")
        # Both NPZ and JSON carry essential labels/metadata; load NPZ without pickle.
        np.savez_compressed(folder / f"{stem}.npz", eeg=samples, timestamps=timestamps,
                            subject_id=self.subject_id, session_id=self.session_id,
                            trial_id=trial_id, label=label, timestamp=capture.cue_timestamp,
                            sampling_rate=self.sampling_rate, channel_names=self.channel_names,
                            metadata_json=json.dumps(metadata), **extra)
        (folder / f"{stem}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        manifest = folder / "manifest.csv"
        exists = manifest.exists()
        with manifest.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(metadata))
            if not exists:
                writer.writeheader()
            writer.writerow(metadata)
        return folder / f"{stem}.npz"

    def _check_stopped(self):
        if self.stop_event.is_set():
            raise InterruptedError("Calibration stopped by operator.")

    def _source_signature(self):
        return (tuple(self.source.channel_names), tuple(getattr(self.source, "channel_units", ())),
                getattr(self.source, "identity", None))

    def _pause(self, seconds, sleep):
        if sleep:
            if self.cancellable:
                self.stop_event.wait(seconds)
            else:
                time.sleep(seconds)
        self._check_stopped()

    def _capture_imagery(self, label, sleep):
        self.cue_callback("REST")
        self._pause(self.rest_duration, sleep)
        if hasattr(self.source, "discard_pending"):
            self.source.discard_pending()
        if hasattr(self.source, "set_trial_label"):
            self.source.set_trial_label(label)
        cue_timestamp = datetime.now(timezone.utc).isoformat()
        self.cue_callback(label)
        begin = time.monotonic()
        samples = self._capture(self.imagery_duration)
        stamps = np.asarray(getattr(self.source, "last_timestamps", []), dtype=float).copy()
        self._pause(max(0, self.imagery_duration - (time.monotonic() - begin)), sleep)
        return TrialCapture(samples, stamps, cue_timestamp)

    def _capture_pair(self, label, sleep):
        rest_count = round(self.rest_duration * self.sampling_rate)
        imagery_count = round(self.imagery_duration * self.sampling_rate)
        if min(rest_count, imagery_count) < 2:
            raise ValueError("Rest and imagery must each contain at least two samples.")
        empty = (np.empty((len(self.channel_names), 0)), np.empty(0))
        cue, rest, imagery = None, empty, empty
        cue_timestamp = datetime.now(timezone.utc).isoformat()
        error = None
        try:
            self.source.discard_pending()
            self.cue_callback("REST")
            # Allow a few extra samples so the last full rest window fits before the cue.
            self._pause(self.rest_duration + 2 / self.sampling_rate, sleep)
            cue = self.source.clock()
            cue_timestamp = datetime.now(timezone.utc).isoformat()
            self.cue_callback(label)
            rest, imagery, error = self.source.get_cued_windows(cue, rest_count, imagery_count, self.stop_event)
        except (OSError, RuntimeError, ValueError) as exc:
            error = str(exc)
        return TrialCapture(*imagery, cue_timestamp, rest, cue, error)

    def _review(self, capture):
        reports, problems = {}, []
        if capture.error:
            problems.append(capture.error)
        phases = [("imagery", capture.samples, capture.timestamps, self.imagery_duration)]
        if capture.rest is not None:
            phases.insert(0, ("rest", *capture.rest, self.rest_duration))
            rt, it = capture.rest[1], capture.timestamps
            if len(rt) and len(it) and (not 0 < it[0] - rt[-1] <= 2.5 / self.sampling_rate
                                        or not rt[-1] < capture.cue_lsl <= it[0]):
                problems.append("Samples are missing or out of order around the cue.")
        for phase, data, stamps, duration in phases:
            if capture.rest is not None:
                if data.shape != (len(self.channel_names), round(duration * self.sampling_rate)):
                    problems.append(f"{phase.capitalize()} window is incomplete.")
                elif (stamps.shape != (data.shape[1],) or not np.isfinite(stamps).all()
                      or np.any((np.diff(stamps) <= 0) | (np.diff(stamps) > 2.5 / self.sampling_rate))
                      or not np.isfinite(data).all()):
                    problems.append(f"{phase.capitalize()} contains invalid samples or timestamp gaps.")
            if self.quality_check is not None and data.shape[1]:
                report = self.quality_check(data, stamps, self.sampling_rate)
                reports[phase] = report
                if not report["passes_configured_checks"]:
                    problems.append(f"{phase.capitalize()} failed signal quality checks.")
        return reports, problems

    def run(self, sleep=True):
        labels = [label for label in self.labels for _ in range(self.trials_per_class)]
        self.rng.shuffle(labels)
        folder = self.output_root / self.subject_id / self.session_id
        # Refuse session reuse: never overwrite trials or append duplicate trial IDs.
        folder.mkdir(parents=True, exist_ok=False)
        self.session_folder = folder
        state = {"subject_id": self.subject_id, "session_id": self.session_id,
                 "simulation": self.simulation, "labels": labels, "seed": self.seed,
                 "status": "recording", "saved_trials": 0, "rejected_attempts": 0}
        def write_state():
            (folder / "session.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        write_state()
        saved = []
        try:
            self._check_stopped()
            self.source.start()
            self._check_metadata()
            source_metadata = self._source_signature()
            for trial_id, label in enumerate(labels, 1):
                attempt = 0
                while True:
                    self._check_stopped()
                    attempt += 1
                    if self.attempt_started is not None:
                        self.attempt_started(trial_id, label, attempt)
                    capture = (self._capture_pair(label, sleep) if self.capture_rest
                               else self._capture_imagery(label, sleep))
                    self.cue_callback("REST")
                    reports, problems = self._review(capture)
                    if self.operator_flagged is not None and self.operator_flagged():
                        problems.append("Operator flagged movement, a blink or a recording problem.")
                    if self.stop_event.is_set():
                        problems.append("Operator stopped the trial.")
                    if not self.capture_rest and not problems:
                        self._pause(self.rest_duration, sleep)
                    path = self._save(folder, trial_id, label, capture, attempt, reports, problems)
                    if not problems:
                        saved.append(path)
                        state["saved_trials"] = len(saved)
                        write_state()
                        if self.capture_rest:
                            self._pause(self.rest_duration, sleep)
                        break
                    state.update(status="awaiting_retry", rejected_attempts=state["rejected_attempts"] + 1)
                    write_state()
                    self._check_stopped()
                    if self.retry_callback is None:
                        raise ValueError(" ".join(problems) + f" Rejected attempt saved to {path}.")
                    self.retry_callback(trial_id, label, attempt, reports, problems, path, len(saved))
                    self._check_stopped()
                    if capture.error:
                        self.source.stop()
                        self.source.start()
                        self._check_metadata()
                        if self._source_signature() != source_metadata:
                            raise ValueError("Stream or channel metadata changed after reconnecting. Start a new session.")
                    state["status"] = "recording"
                    write_state()
            state["status"] = "complete"
        except InterruptedError as exc:
            state.update(status="stopped", error=str(exc))
            raise
        except Exception as exc:
            state.update(status="failed", error=str(exc))
            raise
        finally:
            write_state()
            self.source.stop()
        return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject-id", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--trials-per-class", type=int, default=5)
    parser.add_argument("--sampling-rate", type=float, default=None, help="Optional expected rate; never overrides LSL metadata.")
    parser.add_argument("--channel-names", nargs="+", help="Names in confirmed physical channel order.")
    parser.add_argument("--rest-duration", type=float, default=2)
    parser.add_argument("--imagery-duration", type=float, default=4)
    parser.add_argument("--output-root", type=Path, default=Path("data/own"))
    parser.add_argument("--simulation", action="store_true")
    parser.add_argument("--stream-name")
    parser.add_argument("--stream-type")
    parser.add_argument("--source-id")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.simulation:
        from src.realtime.dataset_stream import RawDatasetStreamer
        source = RawDatasetStreamer("data")
    else:
        from src.acquisition.beast_stream import BeastStreamer
        source = BeastStreamer(stream_name=args.stream_name, stream_type=args.stream_type,
                               source_id=args.source_id,
                               max_buffer_seconds=max(30, args.rest_duration + args.imagery_duration + 5))
    try:
        paths = CalibrationRunner(source, args.subject_id, args.session_id, args.trials_per_class,
                                  args.sampling_rate, args.channel_names or (), args.rest_duration,
                                  args.imagery_duration, args.output_root, args.seed,
                                  args.simulation, capture_rest=not args.simulation).run(sleep=not args.simulation)
        print(f"Saved {len(paths)} trials to {args.output_root / args.subject_id / args.session_id}")
    except (OSError, ValueError, RuntimeError, StopIteration) as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
