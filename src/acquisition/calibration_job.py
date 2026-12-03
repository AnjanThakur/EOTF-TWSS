"""Background operator controls for paired live calibration."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import threading
import numpy as np
from .beast_stream import BeastStreamer
from .calibration import CalibrationRunner
from .quality import assess_quality


class CalibrationJob:
    def __init__(self, settings, output_root, source=None):
        self.settings = settings.validate()
        self.cancelled = threading.Event()
        self._repeat = threading.Event()
        self._attempt_lock = threading.Lock()
        self.current_attempt = None
        self._flagged = False
        self.source = source if source is not None else BeastStreamer(
            stream_name=settings.stream_name or None, stream_type=settings.stream_type or None,
            source_id=settings.source_id or None, expected_channels=settings.expected_channels,
            max_buffer_seconds=settings.rest_seconds + settings.imagery_seconds + 5,
        )
        self.output_root = Path(output_root)
        self.state, self.cue, self.error = "not started", "REST", ""
        self.paths = []
        self.pending_retry = None
        self.thread = None

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self):
        if self.thread is not None:
            raise RuntimeError("Create a new calibration job for each session.")
        s = self.settings
        if not s.placement_confirmed or not s.units_confirmed or s.input_unit == "unknown":
            raise ValueError("Confirm electrode positions and incoming units before labelled calibration.")
        if min(round(s.rest_seconds * s.expected_rate), round(s.imagery_seconds * s.expected_rate)) < 2:
            raise ValueError("Rest and imagery must each contain at least two samples.")
        folder = self.output_root / s.subject_id / s.session_id
        if folder.exists():
            raise FileExistsError("Session already exists. Choose a new session ID; existing recordings will not be overwritten.")
        self.state = "recording"
        self.thread = threading.Thread(target=self._run, name="twss-calibration", daemon=True)
        self.thread.start()

    def _quality(self, data, stamps, rate):
        # The runner checks completeness against the requested sample count.
        seconds = min(self.settings.quality_seconds, np.nextafter(data.shape[1] / rate, 0.0))
        return assess_quality(data, stamps, rate, replace(self.settings, quality_seconds=seconds))

    def _wait_for_repeat(self, trial_id, label, attempt, reports, problems, path, accepted_count):
        self._repeat.clear()
        self.pending_retry = {
            "trial_id": trial_id, "label": label, "attempt": attempt, "quality": reports,
            "problems": problems, "file": path.name, "accepted_count": accepted_count,
        }
        self.state = "awaiting retry"
        if not self.cancelled.is_set() and not self._repeat.wait(timeout=300):
            raise InterruptedError("Calibration stopped after five minutes waiting for a retry.")
        self.pending_retry = None
        if not self.cancelled.is_set():
            self.state = "recording"

    def _begin_attempt(self, trial_id, label, attempt):
        with self._attempt_lock:
            self.current_attempt = (trial_id, label, attempt)
            self._flagged = False

    def request_flag(self, attempt_key):
        with self._attempt_lock:
            if self.current_attempt != attempt_key or self.cancelled.is_set():
                return False
            self._flagged = True
            return True

    def _finish_attempt(self):
        with self._attempt_lock:
            self.current_attempt = None
            return self._flagged

    def _run(self):
        s = self.settings
        runner = CalibrationRunner(self.source, s.subject_id, s.session_id,
                                   trials_per_class=s.trials_per_class,
                                   sampling_rate=s.expected_rate, channel_names=s.channel_positions,
                                   rest_duration=s.rest_seconds, imagery_duration=s.imagery_seconds,
                                   output_root=self.output_root, seed=s.seed,
                                   cue_callback=lambda label: setattr(self, "cue", label),
                                   capture_rest=True, quality_check=self._quality,
                                   retry_callback=self._wait_for_repeat, stop_event=self.cancelled,
                                   attempt_started=self._begin_attempt, operator_flagged=self._finish_attempt)
        try:
            self.paths = runner.run()
            self.state = "complete"
        except InterruptedError as exc:
            self.state, self.error = "stopped", str(exc)
        except Exception as exc:
            self.state, self.error = "failed", str(exc)
        finally:
            self._finish_attempt()
            self.pending_retry = None
            self.cue = "REST"
            if runner.session_folder is not None:
                self._finish_report(runner.session_folder)

    def _finish_report(self, folder):
        try:
            accepted = sorted(folder.glob("trial_*.json"))
            rejected = sorted((folder / "rejected").glob("trial_*.json"))
            records = [json.loads(path.read_text(encoding="utf-8")) for path in accepted + rejected]
            self.paths = [path.with_suffix(".npz") for path in accepted]
            payload = {"settings": asdict(self.settings), "state": self.state, "error": self.error,
                       "publisher_channels": list(getattr(self.source, "channel_names", ())),
                       "trial_quality": [record["quality_by_phase"] for record in records if record["accepted_trial"]],
                       "attempts": [{"trial_id": r["trial_id"], "attempt": r["attempt"], "label": r["label"],
                                     "accepted_trial": r["accepted_trial"], "quality": r["quality_by_phase"],
                                     "rejection_reasons": r["rejection_reasons"]} for r in records],
                       "cue_timing": "Server cue on the LSL clock. Browser rendering may occur later."}
            (folder / "acquisition_quality.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except (OSError, ValueError) as exc:
            self.error = f"{self.error} Could not write the session quality summary: {exc}".strip()

    def request_repeat(self):
        if self.state == "awaiting retry" and not self.cancelled.is_set():
            self._repeat.set()

    def request_stop(self):
        self.cancelled.set()
        self._repeat.set()
