"""Editable acquisition settings, independent of the frozen Phase-1 config."""
from dataclasses import asdict, dataclass, fields
import json
import math
from .calibration import _valid_id


PRESETS = {
    "Motor imagery · baseline 8–30 Hz": (8.0, 30.0),
    "General EEG view · 0.5–45 Hz": (0.5, 45.0),
    "Eye / blink view · 0.5–12 Hz": (0.5, 12.0),
    "Muscle view · 70–150 Hz": (70.0, 150.0),
    "Heart view · 0.5–30 Hz": (0.5, 30.0),
    "Research · 12–30 Hz": (12.0, 30.0),
    "Research · 8–12 Hz": (8.0, 12.0),
    "Research · 8–20 Hz": (8.0, 20.0),
    "Original samples · no software filter": (None, None),
    "Custom": (None, None),
}
UNITS = ("unknown", "ADC counts", "V", "µV")


@dataclass(frozen=True)
class AcquisitionSettings:
    expected_rate: float = 500.0
    expected_channels: int = 6
    stream_name: str = ""
    stream_type: str = ""
    source_id: str = ""
    channel_positions: tuple = ("FC3", "FC4", "C3", "C4", "CP3", "CP4")
    placement_confirmed: bool = False
    input_unit: str = "unknown"
    units_confirmed: bool = False
    adc_min: float | None = None
    adc_max: float | None = None
    preset: str = "Motor imagery · baseline 8–30 Hz"
    low_hz: float | None = 8.0
    high_hz: float | None = 30.0
    notch_hz: float | None = None
    filter_order: int = 4
    window_seconds: float = 10.0
    quality_seconds: float = 3.0
    line_hz: float = 50.0
    line_ratio_limit: float = 0.25
    peak_to_peak_uv_limit: float = 200.0
    jump_z_limit: float = 15.0
    max_record_seconds: float = 120.0
    subject_id: str = "P001"
    session_id: str = "session_01"
    trials_per_class: int = 5
    rest_seconds: float = 2.0
    imagery_seconds: float = 4.0
    seed: int = 0
    firmware: str = "unconfirmed"
    notes: str = ""

    def validate(self, sampling_rate=None):
        numeric = ("expected_rate", "window_seconds", "quality_seconds", "line_hz",
                   "line_ratio_limit", "peak_to_peak_uv_limit", "jump_z_limit",
                   "max_record_seconds", "rest_seconds", "imagery_seconds")
        for key in numeric:
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be a finite positive number.")
        for key, lo, hi in (("expected_channels", 1, 6), ("filter_order", 1, 8),
                            ("trials_per_class", 1, 50), ("seed", 0, 2**32 - 1)):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
                raise ValueError(f"{key} must be an integer between {lo} and {hi}.")
        for key in ("placement_confirmed", "units_confirmed"):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(f"{key} must be true or false.")
        for key in ("stream_name", "stream_type", "source_id", "firmware", "notes"):
            if not isinstance(getattr(self, key), str) or len(getattr(self, key)) > 2000:
                raise ValueError(f"Invalid {key}.")
        if self.input_unit not in UNITS or self.preset not in PRESETS:
            raise ValueError("Unknown units or filter preset.")
        if self.line_hz not in (50, 60) or self.notch_hz not in (None, 50, 60):
            raise ValueError("Mains/notch selection must be 50 or 60 Hz (or no notch).")
        if (not isinstance(self.channel_positions, (tuple, list))
                or len(self.channel_positions) != self.expected_channels
                or any(not isinstance(x, str) or not x.strip() or len(x) > 40 for x in self.channel_positions)
                or len({x.strip().casefold() for x in self.channel_positions}) != self.expected_channels):
            raise ValueError("Provide one distinct intended scalp/channel label per acquired channel.")
        if self.preset != "Custom" and (self.low_hz, self.high_hz) != PRESETS[self.preset]:
            raise ValueError("Filter limits do not match the selected preset.")
        rate = self.expected_rate if sampling_rate is None else sampling_rate
        if not math.isfinite(rate) or rate <= 0 or rate > 10000:
            raise ValueError("Sampling rate must be positive and at most 10000 Hz.")
        for key in ("low_hz", "high_hz", "notch_hz"):
            value = getattr(self, key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or not 0 < value < rate / 2):
                raise ValueError(f"{key} must be below Nyquist ({rate / 2:g} Hz).")
        if self.low_hz is not None and self.high_hz is not None and self.low_hz >= self.high_hz:
            raise ValueError("High-pass limit must be below the low-pass limit.")
        if (self.adc_min is None) != (self.adc_max is None):
            raise ValueError("Specify both incoming-value clipping rails or neither.")
        if self.adc_min is not None:
            if not all(isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x)
                       for x in (self.adc_min, self.adc_max)) or self.adc_min >= self.adc_max:
                raise ValueError("Incoming-value clipping rails must be finite and increasing.")
        if self.line_ratio_limit >= 1 or self.quality_seconds > self.window_seconds:
            raise ValueError("Line-noise ratio must be <1 and quality duration cannot exceed the plot window.")
        if not 3 <= self.window_seconds <= 30 or self.max_record_seconds > 600:
            raise ValueError("Plot window must be 3–30 s; diagnostic recordings are limited to 600 s.")
        if max(self.rest_seconds, self.imagery_seconds) > 30 or self.imagery_seconds < self.quality_seconds:
            raise ValueError("Trial phases must be ≤30 s and imagery must cover the quality window.")
        _valid_id(self.subject_id, "subject ID")
        _valid_id(self.session_id, "session ID")
        return self

    def to_json(self):
        return json.dumps(asdict(self), indent=2, ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_json(cls, text):
        if len(text) > 64000:
            raise ValueError("Configuration exceeds 64 KB.")
        payload = json.loads(text)
        if not isinstance(payload, dict) or set(payload) - {f.name for f in fields(cls)}:
            raise ValueError("Configuration must be an acquisition-settings object with recognised keys.")
        if "channel_positions" in payload and isinstance(payload["channel_positions"], list):
            payload["channel_positions"] = tuple(payload["channel_positions"])
        return cls(**payload).validate()
