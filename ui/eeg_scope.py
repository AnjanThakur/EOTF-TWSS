"""Transport bounded display data to the interactive EEG scope."""
import base64
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
from scipy.signal import welch
import streamlit as st

from src.acquisition.monitor import ContinuousFilter
from src.acquisition.quality import assess_quality


ASSETS = Path(__file__).with_name("scope_assets")
_scope = st.components.v2.component(
    "twss_eeg_scope",
    html=(ASSETS / "scope.html").read_text(encoding="utf-8"),
    css=(ASSETS / "scope.css").read_text(encoding="utf-8"),
    js=(ASSETS / "scope.js").read_text(encoding="utf-8"),
)


def _encode(values):
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode("ascii")


def _display_channels(raw, filtered, times):
    # Bound browser payload while preserving brief spikes at high input rates.
    if len(times) <= 10000:
        return times, raw, filtered, None, None
    section = int(np.ceil(len(times) / 10000))
    starts = np.arange(0, len(times), section)
    return (times[starts], np.minimum.reduceat(raw, starts, axis=1),
            np.minimum.reduceat(filtered, starts, axis=1),
            np.maximum.reduceat(raw, starts, axis=1),
            np.maximum.reduceat(filtered, starts, axis=1))


def scope_payload(raw, filtered, stamps, rate, names, unit, report=None, *,
                  status, identity, preset="", verified_units=False, markers=(), line_hz=50,
                  recording_seconds=None, history_seconds=10):
    count = raw.shape[1]
    stamps = np.asarray(stamps)
    use_timestamps = stamps.shape == (count,) and np.isfinite(stamps).all() and np.all(np.diff(stamps) > 0)
    latest = float(stamps[-1]) if count and use_timestamps else 0
    times = stamps - latest if count and use_timestamps else (np.arange(count) - count + 1) / rate
    factor = 1e6 if verified_units and unit == "V" else 1.0
    display_unit = "native units" if unit == "unknown" or not verified_units else ("µV" if unit == "V" else unit)
    freq, psd = np.array([]), []
    spectrum_count = min(count, int(round(4 * rate)))
    spectrum_seconds = spectrum_count / rate
    if spectrum_seconds >= 2:
        spectrum_samples = raw[:, -spectrum_count:] * factor
        freq, power = welch(spectrum_samples, rate, nperseg=int(rate * 2), axis=1)
        show = (freq >= 1) & (freq <= min(150, rate / 2))
        freq, power = freq[show], power[:, show]
        for row, span in zip(power, np.ptp(spectrum_samples, axis=1)):
            psd.append(_encode(10 * np.log10(np.maximum(row, np.finfo(float).tiny)))
                       if span > 0 and np.any(row > 0) else None)

    if count:
        grid, a, b, a_max, b_max = _display_channels(raw * factor, filtered * factor, times)
    else:
        grid, a, b, a_max, b_max = times, raw, filtered, None, None
    quality = {c["channel"]: c for c in report["channels"]} if report else {}
    channels = []
    for i, label in enumerate(names):
        item = quality.get(label, {})
        channels.append({
            "name": label,
            "status": item.get("status", "WAITING"),
            "detail": " · ".join(item.get("reasons", ())),
            "raw": _encode(a[i]), "filtered": _encode(b[i]),
            "rawMax": _encode(a_max[i]) if a_max is not None else None,
            "filteredMax": _encode(b_max[i]) if b_max is not None else None,
            "psd": psd[i] if psd else None,
        })
    return {
        "identity": identity, "status": status, "rate": rate if count or status == "Live" else None,
        "observed": report.get("observed_rate") if report and status != "Demo" else None,
        "count": count, "channels": channels, "unit": display_unit, "preset": preset,
        "times": _encode(grid), "start": float(times[0]) if count else 0,
        "freq": _encode(freq), "lineHz": line_hz, "psdSeconds": spectrum_seconds,
        "latest": latest if use_timestamps else float(count), "recordingSeconds": recording_seconds,
        "historySeconds": history_seconds,
        "timeBasis": "relative to latest sample" if count and use_timestamps else "relative sample time at nominal rate",
        "markers": [{"time": float(event["timestamp"]) - latest, "name": event["label"]}
                    for event in markers if count and use_timestamps
                    and float(stamps[0]) <= event["timestamp"] <= latest],
    }


def render_scope(payload, key):
    _scope(data=payload, key=key)


@st.cache_data(ttl=1, max_entries=12, show_spinner=False)
def demo_scope(settings):
    """A labelled display preview with illustrative signals, outside acquisition."""
    rate = 500.0
    finish = time.monotonic()
    # The time-base preview stays lightweight even if setup expects a fast device.
    duration = min(settings.window_seconds, 10)
    times = finish + (np.arange(round(duration * rate)) + 1) / rate - duration
    index = np.arange(settings.expected_channels)[:, None]
    t = times[None, :]
    raw = (18 * np.sin(2 * np.pi * (8 + index * .8) * t + .8 * index)
           + 8 * np.sin(2 * np.pi * (16 + index * 1.1) * t)
           + 6 * np.sin(2 * np.pi * (2 + index * .3) * t)
           + 4 * np.sin(2 * np.pi * (31 + index * 2) * t) * np.sin(2 * np.pi * .32 * t))
    if settings.expected_channels > 2:
        raw[2] += 62 * np.sin(2 * np.pi * settings.line_hz * times)
    over_nyquist = any(x is not None and x >= rate / 2 for x in (settings.high_hz, settings.low_hz))
    demo_settings = replace(settings, input_unit="µV", units_confirmed=True, placement_confirmed=True,
                            adc_min=None, adc_max=None)
    if over_nyquist:
        demo_settings = replace(demo_settings, preset="Motor imagery · baseline 8–30 Hz", low_hz=8, high_hz=30)
    filtered = ContinuousFilter(demo_settings, rate).apply(raw)
    n = min(raw.shape[1], int(np.ceil(settings.quality_seconds * rate)))
    report = assess_quality(raw[:, -n:], times[-n:], rate, demo_settings)
    return scope_payload(raw, filtered, times, rate, settings.channel_positions, "µV", report,
                         status="Demo", identity="demo", preset=demo_settings.preset, verified_units=True,
                         line_hz=settings.line_hz, history_seconds=duration)
