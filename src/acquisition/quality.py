"""Conservative quality flags on original samples, never an EEG authenticity score."""
from dataclasses import asdict
import numpy as np
from scipy.signal import welch


def quality_actions(report):
    """Group equivalent channel findings into a short operator checklist."""
    guidance = (
        (("Flat signal", "Repeated values"),
         "Check pad contact on exposed scalp and the lead, then recheck."),
        (("Exact duplicate",),
         "Check for shared inputs or a channel mapping error."),
        (("Samples at",),
         "Check the input range, electrode contact and reference for clipping."),
        (("Strong ",),
         "Check the reference and cable routing, then recheck the original spectrum."),
        (("Large excursion", "Abrupt transient"),
         "Keep the participant still, relax the jaw and secure the cables before repeating."),
        (("Missing or invalid timestamps", "Timestamp gap", "Observed timing", "Non-finite"),
         "Check the Chords stream and reconnect if needed."),
        (("Physical placement",), "Confirm each wire's physical scalp position in Acquisition Setup."),
        (("Incoming units",), "Confirm the publisher's units in Acquisition Setup."),
        (("Insufficient original samples",), "Wait for the quality window to fill."),
    )
    actions = {}
    for channel in report["channels"]:
        for prefixes, action in guidance:
            if any(reason.startswith(prefixes) for reason in channel["reasons"]):
                actions.setdefault(action, []).append(channel["channel"])
    return [{"channels": channels, "action": action} for action, channels in actions.items()]


def assess_quality(data, timestamps, rate, settings):
    data, stamps = np.asarray(data, dtype=float), np.asarray(timestamps, dtype=float)
    if data.ndim != 2 or data.shape[0] != settings.expected_channels:
        raise ValueError("Wrong channel count or sample array orientation.")
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid sampling rate.")
    n = data.shape[1]
    common = []
    complete = n >= int(np.ceil(rate * settings.quality_seconds))
    if not complete:
        common.append("Insufficient original samples")
    valid_stamps = stamps.shape == (n,) and np.isfinite(stamps).all()
    if not valid_stamps:
        common.append("Missing or invalid timestamps")
    diffs = np.diff(stamps) if valid_stamps else np.array([])
    gaps = int(np.sum((diffs <= 0) | (diffs > 2.5 / rate)))
    if gaps:
        common.append("Timestamp gap or reversed samples")
    observed = (n - 1) / (stamps[-1] - stamps[0]) if n > 1 and valid_stamps and np.all(diffs > 0) else None
    if observed is not None and abs(observed / rate - 1) > .1:
        common.append("Observed timing differs from nominal rate by >10%")
    if not settings.placement_confirmed:
        common.append("Physical placement not confirmed by operator")
    if not settings.units_confirmed or settings.input_unit == "unknown":
        common.append("Incoming units not confirmed")
    channels = []
    for index, (label, row) in enumerate(zip(settings.channel_positions, data)):
        reasons, unassessed = list(common), []
        finite = bool(np.isfinite(row).all())
        p2p_uv = line_ratio = None
        clipped = None
        if not finite:
            reasons.append("Non-finite samples")
        elif n:
            if np.ptp(row) == 0:
                reasons.append("Flat signal; inspect contact and acquisition")
            else:
                edges = np.flatnonzero(np.r_[True, np.diff(row) != 0, True])
                if np.max(np.diff(edges)) >= max(2, round(0.5 * rate)):
                    reasons.append("Repeated values for 0.5 s or longer")
                if complete and any(index != other and np.array_equal(row, candidate)
                                    for other, candidate in enumerate(data)):
                    reasons.append("Exact duplicate channel values. Check wiring and stream mapping.")
            if settings.adc_min is not None:
                clipped = float(np.mean((row <= settings.adc_min) | (row >= settings.adc_max)))
                if clipped:
                    reasons.append("Samples at configured clipping rails")
            else:
                unassessed.append("Clipping rails unknown")
            if settings.units_confirmed and settings.input_unit in ("V", "µV"):
                p2p_uv = float(np.ptp(row) * (1e6 if settings.input_unit == "V" else 1))
                if p2p_uv > settings.peak_to_peak_uv_limit:
                    reasons.append("Large excursion; possible movement, eye or muscle artefact")
            else:
                unassessed.append("Absolute EEG amplitude (µV) unavailable")
            delta = np.diff(row)
            if len(delta):
                centre = np.median(delta)
                robust = 1.4826 * np.median(np.abs(delta - centre))
                if robust > 0 and np.max(np.abs(delta - centre)) > settings.jump_z_limit * robust:
                    reasons.append("Abrupt transient; possible contact or movement artefact")
            if n >= rate * 2 and np.ptp(row) > 0 and settings.line_hz + 1 < rate / 2:
                freq, power = welch(row, fs=rate, nperseg=min(n, int(rate * 2)), detrend="constant")
                total = power[(freq >= 1) & (freq <= min(100, rate / 2))].sum()
                if total > 0:
                    line_ratio = float(power[np.abs(freq - settings.line_hz) <= 1].sum() / total)
                    if line_ratio > settings.line_ratio_limit:
                        reasons.append(f"Strong {settings.line_hz:g} Hz interference")
            else:
                unassessed.append("Mains power ratio unavailable")
        bad = any(x.startswith(("Non-finite", "Flat signal", "Repeated values", "Exact duplicate",
                                "Samples at", "Timestamp gap")) for x in reasons)
        state = "REJECT" if bad else "INSUFFICIENT DATA" if not complete else "CHECK" if reasons else "NO MAJOR ISSUES DETECTED"
        channels.append({"channel": label, "status": state, "peak_to_peak_uv": p2p_uv,
                         "line_power_ratio": line_ratio, "clipped_fraction": clipped,
                         "reasons": reasons, "unassessed": unassessed})
    return {"channels": channels, "observed_rate": observed, "timestamp_gaps": gaps,
            "samples": n, "sampling_rate": rate,
            "passes_configured_checks": bool(complete and all(not c["reasons"] for c in channels)),
            "thresholds": {k: v for k, v in asdict(settings).items() if k in
                           ("quality_seconds", "line_hz", "line_ratio_limit", "jump_z_limit", "peak_to_peak_uv_limit")},
            "interpretation": "Heuristic acquisition checks only. Not proof of correct electrode contact, clean EEG, or classification accuracy."}
