"""Guided acquisition check using repeated eyes-open/closed alpha reactivity."""
from collections import Counter
from dataclasses import replace
import numpy as np
from scipy.signal import welch
from .quality import assess_quality


REST_BLOCKS = ("EYES_OPEN", "EYES_CLOSED") * 3 + ("EYES_OPEN",)
BLOCKS = REST_BLOCKS + ("BLINK_CONTROL", "JAW_CONTROL")
END = "VERIFY_END"
BLOCK_SECONDS = 12
GUARD_SECONDS = 2
WINDOW_SECONDS = 2
MIN_WINDOWS = 3
MARKER_PREFIX = "VERIFY_"
POSTERIOR = {"O1", "OZ", "O2", "PO3", "PO4", "PO7", "PO8", "POZ"}
MIN_ALPHA_RATIO = 1.5
MIN_RELATIVE_RATIO = 1.25
MIN_PEAK_PROMINENCE = 2.0
WINDOWS_PER_BLOCK = (BLOCK_SECONDS - 2 * GUARD_SECONDS) // WINDOW_SECONDS


def posterior_channels(settings):
    return tuple(label for label in settings.channel_positions if label.strip().upper() in POSTERIOR)


def _ratio(numerator, denominator):
    if denominator <= 0:
        return None
    result = float(numerator) / float(denominator)
    return result if np.isfinite(result) else None


def _band(freq, power, low, high):
    return power[..., (freq >= low) & (freq <= high)].mean(axis=-1)


def _quiet_windows(samples, times, rate, settings):
    size = round(WINDOW_SECONDS * rate)
    accepted = [[] for _ in settings.channel_positions]
    rejected = [Counter() for _ in accepted]
    flagged_windows = []
    freq = np.fft.rfftfreq(size, 1 / rate)
    window_settings = replace(settings, quality_seconds=WINDOW_SECONDS)
    for start in range(0, samples.shape[1] - size + 1, size):
        data = samples[:, start:start + size]
        report = assess_quality(data, times[start:start + size], rate, window_settings)
        _, power = welch(data, fs=rate, nperseg=size, axis=-1)
        for index, channel in enumerate(report["channels"]):
            reasons = [r for r in channel["reasons"] if r != "Incoming units not confirmed"]
            if reasons:
                rejected[index].update(reasons)
                flagged_windows.append({"channel": channel["channel"], "start_seconds": float(times[start]),
                                        "end_seconds": float(times[start + size - 1]), "reasons": reasons})
            else:
                accepted[index].append(power[index])
    return freq, accepted, rejected, flagged_windows


def _scores(freq, before, closed, after):
    alpha = (freq >= 8) & (freq <= 13)
    flanks = ((freq >= 4) & (freq <= 7)) | ((freq >= 15) & (freq <= 25))
    alpha_power = [s[alpha].mean() for s in (before, closed, after)]
    prominence = [_ratio(p, s[flanks].mean()) for p, s in zip(alpha_power, (before, closed, after))]
    ratio = _ratio(alpha_power[1], max(alpha_power[0], alpha_power[2]))
    relative = None if any(x is None for x in prominence) else _ratio(prominence[1], max(prominence[0], prominence[2]))
    index = int(np.flatnonzero(alpha)[np.argmax(closed[alpha])])
    peak = float(freq[index])
    peak_prominence = _ratio(closed[index], float(np.median(closed[flanks])))
    # An alpha peak must stand out within the band, rather than just be its edge.
    local_peak = bool(closed[index] > closed[index - 1] and closed[index] >= closed[index + 1])
    meets = (ratio is not None and ratio >= MIN_ALPHA_RATIO
             and relative is not None and relative >= MIN_RELATIVE_RATIO
             and peak_prominence is not None and peak_prominence >= MIN_PEAK_PROMINENCE and local_peak)
    return {"closed_to_larger_open_alpha": ratio, "relative_alpha_change": relative,
            "closed_peak_hz": peak, "peak_to_flank_power": peak_prominence,
            "meets_criteria": bool(meets)}


def verify_eeg(samples, timestamps, events, rate, settings, targets):
    """Assess original LSL values. Targets must be declared before acquisition."""
    data, stamps = np.asarray(samples, dtype=float), np.asarray(timestamps, dtype=float)
    if not np.isfinite(rate) or rate < 64:
        raise ValueError("Verification needs a valid source rate of at least 64 Hz.")
    if data.ndim != 2 or data.shape[0] != settings.expected_channels or not np.isfinite(data).all():
        raise ValueError("Expected finite original samples in the configured channel order.")
    if stamps.shape != (data.shape[1],) or not len(stamps) or not np.isfinite(stamps).all():
        raise ValueError("Original sample timestamps are required.")
    intervals = np.diff(stamps)
    if np.any(intervals <= 0) or np.any(intervals > 2.5 / rate):
        raise ValueError("Recording contains a timestamp gap or reversed samples. Check the stream and repeat.")
    if not settings.placement_confirmed:
        raise ValueError("Confirm the actual electrode positions and reference connection before verification.")
    if len(set(targets)) != len(targets) or not set(targets) <= set(posterior_channels(settings)):
        raise ValueError("Select only predeclared O/PO scalp channels for the alpha check.")

    markers = [event for event in events if event["label"].startswith(MARKER_PREFIX)]
    expected = [MARKER_PREFIX + label for label in BLOCKS] + [END]
    if [event["label"] for event in markers] != expected:
        raise ValueError("The guided recording is incomplete or its markers are out of order.")
    boundaries = np.array([event["timestamp"] for event in markers], dtype=float)
    if not np.isfinite(boundaries).all() or np.any(np.diff(boundaries) < BLOCK_SECONDS):
        raise ValueError("Each guided block must last at least 12 seconds.")

    spectra, accepted_counts, rejected_reasons = [], [], []
    block_reports, flagged_windows = [], []
    size = round(WINDOW_SECONDS * rate)
    interior_size = WINDOWS_PER_BLOCK * size
    for index, label in enumerate(BLOCKS):
        start = int(np.searchsorted(stamps, boundaries[index] + GUARD_SECONDS))
        stop = start + interior_size
        if (stop > len(stamps) or stamps[start] > boundaries[index] + GUARD_SECONDS + 2.5 / rate
                or stamps[stop - 1] > boundaries[index + 1] - GUARD_SECONDS + 2.5 / rate):
            raise ValueError(f"The {label} block is missing samples or extends into a transition.")
        values = data[:, start:stop]
        if index < len(REST_BLOCKS):
            freq, windows, rejected, flagged = _quiet_windows(values, stamps[start:stop] - stamps[0], rate, settings)
            flagged_windows.extend(dict(window, block=index + 1, condition=label) for window in flagged)
            spectra.append([np.median(w, axis=0) if len(w) >= MIN_WINDOWS else None for w in windows])
            accepted_counts.append([len(w) for w in windows])
            rejected_reasons.append(rejected)
        else:
            # These deliberate movements are controls and never contribute to alpha evidence.
            _, control = welch(values.reshape(data.shape[0], -1, size), fs=rate, nperseg=size, axis=-1)
            block_reports.append(control)

    channels = []
    for i, channel in enumerate(settings.channel_positions):
        counts = [block[i] for block in accepted_counts]
        quiet = [block[i] for block in spectra]
        reasons = sum((block[i] for block in rejected_reasons), Counter())
        duplicate = any(i != j and np.array_equal(data[i], data[j]) for j in range(len(data)))
        is_target = channel in targets
        comparisons = []
        if is_target:
            for j in (1, 3, 5):
                comparisons.append(_scores(freq, quiet[j - 1], quiet[j], quiet[j + 1])
                                   if all(quiet[k] is not None for k in (j - 1, j, j + 1)) else None)
        usable = not duplicate and min(counts) >= MIN_WINDOWS
        if duplicate and "Exact duplicate channel values. Check wiring and stream mapping." not in reasons:
            reasons["Exact duplicate channel values. Check wiring and stream mapping."] += 1
        if not usable:
            status = "CHECK ACQUISITION"
        elif not is_target:
            status = "ACQUISITION CHECK ONLY"
        elif (all(c and c["meets_criteria"] for c in comparisons)
              and np.ptp([c["closed_peak_hz"] for c in comparisons]) <= 1.5):
            status = "REPEATABLE ALPHA DETECTED"
        else:
            status = "ALPHA INCONCLUSIVE"

        open_psd = [quiet[j] for j in (0, 2, 4, 6) if quiet[j] is not None]
        baseline = np.median(open_psd, axis=0) if open_psd else None
        blink_ratio = jaw_ratio = None
        if baseline is not None:
            blink_ratio = _ratio(np.max(_band(freq, block_reports[0][i], 1, 7)), _band(freq, baseline, 1, 7))
            high = (freq >= 30) & (freq <= 90) & (abs(freq - settings.line_hz) > 1)
            if high.sum() >= 4:
                jaw_ratio = _ratio(np.max(block_reports[1][i][:, high].mean(axis=-1)), baseline[high].mean())
        channels.append({"channel": channel, "status": status, "usable_quiet_windows_by_block": counts,
                         "rejected_window_reasons": dict(reasons), "alpha_comparisons": comparisons,
                         "blink_low_frequency_ratio": blink_ratio, "jaw_high_frequency_ratio": jaw_ratio})

    target_results = [row for row in channels if row["channel"] in targets]
    alpha_seen = any(row["status"] == "REPEATABLE ALPHA DETECTED" for row in target_results)
    return {"protocol": "eyes_open_closed_alpha_v1", "sampling_rate_hz": float(rate),
            "quiet_blocks": REST_BLOCKS, "targets_declared_before_recording": list(targets),
            "alpha_evidence_detected": alpha_seen, "channels": channels,
            "flagged_quiet_windows": flagged_windows,
            "window_time_basis": "Seconds from the first recorded sample",
            "all_channels_have_usable_quiet_windows": all(row["status"] != "CHECK ACQUISITION" for row in channels),
            "limits": {"minimum_windows_per_rest_block": MIN_WINDOWS,
                       "closed_to_each_open_minimum": MIN_ALPHA_RATIO,
                       "relative_alpha_change_minimum": MIN_RELATIVE_RATIO,
                       "peak_to_flank_power_minimum": MIN_PEAK_PROMINENCE,
                       "repeat_peak_spread_max_hz": 1.5},
            "unchecked": ["Electrode-to-skin impedance", "Neural origin of every sample",
                          "Motor-imagery decoding suitability"]
                         + (["Clipping rails"] if settings.adc_min is None else [])
                         + (["Absolute EEG amplitude"] if not settings.units_confirmed or settings.input_unit not in ("V", "µV") else [])}
