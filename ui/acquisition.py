"""Configurable acquisition workspace shared by both Streamlit entry points."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from src.acquisition.beast_stream import discover_streams
from src.acquisition.calibration_job import CalibrationJob
from src.acquisition.monitor import AcquisitionMonitor, ContinuousFilter, read_recording
from src.acquisition.quality import assess_quality, quality_actions
from src.acquisition.settings import AcquisitionSettings, PRESETS, UNITS
from ui.eeg_scope import demo_scope, render_scope, scope_payload
from ui.eeg_verifier import render_verifier

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["Signal Quality", "Acquisition Setup", "EEG Verifier", "Record & Review", "Calibration Setup", "Profiles & Guide"]


def acquisition_label(page):
    return "Live Visualizer" if page == "Signal Quality" else page


def settings():
    if "acq_settings" not in st.session_state:
        st.session_state.acq_settings = AcquisitionSettings()
    return st.session_state.acq_settings


def monitor():
    return st.session_state.get("acq_monitor")


def busy():
    m, job = monitor(), st.session_state.get("acq_job")
    return bool((m and (m.recording or m.recorded_samples)) or (job and job.running))


def apply_settings(value):
    value.validate()
    if busy():
        raise ValueError("Stop calibration, or export and clear the diagnostic clip before changing settings.")
    m = monitor()
    if m:
        m.stop()
    st.session_state.pop("acq_monitor", None)
    st.session_state.acq_settings = value


def render_setup():
    s = settings()
    st.subheader("Acquisition setup")
    st.info("Beast target: 500 samples/s per channel. Sampling rate is read from LSL; the expectation below cannot reprogram the device.")
    st.caption("Acquisition frequency (samples/s) and filter passband (Hz) are different settings. There is no universal best EEG frequency.")
    connection, filtering, collection = st.tabs(["Connection & electrodes", "Filters & quality rules", "Collection protocol"])
    with connection:
        left, right = st.columns(2)
        with left:
            rate = st.number_input("Expected source sampling rate (Hz)", 20.0, 10000.0, float(s.expected_rate), step=10.0, key="acq_rate")
            count = st.number_input("Expected biosignal channels", 1, 6, s.expected_channels, key="acq_count")
            name = st.text_input("LSL stream name (optional exact match)", s.stream_name, key="acq_name")
            kind = st.text_input("LSL stream type (optional exact match)", s.stream_type, key="acq_type")
            sid = st.text_input("LSL source ID (optional exact match)", s.source_id, key="acq_source")
            firmware = st.text_input("Firmware version / commit", s.firmware, key="acq_firmware")
        with right:
            positions = st.text_input("Intended electrode positions, in acquisition order", ", ".join(s.channel_positions), key="acq_positions")
            st.caption("These are operator declarations. Publisher channel labels are retained separately. A battery/counter channel must not be labelled as scalp EEG.")
            placement = st.checkbox("I checked electrode placement and reference wiring", s.placement_confirmed, key="acq_placement", help="Confirm measured scalp positions, conductive scalp contact, and reference/common-negative connections on your board.")
            unit = st.selectbox("Incoming sample units", UNITS, index=UNITS.index(s.input_unit), key="acq_units")
            confirmed = st.checkbox("I verified these units from the publisher / device configuration", s.units_confirmed, key="acq_units_confirmed")
            st.caption("No ADC-to-volts conversion is guessed. Declaring units does not scale or change samples.")
    with filtering:
        st.caption("View presets only. They do not change the frozen model, and do not identify brain/eye/muscle sources.")
        preset = st.selectbox("Filter preset", list(PRESETS), index=list(PRESETS).index(s.preset), key="acq_preset")
        pair = PRESETS[preset]
        if preset != "Custom":
            st.write("Passband:", "Original samples (no software band-pass)" if pair == (None, None) else f"{pair[0]:g}–{pair[1]:g} Hz")
        a, b, c = st.columns(3)
        custom_lo = a.number_input("Custom high-pass (Hz; 0 = off)", 0.0, 4000.0, float(s.low_hz or 0), disabled=preset != "Custom", key="acq_lo")
        custom_hi = b.number_input("Custom low-pass (Hz; 0 = off)", 0.0, 4000.0, float(s.high_hz or 0), disabled=preset != "Custom", key="acq_hi")
        notch_label = c.selectbox("Display notch", ["Off", "50 Hz", "60 Hz"], index=[None, 50, 60].index(s.notch_hz), key="acq_notch")
        order = a.number_input("Display filter order", 1, 8, s.filter_order, key="acq_order")
        window = b.slider("Waveform history (seconds)", 3, 30, int(s.window_seconds), key="acq_window")
        quality_duration = c.number_input("Quality window (seconds)", 2.0, 10.0, float(s.quality_seconds), key="acq_quality_window")
        st.markdown("**Quality thresholds — provisional, to validate on our recordings**")
        a, b, c = st.columns(3)
        mains = a.selectbox("Mains frequency to inspect (Hz)", [50.0, 60.0], index=int(s.line_hz == 60), key="acq_mains")
        ratio = b.slider("Maximum mains power fraction", 0.01, 0.90, float(s.line_ratio_limit), 0.01, key="acq_line_ratio")
        amplitude = c.number_input("Maximum peak-to-peak (µV)", 10.0, 5000.0, float(s.peak_to_peak_uv_limit), key="acq_amplitude", help="Only evaluated when the incoming units are confirmed as volts or microvolts; never applied to uncalibrated ADC counts.")
        jumps = a.number_input("Abrupt-change robust z limit", 3.0, 100.0, float(s.jump_z_limit), key="acq_jumps")
        rails = st.checkbox("I know the minimum/maximum incoming values for clipping detection", s.adc_min is not None, key="acq_rails")
        lo_rail = b.number_input("Lower rail, in incoming units", value=float(s.adc_min if s.adc_min is not None else 0), disabled=not rails, key="acq_rail_low")
        hi_rail = c.number_input("Upper rail, in incoming units", value=float(s.adc_max if s.adc_max is not None else 4095), disabled=not rails, key="acq_rail_high")
        st.caption("0 and 4095 apply only if the incoming stream really contains unsigned 12-bit ADC counts. Never use these for scaled/centred signals without verification.")
    with collection:
        a, b, c = st.columns(3)
        subject = a.text_input("Participant ID", s.subject_id, key="acq_subject")
        session = b.text_input("Session ID", s.session_id, key="acq_session")
        trials = c.number_input("Trials per class (LEFT / RIGHT)", 1, 50, s.trials_per_class, key="acq_trials")
        rest = a.number_input("Rest before/after trial (seconds)", 0.5, 30.0, float(s.rest_seconds), key="acq_rest")
        imagery = b.number_input("Imagery duration (seconds)", 2.0, 30.0, float(s.imagery_seconds), key="acq_imagery")
        seed = c.number_input("Trial randomisation seed", 0, 2**32 - 1, s.seed, key="acq_seed")
        limit = a.number_input("Maximum diagnostic recording duration (seconds)", 5.0, 600.0, float(s.max_record_seconds), key="acq_limit")
        notes = st.text_area("Electrode / participant / acquisition notes", s.notes, key="acq_notes")
    if st.button("Apply acquisition settings", type="primary", key="acq_apply", disabled=busy()):
        try:
            low, high = (custom_lo or None, custom_hi or None) if preset == "Custom" else pair
            value = replace(s, expected_rate=rate, expected_channels=count, stream_name=name.strip(), stream_type=kind.strip(), source_id=sid.strip(),
                            channel_positions=tuple(x.strip() for x in positions.split(",")), placement_confirmed=placement,
                            input_unit=unit, units_confirmed=confirmed, firmware=firmware, preset=preset,
                            low_hz=low, high_hz=high, notch_hz={"Off": None, "50 Hz": 50.0, "60 Hz": 60.0}[notch_label],
                            filter_order=order, window_seconds=float(window), quality_seconds=quality_duration, line_hz=mains,
                            line_ratio_limit=ratio, peak_to_peak_uv_limit=amplitude, jump_z_limit=jumps,
                            adc_min=lo_rail if rails else None, adc_max=hi_rail if rails else None,
                            subject_id=subject, session_id=session, trials_per_class=trials, rest_seconds=rest,
                            imagery_seconds=imagery, seed=seed, max_record_seconds=limit, notes=notes)
            apply_settings(value)
            st.success("Settings applied. Reconnect in the Live Visualizer to use them.")
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
    st.download_button("Export active acquisition profile", settings().to_json(), "twss_acquisition_profile.json", "application/json")


def connection_controls():
    s, m = settings(), monitor()
    job = st.session_state.get("acq_job")
    calibration_running = bool(job and job.running)
    a, b, c, d = st.columns(4)
    if a.button("Discover streams", disabled=bool(m and m.connected) or calibration_running, key="acq_discover", width="stretch"):
        try:
            with st.spinner("Looking for LSL streams…"):
                found = discover_streams(name=s.stream_name or None, stream_type=s.stream_type or None, source_id=s.source_id or None)
            st.session_state.acq_discovered = [{"name": x.name(), "type": x.type(), "source_id": x.source_id(),
                                               "channels": x.channel_count(), "rate": x.nominal_srate()} for x in found]
            st.session_state.pop("acq_selected", None)
            if not found:
                st.warning("No matching stream found. Start LSL publishing in Chords and try discovery again.")
        except Exception as exc:
            st.error(f"Discovery failed: {exc}")
    choices = st.session_state.get("acq_discovered", [])
    selected = st.selectbox("Discovered stream", range(len(choices)), format_func=lambda i: f"{choices[i]['name']} · {choices[i]['type']} · {choices[i]['channels']} ch · {choices[i]['rate']:g} Hz · {choices[i]['source_id']}", key="acq_selected") if choices else None
    if b.button("Connect", disabled=bool(m and m.connected) or busy(), key="acq_connect", type="primary", width="stretch"):
        value = s
        if selected is not None:
            chosen = choices[selected]
            value = replace(s, stream_name=chosen["name"], stream_type=chosen["type"], source_id=chosen["source_id"])
        try:
            fresh = AcquisitionMonitor(value)
            fresh.start()
            st.session_state.acq_monitor = fresh
            st.session_state.acq_settings = value
            st.session_state.acq_preview = False
            st.rerun()
        except Exception as exc:
            st.error(f"Connection failed: {exc}")
    if c.button("Disconnect", disabled=not (m and m.connected), key="acq_disconnect", width="stretch"):
        m.stop()
        st.rerun()
    preview = st.session_state.get("acq_preview", False)
    if d.button("Exit demo" if preview else "Preview demo", disabled=bool(m and m.connected) or calibration_running,
                key="acq_preview_toggle", width="stretch"):
        st.session_state.acq_preview = not preview
        st.rerun()


def quality_table(report):
    rows = [{"Channel": c["channel"], "Status": c["status"],
             "Peak-to-peak (µV)": c["peak_to_peak_uv"], "Mains power fraction": c["line_power_ratio"],
             "Clipped fraction": c["clipped_fraction"], "Reasons": "; ".join(c["reasons"]) or "No configured limit exceeded",
             "Not assessed": "; ".join(c["unassessed"])} for c in report["channels"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Peak-to-peak (µV)": st.column_config.NumberColumn(format="%.1f"),
        "Mains power fraction": st.column_config.NumberColumn(format="%.3f"),
        "Clipped fraction": st.column_config.NumberColumn(format="%.3f"),
    })
    st.caption(report["interpretation"])


def show_quality_actions(report):
    for item in quality_actions(report):
        names = item["channels"]
        scope = "All channels" if len(names) == len(report["channels"]) else ", ".join(names)
        st.write(f"**{scope}** · {item['action']}")


@st.fragment(run_every="500ms")
def live_panel(preview_allowed=False):
    s, m = settings(), monitor()
    if preview_allowed and st.session_state.get("acq_preview") and not (m and m.connected):
        render_scope(demo_scope(s), "live_eeg_scope")
        st.caption("Simulated preview. C3 has added mains interference so you can inspect it in Spectrum and compare the filtered trace.")
        return
    if m is None:
        empty = np.empty((s.expected_channels, 0))
        render_scope(scope_payload(empty, empty, [], s.expected_rate, s.channel_positions, s.input_unit,
                                   status="Not connected", identity="offline", history_seconds=s.window_seconds),
                     "live_eeg_scope")
        return
    raw, filtered, stamps = m.snapshot()
    n = int(np.ceil(m.rate * m.settings.quality_seconds))
    report = assess_quality(raw[:, -n:], stamps[-n:], m.rate, m.settings) if raw.shape[1] else None
    payload = scope_payload(raw, filtered, stamps, m.rate, m.settings.channel_positions, m.settings.input_unit,
                            report, status="Live" if m.connected else "Disconnected", identity=f"lsl:{id(m)}",
                            preset=m.settings.preset, verified_units=m.settings.units_confirmed, markers=tuple(m.events),
                            line_hz=m.settings.line_hz, history_seconds=m.settings.window_seconds,
                            recording_seconds=m.recorded_samples / m.rate if m.recording else None)
    render_scope(payload, "live_eeg_scope")
    if m.error:
        st.error(m.error)
    if m.recorded_samples and not m.recording:
        st.caption(f"Captured {m.recorded_samples / m.rate:.1f} s. Export the original clip in Record & Review.")
    if report is not None:
        with st.expander("Channel checks and suggested fixes"):
            if not report["passes_configured_checks"]:
                show_quality_actions(report)
            quality_table(report)
            observed = report["observed_rate"]
            st.caption(f"Observed rate {observed:.2f} Hz. " if observed else "Observed rate unavailable.")
            st.caption("Publisher channel labels: " + ", ".join(m.source.channel_names))


def render_quality():
    st.title("EEG Visualizer")
    st.caption("Connect a Chords LSL source or open the demo to explore the controls.")
    connection_controls()
    live_panel(preview_allowed=True)
    with st.expander("Using the visualizer"):
        st.write("Click a channel to focus it. Hover over a trace to measure a sample. Pause view freezes the display while acquisition and recording continue. Use Review history to scrub the paused buffer.")
        st.write("Channel flags report configured signal checks. Confirm scalp placement and reference contact separately.")


def render_recording():
    st.subheader("Record & review")
    st.caption("Diagnostic clips may include bad signals: they are saved with quality flags, not accepted as clean training trials.")
    m = monitor()
    a, b, c = st.columns(3)
    if a.button("Start diagnostic recording", disabled=not (m and m.connected) or bool(m and (m.recording or m.recorded_samples)), key="acq_record"):
        try:
            m.start_recording()
        except Exception as exc:
            st.error(str(exc))
    if b.button("Stop recording", disabled=not (m and m.recording), key="acq_stop_record"):
        m.finish_recording()
    if c.button("Clear previous clip", disabled=not (m and m.recorded_samples) or bool(m and m.recording), key="acq_clear"):
        m.clear_recording()
    marker = st.selectbox("Operator event marker", ["REST", "EYES_OPEN", "EYES_CLOSED", "BLINK", "JAW_MOVEMENT", "LEFT", "RIGHT"], key="acq_marker")
    if st.button("Add event marker", disabled=not (m and m.recording), key="acq_add_marker"):
        m.add_marker(marker)
        st.success(f"Marked {marker}; UI timing is approximate.")
    if m and m.recorded_samples and not m.recording:
        st.download_button("Download original recording + metadata + events", m.export(),
                           f"{m.settings.subject_id}_{m.settings.session_id}_diagnostic.zip", "application/zip", key="acq_download")
    live_panel()
    st.divider()
    st.markdown("**Review a recording**")
    upload = st.file_uploader("Original NPZ or CSV (max 25 MB)", type=["npz", "csv"], key="acq_review_file")
    st.caption("NPZ uses its saved rate. CSV uses the expected rate in Acquisition Setup; Counter is excluded from signal channels. Missing timestamps are reported, never invented.")
    if upload:
        try:
            raw, stamps, rate, names, meta = read_recording(upload.getvalue(), Path(upload.name).suffix, settings())
            report = assess_quality(raw, stamps, rate, settings())
            s = settings()
            duration = raw.shape[1] / rate
            n = min(raw.shape[1], int(rate * s.window_seconds))
            end = n
            if n < raw.shape[1]:
                end_sec = st.slider("Window ends at (s from file start)", n / rate, duration, n / rate)
                end = min(raw.shape[1], int(round(end_sec * rate)))
            section = slice(end - n, end)
            # Settle the causal filter with earlier samples where available.
            lead = max(0, end - n - int(rate * s.window_seconds))
            viewed = ContinuousFilter(s, rate).apply(raw[:, lead:end])[:, -n:]
            saved_settings = meta.get("settings", {})
            saved_unit = saved_settings.get("input_unit", "unknown")
            unit_ok = saved_unit in UNITS and saved_settings.get("units_confirmed") is True
            payload = scope_payload(raw[:, section], viewed, stamps[section], rate, names or s.channel_positions,
                                    saved_unit, status="Reviewing file", identity=f"file:{upload.file_id}:{end}",
                                    preset=s.preset, verified_units=unit_ok, markers=meta.get("events", ()),
                                    line_hz=s.line_hz, history_seconds=s.window_seconds)
            render_scope(payload, "review_eeg_scope")
            quality_table(report)
            with st.expander("Saved recording metadata"):
                st.json(meta)
            st.download_button("Download quality report", json.dumps(report, indent=2), "signal_quality.json", "application/json")
        except Exception as exc:
            st.error(f"Cannot review recording: {exc}")


@st.fragment(run_every="250ms")
def calibration_status():
    job = st.session_state.get("acq_job")
    if job:
        st.metric("Calibration status", job.state)
        if job.running:
            pending = job.pending_retry
            if pending and job.state == "awaiting retry":
                st.warning(f"Trial {pending['trial_id']} · {pending['label']} · attempt {pending['attempt']} needs a repeat.")
                st.caption(f"{pending['accepted_count']} accepted trials. This attempt is saved in the rejected folder.")
                for problem in pending["problems"]:
                    st.write(problem)
                for phase, report in pending["quality"].items():
                    if not report["passes_configured_checks"]:
                        st.write(f"**{phase.capitalize()} findings**")
                        show_quality_actions(report)
                if st.button("Repeat this trial", type="primary", key="acq_repeat",
                             disabled=job.cancelled.is_set()):
                    job.request_repeat()
            else:
                st.markdown(f"### {job.cue}")
                attempt = job.current_attempt
                if attempt:
                    trial_id, _, number = attempt
                    st.caption(f"Trial {trial_id} of {job.settings.trials_per_class * 2} · Attempt {number}")
                    if st.button("Flag this attempt", key=f"acq_flag_{trial_id}_{number}",
                                 disabled=job.cancelled.is_set(), help="Use for a blink, movement or loose lead you notice."):
                        if job.request_flag(attempt):
                            st.info("Flagged. The original attempt will be saved and offered for repeat.")
                        else:
                            st.info("That attempt has already finished.")
            if st.button("Request stop", key="acq_cancel"):
                job.request_stop()
            if job.cancelled.is_set():
                st.info("Stopping calibration. Completed attempts remain saved.")
        if job.error:
            st.warning(job.error)
        if not job.running and job.thread is not None:
            st.caption(f"Session folder: data/own/{job.settings.subject_id}/{job.settings.session_id}")
            st.caption(f"Accepted trials: {len(job.paths)}. Review rejected attempts in the rejected/ subfolder.")


def render_calibration():
    s, m = settings(), monitor()
    st.subheader("Calibration setup")
    st.write(f"Participant **{s.subject_id}** · Session **{s.session_id}** · **{s.trials_per_class} trials per class** · Seed **{s.seed}**")
    st.write(f"REST {s.rest_seconds:g} s → LEFT or RIGHT cue → imagery {s.imagery_seconds:g} s → REST {s.rest_seconds:g} s")
    st.caption("Each trial saves original pre-cue rest and imagery samples, timestamps and quality checks. Flagged attempts pause for a repeat.")
    st.info("Check signals in the Live Visualizer and disconnect the monitor before calibration. Leave Chords running and keep this screen visible for cues. The cue timestamp marks the server update. The browser may display it later.")
    job = st.session_state.get("acq_job")
    enabled = bool(s.placement_confirmed and s.units_confirmed and s.input_unit != "unknown"
                   and not (m and (m.connected or m.recorded_samples)) and not (job and job.running))
    if not enabled:
        st.caption("Start requires confirmed positions/units, no active monitoring connection or unexported diagnostic clip, and no calibration already running.")
    if st.button("Start balanced LEFT / RIGHT calibration", disabled=not enabled, type="primary", key="acq_start_calibration"):
        try:
            job = CalibrationJob(s, ROOT / "data" / "own")
            job.start()
            st.session_state.acq_job = job
        except Exception as exc:
            st.error(str(exc))
    calibration_status()


def render_profiles():
    st.subheader("Profiles & guide")
    st.download_button("Download active settings", settings().to_json(), "twss_acquisition_profile.json", "application/json")
    uploaded = st.file_uploader("Import acquisition settings JSON", type=["json"], key="acq_profile_upload")
    if st.button("Apply imported profile", disabled=uploaded is None or busy(), key="acq_import"):
        try:
            apply_settings(AcquisitionSettings.from_json(uploaded.getvalue().decode("utf-8")))
            for key in list(st.session_state):
                if key.startswith("acq_") and key not in ("acq_settings", "acq_profile_upload"):
                    del st.session_state[key]
            st.success("Imported. Open Acquisition Setup to inspect the active settings.")
        except Exception as exc:
            st.error(f"Profile not applied: {exc}")
    with st.expander("Active settings", expanded=False):
        st.json(json.loads(settings().to_json()))
    st.markdown("""
**Decisions carried forward**

- Beast acquisition target: **500 samples/s per biosignal channel**. Verify live metadata and timing.
- Frozen PhysioNet baseline: **160 Hz**, **FC3 / FC4 / C3 / C4 / CP3 / CP4**, **8–30 Hz**, **0.5–3.5 s** epochs, CSP(4)+LDA. This workspace never edits those settings.
- **12–30 Hz** was strongest in the earlier exploratory band comparison. It is a research view preset, not an independently confirmed hardware optimum.
- Keep original LSL values, timestamps, operator-declared positions, units, firmware notes and event markers.
- Brain/Eye/Muscle labels select frequency ranges; they do not separate physiological sources.
- Part hair so the conductive electrode surface reaches the scalp. Check the reference/common-negative wiring against your actual board revision.
- Blink and jaw responses are artefacts for EEG; they do not prove clean brain activity. Use a labelled eyes-open/eyes-closed recording as supporting evidence, not an automatic authenticity test.
- No impedance/kΩ or “EEG accuracy percentage” is invented. Quality thresholds here are provisional and require validation.

**Source documents reviewed**

NPG Lite Beast Dataset and Implementation Research Plan (pp. 3–5, 16–18), TWSS BCI Complete Understanding Report (frequency comparison and hardware-validation sections), and the current frozen config.

Official references: [Beast setup](https://docs.upsidedownlabs.tech/kits/npg-lite-kits/npg-lite-beast/index.html), [Chords filters](https://docs.upsidedownlabs.tech/software/chords/chords-web/index.html#filters), [MNE filtering](https://mne.tools/stable/auto_tutorials/preprocessing/25_background_filtering.html).
""")


@st.fragment(run_every="1s")
def keep_connection_alive():
    m = monitor()
    if m:
        m.touch()


def render_acquisition(page):
    settings()
    keep_connection_alive()
    {"Acquisition Setup": render_setup, "Signal Quality": render_quality,
     "EEG Verifier": lambda: render_verifier(monitor()),
     "Record & Review": render_recording, "Calibration Setup": render_calibration,
     "Profiles & Guide": render_profiles}[page]()
