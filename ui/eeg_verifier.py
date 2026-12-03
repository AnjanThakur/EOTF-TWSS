"""Operator-guided acquisition verification for the connected LSL source."""
import json
import pandas as pd
import streamlit as st
from src.acquisition.verification import (
    BLOCK_SECONDS, BLOCKS, END, MARKER_PREFIX, posterior_channels, verify_eeg,
)


INSTRUCTIONS = {
    "EYES_OPEN": ("Eyes open", "Look at a stationary point and relax your face and jaw. Blink normally."),
    "EYES_CLOSED": ("Eyes closed", "Close gently, keep still and relax your face and jaw."),
    "BLINK_CONTROL": ("Blink control", "Keep your head and jaw still. Blink deliberately a few times, spaced apart."),
    "JAW_CONTROL": ("Jaw control", "Keep your eyes open. Briefly tense and relax your jaw a few times."),
}


@st.fragment(run_every="1s")
def render_verifier(monitor):
    state = st.session_state.get("eeg_verification")
    if state and (state["monitor"] is not monitor or monitor.started_at != state["capture"]
                  or (state["status"] == "complete" and not monitor.recorded_samples)):
        state = None
    st.subheader("EEG acquisition verifier")
    st.write("Check every channel for recording problems and look for an eyes-closed alpha response on selected back-of-head electrodes.")
    st.caption("Keep the electrodes, cables and reference fixed throughout. Part the hair at each measured site so the conductive pad reaches the scalp. Use a separate posterior setup check if your experiment uses only central electrodes.")
    if monitor is None:
        st.info("Connect your Chords stream in the Live Visualizer, then open this menu.")
        return

    if state is None:
        candidates = posterior_channels(monitor.settings)
        targets = st.multiselect("Posterior electrodes to check for alpha", candidates, default=list(candidates),
                                 help="Select verified positions before you see any results. O1, Oz and O2 are useful starting sites.")
        if not candidates:
            st.info("Your current montage has no O/PO electrode. You can check channel integrity and artefact pickup. For physiological evidence, first configure a verified posterior electrode in Acquisition Setup.")
        if not monitor.settings.placement_confirmed:
            st.info("Confirm the physical electrode positions and reference wiring in Acquisition Setup, then reconnect.")
        if monitor.recorded_samples or monitor.recording:
            st.info("Export and clear the previous recording in Record & Review to free the recording slot.")
        if monitor.rate < 64:
            st.info("Verification requires a source rate of at least 64 Hz.")
        if monitor.settings.max_record_seconds < BLOCK_SECONDS * len(BLOCKS) + 2:
            st.info("Set the diagnostic recording limit to at least 110 seconds. Use 180 seconds if you want more time between prompts.")
        allowed = (monitor.connected and monitor.settings.placement_confirmed and monitor.rate >= 64
                   and not monitor.recording and not monitor.recorded_samples
                   and monitor.settings.max_record_seconds >= BLOCK_SECONDS * len(BLOCKS) + 2)
        st.caption("An operator clicks through seven quiet blocks and two movement controls. Allow about two minutes. Keep this screen open during the check.")
        if st.button("Begin with eyes open", type="primary", disabled=not allowed):
            try:
                monitor.start_recording(first_marker=MARKER_PREFIX + BLOCKS[0])
                st.session_state.eeg_verification = {
                    "monitor": monitor, "capture": monitor.started_at, "targets": tuple(targets),
                    "index": 0, "started": monitor.events[-1]["timestamp"], "status": "running",
                }
                st.rerun(scope="app")
            except (RuntimeError, ValueError) as exc:
                st.error(str(exc))
        return

    if state["status"] == "running":
        if not monitor.recording:
            state.update(status="interrupted", error=monitor.error or "Recording ended before the last block.")
        else:
            show_block(monitor, state)

    if state["status"] == "complete":
        show_results(state["report"])
    elif state["status"] == "interrupted":
        st.warning(state["error"])

    if state["status"] != "running":
        if monitor.recorded_samples:
            st.download_button("Download originals, markers and available report", monitor.export(state.get("report")),
                               f"{monitor.settings.subject_id}_{monitor.settings.session_id}_verification.zip",
                               "application/zip", on_click="ignore")
        if st.button("Clear recording and start a new check", help="Download the original recording before clearing it."):
            monitor.clear_recording()
            del st.session_state.eeg_verification
            st.rerun(scope="app")


def show_block(monitor, state):
    index = state["index"]
    title, instruction = INSTRUCTIONS[BLOCKS[index]]
    st.progress(index / len(BLOCKS), text=f"Block {index + 1} of {len(BLOCKS)}")
    st.header(title)
    st.write(instruction)
    elapsed = max(0, monitor.clock() - state["started"])
    remaining = max(0, BLOCK_SECONDS - elapsed)
    st.caption(f"Stay in this condition for {remaining:.0f} more seconds." if remaining else "Ready for the next block.")
    if st.button("Finish and analyse" if index + 1 == len(BLOCKS) else "Next block",
                 type="primary", disabled=remaining > 0):
        try:
            if index + 1 < len(BLOCKS):
                monitor.add_marker(MARKER_PREFIX + BLOCKS[index + 1])
                state.update(index=index + 1, started=monitor.events[-1]["timestamp"])
            else:
                monitor.add_marker(END)
                monitor.finish_recording()
                samples, stamps, markers = monitor.recording_snapshot()
                if monitor.error:
                    raise ValueError(monitor.error)
                report = verify_eeg(samples, stamps, markers, monitor.rate, monitor.settings, state["targets"])
                report.update(subject_id=monitor.settings.subject_id, session_id=monitor.settings.session_id,
                              recording_started_at=monitor.started_at, publisher_channels=list(monitor.source.channel_names))
                state.update(status="complete", report=report)
        except (RuntimeError, ValueError) as exc:
            monitor.finish_recording()
            state.update(status="interrupted", error=str(exc))
        st.rerun(scope="app")

    if st.button("Stop check"):
        monitor.finish_recording()
        state.update(status="interrupted", error="Check stopped. Partial data can be downloaded for review.")
        st.rerun(scope="app")


def show_results(report):
    if report["alpha_evidence_detected"]:
        st.success("Repeatable posterior alpha detected. This supports EEG capture at the listed sites.")
    elif report["targets_declared_before_recording"]:
        st.warning("Alpha check inconclusive. Review the affected channels and compare a repeat recording.")
    else:
        st.info("Channel checks complete. No posterior electrode was selected for the alpha test.")
    if not report["all_channels_have_usable_quiet_windows"]:
        st.warning("At least one channel needs attention before collection. See its rejected-window reasons below.")

    rows = []
    for channel in report["channels"]:
        comparisons = channel["alpha_comparisons"]
        rows.append({"Channel": channel["channel"], "Result": channel["status"],
                     "Alpha comparisons meeting limits": f"{sum(bool(x and x['meets_criteria']) for x in comparisons)} / 3" if comparisons else "—",
                     "Blink response (× quiet)": channel["blink_low_frequency_ratio"],
                     "Jaw response (× quiet)": channel["jaw_high_frequency_ratio"]})
        with st.expander(f"{channel['channel']} · {channel['status']}"):
            st.write("Usable 2-second windows in each quiet block", channel["usable_quiet_windows_by_block"])
            for reason, count in channel["rejected_window_reasons"].items():
                st.write(f"{count} windows · {reason}")
            if comparisons:
                details = [dict(item or {}, comparison=i, available=item is not None)
                           for i, item in enumerate(comparisons, 1)]
                st.dataframe(pd.DataFrame(details), hide_index=True, width="stretch")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Blink response (× quiet)": st.column_config.NumberColumn(format="%.1f"),
        "Jaw response (× quiet)": st.column_config.NumberColumn(format="%.1f"),
    })
    st.caption("Blink and jaw ratios show how strongly the deliberate artefacts appear in each channel. The alpha check uses only quiet blocks and discards their transition periods.")
    st.caption("The limits are pilot heuristics. For a channel that needs attention, re-seat the pad on exposed scalp, check its cable and the shared reference, and repeat with the same placement.")
    st.caption("Outside the scope of this check: " + ", ".join(report["unchecked"]) + ".")
    if report["flagged_quiet_windows"]:
        with st.expander("Flagged times for preprocessing review"):
            st.caption("Times are relative to the first original sample.")
            st.dataframe(pd.DataFrame(report["flagged_quiet_windows"]), hide_index=True, width="stretch")
    st.download_button("Download verification report", json.dumps(report, indent=2, allow_nan=False),
                       "eeg_verification.json", "application/json", on_click="ignore")
