# TWSS BCI: first-stage EEG preprocessing

## Configurable acquisition workspace (December 2026)

The hardware-optional workspace is available without loading the classifier or
downloading an EEG dataset:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run ui/acquisition_app.py
# Or, after installing dependencies:
.\run_acquisition.ps1
```

The original `ui/app.py` entry point also includes the new acquisition menus,
alongside Dashboard, Held-Out Demo, Evaluation, Model Comparison and Research.
The trained model, frozen config, preprocessing, phase results and pinned
requirements are unchanged. There is no automatic live-classifier adapter,
resampling, model training, imagined-speech decoder or synthetic hardware fallback.

### Menus and workflow

**EEG Verifier** is a guided preflight check for a connected Chords LSL stream.
Part the hair at each intended location and check the pad contact, wiring and
reference before confirming placement in Acquisition Setup. Declare a real
posterior site such as O1, Oz or O2 for the physiological check. If the experiment
uses only central sites, run a separate posterior check and repeat the channel
integrity check on the actual experiment montage. Changing an electrode position
requires updating its label and repeating the check.

An operator advances through four eyes-open periods interleaved with three
eyes-closed periods, then separate blink and jaw controls. Allow at least 12
seconds per block and about two minutes total. The verifier compares each
eyes-closed period with both neighbouring eyes-open periods. It excludes the
transitions and quality-flagged windows for each channel. The alpha result uses
8–13 Hz power, its prominence above neighbouring frequencies and peak consistency
across the three comparisons. These thresholds are pilot heuristics. Blink and
jaw controls show the channel's response to deliberate artefacts and contribute
no samples to the alpha comparison.

The report lists usable windows and the reasons and times for rejected windows.
Repeatable posterior alpha supports EEG capture at the tested sites. The
remaining channels have acquisition results only. An inconclusive alpha result
calls for review and repeat capture. Impedance, the neural origin of every
sample and model performance require separate evidence. Download the ZIP with
the original signal, timestamps, markers and verification report for further
review before clearing the clip.

References: [Upside Down Labs recording guide](https://docs.upsidedownlabs.tech/guides/troubleshoot/recording_quality_eeg/index.html) and [posterior alpha reactivity study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3059127/).

1. **Acquisition Setup:** configure expected LSL rate/channel count, optional exact
   name/type/source-ID filters, intended electrode positions, confirmed incoming
   units, firmware notes and collection protocol. Apply before connecting.
2. **Live Visualizer:** select and connect a discovered LSL stream, or choose
   **Preview demo** to explore without hardware. Switch between original, filtered
   and spectrum views. Change the time window and scale, click a channel to focus
   it, and hover for a measurement. **Pause view** freezes the scope and enables
   history scrubbing while acquisition and recording continue. Expand **Channel
   checks and suggested fixes** for reasons and actions for flagged channels.
3. **Record & Review:** record a bounded diagnostic clip, add approximate operator
   markers, stop and export NPZ + metadata/events JSON in a ZIP. Diagnostic clips
   may contain artefacts; they are not accepted training trials. CSV/NPZ file
   review works without hardware. Extract `recording.npz` from an exported ZIP to
   review it. CSV counters are excluded from signal channels and discontinuities
   are reported; wrap modulus is not guessed. Missing timestamps are not invented.
4. **Calibration Setup:** balanced LEFT/RIGHT recording through the existing
   `CalibrationRunner`: rest 2 s, imagery 4 s, rest 2 s by default. Disconnect
   monitoring and clear/export its diagnostic clip first. Confirm placement and
   units. If a check fails, correct the problem and choose **Repeat this trial**.
   Use **Flag this attempt** if you see a blink, movement or loose lead. A repeat
   keeps the same trial ID and LEFT/RIGHT label, so the accepted schedule stays
   balanced. **Request stop** ends the run and keeps completed attempts on disk.
5. **Profiles & Guide:** export/import validated JSON profiles and review the
   carried-forward decisions. `configs/acquisition_profile.json` is an example
   default profile, importable through this menu. Settings persist for the current
   Streamlit session; export a profile to retain them after closing it.

### Live calibration files

The live runner uses the Chords LSL timestamps to keep the last full rest
window before the server cue and the first full imagery window after it.
Each accepted NPZ keeps the imagery in `eeg` and `timestamps` and the matching
rest in `rest_eeg` and `rest_timestamps`. Its JSON sidecar records the cue time,
publisher channel order, declared scalp positions, and checks for both phases.
The time between browser rendering and the server cue can vary.

Under `data/own/<participant>/<session>/`, the main `manifest.csv` lists
accepted trials. The `rejected/` folder retains failed attempts with their
attempt numbers, reasons, and any original samples captured before a failure.
`session.json` records the session state and accepted/rejected counts.
`acquisition_quality.json` summarises the Streamlit session and its settings.
Use the main manifest to select training candidates. A quality check cannot
identify every artefact or establish that a motor response is present.
Earlier imagery-only NPZs and simulated calibration retain their original
imagery fields.

### Frequency choices and source decisions

- **500 samples/s/channel** is the Beast acquisition target in the supplied NPG
  Lite Beast research plan (pp. 3–5 and 16). The app reads the actual LSL metadata
  and checks it against this expectation. A UI number does not change firmware.
- **160 Hz**, six FC3/FC4/C3/C4/CP3/CP4 channels and **8–30 Hz** remain the frozen
  PhysioNet baseline. Its model-specific preprocessing is not replaced by a
  configurable display filter.
- The supplied understanding report and stored frequency-analysis results describe
  **12–30 Hz** as the strongest exploratory band. It is labelled Research; it is
  not declared the best band for new people or Beast recordings.
- Additional display presets are broad EEG 0.5–45 Hz, blink 0.5–12 Hz, muscle
  70–150 Hz, heart 0.5–30 Hz, research 8–12/8–20 Hz, original samples and custom
  high/low-pass. These are project view presets, not exact copies of every Chords
  preset. Optional 50/60 Hz notch and filter order are configurable. Nyquist and
  passband limits are validated against the actual stream rate.

The named presets describe frequency ranges; they do not separate physiological
sources. Original LSL values, publisher channel labels and timestamps are retained
without guessed ADC scaling. Operator-declared positions and units are stored
separately. The inlet uses LSL clock-synchronised timestamps, not hardware packet
counters. Counters cannot be recovered if the publisher does not expose them.

Quality checks run before our display filters: timestamp integrity/observed rate,
flat signals, non-finite data, known clipping rails, mains power fraction, abrupt
transients and peak-to-peak amplitude when volts/microvolts are confirmed. Defaults
are provisional engineering thresholds, not validated EEG criteria or an SNR/
accuracy percentage. Impedance, anatomical placement and neural origin cannot be
certified by this screen. Gel electrodes must contact the scalp through parted
hair; fixing placement/contact comes before trying more filtering.

Continuous causal filtering retains state across chunks. Recording drains the
source in a background worker independent of UI redraws/menu switches, has a
configurable hard duration limit, and stops on timing/source failures. Monitoring
closes after five minutes without UI activity. Streamlit cues/operator markers are
not precision stimulus triggers. Actual Beast operation remains to be validated.

Official references:
[Beast setup](https://docs.upsidedownlabs.tech/kits/npg-lite-kits/npg-lite-beast/index.html),
[Chords filter documentation](https://docs.upsidedownlabs.tech/software/chords/chords-web/index.html#filters),
[MNE filtering](https://mne.tools/stable/auto_tutorials/preprocessing/25_background_filtering.html).

### Verification

```powershell
.venv/Scripts/python.exe -m pip install pytest==9.2.0
.venv/Scripts/python.exe -m pytest tests -q
```

Data-dependent legacy tests require the S001 R04/R08/R12 EDFs. The full recorded
run passed 104 tests, with one existing SRM test skipped because that optional
dataset is absent. Mock-LSL tests require local network discovery. Only tests
publish synthetic data; the application does not. All six frozen hashes match
the original freeze snapshot. See `results/acquisition_ui/verification.json`.

Install dependencies and run from the project root (PowerShell):

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe notebooks/test_load.py
```

Use `--no-show` to save the raw EEG plot without opening an interactive window.
Plots are saved in `notebooks/outputs/`. The browser initially shows 16 channels
over 10 seconds; interactive mode allows browsing the rest.

Place `S001R04.edf` in `data/physionet/` (optionally under `S001/`). The runner
also detects the existing `data/S001/S001R04.edf` layout without moving data.
An explicit path is interpreted relative to the current working directory:

```powershell
.venv/Scripts/python.exe notebooks/test_load.py data/S001/S001R08.edf --no-show
```

The loader accepts only R04/R08/R12 left/right motor-imagery runs. T1 maps to
left hand (label 1), T2 to right hand (label 2); T0/rest is ignored for epochs.
See the [PhysioNet dataset description](https://physionet.org/content/eegmmidb/1.0.0/).

`src/preprocessing/preprocess.py` exposes `load_eeg`, `extract_events`,
`create_epochs`, and `prepare_data`. It keeps EEG channels, applies an 8-30 Hz
band-pass to a copy of the continuous recording, and creates 0.5-3.5 second
epochs with `baseline=None`. No re-referencing or artifact correction is added.

```python
from src.preprocessing.preprocess import load_eeg, prepare_data

raw = load_eeg("data/S001/S001R04.edf")
epochs, X, y = prepare_data(raw)
```

`X` is in volts with axes `(epochs, channels, time_samples)`; `y` contains the
matching integer labels from retained epochs. MNE includes both time endpoints,
so a 3-second interval at 160 Hz contains 481 samples. Arrays are returned in
memory for later use.

## CSP + LDA baseline

```powershell
.venv/Scripts/python.exe -m src.models.train_csp_lda
```

The reusable training module loads S001 R04/R08/R12 using the preprocessing
module above. It selects exactly `FC3, FC4, C3, C4, CP3, CP4` in that order,
matching case and trailing periods and rejecting missing or ambiguous names.
Each run is filtered and epoched separately with the existing settings.

Evaluation holds out one entire run at a time. A fresh sklearn pipeline fits
MNE `CSP(n_components=4)` and `LinearDiscriminantAnalysis()` on the other two
runs. CSP is never fitted on held-out data. Confusion matrices use rows=true,
columns=predicted and class order `[1=LEFT, 2=RIGHT]`.

After evaluation, a separate pipeline is trained on all 45 trials and saved to
`models/csp_lda_s001.joblib`. The saved object is the sklearn pipeline itself:

```python
import joblib
model = joblib.load("models/csp_lda_s001.joblib")
predictions = model.predict(X)
```

Prediction input must already be preprocessed EEG in volts with shape
`(trials, 6, 481)`, at 160 Hz, in the exact channel order above, using the same
8-30 Hz filter and 0.5-3.5 second epochs with no baseline correction. Channel
selection and preprocessing are outside the saved CSP+LDA pipeline.
Use `--data-dir` and `--model-path` to override the default locations.
These scores evaluate held-out runs of S001, not generalization to new subjects.

## End-to-end inference simulator

```powershell
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m src.realtime.demo --no-audio
# All trials, optional pacing and confidence gate:
.venv/Scripts/python.exe -m src.realtime.demo --no-audio --limit 45 --threshold 0.7 --interval 3
# Speak accepted commands with pyttsx3:
.venv/Scripts/python.exe -m src.realtime.demo
```

The default demo replays six trials with no delay and a 70% confidence threshold.
S001 R04/R08/R12 are training data for the saved final model: these predictions
demonstrate inference only. No accuracy is computed. The separate held-out-run
evaluation remains in `models/training_report.txt`.

`dataset_stream.py` reuses `load_subject` and the existing preprocessing, yielding
one complete epoch at a time. Three seconds includes both endpoints (481 samples),
as during training. This is offline trial replay, not causal/live filtering.
`Trial` in `src/realtime/trial.py` defines the source boundary: preprocessed volts,
six channels in the established order, shape `(6, 481)`, optional actual label,
and a source identifier. A future hardware adapter can supply an iterable of
these trials to `run_demo` without changing inference or TWSS code, and reuse
the shared preprocessing upstream. LSL timing/buffering is implemented in
`src/acquisition/beast_stream.py`; the raw-live-to-preprocessed-Trial adapter and
hardware validation remain future work.

`predict_trial` returns the raw predicted class/name, the probability for that
class, actual label, and a gated decision. Below the threshold (or if probabilities
are unavailable), the decision is UNKNOWN; no command sentence or speech is
generated. Equality with the threshold is accepted. Probabilities are not a
validated reliability measure. LEFT maps to YES then "Yes."; RIGHT to NO then
"No.". `--no-audio` avoids importing/initializing the speech engine entirely.

## Streamlit MVP

Run `.venv/Scripts/python.exe -m streamlit run ui/app.py` from the project root.
Start Command consumes one trial. The sidebar threshold defaults to 0.70;
changing it rechecks the current trial without advancing the source. UNKNOWN
produces no word or sentence and disables Speak. Speech is off by default;
enable it and click Speak to play audio on the computer running Streamlit.
Actual labels appear in Debug Mode on Dashboard and always in Held-Out Demo.
Reset replay restarts the selected source.

`src/realtime/controller.py` accepts an iterable of existing `Trial` objects.
The UI's `create_controller` connects the dataset source to the saved model;
a future BeastStreamer can replace the source without changing preprocessing,
inference, or TWSS mapping. State is separate for each browser session.
Dashboard uses the frozen saved model and is a demonstration, not an accuracy
evaluation. Held-Out Demo fits a separate in-memory model on two runs and replays
only the third; changing subject/run resets the replay. Navigation also includes
Evaluation, Model Comparison and Research / About, using stored result reports.

Run tests: `.venv/Scripts/python.exe -m unittest discover -s tests -v`.

## Reviewed status and USB kit setup

Phase 1 remains frozen; Phase 2 comparison models and Phase 3 exploratory
features are separate research tools, not replacements for the deployed model.
See [the detailed review](docs/REVIEW_2026-10-02.md),
[USB-first Beast instructions](docs/USB_KIT_GUIDE.md), and
[Phase 3 reproducibility limitations](results/phase3/REPRODUCIBILITY_STATUS.md).
Raw calibration recordings under `data/own/` are ignored by Git.

Run the captured review checks with
`.venv/Scripts/python.exe scripts/validate_review.py`.
Exact stdout/stderr and exit codes are saved under `results/review_2026-10-02/`.

## Software research improvements (2026-10-02)

The frozen model/config/preprocessing and Phase-1 result files remain unchanged.
Reproduce separate experiments with:

```powershell
.venv/Scripts/python.exe -m scripts.run_research_experiments
.venv/Scripts/python.exe -m scripts.reproduce_phase3
.venv/Scripts/python.exe -m scripts.validate_software_improvements
```

The first command exports frozen-score analysis, six predefined montages, four
bands, held-out confidence/rejection, CSP interpretation and deterministic Phase-2
reproduction. Use `--tasks analysis channels bands confidence csp phase2` to choose
stages; confidence needs the completed band report. New experiment settings/results
are kept outside Phase 1 and historical Phase 2. No exploratory leader is deployed.

The SRM dataset is now under ignored `data/srm/ds003775/` (634 objects, 4.82 GB).
The Phase-3 command uses the existing five-subject limit, validates staging outputs
before promoting them and preserves the original artifacts in
`results/phase3_historical/`. One sub-041 EDF has an invalid date-second field;
the inventory records that source-file failure. The real subset loader test runs.

See [technical overview](docs/TWSS_TECHNICAL_OVERVIEW.md),
[literature review](docs/LITERATURE_REVIEW.md), and
[detailed software improvements report](reports/software_improvements_report.md).
