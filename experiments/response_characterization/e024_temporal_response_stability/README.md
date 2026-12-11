# RC-010. Task 3 response stability and temporal generalization

**In progress. Steps 1–3 completed 4 December 2026; step 4 decoder feasibility completed 11 December 2026.** Reference: E024.
[Research plan](../../../Docs/RC010_TEMPORAL_RESPONSE_STABILITY_PLAN.md) ·
[Step 1 methods/results](../../../Docs/RC010_STEP1_CHRONOLOGY_AUDIT.md) ·
[Audit report](../../../Docs/Reports/RC-010/index.html)

[Measurement/model specification](../../../Docs/RC010_RESPONSE_MEASUREMENTS_AND_ANALYSIS.md) ·
[Response findings](../../../Docs/RC010_RESPONSE_TRENDS.md) ·
[Interactive response report](../../../Docs/Reports/RC-010-responses/index.html)

## Symmetric temporal-decoder feasibility

Completed 11 December 2026: [methods/results](../../../Docs/RC010_TEMPORAL_DECODER_FEASIBILITY.md) ·
[Interactive support report](../../../Docs/Reports/RC-010-feasibility/index.html).

```powershell
& ./.venv/Scripts/python.exe -m experiments.response_characterization.e024_temporal_response_stability.feasibility
```

Reuses the hash-verified step-1 manifest without loading EEG features or fitting classifiers.
The agreed boundaries are early train 1–8, early test 9–15, late train 16–23, late test 24–30;
original positions and QC failures remain in history. Local output defaults to
`output/rc010_temporal_feasibility_20261211`; `--audit`, `--output` and `--docs` override paths.
All 50 reviewed blocks are counted. Seven blocks across five participants pass the minimum
two-training/one-test-per-amplitude rule in both periods; one passes two-training/two-test.
The same blocks pass before EEG QC: 43 fail because the original amplitude sequence does not
meet the phase quotas. Each eligible decoder can use only six matched training observations.
The saved split manifest, phase counts, per-block deficits and hashes make this result reproducible.
The self-contained support report groups status/participant/waveform selectors, trial-versus-current
plots and phase × amplitude counts in one section. It retains EEG exclusions, highlights exact
shortages and distinguishes trial EEG validity from whole-block decoder eligibility.
This support audit is preserved independently of the decoder run below. The current-monitor timing investigation is deferred.

## Temporal amplitude decoding (step 4 feasibility)

[Frozen specification](../../../Docs/RC010_TEMPORAL_DECODING_SPECIFICATION.md) ·
[Decoder results](../../../Docs/RC010_TEMPORAL_DECODING_RESULTS.md) ·
[Interactive decoder report](../../../Docs/Reports/RC-010-decoding/index.html).

```powershell
& ./.venv/Scripts/python.exe -m experiments.response_characterization.e024_temporal_response_stability.decoding --stage plan
& ./.venv/Scripts/python.exe -m experiments.response_characterization.e024_temporal_response_stability.decoding --stage fit
& ./.venv/Scripts/python.exe -m experiments.response_characterization.e024_temporal_response_stability.decoding --stage report
```

Defaults: audited `output/rc010_temporal_feasibility_20261211`, measurement archive
`output/rc010_measurements_20261204`, output `output/rc010_temporal_decoding_20261211`.
The plan stage freezes 100 selections (seed 20261211) before fitting; changed frozen settings or
code require a fresh output directory. Each block and period uses two trials per amplitude for
training and one for testing. Pre/post use identical selections and four disjoint chronological
phases. Both early/late models predict the same independent early/late test sets in each draw.

Features are 54 fixed baseline-subtracted mean voltages (six ROI electrodes × nine 50-ms bins).
Training-only standardization precedes `LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')`
with equal priors. No tuning, feature selection, PCA, trial recovery or extra filtering is used.
The fit verifies input hashes, physical trial IDs, QC, class counts and train/test separation.

Participant-weighted mean post BA: early→early 39.0%, early→late 41.9%, late→early 43.5%,
late→late 30.1%. Pre values are 33.6%, 24.9%, 28.0%, 37.2%, respectively. The averaged post
scores do not show transfer loss followed by late-calibration recovery. These are descriptive
feasibility results, not formal above-chance findings. The 100 selections reuse trials and their
P10–P90 ranges are not confidence intervals. Report data include seven blocks/five participants,
all class recalls and confusion matrices, first-draw scores and selection sensitivity.

Local outputs: frozen protocol/selections, all `predictions.csv`, `scores.csv`, fit diagnostics,
block/participant/cohort summaries, paired temporal and pre/post differences, and source/output
hashes. The HTML embeds compact scores and confusion counts; no EEG features or trial IDs.
Weight/pattern comparison and current-monitor timing checks remain deferred.

## Implemented scope

Chronology, trigger/timestamp integrity, metadata-only early/late class support, verified voltage/rating
measurements, within-block response trends and seven-block temporal-decoder feasibility. Weight comparisons remain pending.

## Response measurements and trends (steps 2–3)

```powershell
& ./.venv/Scripts/python.exe -m experiments.response_characterization.e024_temporal_response_stability.responses
```

Use `--stage extract`, `--stage fit` or `--stage report` to run a single stage. Defaults:

| Argument | Location |
| --- | --- |
| `--audit` | `output/rc010_step1_chronology_20261204` |
| `--montage` | `output/rc008_task3_reviewed_montage_20261113` |
| `--measurements` | `output/rc010_measurements_20261204` |
| `--output` | `output/rc010_response_trends_20261204` |

Raw extraction verifies XDF hashes and event identity, applies the existing 62-channel average reference,
and calculates uncorrected nine-bin pre/post voltages and separate baseline means. Means accumulate in
float64 to handle large raw offsets. Prior QC is reproduced; reconstructed corrected features agree with
the old float32 cache to within 0.02011 µV. Thirty-three retained example epochs independently verify the
bin and baseline summaries. Per-recording caches carry source/extractor/row hashes; use a fresh measurement
directory if these differ. Existing raw inputs, old numerical outputs and the separate audit are preserved.

The primary model is `voltage ~ amplitude tier + original repetition + baseline voltage`, fitted separately
within participant/waveform/electrode/period. A repetition coefficient describes the model-estimated change
from original trial 1 to 30 at fixed amplitude and baseline. Primary inference uses the six fixed electrodes,
nine bins and post/pre/post-minus-pre contrasts (162 total). Exact participant-vector sign flips preserve
within-participant dependence; max-t correction applies within the specified family. The independent and
jointly symmetric participant-effect assumption is explicit. Bootstrap intervals resample participants and
are marginal, not simultaneous. Individual coefficients and all-electrode maps are descriptive.

Fixed subtraction, stimulus-history adjustment and elapsed-time replacement are predefined sensitivities.
Ratings use eight separate provisional intensity scores, retaining individual zeros and excluding failed/
incomplete reports. Primary rating analysis uses 1,426 EEG/report-eligible trials; the all-valid-report
sensitivity uses 1,457 trials. Cohort averages give each waveform and participant equal weight.

Main result: no primary voltage contrast survives the 162-contrast correction (minimum adjusted p=.3613).
The Electric score declines by about 0.442 points across the block (eight-score adjusted p=.03125).
Fixed baseline subtraction yields two post 100–150 ms findings (CP6, P4), absent under primary inference.
Baseline/repetition collinearity and near-identical elapsed-time ordering constrain interpretation.
These are response associations, not evidence from a temporal decoder.

Local measurement outputs: `measurements.npz`, `trials.csv`, `extraction_checks.csv`,
`measurement_summary.json` and source-verified per-recording caches. Model outputs: `trends.npz`,
`cohort_voltage.csv`, `waveform_voltage.csv`, `cohort_ratings.csv`, `waveform_ratings.csv`,
`baseline_trends.csv`, `model_diagnostics.csv`, `cells.csv`, `trial_summaries.json`, `summary.json`
and `report_provenance.json`. The independent response HTML is approximately 6.8 MB, contains derived
summaries rather than continuous EEG, and works without network requests.

The remainder of this guide documents the chronology-audit stage.

The audit retains 1,501 accepted Task 3 markers from participants 3–12 in 11 recordings:
1,500 reviewed trial matches, plus one unmatched participant 9 marker retained as history.
There are 50 reviewed blocks, each with ten trials at each of three amplitude tiers.
Existing full-montage QC leaves 1,469 EEG trials; 1,426 also have nonempty sensation reports.
Behavioral-response flags and EEG quality flags remain separate.

## Run from the repository root

```powershell
& ./.venv/Scripts/python.exe -m experiments.response_characterization.e024_temporal_response_stability
```

Defaults:

| Argument | Local input/output |
| --- | --- |
| `--extraction` | `output/e017_task3_charge_reviewed_20261113/extraction` |
| `--montage` | `output/rc008_task3_reviewed_montage_20261113` |
| `--cache` | `output/rc010_timeline_cache_20261204` |
| `--output` | `output/rc010_step1_chronology_20261204` |
| `--docs` | `Docs` |

Requires the existing reviewed inputs and raw XDF files recorded in the extraction audit.
First run verifies raw-file SHA256 hashes and scans only trigger samples and timestamps via a
chunk-reduction callback. SAGA timestamps are neither synchronized across streams nor dejittered.
Subsequent runs verify the scanner/cache signatures and output hashes, then reuse the scan;
they do not reread/hash raw XDF files. Use a new `--cache` path to force fresh raw verification
or when changing the scanner. A changed/inconsistent existing cache fails explicitly.

The master CSV hash and reviewed mapping are checked, including the existing S6/S12 CSV
exceptions and S9 extra XDF marker. The full-montage archive is hashed solely to verify the
provenance of reused QC metadata; its EEG feature values and prior model predictions are not loaded.
No new filtering, baseline subtraction or ICA is performed in step 1.

## History and eligibility rules

- Recognize direct/active-low Task 3 triggers 224–238 after at least three identical samples.
  Retain short known runs and unknown codes separately, without calling them delivered stimuli.
- Form waveform runs from the complete accepted-marker order within each recording/clock segment.
  Keep unmatched and QC-failed accepted events when computing repetition, preceding/next stimulation
  and intervals. Never connect clocks or assume complete stimulus history across recording files.
- Record elapsed time since the first accepted marker of the segment and waveform run, previous/next
  trigger setting and nominal amplitude, and repetition of the same tier. Long intervals are flagged
  descriptively at 30/60 s; they do not automatically reset blocks or prove a break.
- EEG eligibility requires a reviewed trial match, prior full-montage QC, time support for −750 to
  +500 ms and no other stable marker onset inside that epoch. No behavioral-response requirement.
  Preserve original QC flags and full-montage peak-to-peak magnitude for inspection.
- Perception eligibility additionally requires a valid/nonempty sensation report. CSV-only attempts
  remain in `csv_trial_manifest.csv`; they are never inserted as imaginary delivered stimuli.
  The extra XDF marker’s nominal amplitude is inferred only from the reviewed trigger lookup and
  explicitly flagged; it is not considered an aligned trial or a measured delivery.
- Pre −500 to −50 ms and post 50–500 ms support is checked separately. Trigger synchronization with
  physical current delivery and per-trial reporting times remain unresolved.

## Metadata-only support screens

Boundaries precede all QC/CSV exclusions. A 30-marker waveform run yields:

| Screen | Periods |
| --- | --- |
| Halves | Early 1–15; late 16–30 |
| Thirds | 1–10; 11–20; 21–30 |
| Four ordered phases | Early calibration 1–8; early evaluation 9–16; late calibration 17–23; late evaluation 24–30 |

Halves split at `floor(n/2)`; thirds/phases use `numpy.array_split`, assigning any remainder to earlier parts.
The four-phase scheme is a separate candidate partition, not nested within the 15/15 halves.
Screens require all three tiers independently in each period. They evaluate quotas of 2/1, 2/2,
3/1 and 3/2 training/test observations per tier in both early and late periods. The half-count
screen is only an upper bound on feasible disjoint subsets; it does not enforce training-before-test
within each half. The four-phase screen does enforce that ordering. Neither defines final chosen
observations or demonstrates useful decoding. Fifty reviewed blocks form the denominator; the
isolated unmatched run remains visible but cannot support a decoder.

For EEG eligibility, 35/50 blocks pass the minimal 2/1 half-count screen, but only 4/50 pass
the historical ordered-phase screen. At 3/2, these counts are 2/50 and 0/50. The symmetric
allocation above supersedes this historical candidate split for decoder feasibility.
Direct response-trend analysis is complete; do not force unsupported temporal decoders.

## Local outputs and shareable report

| File | Contents |
| --- | --- |
| `stimulus_manifest.csv` | All accepted markers, original history, phases and separate eligibility flags |
| `all_trigger_runs.csv` | Every non-background constant run, including short/unknown codes |
| `csv_trial_manifest.csv` | All 1,521 Task 3 CSV rows, including 21 reviewed unmatched attempts and original IDs |
| `recording_summary.csv`, `timestamp_steps.csv` | Stream/timing checks |
| `chronology_checks.csv` | Agreement of global CSV order with samples within each file |
| `block_summary.csv` | Raw waveform runs and retained counts |
| `half_support.csv`, `phase_support.csv` | All tier counts and class-quota screens, for both eligibility definitions |
| `summary.json` | Summary, explicit scope/limitations, input/raw-file/code/output hashes |

Detailed tables and caches stay in ignored `output/`. The small self-contained
`Docs/Reports/RC-010/index.html` embeds only compact chronology/eligibility metadata and supports
participant, waveform-run and eligibility selectors; it has no raw EEG, model predictions, external
JavaScript dependencies or local-file fetches. The Markdown methods record includes provenance.

## Verification

```powershell
& ./.venv/Scripts/python.exe -m pytest tests/test_e024_temporal_response_stability.py tests/test_e024_response_trends.py tests/test_e017_charge_relation.py -q
```

Tests cover history through exclusions, file/clock boundaries, fixed periods, class-count requirements,
active-low/debounced/unknown triggers and timestamp gaps. On the real inputs, the run verifies the
exact reviewed join and the full 50 × 3 × 10 trial layout before reporting support.
