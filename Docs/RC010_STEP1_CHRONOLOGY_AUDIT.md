# RC-010. Task 3 audit report

**4 December 2026.** Chronology, EEG/report eligibility and amplitude-class support.
[Research plan](RC010_TEMPORAL_RESPONSE_STABILITY_PLAN.md) · [Audit report](Reports/RC-010/index.html)

## Scope and cohort

Audit of Task 3 event alignment, EEG/report eligibility, stimulation history and trial support for early-to-late amplitude decoding.

| Cohort measure | Count | Cohort measure  | Count  |
| --- | --- | --- | --- |
| Participants | 10 (3–12) | XDF recordings | 11 |
| Reviewed waveform blocks | 50 | Aligned trials | 1,500 |
| Trials per block | 30 | Trials per amplitude per block | 10 |
| Accepted Task 3 markers | 1,501 | Unmatched marker / CSV rows | 1 / 21 |
| EEG eligible | 1,469 | EEG amplitude-QC exclusions | 31 |
| EEG + sensation report | 1,426 | EEG-eligible all-zero reports | 43 |

EEG amplitude QC rejects a trial if any of the 62 average-referenced electrodes exceeds 500 µV peak-to-peak in either −750 to −50 ms or +50 to +500 ms. All excluded EEG trials exceeded this threshold; their event alignment was retained.

## Sensation-report eligibility

EEG eligible applies signal and timing checks. EEG + sensation report additionally requires a nonempty sensation-rating record. All eight ratings being zero is the study’s failed/no-response code, according to the data collector. It does not identify why the response was absent. Those trials remain available under EEG eligible.

| Report check among EEG-eligible trials | Trials |
| --- | --- |
| All eight sensation ratings zero | 43 |
| Any sensation-rating field missing | 0 |

## Timing and marker checks

| Timing / marker check | Result | Definition / location |
| --- | --- | --- |
| Timestamp discontinuities | 0 | Sample interval differs from 1 ms by more than ±10% |
| Accepted markers with complete epoch timing | 1,501 / 1,501 | −750 to +500 ms; includes both analysis windows |
| Epochs containing another stable marker onset | 0 | Check over the same epoch |
| Short recognized-code runs | 8 | Below the three-sample acceptance threshold |
| Short unexpected-code runs | 9 | Retained in the marker audit |
| Stable unexpected-code runs | 9 | Codes 1–9 at participant 11’s recording start; outside candidate epochs |

| Accepted-marker spacing | Result |
| --- | --- |
| Within-recording intervals | 1,490 |
| Median interval | 13.517 s |
| Interval range | 5.702–152.846 s |
| Intervals over 30 s / over 60 s | 184 / 11 |
| Within-waveform-run median | 13.486 s |

Accepted Task 3 triggers last at least three samples (3 ms at 1,000 Hz). Analysis windows are pre −500 to −50 ms and post +50 to +500 ms. Intervals use the complete accepted-marker history before QC exclusions. Long intervals do not by themselves establish recording faults or breaks. Across-file intervals, physical current-delivery timing and per-trial response times remain unverified.

## Trial support for early-to-late amplitude decoding

Can an amplitude decoder trained on early trials be evaluated independently on early and late trials? This check asks whether each participant–waveform block contains enough trials of all three current amplitudes for separate training and test sets in both periods.

| Candidate partition | Original trial positions in a 30-trial block | What it checks |
| --- | --- | --- |
| Half-count check | Early: 1–15; late: 16–30 | Enough examples for disjoint training/test subsets in each half; does not enforce training before testing within a half |
| Ordered-phase check | Early train: 1–8; early test: 9–16; late train: 17–23; late test: 24–30 | Training precedes testing in both periods; all four sets are separate |

A block passes only if every amplitude meets the stated training AND test counts in BOTH early and late periods. Results use EEG-eligible trials from the 50 reviewed blocks. The two partition schemes are separate; QC exclusions do not move their boundaries.

| Training trials per amplitude | Test trials per amplitude | Blocks passing half-count check / 50 | Blocks passing ordered-phase check / 50 |
| --- | --- | --- | --- |
| 2 | 1 | 35 | 4 |
| 2 | 2 | 16 | 2 |
| 3 | 1 | 16 | 0 |
| 3 | 2 | 2 | 0 |

Only a small subset supports strictly ordered early/late calibration and evaluation. Dose-matched response-trend analysis can use the broader cohort; temporal decoding requires careful treatment of the limited independent training/test support.

## Recorded order and retained support

| Participant | Reviewed waveform order | EEG usable | Perception usable |
| --- | --- | --- | --- |
| 3 | Triangle → LinInc → Square → LinDec → Sine | 139 | 136 |
| 4 | Triangle → Square → LinInc → LinDec → Sine | 148 | 145 |
| 5 | Sine → LinDec → Square → Triangle → LinInc | 148 | 139 |
| 6 | Square → Sine → LinDec → Triangle → LinInc | 147 | 147 |
| 7 | LinDec → Sine → Square → Triangle → LinInc | 149 | 135 |
| 8 | LinInc → Sine → Square → Triangle → LinDec | 150 | 144 |
| 9 | Square → Sine → Triangle → LinDec → LinInc | 138 | 130 |
| 10 | LinDec → Triangle → LinInc → Square → Sine | 150 | 150 |
| 11 | Sine → Square → LinInc → Triangle → LinDec | 150 | 150 |
| 12 | Triangle → Sine → Square → LinDec → LinInc | 150 | 150 |

Aligned CSV rows follow recorded sample order within every recording. Waveform order varies across participants. The raw history contains 50 complete waveform runs and one isolated unmatched marker; only the complete reviewed blocks enter the feasibility denominator.

## Reviewed alignment exceptions

| Participant · waveform | Reviewed alignment rule | History treatment |
| --- | --- | --- |
| 6 · LinInc | CSV rows 2002–2031 retained; two earlier unmatched rows preserved | Earlier logged attempts are not inserted as XDF deliveries |
| 12 · Sine | CSV rows 4560–4589 retained; 19 earlier unmatched rows preserved | Earlier logged attempts are not inserted as XDF deliveries |
| 9 · LinDec | One unmatched marker retained at sample 3,178,732 in the first file; full block in the second file | No stimulus history or clock continuity inferred across the recording boundary |

## Reproduction and provenance

Run `python -m experiments.response_characterization.e024_temporal_response_stability` from the repository root with the reviewed local inputs available. [Package/run guide](../experiments/response_characterization/e024_temporal_response_stability/README.md).
Local output: `output/rc010_step1_chronology_20261204`. The complete marker history, CSV-only attempts, recording checks, class counts and `summary.json` preserve input, code and output hashes. Raw-file hashes are retained in the trigger-stream cache.

- `master_csv_sha256`: `19596071570fb8c152e0a4bd6468590ad3754abf0ce6c14ab63504fd4db0300e`
- `extraction_audit_sha256`: `d047278b58dec8c3f88490534146c524b12549dd1b107e277ab9f6df9ba303c6`
- `aligned_sha256`: `68023e3973bbc42e3581a37b43dd62eec37fb10f5d737bee1163e8a12a1703e5`
- `xdf_events_sha256`: `f19c93dbf7628910a422bbc7eb3533020a413ef13c6cabe468c8ed95d7488d38`
- `qc_metadata_sha256`: `6eebf753581ef95d45a6e1209107ebadc90107e2ed7485a23bd5cf7172e96b7b`
- `montage_archive_sha256`: `9a3d6515fd62bafa807b3a7d01da564110ca7339a2333a770719ce0b3f7587b6`
- `timeline_audit_sha256`: `97df1c074107b8ad5188f6d74140071d171ec9ddd54b31f779a9e06eba50c5f0`
