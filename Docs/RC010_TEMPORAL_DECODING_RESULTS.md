# RC-010. Temporal amplitude-decoder feasibility results

11 December 2026. [Interactive decoder report](Reports/RC-010-decoding/index.html) ·
[Frozen specification](RC010_TEMPORAL_DECODING_SPECIFICATION.md) ·
[Block support audit](RC010_TEMPORAL_DECODER_FEASIBILITY.md)

## Question and settings

Does an amplitude decoder calibrated early within a participant–waveform block generalize to later
trials, and does late calibration improve prediction of the same late test observations?

Seven eligible waveform blocks from five participants; 100 balanced trial selections. Each fitted decoder has six training observations and 54 features; each evaluation has three observations. Scores are descriptive feasibility results. The 33.3% value is a reference, not a significance threshold.

| Setting | Choice |
| --- | --- |
| Prediction target | Low / middle / high amplitude within one participant and waveform; equal priors |
| Early / late training | Original trials 1–8 / 16–23; two examples per amplitude (six per model) |
| Early / late testing | Original trials 9–15 / 24–30; one example per amplitude (three per test set) |
| Features | C4, CP2, CP4, CP6, P2, P4 × nine 50-ms mean-voltage bins = 54 |
| Post / pre EEG | 50–500 ms / −500 to −50 ms; separate decoders with identical trial selections |
| Baseline subtraction | Per-electrode trial mean: post −250 to −50 ms; pre −750 to −550 ms |
| EEG processing | Existing 62-electrode average reference and QC; no added filtering, ICA or trial recovery |
| Classifier | Training-only StandardScaler → shrinkage LDA (lsqr, automatic shrinkage, equal class priors) |
| Repeated selections | 100 balanced draws, seed 20261211; all training/test phases disjoint within a draw |
| Weighting | Average draws and waveform blocks within participant; give five participants equal weight |
| Uncertainty | Selection P10–P90 describes trial-choice variability; it is not a confidence interval |

## Descriptive cohort results

Early→late balanced accuracy averaged 41.9% for post EEG and 24.9% for pre EEG. Late→late scores averaged 30.1% post and 37.2% pre. These means give participants equal weight and average all fixed trial selections.

| Train → test | Pre EEG: mean (selection P10–P90) | Post EEG: mean (selection P10–P90) | Post minus pre |
| --- | --- | --- | --- |
| Early → early | 33.6% (23.3–46.7%) | 39.0% (29.7–50.0%) | +5.4 pp |
| Early → late | 24.9% (13.3–33.3%) | 41.9% (30.0–53.3%) | +17.1 pp |
| Late → early | 28.0% (16.7–43.3%) | 43.5% (30.0–56.7%) | +15.5 pp |
| Late → late | 37.2% (26.3–50.0%) | 30.1% (20.0–40.0%) | -7.1 pp |

P10–P90 ranges summarize variation across the 100 trial selections, not independent-sample
uncertainty. The first selection and all individual predictions are retained locally. The interactive
report displays first-draw matrices alongside repeat means and per-class confusion.

| period | contrast | Mean difference | Selection P10–P90 |
| --- | --- | --- | --- |
| post | Late recalibration: late→late minus early→late | -11.8 pp | -26.7 to +0.3 pp |
| post | Transfer change: early→late minus early→early | +2.9 pp | -10.3 to +17.0 pp |
| pre | Late recalibration: late→late minus early→late | +12.3 pp | -3.3 to +30.0 pp |
| pre | Transfer change: early→late minus early→early | -8.8 pp | -26.7 to +10.0 pp |

## All seven blocks

| Participant | Waveform | pre: early→early | pre: early→late | pre: late→early | pre: late→late | post: early→early | post: early→late | post: late→early | post: late→late |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | LinDec | 33.3% | 38.3% | 39.0% | 27.7% | 48.3% | 56.0% | 62.0% | 28.7% |
| 5 | LinDec | 26.7% | 24.0% | 32.3% | 39.7% | 26.3% | 43.3% | 26.7% | 35.3% |
| 10 | Square | 26.3% | 18.0% | 17.3% | 53.3% | 50.3% | 47.7% | 45.7% | 21.3% |
| 11 | LinInc | 36.7% | 21.0% | 9.7% | 48.0% | 44.7% | 34.0% | 29.0% | 49.7% |
| 11 | Triangle | 41.3% | 13.0% | 17.3% | 32.7% | 50.3% | 26.7% | 67.3% | 8.0% |
| 12 | LinDec | 29.3% | 42.0% | 43.3% | 24.7% | 24.0% | 29.0% | 37.3% | 34.3% |
| 12 | Square | 56.3% | 12.0% | 32.0% | 25.0% | 21.0% | 35.7% | 32.3% | 38.3% |

## Interpretation

Post early→late minus early→early was +2.9 percentage points. Late→late minus early→late, using the same late test observations, was -11.8 points. The averaged post scores do not show the proposed pattern of transfer loss followed by recovery with late calibration. Results vary across the individual blocks shown above.

Repeated selections reuse the same trials. They do not supply additional independent data. A single draw’s balanced accuracy changes in 33.3-percentage-point steps. No formal above-chance or temporal-change test was performed. Differences do not establish adaptation or recording drift; decoding can also reflect stimulus-related artifacts. Unsupported blocks and their QC remain unchanged.

Weight/pattern comparisons and current-monitor timing checks remain deferred. The trial retention
rule was not relaxed. This decoding feasibility run complements the earlier response-trend regressions;
its baseline subtraction is the fixed decoder representation, not the baseline-covariate trend model.

## Reproduce and provenance

Run `python -m experiments.response_characterization.e024_temporal_response_stability.decoding --stage plan`,
then `--stage fit`, then `--stage report`. Defaults use `output/rc010_temporal_decoding_20261211`.
The frozen `protocol.json`, `freeze.json` and `trial_selections.csv` precede fitting; fit refuses changed
code, protocols or input hashes. Local `predictions.csv` and `scores.csv` preserve every draw, model,
true/predicted class and evaluation observation. Aggregate CSVs retain block, participant and cohort
scores and matched differences. Confusion counts are repeated prediction appearances, with unique
test-trial counts separately reported. EEG feature values and event IDs are not embedded in the HTML.

Protocol SHA256: `9fa7c261fb238bce58ef6343cca1d9aedb109a9b8bcffaf46b566f6cc4fc58ae`.
Measurement archive SHA256: `1ab0be983a873672370c7ecf5c653c732cbdc72208ae8094644328a1cc0cbfe9`.
Versions: `{"numpy": "2.5.4", "pandas": "3.0.6", "python": "3.12.16", "sklearn": "1.9.1"}`.
