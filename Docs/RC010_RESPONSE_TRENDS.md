# RC-010. Repetition-related EEG and sensation responses

4 December 2026. [Interactive response report](Reports/RC-010-responses/index.html) · [Audit report](Reports/RC-010/index.html) · [Fixed analysis specification](RC010_RESPONSE_MEASUREMENTS_AND_ANALYSIS.md)

## Analysis support

| Analysis support | Count / definition |
| --- | --- |
| Participants | 10 |
| Waveform blocks | 50 |
| Aligned trials | 1,500 |
| Primary electrode × 50-ms time-bin measurements | 6 electrodes × 9 bins per pre/post period |
| Original trials per waveform block | 30; ten at each amplitude |

### EEG and sensation-report eligibility

| Report status | EEG passes QC | EEG fails QC | Total trials |
| --- | --- | --- | --- |
| Valid sensation report | 1,426 | 31 | 1,457 |
| All-zero / incomplete report | 43 | 0 | 43 |
| Total | 1,469 | 31 | 1,500 |

The paired EEG/report analysis uses trials in the first row and EEG-passes column. Valid reports in the EEG-fails column remain available for the report-only sensitivity analysis. EEG trials with an all-zero report remain available for EEG-only trends.

## How to read the results

### Linear regressions and statistical adjustment

All four are multiple linear regressions fitted by ordinary least squares, separately within participant, waveform, electrode and analysis period. Mean bin voltage is the output, not an input. The history-adjusted regression extends the baseline-covariate regression. The logarithm of the interval is an input transformation; the regression remains linear in its coefficients.

| Linear regression | Output being explained | Predictors / inputs | Baseline treatment / timing |
| --- | --- | --- | --- |
| Baseline covariate (primary) | Uncorrected mean voltage in one electrode × 50-ms bin | Original repetition; two current-amplitude-tier indicators; baseline voltage | Its coefficient is estimated from the data. |
| Fixed subtraction (sensitivity) | Baseline-subtracted mean voltage in one electrode × 50-ms bin | Original repetition; two current-amplitude-tier indicators | Subtract the baseline first, fixing its contribution at one. |
| History adjusted (sensitivity) | Uncorrected mean voltage in one electrode × 50-ms bin | Primary-regression inputs plus log preceding-stimulation interval and preceding amplitude tier | Estimated baseline coefficient, as in the primary regression. First trials within waveform blocks are omitted. |
| Elapsed time (sensitivity) | Uncorrected mean voltage in one electrode × 50-ms bin | Elapsed time through the block instead of repetition; current-amplitude-tier indicators; baseline voltage | Estimated baseline coefficient. Time is normalized so the reported coefficient remains change across the block. |

Methodological basis: [Alday (2019)](https://pubmed.ncbi.nlm.nih.gov/31403187/) for baseline regression; [Winkler et al. (2014)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/) for sign-flipping and maximum-statistic correction. History and elapsed-time predictors follow the [fixed study-specific specification](RC010_RESPONSE_MEASUREMENTS_AND_ANALYSIS.md).

Maximum-t adjustment uses the largest absolute test statistic in each of the 1,024 participant sign-flip patterns as its reference. Flipping a participant’s full vector together preserves dependence among electrodes, bins and period comparisons. The correction controls familywise error within each stated test family, under the sign-flipping assumptions described below.

| Term used in this report | Meaning |
| --- | --- |
| ROI mean | ROI means region of interest: C4, CP2, CP4, CP6, P2 and P4, weighted equally. Voltage traces average these electrodes separately in each 50-ms bin. The coefficient table averages their separately fitted coefficients; the trial-level scatter also averages across the nine bins. |
| Baseline voltage | The mean voltage in a short reference interval before the analysis window. The exact pre/post baseline intervals are listed under Measurements and linear regression. |
| Baseline covariate | An extra regression input: the trial’s baseline voltage. The regression estimates its relationship with bin voltage, then estimates the repetition trend at fixed baseline and stimulation amplitude. Baseline is not subtracted beforehand in this regression. |
| Repetition trend | The model-estimated voltage or score change from original trial 1 to 30 within a participant–waveform block, while accounting for the other model inputs. |
| Contrast / statistical test | One specified trend or difference between trends tested against zero. Example: the post-stimulation repetition trend at C4 in the 100–150 ms bin. |
| Post-minus-pre trend | The post-stimulation repetition coefficient minus the corresponding pre-stimulation coefficient. This asks whether the changes across repetitions differ between the two periods. |
| Maximum-t adjusted p-value | A p-value corrected for the full stated set of tests using the largest absolute t statistic in each participant sign-flip pattern. This preserves dependence among the measurements. Findings are counted when maximum-t adjusted p < .05. |

| Test count | What is counted |
| --- | --- |
| 162 primary EEG tests | 6 electrodes × 9 bins of 50 ms × 3 trend types: post, pre and post-minus-pre |
| 54 post-minus-pre tests | 6 electrodes × 9 bins; these are a subset of the 162 primary tests |
| 810 waveform-specific EEG tests | The same 162 tests for each of five waveforms; a separately corrected secondary family |

## Main findings

| Analysis | What the result means | Evidence / qualification |
| --- | --- | --- |
| Primary EEG: baseline-covariate regression | 0 of 162 trend tests significant after correction | No corrected evidence for a common linear EEG trend in this regression. Smallest maximum-t adjusted p = 0.3613. |
| Primary post-minus-pre trend | 0 of 54 trend-difference tests significant after correction | No corrected evidence that the post-stimulation repetition trend differs from its pre-stimulation counterpart. |
| Waveform-specific EEG (secondary) | 0 of 810 waveform-specific tests significant after correction | No corrected EEG finding for an individual waveform at the cohort level. |
| Electric-sensation score (secondary) | Estimated decrease of 0.442 score points from trial 1 to 30 | 95% marginal CI for the change [-0.758, -0.156]; maximum-t adjusted p = 0.03125. |
| Fixed-subtraction regression (sensitivity) | 2 of 162 trend tests significant after correction | Both are post-stimulation voltage trends in 100–150 ms: CP6 and P4. These do not survive correction in the primary baseline-covariate regression. |

## Measurements and linear regression

| Measurement / method | Definition |
| --- | --- |
| EEG | Source units converted to µV; samplewise average reference over 62 scalp electrodes; no added temporal filter or ICA |
| Fixed primary electrodes | C4, CP2, CP4, CP6, P2, P4 |
| ROI mean display | Equal weight for C4, CP2, CP4, CP6, P2, P4. Traces retain separate bins; coefficient displays average the six separate fits; trial-level scatter averages electrodes and all nine bins. |
| Post / pre bin means | Nine 50-ms bins: +50 to +500 ms / −500 to −50 ms |
| Baseline covariates | Post: −250 to −50 ms; pre: −750 to −550 ms; separately estimated weight per electrode/bin |
| Within-block adjustment | Amplitude-tier indicators + original repetition + baseline voltage, separately per participant and waveform |
| Effect unit | Estimated voltage change (µV) from original repetition 1 to 30, at fixed amplitude/baseline |
| Cohort weighting | Equal weight for five waveforms within participant, then equal participant weights |
| Primary inference | 162 post/pre/post-minus-pre contrasts; exhaustive 1,024 participant-vector sign flips; max-|t| familywise α=.05 |
| Uncertainty | 10,000 participant-bootstrap draws; reported 95% intervals are marginal, not simultaneous |
| Sensation scores | Eight separate provisional intensity ratings; individual zeros retained; all-eight-zero/incomplete reports excluded |
| Sensation linear regression | Sensation rating ~ amplitude tier + repetition. Fitted separately within participant, waveform and sensation using valid reports. Repetition is scaled from 0 at trial 1 to 1 at trial 30; its coefficient estimates change across the block at fixed amplitude. EEG baseline voltage is not a predictor. |

Sign flips preserve each participant’s entire contrast vector and all within-participant dependence. They assume independent participants and a jointly symmetric null distribution of participant effects; trials are not shuffled. Primary EEG, waveform-specific EEG, sensation and diagnostic families are corrected separately. Sensitivity families are alternative analyses and do not override the primary result. Marginal bootstrap intervals can exclude zero while the multiplicity-adjusted test does not reject.

## Sensation responses

**Linear regression: sensation rating ~ amplitude tier + repetition.** Each participant, waveform and
sensation is fitted separately using valid reports. Repetition is 0 at trial 1 and 1 at trial 30, so its
coefficient estimates the change across the block at fixed amplitude. EEG baseline voltage is not an input.

The response report groups sensation plots and tables in one section. Shared participant, waveform-scope
and sensation controls connect the cohort change estimate (with its marginal 95% participant-bootstrap
interval) to the separate descriptive participant coefficients and trial-level ratings. Individual coefficients
have no displayed confidence intervals or significance tests. When the cohort scope averages waveforms,
a separate trial-detail waveform selector keeps the raw rating scatter within one participant/waveform block.
The amplitude legends use the actual currents for that selected block.

| Sensation | Change (score points) | 95% CI low | 95% CI high | Maximum-t adjusted p (8-score family) |
| --- | --- | --- | --- | --- |
| Pulse | -0.1414 | -0.4777 | 0.0893 | 1.0 |
| Electric | -0.4423 | -0.7579 | -0.1557 | 0.0312 |
| Needle | -0.0528 | -0.1259 | 0.0 | 0.6914 |
| Touch | 0.1374 | 0.0233 | 0.3179 | 0.4375 |
| Tingling | -0.1879 | -0.4143 | -0.0049 | 0.416 |
| Vibration | -0.0374 | -0.1282 | 0.0326 | 1.0 |
| Beat | -0.1519 | -0.339 | -0.0201 | 0.4141 |
| Contraction | -0.0598 | -0.2083 | 0.0381 | 1.0 |

## Sensitivity

| Linear regression | Post | Pre | Post_minus_pre |
| --- | --- | --- | --- |
| Baseline covariate | 0 | 0 | 0 |
| Fixed subtraction | 2 | 0 | 0 |
| History adjusted | 0 | 0 | 0 |
| Elapsed time | 0 | 0 | 0 |

| channel | bin_start_ms | mean | ci_low | ci_high | maximum_t_adjusted_p |
| --- | --- | --- | --- | --- | --- |
| CP6 | 100 | -1.3999 | -2.0003 | -0.8762 | 0.0098 |
| P4 | 100 | -1.0938 | -1.563 | -0.6214 | 0.0215 |

## Verification and collinearity

| Verification / diagnostic | Result |
| --- | --- |
| Example epochs checked | 33 |
| Maximum difference from old float32 corrected cache | 0.02011 µV |
| Original EEG QC decisions | Reproduced for all aligned trials |
| Uncorrected bin-voltage range | -26,698.5 to 19,593.4 µV |
| ROI regression designs with repetition VIF > 10 | 192 / 600 |
| Largest ROI repetition VIF | 284.8 |
| Repetition / elapsed-time correlation | 0.9930–1.0000 |
| Baseline-trend diagnostic (separate 12-contrast family) | 0 corrected findings |

## Interpretation

The primary analysis does not establish a common linear EEG repetition effect beyond amplitude and baseline voltage. It does not exclude individual changes, nonlinear response changes or effects too small for this cohort. The Electric-rating decline is a recorded-score association; provisional intensity interpretation and sparse ratings limit its meaning. EEG findings depend on baseline treatment. Baseline and repetition can covary strongly, reducing precision and changing the estimand: the primary linear regression estimates repetition change at fixed baseline. Near-identical repetition/elapsed-time ordering prevents separating repetition from broader time/state change. These results do not identify learning, physiological adaptation or a causal EEG–perception link.

## Reproduce and inspect

Run `python -m experiments.response_characterization.e024_temporal_response_stability.responses` from the repository root. `--stage extract`, `fit`, and `report` run individual stages.
Local measurement archive: `output/rc010_measurements_20261204`. Local model/cohort results: `output/rc010_response_trends_20261204`.
`cohort_voltage.csv` contains all primary/sensitivity estimates, intervals and maximum-t adjusted p-values; `waveform_voltage.csv` contains the complete secondary family. `trends.npz` retains every participant/waveform/electrode/bin coefficient, descriptive trace and support count. The rating and baseline CSVs are separate. `model_diagnostics.csv` records per-design collinearity and support. Summary files record source/code hashes. No temporal decoder was fitted.

Published methodological references: [Alday (2019)](https://pubmed.ncbi.nlm.nih.gov/31403187/), [Winkler et al. (2014)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/).
