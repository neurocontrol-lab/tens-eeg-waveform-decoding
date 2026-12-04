# RC-010. Response measurements and repetition-trend specification

Fixed 4 December 2026 before extracting the new measurements or estimating repetition effects.
Scope: steps 2–3. The chronology audit is a separate report; temporal decoder fitting is outside this analysis.

## Measurements

- Reuse the reviewed 1,500 trial matches and original chronology. Primary EEG eligibility is the existing
  full-montage QC plus the timing rules in the audit, without requiring a sensation report.
- Convert source EEG to µV, reference each sample to the mean of the same 62 scalp electrodes, and apply
  no additional temporal filter, ICA, interpolation or charge correction. Use trigger alignment.
- Retain nine signed 50-ms bin means in post [50,500) ms and pre [−500,−50) ms at every electrode.
  The fixed primary electrode family is C4, CP2, CP4, CP6, P2, P4; other electrodes are descriptive.
- Extract separate baseline means: post [−250,−50) ms; pre [−750,−550) ms. Primary dependent variables
  are uncorrected bin means, with baseline voltage as an estimated regression covariate.
  Do not subtract baseline again before this model. Reconstruct the old corrected features as an extraction check.
- Verify raw-file hashes, triggers, timestamps, units/channel order, finite measurements, previous QC,
  and reconstruction of the reviewed cache. Retain example epochs to check bin/baseline calculations.
- Track eight separate sensation-intensity scores provisionally: Pulse, Electric, Needle, Touch,
  Tingling, Vibration, Beat, Contraction. Keep individual zeros; exclude all-eight-zero/incomplete reports
  from rating analysis. Primary rating trends use EEG/report-eligible trials for a paired cohort;
  repeat using all valid reviewed reports as a sensitivity check. Do not infer the scale's verbal endpoints.

## Primary model and interpretation

Fit separately within participant, waveform, period and electrode; each fit has nine bin outcomes:

`bin voltage = intercept + mid-tier indicator + high-tier indicator + repetition effect + baseline effect + error`.

Repetition is `(original position − 1) / 29`, so its coefficient is the model-estimated change across
the original 30-trial block at fixed amplitude and baseline. Center/scale nuisance predictors numerically
when solving; this does not change the coefficient's physical interpretation. Retain all actual positions
when QC removes a trial. A signed increase need not mean increasing response magnitude.

No trial-level p-value assumes independent epochs. Summarize each participant's five waveform coefficients
with equal waveform weight, then give participants equal weight. Test post, pre and matched-bin post-minus-pre
trends jointly across the six electrodes and nine bins: one primary family of 162 contrasts.
Use all 2^10 participant sign patterns, a two-sided maximum absolute t statistic and familywise α=.05.
This sign-flip test assumes independent participants and jointly symmetric participant effects under the null;
it does not shuffle trials chronologically. Report marginal 95% participant-bootstrap intervals (10,000 draws,
seed 20261204), clearly distinguished from simultaneous multiplicity-adjusted inference.

Retain waveform-specific cohort contrasts as a separate secondary max-t family (5×162).
Within-participant/waveform coefficients and all-electrode maps are descriptive, not independently significant
discoveries. Do not choose electrodes, bins, periods or models after viewing the strongest effect.

## Sensitivity and diagnostics

- Fixed subtraction: regress baseline-subtracted bin voltage on amplitude indicators and repetition.
- History: primary model plus log preceding interval and preceding amplitude tier, restricting to trials
  with a preceding accepted marker in the same waveform run. History includes prior QC-failed/unmatched markers.
- Elapsed time: replace repetition by elapsed time divided by complete block duration. Do not enter both
  highly correlated time variables as separate causal effects.
- Describe baseline trends using amplitude + repetition, without regressing baseline on itself.
  Report repetition/baseline collinearity, residual degrees of freedom, feature scales and exclusions.
- Plot early/middle/late voltage traces separately by amplitude. Descriptive traces use the fixed baseline
  subtraction convention; their caption distinguishes them from the baseline-covariate trend model.
  Retain dose-balanced averages only when all three tiers exist in the selected period; show support counts.
- Report baseline-subtracted binned-voltage RMS as an exploratory magnitude diagnostic; it includes noise
  and is not a pure evoked-response amplitude. No separate significance claim is based on this diagnostic.

## Sensation trends

Model each score using amplitude indicators and original repetition, separately per participant/waveform.
Coefficients are changes in recorded score points, not physical intensity units or ratio-scale effects.
Use equal waveform/participant weights and a separate eight-outcome participant max-t family.
Waveform-specific score trends have a separate 40-contrast secondary family. Use the same participant
bootstrap convention. Sparse/constant scores and uncertain response coding limit interpretation.

## Conclusions and reporting

The target is repetition-related association, not decoding accuracy or proof of learning/adaptation.
Compare post with pre, baseline drift and history/time sensitivities before interpretation. Report the
complete fixed family, participant-level variation, support and analysis limitations. A nonsignificant
mean effect does not rule out participant-specific changes. Changes in behavior and EEG may share
time/state influences; their coexistence does not establish a causal link.

- [Alday (2019): baseline voltage as a GLM covariate](https://pubmed.ncbi.nlm.nih.gov/31403187/).
- [Winkler et al. (2014): sign-flipping assumptions and maximum-statistic inference](https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/).
