# RC-010. Temporal-decoder feasibility specification

Fixed 11 December 2026 before fitting. Uses the seven participant–waveform blocks passing
the [symmetric support audit](RC010_TEMPORAL_DECODER_FEASIBILITY.md). Trial recovery and
current-monitor timing analysis are deferred.

| Component | Fixed choice |
| --- | --- |
| Target | Low/middle/high amplitude within participant and waveform; reference balanced accuracy 33.3% |
| Early training / testing | Original trials 1–8 / 9–15 |
| Late training / testing | Original trials 16–23 / 24–30 |
| Balanced samples | Two per amplitude per training phase (six); one per amplitude per test phase (three) |
| EEG | Existing 62-channel average reference and EEG QC; no added filter, ICA or recovered trials |
| Features | C4, CP2, CP4, CP6, P2, P4 × nine consecutive 50-ms bins; 54 features |
| Periods | Post 50–500 ms and pre −500 to −50 ms, analyzed separately |
| Fixed baseline subtraction | Same-electrode trial mean: post baseline −250 to −50 ms; pre baseline −750 to −550 ms |
| Decoder | Training-only standardization, then shrinkage LDA (`lsqr`, automatic shrinkage, equal priors) |
| Selection sensitivity | 100 deterministic balanced draws within phases, seed 20261211; identical selections for pre/post |
| Selection rule | Sample without replacement per phase/amplitude; each draw has four mutually disjoint sets; no outcome-based choices |
| Evaluation | Both early- and late-trained decoders evaluated on the same early and late test sets in each draw |
| Summaries | Mean across draws; equal block weight within each participant, then equal weight across five participants |

The first draw is also retained as an individual example. The main descriptive summary averages
all 100 draws rather than choosing a favorable subset. These repetitions reuse observations and
are not independent trials, participants or replications. Their 10th–90th percentile ranges describe
trial-selection sensitivity; they are not confidence intervals or tests against chance.

Report the four-cell balanced-accuracy matrix, per-class recall/confusion, participant and block
scores, early-to-late minus early-to-early change, late-to-late minus early-to-late recalibration
benefit, and matched post-minus-pre differences. No formal significance test is specified for this
small feasibility analysis. No hyperparameter tuning, feature selection, PCA or learned cross-task
charge adjustment is used. Weight comparisons remain pending.

Before fitting, save and hash `protocol.json` and every selected trial ID in `trial_selections.csv`.
Verify the reviewed audit and measurement hashes, identity joins, class counts and absence of
calibration/test overlap. Save all predictions and selection-level scores locally. Class confusion
counts aggregated across draws are prediction appearances; report unique evaluation-trial counts too.
