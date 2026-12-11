# RC-010. Symmetric temporal-decoder feasibility

2026-12-11. [Interactive audit](Reports/RC-010-feasibility/index.html) · [Research plan](RC010_TEMPORAL_RESPONSE_STABILITY_PLAN.md)

## Allocation and support rule

| Phase | Original positions | Original trial slots |
| --- | --- | --- |
| early train | 1–8 | 8 |
| early test | 9–15 | 7 |
| late train | 16–23 | 8 |
| late test | 24–30 | 7 |

A block is eligible when every amplitude has at least 2 EEG-valid trials in EACH training phase and at least 1 in EACH testing phase. Original trial positions fix the boundaries before QC; exclusions leave gaps. Sensation reports are not required.

The 8 training slots in each period contain a mixture of three amplitudes. Two examples of each give 6 balanced training trials out of those 8 slots. The 7 test slots must supply at least one example of each amplitude, giving 3 balanced test trials; two of each would give 6. Extra trials may belong to amplitudes already well represented. Three training examples of each would require 9 slots and are impossible here. Final trial selection is pending.

## Findings

7 of 50 blocks across 5 participants support at least two training and one test trial per amplitude in each period. Six training observations are the maximum matched training set for each eligible block; this is a small feasibility sample for the planned 54-feature decoder.

| Balanced training trials / 8 slots, each period | Balanced test trials / 7 slots, each period | Blocks before EEG QC / 50 | Blocks after EEG QC / 50 |
| --- | --- | --- | --- |
| 6 / 8 (2 per amplitude) | 3 / 7 (1 per amplitude) | 7 | 7 |
| 6 / 8 (2 per amplitude) | 6 / 7 (2 per amplitude) | 1 | 1 |

| Participant | Waveform | EEG trials / 30 | Matched train per amplitude | Matched test per amplitude |
| --- | --- | --- | --- | --- |
| 3 | LinDec | 30 | 2 | 1 |
| 5 | LinDec | 30 | 2 | 2 |
| 10 | Square | 30 | 2 | 1 |
| 11 | LinInc | 30 | 2 | 1 |
| 11 | Triangle | 30 | 2 | 1 |
| 12 | LinDec | 30 | 2 | 1 |
| 12 | Square | 30 | 2 | 1 |

| Block status | Blocks |
| --- | --- |
| original amplitude sequence | 43 |
| eligible | 7 |

The interactive report shows all 50 blocks, with All / Eligible / Ineligible, participant and waveform
selectors. Its chronological amplitude plot retains all 30 original positions and distinguishes
EEG-valid trials from EEG exclusions. The adjacent table displays EEG-valid/original counts, the
per-phase requirements and every shortage. The block decision uses the smallest class count across
the two training phases (must be at least 2) and across the two testing phases (at least 1).

The historical 1–8 / 9–16 / 17–23 / 24–30 split supported 4 blocks at the same minimum. The symmetric split changes only the training/test phase assignment; event identities, chronology and EEG QC are reused unchanged.

With one test trial per amplitude, each test set has three observations and balanced accuracy changes in 33.3-percentage-point steps. Two per amplitude gives six observations and 16.7-point steps. Count support does not establish useful decoding or statistical power. The seven blocks are not seven independent participants.

## Reproduce and inspect

Run `python -m experiments.response_characterization.e024_temporal_response_stability.feasibility`.
Local output: `output/rc010_temporal_feasibility_20261211`. `split_manifest.csv` retains every accepted marker,
including QC failures and the isolated unmatched marker. `phase_counts.csv` has original and
EEG-eligible amplitude counts; `block_support.csv` includes every deficit and matched quota.
`summary.json` records source and output hashes. No EEG features, classifiers or outcomes were used.

Source audit manifest SHA256: `77718fd0053db668cd0e782b1809a2b39263e24e5bc743dfb3cf2a7d7dbeb821`.
