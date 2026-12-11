"""Metadata-only support for the symmetric RC-010 temporal decoder split."""
import argparse
import hashlib
import html
import json
from pathlib import Path

import pandas as pd

PHASES = ('early_train', 'early_test', 'late_train', 'late_test')
RANGES = ((1, 8), (9, 15), (16, 23), (24, 30))
QUOTAS = ((2, 1), (2, 2), (3, 1), (3, 2))
DATE = '2026-12-11'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assign_decoder_phases(events):
    """Preserve the entire history; apply fixed original-position boundaries."""
    data = events.copy()
    if data.event_id.duplicated().any():
        raise ValueError('Duplicate event identity')
    data['decoder_phase'] = ''
    for _, cell in data.groupby('block_id', sort=False):
        positions = sorted(cell.block_repetition.tolist())
        if positions != list(range(1, len(cell) + 1)):
            raise ValueError('History must retain every original marker position')
        if not cell.reviewed_aligned.any():
            continue  # The isolated unmatched marker remains history, outside the 50 blocks.
        if len(cell) != 30 or not cell.reviewed_aligned.all():
            raise ValueError('Expected complete reviewed 30-marker blocks')
        if cell.tier.value_counts().to_dict() != {0: 10, 1: 10, 2: 10}:
            raise ValueError('Expected ten reviewed trials at each amplitude')
        for phase, (start, stop) in zip(PHASES, RANGES):
            idx = cell.index[cell.block_repetition.between(start, stop)]
            data.loc[idx, 'decoder_phase'] = phase
    return data


def count_support(events):
    rows, counts = [], []
    for block_id, cell in events.groupby('block_id', sort=False):
        if not cell.reviewed_aligned.any():
            continue
        first = cell.iloc[0]
        identity = dict(subject=int(first.subject), waveform=first.waveform,
                        recording=first.recording, block_id=block_id)
        row = dict(**identity, reviewed_trials=len(cell), eeg_trials=int(cell.eeg_eligible.sum()))
        for label, mask in (('reviewed', cell.reviewed_aligned), ('eeg', cell.eeg_eligible)):
            selected = cell.loc[mask]
            values = {}
            for phase, (start, stop) in zip(PHASES, RANGES):
                for tier in range(3):
                    n = int((selected.decoder_phase.eq(phase) & selected.tier.eq(tier)).sum())
                    values[phase, tier] = n
                    if label == 'eeg':
                        row[f'{phase}_tier{tier}'] = n
                    raw = cell.loc[cell.decoder_phase.eq(phase) & cell.tier.eq(tier)]
                    amplitude = cell.loc[cell.tier.eq(tier), 'amplitude_mA'].unique()
                    if len(amplitude) != 1:
                        raise ValueError('Amplitude varies within a tier')
                    counts.append(dict(**identity, eligibility=label, phase=phase,
                        first_position=start, last_position=stop, tier=tier,
                        amplitude_mA=float(amplitude[0]), trials=n, original_trials=len(raw)))
            train = min(values[p, t] for p in ('early_train', 'late_train') for t in range(3))
            test = min(values[p, t] for p in ('early_test', 'late_test') for t in range(3))
            row[f'{label}_train_per_class_max'] = train
            row[f'{label}_test_per_class_max'] = test
            for a, b in QUOTAS:
                row[f'{label}_supports_{a}train_{b}test'] = train >= a and test >= b
            row[f'{label}_deficits_2train_1test'] = '; '.join(
                f'{p} / {("low", "middle", "high")[t]}: {values[p,t]}/{2 if p.endswith("train") else 1}'
                for p in PHASES for t in range(3)
                if values[p, t] < (2 if p.endswith('train') else 1))
        row['limiting_reason'] = ('eligible' if row['eeg_supports_2train_1test'] else
            'EEG exclusions' if row['reviewed_supports_2train_1test'] else 'original amplitude sequence')
        rows.append(row)
    return pd.DataFrame(rows).sort_values(['subject', 'waveform']), pd.DataFrame(counts)


def reports(summary, blocks, counts, events, docs):
    docs = Path(docs)
    def table(frame):
        return '<div class="scroll">' + frame.to_html(index=False, border=0) + '</div>'
    def md(frame):
        lines = ['| ' + ' | '.join(map(str, frame.columns)) + ' |',
                 '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
        lines += ['| ' + ' | '.join(map(str, r)) + ' |' for r in frame.itertuples(index=False, name=None)]
        return '\n'.join(lines)
    allocation = pd.DataFrame([[p.replace('_', ' '), f'{a}–{b}', b-a+1]
        for p, (a, b) in zip(PHASES, RANGES)], columns=['Phase', 'Original positions', 'Original trial slots'])
    support = pd.DataFrame([[f'{3*a} / 8 ({a} per amplitude)', f'{3*b} / 7 ({b} per amplitude)',
        summary['reviewed_support'][f'{a}train_{b}test'], summary['eeg_support'][f'{a}train_{b}test']]
        for a, b in QUOTAS[:2]], columns=['Balanced training trials / 8 slots, each period',
        'Balanced test trials / 7 slots, each period', 'Blocks before EEG QC / 50', 'Blocks after EEG QC / 50'])
    eligible = blocks.loc[blocks.eeg_supports_2train_1test,
        ['subject', 'waveform', 'eeg_trials', 'eeg_train_per_class_max', 'eeg_test_per_class_max']].rename(columns={
            'subject':'Participant', 'waveform':'Waveform', 'eeg_trials':'EEG trials / 30',
            'eeg_train_per_class_max':'Matched train per amplitude',
            'eeg_test_per_class_max':'Matched test per amplitude'})
    reasons = pd.DataFrame(list(summary['limiting_reasons'].items()), columns=['Block status', 'Blocks'])
    note = ('A block is eligible when every amplitude has at least 2 EEG-valid trials in EACH training '
        'phase and at least 1 in EACH testing phase. Original trial positions fix the boundaries before '
        'QC; exclusions leave gaps. Sensation reports are not required.')
    slots = ('The 8 training slots in each period contain a mixture of three amplitudes. Two examples '
        'of each give 6 balanced training trials out of those 8 slots. The 7 test slots must supply '
        'at least one example of each amplitude, giving 3 balanced test trials; two of each would '
        'give 6. Extra trials may belong to amplitudes already well represented. Three training '
        'examples of each would require 9 slots and are impossible here. Final trial selection is pending.')
    result = (f"{summary['eeg_support']['2train_1test']} of {summary['reviewed_blocks']} blocks across "
        f"{summary['eligible_participants']} participants support at least two training and one test trial "
        'per amplitude in each period. Six training observations are the maximum matched training set '
        'for each eligible block; this is a small feasibility sample for the planned 54-feature decoder.')
    uncertainty = ('With one test trial per amplitude, each test set has three observations and balanced '
        'accuracy changes in 33.3-percentage-point steps. Two per amplitude gives six observations and '
        '16.7-point steps. Count support does not establish useful decoding or statistical power. '
        'The seven blocks are not seven independent participants.')
    comparison = (f"The historical 1–8 / 9–16 / 17–23 / 24–30 split supported "
        f"{summary['historical_eligible_blocks']} blocks at the same minimum. The symmetric split changes "
        'only the training/test phase assignment; event identities, chronology and EEG QC are reused unchanged.')
    text = f'''# RC-010. Symmetric temporal-decoder feasibility

{DATE}. [Interactive audit](Reports/RC-010-feasibility/index.html) · [Research plan](RC010_TEMPORAL_RESPONSE_STABILITY_PLAN.md)

## Allocation and support rule

{md(allocation)}

{note}

{slots}

## Findings

{result}

{md(support)}

{md(eligible)}

{md(reasons)}

The interactive report shows all 50 blocks, with All / Eligible / Ineligible, participant and waveform
selectors. Its chronological amplitude plot retains all 30 original positions and distinguishes
EEG-valid trials from EEG exclusions. The adjacent table displays EEG-valid/original counts, the
per-phase requirements and every shortage. The block decision uses the smallest class count across
the two training phases (must be at least 2) and across the two testing phases (at least 1).

{comparison}

{uncertainty}

## Reproduce and inspect

Run `python -m experiments.response_characterization.e024_temporal_response_stability.feasibility`.
Local output: `{summary['output']}`. `split_manifest.csv` retains every accepted marker,
including QC failures and the isolated unmatched marker. `phase_counts.csv` has original and
EEG-eligible amplitude counts; `block_support.csv` includes every deficit and matched quota.
`summary.json` records source and output hashes. No EEG features, classifiers or outcomes were used.

Source audit manifest SHA256: `{summary['source_manifest_sha256']}`.
'''
    docs.mkdir(parents=True, exist_ok=True)
    (docs / 'RC010_TEMPORAL_DECODER_FEASIBILITY.md').write_text(text, encoding='utf-8')
    frames = dict(counts=counts.loc[counts.eligibility.eq('eeg')], blocks=blocks,
        events=events.loc[events.decoder_phase.ne(''), ['block_id', 'block_repetition',
            'decoder_phase', 'tier', 'amplitude_mA', 'eeg_eligible', 'exclusion_reason']])
    payload = json.dumps({k:json.loads(v.to_json(orient='records')) for k,v in frames.items()},
                         allow_nan=False).replace('</', '<\\/')
    body = ('<header><p>RC-010 / E024 · '+DATE+'</p><h1>Temporal-decoder feasibility audit</h1>'
        '<p>Symmetric early/late training and testing within Task 3 participant–waveform blocks.</p>'
        '<a href="../RC-010/index.html">Chronology audit</a> · '
        '<a href="../../RC010_TEMPORAL_DECODER_FEASIBILITY.md">Methods and provenance</a></header>'
        '<section><h2>Allocation and eligibility</h2>'+table(allocation)+'<p>'+html.escape(note)+'</p></section>'
        '<section id="block-audit"><h2>Block eligibility and amplitude distribution</h2>'
        '<p>'+html.escape(result)+'</p>@@EXPLORER@@</section>'
        '<section><h2>How many blocks support balanced training and testing?</h2><p>'+html.escape(slots)+'</p>'+
        table(support)+table(reasons)+'<p>'+html.escape(comparison)+'</p><p>'+html.escape(uncertainty)+'</p></section>')
    template = Path(__file__).with_name('feasibility_report.html').read_text(encoding='utf-8')
    folder = docs / 'Reports/RC-010-feasibility'
    folder.mkdir(parents=True, exist_ok=True)
    explorer = template.split('<!-- EXPLORER START -->')[1].split('<!-- EXPLORER END -->')[0]
    page = template.split('<!-- EXPLORER END -->')[1]
    (folder / 'index.html').write_text(page.replace('@@BODY@@', body.replace('@@EXPLORER@@', explorer))
        .replace('@@DATA@@', payload), encoding='utf-8')


def run(audit, output, docs):
    audit, output = Path(audit), Path(output)
    source = json.loads((audit / 'summary.json').read_text(encoding='utf-8'))
    for name in ('stimulus_manifest.csv', 'phase_support.csv'):
        if sha256(audit / name) != source['outputs_sha256'][name]:
            raise ValueError(f'Audit provenance mismatch: {name}')
    events = pd.read_csv(audit / 'stimulus_manifest.csv', float_precision='round_trip')
    events = assign_decoder_phases(events)
    blocks, counts = count_support(events)
    if len(blocks) != source['reviewed_blocks'] or int(events.eeg_eligible.sum()) != source['eeg_eligible']:
        raise ValueError('Reviewed cohort differs from source audit')
    old = pd.read_csv(audit / 'phase_support.csv')
    historical = old.loc[old.eligibility.eq('eeg_eligible') & old.block_id.isin(blocks.block_id)]
    summary = dict(experiment='RC-010 / E024', date=DATE,
        scope='Metadata-only symmetric temporal-decoder feasibility; no model fitting',
        output=output.as_posix(), reviewed_blocks=len(blocks), participants=int(blocks.subject.nunique()),
        eligible_participants=int(blocks.loc[blocks.eeg_supports_2train_1test, 'subject'].nunique()),
        eeg_eligible=int(events.eeg_eligible.sum()), phase_ranges=dict(zip(PHASES, RANGES)),
        reviewed_support={f'{a}train_{b}test':int(blocks[f'reviewed_supports_{a}train_{b}test'].sum()) for a,b in QUOTAS},
        eeg_support={f'{a}train_{b}test':int(blocks[f'eeg_supports_{a}train_{b}test'].sum()) for a,b in QUOTAS},
        limiting_reasons={str(k):int(v) for k,v in blocks.limiting_reason.value_counts().items()},
        historical_eligible_blocks=int(historical.supports_2train_1test.sum()),
        source_manifest_sha256=sha256(audit / 'stimulus_manifest.csv'),
        source_summary_sha256=sha256(audit / 'summary.json'),
        source_phase_support_sha256=sha256(audit / 'phase_support.csv'),
        code_sha256=sha256(__file__), report_template_sha256=sha256(Path(__file__).with_name('feasibility_report.html')))
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (('split_manifest',events), ('phase_counts',counts), ('block_support',blocks)):
        frame.to_csv(output / f'{name}.csv', index=False)
    summary['outputs_sha256'] = {p.name:sha256(p) for p in sorted(output.glob('*.csv'))}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    reports(summary, blocks, counts, events, docs)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, default=Path('output/rc010_step1_chronology_20261204'))
    parser.add_argument('--output', type=Path, default=Path('output/rc010_temporal_feasibility_20261211'))
    parser.add_argument('--docs', type=Path, default=Path('Docs'))
    args = parser.parse_args()
    print(json.dumps(run(args.audit, args.output, args.docs), indent=2))


if __name__ == '__main__':
    main()
