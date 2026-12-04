"""RC-010 step 1: metadata-only chronology and class-count feasibility."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.response_characterization.e017_eeg_charge_relation.extract import (
    CSV, WAVES, REVIEWED_CSV_SHA256, align_cells, digest, read_trials,
)
from .timeline import scan_all

KEY = ['subject', 'recording', 'sample']
PHASES = ('early_calibration', 'early_evaluation', 'late_calibration', 'late_evaluation')


def assign_history(events):
    """Assign periods BEFORE any row exclusion; never bridge recording/clock boundaries."""
    data = events.sort_values(KEY).reset_index(drop=True).copy()
    if data.duplicated(KEY).any():
        raise ValueError('Duplicate event identity')
    grouped = data.groupby(['subject', 'recording', 'clock_segment'], sort=False)
    for _, idx in grouped.groups.items():
        cell = data.loc[idx]
        changes = cell.waveform.ne(cell.waveform.shift()).cumsum()
        data.loc[idx, 'block_in_segment'] = changes.to_numpy()
        data.loc[idx, 'recording_repetition'] = np.arange(1, len(cell) + 1)
        data.loc[idx, 'elapsed_since_first_segment_marker_s'] = cell.timestamp_s - cell.timestamp_s.iloc[0]
        for name in ('timestamp_s', 'waveform', 'tier', 'amplitude_mA'):
            data.loc[idx, 'previous_' + name] = cell[name].shift().to_numpy()
            data.loc[idx, 'next_' + name] = cell[name].shift(-1).to_numpy()
        data.loc[idx, 'previous_gap_s'] = cell.timestamp_s.diff().to_numpy()
        data.loc[idx, 'next_gap_s'] = (-cell.timestamp_s.diff(-1)).to_numpy()
    data['block_in_segment'] = data.block_in_segment.astype(int)
    data['block_id'] = (data.subject.astype(str) + ':' + data.recording + ':' +
                        data.clock_segment.astype(str) + ':' + data.block_in_segment.astype(str))
    data['event_id'] = data.recording + ':' + data['sample'].astype(str)
    for _, idx in data.groupby('block_id', sort=False).groups.items():
        cell = data.loc[idx]; n = len(cell)
        data.loc[idx, 'block_repetition'] = np.arange(1, n + 1)
        data.loc[idx, 'block_elapsed_s'] = cell.timestamp_s - cell.timestamp_s.iloc[0]
        data.loc[idx, 'half'] = np.where(np.arange(n) < n // 2, 'early', 'late')
        for indices, label in zip(np.array_split(np.asarray(idx), 3), ('early', 'middle', 'late')):
            data.loc[indices, 'third'] = label
        for indices, label in zip(np.array_split(np.asarray(idx), 4), PHASES):
            data.loc[indices, 'phase'] = label
        data.loc[idx, 'setting_repetition'] = (cell.groupby('tier').cumcount() + 1).to_numpy()
    data['history_boundary'] = data.previous_gap_s.isna()
    data['previous_gap_over_30s'] = data.previous_gap_s.gt(30)
    data['previous_gap_over_60s'] = data.previous_gap_s.gt(60)
    for name in ('block_repetition', 'recording_repetition', 'setting_repetition'):
        data[name] = data[name].astype(int)
    return data


def support_tables(events):
    """Count-only screens, not fitted decoders or selected evaluation observations."""
    halves, phases, blocks = [], [], []
    for block_id, cell in events.groupby('block_id', sort=False):
        first = cell.iloc[0]
        identity = dict(subject=int(first.subject), waveform=first.waveform,
                        recording=first.recording, block_id=block_id)
        blocks.append(dict(**identity, raw_markers=len(cell), aligned=int(cell.reviewed_aligned.sum()),
            eeg_eligible=int(cell.eeg_eligible.sum()), perception_eligible=int(cell.perception_eligible.sum()),
            first_sample=int(first['sample']), last_sample=int(cell.iloc[-1]['sample']),
            duration_s=float(cell.block_elapsed_s.max()),
            first_csv_row=float(cell.csv_row.min()), last_csv_row=float(cell.csv_row.max())))
        for eligibility in ('eeg_eligible', 'perception_eligible'):
            kept = cell.loc[cell[eligibility]]
            row = dict(**identity, eligibility=eligibility)
            counts = []
            for half in ('early', 'late'):
                for tier in range(3):
                    count = int((kept.half.eq(half) & kept.tier.eq(tier)).sum())
                    row[f'{half}_tier{tier}'] = count; counts.append(count)
            row['minimum_half_class_count'] = min(counts)
            for train, test in ((2, 1), (2, 2), (3, 1), (3, 2)):
                row[f'supports_{train}train_{test}test'] = min(counts) >= train + test
            halves.append(row)
            row = dict(**identity, eligibility=eligibility)
            for phase in PHASES:
                for tier in range(3):
                    row[f'{phase}_tier{tier}'] = int((kept.phase.eq(phase) & kept.tier.eq(tier)).sum())
            for train, test in ((2, 1), (2, 2), (3, 1), (3, 2)):
                row[f'supports_{train}train_{test}test'] = all(
                    row[f'{phase}_tier{tier}'] >= (train if phase.endswith('calibration') else test)
                    for phase in PHASES for tier in range(3))
            phases.append(row)
    return pd.DataFrame(blocks), pd.DataFrame(halves), pd.DataFrame(phases)


def run(extraction, montage, cache, output):
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads((extraction / 'extraction_audit.json').read_text())
    if digest(CSV) != REVIEWED_CSV_SHA256 or source['csv_sha256'] != REVIEWED_CSV_SHA256:
        raise ValueError('Master CSV changed from reviewed alignment')
    timeline = scan_all(extraction, cache)
    events = pd.read_csv(extraction / 'xdf_events.csv', float_precision='round_trip')
    events = events.loc[events.subject.between(3, 12)].copy()
    trials = read_trials(CSV); trials = trials.loc[trials.subject.between(3, 12)].copy()
    aligned, cells = align_cells(trials, events, reviewed=True)
    setting_counts = aligned.groupby(['subject','waveform','tier']).size()
    if len(setting_counts) != 150 or not setting_counts.eq(10).all():
        raise ValueError('Reviewed 50-block / ten-per-tier design changed')
    old = pd.read_csv(extraction / 'aligned_features.csv')
    compare = KEY + ['trigger', 'csv_row', 'tier', 'response_valid']
    pd.testing.assert_frame_equal(aligned[compare].sort_values(KEY).reset_index(drop=True),
        old[compare].sort_values(KEY).reset_index(drop=True), check_dtype=False)
    qc = pd.read_csv(montage / 'fit/fold_assignments.csv')
    joined = aligned[KEY + ['csv_row']].merge(qc[KEY + ['csv_row']], on=KEY, validate='one_to_one')
    if len(joined) != len(aligned) or not joined.csv_row_x.eq(joined.csv_row_y).all():
        raise ValueError('QC provenance differs from reviewed join')
    fit = json.loads((montage / 'fit/summary.json').read_text())
    archive_hash = digest(montage / 'extraction/montage_features.npz')
    if archive_hash != fit['montage_features_sha256']:
        raise ValueError('Montage QC feature provenance changed')
    runs, gaps, recordings = [], [], []
    for record in timeline['recordings']:
        folder = cache / Path(record['recording']).stem
        run = pd.read_csv(folder / 'trigger_runs.csv')
        run.insert(0, 'recording', record['recording']); run.insert(0, 'subject', record['subject'])
        runs.append(run)
        gap = pd.read_csv(folder / 'timestamp_steps.csv')
        gap.insert(0, 'recording', record['recording']); gap.insert(0, 'subject', record['subject'])
        gaps.append(gap)
        recordings.append({k: v for k, v in record.items() if k not in ('signature', 'outputs_sha256')})
    runs = pd.concat(runs, ignore_index=True)
    manifest = runs.loc[runs.accepted].copy()
    manifest['waveform'] = manifest.trigger.map(lambda x: WAVES[(x - 224) // 3])
    manifest['tier'] = (manifest.trigger - 224) % 3
    fields = KEY + ['csv_row', 'trial_id', 'amplitude_mA', 'charge_uC', 'response_valid']
    manifest = manifest.merge(aligned[fields], on=KEY, how='left', validate='one_to_one')
    manifest['reviewed_aligned'] = manifest.csv_row.notna()
    manifest['amplitude_source'] = np.where(manifest.reviewed_aligned, 'reviewed_csv', 'reviewed_trigger_lookup_only')
    lookup = aligned.groupby(['subject', 'waveform', 'tier']).amplitude_mA
    if lookup.nunique().max() != 1:
        raise ValueError('Nonunique amplitude within trigger setting')
    mapping = lookup.first().to_dict()
    for i in manifest.index[~manifest.reviewed_aligned]:
        r = manifest.loc[i]
        manifest.loc[i, 'amplitude_mA'] = mapping[(r.subject, r.waveform, r.tier)]
    manifest = manifest.merge(qc[KEY + ['montage_qc_pass', 'montage_ptp_uv', 'eeg_qc']],
        on=KEY, how='left', validate='one_to_one')
    manifest['response_valid'] = manifest.response_valid.eq(True)
    manifest['montage_qc_pass'] = manifest.montage_qc_pass.eq(True)
    manifest['eeg_eligible'] = (manifest.reviewed_aligned & manifest.montage_qc_pass &
        manifest.cached_epoch_time_support & ~manifest.cached_epoch_other_stable_marker)
    manifest['perception_eligible'] = manifest.eeg_eligible & manifest.response_valid
    manifest['exclusion_reason'] = [';'.join(reason for reason, flag in (
        ('reviewed_unmatched_marker', not r.reviewed_aligned),
        ('prior_montage_qc', r.reviewed_aligned and not r.montage_qc_pass),
        ('epoch_time_support', not r.cached_epoch_time_support),
        ('neighbor_stable_marker', r.cached_epoch_other_stable_marker)) if flag)
        for r in manifest.itertuples()]
    manifest = assign_history(manifest)
    order_checks = []
    for recording, cell in manifest.loc[manifest.reviewed_aligned].groupby('recording'):
        order_checks.append(dict(recording=recording, subject=int(cell.subject.iloc[0]),
            csv_order_matches_recorded_order=bool(cell.csv_row.is_monotonic_increasing),
            first_csv_row=int(cell.csv_row.min()), last_csv_row=int(cell.csv_row.max())))
    if not all(r['csv_order_matches_recorded_order'] for r in order_checks):
        raise ValueError('Global CSV/event chronology does not agree')
    # Retain unmatched CSV attempts as records, never invent XDF deliveries for them.
    csv_manifest = trials[['subject', 'waveform', 'csv_row', 'Trial_id', 'amplitude_mA',
                           'charge_uC', 'tier', 'response_valid']].rename(columns={'Trial_id': 'trial_id'})
    csv_manifest = csv_manifest.sort_values(['subject', 'csv_row']).reset_index(drop=True)
    csv_manifest['reviewed_aligned'] = csv_manifest.csv_row.isin(aligned.csv_row)
    csv_manifest['reviewed_excluded_csv'] = ~csv_manifest.reviewed_aligned
    for _, idx in csv_manifest.groupby('subject').groups.items():
        cell = csv_manifest.loc[idx]
        csv_manifest.loc[idx, 'csv_waveform_run'] = cell.waveform.ne(cell.waveform.shift()).cumsum().to_numpy()
        csv_manifest.loc[idx, 'trial_id_nonincrease'] = cell.trial_id.diff().le(0).to_numpy()
    blocks, halves, phases = support_tables(manifest)
    outputs = dict(stimulus_manifest=manifest, csv_trial_manifest=csv_manifest,
        all_trigger_runs=runs, timestamp_steps=pd.concat(gaps, ignore_index=True),
        recording_summary=pd.DataFrame(recordings), chronology_checks=pd.DataFrame(order_checks),
        block_summary=blocks, half_support=halves, phase_support=phases)
    for name, frame in outputs.items():
        frame.to_csv(output / f'{name}.csv', index=False)
    gap = manifest.previous_gap_s.dropna()
    within = manifest.loc[manifest.block_repetition.gt(1), 'previous_gap_s'].dropna()
    reviewed_blocks = blocks.loc[blocks.aligned.gt(0), 'block_id']
    eeg_halves = halves.loc[halves.eligibility.eq('eeg_eligible') & halves.block_id.isin(reviewed_blocks)]
    eeg_phases = phases.loc[phases.eligibility.eq('eeg_eligible') & phases.block_id.isin(reviewed_blocks)]
    rating_columns = ['Pulse','Electric','Needle','Touch','Tingling','Vibration','Beat','Contraction']
    eligible_ratings = trials.set_index('csv_row').loc[
        manifest.loc[manifest.eeg_eligible, 'csv_row'], rating_columns].apply(pd.to_numeric, errors='coerce')
    summary = dict(experiment='RC-010 / E024', step='1: chronology and class support only',
        date='2026-12-04', participants=int(manifest.subject.nunique()), recordings=len(recordings),
        csv_trials=len(trials), accepted_markers=len(manifest), aligned_trials=len(aligned),
        waveform_runs=len(blocks), reviewed_blocks=len(reviewed_blocks),
        eeg_eligible=int(manifest.eeg_eligible.sum()), perception_eligible=int(manifest.perception_eligible.sum()),
        sensation_reports=dict(all_eight_zero=int(eligible_ratings.eq(0).all(axis=1).sum()),
            any_missing=int(eligible_ratings.isna().any(axis=1).sum()),
            fields=rating_columns, denominator='EEG-eligible aligned trials'),
        prior_qc_excluded=int((manifest.reviewed_aligned & ~manifest.montage_qc_pass).sum()),
        csv_unmatched=int((~csv_manifest.reviewed_aligned).sum()),
        marker_unmatched=int((~manifest.reviewed_aligned).sum()),
        short_known_runs=int((runs.known_task3 & ~runs.stable).sum()),
        unexpected_stable_runs=int((~runs.known_task3 & runs.stable).sum()),
        unexpected_short_runs=int((~runs.known_task3 & ~runs.stable).sum()),
        timestamp_steps=int(sum(r['timestamp_steps'] for r in recordings)),
        unsupported_epoch_markers=int((~manifest.cached_epoch_time_support).sum()),
        epoch_neighbor_markers=int(manifest.cached_epoch_other_stable_marker.sum()),
        gap_s=dict(n=len(gap), minimum=float(gap.min()), median=float(gap.median()),
                   p95=float(gap.quantile(.95)), maximum=float(gap.max()),
                   over30=int(gap.gt(30).sum()), over60=int(gap.gt(60).sum())),
        within_block_gap_s=dict(n=len(within), minimum=float(within.min()), median=float(within.median()),
                               maximum=float(within.max()), over30=int(within.gt(30).sum())),
        half_support={k: int(eeg_halves[k].sum()) for k in eeg_halves if k.startswith('supports_')},
        ordered_phase_support={k: int(eeg_phases[k].sum()) for k in eeg_phases if k.startswith('supports_')},
        complete_block_counts={str(int(k)): int(v) for k, v in blocks.raw_markers.value_counts().items()},
        amplitude_mixing=dict(reviewed_blocks_with_all_three_tiers=int(sum(
            cell.tier.nunique()==3 for _, cell in manifest.loc[manifest.reviewed_aligned].groupby('block_id'))),
            pure_single_tier_early_or_late_halves=int(sum(
                cell.tier.nunique()==1 for _, cell in manifest.loc[manifest.reviewed_aligned].groupby(['block_id','half'])))),
        partition_rule='Complete accepted marker sequence within recording/clock segment/waveform run; '
            'half split at floor(n/2); thirds and four phases use numpy.array_split (earlier parts receive remainder). '
            'No QC/CSV exclusion moves a boundary. Four phases: early calibration, early evaluation, '
            'late calibration, late evaluation. These are metadata-only candidate partitions, not selected fits.',
        limitations=['Triggers are not independently measured current delivery.',
            'No stimulus/clock history is inferred across recording boundaries.',
            'Short/unknown codes remain in the audit; they are not asserted to be stimuli.',
            'No per-trial response-time field was validated; reporting/attention timing is unresolved.',
            'Count feasibility does not establish informative decoding or adequate statistical power.',
            'No EEG response-trend test, feature selection, decoder fit or adaptation conclusion in step 1.'],
        reviewed_cells=[r for r in cells if 'alignment_exception' in r],
        sources=dict(master_csv_sha256=digest(CSV), extraction_audit_sha256=digest(extraction/'extraction_audit.json'),
            aligned_sha256=digest(extraction/'aligned_features.csv'), xdf_events_sha256=digest(extraction/'xdf_events.csv'),
            qc_metadata_sha256=digest(montage/'fit/fold_assignments.csv'), montage_archive_sha256=archive_hash,
            timeline_audit_sha256=digest(cache/'timeline_audit.json'),
            raw_recordings={r['recording']: r['signature']['raw_sha256'] for r in timeline['recordings']}),
        code_sha256={p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
        outputs_sha256={f'{k}.csv': digest(output/f'{k}.csv') for k in outputs})
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    return summary, outputs
