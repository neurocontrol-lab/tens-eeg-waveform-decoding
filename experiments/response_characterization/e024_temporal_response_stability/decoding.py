"""Small, fixed-feature within-block temporal-generalization feasibility decoder."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .feasibility import PHASES, RANGES, sha256

ROI = ('C4', 'CP2', 'CP4', 'CP6', 'P2', 'P4')
PERIODS = ('post', 'pre')
DATE = '2026-12-11'


def balanced_plan(events, blocks, seed=20261211, repeats=100):
    """Select on identity, phase and amplitude alone; no EEG features enter this function."""
    rows = []
    eligible = blocks.loc[blocks.eeg_supports_2train_1test].sort_values(['subject', 'waveform'])
    for block_number, block in enumerate(eligible.itertuples()):
        cell = events.loc[events.block_id.eq(block.block_id) & events.eeg_eligible]
        for repeat in range(repeats):
            rng = np.random.default_rng(np.random.SeedSequence([seed, block_number, repeat]))
            selected = []
            for phase in PHASES:
                n = 2 if phase.endswith('train') else 1
                for tier in range(3):
                    candidates = cell.loc[cell.decoder_phase.eq(phase) & cell.tier.eq(tier)].sort_values('block_repetition')
                    if len(candidates) < n:
                        raise ValueError('Eligible block does not support the frozen quotas')
                    choice = np.sort(rng.choice(len(candidates), n, replace=False))
                    for event in candidates.iloc[choice].itertuples():
                        row = dict(repeat=repeat, subject=int(block.subject), waveform=block.waveform,
                            block_id=block.block_id, phase=phase, tier=tier,
                            event_id=event.event_id, csv_row=int(event.csv_row),
                            block_repetition=int(event.block_repetition))
                        rows.append(row)
                        selected.append(event.event_id)
            if len(set(selected)) != 18:
                raise ValueError('Training and testing observations overlap')
    return pd.DataFrame(rows)


def freeze(feasibility, output, seed=20261211, repeats=100):
    feasibility, output = Path(feasibility), Path(output)
    if repeats < 1:
        raise ValueError('repeats must be positive')
    source = json.loads((feasibility / 'summary.json').read_text(encoding='utf-8'))
    for name in ('split_manifest.csv', 'block_support.csv'):
        if sha256(feasibility / name) != source['outputs_sha256'][name]:
            raise ValueError(f'Feasibility provenance mismatch: {name}')
    events = pd.read_csv(feasibility / 'split_manifest.csv')
    blocks = pd.read_csv(feasibility / 'block_support.csv')
    plan = balanced_plan(events, blocks, seed, repeats)
    if plan.block_id.nunique() != 7 or plan.subject.nunique() != 5:
        raise ValueError('Expected the audited seven blocks / five participants')
    protocol = dict(date=DATE, experiment='RC-010 / E024', seed=seed, repeats=repeats,
        blocks=7, participants=5, phase_ranges=dict(zip(PHASES, RANGES)),
        train_per_class=2, test_per_class=1, train_per_model=6, test_per_evaluation=3,
        target='Three amplitude tiers within each participant-waveform block; fixed equal class priors',
        roi=list(ROI), features='54 fixed bin-major features: nine 50-ms means × six electrodes',
        eeg='Reused 62-channel average reference; existing QC; no added filter, ICA or trial recovery',
        post_window_ms=[50,500], pre_window_ms=[-500,-50],
        baseline_windows_ms=dict(post=[-250,-50], pre=[-750,-550]),
        baseline='Subtract the same-electrode, same-trial fixed baseline from each bin',
        decoder='Training-only StandardScaler + LDA(solver=lsqr, shrinkage=auto, priors=[1/3,1/3,1/3])',
        selection='Random without replacement within each fixed phase and tier; same selections for pre/post and all temporal comparisons; no tuning or feature selection',
        summaries='Mean across repeats; equal blocks within participant, then equal participants. Trial-selection 10th-90th percentiles are descriptive, not confidence intervals.',
        contrasts=['early-to-late minus early-to-early', 'late-to-late minus early-to-late', 'post minus pre for each temporal cell'],
        inference='No formal significance test; repeated observations are not independent. Chance reference 1/3.',
        next='Weight comparisons and current-monitor timing investigation deferred',
        source_feasibility_summary_sha256=sha256(feasibility / 'summary.json'),
        source_manifest_sha256=sha256(feasibility / 'split_manifest.csv'),
        code_sha256=sha256(__file__))
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / 'trial_selections.csv'
    protocol_path = output / 'protocol.json'
    # Never silently replace a frozen selection/protocol, especially after seeing predictions.
    planned_csv = plan.to_csv(index=False)
    if plan_path.exists() and plan_path.read_text(encoding='utf-8') != planned_csv:
        raise ValueError('Different frozen selections exist; use a new output directory')
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
        raise ValueError('Different frozen protocol exists; use a new output directory')
    plan_path.write_text(planned_csv, encoding='utf-8')
    protocol_path.write_text(json.dumps(protocol, indent=2)+'\n', encoding='utf-8')
    (output / 'freeze.json').write_text(json.dumps(dict(protocol_sha256=sha256(protocol_path),
        selections_sha256=sha256(plan_path)), indent=2)+'\n', encoding='utf-8')
    return protocol


def features(bins, baselines, channels):
    picks = [list(channels).index(c) for c in ROI]
    if bins.shape[1:3] != (2, 9) or baselines.shape != (len(bins), 2, len(channels)):
        raise ValueError('Unexpected measurement dimensions')
    corrected = bins - baselines[:, :, None, :]
    result = np.take(corrected, picks, axis=3).reshape(len(bins), 2, 54)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite decoder features')
    return result


def fitted_model(x, y):
    if sorted(np.unique(y).tolist()) != [0, 1, 2] or not np.all(np.bincount(y) == 2):
        raise ValueError('Training must contain exactly two trials of each amplitude')
    model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(
        solver='lsqr', shrinkage='auto', priors=np.repeat(1/3, 3)))
    return model.fit(x, y)


def summarize(scores):
    keys = ['period', 'train_period', 'test_period']
    block = scores.groupby(['subject','waveform','block_id']+keys).balanced_accuracy.agg(
        mean='mean', p10=lambda x:x.quantile(.1), p90=lambda x:x.quantile(.9)).reset_index()
    participant_repeat = scores.groupby(['repeat','subject']+keys).balanced_accuracy.mean().reset_index()
    participant = participant_repeat.groupby(['subject']+keys).balanced_accuracy.mean().reset_index()
    cohort_repeat = participant_repeat.groupby(['repeat']+keys).balanced_accuracy.mean().reset_index()
    cohort = cohort_repeat.groupby(keys).balanced_accuracy.agg(
        mean='mean', p10=lambda x:x.quantile(.1), p90=lambda x:x.quantile(.9)).reset_index()
    wide = scores.pivot(index=['repeat','subject','waveform','block_id','period'],
                        columns=['train_period','test_period'], values='balanced_accuracy')
    effects = []
    for name, values in (
        ('Transfer change: early→late minus early→early', wide[('early','late')]-wide[('early','early')]),
        ('Late recalibration: late→late minus early→late', wide[('late','late')]-wide[('early','late')])):
        frame = values.rename('difference').reset_index()
        frame['contrast'] = name
        effects.append(frame)
    effects = pd.concat(effects, ignore_index=True)
    effect_repeat = effects.groupby(['repeat','subject','period','contrast']).difference.mean().groupby(
        ['repeat','period','contrast']).mean().reset_index()
    contrasts = effect_repeat.groupby(['period','contrast']).difference.agg(
        mean='mean', p10=lambda x:x.quantile(.1), p90=lambda x:x.quantile(.9)).reset_index()
    prepost = cohort_repeat.pivot(index=['repeat','train_period','test_period'], columns='period', values='balanced_accuracy')
    prepost = (prepost.post-prepost.pre).rename('difference').reset_index()
    post_minus_pre = prepost.groupby(['train_period','test_period']).difference.agg(
        mean='mean', p10=lambda x:x.quantile(.1), p90=lambda x:x.quantile(.9)).reset_index()
    return dict(block_scores=block, participant_scores=participant, cohort_scores=cohort,
                cohort_repeat_scores=cohort_repeat, temporal_contrasts=contrasts,
                post_minus_pre=post_minus_pre)


def fit(feasibility, measurements, output):
    feasibility, measurements, output = map(Path, (feasibility, measurements, output))
    frozen = json.loads((output/'freeze.json').read_text(encoding='utf-8'))
    for name, key in (('protocol.json','protocol_sha256'), ('trial_selections.csv','selections_sha256')):
        if sha256(output/name) != frozen[key]:
            raise ValueError('Frozen protocol or selections changed')
    protocol = json.loads((output/'protocol.json').read_text(encoding='utf-8'))
    if sha256(__file__) != protocol['code_sha256']:
        raise ValueError('Decoder code changed after freezing the protocol')
    if sha256(feasibility/'summary.json') != protocol['source_feasibility_summary_sha256']:
        raise ValueError('Source feasibility result changed')
    if sha256(feasibility/'split_manifest.csv') != protocol['source_manifest_sha256']:
        raise ValueError('Source split manifest changed')
    meta = json.loads((measurements/'measurement_summary.json').read_text(encoding='utf-8'))
    for name in ('measurements.npz','trials.csv'):
        if sha256(measurements/name) != meta['outputs_sha256'][name]:
            raise ValueError(f'Measurement provenance mismatch: {name}')
    feasibility_meta = json.loads((feasibility/'summary.json').read_text(encoding='utf-8'))
    if meta['sources']['audit_manifest_sha256'] != feasibility_meta['source_manifest_sha256']:
        raise ValueError('Measurement and split audits differ')
    if tuple(meta['period_order']) != PERIODS:
        raise ValueError('Unexpected feature period order')
    trials = pd.read_csv(measurements/'trials.csv')
    with np.load(measurements/'measurements.npz') as z:
        np.testing.assert_array_equal(z['csv_rows'], trials.csv_row)
        x = features(z['bins'], z['baselines'], z['channels'])
    plan = pd.read_csv(output/'trial_selections.csv')
    checked = plan.merge(trials[['csv_row','event_id','tier','eeg_eligible','block_id','block_repetition']],
        on='csv_row', validate='many_to_one', suffixes=('','_source'))
    if len(checked) != len(plan) or not checked.eeg_eligible.all():
        raise ValueError('Planned trials missing or EEG-ineligible')
    for field in ('event_id','tier','block_id','block_repetition'):
        if not checked[field].eq(checked[field+'_source']).all():
            raise ValueError('Planned identity or class differs from measurements')
    lookup = {int(row):i for i,row in enumerate(trials.csv_row)}
    predictions, scores, diagnostics = [], [], []
    with threadpool_limits(limits=1):
        for (subject,waveform,block_id), block_plan in plan.groupby(['subject','waveform','block_id'],sort=True):
            print(f'Temporal decoding: participant {subject}, {waveform}', flush=True)
            for repeat, selected in block_plan.groupby('repeat', sort=True):
                if selected.event_id.duplicated().any():
                    raise ValueError('Overlapping calibration/evaluation data')
                for pi, period in enumerate(PERIODS):
                    for train_period in ('early','late'):
                        train = selected.loc[selected.phase.eq(train_period+'_train')]
                        train_idx = [lookup[int(row)] for row in train.csv_row]
                        y = train.tier.to_numpy(int)
                        model = fitted_model(x[train_idx,pi], y)
                        identity = dict(subject=int(subject),waveform=waveform,block_id=block_id,
                                        repeat=int(repeat),period=period,train_period=train_period)
                        diagnostics.append(dict(**identity, training_trials=len(train), features=54,
                            constant_training_features=int((np.var(x[train_idx,pi],axis=0)==0).sum())))
                        for test_period in ('early','late'):
                            test = selected.loc[selected.phase.eq(test_period+'_test')]
                            test_idx = [lookup[int(row)] for row in test.csv_row]
                            truth = test.tier.to_numpy(int)
                            if not np.array_equal(np.bincount(truth,minlength=3),np.ones(3,dtype=int)):
                                raise ValueError('Test set must contain one trial of every amplitude')
                            pred = model.predict(x[test_idx,pi])
                            prob = model.predict_proba(x[test_idx,pi])
                            if not np.isfinite(prob).all():
                                raise ValueError('Nonfinite predictions')
                            cm = confusion_matrix(truth,pred,labels=[0,1,2])
                            recall = np.diag(cm)/cm.sum(axis=1)
                            scores.append(dict(**identity,test_period=test_period,test_trials=len(test),
                                balanced_accuracy=float(recall.mean()),
                                **{f'recall_{t}':float(recall[t]) for t in range(3)}))
                            for i, event in enumerate(test.itertuples()):
                                predictions.append(dict(**identity,test_period=test_period,
                                    event_id=event.event_id,csv_row=int(event.csv_row),
                                    block_repetition=int(event.block_repetition),true_tier=int(truth[i]),
                                    predicted_tier=int(pred[i]),
                                    **{f'probability_{t}':float(prob[i,t]) for t in range(3)}))
    predictions, scores, diagnostics = map(pd.DataFrame,(predictions,scores,diagnostics))
    tables = dict(predictions=predictions, scores=scores, fit_diagnostics=diagnostics, **summarize(scores))
    for name,frame in tables.items():
        frame.to_csv(output/(name+'.csv'),index=False)
    summary = dict(experiment='RC-010 / E024', date=DATE, blocks=7, participants=5,
        repeats=protocol['repeats'], seed=protocol['seed'], fitted_models=len(diagnostics),
        prediction_appearances=len(predictions), unique_evaluation_trials=int(predictions.event_id.nunique()),
        features=54, chance_reference=1/3, training_trials=6, test_trials_per_evaluation=3,
        cohort_weighting='Equal waveform blocks within participant, then equal participants',
        uncertainty='10th-90th percentiles across repeated trial selections; not confidence intervals',
        significance='Not tested; feasibility analysis only; repetitions and repeated trial appearances are not independent',
        cohort_scores=json.loads(tables['cohort_scores'].to_json(orient='records')),
        temporal_contrasts=json.loads(tables['temporal_contrasts'].to_json(orient='records')),
        post_minus_pre=json.loads(tables['post_minus_pre'].to_json(orient='records')),
        sources=dict(freeze_sha256=sha256(output/'freeze.json'), protocol_sha256=frozen['protocol_sha256'],
            selections_sha256=frozen['selections_sha256'],
            measurement_summary_sha256=sha256(measurements/'measurement_summary.json'),
            measurements_sha256=sha256(measurements/'measurements.npz')),
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__),
        outputs_sha256={name+'.csv':sha256(output/(name+'.csv')) for name in tables})
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['plan','fit','report'],required=True)
    p.add_argument('--feasibility',type=Path,default=Path('output/rc010_temporal_feasibility_20261211'))
    p.add_argument('--measurements',type=Path,default=Path('output/rc010_measurements_20261204'))
    p.add_argument('--output',type=Path,default=Path('output/rc010_temporal_decoding_20261211'))
    p.add_argument('--docs',type=Path,default=Path('Docs'))
    p.add_argument('--seed',type=int,default=20261211)
    p.add_argument('--repeats',type=int,default=100)
    a=p.parse_args()
    if a.stage=='plan':
        print(json.dumps(freeze(a.feasibility,a.output,a.seed,a.repeats),indent=2))
    elif a.stage=='fit':
        print(json.dumps(fit(a.feasibility,a.measurements,a.output),indent=2))
    else:
        from .decoding_report import write_report
        write_report(a.output,a.docs)


if __name__=='__main__':
    main()
