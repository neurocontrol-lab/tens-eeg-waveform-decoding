"""Publish compact descriptive temporal-decoding results; trial-level outputs remain local."""
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .feasibility import sha256


def write_report(output, docs):
    output, docs = Path(output), Path(docs)
    summary = json.loads((output/'summary.json').read_text(encoding='utf-8'))
    protocol = json.loads((output/'protocol.json').read_text(encoding='utf-8'))
    tables = {}
    for filename, digest in summary['outputs_sha256'].items():
        if sha256(output/filename) != digest:
            raise ValueError(f'Decoding output changed: {filename}')
        tables[Path(filename).stem] = pd.read_csv(output/filename)
    cohort = tables['cohort_scores']
    def get(period, train, test):
        return cohort.loc[cohort.period.eq(period)&cohort.train_period.eq(train)&cohort.test_period.eq(test)].iloc[0]
    def score(row):
        return f"{100*row['mean']:.1f}% ({100*row.p10:.1f}–{100*row.p90:.1f}%)"
    def table(frame):
        return '<div class="scroll">'+frame.to_html(index=False,border=0)+'</div>'
    def md(frame):
        rows=['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']
        rows+=['| '+' | '.join(map(str,r))+' |' for r in frame.itertuples(index=False,name=None)]
        return '\n'.join(rows)
    matrices=[]
    for train,test in [('early','early'),('early','late'),('late','early'),('late','late')]:
        pre,post=get('pre',train,test),get('post',train,test)
        matrices.append([train.title()+' → '+test,score(pre),score(post),f"{100*(post['mean']-pre['mean']):+.1f} pp"])
    matrices=pd.DataFrame(matrices,columns=['Train → test','Pre EEG: mean (selection P10–P90)',
        'Post EEG: mean (selection P10–P90)','Post minus pre'])
    effects=tables['temporal_contrasts'].copy()
    effects['Mean difference']=effects['mean'].map(lambda x:f'{100*x:+.1f} pp')
    effects['Selection P10–P90']=effects.apply(lambda r:f'{100*r.p10:+.1f} to {100*r.p90:+.1f} pp',axis=1)
    effects=effects[['period','contrast','Mean difference','Selection P10–P90']]
    settings=pd.DataFrame([
        ['Prediction target','Low / middle / high amplitude within one participant and waveform; equal priors'],
        ['Early / late training','Original trials 1–8 / 16–23; two examples per amplitude (six per model)'],
        ['Early / late testing','Original trials 9–15 / 24–30; one example per amplitude (three per test set)'],
        ['Features','C4, CP2, CP4, CP6, P2, P4 × nine 50-ms mean-voltage bins = 54'],
        ['Post / pre EEG','50–500 ms / −500 to −50 ms; separate decoders with identical trial selections'],
        ['Baseline subtraction','Per-electrode trial mean: post −250 to −50 ms; pre −750 to −550 ms'],
        ['EEG processing','Existing 62-electrode average reference and QC; no added filtering, ICA or trial recovery'],
        ['Classifier','Training-only StandardScaler → shrinkage LDA (lsqr, automatic shrinkage, equal class priors)'],
        ['Repeated selections',f"{summary['repeats']} balanced draws, seed {summary['seed']}; all training/test phases disjoint within a draw"],
        ['Weighting','Average draws and waveform blocks within participant; give five participants equal weight'],
        ['Uncertainty','Selection P10–P90 describes trial-choice variability; it is not a confidence interval'],
    ],columns=['Setting','Choice'])
    preds=tables['predictions']
    confusion=[]
    for keys,cell in preds.groupby(['subject','waveform','block_id','period','train_period','test_period']):
        cm=np.zeros((3,3),dtype=int)
        np.add.at(cm,(cell.true_tier.to_numpy(int),cell.predicted_tier.to_numpy(int)),1)
        confusion.append(dict(zip(['subject','waveform','block_id','period','train_period','test_period'],keys),
            counts=cm.tolist(),unique_test_trials=int(cell.event_id.nunique()),appearances=len(cell)))
    block_rows=[]
    for (subject,waveform,block_id),cell in tables['block_scores'].groupby(['subject','waveform','block_id']):
        row={'Participant':int(subject),'Waveform':waveform}
        for period in ['pre','post']:
            for train,test in [('early','early'),('early','late'),('late','early'),('late','late')]:
                value=cell.loc[cell.period.eq(period)&cell.train_period.eq(train)&cell.test_period.eq(test),'mean'].iloc[0]
                row[f'{period}: {train}→{test}']=f'{100*value:.1f}%'
        block_rows.append(row)
    all_blocks=pd.DataFrame(block_rows)
    note=(f"Seven eligible waveform blocks from five participants; {summary['repeats']} balanced trial selections. "
        'Each fitted decoder has six training observations and 54 features; each evaluation has three observations. '
        'Scores are descriptive feasibility results. The 33.3% value is a reference, not a significance threshold.')
    limits=('Repeated selections reuse the same trials. They do not supply additional independent data. '
        'A single draw’s balanced accuracy changes in 33.3-percentage-point steps. No formal above-chance '
        'or temporal-change test was performed. Differences do not establish adaptation or recording drift; '
        'decoding can also reflect stimulus-related artifacts. Unsupported blocks and their QC remain unchanged.')
    narrative=(f"Early→late balanced accuracy averaged {100*get('post','early','late')['mean']:.1f}% for post EEG "
        f"and {100*get('pre','early','late')['mean']:.1f}% for pre EEG. Late→late scores averaged "
        f"{100*get('post','late','late')['mean']:.1f}% post and {100*get('pre','late','late')['mean']:.1f}% pre. "
        'These means give participants equal weight and average all fixed trial selections.')
    transfer = get('post','early','late')['mean']-get('post','early','early')['mean']
    recalibration = get('post','late','late')['mean']-get('post','early','late')['mean']
    pattern = ('The averaged post scores follow the proposed decline/recalibration pattern, without a formal test.'
        if transfer < 0 and recalibration > 0 else
        'The averaged post scores do not show the proposed pattern of transfer loss followed by recovery with late calibration.')
    interpretation = (f'Post early→late minus early→early was {100*transfer:+.1f} percentage points. '
        f'Late→late minus early→late, using the same late test observations, was {100*recalibration:+.1f} points. '
        + pattern + ' Results vary across the individual blocks shown above.')
    text=f'''# RC-010. Temporal amplitude-decoder feasibility results

11 December 2026. [Interactive decoder report](Reports/RC-010-decoding/index.html) ·
[Frozen specification](RC010_TEMPORAL_DECODING_SPECIFICATION.md) ·
[Block support audit](RC010_TEMPORAL_DECODER_FEASIBILITY.md)

## Question and settings

Does an amplitude decoder calibrated early within a participant–waveform block generalize to later
trials, and does late calibration improve prediction of the same late test observations?

{note}

{md(settings)}

## Descriptive cohort results

{narrative}

{md(matrices)}

P10–P90 ranges summarize variation across the 100 trial selections, not independent-sample
uncertainty. The first selection and all individual predictions are retained locally. The interactive
report displays first-draw matrices alongside repeat means and per-class confusion.

{md(effects)}

## All seven blocks

{md(all_blocks)}

## Interpretation

{interpretation}

{limits}

Weight/pattern comparisons and current-monitor timing checks remain deferred. The trial retention
rule was not relaxed. This decoding feasibility run complements the earlier response-trend regressions;
its baseline subtraction is the fixed decoder representation, not the baseline-covariate trend model.

## Reproduce and provenance

Run `python -m experiments.response_characterization.e024_temporal_response_stability.decoding --stage plan`,
then `--stage fit`, then `--stage report`. Defaults use `{output.as_posix()}`.
The frozen `protocol.json`, `freeze.json` and `trial_selections.csv` precede fitting; fit refuses changed
code, protocols or input hashes. Local `predictions.csv` and `scores.csv` preserve every draw, model,
true/predicted class and evaluation observation. Aggregate CSVs retain block, participant and cohort
scores and matched differences. Confusion counts are repeated prediction appearances, with unique
test-trial counts separately reported. EEG feature values and event IDs are not embedded in the HTML.

Protocol SHA256: `{summary['sources']['protocol_sha256']}`.
Measurement archive SHA256: `{summary['sources']['measurements_sha256']}`.
Versions: `{json.dumps(summary['versions'],sort_keys=True)}`.
'''
    docs.mkdir(parents=True,exist_ok=True)
    (docs/'RC010_TEMPORAL_DECODING_RESULTS.md').write_text(text,encoding='utf-8')
    body=('<header><p>RC-010 / E024 · 11 December 2026</p><h1>Temporal amplitude-decoder feasibility</h1>'
        '<p>Within-participant, within-waveform early/late amplitude decoding from fixed EEG features.</p>'
        '<a href="../RC-010-feasibility/index.html">Block support audit</a> · '
        '<a href="../RC-010-responses/index.html">Response trends</a> · '
        '<a href="../../RC010_TEMPORAL_DECODING_RESULTS.md">Results and provenance</a></header>'
        '<section><h2>Question and analysis settings</h2><p>Does an early amplitude decoder remain useful later, '
        'and does late calibration help on the same late test trials?</p><p>'+html.escape(note)+'</p>'+table(settings)+'</section>'
        '<section><h2>Descriptive cohort results</h2><p>'+html.escape(narrative)+'</p>'+table(matrices)+
        '<p>Ranges are the 10th–90th percentiles across trial selections. They are not confidence intervals. '
        'Post-minus-pre differences use the same trial selections and temporal cells.</p>'+table(effects)+'</section>'
        '@@EXPLORER@@'
        '<section><h2>Participant summaries</h2><p>Each participant’s waveform blocks receive equal weight. '
        'The cohort above gives each of the five participants equal weight.</p><div id="participant-table" class="scroll"></div></section>'
        '<section><h2>All seven blocks</h2>'+table(all_blocks)+'</section>'
        '<section><h2>Interpretation</h2><p>'+html.escape(interpretation)+'</p><p>'+html.escape(limits)+'</p><p>Weight comparisons and '
        'current-monitor timing checks remain deferred. No trials were recovered or eligibility rules relaxed.</p></section>')
    payload=dict(blocks=json.loads(tables['block_scores'].to_json(orient='records')),
        participants=json.loads(tables['participant_scores'].to_json(orient='records')),
        draw0=json.loads(tables['scores'].loc[tables['scores'].repeat.eq(0)].to_json(orient='records')),
        confusion=confusion,repeats=summary['repeats'])
    template=Path(__file__).with_name('decoding_report.html').read_text(encoding='utf-8')
    explorer=template.split('<!-- EXPLORER START -->')[1].split('<!-- EXPLORER END -->')[0]
    page=template.split('<!-- EXPLORER END -->')[1].replace('@@BODY@@',body.replace('@@EXPLORER@@',explorer))
    page=page.replace('@@DATA@@',json.dumps(payload,allow_nan=False).replace('</','<\\/'))
    folder=docs/'Reports/RC-010-decoding';folder.mkdir(parents=True,exist_ok=True)
    (folder/'index.html').write_text(page,encoding='utf-8')
    provenance=dict(summary_sha256=sha256(output/'summary.json'),generator_sha256=sha256(__file__),
        template_sha256=sha256(Path(__file__).with_name('decoding_report.html')),
        html_sha256=sha256(folder/'index.html'))
    (output/'report_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    print(f"Published {folder/'index.html'}",flush=True)
