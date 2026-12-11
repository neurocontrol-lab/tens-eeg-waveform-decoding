"""Small standalone metadata report; no model predictions or raw EEG are published."""
import html
import json
from pathlib import Path
import pandas as pd


def markdown_table(frame):
    columns = list(frame.columns)
    rows = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * len(columns)) + ' |']
    rows += ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in frame.itertuples(index=False, name=None)]
    return '\n'.join(rows)


def overview(s):
    return 'Audit of Task 3 event alignment, EEG/report eligibility, stimulation history and trial support for early-to-late amplitude decoding.'


def support_frame(s):
    return pd.DataFrame([
        {'Training trials per amplitude': train, 'Test trials per amplitude': test,
         'Blocks passing half-count check / 50': s['half_support'][f'supports_{train}train_{test}test'],
         'Blocks passing ordered-phase check / 50': s['ordered_phase_support'][f'supports_{train}train_{test}test']}
        for train, test in ((2,1),(2,2),(3,1),(3,2))])


def write_reports(s, t, output, docs):
    output = Path(output); docs = Path(docs)
    blocks=t['block_summary']; manifest=t['stimulus_manifest']
    half=t['half_support']; phases=t['phase_support']; counts=support_frame(s)
    order=[]
    for subject, cell in blocks.groupby('subject', sort=True):
        # CSV order establishes file order, but never establishes cross-file clock continuity.
        reviewed=cell.loc[cell.aligned.gt(0)].sort_values('first_csv_row')
        order.append({'Participant': int(subject), 'Reviewed waveform order': ' → '.join(reviewed.waveform),
                      'EEG usable': int(reviewed.eeg_eligible.sum()),
                      'Perception usable': int(reviewed.perception_eligible.sum())})
    order=pd.DataFrame(order)
    cohort = pd.DataFrame([
        ['Participants', f"{s['participants']} (3–12)", 'XDF recordings', s['recordings']],
        ['Reviewed waveform blocks', s['reviewed_blocks'], 'Aligned trials', f"{s['aligned_trials']:,}"],
        ['Trials per block', 30, 'Trials per amplitude per block', 10],
        ['Accepted Task 3 markers', f"{s['accepted_markers']:,}", 'Unmatched marker / CSV rows', f"{s['marker_unmatched']} / {s['csv_unmatched']}"],
        ['EEG eligible', f"{s['eeg_eligible']:,}", 'EEG amplitude-QC exclusions', s['prior_qc_excluded']],
        ['EEG + sensation report', f"{s['perception_eligible']:,}", 'EEG-eligible all-zero reports', s['sensation_reports']['all_eight_zero']],
    ], columns=['Cohort measure', 'Count', 'Cohort measure ', 'Count '])
    report_note = (
        'EEG eligible applies signal and timing checks. EEG + sensation report additionally requires '
        'a nonempty sensation-rating record. All eight ratings being zero is the study’s failed/no-response '
        'code, according to the data collector. It does not identify why the response was absent. '
        'Those trials remain available under EEG eligible.')
    report_fields = pd.DataFrame([
        ['All eight sensation ratings zero', s['sensation_reports']['all_eight_zero']],
        ['Any sensation-rating field missing', s['sensation_reports']['any_missing']],
    ], columns=['Report check among EEG-eligible trials', 'Trials'])
    qc_note = ('EEG amplitude QC rejects a trial if any of the 62 average-referenced electrodes exceeds '
        '500 µV peak-to-peak in either −750 to −50 ms or +50 to +500 ms. '
        'All excluded EEG trials exceeded this threshold; their event alignment was retained.')
    timing = pd.DataFrame([
        ['Timestamp discontinuities', s['timestamp_steps'], 'Sample interval differs from 1 ms by more than ±10%'],
        ['Accepted markers with complete epoch timing', f"{s['accepted_markers']-s['unsupported_epoch_markers']:,} / {s['accepted_markers']:,}", '−750 to +500 ms; includes both analysis windows'],
        ['Epochs containing another stable marker onset', s['epoch_neighbor_markers'], 'Check over the same epoch'],
        ['Short recognized-code runs', s['short_known_runs'], 'Below the three-sample acceptance threshold'],
        ['Short unexpected-code runs', s['unexpected_short_runs'], 'Retained in the marker audit'],
        ['Stable unexpected-code runs', s['unexpected_stable_runs'], 'Codes 1–9 at participant 11’s recording start; outside candidate epochs'],
    ], columns=['Timing / marker check', 'Result', 'Definition / location'])
    intervals = pd.DataFrame([
        ['Within-recording intervals', f"{s['gap_s']['n']:,}"],
        ['Median interval', f"{s['gap_s']['median']:.3f} s"],
        ['Interval range', f"{s['gap_s']['minimum']:.3f}–{s['gap_s']['maximum']:.3f} s"],
        ['Intervals over 30 s / over 60 s', f"{s['gap_s']['over30']} / {s['gap_s']['over60']}"],
        ['Within-waveform-run median', f"{s['within_block_gap_s']['median']:.3f} s"],
    ], columns=['Accepted-marker spacing', 'Result'])
    timing_note = ('Accepted Task 3 triggers last at least three samples (3 ms at 1,000 Hz). '
        'Analysis windows are pre −500 to −50 ms and post +50 to +500 ms. '
        'Intervals use the complete accepted-marker history before QC exclusions. '
        'Long intervals do not by themselves establish recording faults or breaks. '
        'Across-file intervals, physical current-delivery timing and per-trial response times remain unverified.')
    purpose = ('Can an amplitude decoder trained on early trials be evaluated independently on early and late trials? '
        'This check asks whether each participant–waveform block contains enough trials of all three current '
        'amplitudes for separate training and test sets in both periods.')
    partitions = pd.DataFrame([
        ['Half-count check', 'Early: 1–15; late: 16–30', 'Enough examples for disjoint training/test subsets in each half; does not enforce training before testing within a half'],
        ['Ordered-phase check', 'Early train: 1–8; early test: 9–16; late train: 17–23; late test: 24–30', 'Training precedes testing in both periods; all four sets are separate'],
    ], columns=['Candidate partition', 'Original trial positions in a 30-trial block', 'What it checks'])
    support_note = ('A block passes only if every amplitude meets the stated training AND test counts '
        'in BOTH early and late periods. Results use EEG-eligible trials from the 50 reviewed blocks. '
        'The two partition schemes are separate; QC exclusions do not move their boundaries.')
    implication = ('Only a small subset supports strictly ordered early/late calibration and evaluation. '
        'Dose-matched response-trend analysis can use the broader cohort; temporal decoding requires '
        'careful treatment of the limited independent training/test support.')
    exceptions = pd.DataFrame([
        ['6 · LinInc', 'CSV rows 2002–2031 retained; two earlier unmatched rows preserved', 'Earlier logged attempts are not inserted as XDF deliveries'],
        ['12 · Sine', 'CSV rows 4560–4589 retained; 19 earlier unmatched rows preserved', 'Earlier logged attempts are not inserted as XDF deliveries'],
        ['9 · LinDec', 'One unmatched marker retained at sample 3,178,732 in the first file; full block in the second file', 'No stimulus history or clock continuity inferred across the recording boundary'],
    ], columns=['Participant · waveform', 'Reviewed alignment rule', 'History treatment'])
    chronology_note = ('Aligned CSV rows follow recorded sample order within every recording. Waveform order '
        'varies across participants. The raw history contains 50 complete waveform runs and one isolated '
        'unmatched marker; only the complete reviewed blocks enter the feasibility denominator.')
    sources='\n'.join(f'- `{name}`: `{value}`' for name,value in s['sources'].items() if isinstance(value,str))
    text=f"""# RC-010. Task 3 audit report

**4 December 2026.** Chronology, EEG/report eligibility and amplitude-class support.
[Research plan](RC010_TEMPORAL_RESPONSE_STABILITY_PLAN.md) · [Audit report](Reports/RC-010/index.html)

## Scope and cohort

{overview(s)}

{markdown_table(cohort)}

{qc_note}

## Sensation-report eligibility

{report_note}

{markdown_table(report_fields)}

## Timing and marker checks

{markdown_table(timing)}

{markdown_table(intervals)}

{timing_note}

## Trial support for early-to-late amplitude decoding

{purpose}

{markdown_table(partitions)}

{support_note}

{markdown_table(counts)}

{implication}

## Recorded order and retained support

{markdown_table(order)}

{chronology_note}

## Reviewed alignment exceptions

{markdown_table(exceptions)}

## Reproduction and provenance

Run `python -m experiments.response_characterization.e024_temporal_response_stability` from the repository root with the reviewed local inputs available. [Package/run guide](../experiments/response_characterization/e024_temporal_response_stability/README.md).
Local output: `{output.as_posix()}`. The complete marker history, CSV-only attempts, recording checks, class counts and `summary.json` preserve input, code and output hashes. Raw-file hashes are retained in the trigger-stream cache.

{sources}
"""
    docs.mkdir(parents=True,exist_ok=True)
    (docs/'RC010_STEP1_CHRONOLOGY_AUDIT.md').write_text(text,encoding='utf-8')
    # Embed compact metadata only, no raw EEG, dependencies or local-file fetches.
    payload={k:json.loads(frame.to_json(orient='records')) for k,frame in
        [('blocks',blocks),('half',half),('phases',phases),('events',manifest[[
            'subject','block_id','block_repetition','waveform','tier','amplitude_mA',
            'previous_gap_s','half','third','phase','eeg_eligible','perception_eligible','reviewed_aligned']])]}
    def prose(value):
        return '<p>'+html.escape(value)+'</p>'
    def table(frame):
        return '<div class="scroll">'+frame.to_html(index=False,border=0)+'</div>'
    cohort_html = '<section id="cohort"><h2>Scope and cohort</h2>'+prose(overview(s))+table(cohort)+'</section>'
    body = '<section id="timing"><h2>Timing and marker checks</h2>'+table(timing)+table(intervals)+prose(timing_note)+'</section>'
    body += '<section id="feasibility"><h2>Trial support for early-to-late amplitude decoding</h2>'+prose(purpose)+table(partitions)+prose(support_note)+table(counts)+prose(implication)+'</section>'
    tail = '<section><h2>EEG and sensation-report eligibility</h2>'+prose(qc_note)+prose(report_note)+table(report_fields)+'</section>'
    tail += '<section><h2>Reviewed alignment exceptions</h2>'+table(exceptions)+prose(chronology_note)+'</section>'
    page=HTML.replace('@@COHORT@@',cohort_html).replace('@@BODY@@',body).replace('@@TAIL@@',tail).replace('@@ORDER@@',order.to_html(index=False,border=0))
    page=page.replace('@@DATA@@',json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('</','<\\/'))
    folder=docs/'Reports/RC-010';folder.mkdir(parents=True,exist_ok=True)
    (folder/'index.html').write_text(page,encoding='utf-8')


HTML=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RC-010 · Task 3 audit report</title><style>
body{font:16px/1.6 system-ui,sans-serif;color:#172b3a;background:#f2f5f7;margin:0}main{max-width:1150px;margin:auto;padding:30px 22px}
section,header{background:white;border:1px solid #dae2e7;border-radius:9px;padding:22px;margin-bottom:20px}h1{line-height:1.25}h2{font-size:1.3em}h3{font-size:1.1em}
p{max-width:100ch}table{border-collapse:collapse;font-size:14px;width:100%;margin:14px 0}th,td{padding:8px 10px;text-align:left;border-bottom:1px solid #dce3e7}th{background:#edf3f6}code{background:#edf3f6;padding:2px 4px}
.scroll{overflow-x:auto}.controls{display:flex;gap:16px;flex-wrap:wrap}label{display:flex;flex-direction:column;font-weight:600}select{font:inherit;padding:6px;max-width:100%}svg{min-width:680px;width:100%;height:auto}.note{color:#4c6271;font-size:14px}.legend span{margin-right:16px}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}a{color:#076394}
</style><main><header><p>RC-010 / E024 · 4 December 2026</p><h1>Task 3 audit report</h1><p>Event chronology, trial eligibility and amplitude-class support.</p><a href="../../RC010_TEMPORAL_RESPONSE_STABILITY_PLAN.md">Research plan</a> · <a href="../../RC010_STEP1_CHRONOLOGY_AUDIT.md">Methods and provenance</a></header>
@@COHORT@@
<section><h2>Symmetric temporal-decoder split</h2><p>The current decoding allocation is early training 1–8, early testing 9–15, late training 16–23 and late testing 24–30. The <a href="../RC-010-feasibility/index.html">symmetric-split feasibility audit</a> reports its amplitude counts and eligible blocks. The four-phase explorer below preserves the historical 4 December allocation.</p></section>
<section id="explorer"><h2>Individual waveform-block audit</h2><div class="controls">
<label>Participant<select id="subject"></select></label><label>Waveform run<select id="block"></select></label>
<label>Count eligibility<select id="eligibility"><option value="eeg_eligible">EEG eligible</option><option value="perception_eligible">EEG + sensation report</option></select></label></div>
<p class="note" id="eligibility-help">EEG + sensation report requires all eight sensation ratings to be recorded and at least one to be nonzero. All-zero ratings are the study’s failed/no-response code; they do not establish why a response was absent. Those trials remain in the EEG-only count.</p>
<p id="block-info"></p><h3>Chronological amplitude sequence</h3><div class="scroll"><svg id="sequence" viewBox="0 0 1000 250" role="img" aria-label="Amplitude tier by repetition in the complete accepted-marker sequence"></svg></div>
<div class="legend note"><span><i class="dot" style="background:#126e93"></i>Eligible</span><span><i class="dot" style="background:#cc6a20"></i>Excluded or unmatched</span>Hover over a marker for its original repetition and preceding interval.</div>
<p class="note">Shaded regions show the four ordered candidate phases; the dashed line shows the separate early/late half boundary. No excluded event is removed from the horizontal axis. Tier labels are relative to this participant and waveform, not equal currents across waveforms.</p>
<h3>Counts in each chronological half</h3><p class="note">Low, middle and high refer to stimulation-current amplitude for the selected participant and waveform. Early and late refer to chronological trial periods. Each cell counts eligible trials at that amplitude in that period.</p><div id="half-table" class="scroll"></div><h3>Counts in four ordered phases</h3><div id="phase-table" class="scroll"></div><p id="support-message"></p></section>
@@BODY@@
<section><h2>Recorded order by participant</h2><div class="scroll">@@ORDER@@</div><p class="note">File order follows matched CSV rows; no cross-file time interval is inferred.</p></section>
@@TAIL@@<footer class="note">Detailed audit tables and input hashes are documented in the methods and provenance record.</footer></main>
<script type="application/json" id="report-data">@@DATA@@</script><script>
'use strict';const D=JSON.parse(document.getElementById('report-data').textContent);
const el=id=>document.getElementById(id),phases=['early_calibration','early_evaluation','late_calibration','late_evaluation'];
const subjects=[...new Set(D.blocks.map(x=>x.subject))].sort((a,b)=>a-b);
subjects.forEach(s=>el('subject').add(new Option('Participant '+s,s)));
function blocks(){const s=+el('subject').value;el('block').replaceChildren();D.blocks.filter(x=>x.subject===s).forEach((b,i)=>el('block').add(new Option(b.waveform+' · run '+(i+1)+(b.aligned===0?' (unmatched marker)':''),b.block_id)));draw();}
function table(id,rows,amplitudes){el(id).innerHTML='<table><thead><tr><th>Chronological period</th>'+['Low','Middle','High'].map((label,t)=>'<th>'+label+' amplitude'+(amplitudes[t]===undefined?'':' ('+Number(amplitudes[t].toFixed(4))+' mA)')+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
function draw(){const id=el('block').value,e=el('eligibility').value,b=D.blocks.find(x=>x.block_id===id),xs=D.events.filter(x=>x.block_id===id),n=xs.length;
el('block-info').textContent=b.recording+' · '+b.raw_markers+' accepted markers · '+b.aligned+' CSV matches · '+b.eeg_eligible+' EEG eligible · '+b.perception_eligible+' with sensation reports.';
const h=D.half.find(x=>x.block_id===id&&x.eligibility===e),q=D.phases.find(x=>x.block_id===id&&x.eligibility===e);
const amplitudes=[0,1,2].map(t=>D.events.find(a=>a.subject===b.subject&&a.waveform===b.waveform&&a.tier===t)?.amplitude_mA);
table('half-table',['early','late'].map(p=>[p,...[0,1,2].map(t=>h[p+'_tier'+t])]),amplitudes);table('phase-table',phases.map(p=>[p.replaceAll('_',' '),...[0,1,2].map(t=>q[p+'_tier'+t])]),amplitudes);
el('support-message').textContent='Minimal 2 training / 1 test per tier: half-count screen '+(h.supports_2train_1test?'passes':'fails')+'; strictly ordered four-phase screen '+(q.supports_2train_1test?'passes':'fails')+'. These are sample-count checks, not accuracy results.';
const x=i=>85+(i-.5)*870/n,y=t=>185-t*65;let svg='';
phases.forEach((p,k)=>{const z=xs.filter(a=>a.phase===p);if(!z.length)return;const left=x(z[0].block_repetition)-435/n,width=z.length*870/n;svg+='<rect x="'+left+'" y="32" width="'+width+'" height="175" fill="'+(k%2?'#edf3f8':'#f8f5ec')+'"/><text x="'+(left+width/2)+'" y="21" text-anchor="middle" font-size="12">'+p.replaceAll('_',' ')+'</text>';});
for(let t=0;t<3;t++)svg+='<line x1="85" x2="955" y1="'+y(t)+'" y2="'+y(t)+'" stroke="#cbd7df"/><text x="70" y="'+(y(t)+5)+'" text-anchor="end" font-size="14">'+['Low','Middle','High'][t]+'</text>';
if(n>1){const mid=85+Math.floor(n/2)*870/n;svg+='<line x1="'+mid+'" x2="'+mid+'" y1="32" y2="207" stroke="#394b5b" stroke-dasharray="6 5"/>';}
xs.forEach(a=>{const ok=a[e],xx=x(a.block_repetition),yy=y(a.tier),reason=ok?'eligible':(!a.reviewed_aligned?'unmatched marker':(!a.eeg_eligible?'EEG QC exclusion':'all-zero or incomplete sensation report'));svg+='<circle cx="'+xx+'" cy="'+yy+'" r="7" fill="'+(ok?'#126e93':'#cc6a20')+'"><title>Repetition '+a.block_repetition+'; '+a.amplitude_mA+' mA; '+(a.previous_gap_s===null?'previous interval unknown':a.previous_gap_s.toFixed(3)+' s since preceding accepted marker')+'; '+reason+'</title></circle>';svg+='<text x="'+xx+'" y="226" text-anchor="middle" font-size="11">'+a.block_repetition+'</text>';});
svg+='<text x="520" y="247" text-anchor="middle" font-size="13">Original repetition in this waveform run</text>';el('sequence').innerHTML=svg;}
el('subject').addEventListener('change',blocks);el('block').addEventListener('change',draw);el('eligibility').addEventListener('change',draw);blocks();
</script></html>'''
