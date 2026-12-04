"""Standalone RC-010 response report with cohort and participant/waveform views."""
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .measurements import ROI,RATINGS
from .trends import MODELS
from .report import markdown_table
from experiments.response_characterization.e017_eeg_charge_relation.extract import digest


def compact(a):
    a=np.round(np.asarray(a,dtype=float),4)
    result=a.astype(object);result[~np.isfinite(a)]=None
    return result.tolist()


def write_report(measurements,output,docs):
    s=json.loads((output/'summary.json').read_text());m=json.loads((measurements/'measurement_summary.json').read_text())
    cells=pd.read_csv(output/'cells.csv');cohort=pd.read_csv(output/'cohort_voltage.csv')
    waveform=pd.read_csv(output/'waveform_voltage.csv');ratings=pd.read_csv(output/'cohort_ratings.csv')
    waveform_ratings=pd.read_csv(output/'waveform_ratings.csv')
    diag=pd.read_csv(output/'model_diagnostics.csv');base=pd.read_csv(output/'baseline_trends.csv')
    with np.load(output/'trends.npz') as z:arrays={k:z[k] for k in z.files}
    electric=ratings.loc[ratings.model.eq('paired_eeg_report')&ratings.sensation.eq('Electric')].iloc[0]
    cohort_table=pd.DataFrame([
        ['Participants',s['participants']],
        ['Waveform blocks',s['cells']],
        ['Aligned trials',f"{m['trials']:,}"],
        ['Primary electrode × 50-ms time-bin measurements',f'{len(ROI)} electrodes × 9 bins per pre/post period'],
        ['Original trials per waveform block','30; ten at each amplitude'],
    ],columns=['Analysis support','Count / definition'])
    both=s['paired_reports'];eeg_only=s['eeg_trials']-both;report_only=s['all_valid_reports']-both
    neither=m['trials']-both-eeg_only-report_only
    eligibility=pd.DataFrame([
        ['Valid sensation report',f'{both:,}',f'{report_only:,}',f"{s['all_valid_reports']:,}"],
        ['All-zero / incomplete report',f'{eeg_only:,}',f'{neither:,}',f"{m['trials']-s['all_valid_reports']:,}"],
        ['Total',f"{s['eeg_trials']:,}",f"{m['trials']-s['eeg_trials']:,}",f"{m['trials']:,}"],
    ],columns=['Report status','EEG passes QC','EEG fails QC','Total trials'])
    eligibility_note=('The paired EEG/report analysis uses trials in the first row and EEG-passes column. '
        'Valid reports in the EEG-fails column remain available for the report-only sensitivity analysis. '
        'EEG trials with an all-zero report remain available for EEG-only trends.')
    terms=pd.DataFrame([
        ['ROI mean','ROI means region of interest: C4, CP2, CP4, CP6, P2 and P4, weighted equally. Voltage traces average these electrodes separately in each 50-ms bin. The coefficient table averages their separately fitted coefficients; the trial-level scatter also averages across the nine bins.'],
        ['Baseline voltage','The mean voltage in a short reference interval before the analysis window. The exact pre/post baseline intervals are listed under Measurements and linear regression.'],
        ['Baseline covariate','An extra regression input: the trial’s baseline voltage. The regression estimates its relationship with bin voltage, then estimates the repetition trend at fixed baseline and stimulation amplitude. Baseline is not subtracted beforehand in this regression.'],
        ['Repetition trend','The model-estimated voltage or score change from original trial 1 to 30 within a participant–waveform block, while accounting for the other model inputs.'],
        ['Contrast / statistical test','One specified trend or difference between trends tested against zero. Example: the post-stimulation repetition trend at C4 in the 100–150 ms bin.'],
        ['Post-minus-pre trend','The post-stimulation repetition coefficient minus the corresponding pre-stimulation coefficient. This asks whether the changes across repetitions differ between the two periods.'],
        ['Maximum-t adjusted p-value','A p-value corrected for the full stated set of tests using the largest absolute t statistic in each participant sign-flip pattern. This preserves dependence among the measurements. Findings are counted when maximum-t adjusted p < .05.'],
    ],columns=['Term used in this report','Meaning'])
    test_counts=pd.DataFrame([
        ['162 primary EEG tests','6 electrodes × 9 bins of 50 ms × 3 trend types: post, pre and post-minus-pre'],
        ['54 post-minus-pre tests','6 electrodes × 9 bins; these are a subset of the 162 primary tests'],
        ['810 waveform-specific EEG tests','The same 162 tests for each of five waveforms; a separately corrected secondary family'],
    ],columns=['Test count','What is counted'])
    regressions=pd.DataFrame([
        ['Baseline covariate (primary)','Uncorrected mean voltage in one electrode × 50-ms bin',
         'Original repetition; two current-amplitude-tier indicators; baseline voltage',
         'Its coefficient is estimated from the data.'],
        ['Fixed subtraction (sensitivity)','Baseline-subtracted mean voltage in one electrode × 50-ms bin',
         'Original repetition; two current-amplitude-tier indicators',
         'Subtract the baseline first, fixing its contribution at one.'],
        ['History adjusted (sensitivity)','Uncorrected mean voltage in one electrode × 50-ms bin',
         'Primary-regression inputs plus log preceding-stimulation interval and preceding amplitude tier',
         'Estimated baseline coefficient, as in the primary regression. First trials within waveform blocks are omitted.'],
        ['Elapsed time (sensitivity)','Uncorrected mean voltage in one electrode × 50-ms bin',
         'Elapsed time through the block instead of repetition; current-amplitude-tier indicators; baseline voltage',
         'Estimated baseline coefficient. Time is normalized so the reported coefficient remains change across the block.'],
    ],columns=['Linear regression','Output being explained','Predictors / inputs','Baseline treatment / timing'])
    regression_intro=('All four are multiple linear regressions fitted by ordinary least squares, separately within '
        'participant, waveform, electrode and analysis period. Mean bin voltage is the output, not an input. '
        'The history-adjusted regression extends the baseline-covariate regression. The logarithm of the interval '
        'is an input transformation; the regression remains linear in its coefficients.')
    adjustment_note=('Maximum-t adjustment uses the largest absolute test statistic in each of the 1,024 '
        'participant sign-flip patterns as its reference. Flipping a participant’s full vector together preserves '
        'dependence among electrodes, bins and period comparisons. The correction controls familywise error '
        'within each stated test family, under the sign-flipping assumptions described below.')
    references_html=('<p>Methodological basis: <a href="https://pubmed.ncbi.nlm.nih.gov/31403187/">Alday (2019)</a> '
        'for baseline voltage as a regression covariate and fixed subtraction as a special case; '
        '<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/">Winkler et al. (2014)</a> '
        'for participant sign-flipping and maximum-statistic correction. The history and elapsed-time predictors '
        'are the study-specific sensitivity choices in the <a href="../../RC010_RESPONSE_MEASUREMENTS_AND_ANALYSIS.md">fixed analysis specification</a>.</p>')
    references_md=('Methodological basis: [Alday (2019)](https://pubmed.ncbi.nlm.nih.gov/31403187/) '
        'for baseline regression; [Winkler et al. (2014)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/) '
        'for sign-flipping and maximum-statistic correction. History and elapsed-time predictors follow '
        'the [fixed study-specific specification](RC010_RESPONSE_MEASUREMENTS_AND_ANALYSIS.md).')
    results=pd.DataFrame([
        ['Primary EEG: baseline-covariate regression',f"{sum(s['primary']['significant_by_period'].values())} of 162 trend tests significant after correction",f"No corrected evidence for a common linear EEG trend in this regression. Smallest maximum-t adjusted p = {s['primary']['minimum_p_max_t']:.4f}."],
        ['Primary post-minus-pre trend',f"{s['primary']['significant_by_period']['post_minus_pre']} of 54 trend-difference tests significant after correction",'No corrected evidence that the post-stimulation repetition trend differs from its pre-stimulation counterpart.'],
        ['Waveform-specific EEG (secondary)',f"{s['waveform_voltage_significant']} of 810 waveform-specific tests significant after correction",'No corrected EEG finding for an individual waveform at the cohort level.'],
        ['Electric-sensation score (secondary)',f"Estimated decrease of {-electric['mean']:.3f} score points from trial 1 to 30",f"95% marginal CI for the change [{electric.ci_low:.3f}, {electric.ci_high:.3f}]; maximum-t adjusted p = {electric.p_max_t:.5f}."],
        ['Fixed-subtraction regression (sensitivity)','2 of 162 trend tests significant after correction','Both are post-stimulation voltage trends in 100–150 ms: CP6 and P4. These do not survive correction in the primary baseline-covariate regression.'],
    ],columns=['Analysis','What the result means','Evidence / qualification'])
    methods=pd.DataFrame([
        ['EEG','Source units converted to µV; samplewise average reference over 62 scalp electrodes; no added temporal filter or ICA'],
        ['Fixed primary electrodes',', '.join(ROI)],
        ['ROI mean display','Equal weight for C4, CP2, CP4, CP6, P2, P4. Traces retain separate bins; coefficient displays average the six separate fits; trial-level scatter averages electrodes and all nine bins.'],
        ['Post / pre bin means','Nine 50-ms bins: +50 to +500 ms / −500 to −50 ms'],
        ['Baseline covariates','Post: −250 to −50 ms; pre: −750 to −550 ms; separately estimated weight per electrode/bin'],
        ['Within-block adjustment','Amplitude-tier indicators + original repetition + baseline voltage, separately per participant and waveform'],
        ['Effect unit','Estimated voltage change (µV) from original repetition 1 to 30, at fixed amplitude/baseline'],
        ['Cohort weighting','Equal weight for five waveforms within participant, then equal participant weights'],
        ['Primary inference','162 post/pre/post-minus-pre contrasts; exhaustive 1,024 participant-vector sign flips; max-|t| familywise α=.05'],
        ['Uncertainty','10,000 participant-bootstrap draws; reported 95% intervals are marginal, not simultaneous'],
        ['Sensation scores','Eight separate provisional intensity ratings; individual zeros retained; all-eight-zero/incomplete reports excluded'],
        ['Sensation linear regression','Sensation rating ~ amplitude tier + repetition. Fitted separately within participant, waveform and sensation using valid reports. Repetition is scaled from 0 at trial 1 to 1 at trial 30; its coefficient estimates change across the block at fixed amplitude. EEG baseline voltage is not a predictor.'],
    ],columns=['Measurement / method','Definition'])
    rated=ratings.loc[ratings.model.eq('paired_eeg_report'),['sensation','mean','ci_low','ci_high','p_max_t']].copy()
    rated.columns=['Sensation','Change (score points)','95% CI low','95% CI high','Maximum-t adjusted p (8-score family)']
    rated.iloc[:,1:]=rated.iloc[:,1:].round(4)
    sensitivity=[]
    for name,g in cohort.groupby('model',sort=False):
        sensitivity.append({'Linear regression':name.replace('_',' ').capitalize(),'Post':int(((g.period=='post')&(g.p_max_t<.05)).sum()),
            'Pre':int(((g.period=='pre')&(g.p_max_t<.05)).sum()),
            'Post_minus_pre':int(((g.period=='post_minus_pre')&(g.p_max_t<.05)).sum())})
    sensitivity=pd.DataFrame(sensitivity)
    discoveries=cohort.loc[cohort.model.eq('fixed_subtraction')&cohort.p_max_t.lt(.05),
        ['channel','bin_start_ms','mean','ci_low','ci_high','p_max_t']].round(4)
    discoveries=discoveries.rename(columns={'p_max_t':'maximum_t_adjusted_p'})
    roi_diag=diag.loc[diag.channel.isin(ROI)]
    checks=pd.DataFrame([
        ['Example epochs checked',sum(c['example_epochs_checked'] for c in m['checks'])],
        ['Maximum difference from old float32 corrected cache',f"{max(c['cache_reconstruction_max_error_uv'] for c in m['checks']):.5f} µV"],
        ['Original EEG QC decisions','Reproduced for all aligned trials'],
        ['Uncorrected bin-voltage range',f"{m['raw_bin_range_uv'][0]:,.1f} to {m['raw_bin_range_uv'][1]:,.1f} µV"],
        ['ROI regression designs with repetition VIF > 10',f"{s['repetition_vif']['roi_models_over10']} / {len(roi_diag)}"],
        ['Largest ROI repetition VIF',f'{roi_diag.repetition_vif.max():.1f}'],
        ['Repetition / elapsed-time correlation',f"{s['repetition_elapsed_correlation']['minimum']:.4f}–{s['repetition_elapsed_correlation']['maximum']:.4f}"],
        ['Baseline-trend diagnostic (separate 12-contrast family)',f"{s['baseline_diagnostic_significant']} corrected findings"],
    ],columns=['Verification / diagnostic','Result'])
    interpretation=('The primary analysis does not establish a common linear EEG repetition effect beyond amplitude and baseline voltage. '
        'It does not exclude individual changes, nonlinear response changes or effects too small for this cohort. '
        'The Electric-rating decline is a recorded-score association; provisional intensity interpretation and sparse ratings limit its meaning. '
        'EEG findings depend on baseline treatment. Baseline and repetition can covary strongly, reducing precision and changing the estimand: '
        'the primary linear regression estimates repetition change at fixed baseline. Near-identical repetition/elapsed-time ordering prevents separating '
        'repetition from broader time/state change. These results do not identify learning, physiological adaptation or a causal EEG–perception link.')
    inference_note=('Sign flips preserve each participant’s entire contrast vector and all within-participant dependence. '
        'They assume independent participants and a jointly symmetric null distribution of participant effects; trials are not shuffled. '
        'Primary EEG, waveform-specific EEG, sensation and diagnostic families are corrected separately. '
        'Sensitivity families are alternative analyses and do not override the primary result. Marginal bootstrap intervals can exclude zero '
        'while the multiplicity-adjusted test does not reject.')
    prose=lambda value:'<p>'+html.escape(value)+'</p>'
    table=lambda frame:'<div class="scroll">'+frame.to_html(index=False,border=0)+'</div>'
    top='<section><h2>Question and analysis support</h2>'+prose('Within a fixed participant and waveform, do voltage responses or sensation ratings change across repeated stimulation after accounting for amplitude?')+table(cohort_table)+'<h3>EEG and sensation-report eligibility</h3>'+table(eligibility)+prose(eligibility_note)+'</section>'
    top+='<section><h2>Linear regressions and statistical adjustment</h2>'+prose(regression_intro)+table(regressions)+references_html+prose(adjustment_note)+'</section>'
    top+='<section><h2>How to read the results</h2>'+table(terms)+table(test_counts)+prose('Each result count gives the number of statistical tests meeting maximum-t adjusted p < .05, out of the tests performed. Cohort EEG results average waveforms equally within each participant, then give participants equal weight.')+'</section>'
    top+='<section><h2>Main findings</h2>'+table(results)+prose('Signed changes refer to voltage direction. A negative trend alone does not establish attenuation of an evoked component.')+'</section>'
    tail='<section><h2>Measurements and linear regression</h2>'+table(methods)+prose('Uncorrected bin voltages enter the primary linear regression. Baseline-subtracted traces are descriptive displays, rather than its dependent variables.')+prose(inference_note)+'</section>'
    tail+='<section><h2>Baseline, timing and history sensitivity</h2>'+table(sensitivity)+prose('Counts show contrasts with maximum-t adjusted p < .05 within each regression’s 162-test family. The fixed-subtraction findings are:')+table(discoveries)+prose('bin_start_ms denotes the beginning of a 50-ms post-stimulation bin. The history-adjusted regression adds log preceding interval and preceding amplitude, excluding the first marker of each waveform run. Elapsed time replaces repetition; neither comparison establishes a causal mechanism.')+'</section>'
    tail+='<section><h2>Extraction and regression diagnostics</h2>'+table(checks)+prose('Large raw channel offsets motivate float64 accumulation and explicit baseline handling. VIF describes collinearity of repetition with nuisance variables, including baseline; high values indicate imprecise separation. Examples and reconstructed prior features verify measurements, not neural origin.')+'</section>'
    tail+='<section><h2>Interpretation</h2>'+prose(interpretation)+'</section>'
    docs.mkdir(parents=True,exist_ok=True)
    text=f'''# RC-010. Repetition-related EEG and sensation responses

4 December 2026. [Interactive response report](Reports/RC-010-responses/index.html) · [Audit report](Reports/RC-010/index.html) · [Fixed analysis specification](RC010_RESPONSE_MEASUREMENTS_AND_ANALYSIS.md)

## Analysis support

{markdown_table(cohort_table)}

### EEG and sensation-report eligibility

{markdown_table(eligibility)}

{eligibility_note}

## How to read the results

### Linear regressions and statistical adjustment

{regression_intro}

{markdown_table(regressions)}

{references_md}

{adjustment_note}

{markdown_table(terms)}

{markdown_table(test_counts)}

## Main findings

{markdown_table(results)}

## Measurements and linear regression

{markdown_table(methods)}

{inference_note}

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

{markdown_table(rated)}

## Sensitivity

{markdown_table(sensitivity)}

{markdown_table(discoveries)}

## Verification and collinearity

{markdown_table(checks)}

## Interpretation

{interpretation}

## Reproduce and inspect

Run `python -m experiments.response_characterization.e024_temporal_response_stability.responses` from the repository root. `--stage extract`, `fit`, and `report` run individual stages.
Local measurement archive: `{measurements.as_posix()}`. Local model/cohort results: `{output.as_posix()}`.
`cohort_voltage.csv` contains all primary/sensitivity estimates, intervals and maximum-t adjusted p-values; `waveform_voltage.csv` contains the complete secondary family. `trends.npz` retains every participant/waveform/electrode/bin coefficient, descriptive trace and support count. The rating and baseline CSVs are separate. `model_diagnostics.csv` records per-design collinearity and support. Summary files record source/code hashes. No temporal decoder was fitted.

Published methodological references: [Alday (2019)](https://pubmed.ncbi.nlm.nih.gov/31403187/), [Winkler et al. (2014)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/).
'''
    (docs/'RC010_RESPONSE_TRENDS.md').write_text(text,encoding='utf-8')
    rating_limits={}
    for scope in ['all',*sorted(cells.waveform.unique())]:
        if scope=='all':
            individual=np.stack([arrays['rating_slopes'][0,cells.subject.eq(subject)].mean(axis=0)
                                 for subject in sorted(cells.subject.unique())])
            intervals=ratings.loc[ratings.model.eq('paired_eeg_report'),['ci_low','ci_high']].to_numpy()
        else:
            individual=arrays['rating_slopes'][0,cells.waveform.eq(scope)]
            intervals=waveform_ratings.loc[waveform_ratings.waveform.eq(scope),['ci_low','ci_high']].to_numpy()
        values=np.r_[0.,individual.ravel(),intervals.ravel()]
        padding=max(.005,float(np.ptp(values))*.01)
        rating_limits[scope]=[float(np.floor((values.min()-padding)*100)/100),
                              float(np.ceil((values.max()+padding)*100)/100)]
    payload=dict(cells=json.loads(cells.to_json(orient='records')),channels=arrays['channels'].tolist()+['ROI mean'],
        rating_axis_limits=rating_limits,
        roi=list(ROI),ratings=list(RATINGS),models=list(MODELS),slopes=compact(arrays['slopes']),
        curves=compact(arrays['curves']),counts=arrays['curve_counts'].tolist(),
        rating_slopes=compact(arrays['rating_slopes'][0]),baseline_slopes=compact(arrays['baseline_slopes']),
        rating_cohort=json.loads(ratings.to_json(orient='records')),
        rating_waveform=json.loads(waveform_ratings.to_json(orient='records')),
        rms=compact(arrays['binned_rms']),trial=json.loads((output/'trial_summaries.json').read_text()),
        cohort=json.loads(cohort.to_json(orient='records')),waveform=json.loads(waveform.to_json(orient='records')))
    page=HTML.replace('@@TOP@@',top).replace('@@TAIL@@',tail).replace('@@DATA@@',json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/'))
    folder=docs/'Reports/RC-010-responses';folder.mkdir(parents=True,exist_ok=True)
    (folder/'index.html').write_text(page,encoding='utf-8')
    (output/'report_provenance.json').write_text(json.dumps(dict(generator_sha256=digest(Path(__file__)),
        results_sha256=digest(output/'summary.json'),html_sha256=digest(folder/'index.html')),indent=2)+'\n',encoding='utf-8')


HTML=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RC-010 · Repetition-related responses</title>
<style>[hidden]{display:none!important}body{font:16px/1.6 system-ui,sans-serif;color:#172b3a;background:#f2f5f7;margin:0}main{max-width:1200px;margin:auto;padding:28px 20px}header,section{padding:22px;background:white;border:1px solid #dbe3e8;border-radius:8px;margin-bottom:20px}h1{line-height:1.25}h2{font-size:1.3em}h3{font-size:1.1em}p{max-width:105ch}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:16px 0}th,td{text-align:left;border-bottom:1px solid #dce3e7;padding:8px}th{background:#edf3f6}.controls{display:flex;gap:14px;flex-wrap:wrap}label{display:flex;flex-direction:column;font-weight:600}select{font:inherit;padding:6px;max-width:100%}.note{font-size:14px;color:#4b6170}a{color:#08699b}svg{width:100%;height:auto;min-width:640px}.heat td{text-align:center;font-variant-numeric:tabular-nums}.legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.plot-legend{display:flex;gap:12px 22px;flex-wrap:wrap;align-items:center;padding:10px 14px;border:1px solid #dbe3e8;border-radius:6px;background:#f8fafb;font-size:14px;margin:10px 0}.plot-legend .key{display:inline-flex;gap:7px;align-items:center}.swatch{width:10px;height:10px;border-radius:50%;display:inline-block}.gradient{width:180px;height:14px;background:linear-gradient(to right,#2166ac,#f7f7f7,#d66019)}code{background:#edf3f6;padding:2px 4px}details{margin:12px 0}</style>
<main><header><p>RC-010 / E024 · 4 December 2026</p><h1>Repetition-related EEG and sensation responses</h1><p>Within-participant, amplitude-adjusted changes across Task 3 waveform blocks.</p><a href="../RC-010/index.html">Chronology audit</a> · <a href="../../RC010_RESPONSE_MEASUREMENTS_AND_ANALYSIS.md">Analysis specification</a> · <a href="../../RC010_RESPONSE_TRENDS.md">Results and provenance</a></header>
@@TOP@@
<section><h2>Cohort voltage trends</h2><div class="controls"><label>Waveform scope<select id="scope"><option value="all">Equal-weight waveform average</option></select></label><label>Linear regression model<select id="model"></select></label><label>Trend tested<select id="contrast"><option value="post">Post-stimulation</option><option value="pre">Pre-stimulation</option><option value="post_minus_pre">Post minus pre</option></select></label></div>
<p class="note" id="family"></p><div class="scroll" id="heatmap"></div><div class="legend note"><span id="negative"></span><span class="gradient"></span><span id="positive"></span><span>Blue: negative change · orange: positive change · * maximum-t adjusted p &lt; .05</span></div><p class="note">Each cell is the fitted voltage change from original repetition 1 to 30 at one electrode and one fixed 50-ms time bin. All eligible trials contribute to the fitted trend. Orange means a more positive voltage across repetitions; blue means a more negative voltage. Columns are times after/before the trigger, not successive trials. Color shows effect size, while * marks maximum-t adjusted p &lt; .05. Hover for the marginal interval and maximum-t adjusted p-value. Pre/post differences compare the corresponding repetition coefficients. Colors are centered at zero using the displayed range.</p></section>
<section id="individual"><h2>Participant and waveform responses</h2><div class="controls"><label>Participant<select id="subject"></select></label><label>Waveform<select id="wave"></select></label><label>Electrode<select id="channel"></select></label><label>Period<select id="period"><option value="0">Post-stimulation</option><option value="1">Pre-stimulation</option></select></label><label>Amplitude<select id="amplitude"><option value="all">Equal-weight amplitude average</option></select></label></div><p id="support"></p><p id="roi-help" class="note"><strong>ROI mean</strong> is the equal-weight average of C4, CP2, CP4, CP6, P2 and P4. Traces retain each 50-ms bin; the coefficient table averages six separately fitted regressions. The trial-level ROI scatter additionally averages across the nine bins.</p>
<h3>Early, middle and late voltage traces</h3><p id="trace-support" class="note"></p><div class="scroll"><svg id="traces" viewBox="0 0 1000 330" role="img" aria-label="Descriptive binned voltage traces by chronological third"></svg></div><p class="note">Descriptive means use fixed baseline subtraction. Lines show original trials 1–10, 11–20 and 21–30; excluded trials retain their chronological positions. An amplitude average requires support from all three tiers in each third. These traces do not use the primary baseline-covariate adjustment.</p><div id="count-table" class="scroll"></div>
<h3>Amplitude- and baseline-adjusted repetition coefficients</h3><div id="individual-table" class="scroll"></div><p class="note">Individual coefficients are descriptive estimates in µV across the block, not independent significance tests. All 62 electrodes are available for exploration; the primary inference family uses only the six predefined electrodes.</p>
<h3>Trial-level ROI voltage</h3><div id="trial-legend" class="plot-legend" aria-label="Stimulation amplitude legend"></div><div class="scroll"><svg id="trialplot" viewBox="0 0 1000 330" role="img" aria-label="Baseline-subtracted ROI voltage by original repetition"></svg></div><p class="note">Points show the six-electrode mean over all nine bins after fixed baseline subtraction. Color indicates low, middle or high stimulation amplitude. Orange crosses indicate EEG QC exclusions; all points retain original positions.</p>
<h3>Baseline voltage across repetitions</h3><div id="baseline-legend" class="plot-legend" aria-label="Stimulation amplitude legend"></div><div class="scroll"><svg id="baselineplot" viewBox="0 0 1000 330" role="img" aria-label="Uncorrected ROI baseline voltage by repetition"></svg></div><p class="note">The six-electrode baseline mean is shown in µV, including its raw offset. The baseline-covariate regression uses each electrode's own baseline, rather than this ROI average.</p>
</section>
<section id="sensation-section"><h2>Sensation responses</h2>
<p id="rating-regression-note"><strong>Linear regression: sensation rating ~ amplitude tier + repetition.</strong> Fits are separate for each participant, waveform and sensation, using valid reports. Repetition is scaled from 0 at trial 1 to 1 at trial 30, so its coefficient estimates score change across the block at fixed stimulation amplitude. EEG baseline voltage is not an input.</p>
<div class="controls"><label>Participant detail<select id="rating-subject"></select></label><label>Waveform scope<select id="rating-wave"><option value="all">All waveforms (equal weight)</option></select></label><label>Sensation<select id="sensation"></select></label></div>
<h3>Estimated score change: cohort and participants</h3><p class="note">The cohort point summarizes all ten participants. Its horizontal bar is the marginal 95% participant-bootstrap interval for change from trial 1 to 30. Participant points are descriptive coefficients without individual confidence intervals; the selected participant is highlighted.</p>
<div class="plot-legend"><span class="key"><i class="swatch" style="background:#172b3a"></i>Cohort mean and 95% CI</span><span class="key"><i class="swatch" style="background:#236c98"></i>Selected participant</span><span class="key"><i class="swatch" style="background:#9aaab5"></i>Other participants</span></div>
<div class="scroll"><svg id="rating-effects" viewBox="0 0 1000 460" role="img" aria-label="Cohort sensation-score change with 95 percent confidence interval and participant coefficients"></svg></div>
<p class="note" id="rating-axis-note"></p>
<p id="rating-scope-note" class="note"></p><div id="rating-result" class="scroll"></div>
<details><summary>All sensation results for this waveform scope</summary><div id="rating-all-results" class="scroll"></div></details>
<h3>Trial-level ratings for the selected participant</h3><div class="controls"><label id="rating-detail-wave-wrap">Trial-detail waveform<select id="rating-detail-wave"></select></label></div><p id="rating-trial-support" class="note"></p>
<div id="rating-legend" class="plot-legend" aria-label="Stimulation amplitude legend"></div><div class="scroll"><svg id="ratingplot" viewBox="0 0 1000 330" role="img" aria-label="Sensation scores by original repetition in one participant and waveform block"></svg></div><p class="note" id="rating-detail"></p>
</section>
@@TAIL@@<footer class="note">Compact derived measurements and summaries. Continuous EEG remains in local inputs.</footer></main>
<script type="application/json" id="data">@@DATA@@</script><script>
'use strict';const D=JSON.parse(document.getElementById('data').textContent),el=id=>document.getElementById(id),colors=['#236c98','#c47a13','#7654a6'],roi=D.roi.map(c=>D.channels.indexOf(c)),names={baseline_covariate:'Baseline covariate (primary)',fixed_subtraction:'Fixed subtraction (sensitivity)',history_adjusted:'History adjusted (sensitivity)',elapsed_time:'Elapsed time (sensitivity)'};
const waves=[...new Set(D.cells.map(c=>c.waveform))],subjects=[...new Set(D.cells.map(c=>c.subject))];waves.forEach(w=>{el('scope').add(new Option(w,w));el('wave').add(new Option(w,w));el('rating-wave').add(new Option(w,w));el('rating-detail-wave').add(new Option(w,w));});subjects.forEach(s=>{el('subject').add(new Option('Participant '+s,s));el('rating-subject').add(new Option('Participant '+s,s));});D.models.forEach(m=>el('model').add(new Option(names[m],m)));D.channels.forEach((c,i)=>el('channel').add(new Option(c+(D.roi.includes(c)?' (primary)':''),i)));el('channel').value=String(D.channels.length-1);D.ratings.forEach((r,i)=>el('sensation').add(new Option(r,i)));el('sensation').value='1';
const fmt=(x,d=3)=>x===null||!Number.isFinite(x)?'—':Number(x).toFixed(d);const avg=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
function table(id,heads,rows){el(id).innerHTML='<table><thead><tr>'+heads.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
function cohort(){const scope=el('scope').value,period=el('contrast').value;el('model').disabled=scope!=='all';if(scope!=='all')el('model').value='baseline_covariate';const model=el('model').value,rows=(scope==='all'?D.cohort.filter(x=>x.model===model):D.waveform.filter(x=>x.waveform===scope)).filter(x=>x.period===period),range=Math.max(.001,...rows.map(x=>Math.abs(x.mean)));
el('family').textContent=(scope==='all'?(model==='baseline_covariate'?'Primary family of 162 statistical tests.':'Separate sensitivity family of 162 statistical tests.'):'Secondary family of 810 statistical tests across all waveforms.')+' Each participant contributes equally; intervals and maximum-t adjusted p-values use ten participants.';
const heads=['Electrode',...Array.from({length:9},(_,b)=>{const post=50+b*50,pre=-500+b*50;return period==='pre'?pre+' to '+(pre+50)+' ms':period==='post'?post+' to '+(post+50)+' ms':post+'–'+(post+50)+' minus '+pre+'–'+(pre+50)+' ms';})];
el('heatmap').innerHTML='<table class="heat"><thead><tr>'+heads.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+D.roi.map(c=>'<tr><th>'+c+'</th>'+Array.from({length:9},(_,b)=>{const a=rows.find(x=>x.channel===c&&x.bin_start_ms===50+50*b),f=Math.min(1,Math.abs(a.mean)/range),target=a.mean<0?[33,102,172]:[214,96,25],color=target.map(v=>Math.round(247+(v-247)*f));return '<td style="background:rgb('+color+');color:'+(f>.7?'white':'#172b3a')+'" title="Change '+fmt(a.mean)+' µV; marginal 95% CI ['+fmt(a.ci_low)+', '+fmt(a.ci_high)+']; maximum-t adjusted p '+fmt(a.p_max_t,5)+'">'+fmt(a.mean,2)+(a.p_max_t<.05?' *':'')+'</td>';}).join('')+'</tr>').join('')+'</tbody></table>';el('negative').textContent=fmt(-range,2)+' µV';el('positive').textContent='+'+fmt(range,2)+' µV';}
function plot(id,series,xlabel,ylabel){const points=series.flatMap(s=>s.points.filter(p=>p.y!==null&&Number.isFinite(p.y)));if(!points.length){el(id).innerHTML='<text x="50" y="80">No supported observations for this selection.</text>';return;}const xmin=Math.min(...points.map(p=>p.x)),xmax=Math.max(...points.map(p=>p.x)),lo=Math.min(...points.map(p=>p.y)),hi=Math.max(...points.map(p=>p.y)),pad=Math.max(.1,(hi-lo)*.12),ymin=id==='ratingplot'?0:lo-pad,ymax=id==='ratingplot'?Math.max(1,hi+pad):hi+pad,x=v=>90+(v-xmin)/Math.max(1,xmax-xmin)*850,y=v=>265-(v-ymin)/(ymax-ymin)*215;let svg='';
for(let i=0;i<5;i++){const value=ymin+(ymax-ymin)*i/4;svg+='<line x1="90" x2="940" y1="'+y(value)+'" y2="'+y(value)+'" stroke="#dbe3e7"/><text x="80" y="'+(y(value)+4)+'" text-anchor="end" font-size="12">'+fmt(value,1)+'</text>';}
for(let i=0;i<6;i++){const value=xmin+(xmax-xmin)*i/5;svg+='<text x="'+x(value)+'" y="286" text-anchor="middle" font-size="12">'+fmt(value,0)+'</text>';}
series.forEach((s,k)=>{const ps=s.points.filter(p=>p.y!==null&&Number.isFinite(p.y));if(s.line&&ps.length>1)svg+='<polyline points="'+ps.map(p=>x(p.x)+','+y(p.y)).join(' ')+'" fill="none" stroke="'+s.color+'" stroke-width="2.2"/>';ps.forEach(p=>{if(p.excluded)svg+='<path d="M'+(x(p.x)-5)+','+(y(p.y)-5)+'l10,10m-10,0l10,-10" stroke="#cf651a" stroke-width="2"><title>'+p.label+'</title></path>';else svg+='<circle cx="'+x(p.x)+'" cy="'+y(p.y)+'" r="4.5" fill="'+s.color+'"><title>'+p.label+'</title></circle>';});if(id==='traces')svg+='<text x="'+(100+k*260)+'" y="20" font-size="13" fill="'+s.color+'">'+s.name+'</text>';});svg+='<text x="510" y="317" text-anchor="middle" font-size="14">'+xlabel+'</text><text transform="translate(22,160) rotate(-90)" text-anchor="middle" font-size="13">'+ylabel+'</text>';el(id).innerHTML=svg;}
function selected(){return D.cells.findIndex(c=>c.subject===+el('subject').value&&c.waveform===el('wave').value);}
function amplitudeOptions(){const k=selected(),c=D.cells[k],keep=el('amplitude').value;el('amplitude').replaceChildren(new Option('Equal-weight amplitude average','all'));[c.amplitude_low_mA,c.amplitude_mid_mA,c.amplitude_high_mA].forEach((v,i)=>el('amplitude').add(new Option(['Low','Middle','High'][i]+' ('+v+' mA)',String(i))));el('amplitude').value=keep||'all';individual();}
function individual(){const k=selected(),c=D.cells[k],channel=+el('channel').value,period=+el('period').value,a=el('amplitude').value,tiers=a==='all'?[0,1,2]:[+a];el('support').textContent=c.eeg_trials+' EEG-eligible trials; '+c.paired_rating_trials+' paired reports; '+c.valid_reports+' valid reports regardless of EEG QC. Repetition/elapsed-time correlation '+fmt(c.repetition_elapsed_correlation,4)+'.';
const missing=['Early','Middle','Late'].filter((label,t)=>!tiers.every(a=>D.counts[k][t][a]>0));el('trace-support').textContent=missing.length?missing.join(', ')+' not shown: at least one selected amplitude has no eligible trial in that third. See the support table.':'All three thirds have support for the selected amplitude(s).';
const series=['Early (1–10)','Middle (11–20)','Late (21–30)'].map((name,t)=>({name,color:colors[t],line:true,points:Array.from({length:9},(_,b)=>{const vals=tiers.map(a=>D.curves[k][t][a][period][b][channel]),valid=tiers.every(a=>D.counts[k][t][a]>0);return {x:(period===0?75:-475)+50*b,y:valid?avg(vals):null,label:name+', bin '+b+', '+fmt(valid?avg(vals):null)+' µV'};})}));plot('traces',series,'Time relative to trigger (ms)','Mean voltage (µV)');
table('count-table',['Original third','Low amplitude','Middle amplitude','High amplitude'],['Early','Middle','Late'].map((t,i)=>[t,...D.counts[k][i]]));
function coefficient(p,b){const row=D.slopes[0][k][p][b];return channel===D.channels.length-1?avg(roi.map(i=>row[i])):row[channel];}
table('individual-table',['Post bin (ms)','Matched pre bin (ms)','Post change (µV)','Pre change (µV)','Post − pre (µV)'],Array.from({length:9},(_,b)=>[50+50*b+'–'+(100+50*b),(-500+50*b)+'–'+(-450+50*b),fmt(coefficient(0,b)),fmt(coefficient(1,b)),fmt(coefficient(0,b)-coefficient(1,b))]));
const trials=D.trial.filter(t=>t.cell===k),trialSeries=[0,1,2].map(t=>({name:['Low amplitude','Middle amplitude','High amplitude'][t],color:colors[t],line:false,points:trials.filter(x=>x.tier===t).map(x=>({x:x.repetition,y:avg(x.roi_bin_voltages[period])-x.baseline[period],excluded:!x.eeg_eligible,label:'Repetition '+x.repetition+'; '+(x.eeg_eligible?'EEG eligible':'EEG QC exclusion')}))}));plot('trialplot',trialSeries,'Original repetition','ROI voltage (µV)');
const baselineSeries=[0,1,2].map(t=>({name:['Low amplitude','Middle amplitude','High amplitude'][t],color:colors[t],line:false,points:trials.filter(x=>x.tier===t).map(x=>({x:x.repetition,y:x.baseline[period],excluded:!x.eeg_eligible,label:'Repetition '+x.repetition+'; baseline '+fmt(x.baseline[period])+' µV'}))}));plot('baselineplot',baselineSeries,'Original repetition','Baseline voltage (µV)');
amplitudeLegend('trial-legend',c,'EEG QC exclusion');amplitudeLegend('baseline-legend',c,'EEG QC exclusion');}

function amplitudeLegend(id,c,excludedLabel){const currents=[c.amplitude_low_mA,c.amplitude_mid_mA,c.amplitude_high_mA];el(id).innerHTML='<strong>Stimulation amplitude</strong>'+currents.map((v,i)=>'<span class="key"><i class="swatch" style="background:'+colors[i]+'"></i>'+['Low','Middle','High'][i]+' ('+Number(v.toFixed(4))+' mA)</span>').join('')+'<span class="key"><span style="font-size:20px;color:#cf651a">×</span>'+excludedLabel+'</span>';}
function ratingEffects(cohort,participantEffects,selectedSubject){const [xmin,xmax]=D.rating_axis_limits[el('rating-wave').value],x=v=>230+(v-xmin)/(xmax-xmin)*710;el('rating-effects').setAttribute('data-xmin',xmin);el('rating-effects').setAttribute('data-xmax',xmax);el('rating-axis-note').textContent='Shared x-axis for this waveform scope: '+xmin+' to '+xmax+' score points. Limits stay fixed across all eight sensations and participants, with a small margin around their estimates and cohort intervals; selecting another waveform scope uses its own shared range.';let svg='';
for(let i=0;i<5;i++){const v=xmin+(xmax-xmin)*i/4;svg+='<line x1="'+x(v)+'" x2="'+x(v)+'" y1="35" y2="385" stroke="#e2e8ec"/><text x="'+x(v)+'" y="409" text-anchor="middle" font-size="12">'+fmt(v,2)+'</text>';}
svg+='<line x1="'+x(0)+'" x2="'+x(0)+'" y1="35" y2="385" stroke="#708391" stroke-dasharray="5 4"/><text x="215" y="66" text-anchor="end" font-size="13" font-weight="600">Cohort (paired data)</text>';
svg+='<line id="rating-cohort-ci" x1="'+x(cohort.ci_low)+'" x2="'+x(cohort.ci_high)+'" y1="61" y2="61" stroke="#172b3a" stroke-width="3"/>';[cohort.ci_low,cohort.ci_high].forEach(v=>svg+='<line x1="'+x(v)+'" x2="'+x(v)+'" y1="53" y2="69" stroke="#172b3a" stroke-width="2"/>');svg+='<circle id="rating-cohort-point" data-estimate="'+cohort.mean+'" cx="'+x(cohort.mean)+'" cy="61" r="7" fill="#172b3a"><title>Cohort change '+fmt(cohort.mean)+'; marginal 95% CI ['+fmt(cohort.ci_low)+', '+fmt(cohort.ci_high)+']; maximum-t adjusted p '+fmt(cohort.p_max_t,5)+'</title></circle><line x1="230" x2="940" y1="84" y2="84" stroke="#c6d3dc"/>';
participantEffects.forEach((p,i)=>{const y=106+28*i,selected=p.subject===selectedSubject;svg+='<text x="215" y="'+(y+5)+'" text-anchor="end" font-size="13"'+(selected?' font-weight="600"':'')+'>Participant '+p.subject+(selected?' (selected)':'')+'</text><circle data-subject="'+p.subject+'" data-estimate="'+p.value+'" cx="'+x(p.value)+'" cy="'+y+'" r="'+(selected?7:5)+'" fill="'+(selected?'#236c98':'#9aaab5')+'"><title>Participant '+p.subject+': '+fmt(p.value)+' score points; descriptive estimate, no individual interval</title></circle>';});
svg+='<text x="580" y="445" text-anchor="middle" font-size="14">Estimated score change from repetition 1 to 30 (points)</text>';el('rating-effects').innerHTML=svg;}
function ratingView(){const subject=+el('rating-subject').value,scope=el('rating-wave').value,rating=+el('sensation').value,sensation=D.ratings[rating],source=scope==='all'?D.rating_cohort.filter(r=>r.model==='paired_eeg_report'):D.rating_waveform.filter(r=>r.waveform===scope),summary=source.find(r=>r.sensation===sensation);
const participantEffects=subjects.map(subject=>{const indices=D.cells.map((c,i)=>({c,i})).filter(a=>a.c.subject===subject&&(scope==='all'||a.c.waveform===scope));return {subject,value:avg(indices.map(a=>D.rating_slopes[a.i][rating]))};});ratingEffects(summary,participantEffects,subject);
el('rating-scope-note').textContent=(scope==='all'?'Cohort and participant coefficients average the five waveforms equally. Maximum-t adjustment covers the eight sensation outcomes.':'Coefficients describe '+scope+' only. Maximum-t adjustment covers the secondary family of 40 waveform × sensation tests.')+' The cohort mean and its interval always use all ten participants; selecting a participant highlights a descriptive point and changes the trial details.';
const resultRows=[['Paired EEG + report',fmt(summary.mean),'['+fmt(summary.ci_low)+', '+fmt(summary.ci_high)+']',fmt(summary.p_max_t,5)]];if(scope==='all'){const extra=D.rating_cohort.find(r=>r.model==='all_valid_reports'&&r.sensation===sensation);resultRows.push(['All-valid-report sensitivity',fmt(extra.mean),'['+fmt(extra.ci_low)+', '+fmt(extra.ci_high)+']',fmt(extra.p_max_t,5)]);}table('rating-result',['Analysis: '+sensation,'Change (score points)','Marginal 95% CI','Maximum-t adjusted p'],resultRows);
table('rating-all-results',['Sensation','Change (score points)','Marginal 95% CI','Maximum-t adjusted p'],D.ratings.map(name=>{const r=source.find(a=>a.sensation===name);return [name,fmt(r.mean),'['+fmt(r.ci_low)+', '+fmt(r.ci_high)+']',fmt(r.p_max_t,5)];}));
el('rating-detail-wave-wrap').hidden=scope!=='all';if(scope!=='all')el('rating-detail-wave').value=scope;const detailWave=el('rating-detail-wave').value,k=D.cells.findIndex(c=>c.subject===subject&&c.waveform===detailWave),c=D.cells[k],trials=D.trial.filter(t=>t.cell===k);
el('rating-trial-support').textContent='Participant '+subject+' · '+detailWave+' · '+c.paired_rating_trials+' paired EEG/report trials · '+c.valid_reports+' valid reports in total. Trial positions are within this waveform block.';
const series=[0,1,2].map(t=>({name:['Low amplitude','Middle amplitude','High amplitude'][t],color:colors[t],line:false,points:trials.filter(a=>a.tier===t&&a.report_valid).map(a=>({x:a.repetition,y:a.ratings[rating],excluded:!a.eeg_eligible,label:'Repetition '+a.repetition+'; '+sensation+' score '+a.ratings[rating]+(a.eeg_eligible?'':' (outside paired EEG set)')}))}));plot('ratingplot',series,'Original repetition in '+detailWave+' block','Recorded '+sensation+' score');amplitudeLegend('rating-legend',c,'Report outside paired EEG set');el('rating-detail').textContent='Individual zeros are retained; all-eight-zero reports are omitted. Crosses mark valid reports excluded from the paired analysis by EEG QC. This block’s amplitude-adjusted '+sensation+' coefficient is '+fmt(D.rating_slopes[k][rating])+' points across the block (descriptive, no individual interval). The cohort interval above describes a change coefficient, not uncertainty around every trial score.';}

['scope','model','contrast'].forEach(id=>el(id).addEventListener('change',cohort));['subject','wave'].forEach(id=>el(id).addEventListener('change',amplitudeOptions));['channel','period','amplitude'].forEach(id=>el(id).addEventListener('change',individual));['rating-subject','rating-wave','sensation','rating-detail-wave'].forEach(id=>el(id).addEventListener('change',ratingView));cohort();amplitudeOptions();ratingView();
</script></html>'''
