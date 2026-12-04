"""Fixed within-block associations, with participant-level uncertainty and sign-flip max-t."""
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .measurements import ROI, RATINGS, PERIODS, STARTS
from experiments.response_characterization.e017_eeg_charge_relation.extract import digest

MODELS=('baseline_covariate','fixed_subtraction','history_adjusted','elapsed_time')
SEED=20261204


def regress(y,tier,repetition,baseline=None,history=None):
    """Joint outcomes share a design. Return full-block trend, baseline weight and diagnostics."""
    y=np.asarray(y,dtype=float)
    if y.ndim==1:y=y[:,None]
    columns=[np.ones(len(y)),np.asarray(tier)==1,np.asarray(tier)==2,np.asarray(repetition)]
    if baseline is not None:columns.append(np.asarray(baseline))
    if history is not None:columns.extend(np.asarray(history).T)
    x=np.column_stack(columns).astype(float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite model inputs')
    if set(np.unique(tier))!={0,1,2}:raise ValueError('All three amplitude tiers required')
    means=x.mean(axis=0);scales=x.std(axis=0);means[0]=0;scales[0]=1
    keep=scales>1e-10
    if not keep[:4].all():raise ValueError('Unidentifiable amplitude/repetition design')
    z=(x[:,keep]-means[keep])/scales[keep]
    if len(y)<z.shape[1]+3 or np.linalg.matrix_rank(z)!=z.shape[1]:
        raise ValueError('Unsupported/rank-deficient trend model')
    b=np.linalg.lstsq(z,y,rcond=None)[0]
    coef=np.zeros((x.shape[1],y.shape[1]));coef[keep]=b/scales[keep,None]
    coef[0]-=means@coef
    nuisance=np.delete(z,np.flatnonzero(np.flatnonzero(keep)==3),axis=1)
    r=np.asarray(repetition);res=r-nuisance@np.linalg.lstsq(nuisance,r,rcond=None)[0]
    vif=float(np.sum((r-r.mean())**2)/max(np.sum(res**2),1e-30))
    predicted=x@coef
    return dict(trend=coef[3],baseline_weight=coef[4] if baseline is not None else np.zeros(y.shape[1]),
        fitted=predicted,df=int(len(y)-z.shape[1]),vif=vif,condition=float(np.linalg.cond(z)))


def cohort_inference(values,seed=SEED,bootstrap=10000):
    """One whole-feature-vector sign per participant; exhaustive symmetric-error null."""
    x=np.asarray(values,dtype=float)
    if x.ndim!=2 or not np.isfinite(x).all() or len(x)<3:raise ValueError('Need finite participant × contrast values')
    n=len(x);mean=x.mean(axis=0);squares=np.sum(x*x,axis=0)
    signs=np.asarray(list(itertools.product((-1.,1.),repeat=n)))
    null_means=signs@x/n
    variance=np.maximum((squares[None,:]-n*null_means**2)/(n-1),0)
    se=np.sqrt(variance/n)
    # A genuinely constant nonzero contrast has infinite t; an all-zero contrast has t=0.
    null_t=np.divide(null_means,se,out=np.zeros_like(null_means),where=se>1e-14)
    zero=(se<=1e-14)&(np.abs(null_means)>1e-14);null_t[zero]=np.sign(null_means[zero])*np.inf
    actual=np.abs(null_t[-1]);maximum=np.max(np.abs(null_t),axis=1)
    p_raw=(np.abs(null_t)>=actual[None,:]-1e-12).mean(axis=0)
    p_max=(maximum[:,None]>=actual[None,:]-1e-12).mean(axis=0)
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(n,np.full(n,1/n),size=bootstrap)/n
    samples=weights@x
    lo,hi=np.quantile(samples,[.025,.975],axis=0)
    return dict(mean=mean,ci_low=lo,ci_high=hi,p_uncorrected=p_raw,p_max_t=p_max,
                t=np.sign(mean)*actual,participants=n,sign_patterns=len(signs))


def infer_table(values,identities,family):
    stat=cohort_inference(values)
    frame=pd.DataFrame(identities)
    for name in ('mean','ci_low','ci_high','p_uncorrected','p_max_t','t'):frame[name]=stat[name]
    frame['family']=family;frame['participants']=stat['participants']
    return frame


def run(measurements,output):
    output.mkdir(parents=True,exist_ok=True)
    meta=json.loads((measurements/'measurement_summary.json').read_text())
    for name,h in meta['outputs_sha256'].items():
        if digest(measurements/name)!=h:raise ValueError('Measurements changed')
    events=pd.read_csv(measurements/'trials.csv')
    with np.load(measurements/'measurements.npz') as z:
        x=z['bins'];base=z['baselines'];channels=z['channels'].tolist()
        np.testing.assert_array_equal(z['csv_rows'],events.csv_row)
    picks=[channels.index(c) for c in ROI]
    grouped=list(events.groupby(['subject','waveform'],sort=True));ncell=len(grouped)
    slopes=np.full((len(MODELS),ncell,2,9,len(channels)),np.nan)
    baseline_slopes=np.full((ncell,2,len(channels)),np.nan)
    ratings=np.full((2,ncell,8),np.nan)
    baselines_weights=np.full((ncell,2,9,len(channels)),np.nan)
    diagnostics=[];cells=[];curves=np.full((ncell,3,3,2,9,len(channels)+1),np.nan)
    curve_counts=np.zeros((ncell,3,3),dtype=int);rms=np.full((ncell,3,3,2),np.nan)
    trial_summaries=[]
    for k,((subject,waveform),cell) in enumerate(grouped):
        all_idx=cell.index.to_numpy();idx=cell.index[cell.eeg_eligible].to_numpy()
        block=events.loc[idx];tier=block.tier.to_numpy(int);r=(block.block_repetition.to_numpy()-1)/29
        duration=float(cell.block_elapsed_s.max())
        history_mask=(block.block_repetition.gt(1)&block.previous_gap_s.gt(0)&block.previous_waveform.eq(waveform)).to_numpy()
        cells.append(dict(subject=int(subject),waveform=waveform,eeg_trials=len(idx),
            paired_rating_trials=int(cell.perception_eligible.sum()),valid_reports=int(cell.response_valid.sum()),
            amplitude_low_mA=float(cell.loc[cell.tier.eq(0),'amplitude_mA'].iloc[0]),
            amplitude_mid_mA=float(cell.loc[cell.tier.eq(1),'amplitude_mA'].iloc[0]),
            amplitude_high_mA=float(cell.loc[cell.tier.eq(2),'amplitude_mA'].iloc[0]),
            repetition_elapsed_correlation=float(np.corrcoef(cell.block_repetition,cell.block_elapsed_s)[0,1])))
        for period in range(2):
            for channel in range(len(channels)):
                y=x[idx,period,:,channel];b=base[idx,period,channel]
                main=regress(y,tier,r,b)
                slopes[0,k,period,:,channel]=main['trend']
                baselines_weights[k,period,:,channel]=main['baseline_weight']
                slopes[1,k,period,:,channel]=regress(y-b[:,None],tier,r)['trend']
                hm=history_mask
                history=np.column_stack([np.log(block.previous_gap_s.to_numpy()[hm]),
                                         block.previous_tier.to_numpy()[hm]])
                history_fit=regress(y[hm],tier[hm],r[hm],b[hm],history)
                slopes[2,k,period,:,channel]=history_fit['trend']
                elapsed=block.block_elapsed_s.to_numpy()/duration
                slopes[3,k,period,:,channel]=regress(y,tier,elapsed,b)['trend']
                baseline_slopes[k,period,channel]=regress(b,tier,r)['trend'][0]
                diagnostics.append(dict(subject=int(subject),waveform=waveform,period=PERIODS[period],
                    channel=channels[channel],n=len(idx),df=main['df'],repetition_vif=main['vif'],
                    standardized_condition=main['condition'],baseline_weight_mean=float(main['baseline_weight'].mean()),
                    repetition_baseline_correlation=float(np.corrcoef(r,b)[0,1]),
                    history_n=int(hm.sum()),history_df=history_fit['df']))
        for j,mask in enumerate((cell.perception_eligible,cell.response_valid)):
            valid=cell.loc[mask];y=valid[list(RATINGS)].to_numpy()
            ratings[j,k]=regress(y,valid.tier.to_numpy(int),(valid.block_repetition.to_numpy()-1)/29)['trend']
        corrected=x[idx]-base[idx,:,None,:]
        for third,label in enumerate(('early','middle','late')):
            for amplitude in range(3):
                choose=(block.third.eq(label)&block.tier.eq(amplitude)).to_numpy()
                curve_counts[k,third,amplitude]=int(choose.sum())
                if choose.any():
                    avg=corrected[choose].mean(axis=0)
                    curves[k,third,amplitude,:,:,:-1]=avg
                    curves[k,third,amplitude,:,:,-1]=avg[:,:,picks].mean(axis=-1)
                    rms[k,third,amplitude]=np.sqrt(np.mean(corrected[choose][:,:,:,picks]**2,axis=(2,3))).mean(axis=0)
        # Compact trial summaries retain chronology for descriptive scatter plots, not decoder inputs.
        for i in all_idx:
            row=events.loc[i]
            trial_summaries.append(dict(cell=k,repetition=int(row.block_repetition),tier=int(row.tier),
                eeg_eligible=bool(row.eeg_eligible),report_valid=bool(row.response_valid),
                ratings=[float(row[c]) if row.response_valid else None for c in RATINGS],
                baseline=base[i][:,picks].mean(axis=-1).tolist(),
                roi_bin_voltages=x[i][:, :, picks].mean(axis=-1).tolist()))
    if not np.isfinite(slopes).all() or not np.isfinite(ratings).all():
        raise ValueError('Some fixed fits unsupported; report explicitly before continuing')
    cells=pd.DataFrame(cells)
    subjects=sorted(cells.subject.unique());waves=sorted(cells.waveform.unique())
    def stack_cells(a):
        return np.stack([a[cells.subject.eq(s)].mean(axis=0) for s in subjects])
    def contrasts(a):
        return np.stack([a[:,0],a[:,1],a[:,0]-a[:,1]],axis=1)
    identities=[dict(period=p,bin_start_ms=int(round(1000*STARTS[0]+50*b)),
        pre_bin_start_ms=int(round(1000*STARTS[1]+50*b)),channel=c)
        for p in ('post','pre','post_minus_pre') for b in range(9) for c in ROI]
    tables=[]
    for model,values in zip(MODELS,slopes):
        primary=contrasts(stack_cells(values[:,:,:,picks])).reshape(len(subjects),-1)
        frame=infer_table(primary,identities,'primary_162' if model=='baseline_covariate' else 'sensitivity_162')
        frame['model']=model;tables.append(frame)
    cohort=pd.concat(tables,ignore_index=True)
    wave_values=np.stack([slopes[0,cells.waveform.eq(w)][:,:,:,picks] for w in waves],axis=1)
    # Each waveform selection is subject-sorted; paired participant signs cover every waveform jointly.
    wave_contrasts=np.stack([wave_values[:,:,0],wave_values[:,:,1],wave_values[:,:,0]-wave_values[:,:,1]],axis=2)
    wave_ids=[dict(waveform=w,**identity) for w in waves for identity in identities]
    wave_cohort=infer_table(wave_contrasts.reshape(len(subjects),-1),wave_ids,'secondary_waveform_810')
    rating_tables=[]
    for j,name in enumerate(('paired_eeg_report','all_valid_reports')):
        frame=infer_table(stack_cells(ratings[j]),[dict(sensation=c) for c in RATINGS],
                          'secondary_ratings_8' if j==0 else 'rating_sensitivity_8')
        frame['model']=name;rating_tables.append(frame)
    rating_cohort=pd.concat(rating_tables,ignore_index=True)
    rating_wave=np.stack([ratings[0,cells.waveform.eq(w)] for w in waves],axis=1)
    rating_wave_cohort=infer_table(rating_wave.reshape(len(subjects),-1),
        [dict(waveform=w,sensation=c) for w in waves for c in RATINGS],'secondary_rating_waveform_40')
    baseline_values=stack_cells(baseline_slopes[:,:,picks])
    baseline_inference=infer_table(baseline_values.reshape(len(subjects),-1),
        [dict(period=p,channel=c) for p in PERIODS for c in ROI],'diagnostic_baseline_12')
    np.savez_compressed(output/'trends.npz',slopes=slopes,baseline_slopes=baseline_slopes,
        baseline_weights=baselines_weights,rating_slopes=ratings,channels=np.array(channels),
        roi=np.array(ROI),curves=curves,curve_counts=curve_counts,binned_rms=rms,
        models=np.array(MODELS),subjects=np.array(subjects),waveforms=np.array(waves))
    for name,frame in dict(cells=cells,model_diagnostics=pd.DataFrame(diagnostics),
        cohort_voltage=cohort,waveform_voltage=wave_cohort,cohort_ratings=rating_cohort,
        waveform_ratings=rating_wave_cohort,baseline_trends=baseline_inference).items():
        frame.to_csv(output/f'{name}.csv',index=False)
    (output/'trial_summaries.json').write_text(json.dumps(trial_summaries,allow_nan=False)+'\n',encoding='utf-8')
    main=cohort.loc[cohort.model.eq('baseline_covariate')]
    diag=pd.DataFrame(diagnostics)
    summary=dict(experiment='RC-010',scope='Steps 2–3: voltage measurements and repetition-related associations',
        date='2026-12-04',participants=len(subjects),cells=len(cells),eeg_trials=int(events.eeg_eligible.sum()),
        paired_reports=int(events.perception_eligible.sum()),all_valid_reports=int(events.response_valid.sum()),
        primary=dict(contrasts=len(main),sign_patterns=2**len(subjects),
            significant_by_period={p:int((g.p_max_t<.05).sum()) for p,g in main.groupby('period')},
            minimum_p_max_t=float(main.p_max_t.min())),
        sensitivity_significant={model:{p:int((g.p_max_t<.05).sum()) for p,g in cohort.loc[cohort.model.eq(model)].groupby('period')} for model in MODELS},
        waveform_voltage_significant=int((wave_cohort.p_max_t<.05).sum()),
        rating_significant={model:int((g.p_max_t<.05).sum()) for model,g in rating_cohort.groupby('model')},
        waveform_rating_significant=int((rating_wave_cohort.p_max_t<.05).sum()),
        baseline_diagnostic_significant=int((baseline_inference.p_max_t<.05).sum()),
        repetition_vif=dict(median=float(diag.repetition_vif.median()),maximum=float(diag.repetition_vif.max()),
            roi_models_over10=int((diag.channel.isin(ROI)&diag.repetition_vif.gt(10)).sum())),
        repetition_elapsed_correlation=dict(minimum=float(cells.repetition_elapsed_correlation.min()),
            median=float(cells.repetition_elapsed_correlation.median()),maximum=float(cells.repetition_elapsed_correlation.max())),
        bootstrap=dict(draws=10000,seed=SEED,unit='participant',interval='marginal percentile 95%; not simultaneous'),
        inference='Two-sided exhaustive participant-vector sign flips; max-|t| within each named family; independent, jointly symmetric participant effects assumed under the null. No trial shuffling.',
        effects='Linear model coefficients over original trial positions 1–30; voltage in µV, ratings in recorded score points. Associations, not decoding accuracy or causal adaptation.',
        sources=dict(measurement_summary_sha256=digest(measurements/'measurement_summary.json'),
            measurement_archive_sha256=digest(measurements/'measurements.npz'),
            specification_sha256=digest(Path('Docs/RC010_RESPONSE_MEASUREMENTS_AND_ANALYSIS.md')),
            analysis_code_sha256=digest(Path(__file__))))
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    return summary
