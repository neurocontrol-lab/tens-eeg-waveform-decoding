"""RC-010 signed bin voltages and independent baseline means, from reviewed raw epochs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyxdf
from experiments.response_characterization.e017_eeg_charge_relation.extract import CSV, digest, read_trials

ROI = ('C4','CP2','CP4','CP6','P2','P4')
RATINGS = ('Pulse','Electric','Needle','Touch','Tingling','Vibration','Beat','Contraction')
PERIODS = ('post','pre')
STARTS = np.array([.05,-.50])
BASELINES = ((-.25,-.05),(-.75,-.55))


def summarize_epochs(epochs, fs=1000.):
    """Epochs start at −750 ms. Return uncorrected means, baselines, and original QC PTP."""
    def segment(lo,hi):
        return epochs[:,round((lo+.75)*fs):round((hi+.75)*fs)]
    bins = np.stack([np.stack([segment(lo+k*.05,lo+(k+1)*.05).mean(axis=1,dtype=np.float64)
        for k in range(9)],axis=1) for lo in STARTS],axis=1)
    baselines = np.stack([segment(lo,hi).mean(axis=1,dtype=np.float64) for lo,hi in BASELINES],axis=1)
    ptp = np.maximum(np.ptp(segment(-.75,-.05),axis=1).max(axis=1),
                     np.ptp(segment(.05,.5),axis=1).max(axis=1))
    return bins,baselines,ptp


def read_recording(path, events, source):
    if digest(path)!=source['sha256']:
        raise ValueError('Raw XDF differs from reviewed input')
    fs=float(source['sampling_hz']); width=round(1.25*fs)
    starts=events['sample'].to_numpy(int)-round(.75*fs);ends=starts+width
    stamps=np.full((len(events),width),np.nan);triggers=np.full(len(events),np.nan)
    epochs=None;names=None;selection=None;offset=0
    def collect(values,timestamps,stream,_stream_id):
        nonlocal epochs,names,selection,offset
        if selection is None:
            desc=stream['info']['desc'][0]['channels'][0]['channel']
            labels=[x['label'][0] for x in desc]
            picks=[i for i,x in enumerate(desc) if x.get('type')==['EEG'] and labels[i] not in ('CREF','M1','M2')]
            names=[labels[i] for i in picks]
            scale={'uvolt':1.,'uv':1.,'microvolt':1.,'volt':1e6,'v':1e6}
            units=[desc[i]['unit'][0].lower().replace('µ','u').replace('μ','u') for i in picks]
            selection=(picks,np.array([scale[u] for u in units]),labels.index('TRIGGERS'))
            epochs=np.full((len(events),width,len(picks)),np.nan,dtype=np.float32)
        picks,factors,trigger=selection;end=offset+len(values)
        for row in range(np.searchsorted(ends,offset,side='right'),np.searchsorted(starts,end,side='left')):
            a,b=max(starts[row],offset),min(ends[row],end)
            uv=values[a-offset:b-offset,:][:,picks]*factors
            epochs[row,a-starts[row]:b-starts[row]]=uv-uv.mean(axis=1,keepdims=True)
            stamps[row,a-starts[row]:b-starts[row]]=timestamps[a-offset:b-offset]
            onset=starts[row]+round(.75*fs)
            if a<=onset<b:triggers[row]=values[onset-offset,trigger]
        offset=end
        return values[:0,:0].copy(),timestamps[:0].copy(),stream
    pyxdf.load_xdf(str(path),select_streams=[{'name':'SAGA','type':'EEG'}],on_chunk=collect,
                  synchronize_clocks=False,dejitter_timestamps=False)
    if offset!=source['samples'] or names is None or len(names)!=62:
        raise ValueError('Unexpected stream length or montage')
    np.testing.assert_array_equal(triggers,events.raw_trigger)
    np.testing.assert_allclose(stamps[:,round(.75*fs)],events.timestamp_s,rtol=0,atol=1e-6)
    if not np.isfinite(epochs).all() or not np.isfinite(stamps).all():
        raise ValueError('Incomplete/nonfinite reviewed epoch')
    if (np.abs(np.diff(stamps)-1/fs)>.1/fs).any():
        raise ValueError('Timestamp discontinuity in reviewed epoch')
    bins,baselines,ptp=summarize_epochs(epochs,fs)
    selected=np.unique([0,len(events)//2,len(events)-1])
    return dict(bins=bins,baselines=baselines,ptp=ptp,channels=np.array(names),
                examples=epochs[selected][:,:,[names.index(c) for c in ROI]],
                example_rows=events.csv_row.to_numpy(int)[selected],sfreq=np.array(fs),
                csv_rows=events.csv_row.to_numpy(int))


def extract(audit, montage, output):
    output.mkdir(parents=True,exist_ok=True)
    source_path=Path('output/e017_task3_charge_reviewed_20261113/extraction/extraction_audit.json')
    source=json.loads(source_path.read_text());audit_summary=json.loads((audit/'summary.json').read_text())
    if digest(CSV)!=audit_summary['sources']['master_csv_sha256'] or digest(source_path)!=audit_summary['sources']['extraction_audit_sha256']:
        raise ValueError('Audit/source provenance changed')
    manifest=pd.read_csv(audit/'stimulus_manifest.csv')
    events=manifest.loc[manifest.reviewed_aligned].copy().sort_values(['subject','recording','sample']).reset_index(drop=True)
    events['csv_row']=events.csv_row.astype(int)
    ratings=read_trials(CSV)[['csv_row',*RATINGS]]
    events=events.merge(ratings,on='csv_row',how='left',validate='one_to_one')
    old_path=montage/'extraction/montage_features.npz'
    if digest(old_path)!=audit_summary['sources']['montage_archive_sha256']:
        raise ValueError('Reviewed voltage cache changed')
    with np.load(old_path) as z:
        old=z['features'];old_names=z['channels'];old_rows=z['csv_rows']
        if not bool(z['subtract_trial_baseline']):raise ValueError('Expected corrected reviewed cache')
    old_lookup={int(row):i for i,row in enumerate(old_rows)}
    parts=[];checks=[];records=[]
    cache=output/'recordings';cache.mkdir(exist_ok=True)
    for recording,cell in events.groupby('recording',sort=False):
        src=next(r for r in source['recordings'] if Path(r['recording']).name==recording)
        target=cache/(Path(recording).stem+'.npz');meta_path=target.with_suffix('.json')
        signature=dict(raw_sha256=src['sha256'],extractor_sha256=digest(Path(__file__)),
                       csv_rows=cell.csv_row.tolist(),audit_manifest_sha256=digest(audit/'stimulus_manifest.csv'))
        print(f'Measurements: {recording} ({len(cell)} trials)',flush=True)
        if target.exists():
            meta=json.loads(meta_path.read_text())
            if meta['signature']!=signature or meta['archive_sha256']!=digest(target):
                raise ValueError('Measurement cache differs; use a fresh output directory')
            with np.load(target) as z:part={k:z[k] for k in z.files}
        else:
            part=read_recording(Path(src['recording']),cell,src)
            np.savez_compressed(target,**part)
            meta=dict(signature=signature,archive_sha256=digest(target))
            meta_path.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
        np.testing.assert_array_equal(part['csv_rows'],cell.csv_row)
        np.testing.assert_array_equal(part['channels'],old_names)
        corrected=part['bins']-part['baselines'][:,:,None,:]
        prior=old[[old_lookup[int(row)] for row in cell.csv_row]]
        error=float(np.max(np.abs(corrected-prior)))
        # The reviewed cache accumulated float32 means before subtracting large DC offsets.
        # New means accumulate in float64; compare against a scale-aware float32 roundoff bound.
        old_tolerance=max(.001,20*np.finfo(np.float32).eps*max(np.abs(part['bins']).max(),np.abs(part['baselines']).max()))
        np.testing.assert_allclose(corrected,prior,rtol=0,atol=old_tolerance)
        np.testing.assert_allclose(part['ptp'],cell.montage_ptp_uv,rtol=1e-6,atol=.001)
        if not np.array_equal(part['ptp']<=500,cell.montage_qc_pass):
            raise ValueError('QC mask does not reproduce')
        example_bins,example_baselines,_=summarize_epochs(part['examples'],float(part['sfreq']))
        indices=[cell.csv_row.tolist().index(int(r)) for r in part['example_rows']]
        picks=[list(old_names).index(c) for c in ROI]
        np.testing.assert_allclose(example_bins,part['bins'][indices][:,:,:,picks],rtol=0,atol=.001)
        np.testing.assert_allclose(example_baselines,part['baselines'][indices][:,:,picks],rtol=0,atol=.001)
        checks.append(dict(recording=recording,trials=len(cell),cache_reconstruction_max_error_uv=error,
                           old_float32_comparison_tolerance_uv=float(old_tolerance),
                           example_epochs_checked=len(indices),qc_reproduced=True))
        records.append(dict(recording=recording,**meta));parts.append(part)
    bins=np.concatenate([p['bins'] for p in parts]);baseline=np.concatenate([p['baselines'] for p in parts])
    # Groupby sort=False follows events' contiguous recording groups; confirm row identities explicitly.
    np.testing.assert_array_equal(np.concatenate([p['csv_rows'] for p in parts]),events.csv_row)
    np.savez_compressed(output/'measurements.npz',bins=bins,baselines=baseline,
                        csv_rows=events.csv_row.to_numpy(),channels=old_names)
    events.to_csv(output/'trials.csv',index=False);pd.DataFrame(checks).to_csv(output/'extraction_checks.csv',index=False)
    eligible=events.eeg_eligible.to_numpy()
    summary=dict(trials=len(events),eeg_eligible=int(eligible.sum()),perception_eligible=int(events.perception_eligible.sum()),
        valid_reports=int(events.response_valid.sum()),channels=old_names.tolist(),roi=list(ROI),
        shape=list(bins.shape),baseline_windows_s=BASELINES,period_order=PERIODS,
        bin_width_s=.05,period_starts_s=STARTS.tolist(),
        raw_bin_range_uv=[float(bins[eligible].min()),float(bins[eligible].max())],
        baseline_range_uv=[float(baseline[eligible].min()),float(baseline[eligible].max())],
        checks=checks,records=records,
        sources=dict(audit_manifest_sha256=digest(audit/'stimulus_manifest.csv'),
            reviewed_cache_sha256=digest(old_path),specification_sha256=digest(Path('Docs/RC010_RESPONSE_MEASUREMENTS_AND_ANALYSIS.md'))),
        outputs_sha256={name:digest(output/name) for name in ('measurements.npz','trials.csv','extraction_checks.csv')})
    (output/'measurement_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return summary
