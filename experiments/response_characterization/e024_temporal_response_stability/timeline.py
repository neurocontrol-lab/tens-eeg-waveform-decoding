"""Scan triggers/timestamps only; do not extract or analyze EEG voltage."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyxdf
from experiments.response_characterization.e017_eeg_charge_relation.extract import digest

WINDOWS=dict(pre=(-.5,-.05),post=(.05,.5),cached_epoch=(-.75,.5))


def summarize_stream(values,timestamps,sfreq,min_samples=3):
    values=np.asarray(values).ravel();timestamps=np.asarray(timestamps)
    if len(values)!=len(timestamps) or len(values)<2:raise ValueError('Trigger/timestamp size mismatch')
    if not np.isfinite(values).all() or not np.equal(values,np.rint(values)).all():raise ValueError('Noninteger/nonfinite trigger')
    if not np.isfinite(timestamps).all():raise ValueError('Nonfinite timestamps')
    raw=values.astype(np.int64);starts=np.r_[0,np.flatnonzero(np.diff(raw))+1];ends=np.r_[starts[1:],len(raw)]
    breaks=np.flatnonzero(np.abs(np.diff(timestamps)-1/sfreq)>.1/sfreq)+1
    boundaries=np.r_[0,breaks,len(raw)]
    gaps=pd.DataFrame([dict(right_sample=int(i),left_timestamp_s=float(timestamps[i-1]),
        right_timestamp_s=float(timestamps[i]),delta_s=float(timestamps[i]-timestamps[i-1]),
        kind='nonpositive_clock_step' if timestamps[i]<=timestamps[i-1] else 'irregular_timestamp_step') for i in breaks],
        columns=['right_sample','left_timestamp_s','right_timestamp_s','delta_s','kind'])
    rows=[]
    for start,end in zip(starts,ends):
        value=int(raw[start])
        if value in (0,65535):continue
        code=value if 224<=value<=238 else 65535-value
        known=224<=code<=238;stable=end-start>=min_samples
        segment=int(np.searchsorted(breaks,start,side='right'))
        row=dict(sample=int(start),end_sample=int(end),raw_trigger=value,
            trigger=code if known else value,known_task3=bool(known),stable=bool(stable),
            accepted=bool(known and stable),duration_samples=int(end-start),timestamp_s=float(timestamps[start]),
            clock_segment=segment,
            reason='accepted' if known and stable else ('short_known_run' if known else 'unexpected_code'))
        for name,(lo,hi) in WINDOWS.items():
            a,b=start+round(lo*sfreq),start+round(hi*sfreq)
            row[name+'_time_support']=bool(a>=boundaries[segment] and b<=boundaries[segment+1])
        rows.append(row)
    runs=pd.DataFrame(rows)
    # Stable unknown markers are retained, but not asserted to be physical current deliveries.
    active=runs.loc[runs.stable,'sample'].to_numpy()
    for name,(lo,hi) in WINDOWS.items():
        neighbors=[]
        for row in runs.itertuples():
            a,b=row.sample+round(lo*sfreq),row.sample+round(hi*sfreq)
            others=active[active!=row.sample]
            neighbors.append(bool(np.any((others>=a)&(others<b))))
        runs[name+'_other_stable_marker']=neighbors
    return runs,gaps,dict(samples=len(raw),sampling_hz=float(sfreq),first_timestamp_s=float(timestamps[0]),
                          last_timestamp_s=float(timestamps[-1]),clock_segments=len(boundaries)-1)


def scan_recording(path,expected,prior,folder):
    folder.mkdir(parents=True,exist_ok=True)
    signature=dict(raw_sha256=expected['sha256'],scanner_sha256=digest(Path(__file__)))
    completed=folder/'complete.json'
    if completed.exists():
        cached=json.loads(completed.read_text())
        if cached['signature']!=signature:raise ValueError('Timeline cache provenance differs')
        for name,h in cached['outputs_sha256'].items():
            if digest(folder/name)!=h:raise ValueError('Timeline cache changed')
        return cached
    if digest(path)!=expected['sha256']:raise ValueError('Raw recording differs from reviewed input')
    trigger_index=None
    def reduce_chunk(values,timestamps,stream,_stream_id):
        nonlocal trigger_index
        if trigger_index is None:
            channels=stream['info']['desc'][0]['channels'][0]['channel']
            trigger_index=[c['label'][0] for c in channels].index('TRIGGERS')
        return values[:,[trigger_index]].copy(),timestamps,stream
    streams,_=pyxdf.load_xdf(str(path),select_streams=[{'name':'SAGA','type':'EEG'}],on_chunk=reduce_chunk,
                           synchronize_clocks=False,dejitter_timestamps=False)
    if len(streams)!=1:raise ValueError('Expected one SAGA stream')
    stream=streams[0];sfreq=float(stream['info']['nominal_srate'][0])
    runs,gaps,meta=summarize_stream(stream['time_series'],stream['time_stamps'],sfreq)
    accepted=runs.loc[runs.accepted].reset_index(drop=True)
    prior=prior.sort_values('sample').reset_index(drop=True)
    for name in ('sample','trigger','raw_trigger'):
        np.testing.assert_array_equal(accepted[name],prior[name])
    np.testing.assert_allclose(accepted.timestamp_s,prior.timestamp_s,rtol=0,atol=1e-6)
    if meta['samples']!=expected['samples'] or sfreq!=expected['sampling_hz']:raise ValueError('Recording size/rate changed')
    runs.to_csv(folder/'trigger_runs.csv',index=False);gaps.to_csv(folder/'timestamp_steps.csv',index=False)
    meta.update(signature=signature,recording=path.name,recognized_events=len(accepted),
        short_known_runs=int((runs.known_task3&~runs.stable).sum()),
        unexpected_stable_runs=int((~runs.known_task3&runs.stable).sum()),timestamp_steps=len(gaps),
        outputs_sha256={name:digest(folder/name) for name in ('trigger_runs.csv','timestamp_steps.csv')})
    completed.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    return meta


def scan_all(extraction,cache):
    source=json.loads((extraction/'extraction_audit.json').read_text())
    events=pd.read_csv(extraction/'xdf_events.csv',float_precision='round_trip')
    events=events.loc[events.subject.between(3,12)]
    cache.mkdir(parents=True,exist_ok=True)
    records=[]
    for subject in range(3,13):
        for recording,prior in events.loc[events.subject.eq(subject)].groupby('recording',sort=True):
            expected=next(r for r in source['recordings'] if Path(r['recording']).name==recording)
            print(f'Participant {subject}: scan trigger/timestamp stream in {recording}',flush=True)
            meta=scan_recording(Path(expected['recording']),expected,prior,cache/Path(recording).stem)
            records.append(dict(subject=subject,**meta))
            print(f"  {meta['recognized_events']} accepted markers, {meta['timestamp_steps']} timestamp steps, "
                  f"{meta['short_known_runs']} short known runs",flush=True)
    result=dict(source_extraction=str(extraction),source_audit_sha256=digest(extraction/'extraction_audit.json'),
                source_events_sha256=digest(extraction/'xdf_events.csv'),recordings=records,
                policy='SAGA trigger samples/timestamps only; no EEG amplitudes extracted or tested')
    (cache/'timeline_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extraction',type=Path,default=Path('output/e017_task3_charge_reviewed_20261113/extraction'))
    p.add_argument('--cache',type=Path,default=Path('output/rc010_timeline_cache_20261204'))
    args=p.parse_args();scan_all(args.extraction,args.cache)
