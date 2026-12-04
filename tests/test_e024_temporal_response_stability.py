import numpy as np
import pandas as pd
import pytest

from experiments.response_characterization.e024_temporal_response_stability.audit import (
    assign_history, support_tables,
)
from experiments.response_characterization.e024_temporal_response_stability.timeline import summarize_stream


def events(n=30):
    return pd.DataFrame(dict(subject=3, recording='one.xdf', clock_segment=0,
        sample=np.arange(n)*10000+1000, timestamp_s=np.arange(n)*10.+1., waveform='Triangle',
        tier=np.arange(n)%3, amplitude_mA=1.+.25*(np.arange(n)%3),
        csv_row=np.arange(n)+2., reviewed_aligned=True, eeg_eligible=True, perception_eligible=True))


def test_history_keeps_qc_failures_and_unmatched_exposure_and_never_bridges_files():
    data=events(6)
    data.loc[1,['eeg_eligible','perception_eligible']]=False
    data.loc[2,['reviewed_aligned','eeg_eligible','perception_eligible']]=False
    later=events(3).assign(recording='two.xdf')
    result=assign_history(pd.concat([data,later],ignore_index=True))
    first=result.loc[result.recording.eq('one.xdf')]
    assert first.block_repetition.tolist()==[1,2,3,4,5,6]
    assert first.loc[3,'previous_gap_s']==10.
    assert first.loc[3,'previous_tier']==2
    second=result.loc[result.recording.eq('two.xdf')]
    assert pd.isna(second.iloc[0].previous_gap_s)
    assert second.iloc[0].block_repetition==1
    assert len(result.block_id.unique())==2


def test_phase_boundaries_are_fixed_before_qc_and_all_classes_required():
    original=assign_history(events())
    changed=events();changed.loc[:12,'eeg_eligible']=False
    changed=assign_history(changed)
    pd.testing.assert_frame_equal(original[['half','third','phase']],changed[['half','third','phase']])
    assert original.groupby('phase').size().to_dict()==dict(early_calibration=8,early_evaluation=8,
        late_calibration=7,late_evaluation=7)
    _,half,phase=support_tables(original)
    assert half.iloc[0].supports_3train_2test
    assert phase.iloc[0].supports_2train_2test
    assert not phase.iloc[0].supports_3train_1test
    _,half,phase=support_tables(changed)
    assert not half.iloc[0].supports_2train_1test
    assert not phase.iloc[0].supports_2train_1test


def test_clock_segment_restarts_history_even_within_same_file_and_waveform():
    data=events(6);data.loc[3:,'clock_segment']=1
    data.loc[3:,'timestamp_s']=np.arange(3)*10.+1.
    result=assign_history(data)
    assert result.iloc[3].history_boundary
    assert result.iloc[3].block_repetition==1
    assert pd.isna(result.iloc[3].previous_gap_s)


def test_trigger_debounce_active_low_unknown_codes_and_neighbor_windows():
    values=np.zeros(4000)
    values[1000:1008]=224
    values[1100:1101]=225  # one sample does not become another exposure
    values[1500:1508]=65535-227
    values[2500:2508]=15   # unknown stable code remains auditable
    runs,gaps,meta=summarize_stream(values,np.arange(4000)/1000,1000)
    assert runs.loc[runs.accepted,'trigger'].tolist()==[224,227]
    assert runs.loc[runs.reason.eq('short_known_run'),'duration_samples'].tolist()==[1]
    assert runs.loc[~runs.known_task3 & runs.stable,'raw_trigger'].tolist()==[15]
    assert runs.iloc[2].cached_epoch_other_stable_marker
    assert len(gaps)==0 and meta['clock_segments']==1


def test_timestamp_gaps_disallow_crossing_epochs():
    values=np.zeros(4000);values[1900:1908]=224
    times=np.arange(4000)/1000;times[2000:]+=1.
    runs,gaps,meta=summarize_stream(values,times,1000)
    assert len(gaps)==1 and gaps.iloc[0].right_sample==2000
    assert not runs.iloc[0].cached_epoch_time_support
    assert runs.iloc[0].pre_time_support
    assert meta['clock_segments']==2


def test_noninteger_triggers_fail_explicitly():
    with pytest.raises(ValueError,match='Noninteger'):
        summarize_stream([0,.1,0],np.arange(3)/1000,1000)
