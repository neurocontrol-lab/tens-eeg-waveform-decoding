import numpy as np
import pandas as pd
import pytest

from experiments.response_characterization.e024_temporal_response_stability.decoding import (
    ROI, balanced_plan, features, fitted_model, summarize,
)
from experiments.response_characterization.e024_temporal_response_stability.feasibility import (
    assign_decoder_phases, count_support,
)


def test_selection_is_balanced_disjoint_reproducible_and_uses_fixed_phases():
    events = pd.DataFrame(dict(subject=3,recording='one',block_id='block',waveform='Triangle',
        event_id=[f'event{i}' for i in range(30)],csv_row=range(30),block_repetition=range(1,31),
        tier=[i%3 for i in range(30)],amplitude_mA=[1+.25*(i%3) for i in range(30)],
        reviewed_aligned=True,eeg_eligible=True))
    events=assign_decoder_phases(events)
    blocks,_=count_support(events)
    plan=balanced_plan(events,blocks,repeats=10)
    pd.testing.assert_frame_equal(plan,balanced_plan(events,blocks,repeats=10))
    assert len(plan)==180
    for _, selected in plan.groupby('repeat'):
        assert selected.event_id.nunique()==18
        assert selected.groupby(['phase','tier']).size().tolist()==[1,1,1,2,2,2,1,1,1,2,2,2]
        assert selected.loc[selected.phase.eq('early_train'),'block_repetition'].max()<=8
        assert selected.loc[selected.phase.eq('early_test'),'block_repetition'].between(9,15).all()
        assert selected.loc[selected.phase.eq('late_train'),'block_repetition'].between(16,23).all()
        assert selected.loc[selected.phase.eq('late_test'),'block_repetition'].min()>=24


def test_features_use_same_electrode_baselines_and_correct_period_and_bin_order():
    channels=['outside',*reversed(ROI)]
    bins=np.arange(2*2*9*7,dtype=float).reshape(2,2,9,7)
    baseline=np.arange(2*2*7,dtype=float).reshape(2,2,7)*10
    x=features(bins,baseline,channels)
    assert x.shape==(2,2,54)
    for row in range(2):
        for period in range(2):
            for b in range(9):
                for c,name in enumerate(ROI):
                    idx=channels.index(name)
                    assert x[row,period,b*6+c]==bins[row,period,b,idx]-baseline[row,period,idx]


def test_scaling_uses_calibration_only_and_classifier_probabilities_are_finite():
    rng=np.random.default_rng(12)
    y=np.repeat([0,1,2],2)
    x=rng.normal(size=(6,54))+y[:,None]
    model=fitted_model(x,y)
    np.testing.assert_allclose(model.named_steps['standardscaler'].mean_,x.mean(axis=0))
    before=model.named_steps['standardscaler'].mean_.copy()
    p=model.predict_proba(np.full((3,54),1000.))
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1),1)
    np.testing.assert_array_equal(model.named_steps['standardscaler'].mean_,before)
    with pytest.raises(ValueError,match='exactly two'):
        fitted_model(x,np.array([0,0,0,1,2,2]))


def test_cohort_gives_participants_equal_weight_despite_different_block_counts():
    rows=[]
    for subject,wave,value in [(3,'A',1.),(3,'B',1.),(4,'C',0.)]:
        for period in ['pre','post']:
            for train in ['early','late']:
                for test in ['early','late']:
                    rows.append(dict(repeat=0,subject=subject,waveform=wave,block_id=f'{subject}{wave}',
                        period=period,train_period=train,test_period=test,balanced_accuracy=value))
    result=summarize(pd.DataFrame(rows))
    np.testing.assert_allclose(result['cohort_scores']['mean'],.5)
    np.testing.assert_allclose(result['temporal_contrasts']['mean'],0)
    np.testing.assert_allclose(result['post_minus_pre']['mean'],0)
