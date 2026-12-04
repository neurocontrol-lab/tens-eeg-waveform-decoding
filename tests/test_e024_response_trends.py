import numpy as np
import pytest
from experiments.response_characterization.e024_temporal_response_stability.measurements import summarize_epochs
from experiments.response_characterization.e024_temporal_response_stability.trends import regress,cohort_inference


def test_covariate_model_recovers_trend_with_amplitude_and_large_drifting_baseline():
    rng=np.random.default_rng(8);tier=np.tile([0,1,2],10);r=np.arange(30)/29
    baseline=40000+300*r+rng.normal(0,20,30)
    # Broadcast the common amplitude/intercept terms over the two outcomes.
    y=7+4*(tier==1)[:,None]-2*(tier==2)[:,None]+np.outer(r,[3.,-4.])+np.outer(baseline,[.8,1.2])
    fit=regress(y,tier,r,baseline)
    np.testing.assert_allclose(fit['trend'],[3,-4],atol=1e-8)
    np.testing.assert_allclose(fit['baseline_weight'],[.8,1.2],atol=1e-9)
    np.testing.assert_allclose(regress(y,tier,r,baseline+1e6)['trend'],[3,-4],atol=1e-7)


def test_bin_and_baseline_windows_and_float64_accumulation():
    epochs=np.zeros((2,1250,3),dtype=np.float32)
    epochs[:,500:700,:]=10 # post baseline −250 to −50 ms
    epochs[:,:200,:]=20   # pre baseline −750 to −550 ms
    for k in range(9):
        epochs[:,800+50*k:850+50*k,:]=100+k
    bins,base,ptp=summarize_epochs(epochs)
    np.testing.assert_array_equal(bins[:,0,:,0],np.tile(np.arange(100,109),(2,1)))
    np.testing.assert_array_equal(base[:,:,0],[[10,20],[10,20]])
    assert bins.dtype==np.float64 and base.dtype==np.float64
    assert np.isfinite(ptp).all()


def test_exact_sign_flip_uses_participants_and_controls_whole_contrast_family():
    x=np.column_stack([np.ones(4),[1,-1,1,-1],np.zeros(4)])
    s=cohort_inference(x,bootstrap=100)
    assert s['sign_patterns']==16 and s['participants']==4
    assert s['p_uncorrected'][0]==2/16
    assert s['p_uncorrected'][2]==1 and s['p_max_t'][2]==1
    assert np.all(s['p_max_t']>=s['p_uncorrected'])
    np.testing.assert_allclose(s['mean'],[1,0,0])


def test_missing_amplitude_is_not_silently_fitted():
    with pytest.raises(ValueError,match='three amplitude'):
        regress(np.arange(12),np.tile([0,1],6),np.arange(12)/11)
