import json

import pandas as pd
import pytest

from experiments.response_characterization.e024_temporal_response_stability.feasibility import (
    PHASES, assign_decoder_phases, count_support, run,
)


def history():
    return pd.DataFrame(dict(subject=3, recording='one.xdf', block_id='block',
        event_id=[f'one:{i}' for i in range(30)], block_repetition=range(1,31),
        waveform='Triangle', tier=[i % 3 for i in range(30)],
        amplitude_mA=[1+.25*(i % 3) for i in range(30)],
        reviewed_aligned=True, eeg_eligible=True, response_valid=False))


def test_symmetric_boundaries_preserve_qc_failures_and_unmatched_history():
    data = history()
    data.loc[[7, 9, 15, 22, 23], 'eeg_eligible'] = False
    extra = data.iloc[[0]].assign(block_id='extra', event_id='extra:1', block_repetition=1,
                                 reviewed_aligned=False, eeg_eligible=False)
    result = assign_decoder_phases(pd.concat([data, extra], ignore_index=True))
    assert result.loc[[7,8,14,15,22,23], 'decoder_phase'].tolist() == [
        'early_train','early_test','early_test','late_train','late_train','late_test']
    assert result.iloc[-1].decoder_phase == ''
    assert result.loc[:29].groupby('decoder_phase').size().to_dict() == dict(zip(PHASES, [8,7,8,7]))
    blocks, counts = count_support(result)
    assert len(blocks) == 1 and counts.trials.sum() == 30+25
    assert blocks.iloc[0].reviewed_supports_2train_2test
    assert not blocks.iloc[0].eeg_supports_2train_2test


def test_missing_class_fails_even_with_large_total_and_reports_not_required():
    data = assign_decoder_phases(history())
    blocks, _ = count_support(data)
    assert blocks.iloc[0].eeg_supports_2train_2test  # All reports invalid, EEG still eligible.
    data.loc[data.decoder_phase.eq('late_test') & data.tier.eq(0), 'eeg_eligible'] = False
    blocks, _ = count_support(data)
    assert blocks.iloc[0].eeg_test_per_class_max == 0
    assert not blocks.iloc[0].eeg_supports_2train_1test
    assert blocks.iloc[0].limiting_reason == 'EEG exclusions'
    assert 'late_test / low: 0/1' in blocks.iloc[0].eeg_deficits_2train_1test


def test_filtered_history_is_rejected_instead_of_renumbered():
    with pytest.raises(ValueError, match='every original marker'):
        assign_decoder_phases(history().drop(index=8))


def test_original_sequence_can_fail_without_any_eeg_rejection():
    data = history()
    data['tier'] = [0]*10 + [1]*10 + [2]*10
    data['amplitude_mA'] = 1 + .25*data.tier
    blocks, _ = count_support(assign_decoder_phases(data))
    assert blocks.iloc[0].eeg_trials == 30
    assert not blocks.iloc[0].reviewed_supports_2train_1test
    assert blocks.iloc[0].limiting_reason == 'original amplitude sequence'


def test_changed_source_manifest_fails_before_outputs_are_written(tmp_path):
    audit = tmp_path / 'audit'
    audit.mkdir()
    (audit / 'summary.json').write_text(json.dumps({'outputs_sha256':{'stimulus_manifest.csv':'wrong'}}))
    history().to_csv(audit / 'stimulus_manifest.csv', index=False)
    with pytest.raises(ValueError, match='provenance mismatch'):
        run(audit, tmp_path / 'output', tmp_path / 'docs')
    assert not (tmp_path / 'output').exists()
