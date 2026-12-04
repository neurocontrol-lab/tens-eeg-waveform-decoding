"""Run RC-010 step 1 only, without loading EEG amplitudes or fitting models."""
import argparse
from pathlib import Path
from .audit import run
from .report import write_reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extraction', type=Path, default=Path('output/e017_task3_charge_reviewed_20261113/extraction'))
    p.add_argument('--montage', type=Path, default=Path('output/rc008_task3_reviewed_montage_20261113'))
    p.add_argument('--cache', type=Path, default=Path('output/rc010_timeline_cache_20261204'))
    p.add_argument('--output', type=Path, default=Path('output/rc010_step1_chronology_20261204'))
    p.add_argument('--docs', type=Path, default=Path('Docs'))
    a = p.parse_args()
    summary, tables = run(a.extraction, a.montage, a.cache, a.output)
    write_reports(summary, tables, a.output, a.docs)
    print({k: summary[k] for k in ('participants', 'recordings', 'reviewed_blocks', 'accepted_markers',
        'aligned_trials', 'eeg_eligible', 'half_support', 'ordered_phase_support')})


if __name__ == '__main__':
    main()
