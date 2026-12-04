"""Run RC-010 measurement extraction and response trends; never fit a temporal decoder."""
import argparse
from pathlib import Path
from .measurements import extract
from .trends import run
from .response_report import write_report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('extract','fit','report','all'),default='all')
    p.add_argument('--audit',type=Path,default=Path('output/rc010_step1_chronology_20261204'))
    p.add_argument('--montage',type=Path,default=Path('output/rc008_task3_reviewed_montage_20261113'))
    p.add_argument('--measurements',type=Path,default=Path('output/rc010_measurements_20261204'))
    p.add_argument('--output',type=Path,default=Path('output/rc010_response_trends_20261204'))
    p.add_argument('--docs',type=Path,default=Path('Docs'))
    a=p.parse_args()
    if a.stage in ('extract','all'):extract(a.audit,a.montage,a.measurements)
    if a.stage in ('fit','all'):run(a.measurements,a.output)
    if a.stage in ('report','all'):write_report(a.measurements,a.output,a.docs)


if __name__=='__main__':main()
