"""Rebuild each available-case comparison using the original report validator."""
import argparse
import json
from pathlib import Path
import sys

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records',type=Path,required=True,help='Directory produced by unpack_records.py')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[5]
    sys.path[:0]=[str(root/'experiments/paired1214'),str(root/'scripts/openhands_teacher')]
    import report
    from task import read,save,digest
    source=args.records.resolve()/'current_run'
    manifest,cfg,cohort=(read(source/n) for n in ('inputs.json','protocol.json','cohort.json'))
    blocked=read(args.records/'execution_records/quarantined_cases.json')
    first=[n for n in cohort['failures'] if n not in blocked and all(
        (source/'cases'/n/g/str(i)/'result.json').exists() for g in report.MAIN for i in (1,2,3))]
    second=[n for n in first if all((source/'cases'/n/g/str(i)/'result.json').exists()
        for g in report.ABLATIONS for i in (1,2,3))]
    third=[]
    for n in first:
        needed=[]
        for i in (1,2,3):
            initial=read(source/'cases'/n/'hjk'/str(i)/'result.json')['first']
            if initial and report.eligible(initial):needed.append(i)
        if all((source/'cases'/n/'paired_old'/str(i)/'result.json').exists() for i in needed):third.append(n)
    for stage,subset in ((1,first),(2,second),(3,third)):
        if not subset:continue
        view=args.output.resolve()/f'experiment{stage}'
        (view/'cases').mkdir(parents=True,exist_ok=True)
        for name in first:
            link=view/'cases'/name
            if not link.exists():link.symlink_to(source/'cases'/name,target_is_directory=True)
        filtered=dict(manifest,tasks=[r for r in manifest['tasks'] if r['id'] in first])
        save(view/'inputs.json',filtered)
        save(view/'cohort.json',dict(failures=first,subset=subset))
        save(view/'protocol.json',dict(cfg,manifest=digest(filtered),report_view_only=True))
        save(view/'stage1.json',dict(tasks=first))
        if stage!=1:save(view/f'stage{stage}.json',dict(tasks=subset))
        report.generate(view)
        save(view/'included_tasks.json',subset)
    print('Reports use separate complete-case subsets; incomplete outcomes are not failures.')

if __name__=='__main__':main()
