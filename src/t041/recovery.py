"""Explicitly registered T041 JSON record-boundary recovery; no QA changes."""
import json
from pathlib import Path
import sys

from src.t041 import runner, runtime


def install():
    if getattr(runner._result,'t041_json_boundary_recovery',False):
        return
    original=runner._result
    def result(*args,**kwargs):
        value=original(*args,**kwargs)
        canonical=runner.encoded(value)
        normalized=json.loads(canonical)
        runner._need(runner.encoded(normalized)==canonical,'Recovery may only normalize JSON representation')
        return normalized
    result.t041_json_boundary_recovery=True
    runner._result=result


def main(argv=None):
    argv=list(sys.argv[1:]if argv is None else argv)
    if not argv or argv[0]not in ('validate','runner','grade','analyze','account'):
        raise ValueError('Choose validate,runner,grade,analyze or account')
    action=argv.pop(0)
    install()
    if action=='validate':
        plan=runtime.RUNTIME_DIR/'reader_plan.json'
        config,ph,manifest=runner.load_plan(plan)
        output=Path(config['reader']['output_dir'])
        starts,ends=runner.checked_journal(output,ph,manifest)
        results=runner.collect_results(output,ph,manifest)
        print(json.dumps(dict(experiment='T041',status='CANONICAL_RECORD_REPLAY_PASS',
            physical_starts=len(starts),physical_settled=len(ends),logical_results=len(results),
            reader_plan_sha256=ph,recovery_source_sha256=runtime.sha(__file__),new_model_calls=0,new_judge_calls=0)))
        return 0
    if action=='runner':return runner.main(argv)
    if action=='grade':
        from src.t041 import grade
        return grade.main(argv)
    if action=='analyze':
        from src.t041 import analyze
        return analyze.main(argv)
    from src.t041 import account
    return account.main(argv)


if __name__=='__main__':raise SystemExit(main())
