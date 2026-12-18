"""Synthetic temporary-repository audit; no real-repository commit or network."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import subprocess
import sys
from unittest.mock import patch
sys.path.insert(0, '/home/yzx/doct/mpdoc-lab')
from src.t064 import closeout as c


def run(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args],stderr=subprocess.STDOUT).decode()


def fixture(root):
    root=Path(root);out=root/'research/results/T064';art=root/'art';out.mkdir(parents=True);art.mkdir()
    (root/'research/reports').mkdir(parents=True)
    (root/'src/t064').mkdir(parents=True);code=root/'src/t064/frozen.py';code.write_text('FROZEN = True\n')
    (root/'README.md').write_text('HEAD README\n')
    (root/'research/STATUS.md').write_text('# STATUS\n\n**当前执行（2026-11-19，T064）：** Original T064.\n\nOTHER STATUS HEAD\n\n| id | title | depends_on | state | gpus | note |\n|---|---|---|---|---|---|\n| T064 | title | T063 | RUNNING | queue | old note |\n| T063 | old | none | DONE | released | KEEP T063 |\n')
    (root/'research/USER_DIRECTIVES.md').write_text('# USER DIRECTIVES\n\nOTHER DIRECTIVE HEAD\n')
    run(root,'init','-b','codex/t064-cpu-test');run(root,'config','user.name','Synthetic CPU Audit');run(root,'config','user.email','synthetic@example.invalid')
    run(root,'add','.');run(root,'commit','-m','Synthetic fixture only')
    plan={'experiment':'T064','manifest':{str(code):c.sha(code)},'closeout':{'auto_push':False}}
    ph='synthetic-plan'
    c.save(out/'workflow_started.json',{'plan_sha256':ph,'unix':10})
    c.save(out/'workflow_complete.json',{'plan_sha256':ph,'unix':40})
    (root/'research/reports/T064_report.md').write_text('T064 final; 最终workflow wall秒None; keep observed elapsed.\n')
    summary={'experiment':'T064','status':'COMPLETE','complete':True,'expected_results':2182,'generated_results':2182,'judgments':2182,'formal_effects_reported':True,'runtime':{'all_recorded_owners_released':True,'workflow_wall_seconds':None,'workflow_observed_elapsed_seconds':29},'formal':{'arms':{'base':{'correct':600},'insight':{'correct':620}},'insight_minus_base':{'wins':40,'losses':20,'delta_pp':1.833}}}
    c.save(out/'summary.json',summary)
    return root,out,art,code,plan,ph,summary


def main():
    checks=[]
    with TemporaryDirectory(prefix='t064_closeout_git_') as temporary:
        root,out,art,code,plan,ph,summary=fixture(temporary)
        before=run(root,'rev-parse','HEAD').strip()
        for relative,edit in [('research/STATUS.md','\nUSER STATUS EDIT\n'),('research/USER_DIRECTIVES.md','\nUSER DIRECTIVE EDIT\n'),('README.md','USER README EDIT\n')]:
            p=root/relative;p.write_text(p.read_text()+edit)
        # Two valid but incompressible JSONL rows force independent byte exports.
        large=out/'results.jsonl';large.write_text(''.join(json.dumps({'synthetic':os.urandom(900_000).hex()})+'\n' for _ in range(2)))
        original=large.read_bytes();original_sha=hashlib.sha256(original).hexdigest()
        receipt=c.closeout(plan,ph,summary,{'status':'COMPLETE'},None,root=root,out=out,art=art,allow_push=False,max_git_bytes=2_000_000)
        assert receipt['status']=='DONE' and receipt['checkpoint']['status']=='committed',receipt
        assert run(root,'rev-parse','HEAD').strip()!=before
        committed_status=run(root,'show','HEAD:research/STATUS.md');committed_directive=run(root,'show','HEAD:research/USER_DIRECTIVES.md')
        assert 'DONE' in committed_status and 'USER STATUS EDIT' not in committed_status and 'KEEP T063' in committed_status
        assert 'T064执行结算' in committed_directive and 'USER DIRECTIVE EDIT' not in committed_directive
        assert 'USER STATUS EDIT' in (root/'research/STATUS.md').read_text()
        assert 'USER DIRECTIVE EDIT' in (root/'research/USER_DIRECTIVES.md').read_text()
        assert run(root,'show','HEAD:README.md')=='HEAD README\n'
        assert 'USER README EDIT' in (root/'README.md').read_text()
        assert not run(root,'diff','--cached','--name-only').strip()
        assert large.is_symlink() and large.read_bytes()==original and c.sha(large)==original_sha
        assert all((root/name).stat().st_size<2_000_000 for e in receipt['exports'] for name in e['stage_paths'])
        assert summary['runtime']['workflow_wall_seconds']==30 and summary['runtime']['workflow_observed_elapsed_seconds']==29
        assert '最终workflow wall秒30' in (root/'research/reports/T064_report.md').read_text()
        paths=run(root,'diff-tree','--no-commit-id','--name-only','-r','HEAD').splitlines()
        assert 'README.md' not in paths and all(x.startswith('research/results/T064/') or x in ('research/STATUS.md','research/USER_DIRECTIVES.md','research/reports/T064_report.md') for x in paths)
        checks.append('private-index HEAD metadata staging preserves unrelated dirty Markdown and README, actual temporary commit scoped')
        checks.append('oversized raw JSONL lossless independent gzip export, verified reconstruction, archived raw and readable symlink')
        checks.append('durable workflow endpoint wall filled while observed analyzer elapsed retained')
    with TemporaryDirectory(prefix='t064_closeout_staged_') as temporary:
        root,out,art,code,plan,ph,summary=fixture(temporary);head=run(root,'rev-parse','HEAD')
        (root/'README.md').write_text('USER STAGED README\n');run(root,'add','README.md');index=run(root,'show',':README.md')
        receipt=c.closeout(plan,ph,summary,{'status':'COMPLETE'},None,root=root,out=out,art=art,allow_push=False)
        assert receipt['checkpoint']['reason']=='existing_staged_changes_preserved'
        assert run(root,'rev-parse','HEAD')==head and run(root,'show',':README.md')==index
        assert run(root,'diff','--cached','--name-only').strip()=='README.md'
        checks.append('pre-existing staged edit causes pending without altering index or HEAD')
    with TemporaryDirectory(prefix='t064_closeout_drift_') as temporary:
        root,out,art,code,plan,ph,summary=fixture(temporary);head=run(root,'rev-parse','HEAD');code.write_text('USER CODE CHANGE\n')
        receipt=c.closeout(plan,ph,summary,{'status':'COMPLETE'},None,root=root,out=out,art=art,allow_push=False)
        assert receipt['checkpoint']['reason']=='T064_code_differs_from_frozen_manifest'
        assert run(root,'rev-parse','HEAD')==head and not run(root,'diff','--cached','--name-only').strip()
        checks.append('frozen T064 code drift causes pending, code and index preserved')
    with TemporaryDirectory(prefix='t064_closeout_branch_') as temporary:
        root,out,art,code,plan,ph,summary=fixture(temporary)
        head=run(root,'rev-parse','HEAD');run(root,'branch','codex/same-sha-other')
        native=c.git;reads=[0]
        def switching_git(where,*args,**kwargs):
            if args==('rev-parse','HEAD'):
                reads[0]+=1
                if reads[0]==2:
                    native(where,'symbolic-ref','HEAD','refs/heads/codex/same-sha-other')
            return native(where,*args,**kwargs)
        with patch.object(c,'git',side_effect=switching_git):
            receipt=c.closeout(plan,ph,summary,{'status':'COMPLETE'},None,root=root,out=out,art=art,allow_push=False)
        assert receipt['checkpoint']['reason']=='branch_changed_during_checkpoint',receipt
        assert run(root,'rev-parse','HEAD')==head and not run(root,'diff','--cached','--name-only').strip()
        checks.append('same-SHA branch switch before CAS causes pending; neither branch nor index overwritten')
    with patch.object(c.subprocess,'run',return_value=subprocess.CompletedProcess([],0,stdout=b'',stderr=b'')) as called:
        c.git(Path('/synthetic'),'status');assert called.call_args.kwargs['timeout']==30
        c.git(Path('/synthetic'),'push','synthetic-remote','synthetic-ref',check=False);assert called.call_args.kwargs['timeout']==120
    with patch.object(c.subprocess,'run',side_effect=subprocess.TimeoutExpired('synthetic push',120)):
        assert c.git(Path('/synthetic'),'push','synthetic-remote','synthetic-ref',check=False).returncode==124
    checks.append('fixed local30s/push120s timeouts; simulated push timeout recorded without network')
    partial={'generated_results':2,'judgments':1,'runtime':{'all_recorded_owners_released':True}}
    assert c.settlement({},'p',partial,{'status':'INCOMPLETE'},'synthetic timeout')['status']=='PARTIAL'
    assert c.settlement({},'p',{},None,'synthetic blocked')['status']=='BLOCKED'
    checks.append('incomplete/empty settlement never promoted to DONE')
    actual=Path('/home/yzx/doct/mpdoc-lab')
    receipt={'experiment':'T064','status':'PASS','synthetic_only':True,'temporary_repository_commits_only':True,'real_repository_commits':0,'network_requests':0,'model_requests':0,'gpu_queries':0,'checks':checks,'module_sha256':c.sha(actual/'src/t064/closeout.py'),'script_sha256':c.sha(Path(__file__))}
    c.save(Path(__file__).with_suffix('.json'),receipt)
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
