"""Offline checks of actual recovery accounting and dispatch boundaries."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from src.t053.common import append,digest,rows,wire
from . import state,runner


class RecoveryEvents(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        self.identity={'pid':10,'proc_start_ticks':20,'service_ready_sha256':'ready'}
        self.old={rid:self.start(rid,sid) for rid,sid in [('old-a','a'),('old-b','b')]}
        self.receipt={'old_unknown_starts':self.old,'old_start_ids':list(self.old),
            'max_generation_requests':4,'service_identity':self.identity,'deployment_plan_sha256':'deployment'}

    def start(self,rid,sid):
        payload={'model':'model','seed':7,'sample':sid}
        req=wire(self.base/(rid+'.request.json.gz'),payload)
        return dict(event='start',request_id=rid,sample_id=sid,arm='fixed10',plan_sha256='plan',
            payload_sha256=digest(payload),request=req,seed=7,pages=[1],image_sha256=['image'],unix=1)

    def replacement(self,old,rid):
        start=self.start(rid,old['sample_id']);start.update(recovery_sha256='recovery',
            deployment_plan_sha256='deployment',service_identity=self.identity,
            replaces_unknown_request_id=old['request_id'])
        response=wire(self.base/(rid+'.response.json.gz'),{'choices':[],'usage':{'prompt_tokens':1}})
        return [start,dict(start,event='end',unix=2,outcome='received',status_code=200,response=response)]

    def validate(self,events,complete=True):
        return state.validate_events(events,self.receipt,'plan','recovery',require_replacements=complete)

    def test_two_unknowns_remain_unknown_but_exact_replacements_are_accounted(self):
        events=list(self.old.values())
        events+=self.replacement(self.old['old-a'],'new-a')+self.replacement(self.old['old-b'],'new-b')
        starts,ends=self.validate(events)
        self.assertEqual(len(starts),4);self.assertEqual(len(ends),2)
        self.assertEqual(set(starts)-set(ends),set(self.old))

    def test_new_unknown_refuses_automatic_retry(self):
        events=list(self.old.values())+[self.replacement(self.old['old-a'],'new-a')[0]]
        with self.assertRaisesRegex(ValueError,'New unknown'):self.validate(events,False)

    def test_duplicate_replacement_refused(self):
        events=list(self.old.values())+self.replacement(self.old['old-a'],'new-a')
        events+=self.replacement(self.old['old-a'],'duplicate')
        with self.assertRaisesRegex(ValueError,'repeated'):self.validate(events,False)

    def test_changed_payload_not_allowed_as_technical_replacement(self):
        pair=self.replacement(self.old['old-a'],'new-a')
        for r in pair:r['payload_sha256']='different'
        with self.assertRaisesRegex(ValueError,'identity/payload'):self.validate(list(self.old.values())+pair,False)

    def test_old_unknown_attempts_count_against_original_cap(self):
        self.receipt['max_generation_requests']=3
        events=list(self.old.values())+self.replacement(self.old['old-a'],'new-a')
        events+=self.replacement(self.old['old-b'],'new-b')
        with self.assertRaisesRegex(ValueError,'cap exceeded'):self.validate(events)

    def test_known_500_does_not_become_method_zero(self):
        pair=self.replacement(self.old['old-a'],'new-a');pair[1]['status_code']=500
        with self.assertRaisesRegex(ValueError,'shared-service'):self.validate(list(self.old.values())+pair,False)


class Dispatch(unittest.IsolatedAsyncioTestCase):
    async def test_known_failure_is_skipped_and_unknowns_get_only_registered_replacements(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);out=base/'out';out.mkdir();control=out/'resume';control.mkdir()
            cases=[{'sample_id':sid,'seed':7} for sid in ['known-failure','a','b']]
            public=base/'public.jsonl';ranking=base/'ranking.jsonl'
            for case in cases:
                append(public,case);append(ranking,dict(sample_id=case['sample_id']))
            info={'pages':[1],'image_sha256':['image']}
            def payload(case,*args):return {'sample':case['sample_id'],'seed':7},deepcopy(info)
            old={}
            for sid in ['a','b']:
                p,_=payload({'sample_id':sid})
                old['old-'+sid]=dict(request_id='old-'+sid,sample_id=sid,arm='fixed10',seed=7,
                    pages=[1],image_sha256=['image'],payload_sha256=digest(p))
            starts=dict(old);starts['known']=dict(request_id='known')
            context=dict(receipt=dict(old_unknown_starts=old,service_identity={'pid':1}),
                         recovery_sha256='recovery',deployment_plan_sha256='deployment')
            plan=dict(deadline_unix=time.time()+3600,max_generation_requests=5,
                      public_cases_path=str(public),retrieval_path=str(ranking),arms=['fixed10'],n=3,endpoint='http://fixture/v1')
            calls=[]
            class Reply:
                status_code=200
                def json(self):return {'choices':[],'usage':{'prompt_tokens':1}}
            class Client:
                def __init__(self,*a,**kw):pass
                async def __aenter__(self):return self
                async def __aexit__(self,*a):return None
                async def post(self,url,json):calls.append(json);return Reply()
            def materialize(case,arm,*args,**kwargs):return {'sample_id':case['sample_id'],'execution_status':'success'}
            patches=[patch.object(runner,'OUT',out),patch.object(runner,'ART',base/'art'),
                patch.object(runner,'CONTROL',control),patch.object(runner.original,'load_plan',return_value=(plan,'plan')),
                patch.object(runner,'load_recovery',return_value=context),
                patch.object(runner,'physical_events',return_value=(starts,{})),
                patch.object(runner.previous,'_restore_results',return_value={('known-failure','fixed10'):{'execution_status':'failed'}}),
                patch.object(runner.original,'payload_for',side_effect=payload),
                patch.object(runner.original,'materialize',side_effect=materialize),
                patch.object(runner,'verify_service'),patch.object(runner,'verify_prefixes'),
                patch('httpx.AsyncClient',Client)]
            for p in patches:p.start()
            try:await runner.run()
            finally:
                for p in reversed(patches):p.stop()
            self.assertEqual({p['sample'] for p in calls},{'a','b'})
            self.assertEqual(len(calls),2)
            issued=[r for r in rows(out/'generation_requests.jsonl') if r['event']=='start']
            self.assertEqual({r['replaces_unknown_request_id'] for r in issued},set(old))
            self.assertEqual(len(starts),5)


if __name__=='__main__':unittest.main()
