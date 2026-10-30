import json
import tempfile
import time
import unittest
import sys
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
from src.t048.common import digest
from src.t049.grade import Journal

class Response:
    status_code=200
    http_response=SimpleNamespace(content=json.dumps({'choices':[{'finish_reason':'stop','message':{'content':'{"binary_correctness":1}'}}], 'usage':{'total_tokens':10}}).encode())
class Client:
    def __init__(self, fail=False):
        self.fail=fail; self.calls=0
        self.chat=SimpleNamespace(completions=SimpleNamespace(with_raw_response=self))
    def with_options(self,**kwargs):
        assert kwargs['max_retries']==0
        return self
    def create(self,**payload):
        self.calls+=1
        if self.fail: raise RuntimeError('transport unknown')
        return Response()
class TestJournal(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.dir=Path(self.tmp.name)
        self.payload={'model':'gpt-6-luna','messages':[],'max_tokens':512,'temperature':0}
        self.plan={'deadline_unix':time.time()+100,'new_judge_cap':398,'aggregate_judge_cap':2200,'minimum_spacing_seconds':10,'replacement':{'payload_sha256':digest(self.payload)}}
        self.label='grade:B_doclens:mmlb-0992:abc'
    def tearDown(self): self.tmp.cleanup()
    def new(self):return Journal(self.plan,'ph',out=self.dir/'out',art=self.dir/'art')
    def test_first_request_exact_and_replay(self):
        j=self.new(); c=Client(); j.request(c,self.label,self.payload); self.assertEqual(c.calls,1)
        j=self.new(); j.request(c,self.label,self.payload); self.assertEqual(c.calls,1)
        with self.assertRaises(ValueError):j.request(c,self.label,dict(self.payload,temperature=1))
    def test_first_wrong_label_or_payload_blocked(self):
        j=self.new(); c=Client()
        with self.assertRaises(ValueError):j.request(c,'other',self.payload)
        with self.assertRaises(ValueError):j.request(c,self.label,dict(self.payload,messages=[{'x':1}]))
        self.assertEqual(c.calls,0)
    def test_unknown_stops_restart(self):
        j=self.new(); c=Client(fail=True)
        with self.assertRaises(RuntimeError):j.request(c,self.label,self.payload)
        self.assertEqual(c.calls,1)
        with self.assertRaises(ValueError):self.new()
    def test_expired_deadline_blocks(self):
        self.plan['deadline_unix']=time.time()-1; j=self.new(); c=Client()
        with self.assertRaises(ValueError):j.request(c,self.label,self.payload)
        self.assertEqual(c.calls,0)
    def test_replacement_cannot_repeat(self):
        j=self.new(); c=Client(); j.request(c,self.label,self.payload)
        with self.assertRaises(ValueError):j.request(c,'grade:B_doclens:mmlb-0992:different',self.payload)
        self.assertEqual(c.calls,1)
    def test_http_429_is_preserved_and_blocks_restart(self):
        class RateError(Exception):
            response=SimpleNamespace(status_code=429,content=b'{"error":"rate limit"}')
        class RateClient(Client):
            def create(self,**payload): self.calls+=1; raise RateError()
        j=self.new(); c=RateClient()
        with self.assertRaises(RuntimeError): j.request(c,self.label,self.payload)
        self.assertEqual(c.calls,1)
        events=[json.loads(x) for x in (self.dir/'out/judge_requests.jsonl').read_text().splitlines()]
        self.assertEqual(events[-1]['status_code'],429)
        self.assertEqual(Path(events[-1]['response']['path']).read_bytes(),b'{"error":"rate limit"}')
        with self.assertRaises(ValueError): self.new()
    def test_invalid_http_200_halts(self):
        class InvalidClient(Client):
            def create(self,**payload):
                self.calls+=1
                return SimpleNamespace(status_code=200,http_response=SimpleNamespace(content=b'{"choices":'))
        j=self.new(); c=InvalidClient()
        with self.assertRaises(RuntimeError): j.request(c,self.label,self.payload)
        with self.assertRaises(ValueError): self.new()
        self.assertEqual(c.calls,1)
    def test_truncated_http_200_halts(self):
        class TruncatedClient(Client):
            def create(self,**payload):
                self.calls+=1
                body={'choices':[{'finish_reason':'length','message':{'content':'{"binary_correctness":1}'}}]}
                return SimpleNamespace(status_code=200,http_response=SimpleNamespace(content=json.dumps(body).encode()))
        j=self.new(); c=TruncatedClient()
        with self.assertRaises(RuntimeError):j.request(c,self.label,self.payload)
        with self.assertRaises(ValueError):self.new()
    def test_external_plan_sha_gate(self):
        from src.t049 import grade
        out=self.dir/'plan';out.mkdir();(out/'plan.json').write_text('{}')
        with patch.object(grade,'OUT',out), patch.object(sys,'argv',['grade','--verify','--plan-sha256','wrong']):
            with self.assertRaises(ValueError):grade.main()
    def test_anchor_and_pending_are_checked(self):
        j=self.new(); c=Client(); j.request(c,self.label,self.payload)
        anchor=self.dir/'out/judge_budget.json'; item=json.loads(anchor.read_text()); item['reserved']=0
        anchor.write_text(json.dumps(item))
        with self.assertRaises(ValueError): self.new()
        item['reserved']=1; anchor.write_text(json.dumps(item))
        log=self.dir/'out/judge_requests.jsonl'; lines=log.read_text().splitlines(); log.write_text(lines[0]+'\n')
        from src.t048.common import sha
        item['journal_sha256']=sha(log); anchor.write_text(json.dumps(item))
        with self.assertRaises(ValueError): self.new()
    def test_next_request_spacing_and_budget(self):
        clock=[1000.0]
        self.plan['deadline_unix']=2000
        with patch('src.t049.grade.time.time',side_effect=lambda:clock[0]), patch('src.t049.grade.time.sleep',side_effect=lambda n:clock.__setitem__(0,clock[0]+n)):
            j=self.new(); c=Client(); j.request(c,self.label,self.payload)
            j.request(c,'grade:D_docpilot:mmlb-0001:abc',self.payload)
            self.assertGreaterEqual(j.starts[2]['unix']-j.ends[1]['unix'],10)
            self.plan['new_judge_cap']=2
            with self.assertRaises(ValueError):j.request(c,'grade:D_docpilot:mmlb-0002:abc',self.payload)
            self.assertEqual(c.calls,2)
if __name__=='__main__':unittest.main()
