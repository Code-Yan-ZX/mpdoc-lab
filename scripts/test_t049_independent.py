"""Independent offline mock tests of T049 durable scoring journal."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from src.t048.common import digest, rows, sha
from src.t049.grade import Journal


class MockClient:
    def __init__(self, *, status=200, content=None, exception=False):
        self.status = status
        self.content = content if content is not None else json.dumps({
            'choices': [{'finish_reason':'stop','message':{'content':'{"binary_correctness":1}'}}],
            'usage': {'total_tokens':10}}).encode()
        self.exception = exception
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(with_raw_response=self))
    def with_options(self, **kwargs):
        assert kwargs['max_retries']==0
        return self
    def create(self, **kwargs):
        self.calls += 1
        if self.exception:
            exc=RuntimeError('mock received HTTP error')
            exc.response=SimpleNamespace(content=self.content,status_code=self.status)
            raise exc
        return SimpleNamespace(status_code=self.status,http_response=SimpleNamespace(content=self.content))


class OfflineJournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.base=Path(self.tmp.name)
        self.payload={'model':'gpt-6-luna','messages':[],'max_tokens':512,'temperature':0}
        self.first='grade:B_doclens:mmlb-0992:correct'
        self.second='grade:D_docpilot:mmlb-0001:correct'
        self.third='grade:D_docpilot:mmlb-0002:correct'
        self.plan={'deadline_unix':1100,'new_judge_cap':398,'aggregate_judge_cap':2200,
                   'minimum_spacing_seconds':10,'replacement':{'payload_sha256':digest(self.payload)}}
        self.clock=[1000.]
        self.patch_time=patch('src.t049.grade.time.time',side_effect=lambda:self.clock[0]); self.patch_time.start()
        self.patch_sleep=patch('src.t049.grade.time.sleep',side_effect=lambda n:self.clock.__setitem__(0,self.clock[0]+n)); self.patch_sleep.start()
    def tearDown(self):
        self.patch_sleep.stop();self.patch_time.stop();self.tmp.cleanup()
    def journal(self):
        return Journal(self.plan,'frozen-plan-sha',allowed_labels={self.first,self.second,self.third},out=self.base/'out',art=self.base/'art')
    def test_explicit_replacement_and_local_resume(self):
        j=self.journal(); c=MockClient();j.request(c,self.first,self.payload)
        self.assertEqual(c.calls,1)
        j=self.journal(); j.request(c,self.first,self.payload)
        self.assertEqual(c.calls,1)
        events=rows(self.base/'out/judge_requests.jsonl')
        self.assertEqual(len(events),2);self.assertEqual(events[0]['old_request_id'],2)
    def test_429_stops_and_is_not_retried(self):
        j=self.journal(); c=MockClient(status=429,content=b'{"error":"rate limit"}',exception=True)
        with self.assertRaises(RuntimeError):j.request(c,self.first,self.payload)
        self.assertEqual(c.calls,1)
        events=rows(self.base/'out/judge_requests.jsonl')
        self.assertEqual(events[-1]['status_code'],429);self.assertFalse(events[-1]['valid_response'])
        with self.assertRaises(ValueError):self.journal()
        self.assertEqual(c.calls,1)
    def test_invalid_200_cannot_become_label_or_be_retried(self):
        j=self.journal();c=MockClient(content=b'{"choices":[]}')
        with self.assertRaises(RuntimeError):j.request(c,self.first,self.payload)
        self.assertEqual(c.calls,1)
        with self.assertRaises(ValueError):self.journal()
    def test_unsettled_and_anchor_drift_stop_restart(self):
        j=self.journal();c=MockClient();j.request(c,self.first,self.payload)
        anchor=self.base/'out/judge_budget.json';val=json.loads(anchor.read_text());val['reserved']=0;anchor.write_text(json.dumps(val))
        with self.assertRaises(ValueError):self.journal()
        journal=self.base/'out/judge_requests.jsonl';start=journal.read_text().splitlines()[0];journal.write_text(start+'\n')
        val['reserved']=1;val['journal_sha256']=sha(journal);anchor.write_text(json.dumps(val))
        with self.assertRaises(ValueError):self.journal()
    def test_cap_and_10_second_spacing(self):
        j=self.journal();c=MockClient();j.request(c,self.first,self.payload);j.request(c,self.second,self.payload)
        starts=[x for x in rows(self.base/'out/judge_requests.jsonl') if x['event']=='start']
        self.assertEqual(starts[1]['unix']-starts[0]['unix'],10)
        self.assertEqual(c.calls,2)
        j=self.journal()
        self.plan['new_judge_cap']=2
        with self.assertRaises(ValueError):j.request(c,self.third,self.payload)
        self.assertEqual(c.calls,2)

if __name__=='__main__':unittest.main()
