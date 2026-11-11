"""CPU-only checks for retry and accounting behavior; no model or judge calls."""
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from src.t059 import judge


class TestJudge(unittest.TestCase):
    def fixture(self, root, *, arms=('B','C')):
        root=Path(root); out=root/'out'; art=root/'art'; out.mkdir()
        truth={'sample_id':'s','split':'formal','pdf_sha256':'a'*64,'input':{'doc_id':'d','question':'q','answer':'x','evidence_pages':[1]}}
        truth_path=root/'truth.jsonl'; truth_path.write_text(json.dumps(truth)+'\n')
        plan={'experiment':'T059','max_judge_requests':10,'judge_deadline_unix':time.time()+60,
              'arms':list(arms),'private_manifest':{str(truth_path):judge.sha(truth_path)}}
        plan_path=out/'plan.json'; plan_path.write_text(json.dumps(plan)); ph=judge.sha(plan_path)
        records=[]
        for arm in arms:
            row={'sample_id':'s','arm':arm,'split':'formal','pdf_sha256':'a'*64,'plan_sha256':ph,
                 'predicted_answer':'x','execution_status':'success','outcome_known':True}
            records.append(row)
        (out/'results.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
        return out,art,plan_path,truth_path

    def fake_client(self, failing=False):
        class Completions:
            def __init__(self): self.calls=0; self.with_raw_response=self
            def create(self,**kw):
                self.calls += 1
                if failing: raise TimeoutError('simulated unknown')
                body=json.dumps({'choices':[{'finish_reason':'stop','message':{'content':'{"binary_correctness": 1}'}}],
                                 'usage':{'total_tokens':7}}).encode()
                return SimpleNamespace(http_response=SimpleNamespace(content=body),status_code=200)
        c=Completions()
        class Client:
            def __init__(self): self.chat=SimpleNamespace(completions=c); self.options=[]
            def with_options(self,**kwargs): self.options.append(kwargs); return self
            def close(self): pass
        return Client(),c

    def test_success_replay_and_identical_answer_cache(self):
        with tempfile.TemporaryDirectory() as d:
            out,art,plan,truth=self.fixture(d); client, calls=self.fake_client()
            res=judge.grade(plan,truth,out=out,art=art,client_factory=lambda:client)
            labels=judge.rows(out/'judgments.jsonl'); self.assertEqual(res['physical_judge_requests'],1)
            self.assertEqual([x['score'] for x in labels],[1,1]); self.assertEqual(calls.calls,1)
            self.assertEqual(labels[1]['judgment_source'],'same_answer_cache'); self.assertEqual(client.options[0]['max_retries'],0)
            judge.grade(plan,truth,out=out,art=art,client_factory=lambda:client); self.assertEqual(calls.calls,1)

    def test_unknown_not_scored_or_retried(self):
        with tempfile.TemporaryDirectory() as d:
            out,art,plan,truth=self.fixture(d,arms=('B',)); client,calls=self.fake_client(True)
            with self.assertRaises(RuntimeError): judge.grade(plan,truth,out=out,art=art,client_factory=lambda:client)
            label=judge.rows(out/'judgments.jsonl')[0]; self.assertIsNone(label['score']); self.assertTrue(label['unresolved_judge'])
            with self.assertRaises(RuntimeError): judge.grade(plan,truth,out=out,art=art,client_factory=lambda:client)
            self.assertEqual(calls.calls,1)

    def test_changed_private_truth_is_blocked_before_client(self):
        with tempfile.TemporaryDirectory() as d:
            out,art,plan,truth=self.fixture(d,arms=('B',)); client,calls=self.fake_client()
            with truth.open('a') as stream: stream.write(' \n')
            with self.assertRaisesRegex(ValueError,'Frozen private input changed'):
                judge.grade(plan,truth,out=out,art=art,client_factory=lambda:client)
            self.assertEqual(calls.calls,0)

    def test_known_execution_failure_is_zero(self):
        with tempfile.TemporaryDirectory() as d:
            out,art,plan,truth=self.fixture(d,arms=('B',)); p=out/'results.jsonl'
            row=json.loads(p.read_text());row['execution_status']='failed';row['known_execution_failure']=True;p.write_text(json.dumps(row)+'\n')
            client,calls=self.fake_client()
            judge.grade(plan,truth,out=out,art=art,client_factory=lambda:client)
            self.assertEqual(judge.rows(out/'judgments.jsonl')[0]['score'],0); self.assertEqual(calls.calls,0)

if __name__=='__main__': unittest.main()
