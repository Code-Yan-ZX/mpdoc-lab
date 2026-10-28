from __future__ import annotations
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('t048_generation_audit',ROOT/'scripts/t048_generation_audit.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
from src.t048.common import wire,usage_cost


class AuditTests(unittest.TestCase):
    def fixture(self,directory):
        payload=dict(model='docmemo-model',max_tokens=16384,seed=7,stream=False,n=8,
            messages=[dict(role='user',content='synthetic')],chat_template_kwargs={'enable_thinking':False})
        request=wire(directory/'request.gz',payload)
        start=dict(event='start',request_id='93695745f94448cdbcbd16c4a4fc3703',sample_id='mmlb-1086',
            split='formal',arm='B_doclens',seed=7,n=8,request=request,payload_sha256=a.digest(payload),
            images=[],image_count=0,unix=1,plan_sha256='fixture',sdk_max_retries=0)
        body=dict(usage=dict(prompt_tokens=12,completion_tokens=90),choices=[dict(message=dict(content='answer'),finish_reason='stop') for _ in range(8)])
        end=dict(start,event='end',response=wire(directory/'response.gz',body),outcome='received',
            status_code=200,usage=body['usage'],finish_reasons=['stop']*8,choices_count=8,seconds=2.)
        case=dict(sample_id='mmlb-1086',split='formal',seed=7)
        return start,end,case

    def test_raw_candidate_count_does_not_multiply_actual_token_usage(self):
        with tempfile.TemporaryDirectory() as d:
            start,end,case=self.fixture(Path(d))
            _,cost=a.Audit('all').physical(start,end,case,new=True,ph='fixture')
            self.assertEqual(cost['calls'],1);self.assertEqual(cost['requested_candidates'],8)
            self.assertEqual(cost['generated_candidates'],8)
            self.assertEqual(cost['prompt_tokens'],12);self.assertEqual(cost['completion_tokens'],90)

    def test_old_unknown_remains_unknown_and_new_unknown_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            start,end,case=self.fixture(Path(d))
            end={k:v for k,v in end.items() if k not in ('response','status_code','finish_reasons','choices_count')}
            end.update(outcome='unknown',usage=None)
            body,cost=a.Audit('all').physical(start,end,case)
            self.assertIsNone(body);self.assertEqual(cost['unknown_usage_calls'],1);self.assertEqual(cost['calls'],1)
            with self.assertRaises(ValueError):a.Audit('all').physical(start,end,case,new=True,ph='fixture')

    def test_changed_actual_wire_and_duplicate_receipt_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            start,end,case=self.fixture(Path(d))
            with self.assertRaises(ValueError):a.index_events([start,start,end])
            with self.assertRaises(ValueError):a.index_events([start,dict(end,seed=8)])
            Path(end['response']['path']).write_bytes(b'changed')
            with self.assertRaises(ValueError):a.Audit('all').physical(start,end,case)

    def test_new_service_5xx_cannot_be_a_scored_method_failure(self):
        with tempfile.TemporaryDirectory() as d:
            start,end,case=self.fixture(Path(d))
            with self.assertRaisesRegex(ValueError,'service interruption'):
                a.Audit('all').physical(start,dict(end,status_code=500),case,new=True,ph='fixture')

    def test_native_final_cannot_be_changed_while_raw_response_is_fixed(self):
        from src.t021_revision.response import extract_final
        raw='<answer>synthetic correct answer</answer>';final=extract_final(raw,finish_reason='stop')
        result=dict(arm='B_doclens',execution_status='success',predicted_answer=final['answer'],final_extraction=final,
                    final_finish_reason='stop',pages_for_qa=[])
        trace=dict(result,raw_final_response=raw)
        starts={'one':dict(stage='doclens/002/Adjudicator')}
        bodies={'one':dict(choices=[dict(message=dict(content=raw),finish_reason='stop')])}
        a.Audit('all').terminal(result,trace,['one'],starts,bodies)
        changed=dict(result,predicted_answer='different answer')
        with self.assertRaises(ValueError):a.Audit('all').terminal(changed,trace,['one'],starts,bodies)


if __name__=='__main__':unittest.main()
