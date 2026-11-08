"""Scientific boundary checks for T055, without network or model calls."""
import unittest
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from src.t055 import study
from src.t055.study import fit_model,predict,selectors,PAIRS,SUBSETS
from src.t053.common import append,save,wire


class ScientificTests(unittest.TestCase):
    def test_pdf_identity_selection_not_outcomes(self):
        # Page subset labels must be rank positions, never annotation page IDs.
        self.assertEqual({tuple(v) for v in SUBSETS.values()},
                         {(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)})

    def test_constant_features_and_targets(self):
        model=fit_model([[2,3]]*5,[1]*5)
        self.assertAlmostEqual(predict(model,[2,3]),1.)
        self.assertEqual(predict(model,[200,300]),1.)

    def test_gain_can_be_negative(self):
        model=fit_model([[0],[1],[2]],[-1,-1,-1])
        self.assertAlmostEqual(predict(model,[1],(-1,1)),-1.)

    def test_strong_direct_utility_control(self):
        one=fit_model([[0],[1]],[0,1]);gain=fit_model([[0],[1]],[0,1])
        f=dict(singles=[[0],[.5],[1]],pairs={'p01':[0],'p02':[1],'p12':[.5]},
               coverage={'p01':3,'p02':2,'p12':1})
        chosen,_=selectors(f,dict(single=one,utility=one,gain=gain))
        self.assertEqual(chosen['R'],'p01');self.assertEqual(chosen['C'],'p01')
        self.assertEqual(chosen['U'],'p02');self.assertEqual(chosen['I'],'p12')
        # Arbitrary evaluation labels are not an input to selector inference.
        g=deepcopy(f);g['answer']='leaked';g['labels']={a:1 for a in PAIRS}
        self.assertEqual(selectors(f,dict(single=one,utility=one,gain=gain)),
                         selectors(g,dict(single=one,utility=one,gain=gain)))

    def test_terminal_failure_is_not_silently_repaired(self):
        with tempfile.TemporaryDirectory() as d:
            case=dict(sample_id='x',input=dict(doc_id='x.pdf',question='q'),split='train',pdf_sha256='p',seed=1)
            for index,raw in enumerate(['<answer>42</answer>','<not_answerable>Not answerable</not_answerable>',
                                        '<query_update>find more</query_update>']):
                body=dict(choices=[dict(message=dict(content=raw),finish_reason='stop')],usage=dict(prompt_tokens=2,completion_tokens=3))
                spec=wire(Path(d)/f'{index}.gz',body)
                end=dict(response=spec,status_code=200,request_id=str(index),seconds=1.)
                result=study.materialize(case,'p01','ph','fp',dict(pages=[1,2],image_sha256=['a','b']),end)
                self.assertEqual(result['execution_status'],'failed' if index==2 else 'success')

    def test_heldout_labels_cannot_change_fitted_model_or_selections(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);feature=dict(singles=[[0],[1],[2]],pairs={a:[i] for i,a in enumerate(PAIRS)},
                                    coverage={a:i for i,a in enumerate(PAIRS)})
            for i in range(64):
                append(out/'features.jsonl',dict(feature,sample_id=str(i),pdf_sha256=str(i),
                       candidates=[1,2,3],split='train' if i<40 else 'heldout'))
            for i in range(64):
                for j,a in enumerate(SUBSETS):
                    append(out/'judgments.jsonl',dict(sample_id=str(i),arm=a,score=(i+j)%2,
                           split='train' if i<40 else 'heldout'))
            with patch.object(study,'OUT',out):
                study.learn()
                first=(out/'models.json').read_bytes(),(out/'predictions.jsonl').read_bytes()
                original=[json.loads(x) for x in (out/'judgments.jsonl').read_text().splitlines()]
                for r in original:
                    if r['split']=='heldout':r['score']=1-r['score']
                (out/'judgments.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in original))
                (out/'predictions.jsonl').unlink()
                study.learn()
                self.assertEqual(first,((out/'models.json').read_bytes(),(out/'predictions.jsonl').read_bytes()))


if __name__=='__main__':unittest.main()
