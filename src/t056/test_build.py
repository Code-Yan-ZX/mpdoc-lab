"""Evidence integrity checks for relation-only interventions."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC=importlib.util.spec_from_file_location('t056_build',Path(__file__).resolve().parents[2]/'scripts/t056_build.py')
build=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(build)

class SourceGraphTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.art=Path(self.temp.name);(self.art/'annotations').mkdir()
        self.case=dict(sample_id='test-pdf')
        self.packet=dict(pages=[dict(page=1,width=100,height=100,words=[
            dict(id='p1w0',text='Year',bbox=[5,5,20,15]),
            dict(id='p1w1',text='27',bbox=[5,25,15,35]),
            dict(id='p1w2',text='25',bbox=[40,25,50,35]),
            dict(id='p1w3',text='outside',bbox=[80,80,90,90])])])
        self.annotation=dict(sample_id='test-pdf',status='certified',reason='PRIVATE rationale never enters prompt',
            objects=[dict(page=1,bbox=[0,0,60,60],manual_nodes=[dict(id='manual',text='Metric',bbox=[35,5,55,15])],
             edges=[dict(relation='column_header_of',labels=['p1w0'],values=['p1w1']),
                    dict(relation='column_header_of',labels=['manual'],values=['p1w2'])])])

    def graph(self,a=None,status='approved'):
        a=a or self.annotation;p=self.art/'annotations/test-pdf.json';p.write_text(json.dumps(a))
        review=dict(sample_id='test-pdf',annotation_sha256=build.sha(p),status=status)
        with patch.object(build,'ART',self.art):return build.source_graph(self.case,self.packet,a,review)

    def test_all_competing_nodes_retained_and_private_notes_excluded(self):
        nodes,edges,meta=self.graph()
        self.assertEqual({n['text'] for n in nodes},{'Year','Metric','27','25'})
        self.assertEqual(meta['origins'],dict(native=3,manual=1))
        self.assertEqual(len({n['id'] for n in nodes}),4)
        self.assertEqual([n['id'] for n in nodes],sorted(n['id'] for n in nodes))
        for e in edges:self.assertTrue(set(e['labels']+e['values']) <= {n['id'] for n in nodes})
        self.assertNotIn('PRIVATE',build.supplement(nodes,edges))
        b=json.loads(build.supplement(nodes,[]).split('\n',1)[1])
        c=json.loads(build.supplement(nodes,edges).split('\n',1)[1])
        self.assertEqual(b['nodes'],c['nodes']);self.assertNotEqual(b['relations'],c['relations'])

    def test_rejected_or_unknown_annotation_is_exact_empty_fallback(self):
        self.assertEqual(self.graph(status='reject')[:2],([],[]))
        a=copy.deepcopy(self.annotation);a['status']='unknown'
        nodes,edges,_=self.graph(a);self.assertEqual(build.supplement(nodes,edges),'')

    def test_outside_source_or_freeform_answer_field_is_rejected(self):
        for field,value in [('labels',['p1w3']),('answer','27')]:
            a=copy.deepcopy(self.annotation);a['objects'][0]['edges'][0][field]=value
            with self.assertRaises(ValueError):self.graph(a)
        a=copy.deepcopy(self.annotation);a['objects'][0]['manual_nodes'][0]['bbox']=[0,0,101,9]
        with self.assertRaises(ValueError):self.graph(a)

    def test_geometry_does_not_access_oracle_edges(self):
        nodes,edges,_=self.graph();before=copy.deepcopy(nodes)
        g=build.geometric_edges(nodes)
        self.assertEqual(nodes,before)
        self.assertTrue(g)
        for e in g:self.assertTrue(set(e['labels']+e['values']) <= {n['id'] for n in nodes})

if __name__=='__main__':unittest.main()
