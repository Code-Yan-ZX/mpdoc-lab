"""Source binding, counting scope, and execution tests for T061 reasoning."""
from __future__ import annotations

import unittest
from copy import deepcopy
from . import reasoning as r

CASE={'sample_id':'rcontract','doc_id':'test.pdf','question':'What is the difference in Acme revenue from 2020 to 2021?',
      'n_pages':5,'candidate_pages':[1,2,3,4,5],
      'summaries':{str(p):'Acme revenue table 2020 and 2021' for p in range(1,6)},
      'native_texts':{'1':'Acme revenue in 2020 was 2 USD. Revenue in 2021 was 4 USD.',
                      '2':'Acme revenue in 2020 was 2 USD.',
                      '3':'Acme revenue in 2021 was 4 USD.'}}


def operand(identifier, value, year, page=1, **extra):
    return dict(id=identifier,value=value,entity='Acme',metric='revenue',year=year,unit='USD',page=page,
        quote=CASE['native_texts'][str(page)],**extra)


def calculation(expression=None, **overrides):
    return dict(operands=[operand('a','2','2020'),operand('b','4','2021')],
                expression=expression or {'op':'sub','args':['b','a']}, **overrides)


class Fake:
    def __init__(self, extraction=None, answer='language answer'):
        self.calls=[];self.extraction=extraction;self.answer=answer
    def ask(self,case,stage,prompt,pages,max_tokens=2048,temperature=0):
        self.calls.append(dict(stage=stage,pages=pages,prompt=prompt))
        value={'answer':self.answer}
        if stage=='r6_navigation':value={'pages':[1,2],'alternatives':[1,2]}
        elif stage=='r6_navigation_second':value={'pages':[1,2]}
        elif stage.startswith('r6_read_') or stage.startswith('r7_page_'):
            value={'answer':'2 USD','page':pages[0],'quote':case['native_texts'].get(str(pages[0]),''),'observation':'observed'}
        elif stage in ('r8_extract','r9_extract'):value=self.extraction or {}
        elif stage=='r10_first':value={'answer':'2'}
        elif stage=='r10_audit':value={'answer':'4','corrections':[{'page':1,'quote':case['native_texts']['1']}]}
        return {'parsed':value,'text':'','request_id':len(self.calls),'finish_reason':'stop'}


class TypedTests(unittest.TestCase):
    def test_decimal_results_preserve_zero_and_units(self):
        for expression, expected in [({'op':'sub','args':['a','a']},'0 usd'),
            ({'op':'ratio','args':['a','b']},'0.5'),
            ({'op':'sum','args':['a','b']},'6 usd'),
            ({'op':'mean','args':['a','b']},'3 usd'),
            ({'op':'percent_change','args':['a','b']},'100%')]:
            self.assertEqual(r.compile_calculation(CASE,calculation(expression),[1,2,3]),(expected,'executed'))

    def test_numeric_token_not_substring(self):
        record=calculation()
        record['operands'][0]['quote']='Acme revenue in 2020'
        self.assertEqual(r.compile_calculation(CASE,record,[1])[1],'value_not_in_quote')
        self.assertEqual(r.numeric_tokens('2020 and USD 2,000.50; -1.2e3'),[r.Decimal('2020'),r.Decimal('2000.50'),r.Decimal('-1200')])

    def test_year_must_be_in_requested_years_and_source(self):
        record=calculation();record['operands'][0]['year']='2022'
        self.assertEqual(r.compile_calculation(CASE,record,[1])[1],'requested_year_mismatch')
        local={**CASE,'question':'What is the difference in Acme revenue?'}
        self.assertEqual(r.compile_calculation(local,record,[1])[1],'year_not_in_source_page')
        record['operands'][0]['year']=''
        self.assertEqual(r.compile_calculation(CASE,record,[1])[1],'requested_year_mismatch')

    def test_scope_and_unit_mismatches_rejected(self):
        record=calculation();record['operands'][0]['entity']='OtherCo'
        self.assertEqual(r.compile_calculation(CASE,record,[1])[1],'scope_not_in_source_page')
        record=calculation();record['operands'][0]['metric']='assets'
        self.assertEqual(r.compile_calculation(CASE,record,[1])[1],'scope_not_in_source_page')
        record=calculation();record['operands'][0]['unit']='EUR'
        self.assertEqual(r.compile_calculation(CASE,record,[1])[1],'unit_mismatch')
        record=calculation()
        for item in record['operands']:item['unit']='invented_unit'
        self.assertEqual(r.compile_calculation(CASE,record,[1])[1],'unit_not_in_source_page')

    def test_unsafe_dsl_and_excessive_exponents_rejected(self):
        for expression in ({'op':'exec','args':['a','b']},{'op':'sub','args':['a','b'],'code':'evil'},
                           {'op':'ratio','args':['a',0]}, {'op':'sub','args':['missing','b']}):
            self.assertIsNone(r.compile_calculation(CASE,calculation(expression),[1])[0])
        record=calculation();record['operands'][0]['value']='1e-999999'
        self.assertEqual(r.compile_calculation(CASE,record,[1])[1],'invalid_number')
        node={'op':'mean','args':['a']}
        for _ in range(7):node={'op':'mean','args':[node]}
        self.assertEqual(r.compile_calculation(CASE,calculation(node),[1])[1],'expression_depth')

    def test_derived_dimension_is_checked(self):
        expression={'op':'sum','args':[{'op':'ratio','args':['a','b']},'a']}
        self.assertEqual(r.compile_calculation(CASE,calculation(expression),[1])[1],'expression_unit_mismatch')
        zero_case={**CASE,'native_texts':{**CASE['native_texts'],'1':'Acme revenue 2020 was 0 USD. Acme revenue 2021 was 4 USD.'}}
        record=calculation({'op':'ratio','args':['b','a']})
        record['operands'][0].update(value='0',quote=zero_case['native_texts']['1'])
        record['operands'][1]['quote']=zero_case['native_texts']['1']
        self.assertEqual(r.compile_calculation(zero_case,record,[1])[1],'zero_denominator')


class WitnessAndScopeTests(unittest.TestCase):
    def test_witness_requires_actual_exposed_physical_source(self):
        quote=CASE['native_texts']['1']
        self.assertTrue(r.exact_witness(CASE,{'page':1,'quote':quote},[1]))
        for record in ({'page':True,'quote':quote},{'page':2,'quote':quote},{'page':1,'quote':'not in source'}, {'page':1,'quote':'2'}):
            self.assertFalse(r.exact_witness(CASE,record,[1]))

    def test_same_source_different_answer_is_not_independent_vote(self):
        quote=CASE['native_texts']['1']
        records=[dict(answer='2',page=1,quote=quote,observation='observed'),
                 dict(answer='4',page=1,quote=quote,observation='observed'),
                 dict(answer='NA',page=2,quote='nothing',observation='not_observed'),
                 dict(answer='false',page=99,quote='no source',observation='observed')]
        self.assertEqual([x['weight'] for x in r.candidate_weights(CASE,records,[1,2],True)],[2,0,0,0])
        self.assertEqual([x['weight'] for x in r.candidate_weights(CASE,records,[1,2],False)],[1,1,1,1])
        missing_first=[dict(records[0],observation='missing'),records[0]]
        self.assertEqual([x['weight'] for x in r.candidate_weights(CASE,missing_first,[1,2],True)],[0,2])
        invalid_first=[dict(records[0],page=True),records[0]]
        self.assertEqual([x['weight'] for x in r.candidate_weights(CASE,invalid_first,[1,2],True)],[0,2])

    def test_count_union_deduplicates_only_literal_names(self):
        item={'name':' Acme ','page':1,'quote':CASE['native_texts']['1']}
        items,rejected=r.union_items(CASE,[item,{**item,'name':'acme'},{'name':'OtherCo','page':1,'quote':'invented'}],[1])
        self.assertEqual(len(items),1);self.assertEqual(len(rejected),1)
        items,rejected=r.union_items(CASE,[{**item,'name':'InventedName'}],[1])
        self.assertEqual(items,[]);self.assertEqual(len(rejected),1)

    def test_document_count_does_not_become_three_page_count(self):
        case={**CASE,'question':'How many companies are listed in the document?'}
        extraction={'answer':'language answer','operation':'count','items':[{'name':'Acme','page':1,'quote':CASE['native_texts']['1']}]}
        api=Fake(extraction)
        result=r.run(case,api,'r8_union',None)
        self.assertEqual(result['answer'],'language answer')
        self.assertFalse(result['mechanism']['program_used'])
        self.assertFalse(result['mechanism']['certificate']['full_scope_certified'])
        self.assertIn('lower bound',api.calls[-1]['prompt'])
        complete={**case,'n_pages':3}
        result=r.run(complete,Fake(extraction),'r8_union',None)
        self.assertEqual(result['answer'],'1')
        self.assertTrue(result['mechanism']['program_used'])

    def test_printed_page_reference_does_not_certify_physical_scope(self):
        self.assertEqual(r.complete_enumeration_scope({**CASE,'question':'How many on page 1?'},[1])[0],False)
        self.assertEqual(r.complete_enumeration_scope({**CASE,'question':'How many on physical PDF page 1?'},[1])[0],True)

    def test_transaction_requires_nonabsence_literal_revision(self):
        quote=CASE['native_texts']['1']
        def audit(answer,quote=quote):return {'answer':answer,'corrections':[{'page':1,'quote':quote}]}
        self.assertEqual(r.transactional_revision(CASE,'2',audit('4'),[1]),('4','committed_literal_revision'))
        self.assertEqual(r.transactional_revision(CASE,'2',audit('Not answerable'),[1]),('2','absence_not_certified'))
        self.assertEqual(r.transactional_revision(CASE,'3',audit('2','Acme revenue in 2020'),[1]),('3','proposed_value_not_in_witness'))
        self.assertEqual(r.transactional_revision(CASE,'2',audit('4'),[]),('2','no_literal_correction_witness'))


class RunTests(unittest.TestCase):
    def test_all_ten_arms_are_bounded_without_case_mutation(self):
        before=deepcopy(CASE)
        for arm in r.ARMS:
            extraction=calculation() if arm.startswith('r9_') else {'answer':'language answer','operation':'none','items':[]}
            api=Fake(extraction)
            result=r.run(CASE,api,arm,None)
            self.assertIs(type(result['valid']),bool,arm)
            self.assertLessEqual(len(api.calls),6,arm)
            self.assertTrue(all(len(c['pages'])<=3 for c in api.calls),arm)
        self.assertEqual(CASE,before)

    def test_private_inputs_fail_before_model_call(self):
        for key in ('answer','truth','evidence_pages','historical_scores'):
            api=Fake()
            with self.assertRaises(ValueError):r.run({**CASE,key:'private'},api,'r7_vote',None)
            self.assertEqual(api.calls,[])

    def test_unknown_api_outcome_propagates_not_zero(self):
        class OutcomeUnknown(RuntimeError):pass
        class Failing:
            def ask(self,*a,**k):raise OutcomeUnknown('unknown paid request')
        for arm in r.ARMS:
            with self.assertRaises(OutcomeUnknown):r.run(CASE,Failing(),arm,None)

    def test_failed_extraction_never_activates_program(self):
        class Bad(Fake):
            def ask(self,*a,**k):
                result=super().ask(*a,**k)
                if k.get('max_tokens')==1536 and not a[1].endswith('final'):
                    result['finish_reason']='length'
                return result
        for arm in ('r8_union','r9_typed'):
            result=r.run(CASE,Bad(calculation()),arm,None)
            self.assertFalse(result['mechanism'].get('program_used',result['mechanism']['activated']))


if __name__=='__main__':unittest.main()
