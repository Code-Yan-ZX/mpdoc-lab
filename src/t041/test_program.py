"""Pure synthetic CPU tests for source-bound restricted arithmetic."""
from copy import deepcopy
import json
import unittest

from src.t041 import program as p


def leaf(value,unit=None,scale=None):
    row={'literal':str(value)}
    if unit is not None:row['unit']=unit
    if scale is not None:row['scale']=str(scale)
    return row


def ref(name,**metadata):return dict(ref=name,**metadata)
def op(name,*args):return dict(op=name,args=list(args))


def payload(ast,fmt='decimal',unit=None,**extra):
    return json.dumps(dict(program=ast,unit=unit,answer_format=fmt,reason='Synthetic arithmetic.',**extra))


def token(raw,value=None,unit=None,scale='1',name='n1',page=1):
    # Minimal externally frozen source contract, independent of data.py.
    row=dict(token_id=name,raw=raw,value=value if value is not None else raw,page=page,span_id='span-'+name)
    if unit is not None:row['unit_source']=dict(unit=unit,scale=scale,verified=True,source_span_id=row['span_id'])
    return row


def rich_tokens(text):
    # Generated string only: exercises the exact frozen producer interface.
    from src.t040.data import numeric_tokens
    chars=[dict(c=c,bbox=[float(i),0.,float(i+1),1.])for i,c in enumerate(text)]
    return {r['token_id']:r for r in numeric_tokens('p1:b0:l0:s0','p1:b0:l0',1,text,chars,text)}


class ArithmeticTests(unittest.TestCase):
    def run_ast(self,ast,fmt='decimal',arm='B',tokens=None,**kwargs):
        return p.execute_response(payload(ast,fmt,**kwargs),arm,tokens or {})

    def test_shared_operators_and_decimal_precision(self):
        examples=[(op('add',leaf('.1'),leaf('.2')),'0.3'),
            (op('sub',leaf('5'),leaf('8')),'-3'),(op('mul',leaf('3'),leaf('2.5')),'7.5'),
            (op('div',leaf('7'),leaf('2')),'3.5'),(op('sum',leaf('1'),leaf('2'),leaf('3')),'6'),
            (op('mean',leaf('1'),leaf('2')),'1.5'),(op('min',leaf('-4'),leaf('2')),'-4'),
            (op('max',leaf('2'),leaf('8')),'8'),(op('return',leaf('0')),'0'),
            (op('count',leaf('4'),leaf('4')),'2'),(op('count'),'0')]
        for ast,expected in examples:
            with self.subTest(ast=ast):
                result=self.run_ast(ast);self.assertEqual(result['status'],'normal')
                self.assertEqual(result['predicted_answer'],expected)

    def test_ref_lookup_literal_lookup_and_model_final_answer_is_never_executed(self):
        tokens={'n1':token('42')}
        a=self.run_ast(op('return',leaf('42')),final_answer='999999')
        b=self.run_ast(op('return',ref('n1')),arm='C',tokens=tokens,final_answer='999999')
        self.assertEqual(a['predicted_answer'],b['predicted_answer'])
        self.assertEqual(b['predicted_answer'],'42');self.assertEqual(b['model_final_answer'],'999999')
        self.assertEqual(b['source_refs'],['n1'])

    def test_B_and_C_percent_leaf_semantics_are_identical(self):
        source={'n1':token('10%','10','percent')}
        b=self.run_ast(op('return',leaf('10','percent')),fmt='percent')
        c=self.run_ast(op('return',ref('n1')),fmt='percent',arm='C',tokens=source)
        self.assertEqual((b['predicted_answer'],c['predicted_answer']),('10%','10%'))
        self.assertEqual((b['value'],c['value']),('0.1','0.1'))
        self.assertEqual(b['unit_check']['status'],'unknown_or_declared_unverified')
        self.assertEqual(c['unit_check']['status'],'source_verified')
        self.assertEqual(self.run_ast(op('return',ref('n1')),arm='C',tokens=source)['predicted_answer'],'0.1')

    def test_percentage_operators_builtin100_and_denominator_order(self):
        b=self.run_ast(op('ratio_percent',leaf(5),leaf(100)),fmt='percent')
        c=self.run_ast(op('percent_change',ref('new'),ref('old')),fmt='percent',arm='C',
            tokens={'new':token('120',name='new'),'old':token('100',name='old')})
        self.assertEqual(b['predicted_answer'],'5%');self.assertEqual(c['predicted_answer'],'20%')
        self.assertEqual(self.run_ast(op('percent_change',leaf(80),leaf(100)),fmt='percent')['predicted_answer'],'-20%')
        self.assertEqual(self.run_ast(op('return',leaf(10)),fmt='percent')['error_code'],'percent_format')

    def test_bounded_rounding_and_integer_output(self):
        third=op('div',leaf(1),leaf(3))
        self.assertEqual(self.run_ast(third,fmt={'type':'decimal','decimal_places':2})['predicted_answer'],'0.33')
        self.assertEqual(self.run_ast(op('return',leaf('2.5')),fmt='integer')['predicted_answer'],'3')
        self.assertEqual(self.run_ast(op('ratio_percent',leaf(1),leaf(3)),fmt={'type':'percent','decimal_places':1})['predicted_answer'],'33.3%')
        self.assertEqual(self.run_ast(op('add',leaf('1e120'),leaf('1')))['predicted_answer'],str(10**120+1))

    def test_declared_and_verified_scale_same_numeric_meaning(self):
        b=self.run_ast(op('return',leaf('2','$','1000000')))
        c_tokens=rich_tokens('$2 million')
        c=self.run_ast(op('return',ref(next(iter(c_tokens)))),arm='C',tokens=c_tokens)
        self.assertEqual((b['value'],c['value']),('2000000','2000000'))
        self.assertEqual(b['predicted_answer'],'2000000')
        self.assertEqual(c['predicted_answer'],'2000000 $')
        self.assertEqual(self.run_ast(op('return',leaf('2','million')))['value'],'2000000')

    def test_scaled_output_uses_canonical_value_and_explicit_multiplier_suffix(self):
        fmt={'type':'decimal','display_scale':'1000000000','decimal_places':2}
        b=self.run_ast(op('return',leaf('1.5','USD','1000000000')),fmt=fmt)
        source={'n1':token('USD 1.5 billion','1.5','USD','1000000000')}
        c=self.run_ast(op('return',ref('n1')),arm='C',tokens=source,fmt=fmt)
        self.assertEqual((b['value'],c['value']),('1500000000','1500000000'))
        self.assertEqual(b['predicted_answer'],'1.5 billion')
        self.assertEqual(c['predicted_answer'],'1.5 billion USD')
        self.assertEqual(c['rendering']['display_scale'],'1000000000')
        self.assertEqual(self.run_ast(op('return',leaf('1549')),fmt={'type':'decimal','display_scale':'1000','decimal_places':1})['predicted_answer'],'1.5 thousand')
        invalid=self.run_ast(op('ratio_percent',leaf(1),leaf(2)),fmt={'type':'percent','display_scale':'1000'})
        self.assertFalse(invalid['technical_valid']);self.assertEqual(invalid['status'],'execution_failed')


class BindingTests(unittest.TestCase):
    def run_c(self,ast,tokens,fmt='decimal',**extras):return p.execute_response(payload(ast,fmt,**extras),'C',tokens)

    def test_C_literal_missing_ref_and_bad_value_are_execution_failures_not_retries(self):
        for ast,tokens,code in [(leaf(2),{},'unbound_literal'),(ref('missing'),{},'ref_missing'),
                (ref('n1'),{'n1':token('2','3')},'source_numeric')]:
            with self.subTest(code=code):
                result=self.run_c(ast,tokens);self.assertTrue(result['technical_valid'])
                self.assertEqual(result['status'],'execution_failed');self.assertEqual(result['error_code'],code)
                self.assertEqual(result['predicted_answer'],'')

    def test_unknown_source_unit_does_not_fail_and_model_output_unit_is_not_proof(self):
        result=self.run_c(ref('n1'),{'n1':token('9')},unit='USD')
        self.assertEqual(result['status'],'normal');self.assertEqual(result['predicted_answer'],'9')
        self.assertEqual(result['unit_check']['status'],'unknown_or_declared_unverified')
        self.assertFalse(result['unit_check']['model_output_unit_used_as_source_proof'])
        self.assertFalse(result['unit_check']['entity_year_row_scope_verified'])

    def test_unknown_leaf_unit_hint_is_explicitly_unverified(self):
        result=self.run_c(ref('n1',unit='percent'),{'n1':token('10')},fmt='percent')
        self.assertEqual((result['status'],result['predicted_answer']),('normal','10%'))
        self.assertEqual(result['unit_check']['status'],'unknown_or_declared_unverified')

    def test_only_referenced_source_metadata_is_checked(self):
        result=self.run_c(ref('good'),{'good':token('7',name='good'),'bad':{'value':'NaN','unit_source':False}})
        self.assertEqual(result['predicted_answer'],'7')

    def test_verified_units_reject_incompatible_add_compare_and_percentage(self):
        tokens={'u':token('$2','2','$',name='u'),'e':token('€3','3','€',name='e')}
        for name in ('add','sub','sum','mean','min','max','ratio_percent','percent_change'):
            with self.subTest(name=name):
                result=self.run_c(op(name,ref('u'),ref('e')),tokens)
                self.assertTrue(result['technical_valid']);self.assertEqual(result['error_code'],'unit_mismatch')

    def test_dimension_algebra_and_missing_unit_are_conservative(self):
        tokens={'a':token('$6','6','$',name='a'),'b':token('$2','2','$',name='b'),'u':token('3',name='u')}
        ratio=self.run_c(op('div',ref('a'),ref('b')),tokens,fmt='percent')
        self.assertEqual(ratio['predicted_answer'],'300%')
        mixed=self.run_c(op('add',ref('a'),ref('u')),tokens)
        self.assertEqual(mixed['predicted_answer'],'9');self.assertIsNone(mixed['unit_check']['dimension'])
        self.assertEqual(mixed['unit_check']['status'],'unknown_or_declared_unverified')

    def test_unit_and_scale_cannot_override_verified_source(self):
        source=rich_tokens('$2 million');name=next(iter(source))
        for metadata,code in [({'unit':'€'},'unit_override'),({'scale':'1000'},'scale_override')]:
            with self.subTest(metadata=metadata):self.assertEqual(self.run_c(ref(name,**metadata),source)['error_code'],code)
        source=rich_tokens('$2');name=next(iter(source))
        self.assertEqual(self.run_c(ref(name,scale='1000'),source)['error_code'],'scale_override')

    def test_count_distinct_occurrences_not_distinct_numeric_values(self):
        source=rich_tokens('Values 7 and 7.');ids=list(source)
        result=self.run_c(op('count',*(ref(n)for n in ids)),source)
        self.assertEqual(result['predicted_answer'],'2')
        bad=self.run_c(op('count',ref(ids[0]),ref(ids[0])),source)
        self.assertEqual(bad['error_code'],'duplicate_count_ref')
        self.assertTrue(bad['technical_valid'])
        self.assertFalse(result['unit_check']['entity_year_row_scope_verified'])

    def test_exact_utf8_binding_and_tampered_numeric_offsets(self):
        source=rich_tokens('α −2.5% and €4.');ids=list(source)
        self.assertEqual(len(ids),2)
        result=self.run_c(ref(ids[0]),source,fmt='percent')
        self.assertEqual(result['predicted_answer'],'-2.5%')
        changed=deepcopy(source);changed[ids[0]]['utf8_start']+=1
        self.assertEqual(self.run_c(ref(ids[0]),changed)['error_code'],'source_offsets')

    def test_source_unit_elsewhere_in_same_span_is_not_attached_proof(self):
        source=rich_tokens('$2 and €3');ids=list(source)
        changed=deepcopy(source);changed[ids[0]]['unit_sources']=deepcopy(source[ids[1]]['unit_sources'])
        changed[ids[0]]['unit_source']=changed[ids[0]]['unit_sources'][0]
        self.assertEqual(self.run_c(ref(ids[0]),changed)['error_code'],'source_unit')

    def test_accounting_thousands_exponents_zero_and_negative_raw_values(self):
        for raw,value in [('(1,200)','-1200'),('−5','-5'),('2e3','2E+3'),('0','0')]:
            with self.subTest(raw=raw):self.assertEqual(self.run_c(ref('n1'),{'n1':token(raw,value)})['value'],p._plain(p.Decimal(value)))
        self.assertEqual(self.run_c(ref('n1'),{'n1':token('(-5)','5')})['error_code'],'source_numeric')


class FailureAndInterfaceTests(unittest.TestCase):
    def test_valid_refusal_is_distinct_from_parse_failure(self):
        normal=p.execute_response(json.dumps(dict(status='not_answerable',reason='Missing required operand.')),'C',{})
        self.assertEqual((normal['status'],normal['technical_valid'],normal['predicted_answer']),('not_answerable',True,'Not answerable'))
        bad=p.execute_response('not_answerable','C',{})
        self.assertEqual((bad['status'],bad['technical_valid'],bad['predicted_answer']),('execution_failed',False,''))
        mixed=p.execute_response(json.dumps(dict(status='not_answerable',reason='Missing.',program=leaf(1))),'C',{})
        self.assertFalse(mixed['technical_valid'])

    def test_divzero_is_valid_program_failure_without_fabricated_answer(self):
        for name in ('div','ratio_percent','percent_change'):
            result=p.execute_response(payload(op(name,leaf(4),leaf(0))),'B',{})
            self.assertTrue(result['technical_valid']);self.assertEqual(result['error_code'],'division_by_zero')
            self.assertEqual(result['predicted_answer'],'')

    def test_no_arbitrary_code_unknown_operators_or_duplicate_fields(self):
        examples=['{"program":1,"program":2,"reason":"x"}',
            payload(dict(op='__import__',args=[leaf('os')])),payload({'literal':'__import__("os").system("id")'}),
            '```json\n'+payload(leaf(1))+'\n```']
        for content in examples:
            with self.subTest(content=content):self.assertEqual(p.execute_response(content,'B',{})['status'],'execution_failed')

    def test_depth_node_numeric_and_scale_limits_fail_closed(self):
        deep=leaf(1)
        for _ in range(30):deep=op('return',deep)
        self.assertFalse(p.execute_response(payload(deep),'B',{})['technical_valid'])
        for value in ['NaN','Infinity','1e9999999999','1e121','9'*161]:
            result=p.execute_response(payload(leaf(value)),'B',{})
            self.assertTrue(result['technical_valid']);self.assertEqual(result['status'],'execution_failed')
        self.assertEqual(p.execute_response(payload(leaf(1,scale='13')),'B',{})['error_code'],'scale_value')
        large=op('mul',leaf('1e100'),leaf('1e100'))
        self.assertEqual(p.execute_response(payload(large),'B',{})['status'],'execution_failed')

    def test_malformed_ast_is_technical_failure_and_nonfinite_json_is_rejected(self):
        for ast in [1,{'ref':'x','literal':'1'},op('add',leaf(1)),op('count',op('add',leaf(1),leaf(2)))]:
            result=p.execute_response(payload(ast),'C',{})
            self.assertFalse(result['technical_valid']);self.assertEqual(result['status'],'execution_failed')
        self.assertFalse(p.execute_response('{"status":"not_answerable","reason":NaN}','B',{})['technical_valid'])

    def test_extract_content_checks_finish_model_choices_and_text(self):
        good=dict(model='docmemo-model',choices=[dict(finish_reason='stop',message=dict(content='{}'))])
        self.assertEqual(p.extract_content(good),'{}')
        for kind in ('model','choices','length','content'):
            changed=deepcopy(good)
            if kind=='model':changed['model']='other'
            elif kind=='choices':changed['choices']*=2
            elif kind=='length':changed['choices'][0]['finish_reason']='length'
            else:changed['choices'][0]['message']['content']=None
            with self.subTest(kind=kind),self.assertRaises(p.ProgramError):p.extract_content(changed)


class NumericLiteralCompatibilityTests(unittest.TestCase):
    def raw(self, ast, *, fmt='"decimal"', extra=''):
        return '{"program":'+ast+',"unit":null,"answer_format":'+fmt+',"reason":"Synthetic numeric interface."'+extra+'}'

    def test_B_string_integer_and_decimal_number_share_the_same_result(self):
        for literal in ('"10.0"', '10', '10.0', '1e1'):
            result=p.execute_response(self.raw('{"literal":'+literal+'}'),'B',{})
            with self.subTest(literal=literal):
                self.assertTrue(result['technical_valid']);self.assertEqual(result['status'],'normal')
                self.assertEqual(result['predicted_answer'],'10')
                self.assertIsInstance(result['program']['literal'],str)

    def test_numeric_decimal_operands_never_roundtrip_through_binary_float(self):
        content=self.raw('{"op":"add","args":[{"literal":0.1},{"literal":0.2}]}')
        result=p.execute_response(content,'B',{})
        self.assertEqual(result['predicted_answer'],'0.3')
        exact='0.123456789012345678901234567890123456789'
        result=p.execute_response(self.raw('{"literal":'+exact+'}'),'B',{})
        self.assertEqual(result['predicted_answer'],exact)
        self.assertEqual(result['program']['literal'],exact)
        integer='9007199254740993'
        self.assertEqual(p.execute_response(self.raw('{"literal":'+integer+'}'),'B',{})['predicted_answer'],integer)

    def test_C_rejects_every_string_or_numeric_literal_as_binding_failure(self):
        for literal in ('"10"', '10', '10.0', '1e1'):
            with self.subTest(literal=literal):
                result=p.execute_response(self.raw('{"literal":'+literal+'}'),'C',{})
                self.assertTrue(result['technical_valid'])
                self.assertEqual(result['error_code'],'unbound_literal')
                self.assertEqual(result['predicted_answer'],'')

    def test_boolean_literals_and_numeric_reference_ids_are_not_admitted(self):
        for ast in ('{"literal":true}', '{"literal":false}', '{"ref":10}', '{"ref":10.0}', '{"ref":true}'):
            with self.subTest(ast=ast):
                result=p.execute_response(self.raw(ast),'B',{})
                self.assertFalse(result['technical_valid']);self.assertEqual(result['error_code'],'ast_schema')
        result=p.execute_response(self.raw('{"ref":"n1"}'),'C',{'n1':token('10')})
        self.assertEqual(result['predicted_answer'],'10')

    def test_number_exponent_length_and_nonfinite_limits_remain_closed(self):
        for literal in ('1e121','1e-121','9'*161,'1e999999999'):
            with self.subTest(literal=literal):
                result=p.execute_response(self.raw('{"literal":'+literal+'}'),'B',{})
                self.assertTrue(result['technical_valid']);self.assertEqual(result['status'],'execution_failed')
                self.assertIn(result['error_code'],('numeric_budget','numeric_value'))
        for literal in ('NaN','Infinity','-Infinity'):
            with self.subTest(literal=literal):
                self.assertFalse(p.execute_response(self.raw('{"literal":'+literal+'}'),'B',{})['technical_valid'])

    def test_nonoperand_integer_schema_is_preserved(self):
        ast='{"op":"div","args":[{"literal":1},{"literal":3}]}'
        result=p.execute_response(self.raw(ast,fmt='{"type":"decimal","decimal_places":2}'),'B',{})
        self.assertEqual(result['predicted_answer'],'0.33')
        for places in ('2.0','2e0','true','13'):
            with self.subTest(places=places):
                result=p.execute_response(self.raw(ast,fmt='{"type":"decimal","decimal_places":'+places+'}'),'B',{})
                self.assertFalse(result['technical_valid'])
        for ast in ('{"literal":2,"scale":1000}','{"literal":2,"unit":1}'):
            self.assertFalse(p.execute_response(self.raw(ast),'B',{})['technical_valid'])

    def test_ignored_numeric_final_answer_is_json_safe_and_never_executed(self):
        extra=',"final_answer":{"value":999.1234567890123456789,"integer":9007199254740993,"nested":[0.1,true,null]}'
        result=p.execute_response(self.raw('{"literal":10.0}',extra=extra),'B',{})
        self.assertEqual(result['predicted_answer'],'10')
        self.assertEqual(result['model_final_answer']['value'],'999.1234567890123456789')
        self.assertEqual(result['model_final_answer']['integer'],'9007199254740993')
        json.dumps(result,allow_nan=False)


if __name__=='__main__':unittest.main()
