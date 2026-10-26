"""Bounded JSON programs for the T041 B/C diagnostic, entirely on CPU.

B and C share one AST, Quantity semantics, operators, formatter and limits.
B may supply numeric literals or source references; C requires references.
Source references certify only exact native-span numeric occurrences. Units
are checked against verified lexical source metadata when it is available;
model annotations remain unverified. No check here proves entity, year, row,
scope, evidence sufficiency or correctness of the requested calculation.

This is restricted program-of-thought execution with a source-binding/type
constraint package, close to PoT and GBFR. It is not an established algorithmic
contribution. No Python/eval, file, network, model or subprocess entry exists.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext, ROUND_HALF_UP
import json
import re
from typing import Mapping


OPERATORS = ('add','sub','mul','div','sum','mean','min','max','ratio_percent',
             'percent_change','count','return')
SCALE_NAMES = {'thousand':'1000','million':'1000000','billion':'1000000000',
    'trillion':'1000000000000','lakh':'100000','lakhs':'100000','lac':'100000',
    'lacs':'100000','crore':'10000000','crores':'10000000'}
SCALES = frozenset(['1', *SCALE_NAMES.values()])
DISPLAY_SCALES = {'1000':'thousand','100000':'lakh','1000000':'million',
    '10000000':'crore','1000000000':'billion','1000000000000':'trillion'}
CURRENCIES = frozenset(('$','€','£','¥','Rs','USD','EUR','GBP','JPY','INR'))
_DECIMAL = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE]([+-]?\d{1,3}))?\Z')
_NUMBER = re.compile(r'(?P<currency>[$€£¥]|Rs\.?|USD|EUR|GBP|JPY|INR)?\s*'
    r'(?P<number>\(?[+\-−–]?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+\-]?\d+)?\)?)'
    r'(?P<percent>\s*%)?(?P<scale>\s+(?:thousand|million|billion|trillion|lakh|lakhs|lac|lacs|crore|crores))?',re.I)


@dataclass(frozen=True)
class Limits:
    max_characters:int=131072
    max_nodes:int=256
    max_depth:int=24
    max_arguments:int=128
    max_number_characters:int=160
    max_decimal_exponent:int=120
    precision:int=256
    max_reason_characters:int=8192

    def __post_init__(self):
        for k,v in vars(self).items():
            if type(v)is not int or v<1:raise ValueError('Program limits must be positive integers')
        if self.precision>256 or self.max_decimal_exponent>512 or self.max_depth>64 or self.max_nodes>4096:
            raise ValueError('Program limits exceed the bounded interpreter ceilings')


class ProgramError(ValueError):
    def __init__(self,code,message):
        super().__init__(message);self.code=code


class _JSONInteger(Decimal):
    """Exact Decimal retaining the original JSON integer-token kind.

    Only literal leaves gain numeric compatibility. The marker preserves the
    existing integer-only formatter schema without accepting a JSON float2.0
    as decimal_places. It introduces no different arithmetic semantics.
    """


def need(ok,code,message):
    if not ok:raise ProgramError(code,message)


def extract_content(response,*,expected_model='docmemo-model'):
    """Extract one normal HTTP JSON completion; caller checks HTTP status first."""
    need(isinstance(response,dict)and response.get('model')==expected_model,'response_model','Unexpected response model')
    choices=response.get('choices')
    need(isinstance(choices,list)and len(choices)==1 and isinstance(choices[0],dict),'response_choices','Require one response choice')
    need(choices[0].get('finish_reason')=='stop','response_finish','Completion did not finish normally')
    message=choices[0].get('message')
    content=message.get('content')if isinstance(message,dict)else None
    need(isinstance(content,str)and bool(content.strip()),'response_content','Missing response text')
    return content


def _object(pairs):
    result={}
    for k,v in pairs:
        need(k not in result,'duplicate_json_key','Duplicate JSON object key')
        result[k]=v
    return result


def _format_spec(spec,limits=Limits()):
    if isinstance(spec,str):kind,places,scale=spec,None,Decimal(1)
    else:
        need(isinstance(spec,dict)and 'type'in spec and not set(spec)-{'type','decimal_places','display_scale'},
             'answer_format','Unknown formatting schema')
        kind,places=spec['type'],spec.get('decimal_places')
        if isinstance(places,_JSONInteger):
            need(0<=places<=12,'answer_format','Decimal places must be0..12')
            places=int(places)
        need(places is None or type(places)is int and 0<=places<=12,'answer_format','Decimal places must be0..12')
        scale=_scale(spec.get('display_scale','1'),limits)
    need(kind in ('decimal','integer','percent'),'answer_format','Unknown answer format')
    need(kind!='integer'or places in (None,0),'answer_format','Integer format cannot request fractional places')
    need(kind!='percent'or scale==1,'answer_format','Percent display cannot also use a nonidentity scale')
    return kind,places,scale


def _syntax(node,limits,depth=0,counter=None):
    counter=[0]if counter is None else counter;counter[0]+=1
    need(depth<=limits.max_depth and counter[0]<=limits.max_nodes,'ast_budget','AST depth/node budget exceeded')
    need(isinstance(node,dict),'ast_schema','Every AST node must be an object')
    leaves=set(node)&{'literal','ref'}
    if leaves:
        need(len(leaves)==1 and not set(node)-{'literal','ref','unit','scale'},'ast_schema','Malformed numeric leaf')
        key=next(iter(leaves));value=node[key]
        if key=='literal':
            need((isinstance(value,str)and bool(value))or type(value)is int or
                 isinstance(value,Decimal),'ast_schema','Literal must be decimal text or a JSON number')
            # Numeric leaves enter Decimal before any binary-float conversion.
            # The durable AST records exact strings and uses the unchanged
            # bounded decimal arithmetic path.
            if isinstance(value,Decimal)or type(value)is int:node[key]=str(value)
        else:
            need(isinstance(value,str)and bool(value),'ast_schema','Reference IDs must be nonempty strings')
        need('unit'not in node or node['unit']is None or isinstance(node['unit'],str),'ast_schema','Leaf unit must be text or null')
        need('scale'not in node or isinstance(node['scale'],str),'ast_schema','Leaf scale must be decimal text')
        return
    need(set(node)=={'op','args'}and node.get('op')in OPERATORS and isinstance(node.get('args'),list),
         'ast_schema','Unknown operator or node fields')
    op,args=node['op'],node['args'];n=len(args)
    need(n<=limits.max_arguments,'ast_budget','Operator argument budget exceeded')
    if op in ('add','sub','mul','div','ratio_percent','percent_change'):ok=n==2
    elif op=='return':ok=n==1
    elif op=='count':ok=True
    else:ok=n>=1
    need(ok,'ast_arity','Invalid operator argument count')
    if op=='count':
        need(all(isinstance(a,dict)and bool(set(a)&{'ref','literal'})for a in args),
             'ast_schema','count counts the supplied leaf occurrences, not arbitrary expressions')
    for child in args:_syntax(child,limits,depth+1,counter)


def parse_response(content,*,limits=Limits()):
    need(isinstance(content,str)and len(content)<=limits.max_characters,'output_budget','Output character budget exceeded')
    try:row=json.loads(content,object_pairs_hook=_object,parse_float=Decimal,parse_int=_JSONInteger,
        parse_constant=lambda _:(_ for _ in ()).throw(ProgramError('json_constant','Nonfinite JSON constant')))
    except (json.JSONDecodeError,RecursionError)as exc:raise ProgramError('invalid_json','Require one complete JSON object')from exc
    need(isinstance(row,dict),'output_schema','Output must be a JSON object')
    need(isinstance(row.get('reason'),str)and bool(row['reason'].strip())and
         len(row['reason'])<=limits.max_reason_characters,'output_schema','Require a bounded nonempty reason')
    if row.get('status')=='not_answerable':
        need(set(row)=={'status','reason'},'output_schema','Refusal cannot also contain a program/answer')
        return row
    need(row.get('status','answer')=='answer'and
         {'program','unit','answer_format','reason'}<=set(row)and
         not set(row)-{'status','program','unit','answer_format','reason','final_answer'},
         'output_schema','Unknown program output fields/status')
    need(row['unit']is None or isinstance(row['unit'],str),'output_schema','Top-level unit must be text or null')
    _format_spec(row['answer_format'],limits);_syntax(row['program'],limits)
    return row


def _record_value(value):
    """Keep ignored final_answer metadata JSON-safe without a float roundtrip.

    Raw completion bytes retain its original representation. This trace never
    supplies an operand or changes the program result.
    """
    if isinstance(value,Decimal):return str(value)
    if isinstance(value,list):return [_record_value(x)for x in value]
    if isinstance(value,dict):return {k:_record_value(v)for k,v in value.items()}
    return value


def _decimal(value,limits):
    need(isinstance(value,str)and 0<len(value)<=limits.max_number_characters,'numeric_value','Bounded decimal text required')
    match=_DECIMAL.fullmatch(value)
    need(match is not None,'numeric_value','Numeric text is not a decimal literal')
    need(match.group(1)is None or abs(int(match.group(1)))<=limits.max_decimal_exponent,
         'numeric_budget','Decimal exponent exceeds budget')
    number=Decimal(value)
    need(number.is_finite()and (number.is_zero()or abs(number.adjusted())<=limits.max_decimal_exponent),
         'numeric_budget','Number magnitude exceeds budget')
    need(len(number.as_tuple().digits)<=limits.precision,'numeric_budget','Numeric mantissa exceeds precision budget')
    return number


def _plain(value):
    if value.is_zero():return '0'
    text=format(value,'f')
    return text.rstrip('0').rstrip('.')if '.'in text else text


def _source_number(raw,limits):
    need(isinstance(raw,str),'source_numeric','Source numeric raw text is missing')
    match=_NUMBER.fullmatch(raw.strip())
    need(match is not None,'source_numeric','Source token is not one supported exact numeric occurrence')
    text=match.group('number').strip();negative=text.startswith('(')and text.endswith(')')
    if negative:text=text[1:-1]
    need('('not in text and ')'not in text,'source_numeric','Unbalanced accounting parentheses')
    need(not negative or not text.strip().startswith(('+','-','−','–')),
         'source_numeric','Signed accounting parentheses are ambiguous')
    number=_decimal(text.replace(',','').replace('−','-').replace('–','-').replace(' ',''),limits)
    return -number if negative else number


def _offset(record,text,raw):
    keys=('char_start','char_end','utf8_start','utf8_end')
    need(all(type(record.get(k))is int for k in keys),'source_offsets','Missing exact character/UTF8 offsets')
    a,b=record['char_start'],record['char_end']
    need(0<=a<b<=len(text)and text[a:b]==raw and record['utf8_start']==len(text[:a].encode())and
         record['utf8_end']==len(text[:b].encode()),'source_offsets','Native substring or UTF8 offsets differ')


def _unit_name(unit):
    if unit is None or unit in ('','unknown'):return None
    need(isinstance(unit,str)and len(unit)<=64,'unit_value','Unit annotation is invalid')
    if unit in ('%','percent','percentage'):return 'percent'
    if unit in CURRENCIES:return unit
    if unit.lower()in SCALE_NAMES:return None
    # Other names are retained as declared types; no physical conversion or
    # equivalence (e.g. $==USD, kg==g) is invented by this pilot.
    return unit


def _scale(value,limits):
    number=_decimal(value,limits)
    need(_plain(number)in SCALES,'scale_value','Only fixed declared unit multipliers are allowed')
    return number


def _source_units(token,limits):
    units=token.get('unit_sources')
    if units is None:units=[]if token.get('unit_source')is None else[token['unit_source']]
    need(isinstance(units,list),'source_unit','Source unit inventory must be a list')
    if token.get('unit_source')is not None:
        need(len(units)==1 and token['unit_source']==units[0],'source_unit','Source unit alias differs')
    names=[];scales=[];proofs=[]
    for source in units:
        need(isinstance(source,dict),'source_unit','Malformed source unit metadata')
        if source.get('verified')is not True:continue
        need(source.get('source_span_id')==token['span_id'],'source_unit','Unit provenance points to another span')
        raw=source.get('raw');span=token.get('span_text')
        if isinstance(span,str)and isinstance(raw,str):
            _offset(source,span,raw)
            if type(token.get('char_start'))is int:
                need(token['char_start']<=source['char_start']<source['char_end']<=token['char_end'],
                     'source_unit','Verified unit is not attached to this numeric occurrence')
        else:
            # The minimal external contract can omit offsets, but its unit
            # literal must still occur inside the exact numeric token.
            raw=source.get('unit')
            if raw in ('percent','percentage')and '%'in token['raw']:raw='%'
            elif isinstance(raw,str)and raw.lower()in SCALE_NAMES:
                found=re.search(re.escape(raw),token['raw'],flags=re.I);raw=found.group(0)if found else raw
            need(isinstance(raw,str)and raw in token['raw'],'source_unit','Unit literal is not attached to the bound numeric occurrence')
        unit=source.get('unit');need(isinstance(unit,str),'source_unit','Missing source unit')
        if unit.lower()in SCALE_NAMES:
            need(raw.strip().lower()==unit.lower(),'source_unit','Scale label is not its exact source literal')
            factor=_scale(source.get('scale'),limits)
            need(_plain(factor)==SCALE_NAMES[unit.lower()],'source_unit','Scale multiplier disagrees with its literal')
            scales.append(factor)
        else:
            name=_unit_name(unit)
            need(name is not None,'source_unit','Unknown verified unit marker')
            allowed={'%','percent','percentage'}if name=='percent'else{name,name+'.'}
            need(raw.strip()in allowed,'source_unit','Unit label differs from its literal')
            names.append(name)
            factor=_scale(source.get('scale','1'),limits)
            if factor!=1:
                need(any(word in token['raw'].lower()and _plain(factor)==number for word,number in SCALE_NAMES.items()),
                     'source_unit','Nonidentity scale has no attached source literal')
                scales.append(factor)
        proofs.append({k:source[k]for k in ('unit','scale','source_span_id')if k in source})
    need(len(set(names))<=1 and len(set(scales))<=1,'source_unit_conflict','Conflicting verified source units/scales')
    return (names[0]if names else None),(scales[0]if scales else Decimal(1)),bool(names),bool(proofs),proofs


@dataclass(frozen=True)
class Quantity:
    value:Decimal
    dimension:tuple|None=None
    semantic_unit:str|None=None
    source_verified:bool=False
    references:tuple=()
    bound_occurrences:tuple=()


def _dimension(unit):
    if unit is None:return None
    if unit=='percent':return ()
    return ((unit,1),)


def _compatible(quantities):
    known={q.dimension for q in quantities if q.dimension is not None}
    need(len(known)<=1,'unit_mismatch','Operation combines incompatible declared/verified dimensions')
    return next(iter(known))if len(known)==1 and all(q.dimension is not None for q in quantities)else None


def _combined_dimension(left,right,sign):
    if left is None or right is None:return None
    terms=dict(left)
    for name,exponent in right:terms[name]=terms.get(name,0)+sign*exponent
    return tuple(sorted((k,v)for k,v in terms.items()if v))


def _leaf(node,arm,tokens,limits,audit):
    source_name=None;source_scale=Decimal(1);name_proven=scale_proven=False;proofs=[];refs=();occurrences=()
    if 'literal'in node:
        need(arm=='B','unbound_literal','C operands must reference public source numeric IDs')
        value=_decimal(node['literal'],limits)
    else:
        ref=node['ref'];need(ref in tokens,'ref_missing','Referenced numeric token does not exist')
        token=tokens[ref]
        need(isinstance(token,dict)and isinstance(token.get('span_id'),str)and token['span_id']and
             type(token.get('page'))is int and token['page']>=1,'source_identity','Source token identity is incomplete')
        need(token.get('token_id',ref)==ref,'source_identity','Source token key/ID differs')
        value=_decimal(token.get('value'),limits)
        need(value==_source_number(token.get('raw'),limits),'source_numeric','Source numeric value differs from its raw occurrence')
        if token.get('span_text')is not None:
            need(isinstance(token['span_text'],str),'source_offsets','Span text must be native text')
            _offset(token,token['span_text'],token['raw'])
        source_name,source_scale,name_proven,scale_proven,proofs=_source_units(token,limits)
        refs=(ref,);occurrences=((token['page'],token['span_id'],token.get('char_start'),token.get('char_end'),ref),)
        audit[ref]=dict(token_id=ref,page=token['page'],span_id=token['span_id'],raw=token['raw'],value=token['value'],unit_sources=proofs)
    declared_name=_unit_name(node.get('unit'))
    unit_scale=SCALE_NAMES.get(node.get('unit','').lower())if isinstance(node.get('unit'),str)else None
    declared_scale=_scale(node.get('scale',unit_scale or '1'),limits)
    if unit_scale is not None:
        need(declared_scale==Decimal(unit_scale),'scale_value','Scale-unit name and multiplier conflict')
    if name_proven and 'unit'in node:
        need(declared_name==source_name,'unit_override','Declared unit conflicts with verified source unit')
    if scale_proven and 'scale'in node:
        need(declared_scale==source_scale,'scale_override','Declared scale conflicts with verified source scale')
    name=source_name if name_proven else declared_name
    scale=source_scale if scale_proven else declared_scale
    value=value*scale/(100 if name=='percent'else 1)
    need(value.is_finite()and (value.is_zero()or abs(value.adjusted())<=limits.max_decimal_exponent),
         'numeric_budget','Scaled source/literal exceeds numeric budget')
    return Quantity(value,_dimension(name),name,name_proven,refs,occurrences)


def _evaluate(node,arm,tokens,limits,audit):
    if 'literal'in node or 'ref'in node:return _leaf(node,arm,tokens,limits,audit)
    op=node['op'];args=[_evaluate(child,arm,tokens,limits,audit)for child in node['args']]
    vals=[q.value for q in args];refs=tuple(r for q in args for r in q.references)
    occurrences=tuple(o for q in args for o in q.bound_occurrences)
    proven=bool(args)and all(q.source_verified for q in args);unit=None;dimension=None
    if op=='return':return args[0]
    if op in ('add','sub','sum','mean','min','max','ratio_percent','percent_change'):
        dimension=_compatible(args)
    if op=='add':value=vals[0]+vals[1]
    elif op=='sub':value=vals[0]-vals[1]
    elif op=='sum':value=sum(vals,Decimal(0))
    elif op=='mean':value=sum(vals,Decimal(0))/len(vals)
    elif op=='min':value=min(vals)
    elif op=='max':value=max(vals)
    elif op=='mul':value=vals[0]*vals[1];dimension=_combined_dimension(args[0].dimension,args[1].dimension,1)
    elif op=='div':
        need(vals[1]!=0,'division_by_zero','Division denominator is zero')
        value=vals[0]/vals[1];dimension=_combined_dimension(args[0].dimension,args[1].dimension,-1)
    elif op in ('ratio_percent','percent_change'):
        need(vals[1]!=0,'division_by_zero','Percentage denominator is zero')
        value=(vals[0]if op=='ratio_percent'else vals[0]-vals[1])/vals[1]
        dimension=()if dimension is not None else None;unit='percent'
    elif op=='count':
        # Identity is not the numeric value: different equal-valued source
        # occurrences can be counted, the same occurrence cannot be duplicated.
        if arm=='C':
            unique=[o[:4]if o[2]is not None else(o[0],o[1],o[4])for o in occurrences]
            need(len(unique)==len(set(unique)),'duplicate_count_ref','count repeats the same physical numeric occurrence')
        value=Decimal(len(args));dimension=(('count',1),);unit='count';proven=False
    else:raise ProgramError('operator','Unknown operator')
    need(value.is_finite()and (value.is_zero()or abs(value.adjusted())<=limits.max_decimal_exponent),
         'numeric_budget','Operation result exceeds numeric budget')
    if unit is None and args and all(q.semantic_unit==args[0].semantic_unit for q in args)and op in ('add','sub','sum','mean','min','max'):
        unit=args[0].semantic_unit
    if unit is None and dimension is not None and len(dimension)==1 and dimension[0][1]==1:unit=dimension[0][0]
    return Quantity(value,dimension,unit,proven,refs,occurrences)


def _render(quantity,spec,limits):
    kind,places,display_scale=_format_spec(spec,limits);value=quantity.value/display_scale
    if kind=='percent':
        need(quantity.semantic_unit=='percent'or quantity.dimension==(),'percent_format',
             'Percent display requires an explicit percent quantity, ratio operator or dimensionless quotient')
        value*=100
    if kind=='integer':places=0
    if places is not None:value=value.quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP)
    text=_plain(value)
    if kind=='percent':return text+'%'
    if display_scale!=1:text+=' '+DISPLAY_SCALES[_plain(display_scale)]
    # Unverified model unit claims never become source-certified unit suffixes.
    if quantity.source_verified and quantity.semantic_unit in CURRENCIES:return text+' '+quantity.semantic_unit
    if quantity.source_verified and quantity.dimension and len(quantity.dimension)==1 and quantity.dimension[0][1]==1 and quantity.semantic_unit not in ('percent','count',None):
        return text+' '+quantity.semantic_unit
    return text


def execute_response(content,arm,tokens,*,limits=Limits()):
    """Return one normal program/refusal or a retained execution failure.

    ``technical_valid`` means JSON/output/AST syntax is complete. It stays true
    for ref/literal-binding, numeric, unit and arithmetic failures, so callers
    must not treat those as technical retry opportunities. No result uses the
    model's optional final_answer. The caller retains every formal failure0.
    """
    result=dict(status='execution_failed',technical_valid=False,predicted_answer='',answer_type=None,
        error_code=None,error=None,program=None,value=None,unit_check=None,source_refs=[],
        source_bindings=[],model_final_answer=None)
    try:
        need(arm in ('B','C'),'arm','Program interpreter accepts only B/C')
        row=parse_response(content,limits=limits);result['technical_valid']=True
        if row.get('status')=='not_answerable':
            result.update(status='not_answerable',predicted_answer='Not answerable',answer_type='not_answerable')
            return result
        result.update(program=row['program'],model_final_answer=_record_value(row.get('final_answer')))
        need(isinstance(tokens,Mapping),'source_inventory','Require the shared numeric token mapping')
        audit={}
        with localcontext()as context:
            context.prec=limits.precision;context.Emax=limits.max_decimal_exponent*2;context.Emin=-limits.max_decimal_exponent*2
            quantity=_evaluate(row['program'],arm,tokens,limits,audit)
            answer=_render(quantity,row['answer_format'],limits)
        result.update(status='normal',predicted_answer=answer,answer_type='answer',value=_plain(quantity.value),
            unit_check=dict(status='source_verified'if quantity.source_verified and quantity.dimension is not None else'unknown_or_declared_unverified',
                dimension=list(quantity.dimension)if quantity.dimension is not None else None,
                semantic_unit=quantity.semantic_unit,model_output_unit=row['unit'],
                model_output_unit_used_as_source_proof=False,entity_year_row_scope_verified=False),
            source_refs=sorted(audit),source_bindings=[audit[r]for r in sorted(audit)])
        kind,places,display_scale=_format_spec(row['answer_format'],limits)
        result['rendering']=dict(type=kind,decimal_places=places,display_scale=_plain(display_scale))
    except ProgramError as exc:result.update(error_code=exc.code,error=str(exc))
    except (DecimalException,ArithmeticError,OverflowError)as exc:result.update(error_code='arithmetic_error',error=type(exc).__name__)
    except RecursionError:result.update(error_code='ast_budget',error='AST recursion budget exceeded')
    return result
