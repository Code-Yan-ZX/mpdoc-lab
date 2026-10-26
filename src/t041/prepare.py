"""Prepare identical source views and frozen one-call T041 requests on CPU."""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T041')
OUT = ROOT / 'research/results/T041'
MODEL = Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B')

A_INSTRUCTION = '''Answer the question using the supplied document material. Images are complete physical PDF pages. The source inventory preserves extracted document wording and gives numerical references; a number occurring there does not establish the correct entity, condition, metric, time, unit or scope. Establish these before calculating. Cite physical PDF page numbers briefly. Give one concise final response inside <answer>...</answer>. If the supplied evidence cannot support an answer, give <not_answerable>Not answerable</not_answerable>. Do not request more pages. Do not output JSON, code, a scratchpad, or a long reasoning trace.'''

PROGRAM_COMMON = '''Answer the question by writing one JSON object and nothing else. Use the complete page images and exactly the same source inventory provided below. Establish entity, condition, metric, time, unit and scope before choosing operands. Source presence alone does not prove applicability. Do not change the question or invent absent information.
If evidence is insufficient, output {"status":"not_answerable","reason":"brief reason"}.
Otherwise output {"program":AST,"answer_format":"decimal|percent|integer","unit":null,"reason":"brief source/condition explanation"}. A final_answer field will be ignored; only the program is executed. To request fixed rounding, answer_format can instead be {"type":"decimal","decimal_places":2}; type can also be percent or integer (integer requires 0 places). Optional display_scale is a fixed standard multiplier: for a result in billions, {"type":"decimal","decimal_places":2,"display_scale":"1000000000"} displays canonical base units divided by one billion with an explicit scale suffix. Percent format requires display_scale 1.
AST nodes are {"op":NAME,"args":[AST,...]}. Allowed names: return (one operand), add, sub, mul, div (two operands), sum, mean, min, max (nonempty list), ratio_percent (numerator,denominator), percent_change (new,old), count (list). No Python, variables, loops, strings as answers, arbitrary constants inside operator names, or external functions.
Arithmetic uses quantities in canonical base units. A percent quantity with raw value 10 represents 0.1; answer_format percent displays a ratio as percent, so 0.1 becomes 10%. Currency scaling uses the declared multiplier. Unknown units remain unverified. Use ratio_percent for a ratio reported in percent, and percent_change for 100*(new-old)/old; both produce ratios internally. Use return for a direct lookup; do not force a calculation.
For example, applying percent_change to a new value of 120 USD and an old value of 100 USD yields 20%. Put the actual selected operands in args. Do not copy example numbers into the actual answer.
'''

B_INSTRUCTION = PROGRAM_COMMON + '''Operands may be Decimal literals encoded as nonempty decimal strings, JSON integers, or finite JSON decimal numbers. These representations use the same exact decimal arithmetic; booleans and nonfinite numbers are forbidden. For example: {"literal":"120","unit":"USD"} and {"literal":"100","unit":"USD"} in the example. Source-reference leaves {"ref":"EXACT_LISTED_TOKEN_ID"} are also allowed; literals are not required. For a source value of 10%, use {"literal":"10","unit":"percent"}; use {"literal":"10"} for an untyped ordinary number. Optional leaf scale is a fixed standard multiplier such as "1", "1000", "1000000" or "1000000000". You may use all numerical references, source positions, literal units and page images in the supplied inventory to choose and transcribe the correct numbers. Literal declarations are your interpretation, not independent source certification. A complete illustrative program is {"program":{"op":"return","args":[{"literal":"10","unit":"percent"}]},"answer_format":"percent","unit":null,"reason":"Read the percentage"}; this produces 10%, not 1000%.'''

C_INSTRUCTION = PROGRAM_COMMON + '''Every numerical operand must reference a listed numerical token: {"ref":"EXACT_TOKEN_ID"}. Replace the two example operands with the appropriate actual source token IDs. Decimal literal leaves are forbidden. Do not guess an unlisted ID. Operators supply their own mathematical constants. Source-verified units/scales cannot be contradicted. If a source unit is unknown, an optional unit/standard scale interpretation may be supplied but remains unverified. Do not treat that interpretation as proof of entity, time or scope. If necessary operands cannot be bound, explicitly report not_answerable instead of inventing references.'''


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def save_once(path, value, *, raw=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    body = value if raw else encoded(value)+b'\n'
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError('Prepared immutable artifact differs')
        return
    with path.open('xb') as stream:
        stream.write(body)


class LocalMeasurements:
    """Frozen tokenizer/Jinja and processor shape logic without loading Torch."""
    def __init__(self):
        from tokenizers import Tokenizer
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        self.tokenizer = Tokenizer.from_file(str(MODEL/'tokenizer.json'))
        self.config = json.loads((MODEL/'preprocessor_config.json').read_text())
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        def invalid(message):
            raise ValueError(message)
        env.globals['raise_exception'] = invalid
        self.template = env.from_string((MODEL/'chat_template.jinja').read_text())

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def text_tokens(self, payload):
        text = self.template.render(messages=payload['messages'], add_generation_prompt=True,
                                    enable_thinking=False, tools=None, add_vision_id=False)
        return self.count(text)

    def visual_tokens(self, height, width):
        # Exact get_number_of_image_patches/smart_resize operations in the
        # frozen installed Qwen2VL image processor; no pixel-content dependence.
        cfg = self.config; patch = cfg['patch_size']; merge = cfg['merge_size']
        factor = patch*merge
        if min(height,width) <= 0 or max(height,width)/min(height,width) > 200:
            raise ValueError('Unsupported original image aspect ratio')
        rh = round(height/factor)*factor; rw = round(width/factor)*factor
        minimum = cfg['size']['shortest_edge']; maximum = cfg['size']['longest_edge']
        if rh*rw > maximum:
            beta = math.sqrt(height*width/maximum)
            rh = max(factor, math.floor(height/beta/factor)*factor)
            rw = max(factor, math.floor(width/beta/factor)*factor)
        elif rh*rw < minimum:
            beta = math.sqrt(minimum/(height*width))
            rh = math.ceil(height*beta/factor)*factor
            rw = math.ceil(width*beta/factor)*factor
        return (rh//patch)*(rw//patch)//(merge*merge)


def material(case, measure):
    path = Path(case['native_index_path'])
    if sha(path) != case['native_index_sha256'] or sha(case['native_prompt_path']) != case['native_prompt_sha256']:
        raise ValueError('Original source index/inventory changed')
    index = json.loads(path.read_text()); text = Path(case['native_prompt_path']).read_text()
    tokens = index['tokens']; used = tokens
    truncated = False
    if measure.count(text) > 48640:
        # Select whole span blocks round-robin; render selected spans in their
        # original within-page order. Every published ref is actually exposed.
        blocks = []
        for page in index['pages']:
            by_span = defaultdict(list)
            for token in page['numeric_tokens']:
                by_span[token['span_id']].append(token)
            page_blocks = []
            for span in page['spans']:
                lines = [f"{span['span_id']} {span['text']}"]
                for token in by_span[span['span_id']]:
                    unit = ';'.join(f"{u['unit']} scale={u['scale']}" for u in token['unit_sources']) or 'unknown'
                    lines.append(f"{token['token_id']} raw={token['raw']!r} value={token['value']} unit={unit}")
                page_blocks.append(('\n'.join(lines), by_span[span['span_id']]))
            blocks.append(page_blocks)
        selected = [[] for _ in blocks]; current = 0; used = {}
        for offset in range(max(map(len, blocks), default=0)):
            for page_i, page_blocks in enumerate(blocks):
                if offset >= len(page_blocks):
                    continue
                block, numbers = page_blocks[offset]; cost = measure.count(block+'\n')
                if current+cost > 48000:
                    continue
                current += cost; selected[page_i].append(block)
                used.update({t['token_id']:t for t in numbers})
        text = '\n'.join(f"PHYSICAL PAGE {p['page_1based']}\n"+'\n'.join(blocks)
                         for p,blocks in zip(index['pages'],selected))
        truncated = True
    common = json.dumps(dict(question=case['input']['question'], doc_id=case['input']['doc_id'],
        physical_pages=case['pages_for_qa'], source_inventory=text), ensure_ascii=False, separators=(',', ':'))
    if measure.count(common) > 49152:
        raise ValueError('Common source serialization exceeds the frozen ceiling')
    projection = dict(experiment='T041',sample_id=case['sample_id'],pdf_sha256=case['pdf_sha256'],
        question_sha256=case['question_sha256'],source_index_path=str(path),source_index_sha256=sha(path),
        common_source_text_sha256=hashlib.sha256(common.encode()).hexdigest(),
        exposed_token_ids=sorted(used),tokens=used,source_truncated=truncated)
    return common,projection,bool(tokens)


def prepare():
    from src.t041 import runner, runtime, program
    receipt_path = OUT/'preparation_receipt.json'; receipt = json.loads(receipt_path.read_text())
    case_path = ART/'cases.jsonl'
    if sha(case_path) != receipt['artifacts'][str(case_path)]:
        raise ValueError('Frozen38 data preparation changed')
    cases = [json.loads(s) for s in case_path.read_text().splitlines()]
    if Counter(c['split'] for c in cases) != Counter(dev=4,interface=2,formal=32):
        raise ValueError('Fixed4+2+32 cases required')
    if any(c['prepared_status'] != 'ready' for c in cases):
        raise ValueError('Prepared failure retained; cannot declare a complete study')
    measure = LocalMeasurements(); output = ART/'reader'
    instructions = dict(A=A_INSTRUCTION,B=B_INSTRUCTION,C=C_INSTRUCTION)
    jobs = []; bindings = {str(p.resolve()):sha(p) for p in (receipt_path,case_path,OUT/'selection_receipt.json')}
    for case in cases:
        common,projection,eligible = material(case,measure)
        source_path = output/'sources'/(case['sample_id']+'.json')
        save_once(source_path,projection); bindings[str(source_path)] = sha(source_path)
        for key in ('pdf_path','native_index_path','native_prompt_path'):
            p = Path(case[key]);bindings[str(p)] = sha(p)
        rest = []; images = []
        for image in case['images']:
            p = Path(image['path']); body = p.read_bytes()
            if hashlib.sha256(body).hexdigest() != image['sha256']:
                raise ValueError('Original whole-page PNG changed')
            bindings[str(p)] = image['sha256']; page = image['page_1based']
            rest.extend([dict(type='text',text=f"Physical PDF page {page}; image size ({image['width']}, {image['height']})."),
                dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(body).decode(),detail='high'))])
            images.append(dict(page=page,width=image['width'],height=image['height'],sha256=image['sha256'],
                pdf_sha256=case['pdf_sha256'],dpi=150,visual_tokens=measure.visual_tokens(image['height'],image['width'])))
        for arm in ('A','B','C'):
            execution_arm = 'B' if arm=='C' and not eligible else arm
            payload = dict(model='docmemo-model',messages=[dict(role='user',content=[dict(type='text',
                text=instructions[execution_arm]+'\nINPUT:\n'+common)]+rest)],max_tokens=8192,
                temperature=.1,top_p=.001,seed=40001,chat_template_kwargs=dict(enable_thinking=False))
            body = encoded(payload); request_sha = hashlib.sha256(body).hexdigest()
            payload_path = output/'payloads'/(request_sha+'.json');save_once(payload_path,body,raw=True)
            bindings[str(payload_path)] = request_sha
            text_tokens = measure.text_tokens(payload); visual = sum(i['visual_tokens'] for i in images)
            budget = dict(source_text_tokens=measure.count(common),text_tokens=text_tokens,visual_tokens=visual,
                input_tokens=text_tokens+visual-len(images),output_token_ceiling=8192,image_count=len(images))
            if budget['input_tokens']+8192>131072 or visual>65536:
                raise ValueError('Retain case but stop for shared input-budget failure')
            jobs.append(dict(job_id=case['sample_id']+':'+arm,sample_id=case['sample_id'],split=case['split'],arm=arm,
                prompt_arm=execution_arm,execution_arm=execution_arm,source_binding_eligible=eligible,seed=40001,
                input=case['input'],pdf_sha256=case['pdf_sha256'],question_sha256=case['question_sha256'],
                pages_for_qa=case['pages_for_qa'],source_index_path=str(source_path),source_index_sha256=sha(source_path),
                payload_path=str(payload_path),request_sha256=request_sha,physical_request_id=request_sha,
                common_source_text_sha256=hashlib.sha256(common.encode()).hexdigest(),common_rest_sha256=digest(rest),
                image_measurements=images,budget=budget))
    sources = [Path(__file__).resolve(),Path(runner.__file__).resolve(),Path(runtime.__file__).resolve(),
               Path(program.__file__).resolve(),ROOT/'src/t041/data.py']
    manifest = dict(schema_version=1,experiment='T041',rules=runner.RULES,rules_sha256=runner.RULES_SHA256,
        instructions=instructions,prepared_manifest_path=str(output/'prepared_manifest.json'),jobs=jobs,
        source_sha256={str(p):sha(p) for p in sources},input_sha256=bindings,
        measurement_method='frozen_tokenizer_json_chat_template_and_exact_Qwen2VL_shape_logic',
        formal_logical_requests=96,dev_logical_requests=12,interface_logical_requests=6,
        physical_request_count=len({j['request_sha256'] for j in jobs}),qa_calls=0,judge_calls=0)
    runner.validate_manifest(manifest,verify_payloads=True)
    save_once(output/'prepared_manifest.json',manifest)
    result = dict(experiment='T041',status='PREPARED_ZERO_GENERATIONS',manifest_path=manifest['prepared_manifest_path'],
        manifest_sha256=sha(output/'prepared_manifest.json'),logical_requests=len(jobs),
        physical_requests=manifest['physical_request_count'],formal_binding_eligible_cases=sum(c['split']=='formal' and
            bool(json.loads(Path(c['native_index_path']).read_text())['tokens']) for c in cases),
        source_truncated_cases=[c['sample_id'] for c in cases if
            json.loads((output/'sources'/(c['sample_id']+'.json')).read_text())['source_truncated']],
        maximum_source_text_tokens=max(j['budget']['source_text_tokens'] for j in jobs),
        maximum_input_tokens=max(j['budget']['input_tokens'] for j in jobs),
        maximum_visual_tokens=max(j['budget']['visual_tokens'] for j in jobs),qa_calls=0,judge_calls=0)
    save_once(OUT/'request_preparation_receipt.json',result)
    print(json.dumps(result))


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
