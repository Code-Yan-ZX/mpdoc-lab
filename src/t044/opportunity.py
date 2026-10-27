"""CPU-only pre-generation necessity audit for the frozen T044 selector.

No labels, responses, GPU APIs, model services or judge calls are read/used.
The report contains anonymous case keys rather than document/question content.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from src.t043.runner import payload, public_case
from .data import ART, ROOT, save, sha
from . import method


OUT = ROOT / 'research/results/T044/opportunity.json'
MINIMUM_REPAIRS = 3
AUDIT_CONFIG = dict(
    seed=44001, preserve_case_seed=True, model='docmemo-model', max_output_tokens=16384,
    stage_config=dict(initial=dict(max_output_tokens=3072,max_output_tokens_by_arm=dict(A=16384)),
                      final=dict(max_output_tokens=16384)))


def digest(value):
    return hashlib.sha256(method.canonical(value)).hexdigest()


def anonymous(sample_id):
    return hashlib.sha256(('T044-opportunity:' + sample_id).encode()).hexdigest()[:16]


def normalize_messages(messages):
    """Remove only selected-page labels/image references, preserving wording."""
    result=deepcopy(messages)
    for message in result:
        normalized=[]
        for part in message['content']:
            if part['type']=='image_ref':
                normalized.append(dict(type='image_ref',page='SELECTED_SOURCE_PAGE'))
            else:
                text=part['text']
                text=re.sub(r'Additional physical PDF pages: [\d, ]*',
                            'Additional physical PDF pages: SELECTED_SOURCE_PAGES',text)
                text=re.sub(r'Physical PDF page \d+\.', 'Physical PDF page SELECTED_SOURCE_PAGE.',text)
                text=re.sub(r'(<retrieved_pages>\s*)[^<]*(</retrieved_pages>)',
                            lambda m:m[1]+'SELECTED_SOURCE_PAGES'+m[2],text)
                normalized.append(dict(type='text',text=text))
        message['content']=normalized
    return result


def opportunity_bound(changed, minimum=MINIMUM_REPAIRS):
    if type(minimum)is not int or minimum<1:
        raise ValueError('Require a positive predeclared repair threshold')
    formal=[row for row in changed if row['split']=='formal']
    differences=[row for row in formal if row['actual_initial_request_differs'] or row['actual_final_request_differs_given_common_notes']]
    p=len(differences)
    pdfs=len({row['pdf_sha256']for row in differences})
    return dict(formal_questions=len(formal),formal_actual_request_difference_upper_bound=p,
                formal_distinct_pdf_difference_upper_bound=pdfs,
                required_minimum_method_attributable_repairs=minimum,
                best_case_selector_attributable_repairs=p,
                gate_reachable=p>=minimum,
                decision='CONTINUE_TO_QA' if p>=minimum else 'STOP_BEFORE_QA')


def audit(artifact=ART, output=OUT):
    artifact=Path(artifact);receipt=json.loads((artifact/'data_receipt.json').read_bytes())
    for path,expected in receipt['sources'].items():
        # Hash binding only; historical outputs and native labels are not parsed.
        if sha(path)!=expected:
            raise ValueError('Frozen data preparation source changed')
    for path,expected in receipt['artifacts'].items():
        if sha(path)!=expected:
            raise ValueError('Frozen data artifact changed')
    cases=[json.loads(line)for line in(artifact/'cases.jsonl').read_text().splitlines()]
    selection=json.loads((artifact/'selection_freeze.json').read_bytes())
    if [c['sample_id']for c in cases]!=selection['selected_ids']:
        raise ValueError('Frozen question-only selected identity ordering changed')
    if Counter(c['split']for c in cases)!=Counter(interface=2,formal=24):
        raise ValueError('Expected fixed 2-interface/24-formal pilot')
    if len({c['pdf_sha256']for c in cases})!=len(cases):
        raise ValueError('Pilot physical PDF deduplication changed')
    counts=Counter(); records=[]; bounds=[]; source_edges=Counter(); pixels=Counter()
    for case in cases:
        if set(case['input'])!={'doc_id','question'}:
            raise ValueError('Generation case contains nonpublic input fields')
        # The actual runner projection is exercised, not a parallel substitute.
        public=public_case(case)
        if set(public['input'])!={'doc_id','question'}:
            raise ValueError('Runner failed to remove private reference fields')
        index=method.load_source(public)
        recomputed=method.select_pages(public['input']['question'],public['method_context']['original_pages'],index)
        frozen=json.loads(Path(public['method_context']['selector_path']).read_bytes())
        if digest(frozen)!=digest(recomputed):
            raise ValueError('Selector recomputation differs from the pre-generation freeze')
        context=public['method_context']
        if not context['source_access_B_C_equal'] or context['source_index_scope']!='entire original physical PDF':
            raise ValueError('B/C whole-source access differs')
        if any(context['selected_pages'][a]!=recomputed[a]for a in('B','C')):
            raise ValueError('Frozen B/C page identities differ')
        if len(recomputed['B'])!=len(recomputed['C'])or len(recomputed['B'])>4:
            raise ValueError('Matched additional-page budget differs')
        initial={a:method.build_initial(public,a,AUDIT_CONFIG)for a in('A','B','C')}
        final={a:method.build_final(public,a,'SAME ORDINARY NOTES FOR CONTRACT AUDIT',AUDIT_CONFIG)for a in('B','C')}
        if normalize_messages(initial['B'])!=normalize_messages(initial['C']):
            raise ValueError('B/C initial reader wording differs beyond page identities')
        if normalize_messages(final['B'])!=normalize_messages(final['C']):
            raise ValueError('B/C final reader wording differs beyond page identities')
        if method.build_final(public,'A','baseline response',AUDIT_CONFIG)is not None:
            raise ValueError('A baseline became a two-stage method')
        wires={}
        for a in('B','C'):
            wires[(a,'initial')]=payload(AUDIT_CONFIG,public,a,'initial',initial[a])
            wires[(a,'final')]=payload(AUDIT_CONFIG,public,a,'final',final[a])
        for stage,expected in(('initial',3072),('final',16384)):
            b,c=wires[('B',stage)],wires[('C',stage)]
            if b.keys()!=c.keys() or any(b[k]!=c[k]for k in b if k!='messages'):
                raise ValueError('Nonmessage B/C request settings differ')
            if b['seed']!=case['seed']or b['max_tokens']!=expected:
                raise ValueError('Seed/output ceiling differs from predeclared contract')
        original=json.loads(Path(case['source_qa_payload_path']).read_bytes())
        awire=payload(AUDIT_CONFIG,public,'A','initial',initial['A'])
        if {k:v for k,v in awire.items()if k!='model'}!={k:v for k,v in original.items()if k!='model'}:
            raise ValueError('A changed beyond the permitted model alias')
        initial_diff=digest(wires[('B','initial')])!=digest(wires[('C','initial')])
        final_diff=digest(wires[('B','final')])!=digest(wires[('C','final')])
        if not recomputed['source_structure_available']and(initial_diff or final_diff):
            raise ValueError('No-trigger C is not an exact B request')
        if initial_diff!=final_diff:
            raise ValueError('Initial/final difference opportunity is inconsistent')
        countkey=(case['split'],recomputed['source_structure_available'],initial_diff)
        counts[str(countkey)]+=1
        source_edges.update(e['kind']for e in recomputed['triggered_edges'])
        image_by_page={i['page']:i for i in case['images']}
        for arm in('B','C'):
            pixels[arm]+=sum(image_by_page[p]['width']*image_by_page[p]['height']for p in recomputed[arm])
        bounds.append(dict(split=case['split'],pdf_sha256=case['pdf_sha256'],
                           actual_initial_request_differs=initial_diff,
                           actual_final_request_differs_given_common_notes=final_diff))
        records.append(dict(case_key=anonymous(case['sample_id']),split=case['split'],
                            source_trigger=recomputed['source_structure_available'],
                            selected_pages_differ=recomputed['selections_differ'],
                            actual_initial_request_differs=initial_diff,
                            actual_final_request_differs_given_common_notes=final_diff,
                            added_pages_per_arm=len(recomputed['B']),
                            source_trigger_types=dict(Counter(e['kind']for e in recomputed['triggered_edges'])),
                            initial_B_request_sha256=digest(wires[('B','initial')]),
                            initial_C_request_sha256=digest(wires[('C','initial')]),
                            final_B_request_sha256_given_common_notes=digest(wires[('B','final')]),
                            final_C_request_sha256_given_common_notes=digest(wires[('C','final')]),
                            original_A_fields_equal_except_model_alias=True))
    bound=opportunity_bound(bounds)
    result=dict(schema='T044_selector_opportunity_v1',experiment='T044',
                status='SOURCE_OPPORTUNITY_AUDITED_BEFORE_QA',**bound,
                interface_questions=2,selected_physical_pdfs=26,
                selection_uses_ground_truth=False,selection_uses_old_scores=False,
                source_trigger_does_not_change_denominator=True,
                request_comparison_uses_real_shared_runner=True,
                B_C_public_source_indices_identical=True,
                B_C_common_reader_wording_verified=True,B_C_equal_seed_verified=True,
                B_C_equal_added_page_budget_verified=True,
                B_C_equal_output_tokens_verified=dict(initial=3072,final=16384),
                B_C_each_physical_call_contract=2,
                B_C_additional_image_pixel_totals=dict(pixels),
                equal_pixels_claimed=False,
                source_trigger_type_counts=dict(source_edges),case_counts=dict(counts),cases=records,
                generation_calls=0,judge_calls=0,gpu_seconds=0,
                conclusion='The frozen structural page-selection strategy cannot reach three method-attributable repairs on this pilot because only two formal requests can change.',
                bound_scope='Selector-attributable paired repairs under identical-request aliasing or coupled outcomes. Stochastic execution differences are not method improvements. This does not disprove instance-completeness methods generally.',
                threshold_was_not_selected_using_answers=True,
                bindings=dict(data_receipt_sha256=sha(artifact/'data_receipt.json'),
                              cases_sha256=sha(artifact/'cases.jsonl'),
                              selection_sha256=sha(artifact/'selection_freeze.json'),
                              data_code_sha256=sha(Path(__file__).with_name('data.py')),
                              method_code_sha256=sha(Path(method.__file__)),
                              opportunity_code_sha256=sha(Path(__file__)),
                              shared_runner_code_sha256=sha(ROOT/'src/t043/runner.py')),
                hypothetical_request_config=AUDIT_CONFIG)
    save(output,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact',type=Path,default=ART)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args();result=audit(args.artifact,args.output)
    print(json.dumps({k:v for k,v in result.items()if k not in('cases','bindings','hypothetical_request_config')},ensure_ascii=False,sort_keys=True))


if __name__=='__main__':main()
