"""CPU-only, question-blind-to-labels source preparation for the T039 data gate.

Source PDFs and dataset text/answers remain artifact-side. This module owns only
identity, fixed question selection, and official-label transfer after selection.
It never imports inference, reads model predictions, or certifies evidence pairs.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from src.t037.data import (duplicate_identity, normalize, sha256, sketch,
                           visual_fingerprints, write_json, write_jsonl)

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T039')
OUT = ROOT/'research/results/T039'
SOURCE_ART = Path('/home/yzx/doct/artifacts/T037')
METADATA_NAME = 'LongDocURL_public_with_subtask_category.jsonl'
SOURCE_REVISION = '5c96dbe9055f0382f207228d0f84b77206b6bcb6'
SOURCE_METADATA_SHA256 = 'cf4497a6067f80cb915b1d6fe5d1a4ecd43fc99b35e9536a3f6594dcd224725f'
SEED = 3901
PUBLIC_METADATA_KEYS = ('question_id','doc_no','question','question_type','task_tag','total_pages')
FORBIDDEN_SELECTION_KEYS = frozenset(('answer','answer_format','evidence_pages','detailed_evidences',
                                    'start_end_idx','images','prediction','correctness'))
DOC_NUMBER = re.compile(r'"doc_no"\s*:\s*(?:"([^"\\]+)"|([0-9]+))')


YEAR_PATTERN = r'\b(?:19|20)\d{2}\b'
METRIC_PATTERN = r'\b(?:revenue|income|profit|rate|percentage|percent|amount|number|total|count|cost|price|value|ratio|population|expenditure|assets|liabilities|employees|staff|sales|share|dividend|margin|output|return|capital|budget)\b'
INTERROGATIVE_PATTERN = r'\b(?:how many|how much|what (?:is|was|were|are)|what percentage|what percent|which (?:company|organization|country|year|month|date|value|number))\b'
MULTIPLE_PATTERN = r'\b(?:list|all|each|compare|comparison|difference|differences|sum|average|calculate|increase|decrease|growth|change|maximum|minimum|highest|lowest|largest|smallest|between)\b'
QUESTION_ONLY_RUBRIC = (
    'Ask for one factual scalar, name, date, or proportion; no calculation, enumeration, multiple-item comparison or explanation. '
    'The question explicitly names its target subject (organization/country/project or a well-defined population/business object) '
    'and an exact time, metric or scope condition. If single-value demand or subject cannot be established from the question alone, reject as ineligible/unknown. '
    'Never inspect answer, evidence annotation or PDF to decide eligibility. Freeze every decision before identity selection and label transfer.')



def deadline_guard():
    import math,time
    path=OUT/'study_start.json'
    if not path.exists():raise ValueError('Frozen original one-day data-stage deadline is required')
    budget=json.loads(path.read_text());start=budget.get('start_unix');deadline=budget.get('deadline_unix')
    if (type(start) not in (int,float) or type(deadline) not in (int,float)
            or not math.isfinite(start) or not math.isfinite(deadline) or abs(deadline-start-86400)>.01):
        raise ValueError('T039 data gate must retain its original24-hour absolute deadline')
    if time.time()>=deadline:raise RuntimeError('T039 one-day data-stage deadline reached; do not relax rules')
    return deadline


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def value_sha256(value):
    """Bind the native JSON type as well as value (7 differs from \"7\")."""
    return hashlib.sha256(canonical(value)).hexdigest()


def rank_key(question_id, seed=SEED):
    return hashlib.sha256(f'{seed}|{question_id}'.encode()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def source_doc_number(line):
    """Read the public physical document identifier before decoding any labels."""
    found=DOC_NUMBER.search(line)
    if not found:
        raise ValueError('Official metadata has no safely readable doc_no')
    return next(value for value in found.groups() if value is not None)


def t037_excluded_docs(manifest=SOURCE_ART/'data_manifest.jsonl'):
    records=jsonl(manifest)
    docs={str(row['doc_id']).removesuffix('.pdf') for row in records}
    if len(records)!=50 or len(docs)!=50 or len({row['pdf_sha256'] for row in records})!=50:
        raise ValueError('Expected all50 distinct T037 PDFs, including48+2, in exclusion source')
    return docs


def public_metadata(path, excluded_docs, *, expected_sha256=SOURCE_METADATA_SHA256):
    """Never decode a T037-excluded row; export only permitted public fields.

    Parsing nonexcluded official rows is a mechanical transfer; eligibility and
    selection receive only the projected dictionary, never answer/evidence data.
    """
    path=Path(path)
    if expected_sha256 is not None and sha256(path)!=expected_sha256:
        raise ValueError('Pinned official metadata bytes differ')
    records=[];excluded=[];seen=set();total=0
    with path.open() as source:
        for line in source:
            if not line.strip():continue
            total+=1
            doc=source_doc_number(line)
            if doc in excluded_docs:
                # No JSON decoding, answer/evidence access, or serialization.
                excluded.append(doc)
                continue
            full=json.loads(line)
            public={key:full[key] for key in PUBLIC_METADATA_KEYS}
            if FORBIDDEN_SELECTION_KEYS.intersection(public):
                raise AssertionError('Label leaked into public selection projection')
            qid=public['question_id']
            if not isinstance(qid,str) or not qid or qid in seen:
                raise ValueError('Missing or duplicate official question ID')
            if not isinstance(public['question'],str) or not public['question'].strip():
                raise ValueError('Missing natural question')
            if str(public['doc_no'])!=doc:
                raise ValueError('Raw/public document identifiers disagree')
            seen.add(qid);records.append(public)
    return records,dict(total_questions=total,excluded_t037_questions=len(excluded),
                        excluded_t037_doc_ids=len(set(excluded)),remaining_questions=len(records),
                        remaining_doc_ids=len({str(row['doc_no']) for row in records}))


def validate_conditions(question, conditions):
    """Conditions certify only their occurrence in the question, not the PDF."""
    if not isinstance(conditions,list) or not conditions:
        raise ValueError('Question eligibility requires explicit condition spans')
    allowed={'entity','year','metric','scope'}
    for item in conditions:
        if not isinstance(item,dict) or item.get('type') not in allowed:
            raise ValueError('Unknown eligibility condition kind')
        start,end=item.get('start'),item.get('end')
        if (type(start) is not int or type(end) is not int or not 0<=start<end<=len(question)
                or question[start:end]!=item.get('text')):
            raise ValueError('Condition must bind an exact nonempty question span')
    return conditions


def fixed_selection(public_rows, eligibility, identities, *, maximum=80, per_pdf=2, seed=SEED):
    """Pure fixed selector. Call only after root freezes the eligibility rule.

    All eligibility decisions are question-only and completed before this call.
    Identity records may exclude unavailable/duplicate documents, never semantic
    mining failures. Labels, source bodies and prediction fields are rejected.
    """
    if maximum!=80 or per_pdf!=2:
        raise ValueError('T039 fixed gate uses80 maximum questions and2 per physical PDF')
    chosen=[];counts=Counter();decisions=[]
    for row in sorted(public_rows,key=lambda r:(rank_key(r['question_id'],seed),r['question_id'])):
        if set(row)-set(PUBLIC_METADATA_KEYS):
            raise ValueError('Selection received nonpublic or unregistered fields')
        qid=row['question_id'];decision=eligibility[qid]
        if type(decision.get('eligible')) is not bool or not isinstance(decision.get('reason'),str):
            raise ValueError('Every public candidate needs an explicit question-only eligibility decision')
        if decision['eligible']:
            validate_conditions(row['question'],decision.get('explicit_conditions'))
        reason='question_ineligible'
        if decision['eligible']:
            identity=identities[str(row['doc_no'])]
            if identity.get('status')!='accepted':reason='identity_or_availability_exclusion'
            elif counts[identity['sha256']]>=per_pdf:reason='physical_pdf_question_cap'
            elif len(chosen)>=maximum:reason='fixed_question_limit'
            else:
                reason='selected';counts[identity['sha256']]+=1
                chosen.append(dict(row,identity=identity,eligibility=decision,
                                   selection_rank=rank_key(qid,seed)))
        decisions.append(dict(question_id=qid,doc_no=str(row['doc_no']),reason=reason,
                              selection_rank=rank_key(qid,seed)))
    return chosen,decisions



def lexical_prescreen(row):
    q=row['question']
    if row['question_type']!='extract':return False,'question_type_not_extract'
    if not re.search(YEAR_PATTERN+'|'+METRIC_PATTERN,q,re.I):return False,'no_year_or_metric_literal'
    if not re.search(INTERROGATIVE_PATTERN,q,re.I):return False,'not_registered_single_value_interrogative'
    if re.search(MULTIPLE_PATTERN,q,re.I):return False,'registered_multiple_or_calculation_phrase'
    return True,'question_only_manual_review_pending'


def inventory():
    """Create only the approved question-only review table, not a cohort."""
    deadline_guard()
    metadata=SOURCE_ART/'official'/METADATA_NAME
    records,counts=public_metadata(metadata,t037_excluded_docs())
    projection=ART/'public_metadata_projection.jsonl'
    if projection.exists() and jsonl(projection)!=records:raise ValueError('Pinned public projection changed')
    write_jsonl(projection,records)
    table=[];reason_counts=Counter()
    for row in records:
        passing,reason=lexical_prescreen(row);reason_counts[reason]+=1
        if passing:
            table.append(dict(row,question_sha256=value_sha256(row['question']),
                              eligibility=dict(eligible=None,reason='PENDING_QUESTION_ONLY_REVIEW',
                                               explicit_conditions=[])))
    table.sort(key=lambda row:row['question_id'])
    destination=ART/'question_review_table.jsonl'
    if destination.exists() and jsonl(destination)!=table:
        raise ValueError('Question review table already exists with different contents; preserve it')
    write_jsonl(destination,table)
    receipt=dict(status='PRESELECTION_ONLY_NO_COHORT',**counts,
                 lexical_prescreen_questions=len(table),
                 lexical_prescreen_doc_ids=len({str(row['doc_no']) for row in table}),
                 reason_counts=dict(reason_counts),question_only_rubric=QUESTION_ONLY_RUBRIC,
                 patterns=dict(year=YEAR_PATTERN,metric=METRIC_PATTERN,
                               interrogative=INTERROGATIVE_PATTERN,multiple=MULTIPLE_PATTERN),
                 source=dict(dataset='dengchao/LongDocURL',revision=SOURCE_REVISION,
                             metadata_path=str(metadata),metadata_sha256=sha256(metadata),
                             pdf_cache=str(SOURCE_ART/'documents'),pdf_files=len(list((SOURCE_ART/'documents').glob('*.pdf')))),
                 public_projection=dict(path=str(projection),sha256=sha256(projection)),
                 review_table=dict(path=str(destination),sha256=sha256(destination)),
                 cohort_selected=False,labels_opened=False,model_calls=0,qa_calls=0,training_calls=0)
    write_json(OUT/'preselection_inventory.json',receipt)
    return receipt


def fingerprint_pdf(path, cache_root=ART/'fingerprints'):
    """Same registered T037 identity recipe; independent T039 cache only."""
    import pymupdf
    path=Path(path);pdf_sha=sha256(path);cache=Path(cache_root)/(pdf_sha+'.json')
    if cache.exists():
        value=json.loads(cache.read_text())
        if value.get('sha256')!=pdf_sha or 'visual_pages' not in value:
            raise ValueError('Incomplete or mismatched T039 identity fingerprint')
        return dict(value,path=str(path))
    with pymupdf.open(path) as document:
        page_text=[normalize(page.get_text(sort=True)) for page in document]
        raw_first=document[0].get_text(sort=True) if len(document) else ''
        titles=sorted({s for s in (normalize(document.metadata.get('title','')),
                                  normalize(' '.join(raw_first.splitlines()[:8]))) if len(s.split())>=4})
        pages=[dict(page=i+1,words=len(t.split()),normalized_sha256=hashlib.sha256(t.encode()).hexdigest(),
                    sketch=sketch(t,64)) for i,t in enumerate(page_text)]
        body='\n'.join(page_text)
        value=dict(path=str(path),sha256=pdf_sha,pages=len(document),titles=titles,
                   normalized_body_sha256=hashlib.sha256(body.encode()).hexdigest(),body_sketch=sketch(body,512),
                   page_fingerprints=pages,extracted_words=sum(p['words'] for p in pages),
                   text_pages=sum(p['words']>=10 for p in pages),visual_pages=visual_fingerprints(document),
                   fingerprint_version='nfkc-casefold-word5-bottomk-visual-v2')
    write_json(cache,value)
    return value


def reference_identities(*, exclude_fingerprint_only=False):
    """Bind every prior natural PDF without opening any old answer labels."""
    source=ROOT/'research/results/T037'
    prior=json.loads((source/'data_prior_identity.json').read_text())
    references=[];seen=set();receipt=[]
    for entry in prior:
        path=Path(entry['path']);fp=Path(entry['fingerprint_path'])
        if sha256(path)!=entry['sha256'] or sha256(fp)!=entry['fingerprint_sha256']:
            raise ValueError('Old MMLongBench identity source changed')
        value=json.loads(fp.read_text())
        if value['sha256'] not in seen:
            seen.add(value['sha256']);references.append(dict(value,path=str(path)))
            receipt.append(dict(group='old_MMLongBench',path=str(path),sha256=value['sha256'],
                                fingerprint_path=str(fp),fingerprint_sha256=sha256(fp)))
    if len(references)!=132:raise ValueError('Expected132 old physical MMLongBench PDFs')
    chosen=jsonl(SOURCE_ART/'data_manifest.jsonl')
    for entry in chosen:
        path=Path(entry['pdf_path']);fp=Path(entry['identity_fingerprint_path'])
        if sha256(path)!=entry['pdf_sha256'] or sha256(fp)!=entry['identity_fingerprint_sha256']:
            raise ValueError('T037 selected PDF/fingerprint changed')
        value=json.loads(fp.read_text())
        if value['sha256'] in seen:raise ValueError('T037 exclusion source is not disjoint')
        seen.add(value['sha256']);references.append(dict(value,path=str(path)))
        receipt.append(dict(group='T037_formal48_interface2',path=str(path),sha256=value['sha256'],
                            fingerprint_path=str(fp),fingerprint_sha256=sha256(fp)))
    fingerprint_only=[]
    for fp in sorted((SOURCE_ART/'fingerprints').glob('*.json')):
        value=json.loads(fp.read_text());path=Path(value['path'])
        if path.parent!=SOURCE_ART/'documents' or value['sha256'] in seen:continue
        if sha256(path)!=value['sha256']:raise ValueError('Prior fingerprint-only physical bytes changed')
        item=dict(group='T037_machine_identity_only',path=str(path),sha256=value['sha256'],
                  fingerprint_path=str(fp),fingerprint_sha256=sha256(fp),
                  semantic_development_exposure=False,excluded=exclude_fingerprint_only)
        fingerprint_only.append(item)
        if exclude_fingerprint_only:
            seen.add(value['sha256']);references.append(dict(value,path=str(path)));receipt.append(item)
    write_json(OUT/'prior_identity_references.json',dict(references=receipt,
               natural_reference_pdfs=len(references),fingerprint_only_history=fingerprint_only,
               exclude_fingerprint_only=exclude_fingerprint_only,
               scope='All old132 physical MMLongBench PDFs cover prior natural QA development; T03750 excluded in full. No old labels read.'))
    return references


def check_source_archive(paths):
    """Rebind candidate PDF bytes to the official full release, CPU only."""
    import tarfile,time
    from src.t037.data import PDF_ARCHIVE_SHA256,PDF_ARCHIVE_SIZE
    began=time.monotonic();archive=SOURCE_ART/'official/pdf_files.tar.gz'
    if archive.stat().st_size!=PDF_ARCHIVE_SIZE or sha256(archive)!=PDF_ARCHIVE_SHA256:
        raise ValueError('Pinned official PDF release archive changed')
    paths={Path(path).name:Path(path) for path in paths};found={}
    with tarfile.open(archive,'r|gz') as package:
        for member in package:
            name=Path(member.name).name
            if not member.isfile() or name not in paths:continue
            if name in found:raise ValueError('Official archive basename collision')
            stream=package.extractfile(member);assert stream is not None
            digest=hashlib.sha256()
            with stream:
                for chunk in iter(lambda:stream.read(4*1024*1024),b''):digest.update(chunk)
            expected=digest.hexdigest()
            if sha256(paths[name])!=expected:raise ValueError('Cached PDF differs from pinned archive member')
            found[name]=dict(member=member.name,bytes=member.size,sha256=expected)
    if set(found)!=set(paths):raise ValueError('Candidate PDF is missing from pinned official release')
    receipt=dict(status='PASS',archive_path=str(archive),archive_sha256=PDF_ARCHIVE_SHA256,
                 pdfs=len(found),members=found,seconds=time.monotonic()-began,
                 qa_calls=0,training_calls=0)
    write_json(OUT/'source_archive_binding.json',receipt)
    return receipt


def identity_inventory(*, exclude_fingerprint_only=False, workers=8):
    """No answer/evidence input; availability/content identity exclusions only."""
    from concurrent.futures import ThreadPoolExecutor
    import time
    began=time.monotonic();deadline_guard()
    review=json.loads((OUT/'question_eligibility_freeze.json').read_text())
    path=Path(review['eligibility_path'])
    if sha256(path)!=review['eligibility_sha256']:raise ValueError('Frozen question eligibility changed')
    eligibility={r['question_id']:r['eligibility'] for r in jsonl(path)}
    public,counts=public_metadata(SOURCE_ART/'official'/METADATA_NAME,t037_excluded_docs())
    candidates=[r for r in public if r['question_id'] in eligibility and eligibility[r['question_id']]['eligible']]
    doc_order={}
    for row in candidates:
        key=str(row['doc_no']);doc_order[key]=min(doc_order.get(key,'f'*64),rank_key(row['question_id']))
    docs=sorted(doc_order,key=lambda key:(doc_order[key],key))
    pdf_paths={doc:SOURCE_ART/'documents'/(doc+'.pdf') for doc in docs}
    references=reference_identities(exclude_fingerprint_only=exclude_fingerprint_only)
    present=[p for p in pdf_paths.values() if p.exists()]
    archive_receipt=check_source_archive(present)
    def compute(doc):
        path=pdf_paths[doc]
        if not path.exists():return doc,None,dict(status='excluded',reason='pdf_missing')
        try:return doc,fingerprint_pdf(path),None
        except Exception as error:return doc,None,dict(status='excluded',reason='pdf_parse_or_fingerprint_failure',error_type=type(error).__name__)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fingerprints={doc:(fp,error) for doc,fp,error in pool.map(compute,docs)}
    accepted=[];identities={};comparisons=0
    for index,doc in enumerate(docs):
        deadline_guard()
        fp,error=fingerprints[doc]
        if error:identities[doc]=error;continue
        official_pages={r['total_pages'] for r in candidates if str(r['doc_no'])==doc}
        if official_pages!={fp['pages']}:
            identities[doc]=dict(status='excluded',reason='page_count_mismatch',official=sorted(official_pages),actual=fp['pages']);continue
        match=None;ref=None
        for ref in references+accepted:
            comparisons+=1;match=duplicate_identity(fp,ref)
            if match:break
        common=dict(path=str(pdf_paths[doc]),sha256=fp['sha256'],pages=fp['pages'],
                    normalized_body_sha256=fp['normalized_body_sha256'],
                    fingerprint_path=str(ART/'fingerprints'/(fp['sha256']+'.json')),
                    fingerprint_sha256=sha256(ART/'fingerprints'/(fp['sha256']+'.json')),
                    native_text_pages=fp['text_pages'],native_unknown_pages=fp['pages']-fp['text_pages'])
        if match:
            identities[doc]=dict(common,status='excluded',reason=match['reason'],reference_sha256=ref['sha256'],reference_path=ref['path'],match=match)
        else:identities[doc]=dict(common,status='accepted');accepted.append(fp)
        print(json.dumps(dict(stage='identity',checked=index+1,total=len(docs),accepted=len(accepted)),ensure_ascii=False),flush=True)
    result=dict(status='IDENTITY_COMPLETE',identities=identities,eligible_questions=len(candidates),eligible_doc_ids=len(docs),
                accepted_doc_ids=len(accepted),prior_physical_pdfs=len(references),comparison_pairs=comparisons,
                order='ascending min SHA256(3901|eligible_question_id) per doc, deterministic greedy whole-PDF identity exclusion',
                eligibility_sha256=review['eligibility_sha256'],prior_receipt_sha256=sha256(OUT/'prior_identity_references.json'),
                source_archive_binding_sha256=sha256(OUT/'source_archive_binding.json'),
                dedup_source_sha256=sha256(ROOT/'src/t037/data.py'),
                thresholds=dict(exact_sha=True,normalized_body_sha=True,body_word5_bottom512_jaccard=.65,
                    title_jaccard=.80,title_plus_body_jaccard=.20,page_word5_bottom64_jaccard=.80,
                    minimum_page_words=50,page_document_match_fraction=.25,minimum_matched_pages=2,
                    visual_dhash_max_hamming=2,visual_gray32_max_mae=8,visual_minimum_contrast=10,visual_minimum_matched_pages=3),
                heuristic_limit='These deterministic title/body/page/image checks are conservative heuristics, not a proof that every possible derivative is absent.',
                seconds=time.monotonic()-began,labels_opened=False,qa_calls=0,training_calls=0)
    write_json(OUT/'identity_audit.json',result)
    write_jsonl(OUT/'exclusions.jsonl',[dict(doc_no=k,**v) for k,v in identities.items() if v['status']!='accepted'])
    return result


def freeze_cohort(protocol_path, *, protocol_sha256=None):
    """Freeze public cohort identities; deliberately does NOT join any labels."""
    import shutil,time
    deadline_guard()
    protocol_path=Path(protocol_path)
    if protocol_sha256 is not None and sha256(protocol_path)!=protocol_sha256:
        raise ValueError('Registered selection protocol SHA differs')
    eligibility_freeze=json.loads((OUT/'question_eligibility_freeze.json').read_text())
    review_path=Path(eligibility_freeze['eligibility_path'])
    if sha256(review_path)!=eligibility_freeze['eligibility_sha256']:raise ValueError('Question eligibility changed')
    review=jsonl(review_path);eligibility={r['question_id']:r['eligibility'] for r in review}
    identity=json.loads((OUT/'identity_audit.json').read_text())
    if identity['eligibility_sha256']!=eligibility_freeze['eligibility_sha256']:raise ValueError('Identity inventory uses different eligibility')
    public,counts=public_metadata(SOURCE_ART/'official'/METADATA_NAME,t037_excluded_docs())
    projection=ART/'public_metadata_projection.jsonl'
    if projection.exists() and jsonl(projection)!=public:raise ValueError('Pinned public projection changed')
    write_jsonl(projection,public)
    public=[r for r in public if r['question_id'] in eligibility]
    chosen,decisions=fixed_selection(public,eligibility,identity['identities'])
    physical=len({r['identity']['sha256'] for r in chosen})
    if physical<40 or not chosen:
        write_json(OUT/'selection_receipt.json',dict(status='STOP_INSUFFICIENT_PDF_COVERAGE',questions=len(chosen),physical_pdfs=physical,minimum_physical_pdfs=40,maximum_questions=80,labels_opened=False))
        raise RuntimeError('Registered maximum80/minimum40PDF data gate cannot be met; do not relax rules')
    history=json.loads((OUT/'prior_identity_references.json').read_text())['fingerprint_only_history']
    machine_exposed={r['sha256'] for r in history}
    cohort=[]
    for row in chosen:
        item=row['identity'];original=Path(item['path']);target=ART/'documents'/original.name
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copyfile(original,target)
        if sha256(target)!=item['sha256']:raise ValueError('Frozen cohort PDF copy changed')
        cohort.append(dict(sample_id='t039-longdocurl-'+row['question_id'],question_id=row['question_id'],
                           doc_id=target.name,pdf_path=str(target),pdf_sha256=item['sha256'],total_pages=item['pages'],
                           question=row['question'],question_sha256=value_sha256(row['question']),
                           question_type=row['question_type'],task_tag=row['task_tag'],eligibility=row['eligibility'],
                           selection_rank=row['selection_rank'],prior_machine_fingerprint_exposure=item['sha256'] in machine_exposed,source_revision=SOURCE_REVISION,
                           source_metadata_sha256=SOURCE_METADATA_SHA256,source_split_role='development_training_candidates_not_official_train_split'))
    cohort_path=ART/'cohort.jsonl'
    if cohort_path.exists() and jsonl(cohort_path)!=cohort:raise ValueError('Cohort already frozen with different identities; no replacement')
    write_jsonl(cohort_path,cohort)
    identities=[]
    for row in cohort:
        redacted={k:v for k,v in row.items() if k not in ('question','eligibility')}
        redacted['eligibility']=dict(eligible=True,reason=row['eligibility']['reason'],
            explicit_conditions=[dict(type=c['type'],start=c['start'],end=c['end'],text_sha256=value_sha256(c['text'])) for c in row['eligibility']['explicit_conditions']])
        identities.append(redacted)
    write_jsonl(OUT/'cohort_identity.jsonl',identities)
    write_jsonl(OUT/'selection_decisions.jsonl',decisions)
    redacted_review=[]
    for row in review:
        c=dict(row);d=dict(row['eligibility']);d['explicit_conditions']=[dict(type=x['type'],start=x['start'],end=x['end'],text_sha256=value_sha256(x['text'])) for x in d['explicit_conditions']];c['eligibility']=d;redacted_review.append(c)
    write_jsonl(OUT/'question_eligibility_audit.jsonl',redacted_review)
    deadline_guard()
    identity_features(cohort)
    hashes={str(path):sha256(path) for path in (OUT/'study_start.json',protocol_path,ROOT/'src/t039/data.py',ROOT/'src/t037/data.py',
             OUT/'preselection_inventory.json',OUT/'question_eligibility_freeze.json',review_path,
             SOURCE_ART/'official'/METADATA_NAME,ART/'question_review_table.jsonl',projection,
             OUT/'identity_audit.json',OUT/'prior_identity_references.json',OUT/'source_archive_binding.json',
             OUT/'identity_feature_availability.json')}
    receipt=dict(status='COHORT_IDENTITY_FROZEN_LABELS_CLOSED',passed=True,questions=len(cohort),physical_pdfs=physical,
                 maximum_questions=80,minimum_physical_pdfs=40,maximum_questions_per_physical_pdf=2,seed=SEED,
                 prior_machine_fingerprint_exposed_questions=sum(r['prior_machine_fingerprint_exposure'] for r in cohort),
                 prior_machine_fingerprint_exposed_pdfs=len({r['pdf_sha256'] for r in cohort if r['prior_machine_fingerprint_exposure']}),
                 source_revision=SOURCE_REVISION,source_metadata_sha256=SOURCE_METADATA_SHA256,
                 selection='All question-only eligibility decisions frozen first; ascending SHA256(3901|question_id), atmost2 per physicalPDF; availability/content identity exclusions only.',
                 cohort=dict(path=str(cohort_path),sha256=sha256(cohort_path)),
                 identity=dict(path=str(OUT/'cohort_identity.jsonl'),sha256=sha256(OUT/'cohort_identity.jsonl')),
                 eligibility_sha256=eligibility_freeze['eligibility_sha256'],cohort_audit_sha256=sha256(OUT/'identity_audit.json'),
                 projection_sha256=sha256(projection),review_table_sha256=sha256(ART/'question_review_table.jsonl'),
                 frozen_inputs=hashes,labels_opened=False,qa_calls=0,training_calls=0,created_unix=time.time(),
                 downstream_rule='Do not joinlabels until root commits source and this identity freeze. Afterwards no replacement for complex labels, unknown source, ambiguity or absent mining pairs.')
    write_json(OUT/'selection_receipt.json',receipt)
    write_json(OUT/'cohort_selection_freeze.json',receipt)
    write_json(OUT/'source_manifest.json',dict(dataset='dengchao/LongDocURL',revision=SOURCE_REVISION,
               github_revision='df8f044d84cb839b36e9f3f69b24d8c68a3d310e',metadata_path=str(SOURCE_ART/'official'/METADATA_NAME),
               metadata_sha256=SOURCE_METADATA_SHA256,public_projection=dict(path=str(projection),sha256=sha256(projection)),official_repository_url='https://github.com/dengc2023/LongDocURL',
               paper_url='https://aclanthology.org/2025.acl-long.57/',
               source_url=f'https://huggingface.co/datasets/dengchao/LongDocURL/resolve/{SOURCE_REVISION}/{METADATA_NAME}',
               source_role='Independent project development/training candidate source, not asserted official training split.',
               card_license='apache-2.0',license_scope='Official release-card declaration; no additional PDF rights inferred.',
               page_indexing='1-based official evidence_pages; no legacy+1 conversion',
               whole_release_questions=2325,whole_release_doc_ids=396,
               excludes='All old physical MMLongBench and T03748+2 PDFs plus frozen extra prior identities; content-near duplicates also excluded.',
               selection_receipt_sha256=sha256(OUT/'selection_receipt.json'),labels_opened=False))
    return receipt



def reference_annotation_status(pages,total_pages):
    if not isinstance(pages,list):reason='not_a_list_or_missing'
    elif not pages:reason='empty_reference_list'
    elif any(type(p) is not int for p in pages):reason='non_integer_or_boolean_page'
    elif any(not 1<=p<=total_pages for p in pages):reason='outside_physical_one_based_range'
    elif len(set(pages))!=len(pages):reason='duplicate_page_ids'
    else:return dict(status='valid_indices_not_semantically_certified',reason='native_official_list_preserved')
    return dict(status='unknown_invalid_or_missing_reference',reason=reason)


def join_labels(root_authorization):
    """Separate post-commit transfer. Never call before root commits identity freeze.

    root_authorization is a small receipt supplied by root, binding the committed
    cohort/source/selection hashes; this function performs no git operations.
    """
    import time
    deadline_guard()
    if not isinstance(root_authorization,dict):
        root_authorization=json.loads(Path(root_authorization).read_text())
    receipt_path=OUT/'selection_receipt.json';receipt=json.loads(receipt_path.read_text())
    cohort_path=Path(receipt['cohort']['path'])
    if (receipt.get('status')!='COHORT_IDENTITY_FROZEN_LABELS_CLOSED' or receipt.get('labels_opened') is not False
            or root_authorization.get('label_transfer_authorized') is not True
            or root_authorization.get('authorized_by')!='root'
            or not re.fullmatch(r'[0-9a-f]{7,40}',str(root_authorization.get('committed_identity_commit','')))
            or root_authorization.get('selection_receipt_sha256')!=sha256(receipt_path)
            or root_authorization.get('cohort_sha256')!=sha256(cohort_path)
            or root_authorization.get('data_source_sha256')!=sha256(Path(__file__))):
        raise ValueError('Explicit post-commit root authorization must bind the frozen cohort/source before opening labels')
    for path,expected in receipt['frozen_inputs'].items():
        if sha256(path)!=expected:raise ValueError('Prelabel frozen input changed')
    cohort=jsonl(cohort_path);by_id={r['question_id']:r for r in cohort}
    if sha256(cohort_path)!=receipt['cohort']['sha256'] or len(by_id)!=len(cohort):
        raise ValueError('Frozen cohort changed before label transfer')
    excluded=t037_excluded_docs();labels=[];seen=set()
    qpattern=re.compile(r'"question_id"\s*:\s*"([^"\\]+)"')
    with (SOURCE_ART/'official'/METADATA_NAME).open() as source:
        for line in source:
            if not line.strip():continue
            if source_doc_number(line) in excluded:continue
            found=qpattern.search(line)
            if not found or found.group(1) not in by_id:continue
            reference=json.loads(line);qid=reference['question_id'];record=by_id[qid]
            if qid in seen:raise ValueError('Duplicate selected official label')
            seen.add(qid)
            if (reference['question']!=record['question'] or str(reference['doc_no'])+'.pdf'!=record['doc_id']
                    or reference['total_pages']!=record['total_pages'] or sha256(record['pdf_path'])!=record['pdf_sha256']):
                raise ValueError('Official selected label/PDF/question identity differs')
            pages=reference.get('evidence_pages')
            # Preserve the official raw annotation, including invalid/empty values.
            # Invalid references become per-case unknown in mining, never a new sample.
            annotation_status=reference_annotation_status(pages,record['total_pages'])
            answer=reference['answer']
            labels.append(dict(sample_id=record['sample_id'],question_id=qid,pdf_sha256=record['pdf_sha256'],
                        question_sha256=record['question_sha256'],answer=answer,answer_sha256=value_sha256(answer),
                        evidence_pages_1based=pages,source_annotation_status=annotation_status['status'],
                        source_annotation_reason=annotation_status['reason'],answer_format=reference['answer_format'],
                        detailed_evidences=reference['detailed_evidences']))
    if seen!=set(by_id):raise ValueError('Selected official labels missing; no replacement')
    order={row['sample_id']:i for i,row in enumerate(cohort)};labels.sort(key=lambda r:order[r['sample_id']])
    target=ART/'labels.jsonl'
    if target.exists() and jsonl(target)!=labels:raise ValueError('Native labels already exist with different values')
    write_jsonl(target,labels)
    label_map={row['sample_id']:row for row in labels}
    identities=jsonl(OUT/'cohort_identity.jsonl')
    # Keep original identity freeze byte-identical; the label binding is separate.
    bound=[dict(row,answer_sha256=label_map[row['sample_id']]['answer_sha256']) for row in identities]
    write_jsonl(OUT/'cohort_label_identity.jsonl',bound)
    result=dict(status='LABELS_TRANSFERRED_AFTER_COMMITTED_IDENTITY_FREEZE',passed=True,
                questions=len(labels),physical_pdfs=receipt['physical_pdfs'],
                source_revision=SOURCE_REVISION,cohort_sha256=sha256(cohort_path),
                original_identity_sha256=sha256(OUT/'cohort_identity.jsonl'),
                cohort_label_identity_sha256=sha256(OUT/'cohort_label_identity.jsonl'),
                labels=dict(path=str(target),sha256=sha256(target)),
                answer_native_types=dict(Counter(type(row['answer']).__name__ for row in labels)),
                source_annotation_status_counts=dict(Counter(row['source_annotation_status'] for row in labels)),
                root_authorization=root_authorization,selection_receipt_sha256=sha256(receipt_path),
                no_postlabel_replacement=True,t037_answer_rows_decoded=0,qa_calls=0,training_calls=0,
                created_unix=time.time())
    write_json(OUT/'label_transfer_receipt.json',result)
    return result



def identity_features(cohort):
    """Report calculable text/title/image channels; missing channels stay unknown."""
    inventory=json.loads((OUT/'identity_audit.json').read_text())
    prior=json.loads((OUT/'prior_identity_references.json').read_text())
    details=[]
    def describe(group,path,fingerprint_path,expected_fp_sha,doc_no=None):
        if sha256(fingerprint_path)!=expected_fp_sha:raise ValueError('Identity feature fingerprint changed')
        fp=json.loads(Path(fingerprint_path).read_text())
        if sha256(path)!=fp['sha256']:raise ValueError('Identity feature physical PDF changed')
        visual=Counter(p['status'] for p in fp['visual_pages'])
        return dict(group=group,doc_no=doc_no,pdf_sha256=fp['sha256'],physical_pages=fp['pages'],
                    normalized_text_words=fp['extracted_words'],native_text_pages=fp['text_pages'],
                    body_word5_sketch_available=bool(fp['body_sketch']),
                    normalized_title_count=len(fp['titles']),page_word5_comparable_pages=sum(p['words']>=50 for p in fp['page_fingerprints']),
                    visual_status_counts=dict(visual),visual_comparable_pages=visual['valid'],
                    sha_verified=True,fingerprint_sha256=expected_fp_sha)
    for doc,item in inventory['identities'].items():
        if 'fingerprint_path' not in item:
            details.append(dict(group='candidate',doc_no=doc,status=item['status'],reason=item.get('reason','identity_fingerprint_missing'),features='unknown'))
        else:details.append(describe('candidate',item['path'],item['fingerprint_path'],item['fingerprint_sha256'],doc))
    references=[describe(r['group'],r['path'],r['fingerprint_path'],r['fingerprint_sha256']) for r in prior['references']]
    selected_hashes={r['pdf_sha256'] for r in cohort}
    selected=[r for r in details if r.get('pdf_sha256') in selected_hashes]
    if len(selected)!=len(selected_hashes):raise ValueError('Selected identity feature coverage differs')
    def summarize(values):
        known=[r for r in values if r.get('sha_verified')]
        visual=Counter()
        for r in known:visual.update(r['visual_status_counts'])
        return dict(physical_pdfs=len(values),sha_verified_pdfs=len(known),
                    body_word5_sketch_available_pdfs=sum(r['body_word5_sketch_available'] for r in known),
                    normalized_title_available_pdfs=sum(r['normalized_title_count']>0 for r in known),
                    visual_comparable_pdfs=sum(r['visual_comparable_pages']>=3 for r in known),
                    total_pages=sum(r['physical_pages'] for r in known),native_text_pages=sum(r['native_text_pages'] for r in known),
                    page_word5_comparable_pages=sum(r['page_word5_comparable_pages'] for r in known),
                    visual_page_status_counts=dict(visual))
    result=dict(status='IDENTITY_CHANNEL_AVAILABILITY_RECORDED',selected=summarize(selected),
                all_question_eligible_candidates=summarize(details),prior_references=summarize(references),
                candidate_details=details,comparison_pairs=inventory['comparison_pairs'],
                caveat='A missing title, native text or usable image channel is not a zero similarity observation. SHA and remaining available channels are still checked. These heuristics do not prove absence of every possible derivative.',
                labels_opened=False,qa_calls=0,training_calls=0)
    write_json(OUT/'identity_feature_availability.json',result)
    return result


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('inventory','identity','freeze','join-labels'))
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--protocol',type=Path,default=ROOT/'research/protocols/T039_real_evidence_supervision.md')
    parser.add_argument('--protocol-sha256')
    parser.add_argument('--root-authorization',type=Path)
    args=parser.parse_args()
    if args.mode=='inventory':result=inventory()
    elif args.mode=='identity':result=identity_inventory(workers=args.workers)
    elif args.mode=='freeze':result=freeze_cohort(args.protocol,protocol_sha256=args.protocol_sha256)
    else:
        if args.root_authorization is None:parser.error('join-labels requires root post-commit authorization receipt')
        result=join_labels(args.root_authorization)
    print(json.dumps({k:v for k,v in result.items() if k not in ('identities','frozen_inputs')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
