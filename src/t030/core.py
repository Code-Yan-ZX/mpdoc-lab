"""Shared, deterministic interface. No labels or case-review data enter prompts."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T030'
ART = Path('/home/yzx/doct/artifacts/T030')
MODEL = Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B')
SEED = 2026102403
FIELDS = ('entity', 'time', 'metric', 'value', 'unit', 'page', 'evidence')

EXTRACT_PROMPT = '''Convert the saved model answer into a compact draft evidence ledger.
This is transcription, not verification. Preserve its mistakes, including a wrong
entity/value association. Do not solve the question again or use outside knowledge.
Extract at most eight facts actually asserted by the saved answer. Use short values,
one fact per record, and stable IDs r0, r1, etc. Keep the final chosen interpretation
when the saved reasoning discusses alternatives. Use empty strings for unknown fields.
Return only JSON: {"records":[{"id":"r0","entity":"...","time":"...",
"metric":"...","value":"...","unit":"...","page":1,"evidence":"..."}]}.
Page is the physical page explicitly cited, or null if none. Evidence is a short
literal quotation from the saved answer, not a new observation. For an answer that
only says Not answerable, return {"records":[]}.
'''

REPAIR_COMMON = '''Inspect the original document images to verify the draft ledger for
the question. The draft can contain wrong values, entities, years, metrics or scope.
Correct only facts contradicted or clarified by visible evidence. You may observe
new values in the supplied images; you are not restricted to numbers in the draft.
Do not infer that the document lacks information from an unsuccessful read. Preserve
valid facts. Use physical page labels. For updated or added facts provide a short
source description in evidence and a supplied physical page. If a fact cannot be
verified, leave it unchanged. Do not answer the question or give free-form analysis.
Preserve the existing field wording for facts that remain correct.
Record fields: id, entity, time, metric, value, unit, page, evidence.
'''
PATCH_TASK = '''Output only JSON {"edits":[...]}. Each edit has op equal to update,
add or delete and an id. An update has a fields object containing only changed fields;
an add has a record with all fields. Delete only an explicitly inapplicable fact.
No changes means {"edits":[]}. Do not alter record IDs or output a final answer.'''
REWRITE_TASK = '''Output only JSON {"records":[...]}, the complete corrected ledger.
Keep the IDs of existing facts. You may add new IDs or omit inapplicable facts.
Keep correct records. Do not output a final answer.'''
MERGE_PROMPT = '''Answer the original document question using the supplied evidence
records. Records are fallible readings, not certified facts. Respect entity, year,
metric, unit and scope. Perform any necessary calculation carefully. Give a concise
final answer inside <answer>...</answer>. If the records do not provide the requested
information, use <answer>Not answerable</answer>. Do not add outside facts, queries
or analysis tags. You receive no previous model reasoning or arm-specific rationale.
'''


def digest(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def save(path, value):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(p)


def append(path, value):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False) + '\n'); f.flush()


def parse_json(text):
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == '{':
            try:
                value, _ = decoder.raw_decode(text[i:])
                if isinstance(value, dict):
                    return value
            except ValueError:
                pass
    raise ValueError('No valid JSON object')


def canonical(records):
    if not isinstance(records, list) or len(records) > 12:
        raise ValueError('Invalid records list')
    result = []
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get('id'), str):
            raise ValueError('Invalid record ID')
        value = {'id': record['id']}
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,23}', value['id']):
            raise ValueError('Unsupported record ID')
        for k in FIELDS:
            v = record.get(k, None if k == 'page' else '')
            if k == 'page':
                if v is not None and (type(v) is not int or v < 1):
                    raise ValueError('Invalid physical page')
            else:
                if not isinstance(v, (str, int, float)) or isinstance(v, bool):
                    raise ValueError('Invalid fact field')
                v = str(v)
                if len(v) > (600 if k == 'evidence' else 200):
                    raise ValueError('Fact field too long')
            value[k] = v
        result.append(value)
    if len({v['id'] for v in result}) != len(result):
        raise ValueError('Duplicate record ID')
    return sorted(result, key=lambda r: r['id'])


def apply_output(draft, output, mode, pages):
    before = canonical(draft)
    if mode == 'rewrite':
        after = canonical(output['records'])
    elif mode == 'patch':
        values = {v['id']: copy.deepcopy(v) for v in before}
        edits = output.get('edits')
        if not isinstance(edits, list) or len(edits) > 16:
            raise ValueError('Invalid edits')
        touched = set()
        for edit in edits:
            if not isinstance(edit, dict):
                raise ValueError('Patch item must be an object')
            sid, op = edit.get('id'), edit.get('op')
            if sid in touched:
                raise ValueError('Repeated patch ID')
            touched.add(sid)
            if op == 'update' and sid in values:
                fields = edit.get('fields')
                if not isinstance(fields, dict) or not fields or set(fields) - set(FIELDS):
                    raise ValueError('Invalid update fields')
                if not {'page', 'evidence'} <= fields.keys():
                    raise ValueError('Update must explicitly supply observed provenance')
                values[sid].update(fields)
            elif op == 'add' and sid not in values:
                added = edit.get('record')
                if not isinstance(added, dict) or added.get('id', sid) != sid:
                    raise ValueError('Added record ID mismatch')
                values[sid] = dict(added, id=sid)
            elif op == 'delete' and sid in values:
                del values[sid]
            else:
                raise ValueError('Invalid patch operation')
        after = canonical(list(values.values()))
    else:
        raise ValueError(mode)
    before_by = {v['id']: v for v in before}
    for fact in after:
        if fact != before_by.get(fact['id']):
            if fact['page'] not in pages or not fact['evidence'].strip():
                raise ValueError('Changed fact lacks supplied-page evidence')
    return after


def repair_prompt(question, draft, mode, pages):
    task = PATCH_TASK if mode == 'patch' else REWRITE_TASK
    return (REPAIR_COMMON + task + '\nQuestion: ' + question +
            '\nPhysical pages supplied in image order: ' + json.dumps(pages) +
            '\nDraft ledger:\n' + json.dumps({'records': canonical(draft)}, ensure_ascii=False))


def merge_prompt(question, records):
    return MERGE_PROMPT + '\nQuestion: ' + question + '\nEvidence records:\n' + json.dumps(
        {'records': canonical(records)}, ensure_ascii=False)


def semantic_records(records):
    """Source wording/record order alone does not justify changing an answer."""
    values = [{k: r[k] for k in ('entity', 'time', 'metric', 'value', 'unit')}
              for r in canonical(records)]
    return sorted(values, key=lambda r: json.dumps(r, sort_keys=True))


def target_patch(draft, correct):
    old = {r['id']: r for r in canonical(draft)}
    new = {r['id']: r for r in canonical(correct)}
    edits = []
    for sid in sorted(old.keys() - new.keys()):
        edits.append({'op': 'delete', 'id': sid})
    for sid, record in new.items():
        if sid not in old:
            edits.append({'op': 'add', 'id': sid, 'record': record})
        elif record != old[sid]:
            fields = {k: v for k, v in record.items() if k != 'id' and old[sid][k] != v}
            # Updated records always carry observed provenance, even if the
            # correct original page happened to have already been cited.
            fields['page'] = record['page']; fields['evidence'] = record['evidence']
            edits.append({'op': 'update', 'id': sid, 'fields': fields})
    return {'edits': edits}
