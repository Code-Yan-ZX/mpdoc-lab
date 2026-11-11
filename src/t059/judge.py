"""T059 standing evaluator with durable per-answer outcomes and no automatic retries."""
from __future__ import annotations
import argparse
import fcntl
import gzip
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from src.t053 import judge as standing
from src.t053.runtime import ROOT, sha

OUT = ROOT / 'research/results/T059'
ART = Path('/home/yzx/doct/artifacts/T059')
PLAN = OUT / 'plan.json'
TRUTH = Path('/home/yzx/doct/artifacts/T057/private/private_truth.jsonl')
rows, append, digest = standing.rows, standing.append, standing.digest


def valid_label(raw):
    return (isinstance(raw, dict) and raw.get('error') is None
            and type(raw.get('score')) in (int, float) and raw['score'] in (0, 1)
            and isinstance(raw.get('explanation'), str)
            and not raw['explanation'].startswith(('Evaluation error:', 'Exception during evaluation:')))


def load_references(path):
    result = {}
    if not path: return result
    for row in rows(path):
        if (row.get('contract') == standing.CONTRACT and row.get('unresolved_judge') is False
                and row.get('execution_failure') is False and row.get('judgment_source') != 'execution_failure_zero'
                and type(row.get('score')) is int and row['score'] in (0, 1)
                and valid_label(row.get('raw_judgment')) and row['raw_judgment']['score'] == row['score']
                and row['raw_judgment'].get('predicted_answer') == row.get('predicted_answer')
                and isinstance(row.get('cache_identity'), str)):
            key = row['cache_identity']
            prior = result.get(key)
            if prior and (prior['score'] != row['score'] or prior['predicted_answer'] != row['predicted_answer']):
                raise RuntimeError('Conflicting reference judgments')
            result[key] = row
    return result


class Journal:
    def __init__(self, ph, plan, *, out=OUT, art=ART):
        self.ph, self.plan, self.out, self.art = ph, plan, Path(out), Path(art)
        self.path = self.out / 'judge_requests.jsonl'
        self.starts, self.ends, self.by_label = {}, {}, {}
        for event in rows(self.path):
            if event.get('plan_sha256') != ph: raise RuntimeError('Foreign judge journal')
            target = self.starts if event.get('event') == 'start' else self.ends if event.get('event') == 'end' else None
            if target is None or event['request_id'] in target: raise RuntimeError('Invalid judge journal event')
            target[event['request_id']] = event
            if event['event'] == 'start':
                if event['label'] in self.by_label: raise RuntimeError('Duplicate physical judge request')
                self.by_label[event['label']] = event
        if set(self.starts) != set(self.ends): raise RuntimeError('Pending unknown judge request: inspect; no resend')
        if set(self.starts) != set(range(1, len(self.starts)+1)): raise RuntimeError('Invalid judge request sequence')
        for rid, start in self.starts.items():
            end = self.ends[rid]
            if end.get('label') != start['label']: raise RuntimeError('Judge identity mismatch')
            req = standing.strict_json(gzip.decompress(standing.read_bytes(start['request'])))
            if digest(req) != start['payload_sha256']: raise RuntimeError('Judge payload mismatch')
            if end.get('outcome') != 'received': raise RuntimeError('Unknown/failed judge request: inspect; no resend')
            standing.inspect_response(standing.read_bytes(end['response']), end['status_code'])

    def request(self, client, label, payload):
        if (set(payload) != {'model','messages','max_tokens','temperature'} or payload['model'] != standing.MODEL
                or payload['max_tokens'] != 512 or payload['temperature'] != 0):
            raise ValueError('Standing evaluator configuration drift')
        old = self.by_label.get(label)
        if old:
            if old['payload_sha256'] != digest(payload): raise RuntimeError('Replayed judge payload changed')
            end = self.ends[old['request_id']]
            return standing.objectify(standing.inspect_response(standing.read_bytes(end['response']), end['status_code'])['body'])
        last = max((item['unix'] for item in self.starts.values()), default=0)
        wait = max(0.0, last + 2.0 - time.time())
        if time.time() + wait >= self.plan['judge_deadline_unix']:
            raise RuntimeError('Judge deadline reached before pacing interval')
        if wait: time.sleep(wait)
        remaining = self.plan['judge_deadline_unix'] - time.time()
        if remaining <= 0 or len(self.starts) >= self.plan['max_judge_requests']:
            raise RuntimeError('Judge deadline or request cap reached')
        rid = len(self.starts) + 1
        base = self.art / 'judge_wire' / f'{rid:05d}'
        spec = standing.write_bytes(base.with_suffix('.request.json.gz'), gzip.compress(standing.encoded(payload), mtime=0))
        start = dict(event='start', request_id=rid, label=label, plan_sha256=self.ph,
                     payload_sha256=digest(payload), request=spec, unix=time.time(), sdk_max_retries=0)
        append(self.path, start); self.starts[rid] = start; self.by_label[label] = start
        begun = time.monotonic()
        try:
            response = client.with_options(max_retries=0, timeout=min(600., remaining)).chat.completions.with_raw_response.create(**payload)
            data, status = response.http_response.content, response.status_code
            spec = standing.write_bytes(base.with_suffix('.response.bin'), data)
            parsed = standing.inspect_response(data, status)
            end = dict(event='end', request_id=rid, label=label, plan_sha256=self.ph, unix=time.time(),
                       seconds=time.monotonic()-begun, outcome='received', status_code=status,
                       response=spec, usage=parsed['usage'])
            append(self.path, end); self.ends[rid] = end
            return standing.objectify(parsed['body'])
        except Exception as exc:
            end = dict(event='end', request_id=rid, label=label, plan_sha256=self.ph, unix=time.time(),
                       seconds=time.monotonic()-begun, outcome='unknown_or_failed', error_type=type(exc).__name__)
            append(self.path, end); self.ends[rid] = end
            raise RuntimeError('Judge outcome unresolved; no automatic retry') from exc


class Wrapper:
    def __init__(self, factory, journal, label):
        self.factory, self.journal, self.label = factory, journal, label
    def create(self, **payload): return self.journal.request(self.factory(), self.label, payload)


def grade(plan_path, truth_path=TRUTH, reference=None, *, out=OUT, art=ART, client_factory=None):
    plan_path, out, art = Path(plan_path).resolve(strict=True), Path(out), Path(art)
    if out == OUT and plan_path != PLAN.resolve(): raise ValueError('Expected dedicated T059 plan')
    plan, ph = json.loads(plan_path.read_text()), sha(plan_path)
    if plan.get('experiment') != 'T059': raise ValueError('Foreign plan')
    if type(plan.get('max_judge_requests')) is not int or plan['max_judge_requests'] <= 0:
        raise ValueError('Missing positive judge request cap')
    if type(plan.get('judge_deadline_unix')) not in (int,float) or not math.isfinite(plan['judge_deadline_unix']):
        raise ValueError('Missing finite judge deadline')
    for p, checksum in plan.get('manifest', {}).items():
        if sha(p) != checksum: raise ValueError('Frozen file changed: ' + p)
    private = plan.get('private_manifest')
    truth_path = Path(truth_path).resolve(strict=True)
    if not isinstance(private, dict) or str(truth_path) not in private:
        raise ValueError('Private truth must be bound in the private manifest')
    if reference is not None:
        reference = str(Path(reference).resolve(strict=True))
        if reference not in private:
            raise ValueError('Reference labels must be bound in the private manifest')
    for p, checksum in private.items():
        if not Path(p).is_absolute() or sha(p) != checksum:
            raise ValueError('Frozen private input changed: ' + p)
    standing.evaluator_functions()
    truth = {}
    for row in rows(truth_path):
        if row['sample_id'] in truth: raise ValueError('Duplicate truth sample')
        truth[row['sample_id']] = row
    arms = plan.get('arms', ['B','C','D'])
    if not isinstance(arms,list) or not arms or len(set(arms)) != len(arms) or any(a not in ('B','C','D') for a in arms):
        raise ValueError('Invalid T059 arms')
    results = rows(out/'results.jsonl')
    for row in results:
        if (row.get('arm') not in arms or row.get('plan_sha256') != ph or row.get('sample_id') not in truth
                or row.get('split') != truth[row['sample_id']]['split']
                or row.get('pdf_sha256') != truth[row['sample_id']]['pdf_sha256']
                or row.get('execution_status') not in ('success','failed')
                or type(row.get('outcome_known')) is not bool or not isinstance(row.get('predicted_answer'),str)):
            raise ValueError('Invalid generation result identity or state')
    if len({(r['arm'],r['sample_id']) for r in results}) != len(results): raise ValueError('Duplicate result')
    refs = load_references(reference)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.judge.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        journal = Journal(ph,plan,out=out,art=art)
        labels = rows(out/'judgments.jsonl')
        prior = {(x['arm'],x['sample_id']):x for x in labels}
        if len(prior)!=len(labels): raise ValueError('Duplicate judgment')
        generated = {(x['arm'],x['sample_id']):x for x in results}
        if not set(prior) <= set(generated): raise ValueError('Judgment without result')
        for key,label in prior.items():
            result=generated[key]
            if label.get('generation_sha256') != digest(result) or label.get('plan_sha256') != ph:
                raise ValueError('Prior judgment identity changed')
            if label.get('unresolved_judge'): raise RuntimeError('Prior judgment unknown; no resend')
            if label.get('judgment_source') != 'execution_failure_zero': refs.setdefault(label['cache_identity'],label)
        clients=[]
        def factory():
            if not clients:
                if client_factory: clients.append(client_factory())
                else:
                    import httpx
                    from openai import OpenAI
                    clients.append(OpenAI(api_key=Path('/home/yzx/doct/artifacts/secrets/gpt41_key').read_text().strip(),
                                          base_url='https://llm-api.net/v1',max_retries=0,timeout=600,
                                          http_client=httpx.Client(trust_env=False,timeout=600)))
            return clients[0]
        try:
            for result in results:
                key=(result['arm'],result['sample_id'])
                if key in prior: continue
                case=truth[result['sample_id']]
                identity=standing.cache_identity(case,result['predicted_answer'])
                label=dict(arm=key[0],sample_id=key[1],split=result['split'],pdf_sha256=result['pdf_sha256'],
                           plan_sha256=ph,generation_sha256=digest(result),cache_identity=identity,
                           predicted_answer=result['predicted_answer'],contract=standing.CONTRACT,unix=time.time())
                if not result['outcome_known']:
                    label.update(score=None,unresolved_judge=True,execution_failure=True,
                                 judgment_source='execution_failure_unknown',judge_request_ids=[])
                    append(out/'judgments.jsonl',label)
                    raise RuntimeError('Generation outcome unknown; no score assigned')
                if result['execution_status'] == 'failed':
                    if result.get('known_execution_failure') is not True:
                        raise RuntimeError('Failed result lacks explicit known execution failure proof')
                    label.update(score=0,unresolved_judge=False,execution_failure=True,
                                 judgment_source='execution_failure_zero',judge_request_ids=[])
                    append(out/'judgments.jsonl',label)
                    print(json.dumps(dict(arm=key[0],sample_id=key[1],settled=True,source=label['judgment_source'])),flush=True)
                    continue
                ref=refs.get(identity)
                if ref and ref['predicted_answer']==result['predicted_answer']:
                    label.update(score=ref['score'],unresolved_judge=False,execution_failure=False,
                                 judgment_source='same_answer_cache',raw_judgment=ref['raw_judgment'],
                                 judge_request_ids=[],reference=dict(arm=ref['arm'],sample_id=ref['sample_id']))
                else:
                    raw=standing.evaluate(case,result['predicted_answer'],Wrapper(factory,journal,identity))
                    if not valid_label(raw):
                        label.update(score=None,unresolved_judge=True,execution_failure=False,
                                     judgment_source='standing_evaluator_unknown',judge_request_ids=[journal.by_label[identity]['request_id']] if identity in journal.by_label else [])
                        append(out/'judgments.jsonl',label)
                        raise RuntimeError('Evaluator outcome unresolved; no score assigned')
                    label.update(score=int(raw['score']),unresolved_judge=False,execution_failure=False,
                                 judgment_source='standing_evaluator',raw_judgment=raw,
                                 judge_request_ids=[journal.by_label[identity]['request_id']])
                append(out/'judgments.jsonl',label); refs.setdefault(identity,label)
                print(json.dumps(dict(arm=key[0],sample_id=key[1],settled=True,source=label['judgment_source'])),flush=True)
        finally:
            for client in clients:
                if hasattr(client,'close'): client.close()
    return {'results':len(results),'physical_judge_requests':len(journal.starts)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',default=str(PLAN)); p.add_argument('--truth',default=str(TRUTH)); p.add_argument('--reference')
    p.add_argument('action',choices=['grade']); p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if not a.execute: raise SystemExit('grade requires --execute')
    print(json.dumps(grade(a.plan,a.truth,a.reference)),flush=True)

if __name__=='__main__': main()
