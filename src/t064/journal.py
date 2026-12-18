"""T064 single-writer, durable native generation and terminal-case store.

Atomic side records are authoritative. JSONL files are fsynced mirrors that can
be repaired after a crash without dispatching a model request. One worker owns
the generation lock and scans these records only once at startup.
"""
from __future__ import annotations

from contextlib import contextmanager
import dataclasses
import fcntl
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time
import uuid

from . import common


class ContractError(RuntimeError):
    pass


class DurabilityError(RuntimeError):
    pass


class UnresolvedGeneration(RuntimeError):
    pass


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_blob(path, data):
    """Never replace a committed artifact; incomplete temporary files are inert."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.exists():
            if path.read_bytes() != data:
                raise ContractError('Committed artifact differs: '+str(path))
        else:
            temporary = path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
            try:
                with temporary.open('xb') as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.link(temporary, path)
                fsync_dir(path.parent)
            finally:
                temporary.unlink(missing_ok=True)
    except ContractError:
        raise
    except OSError as exc:
        raise DurabilityError('Atomic artifact commit failed: '+str(path)) from exc
    return dict(path=str(path.resolve()), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def atomic_save(path, value):
    """Mutable progress only; scientific records use atomic_blob instead."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(encoded(value)+b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        fsync_dir(path.parent)
    except OSError as exc:
        raise DurabilityError('Progress commit failed: '+str(path)) from exc
    finally:
        temporary.unlink(missing_ok=True)


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('ab') as stream:
            stream.write(encoded(value)+b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        fsync_dir(path.parent)
    except OSError as exc:
        raise DurabilityError('Journal append failed: '+str(path)) from exc


def read_blob(spec):
    data = Path(spec['path']).read_bytes()
    if len(data) != spec['bytes'] or hashlib.sha256(data).hexdigest() != spec['sha256']:
        raise ContractError('Artifact hash/size differs: '+spec['path'])
    return data


def read_json_blob(spec):
    data = read_blob(spec)
    return json.loads(gzip.decompress(data) if data.startswith(b'\x1f\x8b') else data)


@contextmanager
def generation_lock(out=None):
    out = Path(out or common.OUT)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _safe(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', value):
        raise ContractError('Unsafe scientific identity')
    return value


def serial(value, image_root=None):
    """Every image snapshot belongs to T064, including recursive values."""
    image_root = Path(image_root or Path(common.ART)/'wire_images')
    from PIL import Image
    if isinstance(value, Image.Image):
        stream = io.BytesIO()
        value.save(stream, format='PNG')
        data = stream.getvalue()
        spec = atomic_blob(image_root/(hashlib.sha256(data).hexdigest()+'.png'), data)
        return dict(image=spec, mode=value.mode, width=value.width, height=value.height)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {'nonfinite_float': str(value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k):serial(v, image_root) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v, image_root) for v in value]
    if dataclasses.is_dataclass(value):
        return {f.name:serial(getattr(value,f.name),image_root) for f in dataclasses.fields(value)}
    if hasattr(value, 'tolist'):
        return serial(value.tolist(), image_root)
    if hasattr(value, '__dict__'):
        return dict(object_type=type(value).__name__,fields=serial(vars(value),image_root))
    raise ContractError('Cannot encode native value: '+type(value).__name__)


class RunStore:
    """Caller holds generation_lock for this object's complete lifetime."""
    def __init__(self, plan, ph, owner_id, *, out=None, art=None):
        self.plan, self.ph, self.owner_id = plan, ph, _safe(owner_id)
        self.out, self.art = Path(out or common.OUT), Path(art or common.ART)
        self.events_path = self.out/'generation_events.jsonl'
        self.results_path = self.out/'results.jsonl'
        self.attempts_path = self.out/'case_attempts.jsonl'
        self.record_root = self.art/'event_records'
        self.record_root.mkdir(parents=True, exist_ok=True)
        self.starts, self.ends, self.results, self.attempts = {}, {}, {}, []
        self.by_case_requests = {}
        self.poisoned, self.fatal_error = False, None
        self.current_case, self.current_arm, self.request_ids = None, None, []
        self._scan_once()

    def _rows(self, path):
        path = Path(path)
        if not path.exists():
            return []
        data = path.read_bytes()
        if data and not data.endswith(b'\n'):
            # The atomic side records recover the exact committed record; keep
            # the original bytes before removing only the incomplete tail.
            cutoff = data.rfind(b'\n')+1
            backup = self.art/'recovery_evidence'/(path.name+'.'+hashlib.sha256(data).hexdigest()+'.bin')
            spec = atomic_blob(backup, data)
            note = dict(plan_sha256=self.ph, owner_id=self.owner_id, original=spec,
                        mirror_path=str(path), retained_bytes=cutoff,
                        tail_sha256=hashlib.sha256(data[cutoff:]).hexdigest(), unix=time.time())
            atomic_blob(backup.with_suffix('.json'),encoded(note)+b'\n')
            with path.open('r+b') as stream:
                stream.truncate(cutoff)
                stream.flush()
                os.fsync(stream.fileno())
            fsync_dir(path.parent)
            data = data[:cutoff]
        try:
            return [json.loads(line) for line in data.splitlines() if line.strip()]
        except (ValueError, TypeError) as exc:
            raise ContractError('Corrupt complete journal line: '+str(path)) from exc

    def _scan_once(self):
        mirror = self._rows(self.events_path)
        indexed = {}
        for event in mirror:
            key = event.get('request_id'), event.get('event')
            if key in indexed:
                raise ContractError('Duplicate native event')
            indexed[key] = event
        authoritative = {}
        for path in sorted(self.record_root.glob('*.json')):
            event = json.loads(path.read_text())
            rid, kind = event.get('request_id'), event.get('event')
            if type(rid) is not int or rid < 1 or kind not in ('start','end') or event.get('plan_sha256') != self.ph:
                raise ContractError('Foreign/invalid atomic generation event')
            if (rid,kind) in authoritative:
                raise ContractError('Duplicate atomic native event')
            authoritative[rid,kind] = event
        if any(key not in authoritative or authoritative[key] != event for key,event in indexed.items()):
            raise ContractError('JSONL native event has no identical atomic side record')
        for key,event in sorted(authoritative.items(),key=lambda kv:(kv[0][0],kv[0][1]=='end')):
            if key not in indexed:
                append(self.events_path,event)
            (self.starts if event['event']=='start' else self.ends)[event['request_id']] = event
            if event['event']=='start':
                self.by_case_requests.setdefault((event['sample_id'],event['arm']),[]).append(event['request_id'])
        if set(self.starts) != set(range(1,len(self.starts)+1)) or not set(self.ends)<=set(self.starts):
            raise ContractError('Native event sequence is not contiguous')
        if len(self.starts)>24002:
            raise ContractError('Global native physical budget already exceeded')
        for rid,start in self.starts.items():
            request = read_json_blob(start['request'])
            if digest(request) != start['payload_sha256']:
                raise ContractError('Saved actual request hash differs')
            if rid in self.ends:
                end=self.ends[rid]
                if any(end.get(k)!=start.get(k) for k in ('arm','sample_id','case_sha256','plan_sha256')):
                    raise ContractError('Native start/end identity differs')
                if end.get('outcome')=='received':
                    usage,matches=self._validate_response(start,read_json_blob(end['response']))
                    if end.get('usage')!=usage or end.get('backend_expanded_prompt_matches_source') is not matches:
                        raise ContractError('Recorded native response contract/usage differs')
                    if not matches:
                        raise ContractError('Prior native expanded prompt mismatch')
            else:
                response=self.art/'generation_wire'/f'{rid:06d}.response.json.gz'
                if response.exists():
                    data=response.read_bytes()
                    try:
                        raw=json.loads(gzip.decompress(data))
                        usage,matches=self._validate_response(start,raw)
                    except (ValueError,OSError,EOFError,ContractError):
                        continue
                    end=self._end_base(start)
                    end.update(outcome='received',response=dict(path=str(response.resolve()),bytes=len(data),
                        sha256=hashlib.sha256(data).hexdigest()),usage=usage,unknown_usage=False,
                        backend_expanded_prompt_matches_source=matches,seconds=None,
                        recovered_from_committed_response=True,unix=time.time())
                    self._commit_event(end)
                    if not matches:
                        raise ContractError('Recovered native expanded prompt mismatch')
        self.attempts=self._rows(self.attempts_path)
        if any(a.get('plan_sha256')!=self.ph for a in self.attempts):
            raise ContractError('Foreign case attempt')
        for result in self._rows(self.results_path):
            key=result.get('sample_id'),result.get('arm')
            if key in self.results or result.get('plan_sha256')!=self.ph:
                raise ContractError('Duplicate/foreign result')
            self.results[key]=result

    def _identity(self, case, arm):
        return dict(plan_sha256=self.ph,sample_id=case['sample_id'],arm=arm,case_sha256=digest(case))

    def _end_base(self,start):
        return {k:start[k] for k in ('request_id','arm','sample_id','case_sha256','plan_sha256','owner_id')} | {'event':'end'}

    def _commit_event(self,event):
        rid,kind=event['request_id'],event['event']
        atomic_blob(self.record_root/f'{rid:06d}.{kind}.json',encoded(event)+b'\n')
        append(self.events_path,event)
        (self.starts if kind=='start' else self.ends)[rid]=event
        if kind=='start':
            self.by_case_requests.setdefault((event['sample_id'],event['arm']),[]).append(rid)

    def _validate_response(self,start,raw):
        expected={k:start[k] for k in ('plan_sha256','sample_id','arm','case_sha256','request_id','payload_sha256')}
        if raw.get('identity')!=expected or raw.get('request_id')!=start['request_id']:
            raise ContractError('Native response envelope identity differs')
        request=read_json_blob(start['request'])
        ids=raw.get('prompt_token_ids'); completion=raw.get('output',{}).get('token_ids')
        if not isinstance(ids,list) or not isinstance(completion,list) or any(type(t) is not int or t<0 for t in ids+completion):
            raise ContractError('Native response lacks exact integer token IDs')
        usage=dict(prompt_tokens=len(ids),completion_tokens=len(completion))
        if raw.get('usage')!=usage:
            raise ContractError('Native response token usage differs')
        if raw.get('finished') is not True:
            raise ContractError('Native response is not terminal')
        return usage,ids==request['source_prompt_ids']

    def case_requests(self,case,arm):
        return list(self.by_case_requests.get((case['sample_id'],arm),[]))

    def physical_known(self,rids):
        return all(self.ends.get(rid,{}).get('outcome')=='received' for rid in rids)

    def recover_cases(self,cases,arms):
        """Recover finished projections; interrupted physical work is never rerun."""
        known={(c['sample_id'],a):(c,a) for c in cases for a in arms}
        for start in self.starts.values():
            key=start.get('sample_id'),start.get('arm')
            if key not in known:
                raise ContractError('Native start is outside the frozen public cohort')
            case,a=known[key]
            if (any(start.get(k)!=v for k,v in self._identity(case,a).items())
                    or start.get('split')!=case['split']):
                raise ContractError('Native start public case identity differs')
        if any(len(rids)>self.plan['runtime']['max_assistant_turns'] for rids in self.by_case_requests.values()):
            raise ContractError('Prior case exceeds frozen native generation cap')
        for arm in arms:
            for path in sorted((self.art/'author_outputs'/arm).glob('*.json.gz')):
                data=path.read_bytes(); envelope=json.loads(gzip.decompress(data))
                identity=envelope.get('identity',{}); key=identity.get('sample_id'),identity.get('arm')
                if key not in known:
                    raise ContractError('Foreign terminal artifact')
                case,a=known[key]
                if identity!=self._identity(case,a):
                    raise ContractError('Terminal artifact identity differs')
                result=envelope['result'] | {'author_artifact':dict(path=str(path.resolve()),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())}
                if any(result.get(k)!=v for k,v in identity.items()):
                    raise ContractError('Terminal result projection identity differs')
                if result['physical_request_ids']!=self.case_requests(case,a):
                    raise ContractError('Terminal artifact physical request set differs')
                if result.get('physical_outcomes_known') is not self.physical_known(result['physical_request_ids']):
                    raise ContractError('Terminal artifact physical known state differs')
                if result.get('outcome_known') is True and not self.physical_known(result['physical_request_ids']):
                    raise ContractError('Known terminal contains unknown physical outcome')
                if key in self.results and self.results[key]!=result:
                    raise ContractError('Result mirror differs from authoritative terminal')
                if key not in self.results:
                    append(self.results_path,result);self.results[key]=result
        for key,result in self.results.items():
            if key not in known or result.get('case_sha256')!=digest(known[key][0]):
                raise ContractError('Existing result case identity differs')
            read_json_blob(result['author_artifact'])
        for key,(case,arm) in known.items():
            if key in self.results:
                continue
            rids=self.case_requests(case,arm)
            if rids:
                for rid in rids:
                    if rid not in self.ends:
                        end=self._end_base(self.starts[rid])
                        end.update(outcome='interrupted_unknown',usage=None,unknown_usage=True,
                            error_type='InterruptedOwnerWithoutCommittedResponse',seconds=None,
                            recovered_without_model=True,unix=time.time())
                        self._commit_event(end)
                result=self.result_base(case,arm)
                result.update(outcome_known=False,known_execution_failure=False,
                    error_type='InterruptedPriorPhysicalAttempt',physical_request_ids=rids,
                    physical_outcomes_known=self.physical_known(rids),seconds=None,
                    recovery_without_model=True)
                self.commit_terminal(case,arm,result,None)

    def result_base(self,case,arm):
        return dict(**self._identity(case,arm),split=case['split'],doc_id=case['doc_id'],
            pdf_sha256=case['pdf_sha256'],dataset_index=case.get('dataset_index'),
            t063_exposure=case.get('t063_exposure'),question=case['question'],
            predicted_answer='',execution_status='failed',outcome_known=True,
            known_execution_failure=True,physical_request_ids=[],owner_id=self.owner_id)

    def begin_case(self,case,arm):
        key=case['sample_id'],arm
        if key in self.results or self.case_requests(case,arm):
            raise ContractError('Terminal/physically attempted case cannot be dispatched')
        self.current_case,self.current_arm,self.request_ids=case,arm,[]
        attempt=dict(**self._identity(case,arm),split=case['split'],owner_id=self.owner_id,
            attempt_id=uuid.uuid4().hex,started_unix=time.time(),owner_pid=os.getpid())
        append(self.attempts_path,attempt);self.attempts.append(attempt)
        return Journal(self)

    def commit_terminal(self,case,arm,result,author_payload):
        key=case['sample_id'],arm
        if key in self.results:
            raise ContractError('Case already has terminal outcome')
        result=dict(result)
        result.update(finished_unix=result.get('finished_unix',time.time()))
        envelope=dict(schema=1,identity=self._identity(case,arm),result=result,author_result=author_payload)
        data=gzip.compress(encoded(envelope),mtime=0)
        spec=atomic_blob(self.art/'author_outputs'/_safe(arm)/(_safe(case['sample_id'])+'.json.gz'),data)
        result['author_artifact']=spec
        append(self.results_path,result);self.results[key]=result
        return result


class Journal:
    def __init__(self,store):
        self.store=store
        self.request_ids=store.request_ids

    def known(self):
        return self.store.physical_known(self.request_ids)

    def generate(self, *, llm,prompt_ids,sampling_params,images,videos,request_id,
                 messages,tools,source_prompt_ids=None):
        st=self.store
        if st.poisoned or st.fatal_error:
            raise UnresolvedGeneration('Native store is halted; no new dispatch')
        try:
            return self._generate(llm,prompt_ids,sampling_params,images,videos,request_id,
                                  messages,tools,source_prompt_ids)
        except (ContractError,DurabilityError) as exc:
            st.fatal_error=type(exc).__name__+': '+str(exc)
            raise
        except UnresolvedGeneration:
            raise
        except Exception as exc:
            st.fatal_error='UnexpectedJournalError: '+type(exc).__name__+': '+str(exc)
            raise ContractError(st.fatal_error) from exc

    def _generate(self,llm,prompt_ids,sampling_params,images,videos,request_id,messages,tools,source_prompt_ids):
        st=self.store
        if videos:
            raise ContractError('Frozen PDF cohort has no video input')
        if time.time()>=st.plan['deadline_unix']:
            raise ContractError('Frozen generation deadline reached')
        cap=min(24002,st.plan.get('limits',{}).get('generation_physical',24002))
        if len(st.starts)>=cap:
            raise ContractError('Frozen global physical generation cap exhausted')
        if len(st.request_ids)>=st.plan['runtime']['max_assistant_turns']:
            raise ContractError('Frozen per-case native generation cap exhausted')
        if not isinstance(source_prompt_ids,list) or any(type(t) is not int or t<0 for t in list(prompt_ids)+source_prompt_ids):
            raise ContractError('Original and backend prompt token IDs are required')
        from vllm import SamplingParams
        params=dict(sampling_params)
        if params.get('seed')!=st.plan['runtime']['seed']:
            raise ContractError('Native seed differs from frozen shared seed')
        backend_params=SamplingParams(**params)
        rid=len(st.starts)+1
        identity=st._identity(st.current_case,st.current_arm)
        payload=dict(prompt_token_ids=list(prompt_ids),source_prompt_ids=list(source_prompt_ids),
            sampling_params=params,images=serial(images or [],st.art/'wire_images'),
            messages=serial(messages,st.art/'wire_images'),tools=serial(tools,st.art/'wire_images'),
            videos=None,author_request_id=request_id)
        base=st.art/'generation_wire'/f'{rid:06d}'
        spec=atomic_blob(base.with_suffix('.request.json.gz'),gzip.compress(encoded(payload),mtime=0))
        start=dict(**identity,event='start',request_id=rid,owner_id=st.owner_id,
            split=st.current_case['split'],author_request_id=request_id,payload_sha256=digest(payload),
            request=spec,prompt_tokens=len(prompt_ids),images=len(images or []),unix=time.time(),retries=0)
        st._commit_event(start)
        st.request_ids.append(rid)
        begun=time.monotonic()
        end=st._end_base(start)
        try:
            prompt={'prompt_token_ids':list(prompt_ids)}
            if images:
                prompt['multi_modal_data']={'image':images}
            outputs=llm.generate([prompt],backend_params,use_tqdm=False)
        except Exception as exc:
            end.update(outcome='unknown_or_failed',error_type=type(exc).__name__,error_message=str(exc),
                usage=None,unknown_usage=True,unix=time.time(),seconds=time.monotonic()-begun)
            st._commit_event(end);st.poisoned=True
            raise UnresolvedGeneration('Native generation unresolved; never retry this case') from exc
        if len(outputs)!=1 or len(outputs[0].outputs)!=1:
            end.update(outcome='unknown_or_failed',error_type='NativeOutputContract',usage=None,
                unknown_usage=True,unix=time.time(),seconds=time.monotonic()-begun)
            evidence=dict(identity={k:start[k] for k in ('plan_sha256','sample_id','arm','case_sha256','request_id','payload_sha256')},
                          malformed_native_outputs=serial(outputs,st.art/'wire_images'))
            end['response']=atomic_blob(base.with_suffix('.malformed.json.gz'),gzip.compress(encoded(evidence),mtime=0))
            st._commit_event(end)
            raise ContractError('Expected one native request output and one candidate')
        output=outputs[0];completion=output.outputs[0]
        usage=dict(prompt_tokens=len(output.prompt_token_ids or []),completion_tokens=len(completion.token_ids))
        raw=dict(identity={k:start[k] for k in ('plan_sha256','sample_id','arm','case_sha256','request_id','payload_sha256')},
            request_id=rid,backend_request_id=output.request_id,prompt=output.prompt,
            prompt_token_ids=output.prompt_token_ids,finished=output.finished,metrics=serial(output.metrics,st.art/'wire_images'),
            num_cached_tokens=getattr(output,'num_cached_tokens',None),usage=usage,
            output=dict(index=completion.index,text=completion.text,token_ids=list(completion.token_ids),
                finish_reason=completion.finish_reason,stop_reason=completion.stop_reason,
                cumulative_logprob=completion.cumulative_logprob,logprobs=serial(completion.logprobs,st.art/'wire_images')))
        end.update(outcome='received',response=atomic_blob(base.with_suffix('.response.json.gz'),gzip.compress(encoded(raw),mtime=0)),
            usage=usage,unknown_usage=False,backend_expanded_prompt_matches_source=list(output.prompt_token_ids or [])==source_prompt_ids,
            unix=time.time(),seconds=time.monotonic()-begun)
        st._commit_event(end)
        if not end['backend_expanded_prompt_matches_source'] or output.finished is not True:
            raise ContractError('Native expanded IDs/finished state differ from author contract')
        return output
