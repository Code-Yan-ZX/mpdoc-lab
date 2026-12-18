"""Durable native-vLLM generations; each recorded start consumes budget once."""
from __future__ import annotations

import dataclasses
import gzip
import hashlib
import io
import math
from pathlib import Path
import time

from .common import ART, OUT, append, digest, encoded, rows, sha


def blob(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Immutable wire file already differs: ' + str(path))
    else:
        with path.open('xb') as stream:
            stream.write(data)
            stream.flush()
            import os
            os.fsync(stream.fileno())
    return dict(path=str(path), sha256=sha(path), bytes=len(data))


def read_blob(spec):
    data = Path(spec['path']).read_bytes()
    if len(data) != spec['bytes'] or hashlib.sha256(data).hexdigest() != spec['sha256']:
        raise ValueError('Native wire changed: ' + spec['path'])
    return data


def serial(value, image_root=ART / 'wire_images'):
    """Lossless PIL snapshots and JSON forms of metadata, without repr-only images."""
    from PIL import Image
    if isinstance(value, Image.Image):
        stream = io.BytesIO()
        value.save(stream, format='PNG')
        data = stream.getvalue()
        spec = blob(Path(image_root) / (hashlib.sha256(data).hexdigest() + '.png'), data)
        return dict(image=spec, mode=value.mode, width=value.width, height=value.height)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {'nonfinite_float': str(value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): serial(v, image_root) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(v, image_root) for v in value]
    if dataclasses.is_dataclass(value):
        return {f.name: serial(getattr(value, f.name), image_root) for f in dataclasses.fields(value)}
    if hasattr(value, 'tolist'):
        return serial(value.tolist(), image_root)
    if hasattr(value, '__dict__'):
        return {'object_type': type(value).__name__, 'fields': serial(vars(value), image_root)}
    raise TypeError('Cannot durably encode ' + type(value).__name__)


class Journal:
    def __init__(self, plan, plan_sha256, arm, case, *, out=OUT, art=ART):
        self.plan, self.ph, self.arm, self.case = plan, plan_sha256, arm, case
        self.out, self.art = Path(out), Path(art)
        self.path = self.out / 'generation_requests.jsonl'
        events = rows(self.path)
        if any(e['plan_sha256'] != self.ph for e in events):
            raise ValueError('Foreign native generation journal')
        self.starts = {e['request_id']: e for e in events if e['event'] == 'start'}
        self.ends = {e['request_id']: e for e in events if e['event'] == 'end'}
        if (len(self.starts) + len(self.ends) != len(events)
                or set(self.starts) != set(range(1, len(self.starts) + 1))
                or not set(self.ends) <= set(self.starts)):
            raise ValueError('Invalid or duplicate native request journal')
        if any(e['sample_id'] == case['sample_id'] and e['arm'] == arm for e in self.starts.values()):
            raise RuntimeError('Case has prior physical work; no automatic replay')
        self.request_ids = []

    def generate(self, *, llm, prompt_ids, sampling_params, images, videos,
                 request_id, messages, tools, source_prompt_ids=None):
        if videos:
            raise ValueError('This frozen PDF experiment has no video input')
        if time.time() >= self.plan['deadline_unix']:
            raise RuntimeError('Frozen generation deadline reached')
        if len(self.starts) >= self.plan['limits']['generation_physical']:
            raise RuntimeError('Frozen physical generation budget exhausted')
        if any(type(x) is not int for x in prompt_ids):
            raise ValueError('Expected author token IDs')
        from vllm import SamplingParams
        params = dict(sampling_params)
        params.setdefault('seed', self.plan['runtime']['seed'])
        backend_params = SamplingParams(**params)
        rid = len(self.starts) + 1
        base = self.art / 'generation_wire' / f'{rid:05d}'
        payload = dict(prompt_token_ids=prompt_ids, source_prompt_ids=source_prompt_ids,
                       sampling_params=params, images=serial(images or []),
                       messages=serial(messages), tools=serial(tools), videos=None,
                       author_request_id=request_id)
        start = dict(event='start', request_id=rid, arm=self.arm,
                     sample_id=self.case['sample_id'], split=self.case['split'],
                     plan_sha256=self.ph, case_sha256=digest(self.case),
                     author_request_id=request_id, payload_sha256=digest(payload),
                     request=blob(base.with_suffix('.request.json.gz'), gzip.compress(encoded(payload), mtime=0)),
                     prompt_tokens=len(prompt_ids), images=len(images or []),
                     unix=time.time(), retries=0)
        append(self.path, start)
        self.starts[rid] = start
        self.request_ids.append(rid)
        begun = time.monotonic()
        end = dict(event='end', request_id=rid, arm=self.arm, sample_id=self.case['sample_id'],
                   split=self.case['split'], plan_sha256=self.ph)
        try:
            prompt = {'prompt_token_ids': prompt_ids}
            if images:
                prompt['multi_modal_data'] = {'image': images}
            outputs = llm.generate([prompt], backend_params, use_tqdm=False)
            if len(outputs) != 1 or len(outputs[0].outputs) != 1:
                raise ValueError('Expected one native output and one candidate')
            output = outputs[0]
            completion = output.outputs[0]
            raw = dict(request_id=rid, backend_request_id=output.request_id, prompt=output.prompt,
                       prompt_token_ids=output.prompt_token_ids,
                       finished=output.finished, metrics=serial(output.metrics),
                       num_cached_tokens=getattr(output, 'num_cached_tokens', None),
                       output=dict(index=completion.index, text=completion.text,
                                   token_ids=list(completion.token_ids),
                                   finish_reason=completion.finish_reason,
                                   stop_reason=completion.stop_reason,
                                   cumulative_logprob=completion.cumulative_logprob,
                                   logprobs=serial(completion.logprobs)))
            end.update(outcome='received',
                       response=blob(base.with_suffix('.response.json.gz'), gzip.compress(encoded(raw), mtime=0)),
                       usage=dict(prompt_tokens=len(output.prompt_token_ids or []),
                                  completion_tokens=len(completion.token_ids)), unknown_usage=False,
                       backend_expanded_prompt_matches_source=(list(output.prompt_token_ids or []) == source_prompt_ids)
                           if source_prompt_ids is not None else None)
        except Exception as exc:
            end.update(outcome='unknown_or_failed', error_type=type(exc).__name__,
                       error_message=str(exc), usage=None, unknown_usage=True)
            error = exc
        else:
            error = None
        end.update(unix=time.time(), seconds=time.monotonic() - begun)
        append(self.path, end)
        self.ends[rid] = end
        if error is not None:
            raise RuntimeError('Native generation unresolved; no automatic retry') from error
        if end.get('backend_expanded_prompt_matches_source') is False:
            raise RuntimeError('Native backend expanded prompt differs from exact author processor IDs')
        return output

    def known(self):
        return all(self.ends.get(rid, {}).get('outcome') == 'received' for rid in self.request_ids)
