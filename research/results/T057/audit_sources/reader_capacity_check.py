"""Independent CPU-only T057 A-message capacity and page-encoder comparison."""
import ast
import base64
import hashlib
from io import BytesIO
import json
import logging
import math
import mimetypes
import os
from pathlib import Path
import time
from typing import Optional

import jinja2
from PIL import Image
import tokenizers

ROOT = Path('/home/yzx/doct/mpdoc-lab')
ART = Path('/home/yzx/doct/artifacts/T057')
MODEL = Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def function_from_source(path, name, namespace, assignments=()):
    tree = ast.parse(Path(path).read_text())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(selected) != 1:
        raise RuntimeError('Missing or duplicate source function')
    included = [n for n in tree.body if isinstance(n, ast.Assign) and
                any(isinstance(t, ast.Name) and t.id in assignments for t in n.targets)]
    module = ast.fix_missing_locations(ast.Module(body=included + selected, type_ignores=[]))
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace[name], hashlib.sha256(ast.dump(module, include_attributes=False).encode()).hexdigest()


def main():
    started = time.time()
    study = ROOT / 'src/t057/study.py'
    official = Path('/home/yzx/doct/artifacts/AgenticOCR-T057/src/agents/RAGAgent.py')
    public = ART / 'public_cases.jsonl'
    sources = {str(p): sha(p) for p in [study, official, public] +
               [MODEL / n for n in ('tokenizer.json', 'chat_template.jinja', 'preprocessor_config.json')]}
    # Compile only the pure message-builder function, never import a worker or server.
    builder, builder_ast = function_from_source(study, 'reader_payload',
        dict(json=json, Path=Path, BytesIO=BytesIO, base64=base64), ('QA_PROMPT',))
    encoder, encoder_ast = function_from_source(official, 'local_image_to_data_url',
        dict(os=os, mimetypes=mimetypes, Image=Image, BytesIO=BytesIO,
             base64=base64, Optional=Optional, logger=logging.getLogger('t057_cpu_capacity')))
    tokenizer = tokenizers.Tokenizer.from_file(str(MODEL / 'tokenizer.json'))
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])
    def fail(message):
        raise ValueError(message)
    env.globals['raise_exception'] = fail
    template = env.from_string((MODEL / 'chat_template.jinja').read_text())
    config = json.loads((MODEL / 'preprocessor_config.json').read_text())
    factor = config['patch_size'] * config['merge_size']
    cases = [json.loads(line) for line in public.read_text().splitlines() if line]
    assert len(cases) == 26
    checks, image_checks = [], []
    for case in cases:
        # Generation fields do not enter the chat-template/message capacity.
        payload, _ = builder(case, 'A', {'reader_generation': {}})
        packet = json.loads(Path(case['packet_path']).read_text())
        content = payload['messages'][0]['content']
        urls = [x['image_url']['url'] for x in content if x.get('type') == 'image_url']
        assert len(urls) == len(packet['pages']) == 5
        visual, grids = [], []
        for page, url in zip(packet['pages'], urls):
            assert url == encoder(page['image'], max_pixels=1024*1024)
            png = base64.b64decode(url.split(';base64,', 1)[1], validate=True)
            with Image.open(BytesIO(png)) as image:
                width, height = image.size
            assert width * height <= 1024*1024
            resized_h = max(factor, round(height/factor)*factor)
            resized_w = max(factor, round(width/factor)*factor)
            if resized_h*resized_w > config['size']['longest_edge']:
                ratio = math.sqrt(height*width/config['size']['longest_edge'])
                resized_h = max(factor, math.floor(height/ratio/factor)*factor)
                resized_w = max(factor, math.floor(width/ratio/factor)*factor)
            elif resized_h*resized_w < config['size']['shortest_edge']:
                ratio = math.sqrt(config['size']['shortest_edge']/(height*width))
                resized_h = math.ceil(height*ratio/factor)*factor
                resized_w = math.ceil(width*ratio/factor)*factor
            grid = [1, resized_h//config['patch_size'], resized_w//config['patch_size']]
            count = math.prod(grid)//config['merge_size']**2
            visual.append(count); grids.append(grid)
            image_checks.append(dict(sample_id=case['sample_id'], page=page['page'],
                a_encoded_sha256=hashlib.sha256(png).hexdigest(),
                official_b_encoder_byte_identical=True, encoded_dimensions=[width,height],
                image_grid_thw=grid, visual_tokens=count))
        rendered = template.render(messages=payload['messages'], add_generation_prompt=True,
                                   enable_thinking=False, tools=None, add_vision_id=False)
        assert rendered.count('<|image_pad|>') == len(visual)
        text_with_placeholders = len(tokenizer.encode(rendered, add_special_tokens=False).ids)
        tokens = text_with_placeholders + sum(visual)-len(visual)
        assert tokens+4096+512 <= 131072 and len(visual) <= 256
        checks.append(dict(sample_id=case['sample_id'], split=case['split'], arm='A',
            messages_sha256=digest(payload['messages']), input_tokens_estimate=tokens,
            text_tokens_including_image_placeholders=text_with_placeholders,
            visual_tokens=visual, image_grid_thw=grids, image_count=len(visual),
            reserved_output_tokens=4096, margin_tokens=512,
            spare_tokens_after_output_and_margin=131072-tokens-4096-512))
    for path, expected in sources.items():
        assert sha(path) == expected, 'Source changed during CPU check: '+path
    report = dict(status='PASS', started_unix=started, finished_unix=time.time(),
        method='Actual A messages from current source AST; saved 9B tokenizer/chat template and saved image resize/grid geometry; no weight loading',
        source_sha256=sources, reader_builder_ast_sha256=builder_ast,
        official_encoder_ast_sha256=encoder_ast, max_model_len=131072, max_images=256,
        cases=len(checks), page_encoder_pairs=len(image_checks),
        maximum_input_tokens=max(x['input_tokens_estimate'] for x in checks),
        minimum_spare_tokens=min(x['spare_tokens_after_output_and_margin'] for x in checks),
        checks=checks, page_encoder_checks=image_checks,
        actual_usage_requires_post_generation_crosscheck=True,
        dynamic_B_and_L_capacity='Future generated evidence/navigation is not known before model calls; runtime image/context caps and explicit known failures remain necessary; this receipt does not guarantee B/L capacity.',
        network_calls=0, model_calls=0, gpu_started=False, private_truth_opened=False)
    (ART / 'reader_capacity_cpu_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('status','cases','page_encoder_pairs','maximum_input_tokens','minimum_spare_tokens')}))


if __name__ == '__main__':
    main()
