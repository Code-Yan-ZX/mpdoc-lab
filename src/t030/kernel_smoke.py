"""Isolated inference-kernel smoke; no training or real-case quality selection."""
import importlib.metadata
import os

from .core import ART, OUT, SEED, rows, save, sha
from .runtime import Engine, verify_freeze


def main():
    verify_freeze()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise ValueError('GPU0 only')
    import fla
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    environment = dict(overlay=str(ART/'fla_overlay'), module_path=fla.__file__,
        overlay_manifest_sha256=sha(ART/'fla_overlay_manifest.json'),
        function_modules=[chunk_gated_delta_rule.__module__, fused_recurrent_gated_delta_rule.__module__],
        versions={n: importlib.metadata.version(n) for n in
                  ('torch', 'transformers', 'peft', 'triton', 'fla-core', 'flash-linear-attention')},
        script_sha256=sha(__file__), training_used_overlay=False,
        note='All formal generation uses this overlay; historical transport smoke used reference kernels.')
    save(OUT/'generation_environment.json', environment)
    sample = rows(OUT/'training/ordinary_val.jsonl')[0]
    engine = Engine()
    # Whitespace avoids reusing the earlier reference-kernel transport response.
    response = engine.call(sample['prompt']+'\n',
        [dict(path=sample['image_path'], sha256=sha(sample['image_path']), physical_page=1)],
        'base', 256, 'smoke:fla_inference', seed=SEED)
    if not response['text'].strip():
        raise RuntimeError('Empty FLA smoke response')
    save(OUT/'kernel_smoke.json', dict(passed=True, response=response,
                                     environment_sha256=sha(OUT/'generation_environment.json')))


if __name__ == '__main__':
    main()
