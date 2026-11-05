#!/home/yzx/doct/artifacts/T054/venv/bin/python
"""Official SkillDispatcher interpreter with same-9B auxiliary interception."""
import json
import os
from pathlib import Path
import runpy
import sys
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.t054.transport import Recorder

target = Path(sys.argv[1]).resolve()
if not str(target).startswith('/home/yzx/doct/artifacts/DocAtlas-T054/docatlas/skills/'):
    raise ValueError('Only pinned upstream skill entry points are allowed')
skill_name = target.parents[1].name
if skill_name in {'search', 'review'}:
    recorder = Recorder(os.environ['T054_RUNTIME_PATH'], os.environ['T054_SAMPLE_ID'])
    local_client = ModuleType('llm_client')
    local_client.call_responses = lambda **kwargs: recorder.aux(stage=skill_name, **kwargs)
    sys.modules['llm_client'] = local_client
sys.argv = sys.argv[1:]
runpy.run_path(str(target), run_name='__main__')
