#!/usr/bin/env python3
"""CPU-only public implementation audit. No model, network client, GPU or training.

Run from any directory with Python 3.11+. Only open_source_audit.json is written.
Repository identities are fixed; no author source is modified. Bounded --help
probes run with CUDA hidden and bytecode writing disabled. Paper/release facts
are prior primary-source observations, not refreshed network queries.
"""
from __future__ import annotations

import doctest
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import random
import subprocess

OUT = Path(__file__).resolve().parent
ART = Path('/home/yzx/doct/artifacts/literature/T063_audit')
PY = '/home/yzx/doct/artifacts/T057/venv/bin/python'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(path, *args):
    return subprocess.run(['git', '-C', str(path), *args], capture_output=True,
                          text=True, check=True).stdout.strip()


def repo(name, expected, entrypoints, license_name):
    path = ART / name
    commit = git(path, 'rev-parse', 'HEAD')
    if commit != expected:
        raise ValueError(f'Author repository changed: {name}: {commit}')
    tracked = git(path, 'ls-tree', '-r', '--name-only', 'HEAD').splitlines()
    return dict(path=str(path), remote=git(path, 'remote', 'get-url', 'origin'),
                commit=commit, commit_time=git(path, 'show', '-s', '--format=%cI'),
                tracked_files=len(tracked), license=license_name,
                license_files=[p for p in tracked if Path(p).name.lower().startswith(('license', 'copying'))],
                entrypoints={p: {'exists': (path/p).is_file(), 'sha256': sha(path/p) if (path/p).is_file() else None}
                             for p in entrypoints}, tracked_source_changed=bool(git(path, 'status', '--short', '--untracked-files=no')))


def help_probe(path, script):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([PY, '-B', script, '--help'], cwd=path, env=env,
                            capture_output=True, text=True, timeout=30)
    return dict(command=[PY, '-B', script, '--help'], cuda_visible_devices='',
                exit_code=result.returncode, stdout=result.stdout[-3000:], stderr=result.stderr[-4000:])


def pear_cpu():
    source = ART/'PEAR/core/topology.py'
    spec = importlib.util.spec_from_file_location('official_pear_topology_cpu_audit', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    doc = doctest.testmod(module)
    n = 5
    graph = module.make_base_topology('k_regular', n, rng=random.Random(3), degree=2)
    answers = {1:'A',2:'B',3:'A',4:'C',5:'B'}
    confidence = {1:5.,2:2.,3:4.,4:1.,5:3.}
    influence = {1:.7,2:.2,3:.5,4:.1,5:.3}
    weights = dict(alpha_targeted_cross=.2, alpha_influence=.7, alpha_low_confidence=.7)
    perms = list(itertools.permutations(range(1, n+1)))
    error, pairs = 0., 0
    for permutation in perms:
        state = [{permutation[k-1]:v for k,v in values.items()}
                 for values in (answers,confidence,influence)]
        for candidate in perms:
            first = module.score_state_permutation(graph,candidate,answers=answers,
                         confidences=confidence,influence=influence,**weights)[0]
            moved = [permutation[k-1] for k in candidate]
            second = module.score_state_permutation(graph,moved,answers=state[0],
                         confidences=state[1],influence=state[2],**weights)[0]
            error = max(error,abs(first-second)); pairs += 1
    if error > 1e-12 or doc.failed:
        raise ValueError('Official PEAR CPU score check failed')
    star = module.make_base_topology('star',3)
    state = dict(answers={i:'A' for i in range(1,4)},
                 confidences={i:3. for i in range(1,4)},
                 influence={i:0. for i in range(1,4)})
    selected,_ = module.state_aware_permutation(3,random.Random(1),star,
                   candidates=1,**state,**weights)
    actual = module.apply_perm_to_topology(star,selected)
    expected = module.apply_perm_to_topology(actual,[2,1,3])
    if actual == expected:
        raise ValueError('Expected finite-candidate counterexample disappeared')
    return dict(source=str(source),source_sha256=sha(source),
                topology_doctests=dict(attempted=doc.attempted,failed=doc.failed),
                score_relabeling=dict(candidate_relabeling_pairs=pairs,max_abs_error=error,passed=True),
                finite_candidate_counterexample=dict(n=3,base='star',candidates=1,
                    symmetric_state=state,selected=selected,actual=actual,
                    expected_after_swap_1_2=expected,exact_equivariance=False),
                default_mc_analytic_boundary='For 100 candidates with a fixed identity plus 99 uniform samples and equal-score symmetric states, base star hub probability is .34, other hubs .33. This is a distribution calculation, not a model experiment.',
                interpretation='The official score is label-compatible in this exhaustive check. The finite MC candidate construction is not exactly closed under relabeling; the paper theorem does not unconditionally certify the released sampler.',
                paper_performance_reproduced=False)


def main():
    pear = repo('PEAR','e0f9a87ee3c91d9b06d89ccb02dfa8632f4292e6',
                ['main.py','core/topology.py','runner/experiment.py','data/tasks.py','data/loaders.py'],'MIT')
    pear.update(paper='https://arxiv.org/html/2606.20621v2',
        source_release_confirmed=True, canonical_help_probe=help_probe(ART/'PEAR','main.py'),
        data_history=git(ART/'PEAR','log','--all','--oneline','--','data'),
        feasibility='PARTIAL_OFFICIAL_CODE: pure router runs on CPU; canonical CLI fails before model construction because the public repository lacks data.tasks and benchmark files.',
        qwen_transfer='Text-only OpenAI-compatible backend could use a local Qwen endpoint after an explicitly recorded task/data adapter. No image or document-tool interface is supplied. This would be a modified reproduction, not an untouched upstream run.',
        mathematical_boundary=pear_cpu())
    asen = repo('ASEN','840198286cffb10dc4758a431494a0de2e525d01',
                ['SyntheticTaskSeq/equiv_experiments.py','SyntheticTaskSeq/inv_regression.py','SyntheticTaskSeq/models/Multi_GAT.py'],
                'NO_EXPLICIT_LICENSE_FOUND_IN_TRACKED_TREE')
    asen.update(paper='https://arxiv.org/html/2603.19486v1',
        accepted_primary_source='https://openreview.net/pdf/06a8d84d449f865b14fa714d92297fb9a0eab802.pdf',
        source_release_confirmed=True, canonical_help_probe=help_probe(ART/'ASEN','SyntheticTaskSeq/equiv_experiments.py'),
        feasibility='PUBLIC_TRAINING_SOURCE: current environment lacks torch_geometric; classification training also contains unconditional torch.cuda.synchronize despite a CPU device fallback. No training or pretrained-model quality reproduced.',
        mathematical_boundary='True subgroup-equivariant GNN construction: base network is permutation equivariant; auxiliary edge-orbit structure breaks excess symmetry. The practical 2-closure may preserve too much symmetry.',
        qwen_transfer='Not a document agent and does not reuse Qwen weights or prompts. A new GNN controller would be an adaptation, not a direct Qwen/Agent reproduction.')
    insight = repo('InSight-doc','25c630fc1f73eca54fec0b25d0c95b48edbfd822',
                ['scripts/evaluate_insight_doc.sh','insight_agent_core/standalone.py','insight_agent_core/insight_qwen_agent.py','insight_agent_core/configs/insight_qwen_agent_core_zoom_factor2_area3500_rescale025.yaml'],'Apache-2.0')
    insight.update(paper='https://arxiv.org/abs/2608.10628',source_release_confirmed=True,
        checkpoint='https://huggingface.co/InSight-doc/InSight-doc-8B',
        feasibility='SELECTED_FOR_T063: official token-level core, image zoom tool and released 8B checkpoint are available; model download, local adapter compatibility and actual generation are audited separately.',
        comparison_boundary='Author InSight-doc-8B versus Qwen3-VL-8B-Instruct under the same author core; this is an 8B checkpoint comparison and not an unchanged Qwen3.5-9B backbone ablation. No full paper benchmark reproduction or SOTA claim follows from a small development cohort.')
    tos = dict(paper='https://arxiv.org/html/2609.32939v1',
        author_page='https://liangqiy.com/',status='UNCONFIRMED_PUBLIC_IMPLEMENTATION',
        checks='Paper links and author publication listing examined on 2026-11-19; no corresponding code link found. Other author projects have explicit Code links. Bounded exact-title and DivvyBench searches found no verified author repository.',
        commit=None,license=None,entrypoint=None,
        mechanism='Public roles plus role gating and task coupling decide exclusive, joint or sequential work. Recreating its prompts is an independent reimplementation, not official-source reproduction.')
    delegated = {
      'CGDP':dict(paper='https://arxiv.org/html/2605.07042v1',status='UNCONFIRMED_PUBLIC_IMPLEMENTATION',
           checks='Runner audit read the official 25-page PDF and hyperlinks, inspected the 32 public repositories of author Chinmaya-Kausik and exact-title repository search; no verified CGDP/PBAI experimental repository found. Appendix prompts or a src/orchestrator textual mention are not a code release.',commit=None,license=None,entrypoint=None),
      'MARDoc':dict(paper='https://arxiv.org/abs/2606.05749',status='UNCONFIRMED_PUBLIC_IMPLEMENTATION',
           checks='Runner audit examined the official 19-page PDF and exact searches; no verified author source or weights link.',commit=None,license=None,entrypoint=None),
      'GRAM':dict(paper='https://aclanthology.org/2026.findings-emnlp.1183/',status='UNCONFIRMED_PUBLIC_IMPLEMENTATION',
           checks='Runner audit examined the official 23-page PDF; no verified author source/weights. Original GRPO training uses sub-4B models; role prompts on 9B are not a reproduction of trained GRAM.',commit=None,license=None,entrypoint=None),
    }
    tiermem = repo('Tiermem','d0d3896e917117ba0fcc1501e2b2dae891d2a2e3',
                   ['test_TierMem_locomo_multi.py','src/memory/linked_view_system.py'],'MIT')
    tiermem.update(status='SOURCE_CONFIRMED_BUT_NOT_LOCALLY_EXECUTED',
        checkpoint='https://huggingface.co/FreedomIntelligence/TierMem',
        delegated_model_metadata=dict(revision='246c1908564885ec660b79ff94c2290fbc39afb3',license='CC-BY-4.0',
            architecture='Qwen3ForCausalLM',hidden_size=1024,layers=28,training_rlhf_type='grpo',
            weight_head_status=200,weight_bytes=1192135096,weights_downloaded_by_runner=False),
        feasibility='Runner found missing qdrant-client/tantivy/fastembed/json-repair/sentence-transformers and absent default data/locomo/locomo10.json. Default embedding uses text-embedding-3-small; one Qwen generation endpoint does not provide that embedding service.',
        fallback_boundary='Runner source review found LLM initialization falling back to FakeLLM, mem0 initialization falling back to in-memory storage, and observe automatic retries. These need explicit prevention/accounting before any genuine reproduction.',
        qwen_transfer='Memory system with external embedding/storage dependencies and a small trained model, not a direct document visual perception baseline.')
    obj = dict(schema=1,experiment='T063',review_date_client='2026-11-19',
        scope='Public implementation/reproduction feasibility audit. CPU-only; no model API, GPU, model inference, training, private truth, or standing labels. No author source edited.',
        selected='InSight-doc official core and 8B checkpoint comparison; runtime/data/model audits separate.',
        methods={'InSight-doc':insight,'PEAR':pear,'Theory of Scene':tos,'ASEN':asen,'TierMem':tiermem,**delegated},
        delegated_provenance='CGDP/MARDoc/GRAM/TierMem paper/network details were supplied by /root/runner_feasibility after read-only primary-source audit; this script independently verifies cloned Tiermem repository identity/entrypoints, not those remote searches.',
        reproducibility=dict(script=str(Path(__file__).resolve()),script_sha256=sha(__file__),command='python3 research/results/T063/open_source_audit.py',network_requests_by_script=0,model_calls=0,gpu_actions=0),
        conclusion='A paper mechanism, a public code release, an executable core, and reproduced benchmark quality are separate claims. PEAR is partial and its finite sampler has a theorem boundary; ToS/CGDP/MARDoc/GRAM public implementations are unconfirmed; ASEN is a separate GNN training method without a located explicit license; InSight-doc is the concrete selected official-code experiment, subject to separate preflight.')
    (OUT/'open_source_audit.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'path':str(OUT/'open_source_audit.json'),'methods':list(obj['methods']),
          'pear_score_checks':pear['mathematical_boundary']['score_relabeling'],
          'pear_help_exit':pear['canonical_help_probe']['exit_code'],
          'asen_help_exit':asen['canonical_help_probe']['exit_code'],'model_calls':0,'gpu_actions':0}))


if __name__ == '__main__':
    main()
