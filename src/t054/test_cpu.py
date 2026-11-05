"""CPU-only integration checks: official tools, archive/rechain, and transport."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import tempfile
from pathlib import Path

from .common import ART, OUT, ROOT, UPSTREAM, import_upstream, plan, rows, save
from .transport import ChatBackend, responses_to_chat


def smoke():
    import_upstream()
    from docatlas.agent.dispatch import SkillDispatcher, SkillResult, _extract_text_and_images, _model_args_to_argv
    from docatlas.agent.loop import AgentLoop
    from docatlas.agent.post_note import PostNoteHooks
    from docatlas.prompt_composer import build_tool_schemas, compose_system_prompt
    from docatlas.session import DocEnv, SessionStore
    from docatlas.skill_loader import load_skills
    from docatlas.skills._common.markdown_reader import MarkdownReader

    cfg = plan()
    cases = rows(cfg['cases_path'])
    documents = json.loads(Path(cfg['docs_path']).read_text())
    mapped_pages = mapped_images = missing_refs = 0
    for doc in documents.values():
        reader = MarkdownReader(doc['markdown_root'], doc['doc_stem'])
        for page in range(1, doc['pages'] + 1):
            data = reader.read_page(page)
            assert data is not None, (doc['doc_id'], page)
            mapped_pages += 1
            mapped_images += len(data.image_paths)
            missing_refs += sum(path is None for path in data.image_paths)
    assert missing_refs == 0, f'{missing_refs} MinerU markdown figures could not be resolved'

    temporary = Path(tempfile.mkdtemp(prefix='integration-', dir=ART / 'cpu'))
    case = cases[0]
    document = documents[case['input']['doc_id']]
    tree_path = temporary / 'tree.json'
    save(tree_path, {'doc_name': document['doc_stem'], 'structure': [
        {'title': 'CPU fixture only', 'node_id': '0001', 'start_index': 1,
         'end_index': document['pages'], 'summary': 'Fixture does not answer a research question.'}]})
    session = SessionStore.new(DocEnv(pdf_path=case['pdf_path'], markdown_dir=document['markdown_root'],
             doc_id=document['doc_stem'], tree_json_path=str(tree_path)),
             question='CPU tool wiring fixture', sessions_root=temporary / 'sessions')
    skills = load_skills([UPSTREAM / 'docatlas/skills' / n for n in ('search', 'read', 'note', 'review')])
    from .adapter import strict_dispatcher
    dispatcher = strict_dispatcher(skills,
        session_args={'pdf': case['pdf_path'], 'markdown_dir': document['markdown_root'], 'doc_id': document['doc_stem']},
        python_executable=str(ROOT / 'scripts/t054_python.py'), session_file=session.path,
        extra_env={'HARNESS_MAX_PAGES_PER_READ': '3', 'HARNESS_ENABLE_MEMORY': '1',
                   'HARNESS_ENABLE_TREE_ANNOTATE': '1'})

    class CPUDispatcher:
        calls = []

        def call(self, name, args):
            self.calls.append(name)
            if name not in {'search', 'review'}:
                return dispatcher.call(name, args)
            target = UPSTREAM / f'docatlas/skills/{name}/scripts/run.py'
            spec = importlib.util.spec_from_file_location(f't054_cpu_{name}', target)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.call_responses = lambda **kwargs: json.dumps(
                {'rationale': 'CPU fixture', 'node_list': ['0001']} if name == 'search'
                else {'rationale': 'CPU fixture', 'selected_note_ids': [1]})
            output = io.StringIO()
            prior = os.environ.get('HARNESS_SESSION_FILE')
            os.environ['HARNESS_SESSION_FILE'] = str(session.path)
            try:
                with contextlib.redirect_stdout(output):
                    rc = module.main(_model_args_to_argv(args, next(s.parameters_schema for s in skills if s.name == name)))
            finally:
                if prior is None:
                    os.environ.pop('HARNESS_SESSION_FILE', None)
                else:
                    os.environ['HARNESS_SESSION_FILE'] = prior
            assert rc == 0, (name, output.getvalue())
            payload = json.loads(output.getvalue())
            text, images, labels = _extract_text_and_images(name, payload)
            return SkillResult(name, True, text, images, labels, raw_json=payload)

    class FakeRecorder:
        requests = []
        turns = [('search', {'query': 'CPU fixture'}),
                 ('read', {'pages': '1', 'with_image': True}),
                 ('note', {'found': 'CPU integration fixture only', 'plan': 'Finish fixture',
                           'evidence': [{'type': 'text', 'source': 'Page 1', 'content': 'CPU fixture'}]}),
                 ('review', {'query': 'CPU fixture'}), (None, None)]
        cfg = {'online_output_tokens': 16384}

        def request(self, messages, **kwargs):
            self.requests.append({'messages': messages, **kwargs})
            step = len(self.requests) - 1
            name, args = self.turns[step]
            message = {'role': 'assistant', 'content': None}
            if name:
                message['tool_calls'] = [{'id': f'fixture-{step}', 'type': 'function',
                                         'function': {'name': name, 'arguments': json.dumps(args)}}]
            else:
                message['content'] = 'Final answer: CPU fixture\n\nReasoning: CPU fixture.'
            return {'id': f'fixture-response-{step}', 'choices': [{'message': message, 'finish_reason': 'stop'}],
                    'usage': {'prompt_tokens': 0, 'completion_tokens': 0}}

    fake = FakeRecorder()
    calls = CPUDispatcher()
    loop = AgentLoop(backend=ChatBackend(fake), dispatcher=calls, tool_schemas=build_tool_schemas(skills),
         system_prompt=compose_system_prompt(skills, memory_enabled=True, tree_annotate_enabled=True,
                                            benchmark_mode=True, max_pages_hint=3),
         max_turns=8, max_input_images=32, session_store=session,
         post_note_hooks=PostNoteHooks(archive_enabled=True, tree_annotate_enabled=True))
    result = loop.run('CPU fixture: this is not a benchmark answer.')
    assert result.error is None, result.error
    assert calls.calls == ['search', 'read', 'note', 'review'], calls.calls
    assert result.answer.startswith('Final answer: CPU fixture'), result.answer
    assert any(t.archived_count for t in result.turns), 'Official memory archive did not fire'
    assert any(any(m.get('role') == 'tool' for m in r['messages']) for r in fake.requests)
    assert any(any(isinstance(m.get('content'), list) and any(p.get('type') == 'image_url' for p in m['content'])
                       for m in r['messages']) for r in fake.requests), 'Image followup lost'
    assert any('(archived)' in json.dumps(r['messages']) for r in fake.requests), 'Archived mirror not resent'
    for request in fake.requests:
        pending = set()
        for message in request['messages']:
            pending.update(t['id'] for t in message.get('tool_calls') or [])
            if message['role'] == 'tool':
                assert message['tool_call_id'] in pending, 'Tool ID orphaned during conversion'
    session.refresh_from_disk()
    assert session.notes.analysis_entries(), 'Official Note did not persist'
    assert 'page_findings' in json.dumps(session.tree), 'Official tree annotation did not fire'
    oversized = dispatcher.call('read', {'pages': '1-4'})
    assert not oversized.ok, 'Read cap not enforced'
    bad_boolean = dispatcher.call('read', {'pages': '1', 'with_image': 'false'})
    assert not bad_boolean.ok and 'JSON type boolean' in bad_boolean.text_output
    bad_array = dispatcher.call('note', {'found': 'CPU fixture', 'evidence': '[{}]'})
    assert not bad_array.ok, 'JSON encoded string must not masquerade as evidence array'
    from .test_guards import run_guards
    guard_result = run_guards()
    from .test_service_ready import run_service_guards
    service_guards = run_service_guards()
    # Enter the actual PageIndex algorithm; stop at its first intercepted
    # generation boundary. No response is supplied and no tree is produced.
    from .adapter import build_tree
    class CPUGenerationBoundary(BaseException):
        pass
    class TreeRecorder:
        calls = []
        def __init__(self):
            self.cfg = cfg
        def request(self, messages, **kwargs):
            self.calls.append(kwargs)
            raise CPUGenerationBoundary()
    tree_recorder = TreeRecorder()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            build_tree(document, tree_recorder)
    except CPUGenerationBoundary:
        pass
    else:
        raise AssertionError('PageIndex did not reach its intercepted generation boundary')
    assert tree_recorder.calls and tree_recorder.calls[0]['stage'] == 'pageindex'
    receipt = dict(status='PASS', actual_model_requests=0, actual_judge_requests=0,
        mapped_pages=mapped_pages, mapped_figures=mapped_images, missing_figure_refs=missing_refs,
        integration_tools=calls.calls, conversation_fixture_turns=len(fake.requests),
        real_read_note_subprocesses=True, actual_upstream_search_review_parsers_with_cpu_stubs=True,
        archive_and_rechain=True, native_page_image_transport=True, read_3_page_cap_enforced=True,
        pageindex_algorithm_reaches_same9b_interception=True,
        bad_typed_tool_arguments_rejected=True, failure_injection_guards=guard_result,
        shared_ready_routing_guards=service_guards,
        fixture_path=str(temporary), source_text_not_scored=True)
    save(OUT / 'cpu_smoke.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))
