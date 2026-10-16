"""Explicit retrieve/read/feedback cycles; callbacks accept prediction-time data only.

This is execution machinery, not a claim that a controller's coverage statement is
true. Reported support remains model-reported and must be separately verified.
"""
from __future__ import annotations

from copy import deepcopy


def execute(question, candidates, *, max_cycles, page_budget, retrieve, read,
            decide, finalize, stop_early=True):
    if max_cycles < 1 or page_budget < 1:
        raise ValueError('Positive cycle and page budgets required')
    pool = list(dict.fromkeys(candidates))
    if any(isinstance(p, bool) or not isinstance(p, int) or p < 1 for p in pool):
        raise ValueError('Candidates must be positive physical PDF page integers')
    visited, rounds = [], []
    query, previous = question, None
    reason = 'cycle_budget_exhausted'
    for cycle in range(1, max_cycles+1):
        remaining = [p for p in pool if p not in visited]
        limit = min(5 if cycle == 1 else 2, page_budget-len(visited))
        if not remaining or limit <= 0:
            reason = 'candidate_pool_exhausted' if not remaining else 'page_budget_exhausted'
            break
        found = retrieve(query, list(visited), remaining, limit, deepcopy(previous))
        selected = list(dict.fromkeys(found.get('pages', [])))
        accepted = [p for p in selected if p in remaining][:limit]
        selection = dict(found, accepted_pages=accepted,
                         rejected_pages=[p for p in selected if p not in accepted])
        if not accepted:
            reason = 'no_new_pages'
            rounds.append(dict(cycle=cycle, search_query=query, retrieval=selection,
                               completed=False, pages=list(visited), new_pages=[]))
            break
        visited.extend(accepted)
        observation = read(question, sorted(visited))
        decision = decide(question, observation, sorted(visited),
                          [p for p in remaining if p not in accepted], cycle, deepcopy(previous))
        state = dict(cycle=cycle, search_query=query, retrieval=selection,
                     completed=True, pages=sorted(visited), new_pages=list(accepted),
                     observation=observation, decision=decision)
        rounds.append(deepcopy(state))
        support = decision.get('current_support', [])
        source_valid = bool(support) and all(r.get('page') in visited for r in support)
        supported_stop = (decision.get('action') == 'answer' and source_valid
                          and decision.get('coverage_complete') is True
                          and not decision.get('unresolved_requirements')
                          and observation.get('parse_valid') is True)
        # Structural checks do not turn a model's sufficiency judgment into fact.
        if stop_early and (supported_stop or decision.get('action') == 'abstain'):
            reason = 'controller_answer' if supported_stop else 'controller_uncertain'
            break
        gaps = decision.get('unresolved_requirements') or []
        proposed_query = observation.get('query_update')
        query = (proposed_query.strip() if isinstance(proposed_query, str) and proposed_query.strip()
                 else question + ('\nMissing evidence to seek: '+ '; '.join(str(g) for g in gaps) if gaps else ''))
        previous = deepcopy(decision)
    completed = [r for r in rounds if r['completed']]
    # One common finalization call at EVERY budget. No unread summaries or later
    # observations enter finalization. Exhaustion is uncertainty, not proven absence.
    final = finalize(question, deepcopy(completed[-1]) if completed else None, reason)
    return dict(question=question, max_cycles=max_cycles, page_budget=page_budget,
                completed_cycles=len(completed), retrieval_attempts=len(rounds),
                visited_pages=sorted(visited), rounds=rounds, stop_reason=reason,
                document_absence_proven=False, final=final)
