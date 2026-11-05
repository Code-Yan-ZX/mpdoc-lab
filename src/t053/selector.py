"""Pinned official ViSAR selector and source-only local tensor adapter.

No encoder, benchmark answer, annotation, or previous QA result is accepted.
The official selector class is vendored verbatim, with isolated imports.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

OFFICIAL_COMMIT = '1e007e5f7a051cbcabfbb95e2cb8b4bc32abe57f'
OFFICIAL_REPOSITORY = 'https://github.com/adrienmialland/ViSAR'
DEFAULTS = dict(top_T=50, block_size=4, weight_thr=0.0, top_j=None,
                top_p=None, gamma=100000, epsilon=0, top_s=None)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def tensor_digest(tensor):
    """Hash dtype/shape plus exact bytes, including bf16 without conversion."""
    import torch
    x = tensor.detach().contiguous().cpu()
    h = hashlib.sha256()
    h.update(json.dumps([str(x.dtype), list(x.shape)]).encode())
    h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def official_identity():
    from .official_adapter.retrievers import ViSARSelector
    path = Path(inspect.getsourcefile(ViSARSelector)).resolve()
    params = inspect.signature(ViSARSelector.score_pages_and_find_k_star).parameters
    assert {key: params[key].default for key in DEFAULTS} == DEFAULTS
    return dict(repository=OFFICIAL_REPOSITORY, commit=OFFICIAL_COMMIT,
                vendored_source=str(path), vendored_sha256=sha(path),
                defaults=DEFAULTS, algorithm='unmodified_official_ViSARSelector')


def select(query_embedding, page_embeddings, *, fixed_scores=None, caps=(5, 10)):
    """Return ordered one-based physical page IDs and full audit tensors.

    Query/page tensors retain their encoded normalization and padding. There
    is no renormalization, top-30 truncation, or ViSAR-Approx. The caps are
    applied after the unrestricted official k_star, as in its generator.
    ``fixed_scores`` should be the same encoder processor's MaxSim output.
    """
    import torch
    from .official_adapter.retrievers import ViSARSelector
    query = query_embedding
    if query.ndim == 3 and query.shape[0] == 1:
        query = query[0]
    pages = list(page_embeddings)
    if query.ndim != 2 or not pages or not bool(torch.isfinite(query).all()):
        raise ValueError('Require finite query and complete page multi-vectors')
    for page in pages:
        if (page.ndim != 2 or page.shape[1] != query.shape[1] or
                page.device != query.device or page.dtype != query.dtype or
                not bool(torch.isfinite(page).all())):
            raise ValueError('Page/query dimensions, dtype, device or finite check failed')
    if any(type(cap) is not int or cap < 1 for cap in caps):
        raise ValueError('Caps must be positive integers')
    if fixed_scores is None:
        fixed_scores = [(query @ page.T).amax(dim=1).sum().item() for page in pages]
    if len(fixed_scores) != len(pages):
        raise ValueError('MaxSim must cover all physical pages')
    fixed = torch.tensor(fixed_scores).sort(descending=True)
    if not bool(torch.isfinite(fixed.values).all()):
        raise ValueError('Nonfinite MaxSim scores')

    class Capture(ViSARSelector):
        def compute_weights(self, *args, **kwargs):
            self.weights = super().compute_weights(*args, **kwargs)
            if not all(bool(torch.isfinite(w).all()) for w in self.weights):
                raise ValueError('Official ViSAR produced nonfinite patch weights; no fallback')
            return self.weights

        def compute_sim_mat(self, *args, **kwargs):
            self.matrix = super().compute_sim_mat(*args, **kwargs)
            if not bool(torch.isfinite(self.matrix).all()):
                raise ValueError('Official ViSAR produced nonfinite similarity matrix; no fallback')
            return self.matrix

    selector = Capture()
    with torch.inference_mode():
        result = selector.score_pages_and_find_k_star(query, pages, **DEFAULTS)
    ranked = [int(p) + 1 for p in result['indexes']]
    fixed_ranked = [int(p) + 1 for p in fixed.indices.tolist()]
    k_star = int(result['k_star'])
    if not 1 <= k_star <= len(pages):
        raise ValueError('Official k_star outside page range; no fallback')
    arms = {}
    for cap in caps:
        arms['fixed' + str(cap)] = dict(pages=fixed_ranked[:cap])
        arms['visar' + str(cap)] = dict(pages=ranked[:k_star][:cap])
    details = dict(arms=arms, k_star=k_star, total_pages=len(pages),
                   fixed_ranked_pages=fixed_ranked,
                   fixed_ranked_scores=[float(v) for v in fixed.values.tolist()],
                   visar_ranked_pages=ranked,
                   visar_ranked_scores=[float(v) for v in result['scores']],
                   active_pages=[i + 1 for i, w in enumerate(selector.weights)
                                 if w.max().item() > DEFAULTS['weight_thr']],
                   patch_weight_summary=[dict(page_1based=i + 1, count=len(w),
                       positive=int((w > 0).sum().item()), minimum=w.min().item(),
                       maximum=w.max().item(), mean=w.float().mean().item())
                       for i, w in enumerate(selector.weights)],
                   official_latency_seconds=result['latency'],
                   similarity_matrix_sha256=tensor_digest(selector.matrix))
    return details, dict(similarity_matrix=selector.matrix.detach().cpu(),
                         patch_weights=[w.detach().cpu() for w in selector.weights])
