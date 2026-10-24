"""Bound a tiny development calibration to the domain actually observed."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from .calibrate import ReadabilityModel, get_readability_model as original_model


class BoundedReadability:
    def __init__(self, descriptor):
        self.descriptor = descriptor
        self.model = ReadabilityModel.from_dict(descriptor['base_model'])
        self.bounds = descriptor['feature_bounds']

    def __call__(self, features):
        # Do not turn incomplete groups into complete groups through clipping.
        if features['coverage'] < 1 - 1e-9:
            return 0.
        bounded = {k: min(float(hi), max(float(lo), float(features[k])))
                   for k, (lo, hi) in self.bounds.items()}
        bounded['coverage'] = features['coverage']
        return self.model(bounded)

    def to_dict(self):
        return self.descriptor


def get_readability_model(path=None):
    if path is None:
        return original_model()
    descriptor = json.loads(Path(path).read_text())
    if descriptor.get('kind') == 'bounded_calibrated_logistic':
        return BoundedReadability(descriptor)
    return ReadabilityModel.from_dict(descriptor)


def make_descriptor(source):
    source = Path(source)
    model = json.loads(source.read_text())
    return dict(kind='bounded_calibrated_logistic',
                base_model=model, feature_bounds=model['metadata']['feature_ranges'],
                source_model_path=str(source.resolve()),
                source_model_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                policy='Clip inputs to observed training feature ranges; enforce coverage before clipping.',
                selected_before_first_QA=True, hyperparameter_search=False)
