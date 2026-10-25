"""Evaluation-only source categories fixed before any T035 generation.

These describe the reviewed source presentation, not whether an intervention
will work. They never enter the automatic selector or any model request.
"""
from __future__ import annotations

TEXT_OR_TABLE = frozenset(('0980','0338','0718','0322','0531','0592','0435',
                          '0803','0676','0141','0127','0653','0230','0078','0476','0071'))
PHOTOGRAPHIC_OBJECTS = frozenset(('0194','0106'))
VISUAL_GEOMETRY = frozenset(('0766','0089','0889','0744','0788','0829','0046','0756',
                            '0628','0775','0614','0664','0709','1006'))
GLOBAL_DOCUMENT_SCOPE = frozenset(('0766','0194','0592'))


def case_labels(sample_id, question, pages):
    suffix=sample_id.removeprefix('mmlb-')
    if suffix in TEXT_OR_TABLE:
        representation='text_or_table'
    elif suffix in PHOTOGRAPHIC_OBJECTS:
        representation='photographic_objects'
    elif suffix in VISUAL_GEOMETRY:
        representation='text_and_visual_geometry'
    else:
        raise ValueError('Unknown T035 source category')
    scope=('global_document_scope' if suffix in GLOBAL_DOCUMENT_SCOPE else
           'multiple_supplied_pages' if len(pages)>1 else 'single_supplied_page')
    return dict(diagnostic_scope=scope,representation=representation,
                diagnostic_label_policy='source categories fixed from original-image review before inference; not inferred from model outcomes')
