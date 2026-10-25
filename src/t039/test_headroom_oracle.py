from copy import deepcopy
from datetime import datetime, timezone
import unittest

from src.t039 import headroom_oracle as oracle


def fixture():
    case = dict(sample_id='x', pdf_sha256='a'*64, question_sha256='b'*64, total_pages=20)
    study = dict(started_unix=1000, source_mapping_deadline_unix=1000+8*3600)
    iso = lambda s: datetime.fromtimestamp(s, timezone.utc).isoformat()
    review = dict(schema_version=1, **{k: case[k] for k in ('sample_id','pdf_sha256','question_sha256')},
        reviewer_id='external_data', review_session_id='external_data:T039:headroom_positive_v1',
        judgments={k:'yes' for k in oracle.REQUIRED}, independence=dict(oracle.INDEPENDENCE),
        review_started_at_utc=iso(1100), review_completed_at_utc=iso(1200), support_pages=[2],
        viewed_pages=[dict(page_id=2)], source_witness='A full original source witness')
    return case, study, review, iso


class SourceMappingTests(unittest.TestCase):
    def test_boolean_yes_never_counts_as_tristate_yes(self):
        case, study, review, _ = fixture()
        review['judgments']['native_answer_compatible'] = True
        with self.assertRaisesRegex(ValueError, 'yes/no/unknown'):
            oracle.eligible_support(review, case, study)

    def test_unknown_compatibility_stays_neutral(self):
        case, study, review, _ = fixture()
        review['judgments']['native_answer_compatible'] = 'unknown'
        a = oracle.eligible_support(review, case, study)
        self.assertFalse(a['eligible'])
        self.assertIsNone(oracle.agree_support(a, a))

    def test_different_independently_supported_sets_are_not_merged(self):
        case, study, review, _ = fixture()
        left = oracle.eligible_support(review, case, study)
        other = deepcopy(review)
        other['support_pages'] = [3]
        other['viewed_pages'] = [dict(page_id=3)]
        right = oracle.eligible_support(other, case, study)
        self.assertTrue(left['eligible'] and right['eligible'])
        self.assertIsNone(oracle.agree_support(left, right))

    def test_budget_exceedance_is_unresolved_without_dropping_case(self):
        case, study, review, iso = fixture()
        review['review_completed_at_utc'] = iso(1701)
        result = oracle.eligible_support(review, case, study)
        self.assertIn('source_review_budget_exceeded', result['reasons'])
        self.assertFalse(result['eligible'])

    def test_unviewed_support_and_peer_exposure_are_hard_failures(self):
        case, study, review, _ = fixture()
        for version in ('unviewed', 'peer'):
            row = deepcopy(review)
            if version == 'unviewed':
                row['support_pages'] = [3]
            else:
                row['independence']['own_review_only'] = False
            with self.subTest(version=version), self.assertRaises(ValueError):
                oracle.eligible_support(row, case, study)

    def test_identical_certified_support_can_be_used(self):
        case, study, review, _ = fixture()
        a = oracle.eligible_support(review, case, study)
        self.assertEqual(oracle.agree_support(a, a), [2])


if __name__ == '__main__':
    unittest.main()
