import unittest
from .opportunity import opportunity_bound, normalize_messages


class OpportunityTests(unittest.TestCase):
    def test_two_changed_requests_cannot_pass_three_repair_gate(self):
        cases=[dict(split='formal',pdf_sha256=str(i),actual_initial_request_differs=i<2,
                    actual_final_request_differs_given_common_notes=i<2)for i in range(24)]
        result=opportunity_bound(cases)
        self.assertEqual(result['formal_actual_request_difference_upper_bound'],2)
        self.assertEqual(result['formal_distinct_pdf_difference_upper_bound'],2)
        self.assertEqual(result['decision'],'STOP_BEFORE_QA')

    def test_interface_does_not_increase_formal_opportunity(self):
        cases=[dict(split='interface',pdf_sha256=str(i),actual_initial_request_differs=True,
                    actual_final_request_differs_given_common_notes=True)for i in range(10)]
        self.assertEqual(opportunity_bound(cases)['best_case_selector_attributable_repairs'],0)

    def test_normalization_preserves_nonpage_wording(self):
        def msg(text,page):
            return [dict(role='user',content=[dict(type='text',text=text),dict(type='image_ref',page=page)])]
        a=msg('Additional physical PDF pages: 1, 4\nPhysical PDF page 4.',4)
        b=msg('Additional physical PDF pages: 2, 8\nPhysical PDF page 8.',8)
        self.assertEqual(normalize_messages(a),normalize_messages(b))
        c=msg('Different instruction\nAdditional physical PDF pages: 2, 8\nPhysical PDF page 8.',8)
        self.assertNotEqual(normalize_messages(a),normalize_messages(c))


if __name__=='__main__':unittest.main()
