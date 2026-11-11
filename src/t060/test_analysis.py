"""Cost regressions that would change the scientific interpretation."""
import unittest

from .analyze import costs


class CostTests(unittest.TestCase):
    def test_local_transformer_generation_is_not_free(self):
        result=costs([{'arm':'i5_base','usage':{'prompt_tokens':100,'completion_tokens':10,'total_tokens':110}}])
        self.assertEqual(result['backend'],'local_transformers')
        self.assertEqual(result['total_tokens'],110)
        self.assertEqual(result['logical_requests'],1)

    def test_missing_usage_stays_unknown(self):
        result=costs([{'arm':'i1_same','logical_calls':[{'usage':{}}]}])
        self.assertIsNone(result['total_tokens'])
        self.assertEqual(result['total_tokens_unknown_calls'],1)

    def test_partial_usage_is_a_subtotal(self):
        result=costs([{'arm':'i2_relevance','logical_calls':[
            {'usage':{'prompt_tokens':100,'completion_tokens':10,'total_tokens':110}},
            {'usage':None,'outcome':'unknown','images':None}]}])
        self.assertIsNone(result['total_tokens'])
        self.assertEqual(result['total_tokens_known_subtotal'],110)
        self.assertEqual(result['unknown_image_calls'],2)

    def test_cached_request_is_still_logical_cost(self):
        result=costs([{'arm':'i4_early','logical_calls':[
            {'cached':True,'images':[],'usage':{'prompt_tokens':3,'completion_tokens':4,'total_tokens':7}}]}])
        self.assertEqual(result['logical_requests'],1)
        self.assertEqual(result['cache_replayed_calls'],1)
        self.assertEqual(result['total_tokens'],7)


if __name__=='__main__':unittest.main()
