"""CPU-only mechanism tests. Fake APIs never connect to a model service."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.t060.navigation import (
    ARMS, DEFAULT_CALIBRATION, PageBeliefs, build_graph, descendants, fit,
    hypergeom_miss, noise_update, revise_state, run, select_audit_pages,
    valid_pages,
)


def fixture():
    return {"sample_id": "nav-example", "doc_id": "doc-example",
            "question": "List the entries and their total.", "pdf_path": "/unused.pdf",
            "n_pages": 8, "candidate_pages": list(range(1, 9)),
            "summaries": {str(p): "Table data" if p % 2 else "Ordinary text" for p in range(1, 9)},
            "split": "formal"}


def facts():
    return [{"id": "a", "kind": "source", "text": "Value is 30", "source_page": 1,
             "bbox": [0, 0, 1, .4], "depends_on": []},
            {"id": "b", "kind": "source", "text": "Second value is 10", "source_page": 2,
             "depends_on": []},
            {"id": "c", "kind": "derived", "text": "Sum is 40", "depends_on": ["a", "b"]},
            {"id": "d", "kind": "derived", "text": "Twice the sum is 80", "depends_on": ["c"]}]


class FakeAPI:
    def __init__(self):
        self.calls = []

    def ask(self, case, stage, prompt, pages, images=None, max_tokens=2048, temperature=0):
        assert len(pages) <= 5 and (images is None or len(images) <= 5)
        assert max_tokens <= 2048
        assert "page_labels" not in case and "evidence_pages" not in case and "answer" not in case
        self.calls.append({"case": copy.deepcopy(case), "stage": stage, "prompt": prompt,
                           "pages": pages, "images": images})
        if stage == "i6_shared_extract":
            parsed = {"facts": facts()}
        elif stage == "i6_shared_verify":
            parsed = {"revisions": [{"id": "a", "source_page": 1,
                       "new_text": "Value is 25", "verified": True}]}
        elif stage.startswith("i7_") and stage != "i7_final":
            parsed = {"observations": [{"page": p, "verdict": "relevant" if p in {5, 7}
                                        else "irrelevant"} for p in range(1, 9)],
                      "notes": [{"page": p, "fact": "Value readable on page"} for p in pages]}
        elif stage in {"i8_shared_extract", "i8_supplement"}:
            parsed = {"scope": "entries", "members": [{"key": "entity%d" % p,
                      "value": "1", "evidence": {"page": p, "quote": "entity value"}}
                      for p in pages], "facts": []}
        else:
            parsed = {"answer": "35"}
        return {"text": json.dumps(parsed), "parsed": parsed, "finish_reason": "stop",
                "usage": {"total_tokens": 20}, "request_id": str(len(self.calls))}


class NavigationTests(unittest.TestCase):
    def test_transitive_invalidation_and_independent_facts_survive(self):
        graph = build_graph(list(reversed(facts())), [1, 2])
        self.assertEqual(descendants(graph, {"a"}), {"c", "d"})
        revisions = [{"id": "a", "source_page": 1, "new_text": "Value is 25", "verified": True}]
        state, audit = revise_state(graph, revisions, "revoke")
        self.assertEqual(set(state), {"a", "b"})
        self.assertEqual(state["a"]["text"], "Value is 25")
        self.assertEqual(audit["invalidated_derived_ids"], ["c", "d"])
        appended, _ = revise_state(graph, revisions, "append")
        self.assertEqual(appended["a"]["text"], "Value is 30")
        self.assertEqual(appended["a@revision"]["text"], "Value is 25")
        self.assertIn("d", appended)
        self.assertEqual(graph["a"]["text"], "Value is 30")

    def test_cycles_and_missing_dependencies_rejected(self):
        cyclic = facts()
        cyclic[2]["depends_on"] = ["d"]
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            build_graph(cyclic, [1, 2])
        missing = facts()
        missing[2]["depends_on"] = ["missing"]
        with self.assertRaisesRegex(ValueError, "Missing"):
            build_graph(missing, [1, 2])

    def test_no_revision_is_noop_and_fresh_drops_only_derived(self):
        graph = build_graph(facts(), [1, 2])
        for mode in ("append", "revoke"):
            state, audit = revise_state(graph, [], mode)
            self.assertEqual(state, graph)
            self.assertTrue(audit["noop"])
        fresh, audit = revise_state(graph, [], "fresh")
        self.assertEqual(set(fresh), {"a", "b"})
        self.assertTrue(audit["noop"])
        # A different page or unsupported revision cannot invalidate the graph.
        _, audit = revise_state(graph, [{"id": "a", "verified": True,
            "source_page": 8, "new_text": "wrong source"}], "revoke")
        self.assertTrue(audit["noop"])

    def test_uninformative_observation_cannot_change_posterior(self):
        for p in (0, .1, .5, .9, 1):
            for sf in (0, .2, .8, 1):
                for positive in (True, False):
                    self.assertAlmostEqual(noise_update(p, positive, sf, sf), p)
        self.assertGreater(noise_update(.4, True, .9, .1), .4)
        self.assertLess(noise_update(.4, False, .9, .1), .4)

    def test_duplicate_sources_add_no_information(self):
        for mode in ("noise", "dedup"):
            belief = PageBeliefs([1, 2], mode)
            self.assertTrue(belief.observe(1, "relevant", "summary"))
            first = belief.probability(1)
            for _ in range(5):
                self.assertFalse(belief.observe(1, "relevant", "summary"))
            self.assertEqual(first, belief.probability(1))
            self.assertTrue(belief.observe(1, "irrelevant", "visual"))
            direct = belief.probability(1)
            self.assertFalse(belief.observe(1, "relevant", "summary"))
            self.assertEqual(direct, belief.probability(1))

    def test_noise_model_can_actually_change_selected_page(self):
        unit = PageBeliefs(list(range(1, 9)), "unit")
        noise = PageBeliefs(list(range(1, 9)), "noise")
        for p in range(1, 9):
            verdict = "relevant" if p == 7 else "irrelevant"
            unit.observe(p, verdict)
            noise.observe(p, verdict)
        self.assertEqual(unit.select([]), 1)
        self.assertEqual(noise.select([]), 7)
        self.assertNotEqual(unit.select([1]), 1)

    def test_hypergeometric_single_omission_and_boundaries(self):
        self.assertAlmostEqual(hypergeom_miss(100, 1, 5), .95)
        self.assertAlmostEqual(hypergeom_miss(100, 1, 95), .05)
        self.assertEqual(hypergeom_miss(10, 0, 10), 1)
        self.assertEqual(hypergeom_miss(10, 1, 10), 0)
        self.assertEqual(hypergeom_miss(0, 0, 0), 1)
        with self.assertRaises(ValueError):
            hypergeom_miss(3, 4, 1)
        with self.assertRaises(ValueError):
            hypergeom_miss(3, 1, 4)

    def test_selection_is_bounded_unread_and_deterministic(self):
        case = fixture()
        case["candidate_pages"] = [0, 99, True, 2, 2, "3", 1.5]
        self.assertEqual(valid_pages(case["candidate_pages"], 8), [2, 3])
        for mode in ("audit", "top", "random"):
            selected = select_audit_pages(case, [1, 2, 3], 2, mode)
            self.assertEqual(selected, select_audit_pages(case, [1, 2, 3], 2, mode))
            self.assertEqual(len(selected), 2)
            self.assertEqual(len(set(selected)), 2)
            self.assertTrue(all(4 <= p <= 8 for p in selected))
        self.assertEqual(select_audit_pages(case, list(range(1, 9)), 5), [])

    def test_all_arms_budgets_and_shared_initial_observations(self):
        results, calls = {}, {}
        with tempfile.TemporaryDirectory() as temp:
            # PDF-independent test; the rendering path is tested separately below.
            verification = ([1, 2], ["/fake/crop1.png", "/fake/crop2.png"],
                            [{"page": 1, "image": 1}, {"page": 2, "image": 2}])
            with patch("src.t060.navigation._verification_images", return_value=verification):
                for arm in sorted(ARMS):
                    api = FakeAPI()
                    results[arm] = run(fixture(), api, arm, temp)
                    calls[arm] = api.calls
                    self.assertLessEqual(len(api.calls), 5)
                    self.assertEqual(results[arm]["answer"], "35")
                    self.assertTrue(results[arm]["valid"])
                    self.assertTrue((Path(temp) / ("navigation_" + arm + "_manifest.json")).is_file())
        self.assertEqual(calls["i6_append"][:2], calls["i6_revoke"][:2])
        self.assertEqual(calls["i6_fresh"][:2], calls["i6_revoke"][:2])
        self.assertEqual(calls["i7_noise"][0], calls["i7_unit"][0])
        self.assertEqual(calls["i8_top"][0], calls["i8_audit"][0])
        for arm in ("i8_top", "i8_audit", "i8_random"):
            mechanism = results[arm]["mechanism"]
            self.assertEqual(len(mechanism["read_pages"]), 5)
            self.assertFalse(mechanism["statistical_completeness_claim"])
            self.assertFalse(mechanism["whole_document_complete"])

    def test_real_pdf_crops_are_created_without_model(self):
        try:
            import fitz
        except ImportError:
            self.skipTest("PyMuPDF unavailable")
        from src.t060.navigation import _verification_images
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.pdf"
            doc = fitz.open()
            for _ in range(2):
                doc.new_page(width=200, height=300)
            doc.save(path)
            doc.close()
            case = fixture()
            case["pdf_path"] = str(path)
            pages, images, boxes = _verification_images(case, build_graph(facts(), [1, 2]), [1, 2], temp)
            self.assertEqual(pages, [1, 2])
            self.assertEqual(len(images), 3)
            self.assertTrue(all(Path(image).is_file() for image in images))
            self.assertEqual(len(boxes), len(images))

    def test_calibration_rejects_evaluation_before_any_calls(self):
        api = FakeAPI()
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "train/calibration"):
                fit([fixture()], api, temp)
        self.assertFalse(api.calls)

    def test_calibration_labels_are_private_and_manifest_explicit(self):
        case = fixture()
        case.update(split="calibration", page_labels={str(p): p == 5 for p in range(1, 9)},
                    answer="PRIVATE_REFERENCE")
        api = FakeAPI()
        with tempfile.TemporaryDirectory() as temp:
            config = fit([case], api, temp)
            self.assertEqual(config["status"], "fitted_calibration_proxy")
            self.assertFalse(config["annotation_proxy_used"])
            self.assertTrue((Path(temp) / "navigation_calibration.json").is_file())
            self.assertTrue(all("PRIVATE_REFERENCE" not in item["prompt"] for item in api.calls))
            self.assertEqual(len(api.calls), 2)
        self.assertEqual(DEFAULT_CALIBRATION["status"], "predefined_uncalibrated")

    def test_null_intermediate_lists_and_nonstring_answer(self):
        class NullAPI(FakeAPI):
            def ask(self, *args, **kwargs):
                response = super().ask(*args, **kwargs)
                stage = args[1]
                parsed = ({"answer": 35} if stage.endswith("_final") else
                          {"facts": None, "observations": None, "members": None, "notes": None})
                response.update(parsed=parsed, text=json.dumps(parsed))
                return response
        with tempfile.TemporaryDirectory() as temp:
            with patch("src.t060.navigation._verification_images", return_value=([1], ["/fake.png"], [])):
                for arm in ("i6_revoke", "i7_noise", "i8_audit"):
                    result = run(fixture(), NullAPI(), arm, temp)
                    self.assertFalse(result["valid"])
                    self.assertEqual(result["answer"], "")


if __name__ == "__main__":
    unittest.main()
