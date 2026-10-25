"""Real synthetic-PDF tests of render/input binding; no semantic source review."""
import json
from pathlib import Path
import tempfile
import unittest

import pymupdf

from src.t039 import verify_renders


class IndependentRenderReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="t039-render-binding-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.pdf = self.directory / "synthetic.pdf"
        with pymupdf.open() as document:
            for text in ("Synthetic page one: Alpha.", "Synthetic page two: Beta."):
                page = document.new_page(width=200, height=100)
                page.insert_text((10, 30), text)
            document.save(self.pdf)
        self.pdf_hash = verify_renders.sha(self.pdf)
        self.views = []
        with pymupdf.open(self.pdf) as document:
            for i, page in enumerate(document, 1):
                path = self.directory / f"page-{i}.png"
                path.write_bytes(page.get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False).tobytes("png"))
                self.views.append(dict(pdf_sha256=self.pdf_hash, page_id=i, render_path=str(path), render_sha256=verify_renders.sha(path)))
        self.cohort = self.directory / "cohort.jsonl"
        self.cohort.write_text(json.dumps(dict(pdf_sha256=self.pdf_hash, pdf_path=str(self.pdf), total_pages=2)) + "\n")
        self.review_paths = [self.directory / f"review-{i}.jsonl" for i in (1, 2)]
        for i, path in enumerate(self.review_paths):
            path.write_text(json.dumps(dict(candidate_id="synthetic-pair", reviewer_id=f"reviewer-{i+1}", viewed_pages=[self.views[i]])) + "\n")
        self.audit = self.directory / "audit.json"
        self.bind_audit()
        self.output = self.directory / "replay.json"

    def bind_audit(self):
        self.audit.write_text(json.dumps(dict(decisions=[dict(candidate_id="synthetic-pair", status="certified")], expected_reviewers=["reviewer-1", "reviewer-2"], input_sha256={str(path.resolve()): verify_renders.sha(path) for path in (self.cohort, *self.review_paths)})))

    def run_replay(self, paths=None):
        return verify_renders.run(self.cohort, self.review_paths if paths is None else paths, self.audit, self.output)

    def test_valid_render_replay_checks_union_of_both_reviewers_pages(self):
        report = self.run_replay()
        self.assertEqual(report["counted_pairs"], 1)
        self.assertEqual(report["physical_pages"], 2)
        full = json.loads(self.output.read_text())
        self.assertEqual([r["page_id"] for r in full["pages"]], [1, 2])
        self.assertEqual(full["semantic_judgments"], 0)

    def test_missing_one_reviewer_fails_instead_of_verifying_partial_union(self):
        with self.assertRaisesRegex(ValueError, "either independent review"):
            self.run_replay(self.review_paths[:1])
        self.assertFalse(self.output.exists())

    def test_changed_review_file_is_rejected_against_source_audit_hash(self):
        path = self.review_paths[0]
        row = json.loads(path.read_text())
        row["viewed_pages"] = []
        path.write_text(json.dumps(row) + "\n")
        with self.assertRaisesRegex(ValueError, "Review file differs"):
            self.run_replay()

    def test_empty_view_list_is_rejected_even_if_upstream_hash_was_rebound(self):
        path = self.review_paths[0]
        row = json.loads(path.read_text())
        row["viewed_pages"] = []
        path.write_text(json.dumps(row) + "\n")
        self.bind_audit()
        with self.assertRaisesRegex(ValueError, "no viewed pages"):
            self.run_replay()

    def test_tampered_viewed_image_file_fails_independent_render_check(self):
        Path(self.views[0]["render_path"]).write_bytes(b"TAMPERED IMAGE")
        with self.assertRaisesRegex(ValueError, "physical-page rendering differs"):
            self.run_replay()

    def test_correct_image_of_wrong_physical_page_does_not_pass(self):
        path = self.review_paths[1]
        row = json.loads(path.read_text())
        row["viewed_pages"][0]["render_path"] = self.views[0]["render_path"]
        row["viewed_pages"][0]["render_sha256"] = self.views[0]["render_sha256"]
        path.write_text(json.dumps(row) + "\n")
        self.bind_audit()
        with self.assertRaisesRegex(ValueError, "physical-page rendering differs"):
            self.run_replay()

    def test_duplicate_reviewer_cannot_replace_the_second_reviewer(self):
        with self.assertRaisesRegex(ValueError, "duplicated review"):
            self.run_replay([self.review_paths[0], self.review_paths[0]])

    def test_cohort_change_is_rejected_against_bound_audit_input(self):
        with self.cohort.open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "Cohort differs"):
            self.run_replay()


if __name__ == "__main__":
    unittest.main()
