"""CPU technical tests; these are not real-document method performance."""
import unittest

from src.t032.calibrate import (
    ReadabilityModel, fit_readability, normalize_transcription,
    resolution_curve, transcription_label,
)
from src.t032.regions import predict_readability


class CalibrationTests(unittest.TestCase):
    @staticmethod
    def rows():
        rows = []
        for doc in ["dev1.pdf", "dev2.pdf", "dev3.pdf"]:
            for glyph, label in [(3, 0), (6, 0), (12, 1), (18, 1)]:
                rows.append(dict(id=f"{doc}:{glyph}", doc_id=doc, data_split="dev",
                    geometry_verified=True, label_source="exact_native_text_and_geometry",
                    features=dict(min_glyph_px=glyph, mean_glyph_px=glyph + 1,
                                  coverage=1, n_members=3, mean_link_distance=.2), label=label))
        return rows

    def test_learned_resolution_curve_and_json_allocation_agree(self):
        rows = self.rows()
        model = fit_readability(rows, allowed_doc_ids=["dev1.pdf", "dev2.pdf", "dev3.pdf"])
        exported = model.to_dict()
        restored = ReadabilityModel.from_dict(exported)
        curve = resolution_curve(model, rows[0]["features"], [.5, 1, 2, 4, 8])
        probabilities = [row["probability"] for row in curve]
        self.assertEqual(probabilities, sorted(probabilities))
        self.assertGreater(probabilities[-1] - probabilities[0], .5)
        for row in rows:
            self.assertAlmostEqual(model(row["features"]), restored(row["features"]))
            self.assertAlmostEqual(model(row["features"]), predict_readability(row["features"], exported))
        partial = dict(rows[0]["features"], coverage=.5)
        self.assertEqual(model(partial), 0)
        self.assertEqual(predict_readability(partial, exported), 0)

    def test_confirm_leakage_and_unreviewed_geometry_rejected(self):
        rows = self.rows()
        with self.assertRaisesRegex(ValueError, "leakage"):
            fit_readability(rows, allowed_doc_ids=["dev1.pdf", "dev2.pdf", "dev3.pdf"], forbidden_doc_ids=["dev3.pdf"])
        rows[0]["geometry_verified"] = False
        with self.assertRaisesRegex(ValueError, "verified"):
            fit_readability(rows, allowed_doc_ids=["dev1.pdf", "dev2.pdf", "dev3.pdf"])

    def test_exact_digits_and_header_relation_have_separate_labels(self):
        target = dict(members=[dict(id="m0", text="Revenue"), dict(id="m1", text="2024"),
                              dict(id="m2", text="1.25%")], row_label_id="m0", column_header_id="m1")
        response = dict(texts={"m0": "Revenue", "m1": "2024", "m2": "1.25%"},
                        row_label_id="m0", column_header_id="m1")
        self.assertEqual(transcription_label(target, response)["label"], 1)
        response["texts"]["m2"] = "125%"
        self.assertFalse(transcription_label(target, response)["all_text_correct"])
        response["texts"]["m2"] = "1.25%"
        response["row_label_id"] = "m1"
        label = transcription_label(target, response)
        self.assertTrue(label["all_text_correct"])
        self.assertFalse(label["relations_correct"])
        self.assertEqual(label["label"], 0)
        self.assertEqual(normalize_transcription("  −1.25 %\n"), "-1.25 %")
        self.assertEqual(transcription_label(target, "bad json")["label"], 0)


if __name__ == "__main__":
    unittest.main()
