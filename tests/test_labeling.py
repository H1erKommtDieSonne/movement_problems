import csv
import io
import tempfile
import unittest

from gait.labeling import clean_rater, load_ratings, make_rating, rating_order, ratings_csv, save_rating

SEEN = {"view": "side", "footwear": "shoes"}
DEVIATION = {"severity": 2, "side": "left", "types": ["limp"], **SEEN}


class LabelingTests(unittest.TestCase):
    def test_rater_code_cannot_leave_folder(self):
        self.assertEqual(clean_rater(" Врач1 "), "врач1")
        for value in ("", "..", "../x", "a/b", "a\\b", "a b", "con"):
            with self.assertRaises(ValueError):
                clean_rater(value)

    def test_order_is_stable_and_complete(self):
        ids = [f"V{i:03}" for i in range(1, 51)]
        self.assertEqual(rating_order(ids, "a"), rating_order(ids[::-1], "a"))
        self.assertCountEqual(rating_order(ids, "a"), ids)
        self.assertNotEqual(rating_order(ids, "a"), rating_order(ids, "b"))

    def test_deviation_needs_details(self):
        make_rating("V001", "a", "visible_deviation", **DEVIATION)
        for missing in ({"severity": None}, {"side": None}, {"types": []}, {"types": ["other"]}, {"view": None}):
            with self.assertRaises(ValueError):
                make_rating("V001", "a", "visible_deviation", **{**DEVIATION, **missing})
        with self.assertRaises(ValueError):
            make_rating("V001", "a", None, **SEEN)
        with self.assertRaises(ValueError):
            make_rating("V001", "a", "unusable")

    def test_normal_drops_stale_details(self):
        row = make_rating("V001", "a", "no_visible_deviation", **DEVIATION)
        self.assertEqual((row["severity"], row["side"], row["types"]), (0, None, []))
        self.assertIsNone(make_rating("V001", "a", "uncertain", **SEEN)["severity"])

    def test_raters_are_separate_and_export_works(self):
        with tempfile.TemporaryDirectory() as root:
            save_rating(make_rating("V001", "a", "uncertain", **SEEN), root)
            save_rating(make_rating("V001", "a", "visible_deviation", **DEVIATION, comment="=1+1"), root)
            save_rating(make_rating("V002", "b", "uncertain", **SEEN), root)
            self.assertEqual(list(load_ratings("b", root)), ["V002"])
            rows = list(csv.DictReader(io.StringIO(ratings_csv(load_ratings("a", root)).decode("utf-8-sig"))))
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["types"], rows[0]["comment"]), ("limp", "'=1+1"))
            self.assertEqual(load_ratings("nobody", root), {})


if __name__ == "__main__":
    unittest.main()
