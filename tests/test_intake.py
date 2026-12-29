import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gait import intake

PERSON = {"sex": "F", "age_years": 60, "height_cm": 165, "weight_kg": 70.0}
VISIT = {"old": False, "date": "2026-12-25", "footwear": "barefoot", "support": "none", "affected_side": "none", "pain": 0,
         "pain_place": "", "fatigue": 0, "retest": False, "note": "", "consent": True}
PASS = {"status": "ok", "step_intervals": 5, "view_deg": 80, "near_side": "left", "pose_coverage": 1.0}


class IntakeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "project"
        self.where = intake.paths(self.root)
        old = {"record_id": "V050", "video": "x.mp4", "candidate_participant_id": "P050",
               "diagnosis_codes": ["1"], **PERSON}
        intake.write_json(self.where["metadata"], {"diagnosis_dictionary": {"1": "Здоров", "3": "Колено"},
                                                   "records": [old]})
        intake.write_json(self.where["annotations"], {"records": {"V050": {}}})
        self.where["videos"].mkdir()
        self.source = Path(temporary.name) / "source.MP4"
        self.source.write_bytes(b"video")

    def add(self, *, sha="a", codes=("1",), participant=None, person=PERSON, **visit):
        analysis = {"scan": {"sha256": sha}, "segments": [[1, 3]], "preview": None, "report": {"status": "ok"}}
        return intake.add_recording(self.source, analysis, [], person, {**VISIT, **visit}, codes, participant,
                                    self.root)

    def state(self):
        return {str(path): path.read_bytes() for path in self.root.parent.rglob("*") if path.is_file()}

    def test_new_and_known_people(self):
        self.assertEqual(self.add(), ("V051", "P051"))
        self.assertEqual(self.add(sha="b", participant="P050", retest=True), ("V052", "P050"))
        records = intake.read_json(self.where["metadata"])["records"]
        self.assertEqual([row["record_id"] for row in records], ["V050", "V051", "V052"])
        self.assertEqual((self.where["videos"] / records[1]["video"]).read_bytes(), b"video")
        self.assertEqual(intake.read_json(self.where["annotations"])["records"]["V051"]["segments"], [[1, 3]])

    def test_rejected_input_changes_nothing(self):
        self.add()
        before = self.state()
        for bad in ({"sha": "a"}, {"codes": ("1", "3")}, {"codes": ("99",)}, {"pain": 2}, {"pain": None},
                    {"footwear": None}, {"support": "cane"}, {"retest": True}, {"participant": "P999"},
                    {"codes": ("3",), "participant": "P050"}, {"person": {**PERSON, "age_years": None}}):
            with self.subTest(bad), self.assertRaises(ValueError):
                self.add(**{"sha": "new", **bad})
        self.assertEqual(self.state(), before)

    def test_old_recording_may_have_unknowns(self):
        unknown = {"date": None, "footwear": None, "support": None, "pain": None, "fatigue": None}
        with self.assertRaises(ValueError):
            self.add(**unknown)
        self.add(codes=(), old=True, **unknown)
        row = intake.read_json(self.where["metadata"])["records"][-1]
        self.assertEqual((row["protocol"], row["diagnosis_codes"], row["visit"]["pain"]), ("old", [], None))
        with self.assertRaises(ValueError):
            self.add(sha="b", old=True, **{**unknown, "pain": 4})

    def test_failed_write_is_rolled_back(self):
        before = self.state()
        real = intake.write_json

        def fail(path, value):
            if path == self.where["metadata"]:
                raise OSError("disk full")
            real(path, value)

        with mock.patch.object(intake, "write_json", fail), self.assertRaises(OSError):
            self.add()
        after = {name: data for name, data in self.state().items() if ".backup." not in name}
        self.assertEqual(after, before)

    def test_quality_levels(self):
        scan = {"fps": 60, "width": 1920, "height": 1080}
        good = [{**PASS, "near_side": side} for side in ("left", "right")] * 3
        self.assertEqual({row["level"] for row in intake.quality_checks(scan, {"segments": good})}, {"ok"})
        level = lambda scan, rows: {row["title"]: row["level"] for row in intake.quality_checks(scan, {"segments": rows})}
        self.assertEqual(level(scan, [PASS] * 6)["Туда и обратно"], "warning")
        self.assertEqual(level(scan, [{**PASS, "view_deg": 30}])["Съёмка сбоку"], "bad")
        self.assertEqual(level({**scan, "fps": 30}, good)["Частота кадров"], "warning")
        self.assertEqual(level(scan, [])["Проходы"], "bad")

    def test_segments_are_trimmed(self):
        scan = {"duration_s": 10, "segments": [{"status": "ok", "start_s": 1, "end_s": 4},
                                               {"status": "ok", "start_s": 9, "end_s": 10.2},
                                               {"status": "insufficient_steps", "start_s": 5, "end_s": 8}]}
        self.assertEqual(intake.segments_from_scan(scan), [[1.25, 3.75]])
        json.dumps(intake.segments_from_scan(scan))


if __name__ == "__main__":
    unittest.main()
