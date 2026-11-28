import sys
import tempfile
import types
import unittest
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from interface import database  # noqa: E402
from interface import plate_utils as pu  # noqa: E402


def frag(x1, x2, text, conf=0.9):
    return (x1, x2, text, conf)


class ParseTests(unittest.TestCase):

    def test_normal_plate_with_marker(self):
        items = [frag(10, 100, "153"), frag(120, 200, "تونس"), frag(230, 400, "3217")]
        self.assertEqual(pu.parse_plate(items), ("153", "3217"))
        self.assertEqual(pu.format_plate("153", "3217"), "153 تونس 3217")

    def test_unsorted_fragments(self):
        items = [frag(230, 400, "3217"), frag(10, 100, "153"), frag(120, 200, "تونس")]
        self.assertEqual(pu.parse_plate(items), ("153", "3217"))

    def test_marker_missing_uses_gap(self):
        items = [frag(10, 100, "153"), frag(230, 400, "3217")]
        self.assertEqual(pu.parse_plate(items), ("153", "3217"))

    def test_split_digits_fragments(self):
        items = [
            frag(10, 50, "15"),
            frag(55, 100, "3"),
            frag(120, 200, "تونس"),
            frag(230, 300, "32"),
            frag(305, 400, "17"),
        ]
        self.assertEqual(pu.parse_plate(items), ("153", "3217"))

    def test_single_token_right_to_left_real_easyocr_output(self):
        self.assertEqual(
            pu.parse_plate([frag(22, 450, "3217توننن153", 0.71)]), ("153", "3217")
        )
        self.assertEqual(
            pu.parse_plate([frag(26, 473, "3277تونن153", 0.72)]), ("153", "3277")
        )

    def test_second_real_photo(self):
        self.assertEqual(pu.parse_plate([frag(20, 480, "5587تونس139")]), ("139", "5587"))

    def test_display_plate_adds_only_an_invisible_mark(self):
        text = "139 تونس 5587"
        shown = pu.display_plate(text)
        self.assertNotEqual(shown, text)
        self.assertEqual(shown.replace(pu.LRM, ""), text)
        self.assertIn("تونس" + pu.LRM + " 5587", shown)
        self.assertEqual(pu.display_plate("Aucun texte détecté"), "Aucun texte détecté")

    def test_normalize_plate_input(self):
        self.assertEqual(pu.normalize_plate_input("153 تونس 3217"), "153 تونس 3217")
        self.assertEqual(pu.normalize_plate_input("153 tunis 3217"), "153 تونس 3217")
        self.assertEqual(pu.normalize_plate_input("139 5587"), "139 تونس 5587")
        self.assertIsNone(pu.normalize_plate_input("invalid"))

    def test_garbage_from_screenshots_is_rejected(self):
        for items in (
            [frag(0, 10, "3")],
            [frag(0, 10, "0")],
            [frag(0, 40, "07"), frag(50, 60, "و")],
            [frag(0, 40, "8585")],
            [frag(0, 20, "6"), frag(30, 60, "10"), frag(70, 120, "تونس")],
            [],
        ):
            self.assertIsNone(pu.parse_plate(items), items)

    def test_too_many_digits_rejected(self):
        items = [frag(10, 100, "1534"), frag(120, 200, "تونس"), frag(230, 400, "32170")]
        self.assertIsNone(pu.parse_plate(items))

    def test_validation(self):
        self.assertTrue(pu.is_valid_plate("153 تونس 3217"))
        self.assertTrue(pu.is_valid_plate("1 تونس 7"))
        for bad in (
            "3",
            "07 و",
            "8585",
            "6 10 تونس",
            "Plaque non détectée",
            "Aucun texte détecté",
            "",
            None,
            "153 تونس 32170",
        ):
            self.assertFalse(pu.is_valid_plate(bad), bad)


class SimilarTests(unittest.TestCase):

    def test_similar(self):
        a = "153 تونس 3217"
        self.assertTrue(pu.similar_plates(a, a))
        self.assertTrue(pu.similar_plates(a, "153 تونس 3211"))
        self.assertTrue(pu.similar_plates(a, "158 تونس 3217"))
        self.assertFalse(pu.similar_plates(a, "158 تونس 3211"))
        self.assertFalse(pu.similar_plates(a, "153 تونس 321"))
        self.assertFalse(pu.similar_plates(a, "garbage"))


class VoterTests(unittest.TestCase):

    A = "153 تونس 3217"

    def test_confirms_after_three(self):
        v = pu.PlateVoter(needed=3)
        self.assertIsNone(v.add(self.A, now=0))
        self.assertIsNone(v.add(self.A, now=1))
        self.assertEqual(v.add(self.A, now=2), self.A)

    def test_single_wrong_reading_is_outvoted(self):
        v = pu.PlateVoter(needed=3)
        v.add(self.A, now=0)
        v.add("153 تونس 3211", now=1)
        self.assertEqual(v.add(self.A, now=2), self.A)

    def test_different_plates_never_confirm(self):
        v = pu.PlateVoter(needed=3)
        for i, p in enumerate(
            ["111 تونس 1111", "222 تونس 2222", "333 تونس 3333", "444 تونس 4444"]
        ):
            self.assertIsNone(v.add(p, now=i))

    def test_old_readings_expire(self):
        v = pu.PlateVoter(needed=3, max_age=8)
        v.add(self.A, now=0)
        v.add(self.A, now=1)
        self.assertIsNone(v.add(self.A, now=20))

    def test_reset_after_confirmation(self):
        v = pu.PlateVoter(needed=3)
        for i in range(3):
            v.add(self.A, now=i)
        self.assertIsNone(v.add(self.A, now=3))


class DatabaseTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "t.db"
        database.init_db(self.db)
        self.t0 = datetime(2026, 11, 26, 10, 0, 0)

    def tearDown(self):
        self.tmp.cleanup()

    def test_entry_exit_duration_and_fee(self):
        p = "153 تونس 3217"
        self.assertEqual(database.register_entry(p, self.t0, self.db)[0], "entry")
        self.assertEqual(database.register_entry(p, self.t0, self.db)[0], "already_inside")
        status, passage = database.register_exit(
            p,
            self.t0 + timedelta(hours=2, minutes=15),
            self.db,
            hourly_rate=2.0,
            free_minutes=15,
        )
        self.assertEqual(status, "exit")
        self.assertEqual(passage["duration_seconds"], 2 * 3600 + 15 * 60)
        self.assertAlmostEqual(passage["fee_tnd"], 4.0)
        self.assertEqual(database.register_exit(p, self.t0, self.db)[0], "no_entry")

    def test_vip_free_and_blacklist_blocked(self):
        database.upsert_known_vehicle("153 تونس 3217", "Amira", "VIP / Abonné", db_path=self.db)
        database.upsert_known_vehicle("999 تونس 9999", "Suspect", "Liste Noire", db_path=self.db)

        self.assertEqual(
            database.register_entry("999 تونس 9999", self.t0, self.db)[0], "blocked"
        )
        self.assertEqual(
            database.register_entry("153 تونس 3217", self.t0, self.db)[0], "entry"
        )
        status, passage = database.register_exit(
            "153 تونس 3217", self.t0 + timedelta(hours=3), self.db, hourly_rate=5.0
        )
        self.assertEqual(status, "exit")
        self.assertAlmostEqual(passage["fee_tnd"], 0.0)
        self.assertIn("Amira", database.build_ticket_text(passage, database.get_known_vehicle("153 تونس 3217", self.db)))

    def test_capacity(self):
        plates = ["111 تونس 1111", "222 تونس 2222", "333 تونس 3333"]
        for p in plates[:2]:
            self.assertEqual(
                database.register_entry(p, self.t0, self.db, capacity=2)[0], "entry"
            )
        self.assertEqual(
            database.register_entry(plates[2], self.t0, self.db, capacity=2)[0], "full"
        )
        self.assertEqual(
            database.register_entry(plates[0], self.t0, self.db, capacity=2)[0],
            "already_inside",
        )
        self.assertEqual(database.register_entry(plates[2], self.t0, self.db)[0], "entry")

    def test_exit_with_one_wrong_digit(self):
        database.register_entry("153 تونس 3217", self.t0, self.db)
        status, passage = database.register_exit(
            "153 تونس 3211", self.t0 + timedelta(minutes=34), self.db
        )
        self.assertEqual(status, "exit")
        self.assertEqual(passage["plate"], "153 تونس 3217")
        self.assertEqual(database.count_inside(self.db), 0)

    def test_exit_ambiguous_is_refused(self):
        database.register_entry("153 تونس 3217", self.t0, self.db)
        database.register_entry("153 تونس 3218", self.t0, self.db)
        status, _ = database.register_exit("153 تونس 3219", self.t0, self.db)
        self.assertEqual(status, "no_entry")
        self.assertEqual(database.count_inside(self.db), 2)

    def test_settings_hourly_and_csv_export(self):
        database.save_settings({"capacity": 45, "hourly_rate": 3.5}, db_path=self.db)
        cfg = database.get_settings(self.db)
        self.assertEqual(cfg["capacity"], 45)
        self.assertAlmostEqual(cfg["hourly_rate"], 3.5)

        database.register_entry("139 تونس 5587", self.t0, self.db)
        database.register_entry("153 تونس 3217", self.t0, self.db)
        database.register_exit("139 تونس 5587", self.t0 + timedelta(minutes=40), self.db)

        hourly = database.get_hourly_entries(self.db, target_date="2026-11-26")
        self.assertEqual(hourly[10], 2)

        self.assertEqual(len(database.list_passages(search="5587", db_path=self.db)), 1)
        self.assertEqual(len(database.list_passages(status_filter="En cours", db_path=self.db)), 1)
        self.assertEqual(len(database.list_passages(status_filter="Terminé", db_path=self.db)), 1)

        csv_out = Path(self.tmp.name) / "export.csv"
        database.export_passages_csv(csv_out, db_path=self.db)
        content = csv_out.read_text(encoding="utf-8-sig")
        self.assertIn("139 تونس 5587", content)
        self.assertIn("153 تونس 3217", content)


class ReportTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "r.db"
        database.init_db(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_daily_revenue_and_top_plates(self):
        now = datetime.now()
        a, b = "153 تونس 3217", "139 تونس 5587"
        for plate, hours in ((a, 2), (a, 3), (b, 1)):
            database.register_entry(plate, now - timedelta(hours=hours), self.db)
            database.register_exit(plate, now, self.db, hourly_rate=2.0, free_minutes=15)

        daily = database.get_daily_revenue(7, self.db)
        self.assertEqual(len(daily), 7)
        self.assertEqual(daily[-1][0], now.date().isoformat())
        self.assertEqual(daily[-1][2], 3)
        self.assertGreater(daily[-1][1], 0)
        self.assertEqual(daily[0][2], 0)

        top = database.get_top_plates(5, self.db)
        self.assertEqual(top[0]["plate"], a)
        self.assertEqual(top[0]["visits"], 2)

    def test_new_settings_defaults(self):
        cfg = database.get_settings(self.db)
        self.assertEqual(cfg["camera_index"], 0)
        self.assertTrue(cfg["auto_ticket"])


class OcrFlowTests(unittest.TestCase):
    """read_plate with a fake EasyOCR reader."""

    @classmethod
    def setUpClass(cls):
        import numpy as np

        cls.np = np
        cls.canned = []

        fake = types.ModuleType("easyocr")

        class Reader:
            def __init__(self, *a, **k):
                pass

            def readtext(self, image, **k):
                return list(OcrFlowTests.canned)

        fake.Reader = Reader
        sys.modules["easyocr"] = fake

        global plate_ocr
        from interface import plate_ocr as po

        plate_ocr = po

    @staticmethod
    def box(x1, x2):
        return [[x1, 5], [x2, 5], [x2, 50], [x1, 50]]

    def image(self):
        return self.np.full((45, 170, 3), 255, dtype="uint8")

    def test_good_reading(self):
        OcrFlowTests.canned = [
            (self.box(10, 100), "153", 0.9),
            (self.box(120, 200), "تونس", 0.8),
            (self.box(230, 400), "3217", 0.95),
        ]
        text, conf = plate_ocr.read_plate_detailed(self.image())
        self.assertEqual(text, "153 تونس 3217")
        self.assertAlmostEqual(conf, (0.9 + 0.8 + 0.95) / 3)
        self.assertEqual(plate_ocr.read_plate(self.image()), "153 تونس 3217")

    def test_real_easyocr_single_token(self):
        OcrFlowTests.canned = [(self.box(22, 450), "3217توننن153", 0.71)]
        self.assertEqual(plate_ocr.read_plate(self.image()), "153 تونس 3217")

    def test_low_confidence_fragments_are_dropped(self):
        OcrFlowTests.canned = [
            (self.box(10, 100), "153", 0.9),
            (self.box(230, 400), "3217", 0.10),
        ]
        self.assertEqual(plate_ocr.read_plate(self.image()), plate_ocr.NO_TEXT)

    def test_raw_reading_is_kept_for_debug(self):
        OcrFlowTests.canned = [(self.box(10, 30), "3", 0.20)]
        plate_ocr.read_plate(self.image())
        self.assertIn("simple", plate_ocr.last_raw_reading)
        self.assertIn("contraste", plate_ocr.last_raw_reading)
        self.assertIn("conf=0.20", plate_ocr.last_raw_reading)

    def test_garbage_gives_no_text(self):
        OcrFlowTests.canned = [(self.box(10, 30), "3", 0.9)]
        self.assertEqual(plate_ocr.read_plate(self.image()), plate_ocr.NO_TEXT)

    def test_empty_image(self):
        self.assertEqual(plate_ocr.read_plate(None), plate_ocr.NO_PLATE)
        self.assertEqual(
            plate_ocr.read_plate(self.np.zeros((0, 0, 3), dtype="uint8")),
            plate_ocr.NO_PLATE,
        )

    def test_preprocess_sizes(self):
        out = plate_ocr.preprocess_plate(self.image())
        self.assertEqual(out.ndim, 2)
        self.assertGreaterEqual(out.shape[0], plate_ocr.TARGET_HEIGHT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
