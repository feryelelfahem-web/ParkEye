"""Full GUI + AI pipeline smoke test (uses an isolated temporary SQLite database)."""

import sys
import tempfile
import unittest
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from interface import dashboard, database  # noqa: E402


class AppSmokeTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.orig_db_path = database.DB_PATH
        database.DB_PATH = Path(self.tmp.name) / "smoke.db"

    def tearDown(self):
        database.DB_PATH = self.orig_db_path
        self.tmp.cleanup()

    def test_dashboard_pages_and_capture_flow(self):
        app = dashboard.ParkingDashboard()
        try:
            app.withdraw()

            for page in (
                "Tableau de bord",
                "Caméras",
                "Historique",
                "Pointages",
                "Abonnés / VIP",
                "Rapports",
                "Paramètres",
                "À propos",
            ):
                app.show_page(page)
                app.update()

            app.show_page("Tableau de bord")
            img = cv2.imread(str(ROOT / "voiture.jpg"))
            self.assertIsNotNone(img)

            res = dashboard.detector.analyze_single_image(
                img, app.vehicle_model, app.plate_model, require_vehicle=True
            )
            self.assertEqual(res["plate"], "153 تونس 3217")

            app._apply_capture_result(res)
            app.update()
            self.assertEqual(app.current_plate, "153 تونس 3217")

            app.apply_pointage("153 تونس 3217", mode="Entrée")
            app.update()
            self.assertEqual(database.count_inside(database.DB_PATH), 1)
            self.assertEqual(app.barrier_state, "open")

            app.apply_pointage("153 تونس 3217", mode="Sortie")
            app.update()
            self.assertEqual(database.count_inside(database.DB_PATH), 0)
            self.assertEqual(database.count_passages(database.DB_PATH), 1)
        finally:
            app.on_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
