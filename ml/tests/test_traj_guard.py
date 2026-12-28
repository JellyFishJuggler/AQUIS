"""Serving status tests: /health and /fleet/scan report the active backend."""

import unittest

from ml.tests._helpers import has

@unittest.skipUnless(has("api.py"), "api module missing")
class TestStatusEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import api
        cls.client = api.app.test_client()

    def test_health_reports_active_backend(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertIn(body["forecast_backend"], ("xgb",))
        self.assertIn("forecast_backend_requested", body)
        self.assertIn("forecast_degraded", body)
        self.assertIn("forecast_backend_error", body)

    @unittest.skipUnless(has("outputs/fleet_forecast.csv"), "fleet scan missing")
    def test_scan_reports_active_backend(self):
        body = self.client.get("/fleet/scan").get_json()
        self.assertIn(body.get("traj_backend"), ("xgb",))
        self.assertIn("traj_backend_requested", body)
        self.assertIn("degraded", body)
        self.assertIn("backend_error", body)


if __name__ == "__main__":
    unittest.main()
