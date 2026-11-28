import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from myapp.analytics.geolocation import GeoLocator
from myapp.analytics.analytics_data import AnalyticsData
os.environ.update(GEMINI_API_KEY="", SECRET_KEY="test", DATA_FILE_PATH=str(Path(__file__).with_name("products.json")))
import web_app

class GeolocationTests(unittest.TestCase):
    def test_database_lookup_and_local_address(self):
        locator = GeoLocator(None)
        locator.reader = Mock()
        locator.reader.get.return_value = {
            "country": {"names": {"en": "United Kingdom"}},
            "city": {"names": {"en": "London"}},
        }
        self.assertEqual(locator.lookup("81.2.69.160"), {"city": "London", "country": "United Kingdom"})
        self.assertIsNone(locator.lookup("127.0.0.1"))
        self.assertIsNone(locator.lookup("invalid"))
        self.assertEqual(locator.reader.get.call_count, 1)

    def test_missing_and_unavailable_database(self):
        self.assertIsNone(GeoLocator(None).lookup("81.2.69.160"))
        with patch("myapp.analytics.geolocation.maxminddb.open_database", side_effect=OSError):
            self.assertIsNone(GeoLocator("missing.mmdb").lookup("81.2.69.160"))

    def test_location_counted_once_for_cookie_session(self):
        web_app.analytics_data = AnalyticsData()
        client = web_app.app.test_client()
        location = {"city": "London", "country": "United Kingdom"}
        with patch.object(web_app.geo_locator, "lookup", return_value=location) as lookup:
            self.assertEqual(client.get("/", environ_base={"REMOTE_ADDR": "81.2.69.160"}).status_code, 200)
            self.assertEqual(client.get("/dashboard").status_code, 200)
        lookup.assert_called_once_with("81.2.69.160")
        self.assertEqual(web_app.analytics_data.summary()["locations"], [(("London", "United Kingdom"), 1)])
        html = client.get("/dashboard").get_data(as_text=True)
        self.assertIn("London, United Kingdom (1)", html)
        self.assertNotIn("81.2.69.160", html)

if __name__ == "__main__":
    unittest.main()
