import os
import unittest
from pathlib import Path
from unittest.mock import patch
os.environ.update(GEMINI_API_KEY="", SECRET_KEY="test", DATA_FILE_PATH=str(Path(__file__).with_name("products.json")))
import web_app as w
from myapp.analytics.analytics_data import AnalyticsData

class Workflow(unittest.TestCase):
    def setUp(self):
        w.analytics_data = AnalyticsData()
        self.client = w.app.test_client()

    def test_all_rankers_and_empty_search(self):
        for method in ("tfidf", "bm25", "custom", "word2vec"):
            response = self.client.post("/search", data={"search-query":"black polo shirt","ranking-method":method})
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"Black men polo shirt", response.data)
        response = self.client.post("/search", data={"search-query":"zzzxq","ranking-method":"tfidf"})
        self.assertIn(b"No products were found", response.data)
        self.assertEqual(w.analytics_data.summary()["no_result_count"], 1)

    def test_return_and_session_isolation(self):
        other = w.app.test_client()
        response = self.client.post("/search", data={"search-query":"black polo shirt","ranking-method":"tfidf"})
        self.assertIn(b"https://example.com/p1", response.data)
        search_id = next(reversed(w.analytics_data.queries))
        pid = w.analytics_data.queries[search_id]["result_pids"][0]
        response = self.client.get("/doc_details", query_string={"pid":pid, "search_id":search_id,"rank":1})
        self.assertEqual(response.status_code, 200)
        click = w.analytics_data.clicks[-1]["click_id"]
        args = {"search_id":search_id,"click_id":click}
        self.assertEqual(other.post("/results_return",query_string=args).status_code,204)
        self.assertIsNone(w.analytics_data.clicks[-1]["dwell_seconds"])
        self.assertEqual(self.client.post("/results_return",query_string=args).status_code,204)
        dwell = w.analytics_data.clicks[-1]["dwell_seconds"]
        self.assertIsNotNone(dwell)
        self.assertEqual(self.client.get("/results_return",query_string=args).status_code,200)
        self.assertEqual(dwell,w.analytics_data.clicks[-1]["dwell_seconds"])
        self.assertEqual(other.get("/results_return",query_string=args).status_code,404)
        self.assertIsNone(w.safe_retail_url("javascript:alert(1)"))
        self.assertEqual(w.analytics_data.summary()["click_count"],1)

    def test_provider_error_and_empty_response(self):
        from myapp.generation.rag import RAGGenerator
        item = w.search_engine.search("black polo shirt","id",w.corpus)[0]
        generator = RAGGenerator()
        with patch.dict(os.environ, {"GEMINI_API_KEY":"test"}), patch("myapp.generation.rag.genai.Client") as client:
            client.return_value.interactions.create.return_value.output_text = ""
            self.assertIn("empty summary",generator.generate_response("shirt",[item]))
            client.return_value.interactions.create.side_effect = TimeoutError()
            self.assertIn("TimeoutError",generator.generate_response("shirt",[item]))
        self.assertIn("No products",generator.generate_response("none",[]))

if __name__ == "__main__":
    unittest.main()
