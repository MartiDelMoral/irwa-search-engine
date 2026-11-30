import os
import time
import secrets
from pathlib import Path
from urllib.parse import urlparse

import httpagentparser
from dotenv import load_dotenv
from flask import Flask, abort, g, render_template, request, session

from myapp.analytics.analytics_data import AnalyticsData, ClickedDoc
from myapp.analytics.geolocation import GeoLocator
from myapp.generation.rag import RAGGenerator
from myapp.search.algorithms import RANKING_METHODS
from myapp.search.load_corpus import load_corpus
from myapp.search.objects import Document, StatsDocument
from myapp.search.search_engine import SearchEngine

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY") or secrets.token_hex(16)
app.session_cookie_name = os.getenv("SESSION_COOKIE_NAME", "irwa_session")

search_engine = SearchEngine()
analytics_data = AnalyticsData()
rag_generator = RAGGenerator()
geo_locator = GeoLocator(os.getenv("GEOIP_DATABASE_PATH"))

@app.template_filter("safe_retail_url")
def safe_retail_url(value):
    parsed = urlparse(value or "")
    return value if parsed.scheme in ("http", "https") and parsed.netloc else None


repository_root = Path(__file__).resolve().parent
data_path = os.getenv("DATA_FILE_PATH", "data/fashion_products_dataset.json")
data_path = Path(data_path)
if not data_path.is_absolute():
    data_path = repository_root / data_path
corpus: dict[str, Document] = load_corpus(data_path)


@app.before_request
def start_request_timer():
    g.request_started_at = time.perf_counter()
    g.visitor_location = None
    if "visitor_id" not in session:
        session["visitor_id"] = secrets.token_hex(8)
    if session["visitor_id"] not in analytics_data.sessions:
        g.visitor_location = geo_locator.lookup(request.remote_addr)


@app.after_request
def collect_request(response):
    visitor_id = session.get("visitor_id", "unknown")
    elapsed_ms = (time.perf_counter() - g.request_started_at) * 1000
    analytics_data.record_request(
        request.path, request.method, response.status_code,
        elapsed_ms, visitor_id, location=g.visitor_location,
    )
    return response


@app.route("/")
def index():
    return render_template(
        "index.html",
        page_title="Search",
        ranking_methods=RANKING_METHODS,
    )


@app.route("/search", methods=["POST"])
def search_form_post():
    search_query = request.form.get("search-query", "").strip()
    ranking_method = request.form.get("ranking-method", "tfidf")
    if not search_query:
        abort(400, description="Enter a search query.")
    if ranking_method not in RANKING_METHODS:
        abort(400, description="Unknown ranking method.")

    visitor_id = session["visitor_id"]
    search_id = analytics_data.save_query_terms(
        search_query,
        session_id=visitor_id,
        ranking_method=ranking_method,
    )
    results = search_engine.search(
        search_query, search_id, corpus, ranking_method=ranking_method
    )
    analytics_data.queries[search_id]["result_pids"] = [
        item.pid for item in results
    ]
    rag_response = rag_generator.generate_response(search_query, results)

    analytics_data.queries[search_id]["results"] = results
    analytics_data.queries[search_id]["rag_response"] = rag_response
    session["last_search_id"] = search_id
    return render_template(
        "results.html",
        results_list=results,
        page_title="Results",
        found_counter=len(results),
        rag_response=rag_response,
        ranking_method=ranking_method,
        search_query=search_query,
        search_id=search_id,
    )


@app.route("/doc_details", methods=["GET"])
def doc_details():
    document_id = request.args.get("pid", "")
    document = corpus.get(document_id)
    if document is None:
        abort(404)

    search_id = request.args.get("search_id", "")
    rank = request.args.get("rank", request.args.get("param2", "0"))
    click_id = None
    if search_id:
        try:
            rank_number = int(rank)
        except ValueError:
            rank_number = 0
        query = analytics_data.queries.get(search_id)
        if query and query["session_id"] == session["visitor_id"] and 1 <= rank_number <= len(query["result_pids"] or []) and query["result_pids"][rank_number - 1] == document_id:
            click_id = analytics_data.record_click(search_id, document_id, rank_number, session["visitor_id"])

    return render_template(
        "doc_details.html",
        page_title=document.title,
        document=document,
        search_id=search_id,
        click_id=click_id,
    )


@app.route("/stats")
def stats():
    docs = []
    for document_id, count in analytics_data.fact_clicks.most_common():
        document = corpus.get(document_id)
        if document:
            docs.append(StatsDocument(
                pid=document.pid,
                title=document.title,
                description=document.description,
                url=document.url,
                count=count,
            ))
    return render_template("stats.html", clicks_data=docs)


@app.route("/dashboard")
def dashboard():
    metrics = analytics_data.summary()
    return render_template(
        "dashboard.html",
        page_title="Analytics dashboard",
        metrics=metrics,
        corpus=corpus,
        geoip_attribution=os.getenv("GEOIP_ATTRIBUTION"),
    )


@app.route("/results_return", methods=["GET", "POST"])
def results_return():
    search_id = request.args.get("search_id", "")
    click_id = request.args.get("click_id", "")
    analytics_data.record_return(search_id, session["visitor_id"], click_id)
    if request.method == "POST":
        return "", 204
    query = analytics_data.queries.get(search_id)
    if not query or query["session_id"] != session["visitor_id"] or "results" not in query:
        abort(404)
    results = query["results"]
    return render_template("results.html", results_list=results, page_title="Results",
        found_counter=len(results), rag_response=query["rag_response"],
        ranking_method=query["ranking_method"], search_query=query["query"], search_id=search_id)


@app.route("/health")
def health():
    return {"status": "ok", "documents": len(corpus)}


if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8088")),
        threaded=True,
        debug=os.getenv("DEBUG", "").lower() == "true",
    )
