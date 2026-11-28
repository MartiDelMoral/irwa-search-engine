from collections import Counter
from datetime import datetime
from threading import Lock
from uuid import uuid4


class AnalyticsData:
    """Simple in-memory analytics tables."""

    def __init__(self):
        self.fact_clicks = Counter()
        self.queries = {}
        self.clicks = []
        self.requests = []
        self.sessions = {}
        self._lock = Lock()

    def save_query_terms(self, terms: str, session_id: str = "unknown",
                         ranking_method: str = "tfidf",
                         result_pids: list[str] | None = None) -> str:
        search_id = uuid4().hex
        with self._lock:
            self.queries[search_id] = {
                "query": terms,
                "terms": terms.split(),
                "term_count": len(terms.split()),
                "ranking_method": ranking_method,
                "result_pids": list(result_pids) if result_pids is not None else None,
                "session_id": session_id,
                "timestamp": datetime.utcnow(),
            }
            session = self.sessions.setdefault(session_id, {
                "started_at": datetime.utcnow(),
                "query_count": 0,
                "request_count": 0,
            })
            session["query_count"] += 1
        return search_id

    def record_request(self, path: str, method: str, status: int,
                       duration_ms: float, session_id: str, location: dict | None = None) -> None:
        with self._lock:
            self.requests.append({
                "path": path,
                "method": method,
                "status": status,
                "duration_ms": round(duration_ms, 2),
                "session_id": session_id,
                "timestamp": datetime.utcnow(),
            })
            session = self.sessions.setdefault(session_id, {
                "started_at": datetime.utcnow(),
                "query_count": 0,
                "request_count": 0,
            })
            session["request_count"] += 1
            if location:
                session["location"] = location

    def record_click(self, search_id: str, document_id: str,
                     rank: int, session_id: str) -> bool:
        with self._lock:
            query = self.queries.get(search_id)
            if not query or query["session_id"] != session_id:
                return False
            click = {
                "click_id": uuid4().hex,
                "search_id": search_id,
                "document_id": document_id,
                "rank": rank,
                "session_id": session_id,
                "timestamp": datetime.utcnow(),
                "dwell_seconds": None,
            }
            self.clicks.append(click)
            self.fact_clicks[document_id] += 1
            query["last_click"] = click
        return click["click_id"]

    def record_return(self, search_id: str, session_id: str, click_id: str) -> None:
        with self._lock:
            query = self.queries.get(search_id)
            if not query or query["session_id"] != session_id:
                return
            click = next((c for c in self.clicks if c["click_id"] == click_id and c["search_id"] == search_id and c["session_id"] == session_id), None)
            if click and click["dwell_seconds"] is None:
                elapsed = (datetime.utcnow() - click["timestamp"]).total_seconds()
                click["dwell_seconds"] = max(0, round(elapsed, 2))

    def summary(self) -> dict:
        with self._lock:
            queries = list(self.queries.values())
            clicks = list(self.clicks)
            requests = list(self.requests)
            sessions = list(self.sessions.values())

        return {
            "search_count": len(queries),
            "click_count": len(clicks),
            "session_count": len(sessions),
            "locations": Counter(
                (session["location"].get("city") or "Unknown city",
                 session["location"].get("country") or "Unknown country")
                for session in sessions if session.get("location")
            ).most_common(10),
            "request_count": len(requests),
            "no_result_count": sum(q["result_pids"] == [] for q in queries),
            "top_queries": Counter(q["query"] for q in queries).most_common(10),
            "ranking_counts": Counter(
                q["ranking_method"] for q in queries
            ),
            "top_documents": self.fact_clicks.most_common(10),
        }


class ClickedDoc:
    def __init__(self, doc_id, description, counter):
        self.doc_id = doc_id
        self.description = description
        self.counter = counter
