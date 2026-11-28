"""Compare Part 3 and Part 4 prompts using the same Gemini model and products."""
import json
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv
from google import genai
from myapp.generation.rag import RAGGenerator
from myapp.search.load_corpus import load_corpus
from myapp.search.search_engine import SearchEngine

load_dotenv()
if not os.getenv("GEMINI_API_KEY"):
    raise SystemExit("Set GEMINI_API_KEY in your environment or local .env first.")
corpus = load_corpus(os.getenv("DATA_FILE_PATH", "data/fashion_products_dataset.json"))
engine = SearchEngine()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
baseline = """You are an expert product advisor helping users choose the best option from retrieved e-commerce products.
Identify the single best product matching the request. Give its PID and name, explain why using attributes like price, features, quality or fit, and mention an alternative if useful. If no product is a good fit, return only: There are no good products that fit the request based on the retrieved results.
Retrieved products:
{products}
User request:
{query}"""
cases = [("men black polo t shirt", "tfidf"), ("women solid track pants", "custom"), ("zzzxqnonproduct", "tfidf")]
records = []
for query, method in cases:
    items = engine.search(query, "evaluation", corpus, ranking_method=method)
    product_lines = [f"- PID: {x.pid}, Title: {x.title}" for x in items]
    enriched = [f"- PID: {x.pid}; Title: {x.title}; Brand: {x.brand}; Price: {x.selling_price}; Discount: {x.discount}; Rating: {x.average_rating}; Description: {x.description}" for x in items]
    prompts = {
        "baseline": baseline.format(products="\n".join(product_lines), query=query),
        "improved": RAGGenerator.PROMPT_TEMPLATE.format(retrieved_results="\n".join(enriched), user_query=query),
    }
    result = {"query":query, "ranker":method, "model":model,
              "products":[x.model_dump() for x in items], "responses":{}}
    for version, prompt in prompts.items():
        if version == "improved" and not items:
            result["responses"][version] = {"text":"No products were found for this query.", "seconds":0}
            continue
        start = time.perf_counter()
        try:
            response = client.interactions.create(model=model, input=prompt, store=False)
            result["responses"][version] = {"text":response.output_text, "seconds":round(time.perf_counter()-start,2)}
        except Exception as exc:
            result["responses"][version] = {"error":type(exc).__name__}
    records.append(result)
Path("rag_evaluation.local.json").write_text(json.dumps(records, indent=2, ensure_ascii=False),encoding="utf-8")
print("Saved rag_evaluation.local.json. Check each PID, price, rating, claim, relevance and abstention against the recorded products.")
