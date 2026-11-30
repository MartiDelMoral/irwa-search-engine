# IRWA fashion search engine

A Flask search interface for the course e-commerce dataset. It offers TF-IDF, BM25, a custom product-aware score and Word2Vec. Gemini can generate recommendations from the returned products. The dashboard reports searches, product opens, sessions and requests.

## Setup

Use Python 3.12. Clone the team repository and check out the Part 4 correction branch after it has been pushed, or use the supplied checkout.

    git clone https://github.com/MartiDelMoral/irwa-search-engine.git
    cd irwa-search-engine
    git checkout fix/part4-submission
    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m nltk.downloader stopwords

On macOS or Linux use .venv/bin/python. Place the provided dataset at data/fashion_products_dataset.json, or set DATA_FILE_PATH in a local .env file. Copy .env.example to .env, set a private SECRET_KEY, and optionally set GEMINI_API_KEY. Never commit .env. Without a key the application shows a labelled catalogue fallback.

    .venv\Scripts\python web_app.py

Open http://127.0.0.1:8088/ and select a ranking method. The results list shows up to 20 products. Each title opens details and, when a valid retailer URL exists, a separate link opens the retailer. The dashboard is available from the navigation.

## Tests and evaluation

    .venv\Scripts\python -m unittest discover -s tests -v
    .venv\Scripts\python scripts/evaluate_rag.py

The tests use a small included fixture. The evaluation script requires the full corpus and a working Gemini key. It saves model responses and retrieved products locally in rag_evaluation.local.json. Compare every product claim against the saved fields and judge whether the response fits the query. The baseline prompt is an approximation of the Part 3 prompt using the same Gemini model, so provider differences do not confound this comparison.

Analytics are stored in memory and reset on restart. Session identifiers are browser cookies, not counts of people. Clicks are product-detail opens, and dwell is recorded only when the browser sends a return event. Generation depends on the external provider and generated statements should be checked against product details.

## Optional visitor location

To record approximate country and city, obtain a compatible City MMDB database and set GEOIP_DATABASE_PATH in .env to its local file path. The free DB-IP City Lite database is available at https://db-ip.com/db/lite.php. When using it, set GEOIP_ATTRIBUTION=DB-IP so the dashboard shows the required attribution link. GeoLite2 City from MaxMind is another compatible option. The application reads this local file and records the resulting location once per cookie session. It does not send addresses to a geolocation service or store the raw IP address in its analytics records. The dashboard groups sessions with a resolved location.

Localhost and private addresses have no public location, and a missing database, unknown address or unavailable city can leave fields unknown. Locations are estimates. The application uses the direct connection address and does not trust forwarded headers by default. A deployment behind a reverse proxy must configure a trusted proxy explicitly to obtain the visitor address. The DB-IP Lite data is licensed under CC BY 4.0 and must be attributed to DB-IP. Follow the selected database provider’s terms and update the database as required.
