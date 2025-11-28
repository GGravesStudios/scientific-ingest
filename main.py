import os
import json
import logging
import datetime as dt
from typing import List, Dict, Any, Tuple

import requests
import feedparser
from fastapi import FastAPI, HTTPException

from google.cloud import storage
from google.cloud import bigquery

# ---------- Logging ----------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------- Config from environment ----------
PROJECT_ID = os.environ.get("PROJECT_ID")
BQ_DATASET = os.environ.get("BQ_DATASET", "scientific_warehouse")
RAW_BUCKET_NAME = os.environ.get("RAW_BUCKET_NAME")

if not PROJECT_ID:
    logger.warning("PROJECT_ID not set; BigQuery client will infer project from environment.")
if not RAW_BUCKET_NAME:
    logger.warning("RAW_BUCKET_NAME not set; ingestion endpoints that write to GCS will fail.")

# ---------- GCP clients ----------
bq_client = bigquery.Client(project=PROJECT_ID) if PROJECT_ID else bigquery.Client()
storage_client = storage.Client()

app = FastAPI(title="Scientific Ingest Service")


# ---------- Helper functions ----------

def ensure_dataset_exists() -> None:
    """Create the BigQuery dataset if it does not exist."""
    if not BQ_DATASET:
        raise RuntimeError("BQ_DATASET environment variable is not set.")

    dataset_id = f"{bq_client.project}.{BQ_DATASET}"
    dataset = bigquery.Dataset(dataset_id)
    dataset.location = "US"  # Adjust if you use a different location

    try:
        bq_client.get_dataset(dataset_id)
    except Exception:
        logger.info(f"Creating BigQuery dataset {dataset_id}")
        bq_client.create_dataset(dataset, exists_ok=True)


def ensure_table_exists(table_id: str, schema: List[bigquery.SchemaField]) -> None:
    """Create the table if it does not exist (and ensure dataset exists)."""
    ensure_dataset_exists()
    table_ref = bq_client.dataset(BQ_DATASET).table(table_id)
    try:
        bq_client.get_table(table_ref)
    except Exception:
        logger.info(f"Creating BigQuery table {BQ_DATASET}.{table_id}")
        table = bigquery.Table(table_ref, schema=schema)
        bq_client.create_table(table)


def insert_rows(table_id: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        logger.info(f"No rows to insert into {BQ_DATASET}.{table_id}")
        return
    table_ref = bq_client.dataset(BQ_DATASET).table(table_id)
    errors = bq_client.insert_rows_json(table_ref, rows)
    if errors:
        logger.error(f"BigQuery insert errors for {table_id}: {errors}")
        raise RuntimeError(f"BigQuery insert errors: {errors}")


def write_raw_to_gcs(prefix: str, payload: Any) -> str:
    """Store raw API response in GCS as JSON."""
    if not RAW_BUCKET_NAME:
        raise RuntimeError("RAW_BUCKET_NAME is not configured as an environment variable.")

    bucket = storage_client.bucket(RAW_BUCKET_NAME)
    now = dt.datetime.utcnow()
    blob_path = f"{prefix}/{now:%Y/%m/%d/%H%M%S}.json"
    blob = bucket.blob(blob_path)
    blob.upload_from_string(
        data=json.dumps(payload, default=str),
        content_type="application/json",
    )
    gcs_uri = f"gs://{RAW_BUCKET_NAME}/{blob_path}"
    logger.info(f"Wrote raw payload to {gcs_uri}")
    return gcs_uri


# ---------- arXiv ingestion ----------

def fetch_arxiv_recent(max_results: int = 20) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Fetch recent physics submissions from arXiv API.
    Returns (normalized_rows, raw_response_for_archival).
    """
    base_url = "http://export.arxiv.org/api/query"
    params = {
        "search_query": "cat:physics.*",
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "max_results": str(max_results),
    }
    resp = requests.get(base_url, params=params, timeout=30)
    if resp.status_code != 200:
        logger.error(f"arXiv API error: status {resp.status_code}")
        raise HTTPException(status_code=502, detail=f"arXiv API error: {resp.status_code}")

    feed = feedparser.parse(resp.text)
    rows: List[Dict[str, Any]] = []
    for entry in feed.entries:
        primary_cat = None
        if hasattr(entry, "arxiv_primary_category"):
            primary_cat = entry.get("arxiv_primary_category", {}).get("term")

        rows.append({
            "paper_id": entry.get("id"),
            "title": entry.get("title", "").strip().replace("\n", " "),
            "summary": entry.get("summary", "").strip(),
            "published": entry.get("published"),
            "updated": entry.get("updated"),
            "primary_category": primary_cat,
            "authors": [a.name for a in entry.authors] if hasattr(entry, "authors") else [],
            "source": "arxiv",
        })

    return rows, {"raw": resp.text}


def ensure_arxiv_table() -> None:
    schema = [
        bigquery.SchemaField("paper_id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("title", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("summary", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("published", "TIMESTAMP", mode="NULLABLE"),
        bigquery.SchemaField("updated", "TIMESTAMP", mode="NULLABLE"),
        bigquery.SchemaField("primary_category", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("authors", "STRING", mode="REPEATED"),
        bigquery.SchemaField("source", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("raw_ref", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("ingested_at", "TIMESTAMP", mode="REQUIRED"),
    ]
    ensure_table_exists("papers", schema)


@app.post("/ingest/arxiv")
def ingest_arxiv():
    try:
        ensure_arxiv_table()
        rows, raw = fetch_arxiv_recent(max_results=50)
        gcs_path = write_raw_to_gcs("arxiv", raw)
        now = dt.datetime.utcnow().isoformat()

        for r in rows:
            r["raw_ref"] = gcs_path
            r["ingested_at"] = now

        insert_rows("papers", rows)
        return {"status": "ok", "rows_inserted": len(rows), "raw_gcs_path": gcs_path}
    except Exception as e:
        logger.exception("Error in ingest_arxiv")
        raise HTTPException(status_code=500, detail=f"arXiv ingest failed: {e}")


# ---------- NASA Exoplanet ingestion ----------

def fetch_nasa_exoplanets(limit: int = 2000) -> Tuple[List[Dict[str, Any]], Any]:
    """
    Fetch exoplanets from NASA Exoplanet Archive PS table via TAP.
    """
    tap_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    query = f"select top {limit} * from ps"
    params = {
        "query": query,
        "format": "json",
    }
    resp = requests.get(tap_url, params=params, timeout=60)
    if resp.status_code != 200:
        logger.error(f"NASA Exoplanet API error: status {resp.status_code}")
        raise HTTPException(status_code=502, detail=f"NASA Exoplanet API error: {resp.status_code}")
    data = resp.json()

    if not isinstance(data, list):
        logger.warning("Unexpected NASA Exoplanet API response shape; expected list.")
        # Try to normalize if it's nested
        if isinstance(data, dict):
            data = data.get("data", []) or data.get("results", []) or []

    rows: List[Dict[str, Any]] = []
    for row in data:
        if not isinstance(row, dict):
            continue
        rows.append({
            "planet_name": row.get("pl_name"),
            "hostname": row.get("hostname"),
            "discovery_method": row.get("discoverymethod"),
            "orbital_period": row.get("pl_orbper"),
            "planet_radius": row.get("pl_rade"),
            "planet_mass": row.get("pl_bmasse"),
            "stellar_teff": row.get("st_teff"),
            "stellar_logg": row.get("st_logg"),
            "stellar_mass": row.get("st_mass"),
            "stellar_radius": row.get("st_rad"),
            "source": "nasa_exoplanet",
        })

    return rows, data


def ensure_exoplanet_table() -> None:
    schema = [
        bigquery.SchemaField("planet_name", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("hostname", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("discovery_method", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("orbital_period", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("planet_radius", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("planet_mass", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("stellar_teff", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("stellar_logg", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("stellar_mass", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("stellar_radius", "FLOAT", mode="NULLABLE"),
        bigquery.SchemaField("source", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("raw_ref", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("ingested_at", "TIMESTAMP", mode="REQUIRED"),
    ]
    ensure_table_exists("exoplanets", schema)


@app.post("/ingest/nasa-exoplanet")
def ingest_nasa_exoplanet():
    try:
        ensure_exoplanet_table()
        rows, raw = fetch_nasa_exoplanets(limit=2000)
        gcs_path = write_raw_to_gcs("nasa_exoplanet", raw)
        now = dt.datetime.utcnow().isoformat()

        for r in rows:
            r["raw_ref"] = gcs_path
            r["ingested_at"] = now

        insert_rows("exoplanets", rows)
        return {"status": "ok", "rows_inserted": len(rows), "raw_gcs_path": gcs_path}
    except Exception as e:
        logger.exception("Error in ingest_nasa_exoplanet")
        raise HTTPException(status_code=500, detail=f"NASA Exoplanet ingest failed: {e}")


# ---------- DOE OSTI ingestion ----------

def fetch_osti_recent(size: int = 50) -> Tuple[List[Dict[str, Any]], Any]:
    """
    Fetch recent DOE research records from OSTI API.

    The OSTI API can return either:
    - a list of records, OR
    - a dict with keys like "records" or "response"->"docs".
    """
    base_url = "https://www.osti.gov/api/v1/records"
    params = {
        "size": str(size),
        "sort": "entry_date:desc",
    }
    resp = requests.get(base_url, params=params, timeout=30)
    if resp.status_code != 200:
        logger.error(f"OSTI API error: status {resp.status_code}")
        raise HTTPException(status_code=502, detail=f"OSTI API error: {resp.status_code}")

    data = resp.json()

    # Normalize to a list of records
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = data.get("records") or data.get("response", {}).get("docs", [])
    else:
        logger.error(f"Unexpected OSTI API response type: {type(data)}")
        raise HTTPException(status_code=500, detail="Unexpected OSTI API response format")

    rows: List[Dict[str, Any]] = []
    for rec in items:
        if not isinstance(rec, dict):
            continue
        rows.append({
            "osti_id": rec.get("osti_id") or rec.get("id"),
            "title": rec.get("title"),
            "doi": rec.get("doi"),
            "publication_date": rec.get("publication_date") or rec.get("date"),
            "research_org": rec.get("research_org"),
            "sponsor_org": rec.get("sponsor_org"),
            "contract_number": rec.get("contract_number"),
            "subject_categories": rec.get("subject_category"),
            "source": "osti",
        })

    return rows, data


def ensure_osti_table() -> None:
    schema = [
        bigquery.SchemaField("osti_id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("title", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("doi", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("publication_date", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("research_org", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("sponsor_org", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("contract_number", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("subject_categories", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("source", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("raw_ref", "STRING", mode="NULLABLE"),
        bigquery.SchemaField("ingested_at", "TIMESTAMP", mode="REQUIRED"),
    ]
    ensure_table_exists("doe_publications", schema)


@app.post("/ingest/osti")
def ingest_osti():
    try:
        ensure_osti_table()
        rows, raw = fetch_osti_recent(size=50)
        gcs_path = write_raw_to_gcs("osti", raw)
        now = dt.datetime.utcnow().isoformat()

        for r in rows:
            r["raw_ref"] = gcs_path
            r["ingested_at"] = now

        insert_rows("doe_publications", rows)
        return {"status": "ok", "rows_inserted": len(rows), "raw_gcs_path": gcs_path}
    except Exception as e:
        logger.exception("Error in ingest_osti")
        raise HTTPException(status_code=500, detail=f"OSTI ingest failed: {e}")


# ---------- Health check ----------

@app.get("/health")
def health():
    return {"status": "ok"}


# ---------- Local dev entrypoint (Cloud Run uses buildpacks) ----------

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
