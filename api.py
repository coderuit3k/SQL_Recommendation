from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any
import csv

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from pipeline import PipelineOrchestrator


class QueryRequest(BaseModel):
    query: str


app = FastAPI(title="DS2 Recommendation API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_pipeline() -> PipelineOrchestrator:
    return PipelineOrchestrator()


@lru_cache(maxsize=1)
def get_movie_lookup() -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    csv_path = Path(__file__).resolve().parent / "synthetic_data" / "merged_data.csv"
    if not csv_path.exists():
        return lookup

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            title = str(row.get("title") or "").strip()
            if not title:
                continue
            lookup[title.lower()] = {
                "title": title,
                "actor": str(row.get("actor") or "Unknown").strip() or "Unknown",
                "price": float(row.get("price") or 0),
                "category_name": str(row.get("categoryname") or "Unknown").strip() or "Unknown",
                "stock": int(float(row.get("quan_in_stock") or 0)),
            }
    return lookup


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query")
def query(payload: QueryRequest) -> dict[str, Any]:
    pipeline = get_pipeline()
    result = pipeline.run(payload.query)
    movie_lookup = get_movie_lookup()

    recommendation_items = []
    for item in result.get("similar_items", []) or []:
        if isinstance(item, dict):
            raw_title = item.get("title")
            key = str(raw_title or "").strip().lower()
            ref = movie_lookup.get(key, {})
            stock_value = item.get("stock")
            if stock_value is None:
                stock_value = ref.get("stock", "Unknown")

            actor_value = item.get("actor") or ref.get("actor", "Unknown")
            reason_value = item.get("reason") or item.get("explanation")
            if not reason_value:
                reason_value = f"Relevant to your query based on actor '{actor_value}' and category matching."

            recommendation_items.append(
                {
                    "title": raw_title or ref.get("title"),
                    "actor": actor_value,
                    "category_name": item.get("category_name") or ref.get("category_name", "Unknown"),
                    "price": item.get("price") if item.get("price") not in (None, 0, 0.0) else ref.get("price", 0),
                    "stock": stock_value,
                    "reason": reason_value,
                    "tags": list(item.get("tags", []) or []),
                }
            )
            continue

        raw_title = getattr(item, "title", None)
        key = str(raw_title or "").strip().lower()
        ref = movie_lookup.get(key, {})

        actor_value = getattr(item, "actor", None) or ref.get("actor", "Unknown")
        category_value = getattr(item, "category_name", None) or ref.get("category_name", "Unknown")
        price_value = getattr(item, "price", None)
        if price_value in (None, 0, 0.0):
            price_value = ref.get("price", 0)
        stock_value = getattr(item, "stock", None)
        if stock_value is None:
            stock_value = ref.get("stock", "Unknown")

        reason_value = getattr(item, "reason", None) or getattr(item, "explanation", None)
        if not reason_value:
            reason_value = f"Relevant to your query based on actor '{actor_value}' and category matching."

        recommendation_items.append(
            {
                "title": raw_title or ref.get("title"),
                "actor": actor_value,
                "category_name": category_value,
                "price": price_value,
                "stock": stock_value,
                "reason": reason_value,
                "tags": list(getattr(item, "tags", []) or []),
            }
        )

    df_result = result.get("df_result")
    dataframe_rows = []
    dataframe_columns = []
    if df_result is not None:
        try:
            dataframe_columns = list(df_result.columns)
            dataframe_rows = df_result.to_dict(orient="records")
        except Exception:
            dataframe_rows = []
            dataframe_columns = []

    # Cache replay fallback: use persisted analytic preview when DataFrame object is unavailable.
    if not dataframe_rows:
        cached_preview = result.get("cached_dataframe_preview") or []
        if isinstance(cached_preview, list) and cached_preview:
            dataframe_rows = [r for r in cached_preview if isinstance(r, dict)]
            if dataframe_rows:
                dataframe_columns = list(dataframe_rows[0].keys())

    return {
        "answer": result.get("answer", ""),
        "explanation_summary": result.get("explanation_summary", ""),
        "results": recommendation_items,
        "dataframe": {
            "columns": dataframe_columns,
            "rows": dataframe_rows,
        },
        "explanations": result.get("explanations", []) or [],
        "scoring_config": result.get("scoring_config", {}) or {},
        "router": result.get("router", {}) or {},
        "intent": result.get("intent", "SEARCH"),
    }
