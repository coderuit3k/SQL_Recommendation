import json
import math
import os
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional


@dataclass
class ScoringWeights:
    w_cohere: float = 0.40
    w_als: float = 0.30
    w_offline: float = 0.15
    w_price: float = 0.10
    w_stock: float = 0.05


@dataclass
class ScoringConfig:
    version: str = "v1.1"
    clamp_min: float = 0.0
    clamp_max: float = 1.0
    weights: ScoringWeights = field(default_factory=ScoringWeights)


@dataclass
class ScoredItem:
    prod_id: int
    title: str
    actor: str
    category_name: str
    price: float
    quan_in_stock: int
    base_similarity: float
    cohere_component: float
    als_component: float
    offline_component: float
    price_component: float
    stock_component: float
    score: float
    explanation_confidence: float
    relevance_reason: str


class ScoringFormula:
    """Aggregate search candidates using weighted formula and confidence output."""

    def __init__(self, config: Optional[ScoringConfig] = None):
        self.config = config or ScoringConfig()

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    @staticmethod
    def _normalize_rrf(rrf_score: float) -> float:
        # RRF score can exceed 1 in some settings; use smooth normalization.
        if rrf_score <= 0:
            return 0.0
        return rrf_score / (1.0 + rrf_score)

    @staticmethod
    def _normalize_als(als_score: float) -> float:
        # ALS score is often unbounded; logistic for stable [0,1].
        return 1.0 / (1.0 + math.exp(-als_score))

    @staticmethod
    def _keyword_overlap(user_query: str, title: str, actor: str, category_name: str) -> float:
        q_tokens = {t.strip().lower() for t in user_query.split() if len(t.strip()) > 1}
        d_tokens = set((title + " " + actor + " " + category_name).lower().split())
        if not q_tokens:
            return 0.0
        overlap = len(q_tokens.intersection(d_tokens))
        return overlap / max(1, len(q_tokens))

    @staticmethod
    def _price_component(price: float) -> float:
        # Lower price => slightly higher score, bounded.
        return math.exp(-max(price, 0) / 50.0)

    @staticmethod
    def _stock_component(quan_in_stock: int) -> float:
        if quan_in_stock <= 0:
            return 0.0
        # Saturating curve to avoid over-rewarding huge stock values.
        return 1.0 - math.exp(-quan_in_stock / 30.0)

    def score_items(self, user_query: str, items: List[Any]) -> List[ScoredItem]:
        _ = user_query
        scored: List[ScoredItem] = []
        w = self.config.weights

        for item in items:
            cohere_raw = float(getattr(item, "cohere_score", 0.0) or 0.0)
            rrf_raw = float(getattr(item, "rrf_score", getattr(item, "similarity_score", 0.0)) or 0.0)
            als_raw = float(getattr(item, "als_score", 0.0) or 0.0)
            offline_raw = float(getattr(item, "offline_score", 0.0) or 0.0)

            # If Cohere missing, fallback to normalized RRF
            cohere_c = cohere_raw if cohere_raw > 0 else self._normalize_rrf(rrf_raw)
            als_c = self._normalize_als(als_raw)
            offline_c = self._clamp(offline_raw, 0.0, 1.0)
            price_c = self._price_component(float(getattr(item, "price", 0.0) or 0.0))
            stock_c = self._stock_component(int(getattr(item, "quan_in_stock", 0) or 0))

            raw_score = (
                w.w_cohere * cohere_c
                + w.w_als * als_c
                + w.w_offline * offline_c
                + w.w_price * price_c
                + w.w_stock * stock_c
            )
            score = self._clamp(raw_score, self.config.clamp_min, self.config.clamp_max)

            confidence = self._clamp(0.45 * cohere_c + 0.30 * als_c + 0.15 * offline_c + 0.10 * stock_c, 0.0, 1.0)

            scored.append(
                ScoredItem(
                    prod_id=int(getattr(item, "prod_id", 0) or 0),
                    title=str(getattr(item, "title", "N/A") or "N/A"),
                    actor=str(getattr(item, "actor", "N/A") or "N/A"),
                    category_name=str(getattr(item, "category_name", "N/A") or "N/A"),
                    price=float(getattr(item, "price", 0.0) or 0.0),
                    quan_in_stock=int(getattr(item, "quan_in_stock", 0) or 0),
                    base_similarity=rrf_raw,
                    cohere_component=cohere_c,
                    als_component=als_c,
                    offline_component=offline_c,
                    price_component=price_c,
                    stock_component=stock_c,
                    score=score,
                    explanation_confidence=confidence,
                    relevance_reason=str(getattr(item, "relevance_reason", "") or ""),
                )
            )

        scored.sort(key=lambda x: x.score, reverse=True)
        return scored


class EvaluationLogger:
    """Store lightweight offline-style metrics for each request."""

    def __init__(self, log_dir: str = "backend/data/logs/evaluation"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def log(self, user_query: str, scored_items: List[ScoredItem], top_k: int = 5) -> str:
        selected = scored_items[:top_k]
        if not selected:
            metrics = {
                "timestamp": datetime.utcnow().isoformat(),
                "query": user_query,
                "top_k": top_k,
                "metrics": {
                    "avg_score": 0.0,
                    "avg_confidence": 0.0,
                    "in_stock_ratio": 0.0,
                    "price_mean": 0.0,
                },
                "items": [],
            }
        else:
            avg_score = sum(x.score for x in selected) / len(selected)
            avg_conf = sum(x.explanation_confidence for x in selected) / len(selected)
            in_stock = sum(1 for x in selected if x.quan_in_stock > 0) / len(selected)
            price_mean = sum(x.price for x in selected) / len(selected)

            metrics = {
                "timestamp": datetime.utcnow().isoformat(),
                "query": user_query,
                "top_k": top_k,
                "metrics": {
                    "avg_score": round(avg_score, 6),
                    "avg_confidence": round(avg_conf, 6),
                    "in_stock_ratio": round(in_stock, 6),
                    "price_mean": round(price_mean, 6),
                },
                "items": [asdict(x) for x in selected],
            }

        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        out_file = self.log_dir / f"eval_metrics_{ts}.json"
        with out_file.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        return str(out_file)


class ExplainRouter:
    """Build concise explanation payload from scored items."""

    @staticmethod
    def build_explanations(scored_items: List[ScoredItem], top_k: int = 5) -> List[Dict[str, Any]]:
        payload = []
        for x in scored_items[:top_k]:
            payload.append(
                {
                    "prod_id": x.prod_id,
                    "title": x.title,
                    "score": round(x.score, 4),
                    "explanation_confidence": round(x.explanation_confidence, 4),
                    "feature_importance": {
                        "cohere": round(x.cohere_component, 4),
                        "als": round(x.als_component, 4),
                        "price": round(x.price_component, 4),
                        "stock": round(x.stock_component, 4),
                    },
                    "reason": x.relevance_reason or "Similar content",
                }
            )
        return payload


class OptimizedDecisionScoringFlow:
    """End-to-end scoring + ranking + evaluation + explanation layer."""

    def __init__(self, config_path: Optional[str] = None):
        self.config = self._load_config(config_path)
        self.scorer = ScoringFormula(self.config)
        self.evaluator = EvaluationLogger()
        self.explainer = ExplainRouter()

    @staticmethod
    def _load_config(config_path: Optional[str]) -> ScoringConfig:
        if not config_path:
            return ScoringConfig()
        if not os.path.exists(config_path):
            return ScoringConfig()

        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        weights = data.get("weights", {})
        return ScoringConfig(
            version=str(data.get("version", "v1.1")),
            clamp_min=float(data.get("clamp_min", 0.0)),
            clamp_max=float(data.get("clamp_max", 1.0)),
            weights=ScoringWeights(
                w_cohere=float(weights.get("w_cohere", 0.40)),
                w_als=float(weights.get("w_als", 0.30)),
                w_offline=float(weights.get("w_offline", 0.15)),
                w_price=float(weights.get("w_price", 0.10)),
                w_stock=float(weights.get("w_stock", 0.05)),
            ),
        )

    def run(self, user_query: str, retrieval_items: List[Any], top_k: int = 5) -> Dict[str, Any]:
        t0 = perf_counter()
        scored_items = self.scorer.score_items(user_query, retrieval_items)
        t1 = perf_counter()

        eval_log_file = self.evaluator.log(user_query, scored_items, top_k=top_k)
        t2 = perf_counter()

        explanations = self.explainer.build_explanations(scored_items, top_k=top_k)
        t3 = perf_counter()

        return {
            "ranked_items": scored_items[:top_k],
            "all_scored_items": scored_items,
            "explanations": explanations,
            "evaluation_log": eval_log_file,
            "scoring_config": {
                "version": self.config.version,
                "weights": asdict(self.config.weights),
            },
            "stage_timings_ms": {
                "score_items": round((t1 - t0) * 1000, 3),
                "evaluation_log": round((t2 - t1) * 1000, 3),
                "build_explanations": round((t3 - t2) * 1000, 3),
                "total": round((t3 - t0) * 1000, 3),
            },
        }