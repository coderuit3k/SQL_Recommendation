from typing import Any, Dict, List, Optional
from pathlib import Path
import joblib
import pandas as pd
from recommendation.optimized_flow import OptimizedDecisionScoringFlow
from scoring_service.model_registry import is_model_approved, load_latest_registry


class ScoringService:
    """Wrapper service around OptimizedDecisionScoringFlow with optional approved offline ranker."""

    def __init__(self, config_path: Optional[str] = None):
        self._flow = OptimizedDecisionScoringFlow(config_path=config_path)
        self._registry = load_latest_registry()
        self._registry_approved = is_model_approved(self._registry)

        self._offline_ranker = None
        self._offline_feature_cols: List[str] = []
        self._offline_als_lookup: Dict[str, float] = {}
        self._dynamic_weights: Dict[str, float] = {}
        self._load_offline_ranker_if_available()
        self._apply_lightgbm_weights_if_available()
        self._apply_dynamic_weights_if_available()

    def _load_offline_ranker_if_available(self) -> None:
        if not self._registry_approved or not self._registry:
            return

        artifacts = self._registry.get("artifacts", {})
        model_path = artifacts.get("model_path")
        mappings_path = artifacts.get("mappings_path")
        if not model_path or not mappings_path:
            return

        if not Path(model_path).exists() or not Path(mappings_path).exists():
            return

        try:
            self._offline_ranker = joblib.load(model_path)
            mappings = joblib.load(mappings_path)
            self._offline_feature_cols = list(mappings.get("feature_cols", []))
            self._dynamic_weights = dict((self._registry or {}).get("dynamic_weights", {}) or {})

            # Preferred structured path from manifest artifacts
            als_path = str(artifacts.get("als_lookup_path", "") or "")
            if als_path and Path(als_path).exists():
                self._offline_als_lookup = joblib.load(als_path)
            else:
                # Backward compatibility: parse old notes format
                notes = str((self._registry or {}).get("notes", ""))
                marker = "als_lookup_path="
                if marker in notes:
                    legacy_als_path = notes.split(marker, 1)[1].strip()
                    if Path(legacy_als_path).exists():
                        self._offline_als_lookup = joblib.load(legacy_als_path)
        except Exception:
            self._offline_ranker = None
            self._offline_feature_cols = []
            self._offline_als_lookup = {}
            self._dynamic_weights = {}

    def _apply_lightgbm_weights_if_available(self) -> None:
        """
        Derive price/stock weights from approved LightGBM ranker feature importances
        instead of hard-coded formula defaults.
        """
        if not self._offline_ranker:
            return

        try:
            importances = getattr(self._offline_ranker, "feature_importances_", None)
            if importances is None or not len(importances) or not self._offline_feature_cols:
                return

            # Map importances by feature name
            imp_map = {
                str(col): float(imp)
                for col, imp in zip(self._offline_feature_cols, importances)
            }

            # Aggregate related features
            price_features = ["price", "price_dev"]
            stock_features = ["stock_ratio", "reorder_rate"]

            price_imp = sum(imp_map.get(f, 0.0) for f in price_features)
            stock_imp = sum(imp_map.get(f, 0.0) for f in stock_features)

            total_imp = sum(float(v) for v in imp_map.values())
            if total_imp <= 0:
                return

            # Convert to normalized contributions and map to combined budget.
            price_share = max(0.0, price_imp) / total_imp
            stock_share = max(0.0, stock_imp) / total_imp
            combined = price_share + stock_share
            if combined <= 0:
                return

            weights = self._flow.config.weights
            budget = float(weights.w_price + weights.w_stock)
            weights.w_price = budget * (price_share / combined)
            weights.w_stock = budget * (stock_share / combined)
        except Exception:
            # Keep defaults if model does not expose importances
            return

    def _apply_dynamic_weights_if_available(self) -> None:
        if not self._dynamic_weights:
            return

        weights = self._flow.config.weights
        for key in ["w_cohere", "w_als", "w_offline", "w_price", "w_stock"]:
            if key in self._dynamic_weights:
                try:
                    setattr(weights, key, float(self._dynamic_weights[key]))
                except Exception:
                    pass

    def _build_offline_feature_row(self, item: Any) -> Dict[str, float]:
        score = float(getattr(item, "score", 0.0) or 0.0)
        price = float(getattr(item, "price", 0.0) or 0.0)
        sales = float(getattr(item, "sales", 0.0) or 0.0)
        stock = float(getattr(item, "quan_in_stock", 0.0) or 0.0)
        special = float(getattr(item, "special", 0.0) or 0.0)

        base = {
            "als_score": score,
            "bm25_score": score,
            "retrieval_overlap": 1.0,
            "popularity": sales,
            "trending": sales,
            "cat_affinity": 0.0,
            "actor_affinity": 0.0,
            "max_hist_sim": score,
            "mean_hist_sim": score,
            "price": price,
            "price_dev": abs(price),
            "reorder_rate": 1.0,
            "stock_ratio": stock / (sales + 1.0),
            "user_age": 0.0,
            "user_income": 0.0,
            "is_special": special,
            "days_since_item_seen": 999.0,
            "days_since_user_purchase": 999.0,
            "same_cat_as_last": 0.0,
            "same_actor_as_last": 0.0,
        }
        return base

    def _predict_offline_scores(self, retrieval_items: List[Any]) -> Dict[str, float]:
        if not self._offline_ranker or not self._offline_feature_cols or not retrieval_items:
            return {}

        rows = [self._build_offline_feature_row(it) for it in retrieval_items]
        feat_df = pd.DataFrame(rows)
        for col in self._offline_feature_cols:
            if col not in feat_df.columns:
                feat_df[col] = 0.0
        feat_df = feat_df[self._offline_feature_cols]

        raw_scores = self._offline_ranker.predict(feat_df)
        min_s = float(min(raw_scores)) if len(raw_scores) else 0.0
        max_s = float(max(raw_scores)) if len(raw_scores) else 0.0

        out: Dict[str, float] = {}
        for item, s in zip(retrieval_items, raw_scores):
            prod_id = str(getattr(item, "prod_id", "") or "")
            if not prod_id:
                continue
            if max_s - min_s < 1e-8:
                out[prod_id] = 0.0
            else:
                out[prod_id] = float((float(s) - min_s) / (max_s - min_s + 1e-8))
        return out

    def score_and_rank(self, user_query: str, retrieval_items: List[Any], top_k: int = 5) -> Dict[str, Any]:
        # Hydrate ALS score from offline lookup before Stage-3 scoring
        hydrated_items: List[Any] = []
        als_hits = 0
        for item in retrieval_items:
            prod_id = str(getattr(item, "prod_id", "") or "")
            als_score = self._offline_als_lookup.get(prod_id, 0.0)
            if als_score > 0:
                als_hits += 1
            try:
                setattr(item, "als_score", float(als_score))
                hydrated_items.append(item)
            except Exception:
                # Fallback for dict-like item payloads
                if isinstance(item, dict):
                    item["als_score"] = float(als_score)
                hydrated_items.append(item)

        offline_scores = self._predict_offline_scores(hydrated_items)
        for item in hydrated_items:
            prod_id = str(getattr(item, "prod_id", "") or "")
            if not prod_id:
                continue
            off_s = float(offline_scores.get(prod_id, 0.0))
            try:
                setattr(item, "offline_score", off_s)
            except Exception:
                if isinstance(item, dict):
                    item["offline_score"] = off_s

        result = self._flow.run(user_query=user_query, retrieval_items=hydrated_items, top_k=top_k)
        result["model_source"] = "hybrid_multistage_weighted"

        result["model_registry"] = {
            "approved": self._registry_approved,
            "version": (self._registry or {}).get("version"),
        }
        result["offline_features"] = {
            "als_lookup_loaded": bool(self._offline_als_lookup),
            "als_hits": als_hits,
            "candidate_count": len(retrieval_items),
        }
        return result
