from typing import Dict, List, Tuple
import numpy as np

# Feature columns
FEATURE_COLS = [
    "als_score", "bm25_score", "retrieval_overlap", "popularity", "trending",
    "cat_affinity", "actor_affinity", "max_hist_sim", "mean_hist_sim", "price",
    "price_dev", "reorder_rate", "stock_ratio", "user_age", "user_income",
    "is_special", "days_since_item_seen", "days_since_user_purchase",
    "same_cat_as_last", "same_actor_as_last",
]


# Helper function to get similarity features
def _sim_features(als, item_idx: int | None, hist_indices: List[int]) -> Tuple[float, float]:
    """
    Get similarity features
    Args:
        als - ALS model
        item_idx - int: Item index
        hist_indices - List[int]: History indices
    Returns:
        tuple[float, float]: Max similarity and mean similarity
    """
    max_sim, mean_sim = 0.0, 0.0
    if item_idx is not None and hist_indices:
        sims = [float(np.dot(als.item_factors[item_idx], als.item_factors[hidx])) for hidx in hist_indices]
        if sims:
            max_sim, mean_sim = float(np.max(sims)), float(np.mean(sims))
    return max_sim, mean_sim

# Build feature row
def build_feature_row(
    *,
    user_id: str,
    item_id: str,
    als,
    item_to_idx: Dict[str, int],
    hist_indices: List[int],
    now_ts,
    user_last_purchase: Dict[str, any],
    item_last_seen: Dict[str, any],
    item_to_cat: Dict[str, str],
    item_to_actor: Dict[str, str],
    item_to_price: Dict[str, float],
    item_to_special: Dict[str, int],
    item_popularity: Dict[str, float],
    trending_items: Dict[str, float],
    user_cat_affinity: Dict[tuple, int],
    user_actor_affinity: Dict[tuple, int],
    item_reorder_rate: Dict[str, float],
    item_to_stock_ratio: Dict[str, float],
    user_age: Dict[str, float],
    user_income: Dict[str, float],
    als_scores: Dict[str, float],
    bm25_scores: Dict[str, float],
    last_cat,
    last_actor,
) -> List[float]:
    """
    Build feature row
    Args:
        user_id - str: User ID
        item_id - str: Item ID
        als - ALS model
        item_to_idx - Dict[str, int]: Item to index mapping
        hist_indices - List[int]: History indices
        now_ts - datetime: Current timestamp
        user_last_purchase - Dict[str, any]: User last purchase
        item_last_seen - Dict[str, any]: Item last seen
        item_to_cat - Dict[str, str]: Item to category mapping
        item_to_actor - Dict[str, str]: Item to actor mapping
        item_to_price - Dict[str, float]: Item to price mapping
        item_to_special - Dict[str, int]: Item to special mapping
        item_popularity - Dict[str, float]: Item popularity
        trending_items - Dict[str, float]: Trending items
        user_cat_affinity - Dict[tuple, int]: User category affinity
        user_actor_affinity - Dict[tuple, int]: User actor affinity
        item_reorder_rate - Dict[str, float]: Item reorder rate
        item_to_stock_ratio - Dict[str, float]: Item to stock ratio
        user_age - Dict[str, float]: User age
        user_income - Dict[str, float]: User income
        als_scores - Dict[str, float]: ALS scores
        bm25_scores - Dict[str, float]: BM25 scores
        last_cat - str: Last category
        last_actor - str: Last actor
    Returns:
        List[float]: Feature row
    """
    cat = item_to_cat.get(item_id)
    actor = item_to_actor.get(item_id)
    price = float(item_to_price.get(item_id, 0.0) or 0.0)
    item_idx = item_to_idx.get(item_id)

    max_sim, mean_sim = _sim_features(als, item_idx, hist_indices)

    last_seen = item_last_seen.get(item_id)
    days_since_item_seen = (now_ts - last_seen).days if last_seen is not None else 999
    last_user_purchase = user_last_purchase.get(user_id)
    days_since_user_purchase = (now_ts - last_user_purchase).days if last_user_purchase is not None else 999

    return [
        # ALS score
        als_scores.get(item_id, 0.0),
        # BM25 score
        bm25_scores.get(item_id, 0.0),
        int(item_id in als_scores and item_id in bm25_scores),
        # Item popularity
        np.log1p(item_popularity.get(item_id, 0.0)),
        # Trending items
        np.log1p(trending_items.get(item_id, 0.0)),
        # User category affinity
        np.log1p(user_cat_affinity.get((user_id, cat), 0)),
        # User actor affinity
        np.log1p(user_actor_affinity.get((user_id, actor), 0)),
        # Max similarity
        max_sim,
        # Mean similarity
        mean_sim,
        # Price
        np.log1p(price),
        # Price deviation
        np.log1p(abs(price)),
        # Item reorder rate
        item_reorder_rate.get(item_id, 1.0),
        # Item to stock ratio
        np.log1p(item_to_stock_ratio.get(item_id, 0.0)),
        # User age
        user_age.get(user_id, -1),
        # User income
        np.log1p(max(user_income.get(user_id, 0), 0)),
        # Item to special
        item_to_special.get(item_id, 0),
        # Days since item seen
        days_since_item_seen,
        # Days since user purchase
        days_since_user_purchase,
        # Same category as last
        int(cat == last_cat),
        # Same actor as last
        int(actor == last_actor),
    ]