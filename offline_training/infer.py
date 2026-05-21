from typing import Dict, List
import numpy as np
import pandas as pd
from offline_training.features import FEATURE_COLS, build_feature_row
from offline_training.retrieval import extract_scores, normalize_scores

# Build candidates from ALS, BM25 and top popularity items
def build_candidates(als_scores: Dict[str, float], bm25_scores: Dict[str, float], top_pop_items: List[str]) -> List[str]:
    """
    Build candidates from ALS, BM25 and top popularity items
    Args:
        als_scores - Dict[str, float]: ALS scores
        bm25_scores - Dict[str, float]: BM25 scores
        top_pop_items - List[str]: Top popularity items
    Returns:
        List[str]: Candidates
    """
    return list(set(als_scores.keys()) | set(bm25_scores.keys()) | set(top_pop_items))


def predict_for_users(
    *,
    users: List[str],
    topk: int,
    retrieval_k: int,
    als,
    bm25,
    csr_mat,
    user_to_idx: Dict[str, int],
    idx_to_item: Dict[int, str],
    item_to_idx: Dict[str, int],
    top_pop_items: List[str],
    ranker,
    user_hist: Dict[str, List[str]],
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
    now_ts,
    user_last_purchase: Dict[str, any],
    item_last_seen: Dict[str, any],
) -> Dict[str, List[str]]:
    final_preds: Dict[str, List[str]] = {}

    for u in users:
        if u not in user_to_idx:
            continue

        uidx = user_to_idx[u]
        hist = user_hist.get(u, [])
        if not hist:
            continue

        last_item = hist[-1]
        last_cat = item_to_cat.get(last_item)
        last_actor = item_to_actor.get(last_item)

        raw_als = als.recommend(uidx, csr_mat[uidx], N=retrieval_k, filter_already_liked_items=False)
        raw_bm25 = bm25.recommend(uidx, csr_mat[uidx], N=retrieval_k, filter_already_liked_items=False)

        als_scores = normalize_scores(extract_scores(raw_als, idx_to_item))
        bm25_scores = normalize_scores(extract_scores(raw_bm25, idx_to_item))

        candidates = build_candidates(als_scores, bm25_scores, top_pop_items)
        hist_indices = [item_to_idx[x] for x in hist if x in item_to_idx]

        feats = [
            build_feature_row(
                user_id=u,
                item_id=iid,
                als=als,
                item_to_idx=item_to_idx,
                hist_indices=hist_indices,
                now_ts=now_ts,
                user_last_purchase=user_last_purchase,
                item_last_seen=item_last_seen,
                item_to_cat=item_to_cat,
                item_to_actor=item_to_actor,
                item_to_price=item_to_price,
                item_to_special=item_to_special,
                item_popularity=item_popularity,
                trending_items=trending_items,
                user_cat_affinity=user_cat_affinity,
                user_actor_affinity=user_actor_affinity,
                item_reorder_rate=item_reorder_rate,
                item_to_stock_ratio=item_to_stock_ratio,
                user_age=user_age,
                user_income=user_income,
                als_scores=als_scores,
                bm25_scores=bm25_scores,
                last_cat=last_cat,
                last_actor=last_actor,
            )
            for iid in candidates
        ]

        if not feats:
            continue

        feat_df = pd.DataFrame(feats, columns=FEATURE_COLS, dtype=np.float32)
        ranker_scores = ranker.predict(feat_df)

        final_scores = [
            0.7 * ranker_scores[i] + 0.2 * als_scores.get(iid, 0.0) + 0.1 * bm25_scores.get(iid, 0.0)
            for i, iid in enumerate(candidates)
        ]

        order = np.argsort(final_scores)[::-1]
        final_preds[u] = [candidates[i] for i in order[:topk]]

    return final_preds