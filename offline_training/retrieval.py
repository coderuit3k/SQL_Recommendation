from typing import Dict, Tuple
import numpy as np
from implicit.als import AlternatingLeastSquares
from implicit.nearest_neighbours import BM25Recommender

# Build retrievers
def build_retrievers(csr_mat, cfg):
    """
    Build retrievers
    Args:
        csr_mat - csr_matrix: CSR matrix of interactions
        cfg - OfflineConfig: Offline training configuration
    Returns:
        Tuple[AlternatingLeastSquares, BM25Recommender]: ALS and BM25 retrievers
    """
    als = AlternatingLeastSquares(
        factors=cfg.als_factors,
        regularization=cfg.als_regularization,
        alpha=cfg.als_alpha,
        iterations=cfg.als_iterations,
        random_state=cfg.random_state,
        use_gpu=False,
    )
    als.fit(csr_mat)

    bm25 = BM25Recommender(K=cfg.bm25_k)
    bm25.fit(csr_mat)
    return als, bm25


def normalize_scores(score_dict: Dict[str, float]) -> Dict[str, float]:
    """
    Normalize scores
    Args:
        score_dict - Dict[str, float]: Score dictionary
    Returns:
        Dict[str, float]: Normalized score dictionary
    """
    if not score_dict:
        return {}
    vals = np.array(list(score_dict.values()))
    mn, mx = vals.min(), vals.max()
    if mx - mn < 1e-8:
        return {k: 0.0 for k in score_dict.keys()}
    return {k: (v - mn) / (mx - mn + 1e-8) for k, v in score_dict.items()}


def extract_scores(raw: Tuple[np.ndarray, np.ndarray], idx_to_item: Dict[int, str]) -> Dict[str, float]:
    """
    Extract scores
    Args:
        raw - Tuple[np.ndarray, np.ndarray]: Raw scores
        idx_to_item - Dict[int, str]: Item to index mapping
    Returns:
        Dict[str, float]: Score dictionary
    """
    ids, scores = raw
    return {idx_to_item[int(iid)]: float(s) for iid, s in zip(ids, scores) if int(iid) in idx_to_item}
