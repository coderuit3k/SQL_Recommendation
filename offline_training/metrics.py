from typing import Dict, List, Set, Tuple
import numpy as np

# Helper function to get relevant items for a user
def _relevant_items_for_user(user: str, gt: Dict[str, List[str]], hist: Dict[str, List[str]], filter_bought_items: bool = True) -> Set[str]:
    """
    Get relevant items for a user
    Args:
        user - str: User ID
        gt - Dict[str, List[str]]: Ground truth items
        hist - Dict[str, List[str]]: History items
        filter_bought_items - bool: Whether to filter bought items
    Returns:
        Set[str]: Relevant items
    """
    relevant_items = set(gt.get(user, []))
    if filter_bought_items:
        relevant_items -= set(hist.get(user, []))
    return relevant_items

# Precision@K
def precision_at_k(pred: Dict[str, List[str]], gt: Dict[str, List[str]], hist: Dict[str, List[str]], filter_bought_items: bool = True, k: int = 10) -> Tuple[float, List[str]]:
    """
    Compute Precision@K based on predicted, ground truth and history items
    Args:
        pred - Dict[str, List[str]]: Predicted items
        gt - Dict[str, List[str]]: Ground truth items
        hist - Dict[str, List[str]]: History items
        filter_bought_items - bool: Whether to filter bought items
        k - int: Top K relevant items
    Returns:
        Tuple[float, List[str]]: Precision@K and cold start users
    """
    precisions, cold_start_users = [], []
    for user in gt.keys():
        if (user not in hist) or (user not in pred):
            cold_start_users.append(user)
            continue
        relevant_items = _relevant_items_for_user(user, gt, hist, filter_bought_items)
        if not relevant_items:
            continue
        hits = len(set(pred[user][:k]) & relevant_items)
        precisions.append(hits / k)
    return (float(np.mean(precisions)) if precisions else 0.0), cold_start_users

# Recall@K
def recall_at_k(pred: Dict[str, List[str]], gt: Dict[str, List[str]], hist: Dict[str, List[str]], filter_bought_items: bool = True, k: int = 10) -> Tuple[float, List[str]]:
    """
    Compute Recall@K based on predicted, ground truth and history items
    Args:
        pred - Dict[str, List[str]]: Predicted items
        gt - Dict[str, List[str]]: Ground truth items
        hist - Dict[str, List[str]]: History items
        filter_bought_items - bool: Whether to filter bought items
        k - int: Top K relevant items
    Returns:
        Tuple[float, List[str]]: Recall@K and cold start users
    """
    recalls, cold_start_users = [], []
    for user in gt.keys():
        if (user not in hist) or (user not in pred):
            cold_start_users.append(user)
            continue
        relevant_items = _relevant_items_for_user(user, gt, hist, filter_bought_items)
        if not relevant_items:
            continue
        hits = len(set(pred[user][:k]) & relevant_items)
        recalls.append(hits / len(relevant_items))
    return (float(np.mean(recalls)) if recalls else 0.0), cold_start_users

# NDCG@K
def ndcg_at_k(pred: Dict[str, List[str]], gt: Dict[str, List[str]], hist: Dict[str, List[str]], filter_bought_items: bool = True, k: int = 10) -> Tuple[float, List[str]]:
    """
    Compute NDCG@K based on predicted, ground truth and history items
    Args:
        pred - Dict[str, List[str]]: Predicted items
        gt - Dict[str, List[str]]: Ground truth items
        hist - Dict[str, List[str]]: History items
        filter_bought_items - bool: Whether to filter bought items
        k - int: Top K relevant items
    Returns:
        Tuple[float, List[str]]: NDCG@K and cold start users
    """
    ndcgs, cold_start_users = [], []
    for user in gt.keys():
        if (user not in hist) or (user not in pred):
            cold_start_users.append(user)
            continue
        relevant_items = _relevant_items_for_user(user, gt, hist, filter_bought_items)
        if not relevant_items:
            continue
        ranked_items = pred[user][:k]
        dcg = 0.0
        for idx, item in enumerate(ranked_items):
            if item in relevant_items:
                dcg += 1.0 / np.log2(idx + 2)
        ideal_hits = min(len(relevant_items), k)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
        ndcgs.append((dcg / idcg) if idcg > 0 else 0.0)
    return (float(np.mean(ndcgs)) if ndcgs else 0.0), cold_start_users
