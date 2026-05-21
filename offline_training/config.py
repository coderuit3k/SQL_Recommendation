from dataclasses import dataclass

# Offline training configuration
@dataclass(frozen=True)
class OfflineConfig:
    """
    Offline training configuration
    Args:
        retrieval_k - int: Top K items to retrieve
        max_train_users - int: Maximum number of users to train on
        min_user_interactions - int: Minimum number of interactions per user
        random_state - int: Random state for reproducibility
        als_factors - int: Number of factors for ALS
        als_regularization - float: Regularization for ALS
        als_alpha - float: Alpha for ALS
        als_iterations - int: Number of iterations for ALS
        bm25_k - int: Top K items for BM25
    """
    topk: int = 10
    retrieval_k: int = 1000
    max_train_users: int = 40000
    min_user_interactions: int = 5
    random_state: int = 42
    als_factors: int = 256
    als_regularization: float = 0.01
    als_alpha: float = 40.0
    als_iterations: int = 50
    bm25_k: int = 200
