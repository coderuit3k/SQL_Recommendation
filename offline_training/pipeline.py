import gc
import os
import warnings
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, List
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from offline_training.config import OfflineConfig
from offline_training.data_loader import load_source_tables, temporal_split_by_user
from offline_training.features import FEATURE_COLS, build_feature_row
from offline_training.infer import predict_for_users
from offline_training.metrics import ndcg_at_k, precision_at_k, recall_at_k
from offline_training.ranker import train_ranker
from offline_training.registry import write_registry_manifest
from offline_training.retrieval import build_retrievers, extract_scores, normalize_scores
from supabase_service.client import SupabaseClientFactory
from supabase_service.repository import SupabaseRepository

os.environ["OPENBLAS_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")


def run(db_path: str = "db2/ds2.db") -> None:
    cfg = OfflineConfig()
    np.random.seed(cfg.random_state)

    print("Loading data...")
    interactions, products, customers, inventory = load_source_tables(db_path)
    train, test = temporal_split_by_user(interactions, cfg.min_user_interactions)

    print(f"Train samples: {len(train)}")
    print(f"Test samples: {len(test)}")

    users = train["user_id"].unique().tolist()
    items = train["item_id"].unique().tolist()

    user_to_idx = {u: i for i, u in enumerate(users)}
    item_to_idx = {it: i for i, it in enumerate(items)}
    idx_to_item = {i: it for it, i in item_to_idx.items()}

    grouped = train.groupby(["user_id", "item_id"])["qty"].sum().reset_index()
    rows = grouped["user_id"].map(user_to_idx).values
    cols = grouped["item_id"].map(item_to_idx).values
    data = 1 + cfg.als_alpha * np.log1p(grouped["qty"].values)

    csr_mat = csr_matrix((data, (rows, cols)), shape=(len(users), len(items))).tocsr()

    print("Training retrievers (ALS + BM25)...")
    als, bm25 = build_retrievers(csr_mat, cfg)

    user_hist = train.groupby("user_id")["item_id"].apply(list).to_dict()
    test_gt = test.groupby("user_id")["item_id"].apply(list).to_dict()

    item_popularity = train.groupby("item_id")["qty"].sum().to_dict()
    trending_start = train["ts"].max() - pd.Timedelta(days=7)
    trending_items = train[train["ts"] >= trending_start].groupby("item_id")["qty"].sum().to_dict()
    item_last_seen = train.groupby("item_id")["ts"].max().to_dict()
    user_last_purchase = train.groupby("user_id")["ts"].max().to_dict()

    item_to_cat = products.set_index("item_id")["category_id"].to_dict()
    item_to_actor = products.set_index("item_id")["actor"].to_dict()
    item_to_price = products.set_index("item_id")["price"].to_dict()
    item_to_special = products.set_index("item_id")["special"].to_dict()

    user_age = customers.set_index("user_id")["age"].to_dict()
    user_income = customers.set_index("user_id")["income"].to_dict()

    inventory["stock_ratio"] = inventory["quan_in_stock"] / (inventory["sales"] + 1)
    item_to_stock_ratio = inventory.set_index("item_id")["stock_ratio"].to_dict()

    unique_buyers = train.groupby("item_id")["user_id"].nunique()
    total_qty = train.groupby("item_id")["qty"].sum()
    item_reorder_rate = (total_qty / unique_buyers).to_dict()

    train_ext = train.copy()
    train_ext["category_id"] = train_ext["item_id"].map(item_to_cat)
    train_ext["actor"] = train_ext["item_id"].map(item_to_actor)
    user_cat_affinity = train_ext.groupby(["user_id", "category_id"]).size().to_dict()
    user_actor_affinity = train_ext.groupby(["user_id", "actor"]).size().to_dict()
    del train_ext
    gc.collect()

    top_pop_items = sorted(item_popularity.keys(), key=lambda x: item_popularity[x], reverse=True)[:300]

    print("Building LTR dataset...")
    X_rows: List[List[float]] = []
    y_labels: List[int] = []
    groups: List[int] = []

    train_users = [u for u in users if u in test_gt][: cfg.max_train_users]
    now_ts = train["ts"].max()

    for u in train_users:
        uidx = user_to_idx[u]
        gt = set(test_gt.get(u, []))
        hist = user_hist.get(u, [])
        if not hist:
            continue

        last_item = hist[-1]
        last_cat = item_to_cat.get(last_item)
        last_actor = item_to_actor.get(last_item)

        raw_als = als.recommend(uidx, csr_mat[uidx], N=cfg.retrieval_k, filter_already_liked_items=False)
        raw_bm25 = bm25.recommend(uidx, csr_mat[uidx], N=cfg.retrieval_k, filter_already_liked_items=False)

        als_scores = normalize_scores(extract_scores(raw_als, idx_to_item))
        bm25_scores = normalize_scores(extract_scores(raw_bm25, idx_to_item))

        hard_negatives = sorted(als_scores.keys(), key=lambda x: als_scores[x], reverse=True)[:300]
        candidates = list(set(als_scores.keys()) | set(bm25_scores.keys()) | set(top_pop_items) | set(hard_negatives) | gt)

        hist_indices = [item_to_idx[x] for x in hist if x in item_to_idx]

        features: List[List[float]] = []
        labels: List[int] = []

        for iid in candidates:
            row = build_feature_row(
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
            features.append(row)
            labels.append(int(iid in gt))

        if sum(labels) == 0:
            continue

        X_rows.extend(features)
        y_labels.extend(labels)
        groups.append(len(labels))

    if not X_rows or not groups:
        raise ValueError("LTR dataset is empty. Check data quality or relax filters.")

    X_df = pd.DataFrame(X_rows, columns=FEATURE_COLS, dtype=np.float32)
    y_arr = np.array(y_labels)

    print("Training ranker...")
    ranker = train_ranker(X_df, y_arr, groups, cfg.random_state)

    print("Top features")
    for f, s in sorted(zip(FEATURE_COLS, ranker.feature_importances_), key=lambda x: x[1], reverse=True)[:15]:
        print(f"{f}: {s}")

    print("Running inference...")
    final_preds = predict_for_users(
        users=list(test_gt.keys()),
        topk=cfg.topk,
        retrieval_k=cfg.retrieval_k,
        als=als,
        bm25=bm25,
        csr_mat=csr_mat,
        user_to_idx=user_to_idx,
        idx_to_item=idx_to_item,
        item_to_idx=item_to_idx,
        top_pop_items=top_pop_items,
        ranker=ranker,
        user_hist=user_hist,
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
        now_ts=now_ts,
        user_last_purchase=user_last_purchase,
        item_last_seen=item_last_seen,
    )

    p10, _ = precision_at_k(final_preds, test_gt, user_hist, filter_bought_items=True, k=cfg.topk)
    r10, _ = recall_at_k(final_preds, test_gt, user_hist, filter_bought_items=True, k=cfg.topk)
    n10, _ = ndcg_at_k(final_preds, test_gt, user_hist, filter_bought_items=True, k=cfg.topk)

    print("Final results")
    print(f"Precision@{cfg.topk}: {p10:.6f}")
    print(f"Recall@{cfg.topk}   : {r10:.6f}")
    print(f"NDCG@{cfg.topk}     : {n10:.6f}")

    # Persist artifacts + registry manifest for online loading
    version = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    model_dir = Path("offline_training") / "artifacts" / "models" / version
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "lgbm_ranker.joblib"
    mappings_path = model_dir / "mappings.joblib"
    als_lookup_path = model_dir / "als_item_scores.joblib"

    joblib.dump(ranker, model_path)
    joblib.dump(
        {
            "user_to_idx": user_to_idx,
            "item_to_idx": item_to_idx,
            "idx_to_item": idx_to_item,
            "feature_cols": FEATURE_COLS,
            "topk": cfg.topk,
        },
        mappings_path,
    )

    # Build ALS item-score lookup (global proxy from train interactions)
    als_item_scores = normalize_scores({k: float(v) for k, v in item_popularity.items()})
    joblib.dump(als_item_scores, als_lookup_path)

    metrics = {
        "precision_at_10": float(p10),
        "recall_at_10": float(r10),
        "ndcg_at_10": float(n10),
    }

    # Dynamic weights estimated from simple data statistics (offline-derived)
    avg_stock = float(np.mean(list(item_to_stock_ratio.values()))) if item_to_stock_ratio else 0.0
    avg_price = float(np.mean(list(item_to_price.values()))) if item_to_price else 0.0

    # Normalize and allocate a small business-weight budget dynamically
    business_budget = 0.15
    stock_signal = max(avg_stock, 1e-6)
    price_signal = max(avg_price, 1e-6)
    denom = stock_signal + price_signal

    w_stock_dyn = business_budget * (stock_signal / denom)
    w_price_dyn = business_budget * (price_signal / denom)

    dynamic_weights = {
        "w_cohere": 0.40,
        "w_als": 0.30,
        "w_offline": 0.15,
        "w_price": float(w_price_dyn),
        "w_stock": float(w_stock_dyn),
    }

    manifest_path = write_registry_manifest(
        output_dir="offline_training/artifacts/registry",
        metrics=metrics,
        feature_cols=FEATURE_COLS,
        model_path=str(model_path),
        mappings_path=str(mappings_path),
        als_lookup_path=str(als_lookup_path),
        dynamic_weights=dynamic_weights,
        notes="offline_training pipeline auto-release",
    )

    print(f"Registry manifest: {manifest_path}")

    # Persist offline training run log to Supabase
    try:
        repo = SupabaseRepository(SupabaseClientFactory.create())
        if repo.enabled:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest_payload = json.load(f)
            repo.save_evaluation_log(
                flow="offline_training",
                user_query="offline_training.run_pipeline",
                evaluation_payload=manifest_payload,
                source_path=manifest_path,
            )
            print("[offline_training] Supabase log saved")
        else:
            print("[offline_training] Supabase disabled, skip logging")
    except Exception as e:
        print(f"[offline_training] Supabase logging failed: {e}")


if __name__ == "__main__":
    run()
