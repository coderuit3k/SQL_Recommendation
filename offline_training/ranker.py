import lightgbm as lgb

# Train ranker
def train_ranker(X_df, y_arr, groups, random_state: int):
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        learning_rate=0.03,
        num_leaves=127,
        max_depth=10,
        min_child_samples=20,
        n_estimators=500,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        verbose=-1,
    )
    ranker.fit(X_df, y_arr, group=groups)
    return ranker
