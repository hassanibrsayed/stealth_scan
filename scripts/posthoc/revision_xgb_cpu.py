"""XGBoost on CPU. Defaults are the library's (100 rounds, depth 6, learning rate 0.3). With max_leaves (tuning grid,
the counterpart of LightGBM's num_leaves) trees grow leaf-wise without a depth limit.
The Booster is updated directly: the installed build fails with a CUDA driver error inside the evaluation step of train()."""
import xgboost


def xgb_fit_proba(Xtr, idx, sample_weight, Xte, seed, ncls, n_estimators=100, max_depth=6, learning_rate=0.3, max_leaves=None):
    params = dict(objective="multi:softprob", num_class=ncls, max_depth=max_depth, eta=learning_rate,
                  tree_method="hist", device="cpu", seed=seed, nthread=4)
    if max_leaves:
        params.update(grow_policy="lossguide", max_leaves=max_leaves, max_depth=0)
    d = xgboost.DMatrix(Xtr, label=idx, weight=sample_weight, nthread=4)
    bst = xgboost.Booster(params, [d])
    for i in range(n_estimators):
        bst.update(d, i)
    return bst.predict(xgboost.DMatrix(Xte, nthread=4)).reshape(len(Xte), ncls)
