"""The rankers that the tests of src/models/rank.rs reproduce: XGBRanker, LGBMRanker and
scikit-learn's ndcg_score on fixed rows. Run: python3 tests/parity/ranking_parity.py"""
import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import ndcg_score

warnings.simplefilter("ignore")


def table(n=240):
    i = np.arange(n)
    a, b, c = i * 7 % 11, i * 5 % 13, i * 3 % 17
    # Queries of 1 to 13 rows; one of equal labels, one of zeros.
    query = np.repeat(np.arange(n), 1 + np.arange(n) * 5 % 13)[:n]
    y = (a + b + i * i % 7) // 6
    y = np.where(query == 3, 2, np.where(query == 5, 0, y))
    x = pd.DataFrame({"a": a.astype(float), "b": b.astype(float), "c": c.astype(float)})
    return x, y, query


def ndcg(y, s, q, k=None):
    return np.mean([ndcg_score([y[q == v]], [s[q == v]], k=k) for v in np.unique(q) if (q == v).sum() > 1])


def show(name, s, *more):
    print(f"{name}: {np.array2string(np.asarray(s[:6], float), precision=9, separator=', ')} sum|s| {np.abs(s).sum():.9f}", *more)


if __name__ == "__main__":
    x, y, q = table()
    print("rows", len(y), "queries", len(np.unique(q)), "labels", np.bincount(y))
    group = np.bincount(q)
    for name, kw in {
        "ndcg 1 round": dict(n_estimators=1),
        "ndcg": dict(n_estimators=20),
        "pairwise": dict(n_estimators=20, objective="rank:pairwise"),
        "top 3": dict(n_estimators=10, lambdarank_num_pair_per_sample=3),
        "linear gain": dict(n_estimators=10, ndcg_exp_gain=False),
        "no norms": dict(n_estimators=10, lambdarank_normalization=False, lambdarank_score_normalization=False),
        "map": dict(n_estimators=10, objective="rank:map"),
    }.items():
        label = (y > 2).astype(int) if name == "map" else y
        kw = {"max_depth": 3, "min_child_weight": 0.1, "random_state": 0} | kw
        m = xgb.XGBRanker(**kw).fit(x, label, qid=q)
        s = m.predict(x)
        show("xgb " + name, s, f"ndcg {ndcg(label, s, q):.12f}", f"base {m.get_booster().save_config()[:0]}")
    for name, kw in {
        "1 round": dict(n_estimators=1),
        "20": dict(n_estimators=20),
        "level 3": dict(n_estimators=10, lambdarank_truncation_level=3),
        "no norm": dict(n_estimators=10, lambdarank_norm=False),
        "sigmoid 2": dict(n_estimators=10, sigmoid=2.0),
    }.items():
        m = lgb.LGBMRanker(num_leaves=6, verbose=-1, **kw).fit(x, y, group=group[group > 0])
        s = m.predict(x)
        show("lgb " + name, s, f"ndcg {ndcg(y, s, q):.12f}")
    s = (x["a"] // 3).to_numpy()
    print("ndcg_score with ties", repr(ndcg(y, s, q)), "k=3", repr(ndcg(y, s, q, 3)))
    # Early stopping on an eval set of whole queries.
    held = q >= q.max() - 5
    m = xgb.XGBRanker(max_depth=3, n_estimators=60, early_stopping_rounds=5, min_child_weight=0.1)
    m.fit(x[~held], y[~held], qid=q[~held], eval_set=[(x[held], y[held])], eval_qid=[q[held]], verbose=False)
    print("xgb eval", m.best_iteration, m.evals_result()["validation_0"])
    m = lgb.LGBMRanker(num_leaves=6, verbose=-1, n_estimators=60)
    g = lambda q: np.unique(q, return_counts=True)[1]
    m.fit(x[~held], y[~held], group=g(q[~held]), eval_set=[(x[held], y[held])], eval_group=[g(q[held])], eval_at=[5], callbacks=[lgb.early_stopping(5, verbose=False)])
    print("lgb eval", m.best_iteration_, list(m.evals_result_["valid_0"]["ndcg@5"]))
