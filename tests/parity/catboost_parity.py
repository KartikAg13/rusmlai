"""The CatBoost values that the tests of src/models/catboost.rs reproduce.

python3 tests/parity/catboost_parity.py
`table()` is the 400-row table of the other boosters' parity scripts. No noise and no
bootstrap (`random_strength=0`, `bootstrap_type="No"`): the trees are CatBoost's, split for split.
"""
import numpy as np, pandas as pd, catboost as cb


def table(n=400):
    i = np.arange(n)
    a = (i * 37 % 101).astype(float); b = (i * 53 % 17).astype(float); c = (i * 11 % 7).astype(float)
    score = a + 3 * b - 5 * c + (i * 29 % 13)
    return pd.DataFrame({"a": a, "b": b, "c": c, "class": (score // 40).astype(int) % 3, "y": score / 4})


t = table()
t["pos"] = t["y"] - t["y"].min() + 1.0
t["hit"] = (t["class"] == 1).astype(int)
t["side"] = np.where(np.arange(400) % 3 == 0, "left", "right")
exact = dict(random_strength=0, bootstrap_type="No", verbose=0, allow_writing_files=False, iterations=20)
R = lambda **kw: cb.CatBoostRegressor(**{**exact, **kw})
C = lambda **kw: cb.CatBoostClassifier(**{**exact, **kw})
nan = t.copy(); nan.loc[::7, "a"] = np.nan
cases = [
    ("rmse", R(learning_rate=0.3), t, "y", ["a", "b", "c"]),
    ("shallow", R(learning_rate=0.5, depth=3, l2_leaf_reg=1.0), t, "y", ["a", "b", "c"]),
    ("l2 score", R(learning_rate=0.3, score_function="L2"), t, "y", ["a", "b", "c"]),
    ("auto rate", R(), t, "y", ["a", "b", "c"]),
    ("nan min", R(learning_rate=0.3), nan, "y", ["a", "b", "c"]),
    ("nan max", R(learning_rate=0.3, nan_mode="Max"), nan, "y", ["a", "b", "c"]),
    ("one hot", R(learning_rate=0.3), t, "y", ["a", "b", "side"]),
    ("logloss", C(learning_rate=0.3), t, "hit", ["a", "b", "c"]),
    ("logloss auto", C(), t, "hit", ["a", "b", "c"]),
    ("from average", C(learning_rate=0.3, boost_from_average=True), t, "hit", ["a", "b", "c"]),
    ("scale_pos_weight", C(learning_rate=0.3, scale_pos_weight=3.0), t, "hit", ["a", "b", "c"]),
    ("multiclass", C(learning_rate=0.3), t, "class", ["a", "b", "c"]),
    # monotone constraints (2026-12-22): a falls, b rises, though y rises in a
    ("monotone", R(learning_rate=0.3, monotone_constraints=[-1, 1, 0]), t, "y", ["a", "b", "c"]),
    ("monotone l2 score", R(learning_rate=0.3, depth=4, score_function="L2", monotone_constraints=[-1, 1, 0]), t, "y", ["a", "b", "c"]),
    ("monotone nan", R(learning_rate=0.3, monotone_constraints=[-1, 1, 0]), nan, "y", ["a", "b", "c"]),
    ("monotone one hot", R(learning_rate=0.3, monotone_constraints=[-1, 1, 0]), t, "y", ["a", "b", "side"]),
    ("monotone logloss", # 5 rounds of depth 4: past them, borders inside one pool tie to the last bit
     C(iterations=5, depth=4, learning_rate=0.3, monotone_constraints=[1, 0, -1]), t, "hit", ["a", "b", "c"]),
    ("monotone weighted", C(iterations=5, depth=4, learning_rate=0.3, scale_pos_weight=3.0, boost_from_average=True, monotone_constraints=[-1, 1, 0]), t, "hit", ["a", "b", "c"]),
]
for name, m, data, target, cols in cases:
    x = data[cols]
    cat = [c for c in cols if not pd.api.types.is_numeric_dtype(x[c])]
    m.fit(x, data[target], cat_features=cat)
    if isinstance(m, cb.CatBoostClassifier):
        out = m.predict_proba(x)[:, 1] if target == "hit" else m.predict_proba(x).ravel()
    else:
        out = m.predict(x)
    print(f'("{name}", (0, {float(np.mean(out))!r}, [{", ".join(repr(float(v)) for v in out[:4])}])), // lr {m.learning_rate_}')
