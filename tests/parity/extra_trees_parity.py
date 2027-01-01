# scikit-learn's seed range for ExtraTrees on a fixed split of table(2000) (tests of forest.rs).
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
def table(n):
    i = np.arange(n)
    a = (i * 37 % 101).astype(float); b = (i * 53 % 17).astype(float); c = (i * 11 % 7).astype(float)
    score = a + 3 * b - 5 * c + (i * 29 % 13)
    return pd.DataFrame({"a": a, "b": b, "c": c, "class": (score // 40).astype(int) % 3, "y": score / 4})
t = table(2000); x = t[["a", "b", "c"]]
tr, te = slice(0, 1500), slice(1500, 2000)
for name, make, y in [("clf", ExtraTreesClassifier, "class"), ("reg", ExtraTreesRegressor, "y")]:
    for depth in [None, 6]:
        scores, nodes = [], []
        for seed in range(20):
            m = make(n_estimators=50, max_depth=depth, random_state=seed).fit(x[tr], t[y][tr])
            scores.append(m.score(x[te], t[y][te])); nodes.append(np.mean([e.tree_.node_count for e in m.estimators_]))
        print(name, depth, "score", round(min(scores), 4), round(max(scores), 4), "nodes", round(min(nodes), 1), round(max(nodes), 1))
