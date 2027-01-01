"""The values the tests of src/models/hill.rs reproduce: Chris Deotte's hill climbing (S6E3)
on numpy, in float64, the grid as start + j * step.

python3 tests/parity/hill_parity.py
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, root_mean_squared_error


def models(n=300):
    i = np.arange(n, dtype=float)
    y = ((np.sin(i * 0.37) + np.cos(i * 0.11)) > 0.3).astype(int)
    m = lambda a, b: np.clip(y * a + (np.sin(i * b) * 0.5 + 0.5) * (1 - a), 0, 1)
    return np.column_stack([m(0.3, 1.7), m(0.25, 2.3), m(0.2, 0.9), m(0.15, 3.1)]), y


def climb(x, y, score, tol=1e-5, start=-0.5, stop=0.5, step=0.01):
    grid = [min(start + j * step, stop) for j in range(int(np.floor((stop - start) / step + 1e-9)) + 1)]
    singles = [score(y, x[:, k]) for k in range(x.shape[1])]
    first = int(np.argmax(singles))
    blend, best = x[:, first].copy(), singles[first]
    history = [(first, 1.0, best)]
    while True:
        cands = [(score(y, blend * (1 - w) + x[:, k] * w), k, w) for k in range(x.shape[1]) for w in grid]
        s, k, w = max(cands, key=lambda c: c[0])  # first best
        if s - best < tol:
            break
        blend, best = blend * (1 - w) + x[:, k] * w, s
        history.append((k, w, s))
    return best, history


x, y = models()
auc = climb(x, y, roc_auc_score)
ranks = climb(np.column_stack([(rankdata(c) - 1) / (len(c) - 1) for c in x.T]), y, roc_auc_score)
rmse = climb(x, y, lambda y, p: -root_mean_squared_error(y, p))
for name, (s, h) in [("auc", auc), ("ranks", ranks), ("rmse", rmse)]:
    print(name, repr(s), [(f"m{k + 1}", round(w, 2), s) for k, w, s in h])
