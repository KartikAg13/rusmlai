"""scikit-learn's PCA for the tests of src/preprocess/pca.rs."""
import numpy as np, pandas as pd, warnings
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
np.set_printoptions(precision=17, suppress=False, linewidth=10000)
def table(n):
    i = np.arange(n)
    return pd.DataFrame({"a": i * 7 % 11 + 0.5 * (i * 3 % 7), "b": (i * i % 13).astype(float), "c": 2.0 * (i * 7 % 11) - (i * 5 % 17) * 0.25, "d": 0.1 * (i * i % 5) + i * 0.01})
def show(name, p, X):
    Z = p.fit_transform(X)
    print(f"--- {name} n={len(X)} {p._fit_svd_solver} k={p.n_components_} noise={float(p.noise_variance_)!r}")
    print("components", p.components_.tolist())
    print("variance", p.explained_variance_.tolist())
    print("ratio", p.explained_variance_ratio_.tolist())
    print("singular", p.singular_values_.tolist())
    print("mean", p.mean_.tolist())
    T = p.transform(X)[:8]
    print("rows 0 and last", T[0].tolist(), T[-1].tolist())
for n in (200, 25):
    X = table(n)
    show("all", PCA(svd_solver="auto"), X)
    show("two whiten", PCA(2, whiten=True, svd_solver="full" if n < 40 else "auto"), X)
    for k in (0.5, 0.95, 0.999, "mle"):
        p = PCA(k).fit(X)
        print(n, k, p.n_components_, float(p.noise_variance_))
# wide: 4 rows, 6 columns
i = np.arange(4)
W = pd.DataFrame({f"w{j}": ((i * (j + 2) + j * j) % 7).astype(float) for j in range(6)})
show("wide", PCA(3, svd_solver="full"), W)
X = table(200)
y = X["a"] * 2 - X["c"] + (np.arange(200) % 3)
m = make_pipeline(ColumnTransformer([("num", make_pipeline(StandardScaler(), PCA(2)), list(X.columns))]), LinearRegression()).fit(X, y)
print("pipeline", m[-1].coef_.tolist(), m.score(X, y), m[0].get_feature_names_out().tolist())
print("doc")
D = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.1, 3.9, 6.2, 7.8, 10.1], "z": [1.0, 0.0, 1.0, 0.0, 1.0]})
show("doc", PCA(2), D)
print(PCA(0.95).fit(D).n_components_)
# svd_solver="auto" on the shapes that take the random solver
def big(n, p):
    i, j = np.arange(n)[:, None], np.arange(p)[None, :]
    return pd.DataFrame(((i * (3 * j + 7)) % 23 + 0.5 * ((i * j) % 11) + (i * i * (j + 1)) % 5).astype(float), columns=[f"x{k}" for k in range(p)])
print("normals", np.random.RandomState(42).normal(size=5).tolist())
for n, p, k, more in ((600, 70, 3, {}), (80, 600, 12, {}), (600, 70, 5, dict(n_oversamples=2, iterated_power=1, random_state=7))):
    X = big(n, p)
    m = PCA(k, **{"random_state": 42, **more}).fit(X)
    print("---", n, p, k, more, m._fit_svd_solver, "noise", float(m.noise_variance_), "exact", PCA(k, svd_solver="full").fit(X).explained_variance_[-1])
    print("variance", m.explained_variance_.tolist())
    print("ratio", m.explained_variance_ratio_.tolist())
    print("last component", m.components_[-1][:5].tolist())
    print("row 7", m.transform(X)[7][-2:].tolist())
for n, p, k in ((500, 60, 3), (501, 60, 3), (501, 60, 48), (501, 60, 47), (501, 60, 0.5), (501, 60, None), (600, 60, 3), (10, 501, 3)):
    print("rule", n, p, k, PCA(k).fit(big(n, p))._fit_svd_solver)
