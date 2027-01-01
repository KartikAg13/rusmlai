# scikit-learn's side of the binning tests (src/preprocess/binning.rs).
import numpy as np, pandas as pd
from sklearn.preprocessing import KBinsDiscretizer, QuantileTransformer
n = 3000
i = np.arange(n)
a = ((i * 37) % 1009) / 7.0 + ((i * 11) % 13) ** 2  # skewed, ties
b = np.round(((i * 53) % 211) / 10.0, 1)             # many ties
X = pd.DataFrame({"a": a, "b": b})
for strat in ["quantile", "uniform", "kmeans"]:
    k = KBinsDiscretizer(n_bins=6, strategy=strat, encode="ordinal", subsample=500, random_state=42).fit(X)
    print(strat, [e.tolist() for e in k.bin_edges_])
    print("  sum", k.transform(X).sum(axis=0).tolist())
k = KBinsDiscretizer(n_bins=6, quantile_method="linear", encode="ordinal", subsample=None).fit(X)
print("linear-full", [e.tolist() for e in k.bin_edges_])
for dist in ["uniform", "normal"]:
    q = QuantileTransformer(n_quantiles=100, subsample=700, random_state=42, output_distribution=dist).fit(X)
    out = q.transform(X)
    print(dist, "q", q.quantiles_[[0, 1, 50, 99]].tolist())
    print("  out", out[:3].tolist(), "sum", out.sum(axis=0).tolist())
    new = pd.DataFrame({"a": [-5.0, 0.0, 77.7, 1e9], "b": [0.0, 10.5, 21.0, 21.1]})
    print("  new", q.transform(new).tolist())
