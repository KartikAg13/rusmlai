# scikit-learn's side of the TargetEncoder tests (src/preprocess/target_encoder.rs).
import numpy as np, pandas as pd
from sklearn.preprocessing import TargetEncoder
n = 300
i = np.arange(n)
city = np.array(["c%d" % (k * 7 % 9) for k in i], dtype=object)
city[i % 31 == 0] = None  # missing values are a category
tier = np.array(["t%d" % (k * 5 % 4) for k in i])
y_cont = (i * 13 % 17) + 0.5 * (i * 7 % 9) + 0.25
y_bin = np.where((i * 11 % 7) + (i * 7 % 9) > 7, "yes", "no")
y_multi = np.array(["a", "b", "c"])[(i * 13 % 17 + i * 7 % 9) % 3]
X = pd.DataFrame({"city": city, "tier": tier})
def show(name, enc, out):
    print(name, enc.target_type_, [e.tolist()[:4] for e in enc.encodings_][:2])
    print("  out", out[:3].tolist(), "sum", repr(out.sum(axis=0).tolist()))
for name, y in [("cont", y_cont), ("bin", y_bin), ("multi", y_multi)]:
    enc = TargetEncoder(random_state=42)
    out = enc.fit_transform(X, y)
    show(name, enc, out)
enc = TargetEncoder(smooth=3.0, random_state=7, cv=3)
out = enc.fit_transform(X, y_cont); show("cont-m3", enc, out)
print("transform", TargetEncoder(random_state=42).fit(X, y_bin).transform(pd.DataFrame({"city": ["c1", "zz", None], "tier": ["t0", "t1", "t9"]})).tolist())
