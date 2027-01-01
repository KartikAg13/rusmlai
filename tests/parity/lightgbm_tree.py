"""Prints one LightGBM tree of a parity case in preorder: feature, threshold, rows, gain."""
import sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
warnings.filterwarnings("ignore")
from importlib.machinery import SourceFileLoader
P = SourceFileLoader("p", __file__.replace("lightgbm_tree.py", "lightgbm_parity.py"))
def table(n=400):
    i = np.arange(n)
    a = (i * 37 % 101).astype(float); b = (i * 53 % 17).astype(float); c = (i * 11 % 7).astype(float)
    score = a + 3 * b - 5 * c + (i * 29 % 13)
    return pd.DataFrame({"a": a, "b": b, "c": c, "class": (score // 40).astype(int) % 3, "y": score / 4})
t = table(); x = t[["a", "b", "c"]]
t["pos"] = t["y"] - t["y"].min() + 1.0; t["hit"] = (t["class"] == 1).astype(int)
kw = eval(f"dict({sys.argv[1]})"); target = sys.argv[2]; tree = int(sys.argv[3])
Model = lgb.LGBMClassifier if target in ("hit", "class") else lgb.LGBMRegressor
m = Model(n_estimators=5, verbose=-1, **kw).fit(x, t[target])
info = m.booster_.dump_model()["tree_info"]
print("leaves per tree", [i["num_leaves"] for i in info])
def walk(n, d=0):
    if "leaf_index" in n:
        print("  " * d + f"leaf rows {n['leaf_count']} value {n['leaf_value']:.6f}"); return
    print("  " * d + f"f{n['split_feature']} <= {n['threshold']} rows {n['internal_count']} gain {n['split_gain']:.6f}")
    walk(n["left_child"], d + 1); walk(n["right_child"], d + 1)
walk(info[tree]["tree_structure"])
