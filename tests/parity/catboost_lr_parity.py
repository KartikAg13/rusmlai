"""CatBoost's automatic learning rate: log-linear in the rows and the iterations; fit the constants."""
import numpy as np, catboost as cb
pts = {"RMSE": [], "Logloss": [], "MultiClass": []}
def lr(loss, n, it):
    i = np.arange(n); x = np.c_[i * 37 % 101, i % 7].astype(float); y = (i * 29 % 13).astype(float)
    kw = dict(iterations=it, depth=1, verbose=0, allow_writing_files=False)
    m = cb.CatBoostRegressor(**kw) if loss == "RMSE" else cb.CatBoostClassifier(loss_function=loss, **kw)
    target = y if loss == "RMSE" else ((y > 6).astype(int) if loss == "Logloss" else (y.astype(int) % 3))
    return m.fit(x, target).learning_rate_
grid = [(n, 2000) for n in [500, 2000, 10000, 50000, 200000]] + [(5000, it) for it in [300, 700, 1500, 3000, 6000]]
for loss in pts:
    for n, it in grid:
        pts[loss].append((n, it, lr(loss, n, it)))
    A = np.array([[np.log(n), np.log(it), 1] for n, it, _ in pts[loss]]); b = np.log([v for *_, v in pts[loss]])
    coef = np.linalg.lstsq(A, b, rcond=None)[0]
    print(loss, coef.tolist(), [v for *_, v in pts[loss]])
print("--- fixed slopes")
for loss, (a, b) in {"RMSE": (0.158, -0.813), "Logloss": (0.427, -0.917), "MultiClass": (0.051, -0.845)}.items():
    cs = [np.log(v) - a * np.log(n) - b * np.log(it) for n, it, v in pts[loss]]
    c = np.median(cs); print(loss, c, max(cs) - min(cs))
    for cc in [round(c, 3), round(c, 4), round(c, 5)]:
        ok = all(abs(np.float32(round(min(np.exp(a*np.log(n)+b*np.log(it)+cc), 0.5), 6)) - v) < 1e-9 for n, it, v in pts[loss])
        print("  ", cc, ok)
print("--- search")
for loss, (a, b) in {"RMSE": (0.158, -0.813), "Logloss": (0.427, -0.917), "MultiClass": (0.051, -0.845)}.items():
    good = [cc for cc in np.arange(-0.001, 0.001, 1e-6) + {"RMSE": 1.329, "Logloss": -1.1906, "MultiClass": 2.948}[loss]
            if all(abs(np.float32(round(min(np.exp(a*np.log(n)+b*np.log(it)+cc), 0.5), 6)) - v) < 1e-9 for n, it, v in pts[loss])]
    print(loss, (min(good), max(good)) if good else None)
