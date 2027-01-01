"""scikit-learn's side of `curves_with_ties_and_quantile_bins_are_scikit_learns` (src/metrics.rs)."""
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

y = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1]
s = [0.9, 0.9, 0.7, 0.5, 0.5, 0.5, 0.3, 0.2, 0.2, 0.05]
p, r, t = precision_recall_curve(y, s)
print("precision", p.tolist())
print("recall", r.tolist())
print("thresholds", t.tolist())
print("average precision", repr(average_precision_score(y, s)))
for strategy in ["quantile", "uniform"]:
    pt, pp = calibration_curve(y, s, n_bins=4, strategy=strategy)
    print(strategy, pt.tolist(), pp.tolist())
print("confusion all", confusion_matrix([3, 1, 2, 2, 3], [1, 1, 2, 3, 10], normalize="all").tolist())
