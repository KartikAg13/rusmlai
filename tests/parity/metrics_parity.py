# scikit-learn's values for the tests of the new metrics in src/metrics.rs (same formulas there).
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score
n = 200
y = [int(i * 7 % 3 == 0) for i in range(n)]
s = [(i * 37 % 11) / 10 + 0.3 * y[i] for i in range(n)]  # ties on purpose
print("auc", repr(roc_auc_score(y, s)))
fpr, tpr, thr = roc_curve(y, s)
print("fpr", repr(fpr.tolist())); print("tpr", repr(tpr.tolist())); print("thr", repr(thr.tolist()))
t = [i * 5 % 3 for i in range(n)]; p = [i * 11 % 4 for i in range(n)]
print("bal", repr(balanced_accuracy_score(t, p)))
