"""statsmodels' OLS summary numbers from numpy and scipy (statsmodels is not installed here):
the formulas of statsmodels.regression.linear_model.RegressionResults and its summary, which
`summary_matches_statsmodels` (src/models/summary.rs) reproduces.

python3 tests/parity/summary_parity.py
"""
import numpy as np
from scipy import stats


def ols(X, y, constant=True):
    if constant:
        X = np.column_stack([np.ones(len(y)), X])
    n, k = X.shape
    pinv = np.linalg.pinv(X)
    params = pinv @ y
    resid = y - X @ params
    df_resid, df_model = n - k, k - int(constant)
    rss = resid @ resid
    tss = ((y - y.mean()) ** 2).sum() if constant else (y ** 2).sum()
    sigma2 = rss / df_resid
    cov = sigma2 * (pinv @ pinv.T)
    bse = np.sqrt(np.diag(cov))
    t = params / bse
    p = 2 * stats.t.sf(np.abs(t), df_resid)
    q = stats.t.ppf(0.975, df_resid)
    r2 = 1 - rss / tss
    llf = -n / 2 * (np.log(2 * np.pi) + np.log(rss / n) + 1)
    f = ((tss - rss) / df_model) / sigma2
    om, om_p = stats.normaltest(resid)
    jb, jb_p = stats.jarque_bera(resid)
    return dict(
        params=params.tolist(), bse=bse.tolist(), tvalues=t.tolist(), pvalues=p.tolist(),
        lo=(params - q * bse).tolist(), rsquared=r2, rsquared_adj=1 - (1 - r2) * (n - int(constant)) / df_resid,
        fvalue=f, f_pvalue=stats.f.sf(f, df_model, df_resid), llf=llf, aic=-2 * llf + 2 * k, bic=-2 * llf + np.log(n) * k,
        omnibus=om, omnibus_pvalue=om_p, durbin_watson=(np.diff(resid) ** 2).sum() / rss, jarque_bera=jb,
        jarque_bera_pvalue=jb_p, skew=stats.skew(resid), kurtosis=stats.kurtosis(resid, fisher=False),
        condition_number=np.linalg.cond(X),
    )


i = np.arange(50.0)
X = np.column_stack([np.sin(i * 0.7) * 3, (i * 13 % 11), np.cos(i * 0.3) + i / 10])
y = 2.0 + 1.5 * X[:, 0] - 0.4 * X[:, 1] + 0.8 * X[:, 2] + np.sin(i * 1.9) * 0.7
for name, constant in [("with const", True), ("no const", False)]:
    print(name, {k: (v if isinstance(v, list) else float(v)) for k, v in ols(X, y, constant).items()})
