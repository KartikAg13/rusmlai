"""LightGBM's rf mode with an eval set of three classes: the losses that
`the_forest_matches_lightgbm` compares."""
import warnings
import lightgbm as lgb
from rf_parity import X, small
warnings.filterwarnings("ignore")
m = lgb.LGBMClassifier(n_estimators=6, boosting_type="rf", subsample=0.7, subsample_freq=1, n_jobs=1, verbose=-1, random_state=3)
m.fit(small[X][:300], small["class"][:300], eval_set=[(small[X][300:], small["class"][300:])])
print([float(v) for v in m.evals_result_["valid_0"]["multi_logloss"]])
