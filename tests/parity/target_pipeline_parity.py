"""The scikit-learn pipeline that `a_pipeline_passes_the_target_and_matches_scikit_learn`
(src/preprocess/target_encoder.rs) reproduces: a TargetEncoder in a ColumnTransformer, then a
LinearRegression. Its coefficients come from the cross-fitted encodings of the training rows.

python3 tests/parity/target_pipeline_parity.py
"""
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

n = 60
i = np.arange(n)
city = np.array(["a", "b", "c", "d"])[(i * 7) % 4]
shop = np.array(["x", "y", "z"])[(i * 5) % 3]
hours = (i * 13 % 17).astype(float)
y = hours * 0.5 + np.select([city == "a", city == "b", city == "c"], [3.0, -2.0, 1.0], 0.5) + (i * 11 % 7) * 0.3 + (shop == "y") * 1.5
ds = pd.DataFrame({"city": city, "shop": shop, "hours": hours})
prep = ColumnTransformer([("te", TargetEncoder(target_type="continuous", random_state=42), ["city", "shop"])], remainder="passthrough")
pipe = Pipeline([("prep", prep), ("model", LinearRegression())]).fit(ds, y)
new = pd.DataFrame({"city": ["a", "d", "q"], "shop": ["z", "y", "x"], "hours": [1.0, 5.0, 2.0]})
print("coef", pipe[-1].coef_.tolist(), "intercept", pipe[-1].intercept_)
print("train", pipe.predict(ds)[:4].tolist())
print("new", pipe.predict(new).tolist())
