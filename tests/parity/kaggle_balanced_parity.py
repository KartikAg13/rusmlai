"""scikit-learn's forests with class weights, for `class_weights_score_like_scikit_learn_on_the_kaggle_file`.

python3 tests/parity/kaggle_balanced_parity.py
The fixed split of kaggle-parity.py (first 504,000 rows train, last 126,000 test), three seeds.
"""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "tests/fixtures/s6e2/train.csv").drop(columns=["id"])
train, test = df.iloc[:504_000], df.iloc[504_000:]
x_train, y_train = train.drop(columns="Heart Disease"), train["Heart Disease"]
x_test, y_test = test.drop(columns="Heart Disease"), test["Heart Disease"]
for weight in [None, "balanced", "balanced_subsample"]:
    for seed in range(3):
        model = RandomForestClassifier(n_estimators=20, min_samples_leaf=5, class_weight=weight, n_jobs=-1, random_state=seed)
        model.fit(x_train, y_train)
        nodes = sum(tree.tree_.node_count for tree in model.estimators_)
        recall = (model.predict(x_test)[y_test == "Presence"] == "Presence").mean()
        print(f"s6e2 forest 20 trees leaf 5 {weight} seed {seed}: nodes {nodes} test {model.score(x_test, y_test):.6f} "
              f"log_loss {log_loss(y_test, model.predict_proba(x_test)):.6f} presence recall {recall:.6f}")
