# Benches

`benches/run.sh` runs every rusmlai bench and its Python twin, each on one core and on all cores, and writes one table. It takes about 8 hours. The head of the script says what it needs: the `.venv` of [CONTRIBUTING.md](../CONTRIBUTING.md) and Kaggle's Playground Series S6 files.

## The speed table in the README

The run of 2026-12-24 on one laptop (Intel i5-1135G7, 4 cores, 8 threads), with all cores on both sides. Each time is a median. Python means pandas 3.1.1, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0 and CatBoost 1.2.10.

Both sides use the default settings, with these exceptions:

- The random forest has 10 trees, and histogram boosting does not stop early.
- The boosters get the text columns as they are. Python's time for `HistGradientBoostingClassifier`, XGBoost and LightGBM includes converting them to pandas `category`, as rusmlai's includes its own encoding.
- The classifiers get the target as text, as it is in the file. scikit-learn takes less time with 0/1 labels than with text labels, which matters for the 54× of the AdaBoost row.
- Python's `LogisticRegression` uses `solver="newton-cholesky"`, the method rusmlai uses.
- Python's CatBoost runs with `max_ctr_complexity=1`, because rusmlai has no combinations of categories.
- For `read_csv`, Python runs `pd.read_csv`, computes the same stats and writes them beside the file.

rusmlai is not faster everywhere: its LightGBM fit is slower here, and on one core its `read_csv` with stats is slower too (0.78×).
