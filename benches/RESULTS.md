# Results: rusmlai against Python

[Back to the README](../README.md#speed) · [How to run the benches](README.md)

The run behind the speed table in the README: 2026-12-24, one laptop, [`benches/run.sh`](run.sh), commit `fe07aa1`, no failed step. The library at v1.0.0 is the code that was timed: from `fe07aa1` to `v1.0.0`, nothing under `src/` changed.

Each time is a median, with the lowest and highest run in small type under it. Ratio = Python time ÷ rusmlai time: above 1, rusmlai is faster. An empty cell means the benchmark has no Python counterpart.

Each mode has 685 rusmlai rows, 583 of them with the same work timed in Python. rusmlai was faster in 491 of the 583 on one core and 488 on all cores. Python was faster in the other 92 and 95: [every one of them is listed](#every-row-where-python-was-faster).

## Contents

- About the run: [machine and versions](#machine-and-versions) · [how it was measured](#how-it-was-measured) · [settings of the model tables](#settings-of-the-model-tables)
- [About the AdaBoost ratio](#about-the-adaboost-ratio)
- [Reading a CSV](#reading-a-csv)
- Models: [Regression on S6E1](#regression-on-s6e1) · [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [AdaBoost with 100 rounds, S6E12](#adaboost-with-100-rounds-s6e12)
- Smaller model benches: [linear models](#models-linear-models) · [logistic regression](#models-logistic-regression) · [trees](#models-trees) · [forests](#models-forests) · [boosting](#models-boosting) · [gradient boosting libraries](#models-gradient-boosting-libraries) · [CatBoost](#catboost-catboost) · [Hill climbing](#hill-climbing-hill) · [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features)
- Data: [Reading, tables and splits](#reading-tables-and-splits-dataset) · [Column stats](#column-stats-metadata) · [pandas methods](#pandas-methods-clean) · [Transformers](#transformers-preprocess)
- Charts: [bar to count_percent](#plot-bar-to-count_percent) · [describe_bar to missing](#plot-describe_bar-to-missing) · [missing_matrix to violinplot](#plot-missing_matrix-to-violinplot)
- Metrics, splitters and encoders: [metrics and curves](#extras-metrics-and-curves) · [model charts](#extras-model-charts) · [encoders and splitters](#extras-encoders-and-splitters)
- Settings, pipelines, save and load: [fit](#coverage-fit) · [pipelines and preprocessing](#coverage-pipelines-and-preprocessing) · [metrics, charts and searches](#coverage-metrics-charts-and-searches) · [save and export](#coverage-save-and-export) · [load](#coverage-load) · [load a run from the journal](#coverage-load-a-run-from-the-journal) · [Save, load and export](#save-load-and-export-persist)
- The stats and chart cache: [Cache files](#cache-files-cache)
- [Find a model or class](#find-a-model-or-class): every table that has it
- [Every row where Python was faster](#every-row-where-python-was-faster)

## Machine and versions

- CPU: Intel i5-1135G7, 4 cores, 8 threads, governor `powersave`
- Memory: 15 GB
- System: Linux 7.3.9 (Fedora 45)
- Rust: rustc 1.100.1, plain release builds
- Python: 3.14.10, with pandas 3.1.1, numpy 2.5.4, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, CatBoost 1.2.10, imbalanced-learn 0.14.2, skops 0.16.0, seaborn 0.13.2, matplotlib 3.11.2 and statsmodels 0.15.0

[Back to contents](#contents)

## How it was measured

- One core: the process is pinned to one core (`taskset`). The Python programs that time both modes in one process are held to one thread by their settings instead. All cores: every core on both sides.
- Steps ran one at a time. Before each one, `run.sh` waited until the CPU read 55 °C or below, less than 8% of it was in use, no build or other Python program was running and the laptop was on mains power. The log takes a second reading a few seconds later, as the step starts: 256 of the 286 were still 55 °C or below, 29 were 56 to 58 °C and one was 64 °C.
- Criterion suites take 10 samples (the stats cache, which has no Python twin, takes 75). The model tables time 3 fits after a first one that warms up (2 for fits past 20 s). A time with no range is a single run, because the model takes over 2 minutes to fit.
- `~` marks a noisy row: a range wider than 5% of the median on one core or 10% on all cores, on either side. The noisiest rows ran a second time, for 30 minutes in all, and the second run replaced the first.
- The same two models ran at the start, in the middle and at the end ([table](#the-same-models-at-the-start-in-the-middle-and-at-the-end)).
- To run it yourself: [`tests/download-s6.sh`](../tests/download-s6.sh) fetches Kaggle's Playground Series files, [CONTRIBUTING.md](../CONTRIBUTING.md) sets up the Python side, and `benches/run.sh` does the rest in about 8 hours.

### Settings of the model tables

Both sides use each library's default settings with `random_state` 42, and these changes:

- Forests and Extra Trees have 10 trees. AdaBoost has 50 rounds (100 in its own table).
- Histogram gradient boosting does not stop early, also inside stacking.
- Stacking combines histogram boosting with ridge regression (regressors) or logistic regression (classifiers).
- Python's `LogisticRegression` and `LogisticRegressionCV` use `solver="newton-cholesky"`, the method rusmlai uses, and `LogisticRegressionCV` uses `scoring="accuracy"`.
- Python's CatBoost runs with `max_ctr_complexity=1`, because rusmlai has no combinations of categories.

The input depends on the model, and is the same on both sides:

- Linear models and the dummy regressor get the text columns one-hot.
- Trees, forests, bagging, AdaBoost and stacking get them as ordinal codes.
- The boosters get the text columns as they are. Python's time for `HistGradientBoostingClassifier` and `Regressor`, XGBoost and LightGBM includes converting them to pandas `category`, as rusmlai's includes its own encoding. XGBoost's Python side also turns the labels into numbers and back, inside the timed calls.
- The classifiers get the target as text, as it is in the file.

The other tables take their settings from `benches/<suite>.rs` and its Python twin in `benches/python/`, where `<suite>` is the name in a table's heading. For `read_csv`, Python runs `pd.read_csv`, computes the same stats and writes them beside the file.

### The same models at the start, in the middle and at the end

| | side | start | middle | end |
|---|---|---|---|---|
| LinearRegression fit, one core | rusmlai | 43.8 ms (43.8 ms to 44 ms) | 44.2 ms (43.9 ms to 44.2 ms) | 45 ms (44.9 ms to 45.7 ms) |
| LinearRegression fit, one core | python | 420 ms (418 ms to 422 ms) | 425 ms (425 ms to 427 ms) | 449 ms (447 ms to 451 ms) |
| LinearRegression predict, one core | rusmlai | 2.15 ms (2.14 ms to 2.15 ms) | 2.12 ms (2.1 ms to 2.13 ms) | 2.11 ms (2.11 ms to 2.16 ms) |
| LinearRegression predict, one core | python | 7.07 ms (6.93 ms to 7.12 ms) | 7.04 ms (6.57 ms to 7.39 ms) | 7.03 ms (6.44 ms to 7.73 ms) |
| LinearRegression fit, all cores | rusmlai | 24.2 ms (24.2 ms to 24.3 ms) | 24.2 ms (23.7 ms to 25.1 ms) | 25.2 ms (25.1 ms to 25.5 ms) |
| LinearRegression fit, all cores | python | 458 ms (457 ms to 465 ms) | 448 ms (445 ms to 455 ms) | 478 ms (471 ms to 486 ms) |
| LinearRegression predict, all cores | rusmlai | 1.31 ms (1.24 ms to 1.37 ms) | 1.32 ms (1.22 ms to 1.32 ms) | 1.35 ms (1.26 ms to 1.54 ms) |
| LinearRegression predict, all cores | python | 6.83 ms (6.33 ms to 7.13 ms) | 8.5 ms (8.47 ms to 9.1 ms) | 9.75 ms (9.1 ms to 10.1 ms) |
| DecisionTreeRegressor fit, one core | rusmlai | 788 ms (785 ms to 792 ms) | 782 ms (774 ms to 783 ms) | 808 ms (805 ms to 813 ms) |
| DecisionTreeRegressor fit, one core | python | 2.48 s (2.47 s to 2.49 s) | 2.46 s (2.45 s to 2.46 s) | 2.55 s (2.55 s to 2.56 s) |
| DecisionTreeRegressor predict, one core | rusmlai | 18.6 ms (18.4 ms to 19 ms) | 18.1 ms (18 ms to 18.4 ms) | 19.1 ms (19.1 ms to 19.3 ms) |
| DecisionTreeRegressor predict, one core | python | 66.3 ms (66.2 ms to 67.6 ms) | 68.9 ms (68.5 ms to 69.4 ms) | 74.2 ms (73.6 ms to 74.5 ms) |
| DecisionTreeRegressor fit, all cores | rusmlai | 255 ms (252 ms to 264 ms) | 259 ms (253 ms to 263 ms) | 258 ms (253 ms to 260 ms) |
| DecisionTreeRegressor fit, all cores | python | 2.50 s (2.49 s to 2.51 s) | 2.45 s (2.44 s to 2.45 s) | 2.54 s (2.52 s to 2.54 s) |
| DecisionTreeRegressor predict, all cores | rusmlai | 5.7 ms (5.63 ms to 5.74 ms) | 5.68 ms (5.56 ms to 6.45 ms) | 5.9 ms (5.52 ms to 6.6 ms) |
| DecisionTreeRegressor predict, all cores | python | 65.7 ms (65.6 ms to 66.8 ms) | 66.3 ms (66.2 ms to 66.5 ms) | 71.7 ms (71.1 ms to 71.8 ms) |

[Back to contents](#contents)

## About the AdaBoost ratio

The README's largest ratio is the `AdaBoostClassifier` fit on S6E12 (559,751 rows, 50 rounds, the same accuracy on both sides, 0.8435). All its numbers are in [the two-class table](#two-classes-s6e12).

| | rusmlai | scikit-learn | ratio |
|---|---|---|---|
| one core each | 2.14 s | 51.92 s | 24.30× |
| all cores | 957 ms | 52.10 s | 54.47× |

- scikit-learn's time hardly changes with more cores. rusmlai's does.
- The target is text, as it is in the file. scikit-learn takes less time with 0/1 labels than with text labels, for `AdaBoostClassifier` and for `RidgeClassifier`. This run timed text labels only.

[Back to contents](#contents)

## Reading a CSV

S6E1, 630,000 rows. pandas 3.1 reads a large CSV with several threads by default, so both sides use more than one core in the all-cores columns.

|  | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| parse only | 224 ms<br><sub>222–228</sub> | 149 ms<br><sub>149–154</sub> | **0.67×** | 62.6 ms<br><sub>61.1–64.9</sub> | 39.9 ms<br><sub>39.3–40.6</sub> | **0.64×** |
| `read_csv`: parse, stats of every column, cache written (the README's row) | 525 ms<br><sub>520–538</sub> | 410 ms<br><sub>407–419</sub> | **0.78×** | 139 ms<br><sub>138–142</sub> | 285 ms<br><sub>281–291</sub> | 2.05× |
| `read_csv` again: parse, cached stats read back | 429 ms<br><sub>420–441</sub> | 153 ms<br><sub>152–158</sub> | **0.36×** | 99 ms<br><sub>97.2–102</sub> | 44 ms<br><sub>43.2–45</sub> | **0.44×** |

[Back to contents](#contents)

## Models

Regression on S6E1 (504,000 training and 126,000 test rows), two classes on S6E12 (559,751 and 139,938), three classes on S6E4 (504,000 and 126,000). Each table is followed by the test scores and peak memory. Peak memory is the largest resident size of the whole process.

rusmlai's process is usually the smaller one. These are the exceptions:

| model | data | mode | rusmlai | Python |
|---|---|---|---|---|
| LogisticRegressionCV | [Two classes, S6E12](#two-classes-s6e12) | one core | 1,984 MB | 1,771 MB |
| LogisticRegressionCV | [Two classes, S6E12](#two-classes-s6e12) | all cores | 2,192 MB | 1,646 MB |
| BaggingClassifier | [Two classes, S6E12](#two-classes-s6e12) | all cores | 1,180 MB | 770 MB |
| LogisticRegressionCV | [Three classes, S6E4](#three-classes-s6e4) | one core | 1,190 MB | 1,189 MB |
| LogisticRegressionCV | [Three classes, S6E4](#three-classes-s6e4) | all cores | 1,337 MB | 1,151 MB |
| BaggingClassifier | [Three classes, S6E4](#three-classes-s6e4) | all cores | 835 MB | 599 MB |

### Regression on S6E1

| model and step | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| LinearRegression fit | 45.6 ms<br><sub>45–45.9</sub> | 458 ms<br><sub>456–459</sub> | 10.04× | 25.3 ms<br><sub>24.7–26.2</sub> | 472 ms<br><sub>472–494</sub> | 18.69× |
| LinearRegression predict | 2.13 ms<br><sub>2.11–2.16</sub> | 7.16 ms<br><sub>7.04–7.25</sub> | 3.36× | 1.38 ms<br><sub>1.21–1.52</sub> | 8.94 ms<br><sub>8.74–10.2</sub> | 6.47× ~ |
| DummyRegressor fit | 6.01 ms<br><sub>5.65–6.28</sub> | 967 µs<br><sub>944 µs–1.36 ms</sub> | **0.16×** ~ | 5.76 ms<br><sub>5.71–5.76</sub> | 899 µs<br><sub>889–956</sub> | **0.16×** |
| DummyRegressor predict | 286 µs<br><sub>68.6–312</sub> | 130 µs<br><sub>129–151</sub> | **0.45×** ~ | 67.9 µs<br><sub>65.1–68.3</sub> | 117 µs<br><sub>116–124</sub> | 1.72× |
| Ridge fit | 45.3 ms<br><sub>45.3–45.8</sub> | 96.2 ms<br><sub>95.7–97</sub> | 2.12× | 26.1 ms<br><sub>25.2–26.3</sub> | 102 ms<br><sub>101–102</sub> | 3.91× |
| Ridge predict | 2.19 ms<br><sub>2.15–2.67</sub> | 6.69 ms<br><sub>6.69–7.85</sub> | 3.05× ~ | 1.59 ms<br><sub>1.35–2.05</sub> | 7.27 ms<br><sub>7.06–7.82</sub> | 4.57× ~ |
| Lasso fit | 42.8 ms<br><sub>42.6–43</sub> | 154 ms<br><sub>154–155</sub> | 3.61× | 25.4 ms<br><sub>24.7–26.6</sub> | 166 ms<br><sub>158–167</sub> | 6.55× |
| Lasso predict | 2.06 ms<br><sub>2.05–2.1</sub> | 6.39 ms<br><sub>6.38–6.41</sub> | 3.11× | 1.36 ms<br><sub>1.35–1.48</sub> | 14.9 ms<br><sub>8.45–15.7</sub> | 10.93× ~ |
| ElasticNet fit | 43.2 ms<br><sub>43–43.5</sub> | 120 ms<br><sub>120–121</sub> | 2.78× | 26.1 ms<br><sub>25.9–26.4</sub> | 148 ms<br><sub>141–156</sub> | 5.66× |
| ElasticNet predict | 2.05 ms<br><sub>2.05–2.09</sub> | 6.47 ms<br><sub>6.43–6.54</sub> | 3.15× | 1.42 ms<br><sub>1.27–1.56</sub> | 12.9 ms<br><sub>10.5–13.8</sub> | 9.10× ~ |
| RidgeCV fit | 243 ms<br><sub>242–248</sub> | 374 ms<br><sub>370–380</sub> | 1.54× | 94.1 ms<br><sub>93.3–94.2</sub> | 463 ms<br><sub>460–464</sub> | 4.92× |
| RidgeCV predict | 2.1 ms<br><sub>2.1–2.16</sub> | 6.38 ms<br><sub>6.3–6.4</sub> | 3.04× | 1.29 ms<br><sub>1.24–1.31</sub> | 7.05 ms<br><sub>6.9–7.06</sub> | 5.48× |
| DecisionTreeRegressor fit | 769 ms<br><sub>761–784</sub> | 2.45 s<br><sub>2.44–2.48</sub> | 3.18× | 263 ms<br><sub>255–267</sub> | 2.57 s<br><sub>2.55–2.57</sub> | 9.76× |
| DecisionTreeRegressor predict | 18.2 ms<br><sub>18.1–18.3</sub> | 65.8 ms<br><sub>65.7–66</sub> | 3.62× | 5.58 ms<br><sub>5.52–5.69</sub> | 71.3 ms<br><sub>66.3–71.4</sub> | 12.78× |
| RandomForestRegressor fit | 5.04 s<br><sub>5.00–5.11</sub> | 16.96 s<br><sub>16.91–16.97</sub> | 3.36× | 1.45 s<br><sub>1.44–1.46</sub> | 5.16 s<br><sub>5.08–5.24</sub> | 3.57× |
| RandomForestRegressor predict | 165 ms<br><sub>165–166</sub> | 608 ms<br><sub>607–608</sub> | 3.68× | 44.3 ms<br><sub>44.3–44.5</sub> | 208 ms<br><sub>198–209</sub> | 4.69× |
| ExtraTreesRegressor fit | 8.32 s<br><sub>8.32–8.34</sub> | 12.88 s<br><sub>12.88–12.92</sub> | 1.55× | 2.41 s<br><sub>2.38–2.41</sub> | 4.11 s<br><sub>4.09–4.14</sub> | 1.70× |
| ExtraTreesRegressor predict | 183 ms<br><sub>182–184</sub> | 608 ms<br><sub>606–608</sub> | 3.32× | 53.1 ms<br><sub>52.6–53.1</sub> | 218 ms<br><sub>217–218</sub> | 4.11× |
| BaggingRegressor fit | 5.09 s<br><sub>5.08–5.11</sub> | 16.18 s<br><sub>16.11–16.21</sub> | 3.18× | 1.74 s<br><sub>1.73–1.74</sub> | 6.04 s<br><sub>6.04–6.08</sub> | 3.47× |
| BaggingRegressor predict | 162 ms<br><sub>160–163</sub> | 568 ms<br><sub>566–571</sub> | 3.51× | 48.6 ms<br><sub>48.4–48.9</sub> | 504 ms<br><sub>502–519</sub> | 10.37× |
| HistGradientBoostingRegressor fit | 2.38 s<br><sub>2.37–2.42</sub> | 4.26 s<br><sub>4.26–4.27</sub> | 1.79× | 1.15 s<br><sub>1.14–1.18</sub> | 2.22 s<br><sub>2.20–2.24</sub> | 1.93× |
| HistGradientBoostingRegressor predict | 729 ms<br><sub>726–730</sub> | 878 ms<br><sub>874–882</sub> | 1.20× | 148 ms<br><sub>148–149</sub> | 412 ms<br><sub>410–416</sub> | 2.78× |
| XGBRegressor fit | 2.16 s<br><sub>2.15–2.17</sub> | 3.46 s<br><sub>3.42–3.46</sub> | 1.60× | 902 ms<br><sub>899–910</sub> | 1.73 s<br><sub>1.69–1.74</sub> | 1.92× |
| XGBRegressor predict | 508 ms<br><sub>504–509</sub> | 435 ms<br><sub>432–437</sub> | **0.86×** | 106 ms<br><sub>103–107</sub> | 175 ms<br><sub>171–176</sub> | 1.65× |
| LGBMRegressor fit | 2.42 s<br><sub>2.40–2.46</sub> | 3.09 s<br><sub>3.08–3.09</sub> | 1.28× | 1.16 s<br><sub>1.15–1.18</sub> | 988 ms<br><sub>973–997</sub> | **0.85×** |
| LGBMRegressor predict | 744 ms<br><sub>739–756</sub> | 830 ms<br><sub>822–832</sub> | 1.11× | 149 ms<br><sub>149–151</sub> | 216 ms<br><sub>213–217</sub> | 1.44× |
| CatBoostRegressor fit | 83.85 s<br><sub>83.75–83.94</sub> | 146.53 s | 1.75× | 35.06 s<br><sub>33.73–36.38</sub> | 50.73 s<br><sub>50.64–50.81</sub> | 1.45× |
| CatBoostRegressor predict | 126 ms<br><sub>125–126</sub> | 229 ms | 1.82× | 38.9 ms<br><sub>38.2–39.7</sub> | 184 ms<br><sub>181–188</sub> | 4.73× |
| StackingRegressor fit | 13.33 s<br><sub>13.21–13.40</sub> | 19.08 s<br><sub>19.03–19.18</sub> | 1.43× | 6.05 s<br><sub>5.99–6.25</sub> | 10.47 s<br><sub>10.28–11.78</sub> | 1.73× ~ |
| StackingRegressor predict | 236 ms<br><sub>234–237</sub> | 533 ms<br><sub>528–533</sub> | 2.26× | 74.6 ms<br><sub>72.1–75.2</sub> | 260 ms<br><sub>253–297</sub> | 3.48× ~ |

Test score and peak memory, each cell as rusmlai / Python:

| model | r2, one core | r2, all cores | peak memory, one core | peak memory, all cores |
|---|---|---|---|---|
| LinearRegression | 0.7797 / 0.7797 | 0.7797 / 0.7797 | 194 MB / 763 MB | 231 MB / 771 MB |
| DummyRegressor | -0.0000 / -0.0000 | -0.0000 / -0.0000 | 195 MB / 522 MB | 216 MB / 563 MB |
| Ridge | 0.7797 / 0.7797 | 0.7797 / 0.7797 | 194 MB / 752 MB | 229 MB / 766 MB |
| Lasso | 0.7229 / 0.7229 | 0.7229 / 0.7229 | 194 MB / 752 MB | 226 MB / 764 MB |
| ElasticNet | 0.7168 / 0.7168 | 0.7168 / 0.7168 | 194 MB / 753 MB | 226 MB / 780 MB |
| RidgeCV | 0.7797 / 0.7797 | 0.7797 / 0.7797 | 195 MB / 885 MB | 226 MB / 931 MB |
| DecisionTreeRegressor | 0.5387 / 0.5386 | 0.5387 / 0.5386 | 198 MB / 493 MB | 269 MB / 495 MB |
| RandomForestRegressor | 0.7468 / 0.7477 | 0.7468 / 0.7477 | 340 MB / 864 MB | 604 MB / 1,204 MB |
| ExtraTreesRegressor | 0.7427 / 0.7434 | 0.7427 / 0.7434 | 549 MB / 1,107 MB | 840 MB / 1,278 MB |
| BaggingRegressor | 0.7465 / 0.7477 | 0.7465 / 0.7477 | 362 MB / 909 MB | 654 MB / 1,119 MB |
| HistGradientBoostingRegressor | 0.7835 / 0.7836 | 0.7835 / 0.7836 | 179 MB / 596 MB | 213 MB / 674 MB |
| XGBRegressor | 0.7834 / 0.7836 | 0.7834 / 0.7836 | 182 MB / 522 MB | 238 MB / 585 MB |
| LGBMRegressor | 0.7835 / 0.7836 | 0.7835 / 0.7836 | 179 MB / 434 MB | 216 MB / 493 MB |
| CatBoostRegressor | 0.7842 / 0.7859 | 0.7842 / 0.7859 | 287 MB / 630 MB | 354 MB / 1,036 MB |
| StackingRegressor | 0.7831 / 0.7831 | 0.7831 / 0.7831 | 185 MB / 529 MB | 552 MB / 1,007 MB |

[Back to contents](#contents)

### Two classes, S6E12

| model and step | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| LogisticRegression fit | 1.28 s<br><sub>1.27–1.28</sub> | 2.28 s<br><sub>2.28–2.29</sub> | 1.79× | 1.02 s<br><sub>1.02–1.03</sub> | 2.43 s<br><sub>2.40–2.44</sub> | 2.38× |
| LogisticRegression predict | 5.38 ms<br><sub>5.36–5.39</sub> | 10.2 ms<br><sub>10.1–10.7</sub> | 1.89× ~ | 2.98 ms<br><sub>2.97–3.05</sub> | 13 ms<br><sub>13–14.2</sub> | 4.37× |
| RandomForestClassifier fit | 3.31 s<br><sub>3.29–3.34</sub> | 11.57 s<br><sub>11.54–11.58</sub> | 3.50× | 1.02 s<br><sub>1.02–1.02</sub> | 4.59 s<br><sub>4.55–4.95</sub> | 4.48× |
| RandomForestClassifier predict | 177 ms<br><sub>176–179</sub> | 279 ms<br><sub>275–280</sub> | 1.57× | 50.9 ms<br><sub>49.5–50.9</sub> | 130 ms<br><sub>129–130</sub> | 2.55× |
| AdaBoostClassifier fit | 2.14 s<br><sub>2.13–2.19</sub> | 51.92 s<br><sub>51.88–51.95</sub> | 24.30× | 957 ms<br><sub>952–957</sub> | 52.10 s<br><sub>51.96–52.24</sub> | 54.47× |
| AdaBoostClassifier predict | 54.9 ms<br><sub>54.8–55</sub> | 493 ms<br><sub>491–495</sub> | 8.99× | 12.9 ms<br><sub>12.5–13.6</sub> | 492 ms<br><sub>491–493</sub> | 38.07× |
| HistGradientBoostingClassifier fit | 6.41 s<br><sub>6.41–6.47</sub> | 9.44 s<br><sub>9.42–9.44</sub> | 1.47× | 2.84 s<br><sub>2.82–2.86</sub> | 4.37 s<br><sub>4.35–4.39</sub> | 1.54× |
| HistGradientBoostingClassifier predict | 679 ms<br><sub>679–680</sub> | 883 ms<br><sub>879–884</sub> | 1.30× | 147 ms<br><sub>145–150</sub> | 429 ms<br><sub>426–431</sub> | 2.91× |
| XGBClassifier fit | 5.44 s<br><sub>5.40–5.50</sub> | 5.82 s<br><sub>5.79–5.83</sub> | 1.07× | 2.12 s<br><sub>2.11–2.16</sub> | 2.63 s<br><sub>2.61–2.65</sub> | 1.24× |
| XGBClassifier predict | 547 ms<br><sub>545–549</sub> | 426 ms<br><sub>424–427</sub> | **0.78×** | 119 ms<br><sub>119–120</sub> | 176 ms<br><sub>174–186</sub> | 1.48× |
| LGBMClassifier fit | 6.62 s<br><sub>6.55–6.76</sub> | 6.77 s<br><sub>6.77–6.78</sub> | 1.02× | 2.95 s<br><sub>2.91–3.06</sub> | 2.58 s<br><sub>2.55–2.63</sub> | **0.87×** |
| LGBMClassifier predict | 694 ms<br><sub>693–698</sub> | 875 ms<br><sub>872–876</sub> | 1.26× | 154 ms<br><sub>150–154</sub> | 236 ms<br><sub>234–242</sub> | 1.54× |
| CatBoostClassifier fit | 115.27 s<br><sub>115.12–115.41</sub> | 324.47 s | 2.81× | 47.44 s<br><sub>46.20–48.67</sub> | 123.45 s<br><sub>123.25–123.65</sub> | 2.60× |
| CatBoostClassifier predict | 154 ms<br><sub>154–155</sub> | 273 ms | 1.77× | 52 ms<br><sub>51.8–52.1</sub> | 209 ms<br><sub>199–219</sub> | 4.02× |
| LogisticRegressionCV fit | 18.77 s<br><sub>18.77–19.13</sub> | 32.74 s<br><sub>32.67–32.81</sub> | 1.74× | 14.50 s<br><sub>14.48–14.54</sub> | 15.40 s<br><sub>15.16–16.55</sub> | 1.06× |
| LogisticRegressionCV predict | 5.57 ms<br><sub>5.43–6.39</sub> | 9.49 ms<br><sub>9.44–9.54</sub> | 1.70× ~ | 3.06 ms<br><sub>2.96–3.13</sub> | 13.3 ms<br><sub>13–13.5</sub> | 4.36× |
| RidgeClassifier fit | 269 ms<br><sub>269–274</sub> | 1.44 s<br><sub>1.44–1.44</sub> | 5.35× | 117 ms<br><sub>117–118</sub> | 1.55 s<br><sub>1.55–1.56</sub> | 13.27× |
| RidgeClassifier predict | 7.85 ms<br><sub>7.83–7.85</sub> | 8.69 ms<br><sub>8.67–8.73</sub> | 1.11× | 3.21 ms<br><sub>3.16–3.34</sub> | 11.5 ms<br><sub>11.4–12.2</sub> | 3.58× |
| DecisionTreeClassifier fit | 1.13 s<br><sub>1.13–1.15</sub> | 9.08 s<br><sub>9.06–9.16</sub> | 8.03× | 326 ms<br><sub>313–343</sub> | 9.00 s<br><sub>8.98–9.02</sub> | 27.59× |
| DecisionTreeClassifier predict | 20.4 ms<br><sub>20.2–20.9</sub> | 38.2 ms<br><sub>38.2–39.9</sub> | 1.88× | 6.14 ms<br><sub>6.09–6.16</sub> | 38.1 ms<br><sub>36.8–40.5</sub> | 6.21× |
| ExtraTreesClassifier fit | 5.22 s<br><sub>5.21–5.23</sub> | 9.23 s<br><sub>9.23–9.24</sub> | 1.77× | 1.46 s<br><sub>1.45–1.46</sub> | 4.05 s<br><sub>4.03–4.07</sub> | 2.78× |
| ExtraTreesClassifier predict | 246 ms<br><sub>244–247</sub> | 486 ms<br><sub>482–491</sub> | 1.98× | 65.8 ms<br><sub>64.8–66.4</sub> | 180 ms<br><sub>180–183</sub> | 2.74× |
| BaggingClassifier fit | 7.86 s<br><sub>7.82–7.89</sub> | 55.34 s<br><sub>55.21–55.47</sub> | 7.04× | 2.72 s<br><sub>2.71–2.73</sub> | 20.40 s<br><sub>20.29–20.50</sub> | 7.49× |
| BaggingClassifier predict | 202 ms<br><sub>200–202</sub> | 314 ms<br><sub>311–318</sub> | 1.56× | 70.6 ms<br><sub>70.5–72.6</sub> | 337 ms<br><sub>332–342</sub> | 4.77× |
| StackingClassifier fit | 36.36 s<br><sub>36.11–36.61</sub> | 48.41 s<br><sub>48.41–48.42</sub> | 1.33× | 15.31 s<br><sub>15.17–15.72</sub> | 24.82 s<br><sub>24.27–25.37</sub> | 1.62× |
| StackingClassifier predict | 280 ms<br><sub>279–281</sub> | 606 ms<br><sub>604–607</sub> | 2.16× | 88.6 ms<br><sub>87.3–89.6</sub> | 289 ms<br><sub>287–290</sub> | 3.26× |

Test score and peak memory, each cell as rusmlai / Python:

| model | accuracy, one core | accuracy, all cores | peak memory, one core | peak memory, all cores |
|---|---|---|---|---|
| LogisticRegression | 0.8444 / 0.8444 | 0.8444 / 0.8444 | 469 MB / 1,520 MB | 499 MB / 1,612 MB |
| RandomForestClassifier | 0.8334 / 0.8336 | 0.8334 / 0.8336 | 326 MB / 704 MB | 448 MB / 1,031 MB |
| AdaBoostClassifier | 0.8435 / 0.8435 | 0.8435 / 0.8435 | 262 MB / 629 MB | 338 MB / 723 MB |
| HistGradientBoostingClassifier | 0.8456 / 0.8454 | 0.8456 / 0.8454 | 321 MB / 849 MB | 361 MB / 922 MB |
| XGBClassifier | 0.8438 / 0.8441 | 0.8438 / 0.8441 | 323 MB / 733 MB | 390 MB / 842 MB |
| LGBMClassifier | 0.8456 / 0.8455 | 0.8456 / 0.8455 | 322 MB / 729 MB | 360 MB / 822 MB |
| CatBoostClassifier | 0.8454 / 0.8451 | 0.8454 / 0.8450 | 450 MB / 887 MB | 516 MB / 1,343 MB |
| LogisticRegressionCV | 0.8444 / 0.8444 | 0.8444 / 0.8444 | 1,984 MB / 1,771 MB | 2,192 MB / 1,646 MB |
| RidgeClassifier | 0.8377 / 0.8377 | 0.8377 / 0.8377 | 469 MB / 1,523 MB | 504 MB / 1,627 MB |
| DecisionTreeClassifier | 0.7664 / 0.7663 | 0.7664 / 0.7663 | 280 MB / 615 MB | 299 MB / 706 MB |
| ExtraTreesClassifier | 0.8319 / 0.8334 | 0.8319 / 0.8334 | 439 MB / 856 MB | 607 MB / 1,254 MB |
| BaggingClassifier | 0.8315 / 0.8315 | 0.8315 / 0.8315 | 483 MB / 708 MB | 1,180 MB / 770 MB |
| StackingClassifier | 0.8456 / 0.8456 | 0.8456 / 0.8456 | 416 MB / 890 MB | 1,497 MB / 1,908 MB |

[Back to contents](#contents)

### Three classes, S6E4

| model and step | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| LogisticRegression fit | 3.73 s<br><sub>3.71–3.73</sub> | 7.88 s<br><sub>7.84–7.91</sub> | 2.11× | 2.45 s<br><sub>2.44–2.46</sub> | 8.70 s<br><sub>8.58–8.70</sub> | 3.55× |
| LogisticRegression predict | 14.6 ms<br><sub>14–14.7</sub> | 9.65 ms<br><sub>9.35–10.1</sub> | **0.66×** ~ | 4.91 ms<br><sub>4.85–5</sub> | 16.3 ms<br><sub>15.9–16.4</sub> | 3.32× |
| LogisticRegressionCV fit | 49.20 s<br><sub>49.19–49.20</sub> | 94.26 s<br><sub>94.23–94.29</sub> | 1.92× | 34.43 s<br><sub>34.40–34.45</sub> | 45.70 s<br><sub>45.64–45.76</sub> | 1.33× |
| LogisticRegressionCV predict | 14.5 ms<br><sub>14.5–14.5</sub> | 9.4 ms<br><sub>9.35–9.46</sub> | **0.65×** | 9.1 ms<br><sub>5.33–12.9</sub> | 17.2 ms<br><sub>16.3–18.2</sub> | 1.89× ~ |
| RidgeClassifier fit | 149 ms<br><sub>149–151</sub> | 1.24 s<br><sub>1.24–1.24</sub> | 8.30× | 56.4 ms<br><sub>54.3–57.3</sub> | 1.28 s<br><sub>1.28–1.28</sub> | 22.62× |
| RidgeClassifier predict | 14.2 ms<br><sub>14.2–14.2</sub> | 8.96 ms<br><sub>8.94–8.97</sub> | **0.63×** | 5.87 ms<br><sub>5.79–6.11</sub> | 14.2 ms<br><sub>14.2–14.5</sub> | 2.42× |
| DecisionTreeClassifier fit | 425 ms<br><sub>424–430</sub> | 6.31 s<br><sub>6.29–6.31</sub> | 14.83× | 131 ms<br><sub>131–139</sub> | 6.42 s<br><sub>6.40–6.43</sub> | 48.86× |
| DecisionTreeClassifier predict | 13 ms<br><sub>13–13</sub> | 17 ms<br><sub>16.8–17.3</sub> | 1.31× | 4.43 ms<br><sub>4.35–4.62</sub> | 17.3 ms<br><sub>16.9–17.4</sub> | 3.90× |
| RandomForestClassifier fit | 1.65 s<br><sub>1.65–1.65</sub> | 9.75 s<br><sub>9.72–9.77</sub> | 5.91× | 574 ms<br><sub>556–609</sub> | 4.15 s<br><sub>4.13–4.18</sub> | 7.23× |
| RandomForestClassifier predict | 114 ms<br><sub>113–114</sub> | 150 ms<br><sub>149–152</sub> | 1.32× | 30.2 ms<br><sub>29.3–31.1</sub> | 58.5 ms<br><sub>58.1–59.4</sub> | 1.93× |
| ExtraTreesClassifier fit | 2.89 s<br><sub>2.88–2.89</sub> | 5.82 s<br><sub>5.81–5.83</sub> | 2.01× | 779 ms<br><sub>773–788</sub> | 2.88 s<br><sub>2.86–2.89</sub> | 3.70× |
| ExtraTreesClassifier predict | 160 ms<br><sub>159–160</sub> | 279 ms<br><sub>277–280</sub> | 1.75× | 40.7 ms<br><sub>39.9–41.5</sub> | 109 ms<br><sub>109–109</sub> | 2.68× |
| BaggingClassifier fit | 3.65 s<br><sub>3.61–3.67</sub> | 37.08 s<br><sub>36.86–37.29</sub> | 10.15× | 1.46 s<br><sub>1.45–1.46</sub> | 13.39 s<br><sub>13.26–13.47</sub> | 9.20× |
| BaggingClassifier predict | 146 ms<br><sub>145–146</sub> | 157 ms<br><sub>157–157</sub> | 1.08× | 59.7 ms<br><sub>58.5–60.6</sub> | 216 ms<br><sub>210–221</sub> | 3.62× |
| AdaBoostClassifier fit | 1.63 s<br><sub>1.63–1.64</sub> | 58.28 s<br><sub>58.23–58.34</sub> | 35.74× | 832 ms<br><sub>830–833</sub> | 58.43 s<br><sub>58.32–58.54</sub> | 70.27× |
| AdaBoostClassifier predict | 62 ms<br><sub>61.9–62.1</sub> | 490 ms<br><sub>486–494</sub> | 7.91× | 14.2 ms<br><sub>14.1–14.4</sub> | 493 ms<br><sub>489–497</sub> | 34.71× |
| HistGradientBoostingClassifier fit | 12.21 s<br><sub>12.18–12.25</sub> | 14.97 s<br><sub>14.93–14.99</sub> | 1.23× | 5.48 s<br><sub>5.41–5.54</sub> | 6.79 s<br><sub>6.76–6.81</sub> | 1.24× |
| HistGradientBoostingClassifier predict | 1.35 s<br><sub>1.35–1.35</sub> | 1.72 s<br><sub>1.72–1.72</sub> | 1.27× | 322 ms<br><sub>317–325</sub> | 722 ms<br><sub>720–735</sub> | 2.24× |
| XGBClassifier fit | 14.85 s<br><sub>14.84–14.86</sub> | 14.44 s<br><sub>14.39–14.48</sub> | **0.97×** | 6.29 s<br><sub>6.22–6.36</sub> | 6.52 s<br><sub>6.41–6.53</sub> | 1.04× |
| XGBClassifier predict | 1.58 s<br><sub>1.57–1.58</sub> | 1.04 s<br><sub>1.03–1.04</sub> | **0.66×** | 341 ms<br><sub>339–346</sub> | 358 ms<br><sub>358–359</sub> | 1.05× |
| LGBMClassifier fit | 13.93 s<br><sub>13.77–14.02</sub> | 11.96 s<br><sub>11.94–11.98</sub> | **0.86×** | 6.17 s<br><sub>6.09–6.21</sub> | 4.67 s<br><sub>4.65–4.69</sub> | **0.76×** |
| LGBMClassifier predict | 1.51 s<br><sub>1.50–1.51</sub> | 1.62 s<br><sub>1.61–1.62</sub> | 1.07× | 357 ms<br><sub>352–361</sub> | 409 ms<br><sub>404–414</sub> | 1.15× |
| CatBoostClassifier fit | 240.15 s | 977.62 s | 4.07× | 84.39 s<br><sub>81.61–87.16</sub> | 282.26 s | 3.34× |
| CatBoostClassifier predict | 1.04 s | 457 ms | **0.44×** | 339 ms<br><sub>336–343</sub> | 274 ms | **0.81×** |
| StackingClassifier fit | 139.54 s | 89.26 s<br><sub>89.20–89.33</sub> | **0.64×** | 36.96 s<br><sub>35.91–38.00</sub> | 44.37 s<br><sub>43.79–44.96</sub> | 1.20× |
| StackingClassifier predict | 685 ms | 1.26 s<br><sub>1.26–1.26</sub> | 1.84× | 246 ms<br><sub>245–248</sub> | 540 ms<br><sub>530–550</sub> | 2.19× |

Test score and peak memory, each cell as rusmlai / Python:

| model | accuracy, one core | accuracy, all cores | peak memory, one core | peak memory, all cores |
|---|---|---|---|---|
| LogisticRegression | 0.8775 / 0.8775 | 0.8775 / 0.8775 | 311 MB / 1,044 MB | 330 MB / 1,137 MB |
| LogisticRegressionCV | 0.8775 / 0.8775 | 0.8775 / 0.8775 | 1,190 MB / 1,189 MB | 1,337 MB / 1,151 MB |
| RidgeClassifier | 0.8572 / 0.8572 | 0.8572 / 0.8572 | 306 MB / 1,026 MB | 324 MB / 1,079 MB |
| DecisionTreeClassifier | 0.9679 / 0.9705 | 0.9679 / 0.9705 | 209 MB / 520 MB | 227 MB / 538 MB |
| RandomForestClassifier | 0.9830 / 0.9846 | 0.9830 / 0.9846 | 226 MB / 549 MB | 348 MB / 767 MB |
| ExtraTreesClassifier | 0.9537 / 0.9530 | 0.9537 / 0.9530 | 310 MB / 671 MB | 462 MB / 931 MB |
| BaggingClassifier | 0.9830 / 0.9845 | 0.9830 / 0.9845 | 274 MB / 559 MB | 835 MB / 599 MB |
| AdaBoostClassifier | 0.8433 / 0.8388 | 0.8433 / 0.8388 | 208 MB / 531 MB | 247 MB / 555 MB |
| HistGradientBoostingClassifier | 0.9809 / 0.9824 | 0.9809 / 0.9824 | 267 MB / 711 MB | 320 MB / 793 MB |
| XGBClassifier | 0.9844 / 0.9842 | 0.9844 / 0.9842 | 278 MB / 633 MB | 371 MB / 713 MB |
| LGBMClassifier | 0.9840 / 0.9836 | 0.9840 / 0.9836 | 269 MB / 597 MB | 317 MB / 656 MB |
| CatBoostClassifier | 0.9845 / 0.9846 | 0.9845 / 0.9846 | 498 MB / 931 MB | 543 MB / 1,163 MB |
| StackingClassifier | 0.9825 / 0.9819 | 0.9825 / 0.9819 | 337 MB / 731 MB | 1,222 MB / 1,559 MB |

[Back to contents](#contents)

### AdaBoost with 100 rounds, S6E12

| model and step | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| AdaBoostClassifier fit | 3.99 s<br><sub>3.99–3.99</sub> | 101.56 s<br><sub>101.42–101.70</sub> | 25.46× | 1.91 s<br><sub>1.89–1.93</sub> | 108.84 s<br><sub>108.16–109.51</sub> | 57.03× |
| AdaBoostClassifier predict | 93.6 ms<br><sub>93.3–93.8</sub> | 923 ms<br><sub>923–923</sub> | 9.86× | 24 ms<br><sub>23.3–24.3</sub> | 995 ms<br><sub>987 ms–1.00 s</sub> | 41.40× |

Test score and peak memory, each cell as rusmlai / Python:

| model | accuracy, one core | accuracy, all cores | peak memory, one core | peak memory, all cores |
|---|---|---|---|---|
| AdaBoostClassifier | 0.8444 / 0.8444 | 0.8444 / 0.8444 | 262 MB / 630 MB | 338 MB / 729 MB |

[Back to contents](#contents)

## Smaller model benches

### models: linear models

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| linear/fit/LinearRegression | 56.2 ms<br><sub>56–56.3</sub> | 522 ms<br><sub>518–531</sub> | 9.29× | 30.2 ms<br><sub>30.1–30.5</sub> | 539 ms<br><sub>534–541</sub> | 17.85× |
| linear/fit/LinearRegression/cache_hit | 14.1 ms<br><sub>14.1–14.3</sub> |  |  | 4.58 ms<br><sub>4.53–4.67</sub> |  |  |
| linear/fit/LinearRegression/cache_miss | 63.7 ms<br><sub>63.2–63.8</sub> |  |  | 27.9 ms<br><sub>27.3–28.1</sub> |  |  |
| linear/fit/Ridge | 56.2 ms<br><sub>56.1–56.3</sub> | 112 ms<br><sub>111–114</sub> | 1.99× | 30.9 ms<br><sub>30.7–31.2</sub> | 131 ms<br><sub>128–133</sub> | 4.25× |
| linear/journal/50_runs | 1.39 ms<br><sub>1.38–1.4</sub> |  |  | 1.4 ms<br><sub>1.39–1.42</sub> |  |  |
| linear/pipeline_fit/LinearRegression | 315 ms<br><sub>314–316</sub> | 1.53 s<br><sub>1.50–1.57</sub> | 4.86× | 140 ms<br><sub>138–142</sub> | 1.53 s<br><sub>1.52–1.54</sub> | 10.95× |
| linear/pipeline_fit/LinearRegression/cache_miss | 245 ms<br><sub>244–248</sub> |  |  | 109 ms<br><sub>109–110</sub> |  |  |
| linear/predict/LinearRegression | 9.76 ms<br><sub>9.7–9.94</sub> | 19 ms<br><sub>18.7–24</sub> | 1.95× ~ | 5.32 ms<br><sub>5.28–5.36</sub> | 16.4 ms<br><sub>16–16.7</sub> | 3.08× |
| linear/score/LinearRegression | 15.3 ms<br><sub>15.1–15.4</sub> | 23.9 ms<br><sub>23.7–24.1</sub> | 1.57× | 10.9 ms<br><sub>10.7–11</sub> | 23.3 ms<br><sub>23.2–24.4</sub> | 2.15× |
| linear/score/LinearRegression/cached | 32.6 ms<br><sub>32.4–32.9</sub> |  |  | 18.5 ms<br><sub>18.4–19.1</sub> |  |  |

[Back to contents](#contents)

### models: logistic regression

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| logistic/fit/LogisticRegression | 180 ms<br><sub>179–182</sub> | 996 ms<br><sub>992 ms–1.00 s</sub> | 5.53× | 72.4 ms<br><sub>71.8–74.7</sub> | 1.13 s<br><sub>1.13–1.14</sub> | 15.66× |
| logistic/fit/LogisticRegressionCV | 3.01 s<br><sub>3.01–3.02</sub> | 11.06 s<br><sub>11.03–11.08</sub> | 3.68× | 1.35 s<br><sub>1.33–1.37</sub> | 5.96 s<br><sub>5.81–6.40</sub> | 4.43× |
| logistic/fit/RidgeClassifier | 67.9 ms<br><sub>67.3–68.2</sub> | 1.35 s<br><sub>1.34–1.36</sub> | 19.89× | 25.1 ms<br><sub>24.8–25.8</sub> | 1.39 s<br><sub>1.39–1.40</sub> | 55.45× |
| logistic/predict/LogisticRegression | 6.57 ms<br><sub>6.51–6.65</sub> | 14.8 ms<br><sub>14.2–19.7</sub> | 2.25× ~ | 4.26 ms<br><sub>4.22–4.35</sub> | 14.9 ms<br><sub>14.4–15</sub> | 3.49× |
| logistic/predict/RidgeClassifier | 8.17 ms<br><sub>8.16–8.23</sub> | 15.5 ms<br><sub>13–16.6</sub> | 1.90× ~ | 4.73 ms<br><sub>4.7–4.79</sub> | 13 ms<br><sub>13–14</sub> | 2.75× |
| logistic/predict_proba/LogisticRegression | 9.24 ms<br><sub>9.19–9.3</sub> | 16.5 ms<br><sub>15.9–23.5</sub> | 1.79× ~ | 7.51 ms<br><sub>6.89–7.94</sub> | 19.1 ms<br><sub>18.3–19.4</sub> | 2.54× ~ |
| logistic/score/LogisticRegression | 8.43 ms<br><sub>8.38–8.47</sub> | 530 ms<br><sub>528–534</sub> | 62.95× | 6.16 ms<br><sub>6.07–6.29</sub> | 577 ms<br><sub>577–580</sub> | 93.69× |

[Back to contents](#contents)

### models: trees

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| tree/fit/DecisionTreeClassifier | 446 ms<br><sub>444–447</sub> | 2.67 s<br><sub>2.66–2.67</sub> | 5.99× | 147 ms<br><sub>143–155</sub> | 2.70 s<br><sub>2.69–2.71</sub> | 18.33× |
| tree/fit/DecisionTreeClassifier/max_depth_8 | 142 ms<br><sub>142–145</sub> | 1.73 s<br><sub>1.72–1.74</sub> | 12.16× | 52.4 ms<br><sub>50.7–53.3</sub> | 1.73 s<br><sub>1.72–1.76</sub> | 33.08× |
| tree/fit/DecisionTreeRegressor | 987 ms<br><sub>986–989</sub> | 3.17 s<br><sub>3.15–3.18</sub> | 3.21× | 353 ms<br><sub>340–368</sub> | 3.18 s<br><sub>3.17–3.19</sub> | 9.01× |
| tree/fit/DecisionTreeRegressor/cache_hit | 32.3 ms<br><sub>32.1–32.5</sub> |  |  | 24.5 ms<br><sub>24.4–25</sub> |  |  |
| tree/fit/DecisionTreeRegressor/cache_miss | 1.03 s<br><sub>1.03–1.04</sub> |  |  | 384 ms<br><sub>378–402</sub> |  |  |
| tree/fit/DecisionTreeRegressor/max_depth_8 | 133 ms<br><sub>133–135</sub> | 1.23 s<br><sub>1.22–1.23</sub> | 9.20× | 53.1 ms<br><sub>51.1–54.9</sub> | 1.23 s<br><sub>1.22–1.23</sub> | 23.12× |
| tree/fit/DecisionTreeRegressor/max_depth_8/cache_hit | 8.22 ms<br><sub>8.2–8.28</sub> |  |  | 4.44 ms<br><sub>4.4–4.58</sub> |  |  |
| tree/fit/DecisionTreeRegressor/max_depth_8/cache_miss | 141 ms<br><sub>140–143</sub> |  |  | 52.2 ms<br><sub>49.9–55.4</sub> |  |  |
| tree/fit/DecisionTreeRegressor/max_depth_8/cached_buckets | 71.9 ms<br><sub>71.6–74.8</sub> |  |  | 26.7 ms<br><sub>25.9–27.5</sub> |  |  |
| tree/predict/DecisionTreeClassifier | 81 ms<br><sub>80.5–81.6</sub> | 132 ms<br><sub>131–134</sub> | 1.63× | 32.5 ms<br><sub>31.9–32.8</sub> | 131 ms<br><sub>131–136</sub> | 4.04× |
| tree/predict/DecisionTreeRegressor | 97.7 ms<br><sub>97.3–98.3</sub> | 338 ms<br><sub>335–343</sub> | 3.46× | 31.2 ms<br><sub>31–31.5</sub> | 337 ms<br><sub>334–353</sub> | 10.81× |
| tree/predict_proba/DecisionTreeClassifier | 79.6 ms<br><sub>79–80.1</sub> | 123 ms<br><sub>122–125</sub> | 1.54× | 30.7 ms<br><sub>30.5–30.9</sub> | 122 ms<br><sub>122–125</sub> | 3.99× |

[Back to contents](#contents)

### models: forests

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| forest/fit/BaggingClassifier | 2.95 s<br><sub>2.94–2.95</sub> | 14.77 s<br><sub>14.70–14.89</sub> | 5.00× | 1.24 s<br><sub>1.19–1.26</sub> | 6.46 s<br><sub>6.33–6.60</sub> | 5.19× |
| forest/fit/BaggingRegressor | 6.43 s<br><sub>6.42–6.44</sub> | 20.76 s<br><sub>20.61–20.98</sub> | 3.23× | 2.39 s<br><sub>2.38–2.44</sub> | 7.70 s<br><sub>7.54–7.94</sub> | 3.22× |
| forest/fit/RandomForestClassifier | 2.15 s<br><sub>2.13–2.17</sub> | 5.27 s<br><sub>5.23–5.35</sub> | 2.45× | 728 ms<br><sub>722–746</sub> | 2.55 s<br><sub>2.50–2.58</sub> | 3.50× |
| forest/fit/RandomForestClassifier/balanced | 2.20 s<br><sub>2.19–2.21</sub> | 7.05 s<br><sub>7.01–7.15</sub> | 3.20× | 763 ms<br><sub>753–780</sub> | 3.83 s<br><sub>3.78–3.92</sub> | 5.03× |
| forest/fit/RandomForestRegressor | 6.18 s<br><sub>6.12–6.21</sub> | 20.55 s<br><sub>20.36–20.78</sub> | 3.32× | 2.03 s<br><sub>2.02–2.06</sub> | 6.83 s<br><sub>6.78–7.10</sub> | 3.36× |
| forest/predict/RandomForestClassifier | 729 ms<br><sub>727–744</sub> | 1.23 s<br><sub>1.23–1.24</sub> | 1.69× | 226 ms<br><sub>224–229</sub> | 516 ms<br><sub>507–526</sub> | 2.29× |
| forest/predict/RandomForestRegressor | 852 ms<br><sub>838–866</sub> | 2.86 s<br><sub>2.80–2.87</sub> | 3.36× | 262 ms<br><sub>260–265</sub> | 1.03 s<br><sub>1.01–1.03</sub> | 3.93× |
| forest/predict_proba/RandomForestClassifier | 726 ms<br><sub>725–734</sub> | 1.22 s<br><sub>1.22–1.23</sub> | 1.68× | 224 ms<br><sub>223–228</sub> | 507 ms<br><sub>497–517</sub> | 2.26× |

[Back to contents](#contents)

### models: boosting

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| boost/fit/AdaBoostClassifier | 1.63 s<br><sub>1.62–1.63</sub> | 42.59 s<br><sub>41.54–42.86</sub> | 26.18× | 961 ms<br><sub>954–974</sub> | 42.07 s<br><sub>41.47–42.49</sub> | 43.78× |
| boost/fit/GridSearchCV | 2.65 s<br><sub>2.64–2.66</sub> | 45.55 s<br><sub>45.40–45.73</sub> | 17.18× | 1.27 s<br><sub>1.26–1.31</sub> | 19.93 s<br><sub>19.55–20.20</sub> | 15.65× |
| boost/fit/HistGradientBoostingClassifier | 4.68 s<br><sub>4.64–4.73</sub> | 6.63 s<br><sub>6.52–6.66</sub> | 1.42× | 2.28 s<br><sub>2.27–2.29</sub> | 2.81 s<br><sub>2.75–2.85</sub> | 1.23× |
| boost/fit/HistGradientBoostingClassifier/early_stopping | 5.16 s<br><sub>5.13–5.20</sub> | 7.29 s<br><sub>7.26–7.44</sub> | 1.41× | 2.39 s<br><sub>2.38–2.40</sub> | 3.03 s<br><sub>2.97–3.09</sub> | 1.27× |
| boost/fit/HistGradientBoostingRegressor | 3.07 s<br><sub>3.07–3.10</sub> | 4.28 s<br><sub>4.25–4.33</sub> | 1.39× | 1.67 s<br><sub>1.65–1.80</sub> | 1.72 s<br><sub>1.68–1.74</sub> | 1.03× |
| boost/fit/HistGradientBoostingRegressor/categorical | 3.07 s<br><sub>3.06–3.09</sub> | 5.39 s<br><sub>5.33–5.50</sub> | 1.76× | 1.66 s<br><sub>1.63–1.77</sub> | 2.76 s<br><sub>2.73–2.80</sub> | 1.67× |
| boost/predict/HistGradientBoostingRegressor | 1.14 s<br><sub>1.13–1.14</sub> | 2.72 s<br><sub>2.70–2.77</sub> | 2.39× | 360 ms<br><sub>357–384</sub> | 841 ms<br><sub>828–850</sub> | 2.34× |
| boost/predict_proba/HistGradientBoostingClassifier | 1.14 s<br><sub>1.14–1.15</sub> | 2.74 s<br><sub>2.72–2.77</sub> | 2.40× | 370 ms<br><sub>369–376</sub> | 849 ms<br><sub>837–861</sub> | 2.29× |

[Back to contents](#contents)

### models: gradient boosting libraries

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| gbm/fit/LGBMClassifier | 4.66 s<br><sub>4.64–4.72</sub> | 6.03 s<br><sub>6.00–6.13</sub> | 1.29× | 2.42 s<br><sub>2.25–2.53</sub> | 2.15 s<br><sub>2.12–2.16</sub> | **0.89×** ~ |
| gbm/fit/LGBMRegressor | 3.10 s<br><sub>3.10–3.13</sub> | 3.91 s<br><sub>3.88–3.98</sub> | 1.26× | 1.67 s<br><sub>1.65–1.85</sub> | 1.23 s<br><sub>1.21–1.26</sub> | **0.74×** ~ |
| gbm/fit/LGBMRegressor/categorical | 3.05 s<br><sub>3.04–3.06</sub> | 4.00 s<br><sub>3.94–4.03</sub> | 1.31× | 1.62 s<br><sub>1.61–1.63</sub> | 1.34 s<br><sub>1.31–1.36</sub> | **0.82×** |
| gbm/fit/XGBClassifier | 3.70 s<br><sub>3.69–3.75</sub> | 3.78 s<br><sub>3.76–3.92</sub> | 1.02× | 1.62 s<br><sub>1.61–1.78</sub> | 1.63 s<br><sub>1.59–1.81</sub> | 1.01× ~ |
| gbm/fit/XGBRegressor | 2.68 s<br><sub>2.68–2.70</sub> | 3.37 s<br><sub>3.33–3.46</sub> | 1.26× | 1.24 s<br><sub>1.23–1.31</sub> | 1.53 s<br><sub>1.51–1.55</sub> | 1.23× |
| gbm/fit/XGBRegressor/categorical | 2.72 s<br><sub>2.72–2.77</sub> | 4.46 s<br><sub>4.44–4.53</sub> | 1.64× | 1.25 s<br><sub>1.23–1.38</sub> | 2.16 s<br><sub>2.08–2.25</sub> | 1.73× ~ |
| gbm/predict/LGBMRegressor | 1.12 s<br><sub>1.12–1.13</sub> | 3.17 s<br><sub>3.15–3.22</sub> | 2.82× | 354 ms<br><sub>352–357</sub> | 562 ms<br><sub>550–577</sub> | 1.59× |
| gbm/predict/XGBRegressor | 789 ms<br><sub>786–796</sub> | 666 ms<br><sub>659–675</sub> | **0.84×** | 255 ms<br><sub>255–259</sub> | 199 ms<br><sub>197–203</sub> | **0.78×** |
| gbm/predict_proba/LGBMClassifier | 1.13 s<br><sub>1.12–1.13</sub> | 3.16 s<br><sub>3.14–3.22</sub> | 2.81× | 398 ms<br><sub>357–402</sub> | 576 ms<br><sub>570–587</sub> | 1.45× ~ |
| gbm/predict_proba/XGBClassifier | 804 ms<br><sub>801–807</sub> | 672 ms<br><sub>668–681</sub> | **0.84×** | 277 ms<br><sub>265–295</sub> | 203 ms<br><sub>199–208</sub> | **0.73×** ~ |

[Back to contents](#contents)

### CatBoost (`catboost`)

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| fit/CatBoostClassifier | 12.70 s<br><sub>12.60–12.89</sub> | 14.91 s<br><sub>14.82–15.26</sub> | 1.17× | 6.46 s<br><sub>5.52–6.56</sub> | 6.04 s<br><sub>5.87–6.18</sub> | **0.93×** ~ |
| fit/CatBoostRegressor | 17.10 s<br><sub>17.04–17.25</sub> | 30.99 s<br><sub>30.38–31.24</sub> | 1.81× | 6.79 s<br><sub>6.58–6.88</sub> | 10.75 s<br><sub>10.36–10.81</sub> | 1.58× |
| predict/CatBoostRegressor | 54.9 ms<br><sub>54.8–55.2</sub> | 180 ms<br><sub>176–181</sub> | 3.28× | 17.9 ms<br><sub>17.7–18.1</sub> | 150 ms<br><sub>146–153</sub> | 8.38× |
| predict_proba/CatBoostClassifier | 28.5 ms<br><sub>28.3–29.7</sub> | 25.5 ms<br><sub>25.3–25.7</sub> | **0.90×** ~ | 12.9 ms<br><sub>12.6–13.2</sub> | 9.76 ms<br><sub>8.8–12.7</sub> | **0.76×** ~ |

[Back to contents](#contents)

### Hill climbing (`hill`)

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| fit/HillClimbing/neg_root_mean_squared_error | 56.6 ms<br><sub>56.3–57.6</sub> | 12.24 s<br><sub>12.20–12.27</sub> | 216.26× | 43.6 ms<br><sub>41.9–44.5</sub> | 13.05 s<br><sub>12.98–13.12</sub> | 299.50× |
| fit/HillClimbing/roc_auc | 82.90 s<br><sub>82.78–83.06</sub> | 233.44 s<br><sub>232.63–234.21</sub> | 2.82× | 32.03 s<br><sub>31.08–32.64</sub> | 247.96 s<br><sub>239.02–248.84</sub> | 7.74× |
| predict/HillClimbing | 6.02 ms<br><sub>5.98–6.21</sub> | 1.34 ms<br><sub>1.33–1.41</sub> | **0.22×** ~ | 5.67 ms<br><sub>5.65–5.85</sub> | 1.33 ms<br><sub>1.27–2.13</sub> | **0.24×** ~ |

[Back to contents](#contents)

### Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers (`features`)

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| chart/DecisionBoundaryDisplay | 2.42 ms<br><sub>2.4–2.45</sub> | 70.1 ms<br><sub>69.5–75.5</sub> | 28.99× ~ | 2.58 ms<br><sub>2.55–2.61</sub> | 70 ms<br><sub>69–133</sub> | 27.19× ~ |
| chart/LearningCurveDisplay | 29.8 µs<br><sub>29.7–30</sub> | 37.2 ms<br><sub>36.8–40.7</sub> | 1246.41× ~ | 33.5 µs<br><sub>33.4–34.2</sub> | 37.3 ms<br><sub>36.8–42.7</sub> | 1113.54× ~ |
| chart/beeswarm | 6.94 ms<br><sub>6.89–7</sub> |  |  | 7.34 ms<br><sub>7.29–7.37</sub> |  |  |
| chart/scree_plot | 389 µs<br><sub>387–392</sub> |  |  | 474 µs<br><sub>470–484</sub> |  |  |
| fit/CategoricalNB | 154 ms<br><sub>152–155</sub> | 2.09 s<br><sub>2.08–2.11</sub> | 13.63× | 58.4 ms<br><sub>57–61.2</sub> | 2.07 s<br><sub>2.06–2.08</sub> | 35.52× |
| fit/GaussianNB | 53.3 ms<br><sub>52.8–53.7</sub> | 725 ms<br><sub>720–729</sub> | 13.61× | 25.3 ms<br><sub>24.6–26</sub> | 718 ms<br><sub>716–720</sub> | 28.39× |
| fit/HistGradientBoostingRegressor/monotonic_cst | 490 ms<br><sub>488–498</sub> | 703 ms<br><sub>694–784</sub> | 1.43× ~ | 456 ms<br><sub>455–465</sub> | 348 ms<br><sub>345–370</sub> | **0.76×** |
| fit/LGBMRanker | 6.08 s<br><sub>6.07–6.10</sub> | 2.52 s<br><sub>2.49–2.58</sub> | **0.41×** | 1.91 s<br><sub>1.89–1.93</sub> | 690 ms<br><sub>676–700</sub> | **0.36×** |
| fit/LGBMRegressor/dart | 1.36 s<br><sub>1.36–1.37</sub> | 2.78 s<br><sub>2.77–2.84</sub> | 2.05× | 752 ms<br><sub>746–762</sub> | 725 ms<br><sub>710–815</sub> | **0.96×** ~ |
| fit/LGBMRegressor/goss | 673 ms<br><sub>673–674</sub> | 874 ms<br><sub>870–886</sub> | 1.30× | 516 ms<br><sub>511–518</sub> | 274 ms<br><sub>270–294</sub> | **0.53×** |
| fit/LGBMRegressor/interaction_constraints | 440 ms<br><sub>438–444</sub> | 619 ms<br><sub>616–625</sub> | 1.41× | 357 ms<br><sub>356–360</sub> | 218 ms<br><sub>214–275</sub> | **0.61×** ~ |
| fit/LGBMRegressor/rf | 565 ms<br><sub>563–570</sub> | 754 ms<br><sub>746–775</sub> | 1.33× | 491 ms<br><sub>490–515</sub> | 246 ms<br><sub>243–265</sub> | **0.50×** |
| fit/PCA | 22.7 ms<br><sub>22.6–22.9</sub> | 16.6 ms<br><sub>16.5–16.7</sub> | **0.73×** | 14.4 ms<br><sub>14.2–14.5</sub> | 16.6 ms<br><sub>16.5–16.8</sub> | 1.15× |
| fit/PCA/randomized | 887 ms<br><sub>885–890</sub> | 818 ms<br><sub>816–825</sub> | **0.92×** | 916 ms<br><sub>903–922</sub> | 1.13 s<br><sub>1.11–1.17</sub> | 1.24× |
| fit/RandomForestRegressor/warm_start | 866 ms<br><sub>865–868</sub> | 2.71 s<br><sub>2.70–2.71</sub> | 3.12× | 293 ms<br><sub>282–309</sub> | 855 ms<br><sub>824–865</sub> | 2.92× |
| fit/RandomizedSearchCV | 294 ms<br><sub>293–300</sub> | 3.28 s<br><sub>3.25–3.33</sub> | 11.14× | 107 ms<br><sub>107–108</sub> | 1.31 s<br><sub>1.29–1.32</sub> | 12.19× |
| fit/XGBRanker | 5.50 s<br><sub>5.48–5.52</sub> | 5.49 s<br><sub>5.43–5.62</sub> | **1.00×** | 1.63 s<br><sub>1.59–1.67</sub> | 1.43 s<br><sub>1.38–1.59</sub> | **0.87×** ~ |
| fit/XGBRegressor/dart | 1.89 s<br><sub>1.89–1.89</sub> | 5.85 s<br><sub>5.80–5.94</sub> | 3.09× | 797 ms<br><sub>786–855</sub> | 1.76 s<br><sub>1.64–1.90</sub> | 2.21× ~ |
| fit/XGBRegressor/monotone_constraints | 494 ms<br><sub>493–496</sub> | 564 ms<br><sub>558–570</sub> | 1.14× | 267 ms<br><sub>262–271</sub> | 196 ms<br><sub>194–210</sub> | **0.73×** |
| fit_resample/RandomOverSampler | 40.5 ms<br><sub>40.2–41</sub> | 1.42 s<br><sub>1.41–1.43</sub> | 34.98× | 27.2 ms<br><sub>26.6–28.2</sub> | 1.43 s<br><sub>1.40–1.44</sub> | 52.40× |
| fit_resample/RandomUnderSampler | 48 ms<br><sub>47.8–48.4</sub> | 1.72 s<br><sub>1.72–1.73</sub> | 35.88× | 37.8 ms<br><sub>37.5–38</sub> | 1.72 s<br><sub>1.71–1.72</sub> | 45.50× |
| learning_curve | 304 ms<br><sub>303–312</sub> | 1.92 s<br><sub>1.91–1.95</sub> | 6.32× | 95.5 ms<br><sub>93.8–96.8</sub> | 667 ms<br><sub>641–701</sub> | 6.99× |
| metric/ndcg_score | 15 ms<br><sub>14.9–15</sub> | 38 ms<br><sub>37.6–42.5</sub> | 2.54× ~ | 14.7 ms<br><sub>14.7–14.8</sub> | 37.7 ms<br><sub>37.5–41.5</sub> | 2.56× ~ |
| permutation_importance | 1.87 s<br><sub>1.87–1.88</sub> | 4.42 s<br><sub>4.38–4.47</sub> | 2.36× | 573 ms<br><sub>571–577</sub> | 1.42 s<br><sub>1.39–1.46</sub> | 2.48× |
| predict/LGBMRanker | 173 ms<br><sub>172–176</sub> | 398 ms<br><sub>396–400</sub> | 2.30× | 53.5 ms<br><sub>53.3–54.7</sub> | 72.1 ms<br><sub>71–72.7</sub> | 1.35× |
| predict/XGBRanker | 125 ms<br><sub>125–125</sub> | 108 ms<br><sub>107–110</sub> | **0.86×** | 39.9 ms<br><sub>39–40.2</sub> | 28.8 ms<br><sub>27.5–38.6</sub> | **0.72×** ~ |
| predict_proba/CategoricalNB | 119 ms<br><sub>119–120</sub> | 614 ms<br><sub>612–619</sub> | 5.15× | 43.9 ms<br><sub>42.4–46.9</sub> | 613 ms<br><sub>610–616</sub> | 13.94× ~ |
| predict_proba/GaussianNB | 45.1 ms<br><sub>45–45.6</sub> | 104 ms<br><sub>103–107</sub> | 2.30× | 18.6 ms<br><sub>18.5–19.3</sub> | 104 ms<br><sub>104–108</sub> | 5.60× |
| shap/LGBMRegressor | 4.15 s<br><sub>4.14–4.18</sub> | 3.28 s<br><sub>3.26–3.32</sub> | **0.79×** | 1.07 s<br><sub>1.06–1.07</sub> | 868 ms<br><sub>849–900</sub> | **0.81×** |
| shap/LinearExplainer | 20 ms<br><sub>19.8–20.2</sub> |  |  | 14.8 ms<br><sub>14.7–14.9</sub> |  |  |
| shap/XGBRegressor | 6.96 s<br><sub>6.86–7.05</sub> | 3.00 s<br><sub>2.98–3.03</sub> | **0.43×** | 1.80 s<br><sub>1.79–1.80</sub> | 737 ms<br><sub>723–999</sub> | **0.41×** ~ |
| skops/HistGradientBoostingRegressor | 13.9 ms<br><sub>5.56–14.5</sub> | 16.3 ms<br><sub>16.1–16.6</sub> | 1.18× ~ | 21.6 ms<br><sub>18.2–24.2</sub> | 16.3 ms<br><sub>16.2–16.9</sub> | **0.75×** ~ |
| skops/RandomForestRegressor | 181 ms<br><sub>175–289</sub> | 140 ms<br><sub>136–144</sub> | **0.77×** ~ | 187 ms<br><sub>177–190</sub> | 139 ms<br><sub>135–142</sub> | **0.75×** |
| split/GroupKFold | 75.2 ms<br><sub>75–76.4</sub> | 25.9 ms<br><sub>25.7–27.1</sub> | **0.34×** ~ | 66.9 ms<br><sub>65.5–71</sub> | 26 ms<br><sub>25.7–26.2</sub> | **0.39×** |
| split/RepeatedKFold | 47.3 ms<br><sub>47.1–47.6</sub> | 60.2 ms<br><sub>59.9–61</sub> | 1.27× | 49.7 ms<br><sub>49.5–50</sub> | 61.2 ms<br><sub>60.3–68.8</sub> | 1.23× ~ |
| split/ShuffleSplit | 29.4 ms<br><sub>29.4–29.9</sub> | 43.5 ms<br><sub>43.2–45</sub> | 1.48× | 30.7 ms<br><sub>30.5–31</sub> | 43.4 ms<br><sub>43.2–43.8</sub> | 1.42× |
| split/TimeSeriesSplit | 277 µs<br><sub>274–283</sub> | 215 µs<br><sub>213–454</sub> | **0.78×** ~ | 279 µs<br><sub>276–295</sub> | 215 µs<br><sub>208–238</sub> | **0.77×** ~ |
| transform/PCA | 38.5 ms<br><sub>38.5–39.3</sub> | 14.3 ms<br><sub>14.3–14.8</sub> | **0.37×** | 43.5 ms<br><sub>43.2–46</sub> | 20.8 ms<br><sub>20.6–21.2</sub> | **0.48×** |
| validation_curve | 199 ms<br><sub>198–201</sub> | 1.79 s<br><sub>1.77–1.81</sub> | 8.99× | 71.4 ms<br><sub>70.6–73.1</sub> | 775 ms<br><sub>715–793</sub> | 10.85× ~ |

[Back to contents](#contents)

## Data

In the transformer table, `cached/fit` reads the stats that `read_csv` cached (rusmlai only). The other rows start from a table with no stats, as scikit-learn does.

### Reading, tables and splits (`dataset`)

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| cached/try_categorical_stats | 0.0214 µs<br><sub>0.0214–0.0216</sub> |  |  | 0.0223 µs<br><sub>0.0221–0.0229</sub> |  |  |
| cached/try_numeric_stats | 0.0228 µs<br><sub>0.0228–0.023</sub> |  |  | 0.0226 µs<br><sub>0.0225–0.0232</sub> |  |  |
| columns | 0.265 µs<br><sub>0.264–0.266</sub> | 8.77 µs<br><sub>8.68–10.9</sub> | 33.13× ~ | 0.25 µs<br><sub>0.249–0.259</sub> | 9.05 µs<br><sub>8.72–14.3</sub> | 36.26× ~ |
| csv_parse | 224 ms<br><sub>222–228</sub> | 149 ms<br><sub>149–154</sub> | **0.67×** | 62.6 ms<br><sub>61.1–64.9</sub> | 39.9 ms<br><sub>39.3–40.6</sub> | **0.64×** |
| drop/1_col | 2.26 µs<br><sub>2.25–2.29</sub> | 233 µs<br><sub>223–258</sub> | 103.02× ~ | 2.41 µs<br><sub>2.37–2.49</sub> | 247 µs<br><sub>216–284</sub> | 102.52× ~ |
| dtypes | 0.433 µs<br><sub>0.431–0.443</sub> | 14.1 µs<br><sub>12.7–20.7</sub> | 32.70× ~ | 0.465 µs<br><sub>0.462–0.481</sub> | 15.6 µs<br><sub>14.1–22.6</sub> | 33.54× ~ |
| information_gain/numeric_target | 306 ms<br><sub>304–311</sub> | 54.62 s<br><sub>54.45–54.78</sub> | 178.51× | 207 ms<br><sub>193–212</sub> | 55.13 s<br><sub>54.32–55.31</sub> | 266.96× |
| information_gain/text_target | 221 ms<br><sub>220–225</sub> | 27.51 s<br><sub>27.43–27.53</sub> | 124.51× | 125 ms<br><sub>122–128</sub> | 27.69 s<br><sub>27.09–27.76</sub> | 221.85× |
| read_csv/cold | 525 ms<br><sub>520–538</sub> | 410 ms<br><sub>407–419</sub> | **0.78×** | 139 ms<br><sub>138–142</sub> | 285 ms<br><sub>281–291</sub> | 2.05× |
| read_csv/warm | 429 ms<br><sub>420–441</sub> | 153 ms<br><sub>152–158</sub> | **0.36×** | 99 ms<br><sub>97.2–102</sub> | 44 ms<br><sub>43.2–45</sub> | **0.44×** |
| role | 0.0214 µs<br><sub>0.0213–0.0215</sub> |  |  | 0.0209 µs<br><sub>0.0209–0.0212</sub> |  |  |
| select/2_cols | 0.353 µs<br><sub>0.352–0.354</sub> | 253 µs<br><sub>234–380</sub> | 717.93× ~ | 0.388 µs<br><sub>0.384–0.406</sub> | 268 µs<br><sub>255–340</sub> | 691.65× ~ |
| set_role | 0.0878 µs<br><sub>0.0876–0.0881</sub> |  |  | 0.0922 µs<br><sub>0.0918–0.0951</sub> |  |  |
| to_list | 1.7 ms<br><sub>1.69–1.73</sub> | 12.5 ms<br><sub>11.3–13.4</sub> | 7.38× ~ | 1.71 ms<br><sub>1.7–1.73</sub> | 12.6 ms<br><sub>11.3–13.9</sub> | 7.39× ~ |
| try_categorical_stats | 9.61 ms<br><sub>9.57–9.68</sub> | 12.8 ms<br><sub>12.7–13.1</sub> | 1.33× | 3.15 ms<br><sub>3.1–3.29</sub> | 12.3 ms<br><sub>12.1–12.6</sub> | 3.90× |
| try_numeric_stats | 6.13 ms<br><sub>6.03–6.14</sub> | 17.9 ms<br><sub>17.7–18.9</sub> | 2.92× ~ | 6.52 ms<br><sub>6.47–6.6</sub> | 17.9 ms<br><sub>17.9–18.2</sub> | 2.75× |
| try_stats | 6.13 ms<br><sub>6.04–6.17</sub> | 17.9 ms<br><sub>17.8–18.1</sub> | 2.91× | 6.5 ms<br><sub>6.43–6.61</sub> | 18 ms<br><sub>17.9–18.2</sub> | 2.77× |
| io/read_csv/tsv | 541 ms<br><sub>531–546</sub> | 414 ms<br><sub>413–416</sub> | **0.77×** | 143 ms<br><sub>140–145</sub> | 296 ms<br><sub>287–303</sub> | 2.07× |
| io/read_csv/tsv/warm | 438 ms<br><sub>433–444</sub> | 153 ms<br><sub>151–155</sub> | **0.35×** | 102 ms<br><sub>100–104</sub> | 43 ms<br><sub>42.1–44.2</sub> | **0.42×** |
| io/read_excel | 4.47 s<br><sub>4.36–4.48</sub> | 48.22 s<br><sub>47.90–48.49</sub> | 10.79× | 4.49 s<br><sub>4.36–4.57</sub> | 47.10 s<br><sub>46.77–48.48</sub> | 10.49× |
| io/read_excel/named_sheet | 4.47 s<br><sub>4.46–4.49</sub> | 48.14 s<br><sub>47.87–48.51</sub> | 10.76× | 4.38 s<br><sub>4.32–4.44</sub> | 47.56 s<br><sub>46.98–48.66</sub> | 10.86× |
| io/read_parquet | 123 ms<br><sub>123–124</sub> | 339 ms<br><sub>337–347</sub> | 2.75× | 52 ms<br><sub>51.4–52.8</sub> | 273 ms<br><sub>268–287</sub> | 5.24× |
| io/read_parquet/warm | 16.7 ms<br><sub>16.6–16.8</sub> | 89.9 ms<br><sub>89.5–91.2</sub> | 5.37× | 12.2 ms<br><sub>11.7–12.6</sub> | 34.4 ms<br><sub>33.4–35</sub> | 2.83× |
| io/read_sql | 1.39 s<br><sub>1.38–1.40</sub> | 2.17 s<br><sub>2.17–2.20</sub> | 1.57× | 1.35 s<br><sub>1.32–1.36</sub> | 2.20 s<br><sub>2.20–2.29</sub> | 1.63× |
| io/to_csv | 230 ms<br><sub>227–234</sub> | 1.94 s<br><sub>1.94–1.95</sub> | 8.44× | 102 ms<br><sub>100–106</sub> | 1.97 s<br><sub>1.90–1.98</sub> | 19.25× |
| io/to_csv/tsv | 232 ms<br><sub>230–235</sub> | 1.95 s<br><sub>1.94–1.96</sub> | 8.38× | 103 ms<br><sub>102–106</sub> | 1.97 s<br><sub>1.90–1.99</sub> | 19.11× |
| split/train_test_split | 42.8 ms<br><sub>42.6–43.1</sub> | 129 ms<br><sub>127–180</sub> | 3.02× ~ | 48 ms<br><sub>47.6–48.5</sub> | 121 ms<br><sub>119–130</sub> | 2.53× |
| split/train_test_split/stratify | 77 ms<br><sub>76.8–77.6</sub> | 642 ms<br><sub>635–654</sub> | 8.34× | 76.8 ms<br><sub>75.7–77.7</sub> | 639 ms<br><sub>629–648</sub> | 8.32× |
| table/cached/describe | 40.7 µs<br><sub>40.6–40.9</sub> |  |  | 40.1 µs<br><sub>40–41</sub> |  |  |
| table/cached/info | 45 µs<br><sub>44.9–46.4</sub> |  |  | 47.2 µs<br><sub>47–47.3</sub> |  |  |
| table/cached/metadata | 127 µs<br><sub>126–128</sub> |  |  | 124 µs<br><sub>123–125</sub> |  |  |
| table/describe | 108 ms<br><sub>108–109</sub> | 81.2 ms<br><sub>80.8–81.8</sub> | **0.75×** | 41.5 ms<br><sub>41–41.9</sub> | 81.2 ms<br><sub>80.9–82.1</sub> | 1.95× |
| table/info | 108 ms<br><sub>108–109</sub> | 7.35 ms<br><sub>7.23–7.71</sub> | **0.07×** ~ | 41.2 ms<br><sub>40.4–41.6</sub> | 7.42 ms<br><sub>7.24–8</sub> | **0.18×** ~ |
| table/metadata | 108 ms<br><sub>108–109</sub> | 254 ms<br><sub>253–261</sub> | 2.35× | 41.5 ms<br><sub>41.2–42.4</sub> | 245 ms<br><sub>244–251</sub> | 5.90× |

[Back to contents](#contents)

### Column stats (`metadata`)

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| after_transform/1_col | 6.35 ms<br><sub>6.32–6.41</sub> |  |  | 6.77 ms<br><sub>6.74–6.9</sub> |  |  |
| after_transform/all_cols | 106 ms<br><sub>106–107</sub> |  |  | 41.5 ms<br><sub>40.9–42</sub> |  |  |
| dto/from | 0.83 µs<br><sub>0.432–1.1</sub> |  |  | 0.611 µs<br><sub>0.424–1.11</sub> |  |  |
| dto/to | 1.74 µs<br><sub>1.72–1.74</sub> |  |  | 1.87 µs<br><sub>1.77–1.89</sub> |  |  |
| load/cold | 107 ms<br><sub>106–108</sub> |  |  | 42.3 ms<br><sub>40.9–42.5</sub> |  |  |
| load/warm | 21.2 µs<br><sub>21.2–21.6</sub> |  |  | 23 µs<br><sub>22.9–23.1</sub> |  |  |
| new/10000 | 2.65 ms<br><sub>2.58–3.86</sub> | 14.4 ms<br><sub>14.3–14.5</sub> | 5.43× ~ | 1.67 ms<br><sub>1.64–1.71</sub> | 14.4 ms<br><sub>14.3–14.6</sub> | 8.61× |
| new/100000 | 17.7 ms<br><sub>17.5–17.9</sub> | 48.4 ms<br><sub>48.1–48.7</sub> | 2.74× | 6.58 ms<br><sub>6.52–6.61</sub> | 48.8 ms<br><sub>48.2–50</sub> | 7.43× |
| new/630000 | 106 ms<br><sub>106–107</sub> | 244 ms<br><sub>243–246</sub> | 2.30× | 42.3 ms<br><sub>41.3–42.4</sub> | 249 ms<br><sub>248–252</sub> | 5.88× |
| select/2_cols | 0.183 µs<br><sub>0.183–0.184</sub> |  |  | 0.197 µs<br><sub>0.195–0.198</sub> |  |  |
| stats/categorical/course | 9.64 ms<br><sub>9.61–9.73</sub> | 12.7 ms<br><sub>12.6–13</sub> | 1.32× | 3.26 ms<br><sub>3.2–3.32</sub> | 12.6 ms<br><sub>12.5–13.4</sub> | 3.87× |
| stats/categorical/exam_difficulty | 10.2 ms<br><sub>10.2–10.3</sub> | 9.01 ms<br><sub>8.91–9.23</sub> | **0.88×** | 3.43 ms<br><sub>3.36–3.47</sub> | 8.74 ms<br><sub>8.56–8.83</sub> | 2.55× |
| stats/categorical/facility_rating | 9.66 ms<br><sub>9.59–9.77</sub> | 12.6 ms<br><sub>12.4–13</sub> | 1.30× | 3.33 ms<br><sub>3.25–3.43</sub> | 12.4 ms<br><sub>12.2–12.6</sub> | 3.72× |
| stats/categorical/gender | 7.63 ms<br><sub>7.58–7.74</sub> | 10.6 ms<br><sub>10.2–10.7</sub> | 1.39× | 2.97 ms<br><sub>2.95–3.03</sub> | 10.4 ms<br><sub>10.1–10.7</sub> | 3.51× |
| stats/categorical/internet_access | 8.56 ms<br><sub>8.49–8.61</sub> | 8.63 ms<br><sub>8.28–9.04</sub> | 1.01× ~ | 3.14 ms<br><sub>3.12–3.36</sub> | 8.29 ms<br><sub>8.04–8.62</sub> | 2.64× |
| stats/categorical/sleep_quality | 7.73 ms<br><sub>7.69–7.82</sub> | 10.7 ms<br><sub>10.3–10.9</sub> | 1.38× ~ | 3.03 ms<br><sub>3.01–3.11</sub> | 10.5 ms<br><sub>10.1–10.8</sub> | 3.45× |
| stats/categorical/study_method | 11.2 ms<br><sub>11.1–11.3</sub> | 11.5 ms<br><sub>11.4–11.7</sub> | 1.03× | 3.66 ms<br><sub>3.6–3.8</sub> | 11.4 ms<br><sub>11.1–12.1</sub> | 3.13× |
| stats/numeric/age | 11.8 ms<br><sub>11.7–12</sub> | 15.8 ms<br><sub>15.7–16.1</sub> | 1.34× | 10.4 ms<br><sub>10.3–10.5</sub> | 16 ms<br><sub>15.9–16.1</sub> | 1.54× |
| stats/numeric/class_attendance | 6.24 ms<br><sub>6.19–6.29</sub> | 18.6 ms<br><sub>18.4–19.5</sub> | 2.99× ~ | 6.62 ms<br><sub>6.58–6.75</sub> | 18.3 ms<br><sub>18.3–18.9</sub> | 2.77× |
| stats/numeric/exam_score | 6.24 ms<br><sub>6.19–6.32</sub> | 18 ms<br><sub>17.8–18.6</sub> | 2.88× | 6.64 ms<br><sub>6.61–6.66</sub> | 18 ms<br><sub>17.9–18.3</sub> | 2.70× |
| stats/numeric/id | 10.9 ms<br><sub>10.8–11</sub> | 16 ms<br><sub>15.9–16.5</sub> | 1.47× | 10.4 ms<br><sub>10.3–10.4</sub> | 16.1 ms<br><sub>15.9–16.4</sub> | 1.55× |
| stats/numeric/sleep_hours | 6.07 ms<br><sub>6.02–6.11</sub> | 18.6 ms<br><sub>18.4–19</sub> | 3.06× | 6.47 ms<br><sub>6.44–6.5</sub> | 18.7 ms<br><sub>18.5–23</sub> | 2.89× ~ |
| stats/numeric/study_hours | 6.26 ms<br><sub>6.19–6.36</sub> | 18.6 ms<br><sub>18.5–18.7</sub> | 2.97× | 6.68 ms<br><sub>6.59–6.71</sub> | 18.6 ms<br><sub>18.5–18.8</sub> | 2.78× |
| stats/expr/group_by_len | 12.2 ms<br><sub>12.1–12.4</sub> | 13.3 ms<br><sub>13.1–13.5</sub> | 1.09× | 4.31 ms<br><sub>4.3–4.45</sub> | 13.4 ms<br><sub>13.1–13.7</sub> | 3.09× |
| stats/expr/max | 328 µs<br><sub>325–334</sub> | 453 µs<br><sub>440–479</sub> | 1.38× ~ | 110 µs<br><sub>108–113</sub> | 458 µs<br><sub>453–533</sub> | 4.16× ~ |
| stats/expr/mean | 148 µs<br><sub>146–154</sub> | 504 µs<br><sub>491–566</sub> | 3.40× ~ | 157 µs<br><sub>156–158</sub> | 503 µs<br><sub>495–570</sub> | 3.21× ~ |
| stats/expr/median | 2.46 ms<br><sub>2.45–2.49</sub> | 7.97 ms<br><sub>7.89–8.11</sub> | 3.24× | 2.57 ms<br><sub>2.55–2.63</sub> | 7.99 ms<br><sub>7.92–8.29</sub> | 3.11× |
| stats/expr/median+q25+q75 | 7.49 ms<br><sub>7.45–7.58</sub> | 9.44 ms<br><sub>9.4–9.58</sub> | 1.26× | 5.05 ms<br><sub>4.72–5.14</sub> | 9.55 ms<br><sub>9.48–9.74</sub> | 1.89× |
| stats/expr/min | 327 µs<br><sub>326–331</sub> | 458 µs<br><sub>441–525</sub> | 1.40× ~ | 109 µs<br><sub>107–115</sub> | 462 µs<br><sub>454–535</sub> | 4.24× ~ |
| stats/expr/q25 | 3.13 ms<br><sub>3.11–3.16</sub> | 6.23 ms<br><sub>6.16–6.39</sub> | 1.99× | 3.28 ms<br><sub>3.18–3.35</sub> | 6.28 ms<br><sub>6.25–6.38</sub> | 1.91× |
| stats/expr/sort | 5.61 ms<br><sub>5.6–6.21</sub> | 18.4 ms<br><sub>18.3–18.9</sub> | 3.28× ~ | 3.67 ms<br><sub>3.58–3.76</sub> | 17.7 ms<br><sub>17.6–19</sub> | 4.82× |
| stats/expr/std | 1.51 ms<br><sub>1.5–1.55</sub> | 2.89 ms<br><sub>2.83–3.29</sub> | 1.91× ~ | 1.52 ms<br><sub>1.52–1.55</sub> | 2.88 ms<br><sub>2.85–2.97</sub> | 1.89× |
| stats/expr/value_counts/parallel=false | 9.2 ms<br><sub>9.14–9.36</sub> | 11.4 ms<br><sub>11.3–11.7</sub> | 1.24× | 9.9 ms<br><sub>9.85–9.95</sub> | 11.2 ms<br><sub>11.1–11.4</sub> | 1.13× |
| stats/expr/value_counts/parallel=true | 9.21 ms<br><sub>9.16–9.24</sub> | 11.4 ms<br><sub>11.3–11.9</sub> | 1.24× ~ | 8.06 ms<br><sub>7.89–8.29</sub> | 11.2 ms<br><sub>11.1–11.7</sub> | 1.39× |
| stats/expr/var | 1.51 ms<br><sub>1.5–1.56</sub> | 2.84 ms<br><sub>2.78–3.28</sub> | 1.88× ~ | 1.52 ms<br><sub>1.51–1.54</sub> | 2.84 ms<br><sub>2.79–2.99</sub> | 1.86× |

[Back to contents](#contents)

### pandas methods (`clean`)

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| assign | 459 µs<br><sub>456–468</sub> | 741 µs<br><sub>677–893</sub> | 1.61× ~ | 459 µs<br><sub>455–467</sub> | 707 µs<br><sub>665–866</sub> | 1.54× ~ |
| astype | 630 µs<br><sub>625–650</sub> | 1.4 ms<br><sub>1.35–1.54</sub> | 2.22× ~ | 619 µs<br><sub>610–642</sub> | 1.42 ms<br><sub>1.32–1.53</sub> | 2.29× ~ |
| bfill | 896 µs<br><sub>892–906</sub> | 7.2 ms<br><sub>7.13–7.33</sub> | 8.04× | 898 µs<br><sub>888–910</sub> | 8.39 ms<br><sub>8.31–8.88</sub> | 9.35× |
| clip | 12.6 ms<br><sub>12.5–14.3</sub> | 13.8 ms<br><sub>13.6–15.3</sub> | 1.10× ~ | 8.41 ms<br><sub>8.26–8.59</sub> | 23.9 ms<br><sub>23.6–24.4</sub> | 2.84× |
| concat | 1.91 ms<br><sub>1.89–1.91</sub> | 11.1 ms<br><sub>11–12.3</sub> | 5.84× ~ | 2.03 ms<br><sub>1.95–2.06</sub> | 8.88 ms<br><sub>8.71–9.19</sub> | 4.38× |
| corr | 59.3 ms<br><sub>58.9–60.2</sub> | 50.5 ms<br><sub>50.4–53</sub> | **0.85×** ~ | 28.7 ms<br><sub>28.2–29.1</sub> | 50.4 ms<br><sub>50.3–51.1</sub> | 1.76× |
| count | 1.2 ms<br><sub>1.19–1.22</sub> | 5.2 ms<br><sub>5.1–7.18</sub> | 4.32× ~ | 753 µs<br><sub>745–760</sub> | 4.98 ms<br><sub>4.94–5.05</sub> | 6.61× |
| diff | 12 ms<br><sub>12–12.1</sub> | 3.77 ms<br><sub>3.72–4.12</sub> | **0.31×** ~ | 7.96 ms<br><sub>7.8–8.07</sub> | 3.75 ms<br><sub>3.66–3.94</sub> | **0.47×** |
| drop_duplicates | 14.8 ms<br><sub>14.8–15</sub> | 37.2 ms<br><sub>36.9–38</sub> | 2.51× | 11 ms<br><sub>10.7–11.2</sub> | 37.9 ms<br><sub>37.7–38.1</sub> | 3.44× |
| dropna | 2.78 ms<br><sub>2.76–2.83</sub> | 3.89 ms<br><sub>3.81–4.01</sub> | 1.40× ~ | 2.22 ms<br><sub>2.17–2.39</sub> | 3.53 ms<br><sub>3.46–3.98</sub> | 1.59× ~ |
| ffill | 899 µs<br><sub>894–911</sub> | 7.3 ms<br><sub>7.19–7.42</sub> | 8.12× | 893 µs<br><sub>886–923</sub> | 8.04 ms<br><sub>7.92–8.31</sub> | 9.00× |
| fillna | 114 µs<br><sub>113–119</sub> | 302 µs<br><sub>287–498</sub> | 2.65× ~ | 115 µs<br><sub>115–122</sub> | 349 µs<br><sub>333–612</sub> | 3.03× ~ |
| get_dummies | 13 ms<br><sub>13–13.3</sub> | 18.8 ms<br><sub>18.7–19</sub> | 1.45× | 9.03 ms<br><sub>8.72–9.34</sub> | 19.4 ms<br><sub>19.2–19.6</sub> | 2.15× |
| groupby | 20.6 ms<br><sub>20.5–20.8</sub> | 42 ms<br><sub>41.7–43.1</sub> | 2.04× | 13.6 ms<br><sub>13.4–14.8</sub> | 43.7 ms<br><sub>43.4–44.5</sub> | 3.20× ~ |
| iloc | 77.9 µs<br><sub>77.7–79.3</sub> | 25.9 µs<br><sub>24.8–40.8</sub> | **0.33×** ~ | 95.6 µs<br><sub>92.8–103</sub> | 24.3 µs<br><sub>23.2–30.7</sub> | **0.25×** ~ |
| isna | 1.21 ms<br><sub>1.21–1.23</sub> | 1.51 ms<br><sub>1.49–1.57</sub> | 1.24× ~ | 738 µs<br><sub>733–754</sub> | 1.37 ms<br><sub>1.36–1.39</sub> | 1.86× |
| max | 3.7 ms<br><sub>3.68–3.73</sub> | 3.69 ms<br><sub>3.66–3.78</sub> | **1.00×** | 1.52 ms<br><sub>1.5–1.54</sub> | 3.53 ms<br><sub>3.5–3.62</sub> | 2.33× |
| mean | 19.7 ms<br><sub>19.6–20.3</sub> | 4.35 ms<br><sub>4.29–4.48</sub> | **0.22×** | 20 ms<br><sub>19.8–20.2</sub> | 4.11 ms<br><sub>4.07–4.29</sub> | **0.21×** |
| median | 13.9 ms<br><sub>13.9–14.2</sub> | 34.2 ms<br><sub>34.1–34.8</sub> | 2.47× | 9.41 ms<br><sub>9.15–9.6</sub> | 34.7 ms<br><sub>34.5–34.9</sub> | 3.69× |
| melt | 2.19 ms<br><sub>2.15–2.2</sub> | 15.4 ms<br><sub>15.2–16.7</sub> | 7.03× ~ | 5.93 ms<br><sub>5.76–6.04</sub> | 14.7 ms<br><sub>14.6–15.2</sub> | 2.48× |
| merge | 25.5 ms<br><sub>25.5–25.7</sub> | 55.2 ms<br><sub>54.6–56.3</sub> | 2.16× | 18.3 ms<br><sub>18.1–18.7</sub> | 54.5 ms<br><sub>53.8–56.9</sub> | 2.97× |
| min | 3.71 ms<br><sub>3.68–3.75</sub> | 3.77 ms<br><sub>3.67–4.07</sub> | 1.02× ~ | 1.51 ms<br><sub>1.49–1.52</sub> | 3.57 ms<br><sub>3.49–4.23</sub> | 2.36× ~ |
| nlargest | 18.3 ms<br><sub>18.2–18.5</sub> | 13.2 ms<br><sub>13.1–13.6</sub> | **0.72×** | 16 ms<br><sub>15.7–16.6</sub> | 12.9 ms<br><sub>12.8–13.8</sub> | **0.81×** |
| notna | 1.23 ms<br><sub>1.22–1.27</sub> | 2.47 ms<br><sub>2.45–2.54</sub> | 2.01× | 802 µs<br><sub>791–845</sub> | 2.33 ms<br><sub>2.28–2.53</sub> | 2.90× ~ |
| nsmallest | 18.3 ms<br><sub>18.2–18.5</sub> | 11.2 ms<br><sub>10.8–11.6</sub> | **0.61×** ~ | 15.7 ms<br><sub>15.4–16.1</sub> | 10.9 ms<br><sub>10.7–12.1</sub> | **0.69×** ~ |
| nunique | 66.3 ms<br><sub>66.2–66.8</sub> | 86.5 ms<br><sub>85.9–87.7</sub> | 1.30× | 23.9 ms<br><sub>23.5–24</sub> | 80.5 ms<br><sub>80.1–81.4</sub> | 3.37× |
| pivot_table | 30 ms<br><sub>29.9–30.5</sub> | 41.6 ms<br><sub>41.4–42.2</sub> | 1.39× | 18.1 ms<br><sub>17.4–18.6</sub> | 42.1 ms<br><sub>41.7–44</sub> | 2.33× |
| quantile | 16.8 ms<br><sub>16.8–17.1</sub> | 31.2 ms<br><sub>31.1–31.9</sub> | 1.85× | 10.2 ms<br><sub>10.1–10.3</sub> | 30.9 ms<br><sub>30.7–31.5</sub> | 3.04× |
| query | 10.5 ms<br><sub>10.5–10.7</sub> | 22.9 ms<br><sub>22.8–23.2</sub> | 2.18× | 7.43 ms<br><sub>7.41–7.47</sub> | 22.6 ms<br><sub>22.5–23.3</sub> | 3.05× |
| rank | 118 ms<br><sub>117–119</sub> | 323 ms<br><sub>321–324</sub> | 2.75× | 98.3 ms<br><sub>96.9–100</sub> | 324 ms<br><sub>323–325</sub> | 3.30× |
| rename | 4.27 µs<br><sub>4.26–4.29</sub> | 196 µs<br><sub>185–287</sub> | 45.77× ~ | 4.5 µs<br><sub>4.49–4.64</sub> | 195 µs<br><sub>180–269</sub> | 43.39× ~ |
| replace | 4.36 ms<br><sub>4.33–4.43</sub> | 16.2 ms<br><sub>15.4–16.7</sub> | 3.72× ~ | 4.54 ms<br><sub>4.51–4.58</sub> | 16.6 ms<br><sub>16.5–16.9</sub> | 3.66× |
| round | 5.95 ms<br><sub>5.87–6.1</sub> | 5.95 ms<br><sub>5.92–6.22</sub> | 1.00× ~ | 4.1 ms<br><sub>4.06–4.19</sub> | 5.78 ms<br><sub>5.62–5.97</sub> | 1.41× |
| sample | 14.2 ms<br><sub>14.2–14.3</sub> | 36 ms<br><sub>35.5–37.8</sub> | 2.53× ~ | 13.7 ms<br><sub>13.6–13.8</sub> | 33.8 ms<br><sub>32.3–36.9</sub> | 2.47× ~ |
| select_dtypes | 0.82 µs<br><sub>0.817–0.836</sub> | 87.1 µs<br><sub>83.8–109</sub> | 106.22× ~ | 1.04 µs<br><sub>1.04–1.06</sub> | 72.9 µs<br><sub>70.8–98.3</sub> | 70.10× ~ |
| shift | 1.09 ms<br><sub>1.07–1.1</sub> | 3.46 ms<br><sub>3.4–3.6</sub> | 3.18× ~ | 1.22 ms<br><sub>1.16–1.26</sub> | 6.31 ms<br><sub>6.22–6.59</sub> | 5.19× |
| sort_values | 76.6 ms<br><sub>76.2–78</sub> | 119 ms<br><sub>116–124</sub> | 1.56× ~ | 61 ms<br><sub>57.8–62.1</sub> | 117 ms<br><sub>114–122</sub> | 1.92× |
| std | 19.5 ms<br><sub>19.4–19.8</sub> | 17.1 ms<br><sub>17–17.3</sub> | **0.88×** | 19.5 ms<br><sub>19.4–20.1</sub> | 18.1 ms<br><sub>18–18.2</sub> | **0.93×** |
| sum | 2.73 ms<br><sub>2.72–2.85</sub> | 3.17 ms<br><sub>3.08–3.5</sub> | 1.16× ~ | 1.48 ms<br><sub>1.47–1.5</sub> | 3 ms<br><sub>2.97–3.11</sub> | 2.02× |
| unique | 6.64 ms<br><sub>6.62–6.71</sub> | 8.63 ms<br><sub>8.33–8.88</sub> | 1.30× ~ | 7.23 ms<br><sub>7.2–7.37</sub> | 9.09 ms<br><sub>8.59–9.17</sub> | 1.26× |
| value_counts | 10.4 ms<br><sub>10.4–10.5</sub> | 12.3 ms<br><sub>11.9–12.7</sub> | 1.19× ~ | 3.9 ms<br><sub>3.86–3.97</sub> | 13 ms<br><sub>12.9–13.1</sub> | 3.33× |
| var | 19.5 ms<br><sub>19.4–19.7</sub> | 16.9 ms<br><sub>16.8–17.1</sub> | **0.86×** | 19.5 ms<br><sub>19.2–19.8</sub> | 17.9 ms<br><sub>17.8–18.9</sub> | **0.92×** |
| nulls/bfill | 3.74 ms<br><sub>3.72–3.83</sub> | 4.4 ms<br><sub>4.35–4.63</sub> | 1.18× ~ | 3.94 ms<br><sub>3.79–3.99</sub> | 7.39 ms<br><sub>7.34–7.5</sub> | 1.87× |
| nulls/dropna | 27 ms<br><sub>26.8–27.3</sub> | 47.1 ms<br><sub>46.5–49.1</sub> | 1.75× ~ | 13.7 ms<br><sub>13.6–13.8</sub> | 46.4 ms<br><sub>45.7–47.5</sub> | 3.38× |
| nulls/ffill | 3.67 ms<br><sub>3.66–3.68</sub> | 4.47 ms<br><sub>4.44–4.58</sub> | 1.22× | 3.92 ms<br><sub>3.87–4</sub> | 7.2 ms<br><sub>6.99–7.4</sub> | 1.84× |
| nulls/fillna | 1.15 ms<br><sub>1.14–1.16</sub> | 1.53 ms<br><sub>1.39–1.56</sub> | 1.34× ~ | 1.34 ms<br><sub>1.3–1.35</sub> | 1.43 ms<br><sub>1.39–1.56</sub> | 1.07× ~ |

[Back to contents](#contents)

### Transformers (`preprocess`)

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| fit/column_transformer | 92.5 ms<br><sub>92–92.9</sub> | 1.08 s<br><sub>1.08–1.10</sub> | 11.73× | 34.8 ms<br><sub>34.3–35.1</sub> | 1.06 s<br><sub>1.05–1.06</sub> | 30.34× |
| transform/column_transformer | 186 ms<br><sub>174–189</sub> | 661 ms<br><sub>658–664</sub> | 3.56× ~ | 77.2 ms<br><sub>76–79.9</sub> | 643 ms<br><sub>638–659</sub> | 8.32× |
| fit_transform/column_transformer | 284 ms<br><sub>282–292</sub> | 1.06 s<br><sub>1.06–1.07</sub> | 3.74× | 104 ms<br><sub>103–106</sub> | 1.04 s<br><sub>1.04–1.05</sub> | 10.02× |
| nulls/fit/column_transformer | 130 ms<br><sub>129–133</sub> | 1.06 s<br><sub>1.06–1.07</sub> | 8.18× | 56.1 ms<br><sub>55.7–59.8</sub> | 1.05 s<br><sub>1.05–1.05</sub> | 18.72× |
| nulls/fit_transform/column_transformer | 340 ms<br><sub>339–342</sub> | 1.06 s<br><sub>1.05–1.06</sub> | 3.10× | 142 ms<br><sub>138–145</sub> | 1.05 s<br><sub>1.04–1.05</sub> | 7.38× |
| fit/imputer_mean | 17.8 ms<br><sub>16.5–17.9</sub> | 9 ms<br><sub>8.86–9.39</sub> | **0.51×** ~ | 16.8 ms<br><sub>16.6–17.7</sub> | 10.8 ms<br><sub>10.6–11</sub> | **0.64×** |
| transform/imputer_mean | 2.67 ms<br><sub>2.66–2.71</sub> | 11.2 ms<br><sub>11.1–11.4</sub> | 4.21× | 1.69 ms<br><sub>1.54–1.82</sub> | 13.2 ms<br><sub>13.1–15.6</sub> | 7.83× ~ |
| fit_transform/imputer_mean | 20.5 ms<br><sub>20–20.8</sub> | 20.2 ms<br><sub>20–21</sub> | **0.99×** ~ | 18.8 ms<br><sub>17.8–19</sub> | 23.8 ms<br><sub>23.7–24.3</sub> | 1.27× |
| cached/fit/imputer_mean | 1.83 µs<br><sub>1.82–1.83</sub> |  |  | 1.75 µs<br><sub>1.73–1.78</sub> |  |  |
| fit/imputer_most_frequent_numeric | 22.2 ms<br><sub>21.9–22.4</sub> | 20.8 ms<br><sub>20.6–21.2</sub> | **0.94×** | 13.5 ms<br><sub>13.1–13.7</sub> | 23 ms<br><sub>22.8–23.7</sub> | 1.71× |
| transform/imputer_most_frequent_numeric | 2.68 ms<br><sub>2.64–2.69</sub> | 11.3 ms<br><sub>11.3–12</sub> | 4.23× ~ | 1.74 ms<br><sub>1.67–1.86</sub> | 13.2 ms<br><sub>13.1–13.4</sub> | 7.59× ~ |
| fit_transform/imputer_most_frequent_numeric | 24.8 ms<br><sub>24.7–25.4</sub> | 32.3 ms<br><sub>32–33.4</sub> | 1.30× | 15.4 ms<br><sub>15.1–15.8</sub> | 36.4 ms<br><sub>36.1–37.7</sub> | 2.36× |
| cached/fit/imputer_most_frequent_numeric | 19.5 ms<br><sub>19.3–19.8</sub> |  |  | 12.1 ms<br><sub>11.9–12.5</sub> |  |  |
| fit/imputer_most_frequent_text | 109 ms<br><sub>109–110</sub> | 888 ms<br><sub>884–893</sub> | 8.13× | 67.5 ms<br><sub>66.2–69.9</sub> | 890 ms<br><sub>884–899</sub> | 13.19× |
| transform/imputer_most_frequent_text | 17 µs<br><sub>17–17.4</sub> | 611 ms<br><sub>609–612</sub> | 35871.85× | 17.5 µs<br><sub>17.5–18.1</sub> | 614 ms<br><sub>611–619</sub> | 35000.23× |
| fit_transform/imputer_most_frequent_text | 109 ms<br><sub>108–110</sub> | 1.49 s<br><sub>1.48–1.49</sub> | 13.66× | 66.9 ms<br><sub>64.5–68.2</sub> | 1.50 s<br><sub>1.49–1.50</sub> | 22.35× |
| cached/fit/imputer_most_frequent_text | 43 ms<br><sub>42.8–43.3</sub> |  |  | 45.2 ms<br><sub>45–45.9</sub> |  |  |
| fit/kbins_discretizer | 23.8 ms<br><sub>23.6–24.9</sub> | 32.3 ms<br><sub>32.2–33.2</sub> | 1.36× ~ | 23.9 ms<br><sub>23.6–24.1</sub> | 32.2 ms<br><sub>32–33</sub> | 1.35× |
| transform/kbins_discretizer | 117 ms<br><sub>116–118</sub> | 118 ms<br><sub>117–119</sub> | 1.01× | 51.5 ms<br><sub>50.4–53.4</sub> | 121 ms<br><sub>120–122</sub> | 2.35× |
| fit_transform/kbins_discretizer | 137 ms<br><sub>136–137</sub> | 150 ms<br><sub>149–151</sub> | 1.10× | 73 ms<br><sub>71.2–74.5</sub> | 154 ms<br><sub>153–154</sub> | 2.10× |
| cached/fit/kbins_discretizer | 21.1 ms<br><sub>20.7–21.3</sub> |  |  | 22.3 ms<br><sub>22.1–22.5</sub> |  |  |
| fit/label_encoder | 10.2 ms<br><sub>10.2–10.3</sub> | 39.6 ms<br><sub>39.4–41.9</sub> | 3.88× ~ | 3.46 ms<br><sub>3.39–3.51</sub> | 37.9 ms<br><sub>37.2–38.8</sub> | 10.94× |
| transform/label_encoder | 13.1 ms<br><sub>13–13.3</sub> | 65.1 ms<br><sub>64.6–67</sub> | 4.97× | 5.51 ms<br><sub>5.42–5.75</sub> | 62.8 ms<br><sub>62.4–63.7</sub> | 11.41× |
| fit_transform/label_encoder | 23.3 ms<br><sub>23.2–23.5</sub> | 75.4 ms<br><sub>74.8–76.1</sub> | 3.23× | 9.12 ms<br><sub>8.57–9.38</sub> | 71.2 ms<br><sub>70.8–71.8</sub> | 7.82× |
| inverse_transform/label_encoder | 10.2 ms<br><sub>10–10.5</sub> | 13.4 ms<br><sub>13.3–13.4</sub> | 1.31× | 7.7 ms<br><sub>6.58–8.25</sub> | 13.5 ms<br><sub>13.3–13.7</sub> | 1.76× ~ |
| cached/fit/label_encoder | 0.179 µs<br><sub>0.179–0.18</sub> |  |  | 0.19 µs<br><sub>0.189–0.199</sub> |  |  |
| fit/maxabs_scaler | 15.8 ms<br><sub>15.8–16.2</sub> | 6.15 ms<br><sub>6.1–6.26</sub> | **0.39×** | 9.94 ms<br><sub>9.42–11.1</sub> | 8.21 ms<br><sub>8.08–8.46</sub> | **0.83×** ~ |
| transform/maxabs_scaler | 6.49 ms<br><sub>6.44–6.52</sub> | 6.09 ms<br><sub>5.99–6.32</sub> | **0.94×** ~ | 6.11 ms<br><sub>5.93–6.18</sub> | 8.8 ms<br><sub>8.64–9.48</sub> | 1.44× |
| fit_transform/maxabs_scaler | 22.3 ms<br><sub>22.3–22.6</sub> | 12.4 ms<br><sub>12.2–13.1</sub> | **0.55×** ~ | 15.6 ms<br><sub>15.2–16.7</sub> | 17 ms<br><sub>16.8–17.5</sub> | 1.09× |
| cached/fit/maxabs_scaler | 10.5 µs<br><sub>10.5–10.8</sub> |  |  | 14.4 µs<br><sub>14.3–14.8</sub> |  |  |
| fit/minmax_scaler | 15.9 ms<br><sub>15.8–15.9</sub> | 4.84 ms<br><sub>4.78–4.91</sub> | **0.30×** | 9.76 ms<br><sub>9.42–10.3</sub> | 4.74 ms<br><sub>4.65–4.82</sub> | **0.49×** |
| transform/minmax_scaler | 8.29 ms<br><sub>8.23–8.43</sub> | 7.63 ms<br><sub>7.45–8.34</sub> | **0.92×** ~ | 8.49 ms<br><sub>8.34–8.66</sub> | 10.1 ms<br><sub>9.99–11.5</sub> | 1.19× ~ |
| fit_transform/minmax_scaler | 24.6 ms<br><sub>24.1–24.8</sub> | 12.4 ms<br><sub>12.2–12.8</sub> | **0.50×** | 18.2 ms<br><sub>17.7–18.9</sub> | 14.9 ms<br><sub>14.8–15.4</sub> | **0.82×** |
| cached/fit/minmax_scaler | 10.6 µs<br><sub>10.6–10.7</sub> |  |  | 14.6 µs<br><sub>14.3–14.8</sub> |  |  |
| fit/onehot_encoder | 65.5 ms<br><sub>64.9–65.8</sub> | 309 ms<br><sub>306–315</sub> | 4.72× | 22.9 ms<br><sub>22.8–23.6</sub> | 301 ms<br><sub>298–307</sub> | 13.11× |
| transform/onehot_encoder | 165 ms<br><sub>163–175</sub> | 628 ms<br><sub>622–631</sub> | 3.81× ~ | 69.8 ms<br><sub>67.9–70.7</sub> | 606 ms<br><sub>603–616</sub> | 8.68× |
| fit_transform/onehot_encoder | 244 ms<br><sub>242–248</sub> | 926 ms<br><sub>921–939</sub> | 3.79× | 84.3 ms<br><sub>83.6–85.9</sub> | 890 ms<br><sub>884–903</sub> | 10.57× |
| cached/fit/onehot_encoder | 4.08 µs<br><sub>4.05–4.09</sub> |  |  | 3.93 µs<br><sub>3.92–3.94</sub> |  |  |
| fit/ordinal_encoder | 65 ms<br><sub>64.8–65.5</sub> | 310 ms<br><sub>305–315</sub> | 4.76× | 23.4 ms<br><sub>22.8–23.7</sub> | 284 ms<br><sub>282–287</sub> | 12.17× |
| transform/ordinal_encoder | 88.8 ms<br><sub>88.5–89.9</sub> | 585 ms<br><sub>582–587</sub> | 6.59× | 41.3 ms<br><sub>38.2–43.5</sub> | 554 ms<br><sub>551–560</sub> | 13.39× ~ |
| fit_transform/ordinal_encoder | 154 ms<br><sub>154–156</sub> | 884 ms<br><sub>879–889</sub> | 5.73× | 60.7 ms<br><sub>59.3–61.1</sub> | 837 ms<br><sub>833–842</sub> | 13.78× |
| cached/fit/ordinal_encoder | 3.3 µs<br><sub>3.29–3.38</sub> |  |  | 3.38 µs<br><sub>3.37–3.45</sub> |  |  |
| fit/quantile_transformer | 11.6 ms<br><sub>11.5–11.9</sub> | 15.5 ms<br><sub>15.3–16</sub> | 1.33× | 10.8 ms<br><sub>10.6–11.1</sub> | 15.6 ms<br><sub>15.3–15.9</sub> | 1.44× |
| transform/quantile_transformer | 83.1 ms<br><sub>82.7–83.7</sub> | 268 ms<br><sub>267–270</sub> | 3.23× | 35.9 ms<br><sub>32.3–37.1</sub> | 270 ms<br><sub>269–274</sub> | 7.53× ~ |
| fit_transform/quantile_transformer | 95 ms<br><sub>94.3–99.9</sub> | 284 ms<br><sub>283–290</sub> | 3.00× ~ | 47.8 ms<br><sub>44.9–50.8</sub> | 286 ms<br><sub>286–289</sub> | 5.99× ~ |
| cached/fit/quantile_transformer | 8.46 ms<br><sub>8.4–8.55</sub> |  |  | 8.7 ms<br><sub>8.62–8.86</sub> |  |  |
| fit/robust_scaler | 33.9 ms<br><sub>33.8–34.3</sub> | 61.4 ms<br><sub>61.1–63.5</sub> | 1.81× | 31.7 ms<br><sub>30.8–31.9</sub> | 61.7 ms<br><sub>61.2–62.5</sub> | 1.95× |
| transform/robust_scaler | 8.38 ms<br><sub>8.3–8.42</sub> | 7.6 ms<br><sub>7.55–7.85</sub> | **0.91×** | 8.52 ms<br><sub>8.22–8.77</sub> | 10.2 ms<br><sub>10.1–10.3</sub> | 1.20× |
| fit_transform/robust_scaler | 42.5 ms<br><sub>42.2–42.8</sub> | 69.6 ms<br><sub>68.9–70.4</sub> | 1.64× | 39.3 ms<br><sub>38.5–40.8</sub> | 72.6 ms<br><sub>72.2–74.8</sub> | 1.85× |
| cached/fit/robust_scaler | 2.46 µs<br><sub>2.45–2.5</sub> |  |  | 2.41 µs<br><sub>2.4–2.42</sub> |  |  |
| fit/standard_scaler | 15.9 ms<br><sub>15.7–16.2</sub> | 14 ms<br><sub>13.8–14.4</sub> | **0.88×** | 10 ms<br><sub>9.02–10.9</sub> | 15.7 ms<br><sub>15.6–16.4</sub> | 1.57× ~ |
| transform/standard_scaler | 8.3 ms<br><sub>8.26–8.5</sub> | 7.58 ms<br><sub>7.55–7.99</sub> | **0.91×** ~ | 8.46 ms<br><sub>8.39–8.64</sub> | 10.3 ms<br><sub>10.2–11.7</sub> | 1.21× ~ |
| fit_transform/standard_scaler | 24.6 ms<br><sub>24.3–24.9</sub> | 21.6 ms<br><sub>21.5–22.5</sub> | **0.88×** | 18.4 ms<br><sub>17.2–20.7</sub> | 25.9 ms<br><sub>25.6–26.3</sub> | 1.41× ~ |
| cached/fit/standard_scaler | 10.4 µs<br><sub>10.4–10.5</sub> |  |  | 13.7 µs<br><sub>13.3–13.8</sub> |  |  |
| nulls/transform/column_transformer | 216 ms<br><sub>215–219</sub> | 653 ms<br><sub>652–654</sub> | 3.02× | 96.7 ms<br><sub>92.2–99.6</sub> | 642 ms<br><sub>639–645</sub> | 6.64× |

[Back to contents](#contents)

## Charts

Each chart has up to four rows. `cold` is the whole chart from a table with no cached numbers, as seaborn starts. `warm` is a redraw from the cache (rusmlai only). `render` writes the SVG of a finished chart, and `png` saves it as an image.

Go to a chart: [bar](#plot-bar-to-count_percent) · [bar_horizontal](#plot-bar-to-count_percent) · [bar_hue](#plot-bar-to-count_percent) · [boxplot](#plot-bar-to-count_percent) · [corrplot](#plot-bar-to-count_percent) · [count](#plot-bar-to-count_percent) · [count_hue](#plot-bar-to-count_percent) · [count_hue_stacked](#plot-bar-to-count_percent) · [count_percent](#plot-bar-to-count_percent) · [describe_bar](#plot-describe_bar-to-missing) · [describe_bar_column](#plot-describe_bar-to-missing) · [heatmap](#plot-describe_bar-to-missing) · [hist](#plot-describe_bar-to-missing) · [hist_hue](#plot-describe_bar-to-missing) · [hist_kde](#plot-describe_bar-to-missing) · [kdeplot](#plot-describe_bar-to-missing) · [line](#plot-describe_bar-to-missing) · [missing](#plot-describe_bar-to-missing) · [missing_matrix](#plot-missing_matrix-to-violinplot) · [pairplot](#plot-missing_matrix-to-violinplot) · [pie](#plot-missing_matrix-to-violinplot) · [qqplot](#plot-missing_matrix-to-violinplot) · [regplot](#plot-missing_matrix-to-violinplot) · [scatter](#plot-missing_matrix-to-violinplot) · [stripplot](#plot-missing_matrix-to-violinplot) · [violinplot](#plot-missing_matrix-to-violinplot)

### plot: bar to count_percent

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| cold/bar | 30 ms<br><sub>29.8–30.4</sub> | 534 ms<br><sub>524–546</sub> | 17.77× | 20.9 ms<br><sub>20.2–21.7</sub> | 538 ms<br><sub>536–557</sub> | 25.69× |
| warm/bar | 32.1 µs<br><sub>31.9–32.3</sub> |  |  | 32.5 µs<br><sub>32.4–34.3</sub> |  |  |
| render/bar | 29.8 µs<br><sub>29.7–30.3</sub> | 17.3 ms<br><sub>17.2–17.7</sub> | 580.43× | 30.1 µs<br><sub>30.1–31.1</sub> | 17.1 ms<br><sub>17–17.6</sub> | 568.12× |
| png/bar | 5.9 ms<br><sub>5.8–6</sub> | 38.2 ms<br><sub>38–38.6</sub> | 6.47× | 5.93 ms<br><sub>5.9–6.36</sub> | 38 ms<br><sub>37.4–52.1</sub> | 6.40× ~ |
| cold/bar_horizontal | 29.8 ms<br><sub>29.7–30.1</sub> | 522 ms<br><sub>518–536</sub> | 17.52× | 20.8 ms<br><sub>20.6–21.4</sub> | 536 ms<br><sub>534–545</sub> | 25.81× |
| warm/bar_horizontal | 30.4 µs<br><sub>30.2–30.5</sub> |  |  | 34.1 µs<br><sub>33.9–34.3</sub> |  |  |
| render/bar_horizontal | 28.1 µs<br><sub>28–28.4</sub> | 17.3 ms<br><sub>17.1–18.1</sub> | 616.20× ~ | 30.7 µs<br><sub>30.6–31.7</sub> | 17.7 ms<br><sub>17.5–17.9</sub> | 576.66× |
| png/bar_horizontal | 6.37 ms<br><sub>6.31–6.46</sub> | 37 ms<br><sub>36.9–51.6</sub> | 5.81× ~ | 6.41 ms<br><sub>6.38–6.55</sub> | 37.7 ms<br><sub>37.2–51.8</sub> | 5.88× ~ |
| cold/bar_hue | 43.6 ms<br><sub>43.3–43.8</sub> | 772 ms<br><sub>768–776</sub> | 17.70× | 28 ms<br><sub>27.6–28.4</sub> | 782 ms<br><sub>778–797</sub> | 27.97× |
| warm/bar_hue | 69.6 µs<br><sub>69.4–70.9</sub> |  |  | 71.9 µs<br><sub>71.6–72.3</sub> |  |  |
| render/bar_hue | 65.4 µs<br><sub>65.3–65.6</sub> | 26.2 ms<br><sub>25.9–27.3</sub> | 400.80× ~ | 68.1 µs<br><sub>67.9–69.5</sub> | 26.2 ms<br><sub>25.9–26.5</sub> | 384.87× |
| png/bar_hue | 7.75 ms<br><sub>7.7–7.98</sub> | 48.7 ms<br><sub>48.2–53.6</sub> | 6.28× ~ | 7.77 ms<br><sub>7.74–7.84</sub> | 48.9 ms<br><sub>48.5–52</sub> | 6.29× |
| cold/boxplot | 114 ms<br><sub>113–115</sub> | 554 ms<br><sub>548–565</sub> | 4.86× | 56.2 ms<br><sub>54.7–57.4</sub> | 560 ms<br><sub>549–571</sub> | 9.97× |
| warm/boxplot | 32.5 µs<br><sub>32.3–32.6</sub> |  |  | 33.1 µs<br><sub>33–33.7</sub> |  |  |
| render/boxplot | 30.8 µs<br><sub>30.6–30.9</sub> | 21.6 ms<br><sub>21.4–22.4</sub> | 703.51× | 31.5 µs<br><sub>31.3–31.8</sub> | 21.9 ms<br><sub>21.7–22.3</sub> | 694.66× |
| png/boxplot | 5.68 ms<br><sub>5.65–5.71</sub> | 42.9 ms<br><sub>42.4–54</sub> | 7.55× ~ | 5.75 ms<br><sub>5.74–5.84</sub> | 43.3 ms<br><sub>43.1–43.5</sub> | 7.53× |
| cold/corrplot | 56.7 ms<br><sub>56.2–58.1</sub> | 130 ms<br><sub>128–294</sub> | 2.28× ~ | 39.9 ms<br><sub>39.1–40.2</sub> | 133 ms<br><sub>130–291</sub> | 3.33× ~ |
| warm/corrplot | 79.1 µs<br><sub>78.4–79.5</sub> |  |  | 81.8 µs<br><sub>81.6–82.1</sub> |  |  |
| render/corrplot | 76.4 µs<br><sub>76–84.4</sub> | 40 ms<br><sub>39.8–40.5</sub> | 524.05× ~ | 89 µs<br><sub>88.8–89.2</sub> | 41.1 ms<br><sub>40.8–41.4</sub> | 461.98× |
| png/corrplot | 7.78 ms<br><sub>7.76–7.87</sub> | 68.8 ms<br><sub>68.7–69.5</sub> | 8.84× | 7.9 ms<br><sub>7.84–8</sub> | 70.3 ms<br><sub>69.9–70.8</sub> | 8.91× |
| cold/count | 9.42 ms<br><sub>9.37–9.47</sub> | 532 ms<br><sub>527–539</sub> | 56.50× | 3.17 ms<br><sub>3.1–3.28</sub> | 542 ms<br><sub>536–553</sub> | 170.97× |
| warm/count | 30.1 µs<br><sub>30–30.6</sub> |  |  | 33.5 µs<br><sub>33.3–33.6</sub> |  |  |
| render/count | 28.5 µs<br><sub>28.5–28.7</sub> | 18.2 ms<br><sub>18–19.1</sub> | 636.28× ~ | 32.2 µs<br><sub>32.2–32.5</sub> | 18.3 ms<br><sub>18.1–18.8</sub> | 569.16× |
| png/count | 5.98 ms<br><sub>5.95–6.02</sub> | 38.2 ms<br><sub>38–51.1</sub> | 6.39× ~ | 6.02 ms<br><sub>5.98–6.03</sub> | 38.7 ms<br><sub>38.4–39.1</sub> | 6.43× |
| cold/count_hue | 32.1 ms<br><sub>31.9–32.4</sub> | 772 ms<br><sub>771–783</sub> | 24.06× | 17.8 ms<br><sub>17.2–18.6</sub> | 785 ms<br><sub>778–789</sub> | 44.18× |
| warm/count_hue | 65.6 µs<br><sub>65.4–66.5</sub> |  |  | 68.7 µs<br><sub>68.4–68.9</sub> |  |  |
| render/count_hue | 62.3 µs<br><sub>62.1–62.7</sub> | 25 ms<br><sub>24.7–26.4</sub> | 401.03× ~ | 64.9 µs<br><sub>64.6–65.1</sub> | 25 ms<br><sub>24.7–25.8</sub> | 385.64× |
| png/count_hue | 7.16 ms<br><sub>7.13–7.23</sub> | 46.6 ms<br><sub>46.2–52.8</sub> | 6.50× ~ | 7.32 ms<br><sub>7.27–7.38</sub> | 46.4 ms<br><sub>46.3–52.6</sub> | 6.34× ~ |
| cold/count_hue_stacked | 32.2 ms<br><sub>32–32.6</sub> | 505 ms<br><sub>500–788</sub> | 15.68× ~ | 17.7 ms<br><sub>17.1–18</sub> | 512 ms<br><sub>507–782</sub> | 28.85× ~ |
| warm/count_hue_stacked | 40.5 µs<br><sub>40.2–40.7</sub> |  |  | 39 µs<br><sub>39–39.2</sub> |  |  |
| render/count_hue_stacked | 35.9 µs<br><sub>35.7–36.3</sub> | 27 ms<br><sub>26.6–27.6</sub> | 750.96× | 36.5 µs<br><sub>36.5–36.7</sub> | 27.6 ms<br><sub>27.4–27.9</sub> | 755.64× |
| png/count_hue_stacked | 5.99 ms<br><sub>5.95–6.02</sub> | 52 ms<br><sub>51.9–55.2</sub> | 8.69× ~ | 5.89 ms<br><sub>5.86–7.29</sub> | 53.1 ms<br><sub>52.8–55.3</sub> | 9.00× ~ |
| cold/count_percent | 9.44 ms<br><sub>9.41–9.58</sub> | 525 ms<br><sub>520–530</sub> | 55.67× | 3.24 ms<br><sub>3.17–3.3</sub> | 533 ms<br><sub>526–537</sub> | 164.53× |
| warm/count_percent | 31.9 µs<br><sub>31.9–32.1</sub> |  |  | 35 µs<br><sub>35–35.2</sub> |  |  |
| render/count_percent | 28.5 µs<br><sub>28.4–28.8</sub> | 19.4 ms<br><sub>19.3–19.8</sub> | 681.00× | 33.7 µs<br><sub>33.7–33.8</sub> | 20 ms<br><sub>19.8–20.5</sub> | 592.02× |
| png/count_percent | 5.86 ms<br><sub>5.81–5.93</sub> | 40.2 ms<br><sub>40–52.5</sub> | 6.86× ~ | 5.82 ms<br><sub>5.78–5.86</sub> | 41 ms<br><sub>40.8–52.5</sub> | 7.04× ~ |

[Back to contents](#contents)

### plot: describe_bar to missing

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| cold/describe_bar | 41 ms<br><sub>40.8–41.7</sub> | 104 ms<br><sub>103–249</sub> | 2.55× ~ | 23.4 ms<br><sub>23.2–23.6</sub> | 106 ms<br><sub>102–246</sub> | 4.55× ~ |
| warm/describe_bar | 25.5 µs<br><sub>25.4–25.7</sub> |  |  | 28.5 µs<br><sub>28.4–28.6</sub> |  |  |
| render/describe_bar | 22.9 µs<br><sub>22.7–23</sub> | 16.3 ms<br><sub>16.1–16.9</sub> | 712.96× | 23.9 µs<br><sub>23.9–24.1</sub> | 16.3 ms<br><sub>16.2–16.8</sub> | 682.04× |
| png/describe_bar | 5.54 ms<br><sub>5.51–5.73</sub> | 35.2 ms<br><sub>35.1–35.9</sub> | 6.36× | 5.62 ms<br><sub>5.6–5.68</sub> | 35.1 ms<br><sub>35–35.4</sub> | 6.24× |
| cold/describe_bar_column | 6.16 ms<br><sub>6.08–6.19</sub> | 44.6 ms<br><sub>44.1–49.5</sub> | 7.25× ~ | 6.5 ms<br><sub>6.4–6.53</sub> | 45.2 ms<br><sub>44.8–50.1</sub> | 6.95× ~ |
| warm/describe_bar_column | 29.3 µs<br><sub>29.2–29.5</sub> |  |  | 32.3 µs<br><sub>32.1–32.6</sub> |  |  |
| render/describe_bar_column | 27.3 µs<br><sub>27.2–27.5</sub> | 14.7 ms<br><sub>14.4–15.7</sub> | 538.95× ~ | 28.1 µs<br><sub>28–28.8</sub> | 14.7 ms<br><sub>14.5–15.5</sub> | 525.50× |
| png/describe_bar_column | 5.54 ms<br><sub>5.52–5.58</sub> | 32.5 ms<br><sub>32.4–33.2</sub> | 5.87× | 5.53 ms<br><sub>5.52–5.62</sub> | 33.1 ms<br><sub>32.9–33.4</sub> | 5.98× |
| cold/heatmap | 52.1 ms<br><sub>51.9–54</sub> | 135 ms<br><sub>134–140</sub> | 2.59× | 29.1 ms<br><sub>28.8–29.6</sub> | 138 ms<br><sub>137–143</sub> | 4.75× |
| warm/heatmap | 99.4 µs<br><sub>99.1–100</sub> |  |  | 107 µs<br><sub>107–108</sub> |  |  |
| render/heatmap | 96.5 µs<br><sub>96.3–97.1</sub> | 47.5 ms<br><sub>47.2–48.1</sub> | 491.77× | 106 µs<br><sub>106–107</sub> | 48.8 ms<br><sub>48.6–49.6</sub> | 460.28× |
| png/heatmap | 9.5 ms<br><sub>9.46–9.64</sub> | 71.9 ms<br><sub>71.5–72.2</sub> | 7.57× | 9.74 ms<br><sub>9.64–9.84</sub> | 73.6 ms<br><sub>73.2–74.3</sub> | 7.57× |
| cold/hist | 45.1 ms<br><sub>44.6–46.5</sub> | 131 ms<br><sub>129–137</sub> | 2.89× ~ | 43.4 ms<br><sub>42.7–46.9</sub> | 130 ms<br><sub>129–135</sub> | 3.01× |
| warm/hist | 100 µs<br><sub>99.9–109</sub> |  |  | 99.3 µs<br><sub>98.9–99.6</sub> |  |  |
| render/hist | 97.9 µs<br><sub>97.6–98.1</sub> | 22.9 ms<br><sub>22.7–23.7</sub> | 233.51× | 95.8 µs<br><sub>95.5–95.9</sub> | 22.8 ms<br><sub>22.7–23</sub> | 237.96× |
| png/hist | 6.72 ms<br><sub>6.65–6.78</sub> | 47.6 ms<br><sub>47.5–48.8</sub> | 7.08× | 6.66 ms<br><sub>6.61–6.76</sub> | 47.8 ms<br><sub>47.7–50.4</sub> | 7.18× |
| cold/hist_hue | 59.2 ms<br><sub>58.5–60.6</sub> | 349 ms<br><sub>345–490</sub> | 5.90× ~ | 56.8 ms<br><sub>56–58.2</sub> | 352 ms<br><sub>345–498</sub> | 6.19× ~ |
| warm/hist_hue | 3.49 ms<br><sub>3.47–3.52</sub> |  |  | 3.34 ms<br><sub>3.28–3.42</sub> |  |  |
| render/hist_hue | 251 µs<br><sub>251–255</sub> | 37.2 ms<br><sub>37.1–37.6</sub> | 147.90× | 267 µs<br><sub>266–270</sub> | 37.2 ms<br><sub>37–37.7</sub> | 139.31× |
| png/hist_hue | 27.4 ms<br><sub>27.3–27.7</sub> | 71 ms<br><sub>70.7–72</sub> | 2.59× | 27.9 ms<br><sub>27.8–28.6</sub> | 71.4 ms<br><sub>71–73.6</sub> | 2.56× |
| cold/hist_kde | 37 ms<br><sub>36.7–37.4</sub> | 1.30 s<br><sub>1.30–1.35</sub> | 35.10× | 44.4 ms<br><sub>43.6–45</sub> | 1.38 s<br><sub>1.37–1.41</sub> | 31.01× |
| warm/hist_kde | 1.36 ms<br><sub>1.35–1.37</sub> |  |  | 1.39 ms<br><sub>1.39–1.42</sub> |  |  |
| render/hist_kde | 1.35 ms<br><sub>1.34–1.36</sub> | 22.9 ms<br><sub>22.7–23.1</sub> | 17.00× | 1.39 ms<br><sub>1.38–1.4</sub> | 23.5 ms<br><sub>23.4–23.7</sub> | 16.98× |
| png/hist_kde | 9.55 ms<br><sub>9.49–9.65</sub> | 54.9 ms<br><sub>54.6–56.1</sub> | 5.74× | 9.51 ms<br><sub>9.43–9.56</sub> | 55.9 ms<br><sub>55.8–61</sub> | 5.88× |
| cold/kdeplot | 60.5 ms<br><sub>60.4–60.7</sub> | 1.39 s<br><sub>1.38–1.57</sub> | 23.01× ~ | 58.9 ms<br><sub>58.4–61.4</sub> | 1.59 s<br><sub>1.56–1.77</sub> | 26.95× ~ |
| warm/kdeplot | 6.89 ms<br><sub>6.87–7.04</sub> |  |  | 6.67 ms<br><sub>6.55–6.84</sub> |  |  |
| render/kdeplot | 3.68 ms<br><sub>3.67–3.69</sub> | 23.4 ms<br><sub>23.2–23.8</sub> | 6.37× | 3.67 ms<br><sub>3.66–3.68</sub> | 24 ms<br><sub>23.7–24.1</sub> | 6.53× |
| png/kdeplot | 12.4 ms<br><sub>12.3–12.5</sub> | 57 ms<br><sub>56.4–64.2</sub> | 4.60× ~ | 12.5 ms<br><sub>12.4–12.6</sub> | 58.3 ms<br><sub>57.6–64.4</sub> | 4.67× ~ |
| cold/line | 27 ms<br><sub>26.9–27.2</sub> | 420 ms<br><sub>415–523</sub> | 15.56× ~ | 23.8 ms<br><sub>23.3–24.5</sub> | 421 ms<br><sub>418–526</sub> | 17.72× ~ |
| warm/line | 14.5 ms<br><sub>14.4–15.3</sub> |  |  | 10.7 ms<br><sub>10.5–11.5</sub> |  |  |
| render/line | 874 µs<br><sub>873–879</sub> | 18.8 ms<br><sub>18.4–20.2</sub> | 21.48× ~ | 872 µs<br><sub>871–875</sub> | 19 ms<br><sub>18.7–19.3</sub> | 21.76× |
| png/line | 16.9 ms<br><sub>16.8–17.2</sub> | 50.8 ms<br><sub>50.4–62.1</sub> | 3.00× ~ | 17.2 ms<br><sub>17.2–17.7</sub> | 51.7 ms<br><sub>51.5–62</sub> | 3.00× ~ |
| cold/missing | 32.8 µs<br><sub>32–37.1</sub> | 74.4 ms<br><sub>74.1–80.3</sub> | 2270.01× ~ | 31.2 µs<br><sub>29.5–37.7</sub> | 74.6 ms<br><sub>73.9–82.7</sub> | 2393.13× ~ |
| warm/missing | 29 µs<br><sub>29–29.2</sub> |  |  | 30.9 µs<br><sub>30.9–30.9</sub> |  |  |
| render/missing | 28.8 µs<br><sub>28.7–28.9</sub> | 38.4 ms<br><sub>38–39.7</sub> | 1334.53× | 28.3 µs<br><sub>28.2–28.4</sub> | 38.7 ms<br><sub>38.3–39.2</sub> | 1365.57× |
| png/missing | 7.48 ms<br><sub>7.44–7.58</sub> | 70.8 ms<br><sub>70.6–71.7</sub> | 9.47× | 7.53 ms<br><sub>7.5–7.55</sub> | 70.9 ms<br><sub>70.3–71.1</sub> | 9.41× |

[Back to contents](#contents)

### plot: missing_matrix to violinplot

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| cold/missing_matrix | 10.4 ms<br><sub>10.4–10.5</sub> | 74.6 ms<br><sub>73.3–80.3</sub> | 7.15× ~ | 7.61 ms<br><sub>7.57–7.82</sub> | 77 ms<br><sub>76.5–81.4</sub> | 10.11× |
| warm/missing_matrix | 51.5 µs<br><sub>51.4–51.9</sub> |  |  | 53 µs<br><sub>52.7–53.6</sub> |  |  |
| render/missing_matrix | 30.8 µs<br><sub>30.7–31</sub> | 53 ms<br><sub>52.9–53.3</sub> | 1718.91× | 31.2 µs<br><sub>31.1–31.7</sub> | 53.8 ms<br><sub>53.2–54.6</sub> | 1728.17× |
| png/missing_matrix | 6.91 ms<br><sub>6.87–6.96</sub> | 66.8 ms<br><sub>66.4–67.6</sub> | 9.67× | 6.98 ms<br><sub>6.95–7.03</sub> | 67.5 ms<br><sub>67.1–69.3</sub> | 9.67× |
| cold/pairplot | 5.86 ms<br><sub>5.84–5.93</sub> | 1.60 s<br><sub>1.60–1.88</sub> | 273.36× ~ | 6.39 ms<br><sub>6.37–6.49</sub> | 1.68 s<br><sub>1.67–1.95</sub> | 263.28× ~ |
| warm/pairplot | 5.1 ms<br><sub>5.09–5.13</sub> |  |  | 5.22 ms<br><sub>5.1–5.31</sub> |  |  |
| render/pairplot | 4.71 ms<br><sub>4.7–4.73</sub> | 632 ms<br><sub>628–636</sub> | 134.21× | 4.7 ms<br><sub>4.67–4.71</sub> | 636 ms<br><sub>633–641</sub> | 135.43× |
| png/pairplot | 55.1 ms<br><sub>55–55.4</sub> | 468 ms<br><sub>467–470</sub> | 8.49× | 56.2 ms<br><sub>55.8–56.3</sub> | 479 ms<br><sub>477–482</sub> | 8.52× |
| cold/pie | 9.41 ms<br><sub>9.38–9.46</sub> | 30.8 ms<br><sub>30.2–35.4</sub> | 3.27× ~ | 3.15 ms<br><sub>3.11–3.45</sub> | 30.8 ms<br><sub>30.4–39</sub> | 9.78× ~ |
| warm/pie | 18 µs<br><sub>18–18</sub> |  |  | 19.7 µs<br><sub>19.6–19.8</sub> |  |  |
| render/pie | 16.9 µs<br><sub>16.8–18.6</sub> | 10.3 ms<br><sub>10.2–10.6</sub> | 604.85× ~ | 17.9 µs<br><sub>17.8–17.9</sub> | 10.4 ms<br><sub>10.3–10.7</sub> | 579.90× |
| png/pie | 7.02 ms<br><sub>6.96–7.1</sub> | 39.1 ms<br><sub>38.7–39.5</sub> | 5.57× | 7.09 ms<br><sub>7.05–7.15</sub> | 39.2 ms<br><sub>38.8–39.5</sub> | 5.53× |
| cold/qqplot | 20.3 ms<br><sub>20.2–20.6</sub> | 40.4 ms<br><sub>39.9–44.6</sub> | 1.99× ~ | 18.8 ms<br><sub>18.8–19.1</sub> | 41.2 ms<br><sub>40.7–45.6</sub> | 2.18× ~ |
| warm/qqplot | 14 ms<br><sub>13.9–14.3</sub> |  |  | 12.3 ms<br><sub>12.2–12.4</sub> |  |  |
| render/qqplot | 860 µs<br><sub>858–862</sub> | 23.6 ms<br><sub>23.1–24.9</sub> | 27.44× ~ | 845 µs<br><sub>843–858</sub> | 24 ms<br><sub>23.9–24.5</sub> | 28.44× |
| png/qqplot | 13.3 ms<br><sub>13.3–13.4</sub> | 42.2 ms<br><sub>42–42.7</sub> | 3.17× | 13.6 ms<br><sub>13.5–14</sub> | 43 ms<br><sub>42.9–43.4</sub> | 3.17× |
| cold/regplot | 3.05 ms<br><sub>3.01–3.08</sub> | 60.8 ms<br><sub>60.3–64.9</sub> | 19.97× ~ | 3.26 ms<br><sub>3.2–3.29</sub> | 62.1 ms<br><sub>61.9–68.2</sub> | 19.05× ~ |
| warm/regplot | 2.76 ms<br><sub>2.75–2.79</sub> |  |  | 3.01 ms<br><sub>2.98–3.04</sub> |  |  |
| render/regplot | 2.34 ms<br><sub>2.34–2.37</sub> | 47.5 ms<br><sub>47.2–47.9</sub> | 20.25× | 2.33 ms<br><sub>2.31–2.35</sub> | 48.6 ms<br><sub>48.3–49.3</sub> | 20.83× |
| png/regplot | 28 ms<br><sub>27.8–28.4</sub> | 80.2 ms<br><sub>79.9–81.8</sub> | 2.86× | 28.7 ms<br><sub>28.5–28.9</sub> | 81.1 ms<br><sub>80.9–81.5</sub> | 2.83× |
| cold/scatter | 2.85 ms<br><sub>2.79–2.95</sub> | 64.6 ms<br><sub>63.9–68</sub> | 22.70× ~ | 3 ms<br><sub>2.95–3.08</sub> | 65.5 ms<br><sub>65–69.2</sub> | 21.80× |
| warm/scatter | 2.66 ms<br><sub>2.64–2.68</sub> |  |  | 2.71 ms<br><sub>2.68–2.77</sub> |  |  |
| render/scatter | 2.47 ms<br><sub>2.46–2.48</sub> | 45.7 ms<br><sub>45.3–46.2</sub> | 18.48× | 2.39 ms<br><sub>2.38–2.41</sub> | 47.1 ms<br><sub>46.6–47.8</sub> | 19.68× |
| png/scatter | 27.9 ms<br><sub>27.9–28</sub> | 63.1 ms<br><sub>62.8–63.5</sub> | 2.26× | 28.5 ms<br><sub>28.5–29.1</sub> | 64.2 ms<br><sub>64–64.3</sub> | 2.25× |
| cold/stripplot | 3 ms<br><sub>2.97–3.26</sub> | 72.5 ms<br><sub>71.9–75.3</sub> | 24.21× ~ | 3.37 ms<br><sub>3.36–3.41</sub> | 72.9 ms<br><sub>72.2–76</sub> | 21.64× |
| warm/stripplot | 2.51 ms<br><sub>2.51–2.54</sub> |  |  | 2.68 ms<br><sub>2.62–2.75</sub> |  |  |
| render/stripplot | 2.09 ms<br><sub>2.09–2.1</sub> | 43.5 ms<br><sub>43.1–44.4</sub> | 20.78× | 2.16 ms<br><sub>2.16–2.24</sub> | 43.9 ms<br><sub>43.5–44.1</sub> | 20.28× |
| png/stripplot | 25.7 ms<br><sub>25.7–25.9</sub> | 56.1 ms<br><sub>55.7–56.6</sub> | 2.18× | 25.6 ms<br><sub>25.4–26.6</sub> | 56.3 ms<br><sub>56–56.9</sub> | 2.20× |
| cold/violinplot | 16 ms<br><sub>15.8–16.1</sub> | 175 ms<br><sub>175–179</sub> | 11.00× | 12.3 ms<br><sub>12–12.5</sub> | 306 ms<br><sub>264–330</sub> | 24.97× ~ |
| warm/violinplot | 7.03 ms<br><sub>7.02–7.1</sub> |  |  | 7.26 ms<br><sub>6.98–7.45</sub> |  |  |
| render/violinplot | 604 µs<br><sub>601–608</sub> | 21.1 ms<br><sub>20.9–21.4</sub> | 34.91× | 600 µs<br><sub>599–611</sub> | 22.1 ms<br><sub>21.9–22.5</sub> | 36.80× |
| png/violinplot | 10.3 ms<br><sub>10.3–11</sub> | 54 ms<br><sub>53.9–63.7</sub> | 5.23× ~ | 10.5 ms<br><sub>10.4–10.8</sub> | 55.5 ms<br><sub>55.1–64.2</sub> | 5.28× ~ |

[Back to contents](#contents)

## Metrics, splitters and encoders

### extras: metrics and curves

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| metric/accuracy_score | 1.74 ms<br><sub>1.73–1.83</sub> | 494 ms<br><sub>493–501</sub> | 283.38× ~ | 1.69 ms<br><sub>1.68–1.71</sub> | 492 ms<br><sub>491–493</sub> | 290.21× |
| metric/average_precision_score | 59.6 ms<br><sub>59.4–59.8</sub> | 1.24 s<br><sub>1.24–1.25</sub> | 20.88× | 43.3 ms<br><sub>42.8–44.1</sub> | 1.24 s<br><sub>1.24–1.25</sub> | 28.67× |
| metric/balanced_accuracy_score | 13.5 ms<br><sub>13.4–13.5</sub> | 1.61 s<br><sub>1.60–1.62</sub> | 119.48× | 5.66 ms<br><sub>5.59–5.75</sub> | 1.59 s<br><sub>1.59–1.60</sub> | 281.36× |
| metric/calibration_curve | 19.5 ms<br><sub>19.4–19.6</sub> | 315 ms<br><sub>314–321</sub> | 16.16× | 19.1 ms<br><sub>18.9–19.4</sub> | 316 ms<br><sub>315–318</sub> | 16.58× |
| metric/classification_report | 28.2 ms<br><sub>27.9–28.5</sub> | 1.65 s<br><sub>1.64–1.66</sub> | 58.72× | 27.4 ms<br><sub>26.8–28</sub> | 1.65 s<br><sub>1.65–1.65</sub> | 60.21× |
| metric/compute_sample_weight | 26.1 ms<br><sub>25.9–26.5</sub> | 673 ms<br><sub>670–675</sub> | 25.80× | 11.4 ms<br><sub>11.3–11.5</sub> | 672 ms<br><sub>671–676</sub> | 59.08× |
| metric/confusion_matrix | 28 ms<br><sub>27.9–28.1</sub> | 1.57 s<br><sub>1.57–1.58</sub> | 56.19× | 29.2 ms<br><sub>29.1–29.4</sub> | 1.57 s<br><sub>1.57–1.57</sub> | 53.80× |
| metric/f1_score | 27.5 ms<br><sub>27.4–28.2</sub> | 1.24 s<br><sub>1.24–1.25</sub> | 45.17× | 28 ms<br><sub>27.9–28.3</sub> | 1.24 s<br><sub>1.24–1.24</sub> | 44.31× |
| metric/log_loss | 22.8 ms<br><sub>22.6–23.1</sub> | 1.25 s<br><sub>1.24–1.25</sub> | 54.60× | 22.7 ms<br><sub>22.7–23.1</sub> | 1.24 s<br><sub>1.24–1.25</sub> | 54.77× |
| metric/mean_absolute_error | 1.16 ms<br><sub>1.15–1.19</sub> | 2.45 ms<br><sub>2.4–2.71</sub> | 2.11× ~ | 1.1 ms<br><sub>1.09–1.13</sub> | 2.42 ms<br><sub>2.39–2.58</sub> | 2.19× |
| metric/mean_squared_error | 2.37 ms<br><sub>2.36–2.4</sub> | 2.48 ms<br><sub>2.41–2.61</sub> | 1.05× ~ | 2.28 ms<br><sub>2.27–2.31</sub> | 2.48 ms<br><sub>2.42–2.69</sub> | 1.09× ~ |
| metric/precision_recall_curve | 51.6 ms<br><sub>51.3–51.9</sub> | 375 ms<br><sub>374–378</sub> | 7.26× | 35.9 ms<br><sub>35.2–36.3</sub> | 375 ms<br><sub>374–376</sub> | 10.43× |
| metric/precision_score | 27.5 ms<br><sub>27.3–27.8</sub> | 1.26 s<br><sub>1.25–1.26</sub> | 45.68× | 28.1 ms<br><sub>28–30</sub> | 1.26 s<br><sub>1.26–1.26</sub> | 44.75× |
| metric/r2_score | 5.08 ms<br><sub>5.06–5.12</sub> | 5.09 ms<br><sub>4.88–5.66</sub> | 1.00× ~ | 4.93 ms<br><sub>4.9–4.98</sub> | 4.89 ms<br><sub>4.84–5</sub> | **0.99×** |
| metric/recall_score | 27.5 ms<br><sub>27.4–27.6</sub> | 1.26 s<br><sub>1.23–1.26</sub> | 45.72× | 28.1 ms<br><sub>28–28.3</sub> | 1.24 s<br><sub>1.23–1.24</sub> | 44.07× |
| metric/roc_auc_score | 53.1 ms<br><sub>52.6–53.5</sub> | 1.12 s<br><sub>1.12–1.13</sub> | 21.13× | 36.4 ms<br><sub>35.9–36.8</sub> | 1.11 s<br><sub>1.11–1.12</sub> | 30.60× |
| metric/roc_curve | 51.7 ms<br><sub>51.5–51.9</sub> | 389 ms<br><sub>387–393</sub> | 7.53× | 35.8 ms<br><sub>35.3–36</sub> | 388 ms<br><sub>387–392</sub> | 10.84× |
| metric/root_mean_squared_error | 2.37 ms<br><sub>2.36–2.41</sub> | 2.46 ms<br><sub>2.42–2.55</sub> | 1.04× ~ | 2.28 ms<br><sub>2.26–2.33</sub> | 2.44 ms<br><sub>2.42–2.54</sub> | 1.07× |
| summary/LinearRegression | 121 ms<br><sub>121–122</sub> | 1.62 s<br><sub>1.62–1.62</sub> | 13.35× | 66.7 ms<br><sub>66.2–67.7</sub> | 1.63 s<br><sub>1.61–1.64</sub> | 24.37× |
| cross_val_score/DecisionTreeClassifier | 564 ms<br><sub>562–569</sub> | 6.15 s<br><sub>6.14–6.21</sub> | 10.90× | 267 ms<br><sub>261–271</sub> | 3.28 s<br><sub>3.20–3.34</sub> | 12.29× |
| oof/LogisticRegression | 915 ms<br><sub>913–949</sub> | 2.35 s<br><sub>2.35–2.36</sub> | 2.57× | 433 ms<br><sub>427–439</sub> | 1.58 s<br><sub>1.58–2.12</sub> | 3.66× ~ |

[Back to contents](#contents)

### extras: model charts

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| chart/CalibrationDisplay | 19.5 ms<br><sub>19.5–19.6</sub> | 629 ms<br><sub>627–633</sub> | 32.21× | 19.8 ms<br><sub>19.7–19.9</sub> | 628 ms<br><sub>627–633</sub> | 31.71× |
| chart/ConfusionMatrixDisplay | 41.5 ms<br><sub>41.4–41.8</sub> | 2.10 s<br><sub>2.09–2.10</sub> | 50.50× | 40.5 ms<br><sub>40.3–41.3</sub> | 2.09 s<br><sub>2.09–2.10</sub> | 51.68× |
| chart/PrecisionRecallDisplay | 58.3 ms<br><sub>58.1–59.3</sub> | 1.62 s<br><sub>1.62–1.64</sub> | 27.76× | 41.9 ms<br><sub>41.6–42.6</sub> | 1.62 s<br><sub>1.62–1.63</sub> | 38.61× |
| chart/PredictionErrorDisplay | 1.06 ms<br><sub>1.06–1.07</sub> | 36.9 ms<br><sub>36.2–43</sub> | 34.77× ~ | 1.09 ms<br><sub>1.08–1.1</sub> | 36.8 ms<br><sub>36.3–42.6</sub> | 33.79× ~ |
| chart/RocCurveDisplay | 56.7 ms<br><sub>56.5–57.4</sub> | 406 ms<br><sub>404–474</sub> | 7.15× ~ | 40.4 ms<br><sub>39.9–41.4</sub> | 406 ms<br><sub>404–411</sub> | 10.04× |
| chart_from_estimator/CalibrationDisplay | 29 ms<br><sub>28.8–29.9</sub> | 644 ms<br><sub>643–650</sub> | 22.24× | 24.9 ms<br><sub>24.3–25.4</sub> | 698 ms<br><sub>696–705</sub> | 28.02× |
| chart_from_estimator/ConfusionMatrixDisplay | 47.8 ms<br><sub>47.6–48.1</sub> | 2.08 s<br><sub>2.07–2.09</sub> | 43.42× | 44.6 ms<br><sub>43.4–45.7</sub> | 2.12 s<br><sub>2.12–2.13</sub> | 47.60× |
| chart_from_estimator/PrecisionRecallDisplay | 65.6 ms<br><sub>64.3–68.9</sub> | 1.64 s<br><sub>1.63–1.64</sub> | 24.93× ~ | 46.9 ms<br><sub>46.4–47.4</sub> | 1.69 s<br><sub>1.69–1.70</sub> | 36.02× |
| chart_from_estimator/PredictionErrorDisplay | 1.07 ms<br><sub>1.06–1.07</sub> | 37.5 ms<br><sub>36.8–44.6</sub> | 35.20× ~ | 1.13 ms<br><sub>1.11–1.14</sub> | 37.5 ms<br><sub>36.8–43.1</sub> | 33.28× ~ |
| chart_from_estimator/RocCurveDisplay | 56.9 ms<br><sub>56.6–60.1</sub> | 413 ms<br><sub>410–503</sub> | 7.26× ~ | 44.8 ms<br><sub>43–45.6</sub> | 466 ms<br><sub>464–471</sub> | 10.40× |

[Back to contents](#contents)

### extras: encoders and splitters

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| fit/ExtraTreesClassifier | 3.46 s<br><sub>3.45–3.47</sub> | 5.14 s<br><sub>5.11–5.29</sub> | 1.49× | 1.09 s<br><sub>1.08–1.10</sub> | 2.51 s<br><sub>2.49–2.53</sub> | 2.31× |
| fit/ExtraTreesRegressor | 10.57 s<br><sub>10.55–10.60</sub> | 16.52 s<br><sub>16.48–16.85</sub> | 1.56× | 3.31 s<br><sub>3.26–3.35</sub> | 5.55 s<br><sub>5.39–5.67</sub> | 1.68× |
| fit/GridSearchCV | 773 ms<br><sub>769–783</sub> | 11.81 s<br><sub>11.73–11.88</sub> | 15.27× | 402 ms<br><sub>390–406</sub> | 6.10 s<br><sub>5.92–6.18</sub> | 15.15× |
| fit/Pipeline(TargetEncoder,Ridge) | 308 ms<br><sub>307–313</sub> | 1.26 s<br><sub>1.26–1.27</sub> | 4.10× | 153 ms<br><sub>149–154</sub> | 1.30 s<br><sub>1.29–1.31</sub> | 8.50× |
| fit/RidgeCV | 313 ms<br><sub>312–314</sub> | 489 ms<br><sub>487–491</sub> | 1.56× | 126 ms<br><sub>125–127</sub> | 579 ms<br><sub>567–583</sub> | 4.59× |
| fit/StackingClassifier | 1.93 s<br><sub>1.93–1.95</sub> | 8.85 s<br><sub>8.81–8.93</sub> | 4.58× | 811 ms<br><sub>789–824</sub> | 5.33 s<br><sub>5.29–5.38</sub> | 6.57× |
| fit_transform/CountEncoder | 148 ms<br><sub>147–149</sub> | 1.38 s<br><sub>1.37–1.39</sub> | 9.30× | 58.8 ms<br><sub>57.8–59.9</sub> | 1.37 s<br><sub>1.36–1.38</sub> | 23.38× |
| fit_transform/KBinsDiscretizer | 117 ms<br><sub>116–118</sub> | 146 ms<br><sub>145–147</sub> | 1.25× | 72.1 ms<br><sub>70.8–74.3</sub> | 146 ms<br><sub>145–149</sub> | 2.02× |
| fit_transform/QuantileTransformer | 94.5 ms<br><sub>94.2–95.6</sub> | 285 ms<br><sub>284–287</sub> | 3.01× | 46.3 ms<br><sub>42–50.4</sub> | 285 ms<br><sub>284–287</sub> | 6.17× ~ |
| fit_transform/TargetEncoder | 221 ms<br><sub>220–222</sub> | 1.23 s<br><sub>1.22–1.26</sub> | 5.58× | 113 ms<br><sub>112–118</sub> | 1.21 s<br><sub>1.20–1.21</sub> | 10.69× |
| cached/fit_transform/CountEncoder | 83.9 ms<br><sub>83.2–84.8</sub> |  |  | 36.5 ms<br><sub>35.6–37.1</sub> |  |  |
| split/KFold | 24 ms<br><sub>23.8–24.3</sub> | 30 ms<br><sub>29.7–42.5</sub> | 1.25× ~ | 24.5 ms<br><sub>24.4–24.8</sub> | 29.9 ms<br><sub>29.6–30.3</sub> | 1.22× |
| split/StratifiedKFold | 46.8 ms<br><sub>46.6–47.3</sub> | 463 ms<br><sub>462–467</sub> | 9.88× | 47.7 ms<br><sub>47.4–48.3</sub> | 460 ms<br><sub>458–461</sub> | 9.65× |

[Back to contents](#contents)

## Settings, pipelines, save and load

### coverage: fit

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| fit/BaggingRegressor(LinearRegression) | 67.5 ms<br><sub>66.8–68.2</sub> | 222 ms<br><sub>219–226</sub> | 3.29× | 30.8 ms<br><sub>30.2–31.2</sub> | 284 ms<br><sub>279–347</sub> | 9.23× ~ |
| fit/ExtraTreesRegressor/oob_score | 1.06 s<br><sub>1.06–1.06</sub> | 1.44 s<br><sub>1.43–1.46</sub> | 1.36× | 364 ms<br><sub>349–371</sub> | 500 ms<br><sub>498–519</sub> | 1.37× |
| fit/HistGradientBoostingRegressor/absolute_error | 684 ms<br><sub>680–687</sub> | 853 ms<br><sub>851–859</sub> | 1.25× | 591 ms<br><sub>587–596</sub> | 549 ms<br><sub>544–557</sub> | **0.93×** |
| fit/HistGradientBoostingRegressor/early_stopping | 477 ms<br><sub>475–481</sub> | 645 ms<br><sub>643–651</sub> | 1.35× | 379 ms<br><sub>376–384</sub> | 335 ms<br><sub>332–347</sub> | **0.88×** |
| fit/HistGradientBoostingRegressor/gamma | 579 ms<br><sub>576–584</sub> | 792 ms<br><sub>790–797</sub> | 1.37× | 425 ms<br><sub>423–447</sub> | 360 ms<br><sub>357–363</sub> | **0.85×** |
| fit/HistGradientBoostingRegressor/poisson | 633 ms<br><sub>631–637</sub> | 794 ms<br><sub>791–797</sub> | 1.25× | 456 ms<br><sub>452–459</sub> | 368 ms<br><sub>362–378</sub> | **0.81×** |
| fit/HistGradientBoostingRegressor/quantile | 726 ms<br><sub>724–746</sub> | 1.01 s<br><sub>1.01–1.03</sub> | 1.40× | 605 ms<br><sub>597–614</sub> | 654 ms<br><sub>647–662</sub> | 1.08× |
| fit/LGBMRegressor/fair | 643 ms<br><sub>642–652</sub> | 535 ms<br><sub>530–546</sub> | **0.83×** | 430 ms<br><sub>428–436</sub> | 187 ms<br><sub>185–204</sub> | **0.44×** |
| fit/LGBMRegressor/gamma | 583 ms<br><sub>580–586</sub> | 613 ms<br><sub>609–617</sub> | 1.05× | 450 ms<br><sub>448–453</sub> | 210 ms<br><sub>208–218</sub> | **0.47×** |
| fit/LGBMRegressor/huber | 511 ms<br><sub>507–515</sub> | 671 ms<br><sub>667–678</sub> | 1.31× | 417 ms<br><sub>414–423</sub> | 223 ms<br><sub>220–242</sub> | **0.53×** |
| fit/LGBMRegressor/mape | 751 ms<br><sub>748–757</sub> | 1.99 s<br><sub>1.97–2.01</sub> | 2.65× | 665 ms<br><sub>659–668</sub> | 1.02 s<br><sub>1.01–1.04</sub> | 1.54× |
| fit/LGBMRegressor/poisson | 709 ms<br><sub>706–720</sub> | 707 ms<br><sub>703–719</sub> | **1.00×** | 542 ms<br><sub>535–547</sub> | 234 ms<br><sub>233–249</sub> | **0.43×** |
| fit/LGBMRegressor/quantile | 708 ms<br><sub>700–780</sub> | 679 ms<br><sub>677–704</sub> | **0.96×** ~ | 605 ms<br><sub>602–613</sub> | 266 ms<br><sub>263–340</sub> | **0.44×** ~ |
| fit/LGBMRegressor/regression_l1 | 728 ms<br><sub>723–735</sub> | 727 ms<br><sub>705–742</sub> | **1.00×** ~ | 635 ms<br><sub>631–642</sub> | 284 ms<br><sub>280–294</sub> | **0.45×** |
| fit/LGBMRegressor/tweedie | 647 ms<br><sub>646–653</sub> | 681 ms<br><sub>675–684</sub> | 1.05× | 475 ms<br><sub>474–481</sub> | 229 ms<br><sub>224–240</sub> | **0.48×** |
| fit/RandomForestRegressor/oob_score | 952 ms<br><sub>951–965</sub> | 2.83 s<br><sub>2.82–2.85</sub> | 2.97× | 317 ms<br><sub>315–329</sub> | 903 ms<br><sub>885–913</sub> | 2.84× |
| fit/StackingRegressor/passthrough | 181 ms<br><sub>180–181</sub> | 877 ms<br><sub>874–880</sub> | 4.85× | 66.4 ms<br><sub>65.1–67.9</sub> | 730 ms<br><sub>719–751</sub> | 10.99× |
| fit/XGBRegressor/count:poisson | 646 ms<br><sub>642–650</sub> | 651 ms<br><sub>645–658</sub> | 1.01× | 336 ms<br><sub>332–342</sub> | 239 ms<br><sub>236–296</sub> | **0.71×** ~ |
| fit/XGBRegressor/reg:absoluteerror | 629 ms<br><sub>627–635</sub> | 699 ms<br><sub>693–709</sub> | 1.11× | 335 ms<br><sub>330–337</sub> | 338 ms<br><sub>324–356</sub> | 1.01× |
| fit/XGBRegressor/reg:gamma | 565 ms<br><sub>562–573</sub> | 523 ms<br><sub>518–721</sub> | **0.93×** ~ | 308 ms<br><sub>304–313</sub> | 198 ms<br><sub>195–239</sub> | **0.64×** ~ |
| fit/XGBRegressor/reg:pseudohubererror | 246 ms<br><sub>244–255</sub> | 242 ms<br><sub>237–247</sub> | **0.98×** | 118 ms<br><sub>117–126</sub> | 90 ms<br><sub>88.8–99.3</sub> | **0.76×** ~ |
| fit/XGBRegressor/reg:quantileerror | 728 ms<br><sub>725–730</sub> | 819 ms<br><sub>813–827</sub> | 1.13× | 374 ms<br><sub>372–378</sub> | 326 ms<br><sub>323–342</sub> | **0.87×** |
| fit/XGBRegressor/reg:tweedie | 606 ms<br><sub>600–611</sub> | 652 ms<br><sub>648–659</sub> | 1.08× | 322 ms<br><sub>319–326</sub> | 224 ms<br><sub>219–234</sub> | **0.69×** |
| fit_eval_set/HistGradientBoostingClassifier | 151 ms<br><sub>150–151</sub> | 228 ms<br><sub>228–230</sub> | 1.51× | 165 ms<br><sub>159–171</sub> | 153 ms<br><sub>150–153</sub> | **0.92×** |
| fit_eval_set/HistGradientBoostingRegressor | 456 ms<br><sub>455–461</sub> | 619 ms<br><sub>617–624</sub> | 1.36× | 354 ms<br><sub>351–359</sub> | 316 ms<br><sub>314–331</sub> | **0.89×** |
| fit_eval_set/LGBMClassifier | 145 ms<br><sub>144–154</sub> | 141 ms<br><sub>141–143</sub> | **0.97×** ~ | 161 ms<br><sub>157–165</sub> | 73.4 ms<br><sub>71.8–75.5</sub> | **0.45×** |
| fit_eval_set/LGBMRegressor | 466 ms<br><sub>464–470</sub> | 531 ms<br><sub>527–537</sub> | 1.14× | 358 ms<br><sub>355–361</sub> | 191 ms<br><sub>187–204</sub> | **0.53×** |
| fit_eval_set/XGBClassifier | 56.3 ms<br><sub>55.6–56.9</sub> | 65.6 ms<br><sub>65.1–66.4</sub> | 1.17× | 49.7 ms<br><sub>48.8–53.6</sub> | 32.9 ms<br><sub>32.1–34.4</sub> | **0.66×** |
| fit_eval_set/XGBRegressor | 246 ms<br><sub>245–250</sub> | 355 ms<br><sub>349–359</sub> | 1.44× | 133 ms<br><sub>132–136</sub> | 133 ms<br><sub>130–146</sub> | 1.00× ~ |

[Back to contents](#contents)

### coverage: pipelines and preprocessing

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| pipeline/fit/LogisticRegression | 267 ms<br><sub>265–269</sub> | 1.09 s<br><sub>1.08–1.09</sub> | 4.07× | 142 ms<br><sub>141–146</sub> | 1.19 s<br><sub>1.18–1.19</sub> | 8.35× |
| pipeline/fit/Ridge | 343 ms<br><sub>341–346</sub> | 1.05 s<br><sub>1.04–1.05</sub> | 3.06× | 136 ms<br><sub>135–138</sub> | 1.08 s<br><sub>1.07–1.09</sub> | 7.96× |
| pipeline/predict/LogisticRegression | 47.3 ms<br><sub>47.1–47.5</sub> | 56.9 ms<br><sub>56.5–57.4</sub> | 1.20× | 35.3 ms<br><sub>34.8–35.7</sub> | 67.1 ms<br><sub>66–68.7</sub> | 1.90× |
| pipeline/predict/Ridge | 195 ms<br><sub>194–197</sub> | 659 ms<br><sub>656–662</sub> | 3.38× | 75.4 ms<br><sub>73.7–76.5</sub> | 684 ms<br><sub>681–689</sub> | 9.07× |
| pipeline/predict_proba/LogisticRegression | 51.9 ms<br><sub>51.3–52.3</sub> | 58.4 ms<br><sub>58–66.3</sub> | 1.12× ~ | 36.5 ms<br><sub>35.9–37</sub> | 72.2 ms<br><sub>69.8–72.9</sub> | 1.98× |
| pipeline/score/LogisticRegression | 32.1 ms<br><sub>32–32.5</sub> | 565 ms<br><sub>563–567</sub> | 17.61× | 35 ms<br><sub>34.8–35.3</sub> | 615 ms<br><sub>613–619</sub> | 17.55× |
| pipeline/score/Ridge | 200 ms<br><sub>199–201</sub> | 660 ms<br><sub>658–664</sub> | 3.30× | 80.7 ms<br><sub>80.1–81.6</sub> | 688 ms<br><sub>683–703</sub> | 8.52× |
| preprocess/fit/CountEncoder | 63.9 ms<br><sub>63.5–64.3</sub> | 74.9 ms<br><sub>74.3–76.3</sub> | 1.17× | 23 ms<br><sub>22.5–23.2</sub> | 74.7 ms<br><sub>74.3–75.4</sub> | 3.25× |
| preprocess/fit/KBinsDiscretizer | 24.9 ms<br><sub>24.8–25</sub> | 34.3 ms<br><sub>33.7–38.9</sub> | 1.38× ~ | 25 ms<br><sub>24.5–25.3</sub> | 34.3 ms<br><sub>33.8–34.7</sub> | 1.37× |
| preprocess/fit/QuantileTransformer | 11.6 ms<br><sub>11.5–11.7</sub> | 15.5 ms<br><sub>15.2–15.8</sub> | 1.34× | 10.7 ms<br><sub>10.6–11.1</sub> | 15.3 ms<br><sub>15–15.6</sub> | 1.43× |
| preprocess/fit/TargetEncoder | 88.2 ms<br><sub>87.6–90</sub> | 914 ms<br><sub>902–920</sub> | 10.35× | 41 ms<br><sub>40.2–42.3</sub> | 894 ms<br><sub>881–903</sub> | 21.78× |
| preprocess/fit_transform/CountEncoder/normalize | 159 ms<br><sub>158–160</sub> | 861 ms<br><sub>857–863</sub> | 5.41× | 59 ms<br><sub>58.3–60.5</sub> | 860 ms<br><sub>856–864</sub> | 14.56× |
| preprocess/fit_transform/KBinsDiscretizer/kmeans | 155 ms<br><sub>154–159</sub> | 209 ms<br><sub>208–210</sub> | 1.35× | 91.7 ms<br><sub>90.2–94.8</sub> | 190 ms<br><sub>189–193</sub> | 2.07× |
| preprocess/fit_transform/KBinsDiscretizer/ordinal | 76.6 ms<br><sub>76–77.3</sub> | 70.8 ms<br><sub>69.8–72.2</sub> | **0.92×** | 55 ms<br><sub>53.5–57.7</sub> | 70.9 ms<br><sub>69.7–71.9</sub> | 1.29× |
| preprocess/fit_transform/KBinsDiscretizer/uniform | 137 ms<br><sub>136–138</sub> | 137 ms<br><sub>136–138</sub> | 1.00× | 73 ms<br><sub>71.4–76</sub> | 137 ms<br><sub>136–140</sub> | 1.87× |
| preprocess/fit_transform/QuantileTransformer/normal | 283 ms<br><sub>282–284</sub> | 384 ms<br><sub>381–389</sub> | 1.36× | 105 ms<br><sub>90.8–122</sub> | 383 ms<br><sub>381–384</sub> | 3.66× ~ |
| preprocess/fit_transform/SimpleImputer/nulls/add_indicator | 58.9 ms<br><sub>58.5–61.8</sub> | 35.9 ms<br><sub>35.5–37.6</sub> | **0.61×** ~ | 38.9 ms<br><sub>38.1–39.8</sub> | 36.1 ms<br><sub>35.3–38</sub> | **0.93×** |
| preprocess/fit_transform/SimpleImputer/nulls/constant | 21.7 ms<br><sub>21.6–22.4</sub> | 23.2 ms<br><sub>22.7–24.1</sub> | 1.07× ~ | 13.3 ms<br><sub>12.5–13.6</sub> | 23.2 ms<br><sub>22.8–23.9</sub> | 1.75× |
| preprocess/fit_transform/SimpleImputer/nulls/mean | 40.3 ms<br><sub>40.1–40.7</sub> | 27.1 ms<br><sub>26.9–27.9</sub> | **0.67×** | 33.9 ms<br><sub>32.4–34.3</sub> | 27.1 ms<br><sub>26.9–27.3</sub> | **0.80×** |
| preprocess/fit_transform/SimpleImputer/nulls/median | 54.6 ms<br><sub>54–54.8</sub> | 129 ms<br><sub>128–134</sub> | 2.37× | 45.5 ms<br><sub>45.2–46.4</sub> | 129 ms<br><sub>128–130</sub> | 2.83× |
| preprocess/fit_transform/TargetEncoder/binary | 264 ms<br><sub>263–266</sub> | 1.89 s<br><sub>1.88–1.90</sub> | 7.15× | 167 ms<br><sub>163–169</sub> | 1.88 s<br><sub>1.86–1.88</sub> | 11.26× |
| preprocess/fit_transform/TargetEncoder/multiclass | 522 ms<br><sub>520–528</sub> | 4.46 s<br><sub>4.35–4.50</sub> | 8.54× | 300 ms<br><sub>291–319</sub> | 4.36 s<br><sub>4.33–4.38</sub> | 14.52× |
| preprocess/get_feature_names_out/column_transformer | 36.9 µs<br><sub>36.7–37.1</sub> | 49.4 µs<br><sub>47.7–67.3</sub> | 1.34× ~ | 38 µs<br><sub>37.9–38.3</sub> | 48.4 µs<br><sub>47.3–50.1</sub> | 1.27× |
| preprocess/transform/CountEncoder | 97.3 ms<br><sub>96.6–98.1</sub> | 1.35 s<br><sub>1.34–1.36</sub> | 13.90× | 38.9 ms<br><sub>37.8–40.6</sub> | 1.35 s<br><sub>1.33–1.37</sub> | 34.74× |
| preprocess/transform/KBinsDiscretizer | 116 ms<br><sub>116–120</sub> | 117 ms<br><sub>117–118</sub> | 1.01× | 49.1 ms<br><sub>47.3–51.1</sub> | 118 ms<br><sub>117–119</sub> | 2.39× |
| preprocess/transform/QuantileTransformer | 83.8 ms<br><sub>83.5–84.3</sub> | 268 ms<br><sub>268–278</sub> | 3.20× | 35.6 ms<br><sub>34.5–37.9</sub> | 269 ms<br><sub>268–271</sub> | 7.53× |
| preprocess/transform/TargetEncoder | 108 ms<br><sub>107–109</sub> | 603 ms<br><sub>600–618</sub> | 5.59× | 41.8 ms<br><sub>41.3–42.9</sub> | 595 ms<br><sub>591–604</sub> | 14.25× |
| transform/StackingClassifier | 1.59 ms<br><sub>1.56–1.65</sub> | 1.54 ms<br><sub>1.46–2.02</sub> | **0.97×** ~ | 891 µs<br><sub>866–932</sub> | 1.51 ms<br><sub>1.46–1.94</sub> | 1.69× ~ |
| transform/StackingRegressor | 1.5 ms<br><sub>1.49–1.5</sub> | 1.57 ms<br><sub>1.48–1.97</sub> | 1.05× ~ | 930 µs<br><sub>895–963</sub> | 1.54 ms<br><sub>1.46–1.69</sub> | 1.66× ~ |

[Back to contents](#contents)

### coverage: metrics, charts and searches

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| metric/confusion_matrix/normalize | 26.6 ms<br><sub>26.3–26.6</sub> | 1.83 s<br><sub>1.83–1.84</sub> | 68.92× | 27.6 ms<br><sub>26.9–27.9</sub> | 1.83 s<br><sub>1.83–1.84</sub> | 66.22× |
| metric/f1_score/macro | 26.6 ms<br><sub>26.4–26.8</sub> | 1.48 s<br><sub>1.47–1.48</sub> | 55.55× | 27.8 ms<br><sub>27.6–27.9</sub> | 1.47 s<br><sub>1.47–1.48</sub> | 53.01× |
| metric/f1_score/micro | 26.4 ms<br><sub>26.3–26.9</sub> | 1.47 s<br><sub>1.47–1.48</sub> | 55.79× | 27.2 ms<br><sub>27.1–28.2</sub> | 1.48 s<br><sub>1.48–1.49</sub> | 54.52× |
| metric/f1_score/weighted | 26.5 ms<br><sub>26.3–27.6</sub> | 1.45 s<br><sub>1.45–1.46</sub> | 54.87× | 27.6 ms<br><sub>27.5–28.1</sub> | 1.45 s<br><sub>1.45–1.45</sub> | 52.67× |
| metric/precision_score/macro | 26.5 ms<br><sub>26.4–27.1</sub> | 1.49 s<br><sub>1.48–1.50</sub> | 56.40× | 28.4 ms<br><sub>28.2–28.8</sub> | 1.48 s<br><sub>1.48–1.49</sub> | 52.13× |
| metric/precision_score/micro | 26.5 ms<br><sub>26.3–26.9</sub> | 1.48 s<br><sub>1.47–1.48</sub> | 55.81× | 27.4 ms<br><sub>27.2–28.2</sub> | 1.48 s<br><sub>1.47–1.48</sub> | 53.86× |
| metric/precision_score/weighted | 26.5 ms<br><sub>26.4–27</sub> | 1.47 s<br><sub>1.47–1.48</sub> | 55.66× | 28 ms<br><sub>27.8–28.9</sub> | 1.48 s<br><sub>1.47–1.48</sub> | 52.75× |
| metric/recall_score/macro | 26.4 ms<br><sub>26.3–26.9</sub> | 1.48 s<br><sub>1.48–1.48</sub> | 55.95× | 27.8 ms<br><sub>27.7–28</sub> | 1.48 s<br><sub>1.47–1.48</sub> | 53.09× |
| metric/recall_score/micro | 26.3 ms<br><sub>26.2–26.8</sub> | 1.48 s<br><sub>1.47–1.49</sub> | 56.14× | 27.2 ms<br><sub>27.2–27.5</sub> | 1.47 s<br><sub>1.47–1.48</sub> | 54.17× |
| metric/recall_score/weighted | 26.3 ms<br><sub>26.2–26.6</sub> | 1.47 s<br><sub>1.44–1.48</sub> | 56.06× | 27.8 ms<br><sub>27.6–28.1</sub> | 1.45 s<br><sub>1.44–1.45</sub> | 52.12× |
| chart/PredictionErrorDisplay/actual_vs_predicted | 1.04 ms<br><sub>1.04–1.06</sub> | 37.3 ms<br><sub>36.7–47</sub> | 35.78× ~ | 1.07 ms<br><sub>1.06–1.08</sub> | 36.7 ms<br><sub>36.5–41.9</sub> | 34.31× ~ |
| chart_png/CalibrationDisplay | 5.99 ms<br><sub>5.96–6.04</sub> | 57.7 ms<br><sub>57.4–58.3</sub> | 9.63× | 5.96 ms<br><sub>5.92–6.09</sub> | 57.6 ms<br><sub>57.4–58.1</sub> | 9.66× |
| chart_png/ConfusionMatrixDisplay | 5.08 ms<br><sub>5.06–5.19</sub> | 54.5 ms<br><sub>54.3–55.7</sub> | 10.73× | 5.11 ms<br><sub>5.08–5.34</sub> | 54.5 ms<br><sub>54.3–56.5</sub> | 10.66× |
| chart_png/PrecisionRecallDisplay | 27.4 ms<br><sub>27.3–27.5</sub> | 43.5 ms<br><sub>43.1–45.1</sub> | 1.59× | 27.7 ms<br><sub>27.6–27.8</sub> | 43.6 ms<br><sub>43.3–44.2</sub> | 1.57× |
| chart_png/PredictionErrorDisplay | 14.5 ms<br><sub>14.4–14.6</sub> | 60.6 ms<br><sub>60.5–62.4</sub> | 4.19× | 14.5 ms<br><sub>14.5–14.7</sub> | 60.4 ms<br><sub>60.2–60.6</sub> | 4.15× |
| chart_png/RocCurveDisplay | 27.4 ms<br><sub>27.3–27.5</sub> | 48.8 ms<br><sub>48.6–49.1</sub> | 1.78× | 27.5 ms<br><sub>27.4–27.7</sub> | 48.9 ms<br><sub>48.7–49.2</sub> | 1.78× |
| evaluate/LogisticRegression | 301 µs<br><sub>293–306</sub> | 13.3 ms<br><sub>12.7–13.5</sub> | 44.09× ~ | 258 µs<br><sub>254–266</sub> | 13.3 ms<br><sub>13.1–13.3</sub> | 51.41× |
| oof/HistGradientBoostingRegressor | 1.99 s<br><sub>1.98–2.00</sub> | 3.10 s<br><sub>3.08–3.12</sub> | 1.56× | 858 ms<br><sub>851–867</sub> | 1.15 s<br><sub>1.14–1.18</sub> | 1.34× |
| oof/LinearRegression | 27.7 ms<br><sub>27.3–28.2</sub> | 72.9 ms<br><sub>72.5–75.3</sub> | 2.63× | 15.8 ms<br><sub>15.5–16</sub> | 164 ms<br><sub>163–174</sub> | 10.35× |
| oof/LogisticRegression/multiclass | 270 ms<br><sub>269–271</sub> | 507 ms<br><sub>505–512</sub> | 1.88× | 79.2 ms<br><sub>77.6–83.9</sub> | 392 ms<br><sub>380–410</sub> | 4.94× |
| split/StratifiedKFold/multiclass | 45.5 ms<br><sub>45.1–45.7</sub> | 519 ms<br><sub>517–523</sub> | 11.41× | 50.8 ms<br><sub>50.4–51.2</sub> | 517 ms<br><sub>516–521</sub> | 10.17× |
| GridSearchCV/predict | 3.66 ms<br><sub>3.65–3.71</sub> | 4.76 ms<br><sub>4.64–4.84</sub> | 1.30× | 2.56 ms<br><sub>2.54–2.61</sub> | 4.77 ms<br><sub>4.67–5.04</sub> | 1.86× |
| GridSearchCV/predict_proba | 3.21 ms<br><sub>3.18–3.24</sub> | 3.37 ms<br><sub>3.25–4.38</sub> | 1.05× ~ | 2.19 ms<br><sub>2.17–2.3</sub> | 3.44 ms<br><sub>3.25–3.67</sub> | 1.57× ~ |
| GridSearchCV/score | 3.81 ms<br><sub>3.74–3.85</sub> | 77.5 ms<br><sub>77.3–78</sub> | 20.35× | 3.03 ms<br><sub>2.95–3.07</sub> | 77.8 ms<br><sub>77.3–78.2</sub> | 25.69× |

[Back to contents](#contents)

### coverage: save and export

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| save/AdaBoostClassifier | 2.89 ms<br><sub>2.85–2.98</sub> | 8.96 ms<br><sub>8.78–9.21</sub> | 3.09× | 2.92 ms<br><sub>2.89–3.02</sub> | 8.96 ms<br><sub>8.8–9.5</sub> | 3.07× |
| save/BaggingClassifier | 5.78 ms<br><sub>5.63–6.13</sub> | 5.65 ms<br><sub>5.47–5.82</sub> | **0.98×** ~ | 5.79 ms<br><sub>5.73–6.02</sub> | 5.62 ms<br><sub>5.48–5.88</sub> | **0.97×** |
| save/BaggingRegressor | 12.3 ms<br><sub>11.9–20.8</sub> | 16.7 ms<br><sub>16–22.3</sub> | 1.36× ~ | 22.6 ms<br><sub>19.2–32.4</sub> | 16.5 ms<br><sub>15.9–17.9</sub> | **0.73×** ~ |
| save/CatBoostClassifier | 9.56 ms<br><sub>3.92–12.2</sub> | 798 µs<br><sub>775–961</sub> | **0.08×** ~ | 3.93 ms<br><sub>3.82–4.07</sub> | 723 µs<br><sub>639–910</sub> | **0.18×** ~ |
| save/CatBoostRegressor | 3.92 ms<br><sub>3.86–4.05</sub> | 779 µs<br><sub>767–880</sub> | **0.20×** ~ | 5.12 ms<br><sub>4.99–5.48</sub> | 706 µs<br><sub>633–777</sub> | **0.14×** ~ |
| save/DecisionTreeClassifier | 3.63 ms<br><sub>3.56–3.76</sub> | 1.71 ms<br><sub>1.58–1.92</sub> | **0.47×** ~ | 3.64 ms<br><sub>3.59–3.77</sub> | 1.71 ms<br><sub>1.62–1.82</sub> | **0.47×** ~ |
| save/DecisionTreeRegressor | 10.4 ms<br><sub>10.2–11.2</sub> | 11.1 ms<br><sub>10.5–11.4</sub> | 1.07× ~ | 19.8 ms<br><sub>18.9–22.9</sub> | 11.4 ms<br><sub>10.7–12.4</sub> | **0.58×** ~ |
| save/DummyRegressor | 4.84 ms<br><sub>2.8–10.5</sub> | 165 µs<br><sub>160–211</sub> | **0.03×** ~ | 3.86 ms<br><sub>3.76–4.07</sub> | 159 µs<br><sub>124–166</sub> | **0.04×** ~ |
| save/ElasticNet | 2.79 ms<br><sub>2.77–2.89</sub> | 174 µs<br><sub>169–206</sub> | **0.06×** ~ | 2.84 ms<br><sub>2.8–2.92</sub> | 168 µs<br><sub>166–175</sub> | **0.06×** |
| save/ExtraTreesClassifier | 19.7 ms<br><sub>18.4–20.8</sub> | 10.7 ms<br><sub>10.3–11.1</sub> | **0.55×** ~ | 9.32 ms<br><sub>9.03–9.58</sub> | 10.6 ms<br><sub>10.4–11.2</sub> | 1.14× |
| save/ExtraTreesRegressor | 16.9 ms<br><sub>16.2–17.1</sub> | 22.5 ms<br><sub>21.3–23.6</sub> | 1.33× ~ | 32.8 ms<br><sub>29.7–38.4</sub> | 22.8 ms<br><sub>21.9–25.7</sub> | **0.70×** ~ |
| save/HistGradientBoostingClassifier | 3.65 ms<br><sub>3.57–3.83</sub> | 10.5 ms<br><sub>10–11.5</sub> | 2.87× ~ | 11.5 ms<br><sub>10.8–11.9</sub> | 10.3 ms<br><sub>10.1–10.7</sub> | **0.90×** |
| save/HistGradientBoostingRegressor | 3.68 ms<br><sub>3.62–3.77</sub> | 10.7 ms<br><sub>10.4–12.1</sub> | 2.92× ~ | 14.3 ms<br><sub>10.5–21</sub> | 10.8 ms<br><sub>10.2–11</sub> | **0.75×** ~ |
| save/LGBMClassifier | 3.63 ms<br><sub>3.56–11.8</sub> | 3.47 ms<br><sub>3.37–7.07</sub> | **0.96×** ~ | 3.65 ms<br><sub>3.63–3.78</sub> | 3.4 ms<br><sub>3.33–3.56</sub> | **0.93×** |
| save/LGBMRegressor | 3.68 ms<br><sub>3.61–3.8</sub> | 2.85 ms<br><sub>2.73–4.45</sub> | **0.78×** ~ | 4.9 ms<br><sub>4.77–5.12</sub> | 2.89 ms<br><sub>2.84–3.16</sub> | **0.59×** ~ |
| save/Lasso | 3.78 ms<br><sub>2.84–3.93</sub> | 173 µs<br><sub>164–232</sub> | **0.05×** ~ | 2.85 ms<br><sub>2.83–2.9</sub> | 170 µs<br><sub>162–189</sub> | **0.06×** ~ |
| save/LinearRegression | 2.79 ms<br><sub>2.74–2.85</sub> | 211 µs<br><sub>202–239</sub> | **0.08×** ~ | 2.8 ms<br><sub>2.77–2.84</sub> | 199 µs<br><sub>197–208</sub> | **0.07×** |
| save/LogisticRegression | 2.8 ms<br><sub>2.75–2.85</sub> | 304 µs<br><sub>286–332</sub> | **0.11×** ~ | 2.8 ms<br><sub>2.79–2.87</sub> | 278 µs<br><sub>268–300</sub> | **0.10×** ~ |
| save/LogisticRegressionCV | 2.82 ms<br><sub>2.79–2.85</sub> | 551 µs<br><sub>482 µs–2.04 ms</sub> | **0.20×** ~ | 2.81 ms<br><sub>2.78–2.85</sub> | 498 µs<br><sub>476–516</sub> | **0.18×** |
| save/Pipeline(Ridge) | 2.83 ms<br><sub>2.81–2.87</sub> | 883 µs<br><sub>860 µs–34.3 ms</sub> | **0.31×** ~ | 2.86 ms<br><sub>2.82–2.93</sub> | 854 µs<br><sub>810 µs–1.01 ms</sub> | **0.30×** ~ |
| save/RandomForestClassifier | 14.7 ms<br><sub>12.5–20.3</sub> | 6.13 ms<br><sub>5.76–6.78</sub> | **0.42×** ~ | 6.44 ms<br><sub>6.19–6.77</sub> | 5.83 ms<br><sub>5.75–6.64</sub> | **0.91×** ~ |
| save/Ridge | 2.83 ms<br><sub>2.81–2.97</sub> | 163 µs<br><sub>151–212</sub> | **0.06×** ~ | 2.85 ms<br><sub>2.81–2.92</sub> | 149 µs<br><sub>146–158</sub> | **0.05×** |
| save/RidgeCV | 2.79 ms<br><sub>2.77–3.06</sub> | 176 µs<br><sub>168–199</sub> | **0.06×** ~ | 2.81 ms<br><sub>2.77–7.31</sub> | 176 µs<br><sub>168–201</sub> | **0.06×** ~ |
| save/RidgeClassifier | 2.82 ms<br><sub>2.76–3.39</sub> | 279 µs<br><sub>244–342</sub> | **0.10×** ~ | 2.82 ms<br><sub>2.79–2.9</sub> | 249 µs<br><sub>242–312</sub> | **0.09×** ~ |
| save/XGBClassifier | 3.94 ms<br><sub>3.83–4.13</sub> | 2.25 ms<br><sub>1.96–3.41</sub> | **0.57×** ~ | 3.9 ms<br><sub>3.83–4</sub> | 2.23 ms<br><sub>2.2–2.86</sub> | **0.57×** ~ |
| export/CatBoostClassifier | 2.82 ms<br><sub>2.78–2.86</sub> | 6.81 ms<br><sub>6.5–7.31</sub> | 2.41× ~ | 2.82 ms<br><sub>2.8–2.88</sub> | 6.62 ms<br><sub>6.45–7.43</sub> | 2.35× ~ |
| export/LGBMClassifier | 2.67 ms<br><sub>2.62–2.7</sub> | 2.53 ms<br><sub>2.48–3.67</sub> | **0.95×** ~ | 2.66 ms<br><sub>2.6–2.69</sub> | 2.52 ms<br><sub>2.46–5.28</sub> | **0.95×** ~ |
| export/XGBClassifier | 5.99 ms<br><sub>5.83–6.14</sub> | 5.67 ms<br><sub>5.43–6.01</sub> | **0.95×** ~ | 6.01 ms<br><sub>5.86–6.31</sub> | 7.17 ms<br><sub>7.05–7.87</sub> | 1.19× ~ |

[Back to contents](#contents)

### coverage: load

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| load/AdaBoostClassifier | 21.2 µs<br><sub>21.1–21.5</sub> | 7.07 ms<br><sub>6.98–7.45</sub> | 334.12× ~ | 21.7 µs<br><sub>20.9–21.7</sub> | 7.1 ms<br><sub>7.03–7.47</sub> | 328.00× |
| load/BaggingClassifier | 321 µs<br><sub>318–323</sub> | 2.66 ms<br><sub>2.55–3.19</sub> | 8.31× ~ | 328 µs<br><sub>327–333</sub> | 2.78 ms<br><sub>2.6–3.24</sub> | 8.45× ~ |
| load/BaggingRegressor | 2.46 ms<br><sub>2.42–2.48</sub> | 10.7 ms<br><sub>9.89–11.1</sub> | 4.34× ~ | 2.43 ms<br><sub>2.41–2.47</sub> | 10.5 ms<br><sub>10.2–10.9</sub> | 4.32× |
| load/CatBoostClassifier | 61.5 µs<br><sub>60.9–62.4</sub> | 256 µs<br><sub>236–320</sub> | 4.16× ~ | 63.8 µs<br><sub>63.6–64.9</sub> | 244 µs<br><sub>238–264</sub> | 3.82× ~ |
| load/CatBoostRegressor | 59.6 µs<br><sub>59.2–61.6</sub> | 239 µs<br><sub>225–293</sub> | 4.01× ~ | 63.6 µs<br><sub>63.2–64</sub> | 224 µs<br><sub>215–246</sub> | 3.53× ~ |
| load/DecisionTreeClassifier | 24 µs<br><sub>23.8–24.3</sub> | 442 µs<br><sub>410–521</sub> | 18.39× ~ | 25 µs<br><sub>24.8–25.1</sub> | 434 µs<br><sub>409–687</sub> | 17.38× ~ |
| load/DecisionTreeRegressor | 1.8 ms<br><sub>1.77–1.82</sub> | 7.31 ms<br><sub>6.97–8.1</sub> | 4.07× ~ | 1.83 ms<br><sub>1.82–1.83</sub> | 7.13 ms<br><sub>6.89–7.95</sub> | 3.90× ~ |
| load/DummyRegressor | 3.67 µs<br><sub>3.66–3.95</sub> | 93.9 µs<br><sub>71.7–111</sub> | 25.59× ~ | 3.85 µs<br><sub>3.82–3.91</sub> | 66.2 µs<br><sub>64.6–70.5</sub> | 17.22× |
| load/ElasticNet | 7.34 µs<br><sub>7.26–7.39</sub> | 93.1 µs<br><sub>83.9–122</sub> | 12.69× ~ | 7.43 µs<br><sub>7.41–7.48</sub> | 84.8 µs<br><sub>82–97.3</sub> | 11.42× ~ |
| load/ExtraTreesClassifier | 1.33 ms<br><sub>1.31–1.37</sub> | 6.19 ms<br><sub>6.15–6.42</sub> | 4.66× | 1.3 ms<br><sub>1.29–1.32</sub> | 6.23 ms<br><sub>6.13–6.34</sub> | 4.78× |
| load/ExtraTreesRegressor | 3.59 ms<br><sub>3.56–3.63</sub> | 15.1 ms<br><sub>14.9–15.3</sub> | 4.20× | 3.48 ms<br><sub>3.46–3.56</sub> | 14.9 ms<br><sub>14.9–15.1</sub> | 4.29× |
| load/HistGradientBoostingClassifier | 39.3 µs<br><sub>39–40.3</sub> | 6.01 ms<br><sub>5.8–6.21</sub> | 152.88× ~ | 40.1 µs<br><sub>39.2–40.9</sub> | 6.02 ms<br><sub>5.88–6.09</sub> | 150.00× |
| load/HistGradientBoostingRegressor | 50 µs<br><sub>49.4–50.9</sub> | 6.17 ms<br><sub>5.98–6.45</sub> | 123.27× ~ | 50 µs<br><sub>49.7–50.4</sub> | 5.98 ms<br><sub>5.89–6.4</sub> | 119.62× |
| load/LGBMClassifier | 39.8 µs<br><sub>39.5–40.1</sub> | 1.43 ms<br><sub>1.33–1.52</sub> | 35.91× ~ | 40.3 µs<br><sub>40.1–41.1</sub> | 1.41 ms<br><sub>1.34–1.55</sub> | 35.02× ~ |
| load/LGBMRegressor | 39.9 µs<br><sub>39.6–40.5</sub> | 981 µs<br><sub>957 µs–1.36 ms</sub> | 24.55× ~ | 40.3 µs<br><sub>40–40.9</sub> | 1.03 ms<br><sub>906 µs–1.29 ms</sub> | 25.54× ~ |
| load/Lasso | 7.42 µs<br><sub>7.41–7.53</sub> | 86.7 µs<br><sub>83.4–108</sub> | 11.68× ~ | 7.62 µs<br><sub>7.58–7.7</sub> | 83.4 µs<br><sub>82.1–89.7</sub> | 10.95× |
| load/LinearRegression | 7.4 µs<br><sub>7.33–7.61</sub> | 108 µs<br><sub>105–126</sub> | 14.61× ~ | 7.95 µs<br><sub>7.82–8.01</sub> | 105 µs<br><sub>102–113</sub> | 13.15× ~ |
| load/LogisticRegression | 7.63 µs<br><sub>7.59–7.67</sub> | 178 µs<br><sub>173–201</sub> | 23.30× ~ | 7.82 µs<br><sub>7.79–7.89</sub> | 173 µs<br><sub>169–181</sub> | 22.10× |
| load/LogisticRegressionCV | 15.8 µs<br><sub>15.8–16</sub> | 352 µs<br><sub>326–392</sub> | 22.32× ~ | 15.7 µs<br><sub>15.7–15.9</sub> | 343 µs<br><sub>331–366</sub> | 21.87× ~ |
| load/Pipeline(Ridge) | 33.1 µs<br><sub>32.6–33.2</sub> | 684 µs<br><sub>656–724</sub> | 20.65× ~ | 33.7 µs<br><sub>33.4–34.5</sub> | 694 µs<br><sub>676–741</sub> | 20.60× |
| load/RandomForestClassifier | 414 µs<br><sub>411–420</sub> | 3.3 ms<br><sub>3.12–3.91</sub> | 7.98× ~ | 414 µs<br><sub>407–423</sub> | 3.4 ms<br><sub>3.25–3.85</sub> | 8.21× ~ |
| load/Ridge | 6.8 µs<br><sub>6.77–6.85</sub> | 86.4 µs<br><sub>83.6–97.8</sub> | 12.71× ~ | 6.98 µs<br><sub>6.93–7.15</sub> | 83 µs<br><sub>78.4–92.9</sub> | 11.88× ~ |
| load/RidgeCV | 8.37 µs<br><sub>8.28–8.42</sub> | 88.7 µs<br><sub>85.4–112</sub> | 10.60× ~ | 8.71 µs<br><sub>8.68–9.09</sub> | 85.7 µs<br><sub>84.5–94.8</sub> | 9.84× ~ |
| load/RidgeClassifier | 6.77 µs<br><sub>6.71–6.81</sub> | 145 µs<br><sub>141–164</sub> | 21.44× ~ | 7.05 µs<br><sub>7.03–7.47</sub> | 141 µs<br><sub>138–158</sub> | 19.96× ~ |
| load/XGBClassifier | 43.2 µs<br><sub>43.1–44.4</sub> | 1.25 ms<br><sub>1.07–1.54</sub> | 29.02× ~ | 43.7 µs<br><sub>43.4–44</sub> | 1.24 ms<br><sub>1.21–1.85</sub> | 28.33× ~ |

[Back to contents](#contents)

### coverage: load a run from the journal

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| load_run/AdaBoostClassifier | 57.5 µs<br><sub>57.4–58.4</sub> |  |  | 58.1 µs<br><sub>57.8–58.9</sub> |  |  |
| load_run/BaggingClassifier | 360 µs<br><sub>359–366</sub> |  |  | 364 µs<br><sub>361–368</sub> |  |  |
| load_run/BaggingRegressor | 2.29 ms<br><sub>2.27–2.31</sub> |  |  | 2.27 ms<br><sub>2.25–2.33</sub> |  |  |
| load_run/CatBoostClassifier | 131 µs<br><sub>131–133</sub> |  |  | 130 µs<br><sub>129–133</sub> |  |  |
| load_run/CatBoostRegressor | 132 µs<br><sub>132–133</sub> |  |  | 134 µs<br><sub>132–135</sub> |  |  |
| load_run/DecisionTreeClassifier | 40.1 µs<br><sub>40–40.3</sub> |  |  | 40.7 µs<br><sub>40.6–42</sub> |  |  |
| load_run/DecisionTreeRegressor | 278 µs<br><sub>277–280</sub> |  |  | 285 µs<br><sub>282–288</sub> |  |  |
| load_run/DummyRegressor | 10.1 µs<br><sub>10.1–10.2</sub> |  |  | 10.8 µs<br><sub>10.8–10.8</sub> |  |  |
| load_run/ElasticNet | 23.4 µs<br><sub>23.3–23.4</sub> |  |  | 24.4 µs<br><sub>24.3–24.5</sub> |  |  |
| load_run/ExtraTreesClassifier | 1.39 ms<br><sub>1.38–1.39</sub> |  |  | 1.39 ms<br><sub>1.38–1.45</sub> |  |  |
| load_run/ExtraTreesRegressor | 3.69 ms<br><sub>3.67–3.75</sub> |  |  | 3.65 ms<br><sub>3.62–3.67</sub> |  |  |
| load_run/HistGradientBoostingClassifier | 97.1 µs<br><sub>96.6–100</sub> |  |  | 92.1 µs<br><sub>91.7–93.4</sub> |  |  |
| load_run/HistGradientBoostingRegressor | 96.8 µs<br><sub>96.5–98.4</sub> |  |  | 96.4 µs<br><sub>95.8–98</sub> |  |  |
| load_run/LGBMClassifier | 116 µs<br><sub>114–116</sub> |  |  | 109 µs<br><sub>108–111</sub> |  |  |
| load_run/LGBMRegressor | 114 µs<br><sub>113–114</sub> |  |  | 112 µs<br><sub>112–113</sub> |  |  |
| load_run/Lasso | 19.5 µs<br><sub>19.4–19.6</sub> |  |  | 19.8 µs<br><sub>19.7–19.9</sub> |  |  |
| load_run/LinearRegression | 15 µs<br><sub>15–15.1</sub> |  |  | 16 µs<br><sub>15.9–16</sub> |  |  |
| load_run/LogisticRegression | 16.5 µs<br><sub>16.4–16.5</sub> |  |  | 16.7 µs<br><sub>16.7–17.2</sub> |  |  |
| load_run/LogisticRegressionCV | 26.4 µs<br><sub>26.3–26.5</sub> |  |  | 26.5 µs<br><sub>26.3–26.6</sub> |  |  |
| load_run/Pipeline(Ridge) | 207 ms<br><sub>206–210</sub> |  |  | 77.8 ms<br><sub>76.1–79.2</sub> |  |  |
| load_run/RandomForestClassifier | 416 µs<br><sub>414–426</sub> |  |  | 430 µs<br><sub>424–436</sub> |  |  |
| load_run/RandomForestRegressor | 2.26 ms<br><sub>2.24–2.29</sub> |  |  | 2.23 ms<br><sub>2.21–2.31</sub> |  |  |
| load_run/Ridge | 15.5 µs<br><sub>15.4–15.6</sub> |  |  | 16.5 µs<br><sub>16.4–16.5</sub> |  |  |
| load_run/RidgeCV | 26.8 µs<br><sub>26.7–27</sub> |  |  | 28 µs<br><sub>28–28.9</sub> |  |  |
| load_run/RidgeClassifier | 12.6 µs<br><sub>12.5–12.6</sub> |  |  | 12.8 µs<br><sub>12.7–13</sub> |  |  |
| load_run/XGBClassifier | 97.9 µs<br><sub>97.3–99.6</sub> |  |  | 99.8 µs<br><sub>99.5–101</sub> |  |  |
| load_run/XGBRegressor | 114 µs<br><sub>113–116</sub> |  |  | 120 µs<br><sub>117–123</sub> |  |  |

[Back to contents](#contents)

### Save, load and export (`persist`)

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| export/XGBRegressor | 19.1 ms<br><sub>18.9–19.3</sub> | 18.9 ms<br><sub>17.7–19.3</sub> | **0.99×** ~ | 19.2 ms<br><sub>19.1–19.6</sub> | 22 ms<br><sub>20.7–22.7</sub> | 1.15× |
| load/RandomForestRegressor | 889 ms<br><sub>884–893</sub> | 3.38 s<br><sub>2.54–3.81</sub> | 3.80× ~ | 907 ms<br><sub>890–915</sub> | 2.89 s<br><sub>2.81–3.06</sub> | 3.19× |
| load/XGBRegressor | 202 µs<br><sub>200–204</sub> | 3.32 ms<br><sub>3.17–4.15</sub> | 16.40× ~ | 213 µs<br><sub>205–218</sub> | 3.82 ms<br><sub>3.68–5.12</sub> | 17.89× ~ |
| save/RandomForestRegressor | 1.61 s<br><sub>1.57–1.83</sub> | 2.32 s<br><sub>2.02–3.58</sub> | 1.44× ~ | 1.81 s<br><sub>1.64–2.12</sub> | 2.18 s<br><sub>2.11–3.90</sub> | 1.21× ~ |
| save/XGBRegressor | 5.5 ms<br><sub>5.35–5.69</sub> | 5.2 ms<br><sub>4.47–6.03</sub> | **0.95×** ~ | 13.9 ms<br><sub>12.6–14.4</sub> | 6.72 ms<br><sub>5.66–10.2</sub> | **0.48×** ~ |
| native/export/CatBoostRegressor | 862 µs<br><sub>850–897</sub> | 3.67 ms<br><sub>3.54–4.34</sub> | 4.26× ~ | 866 µs<br><sub>850–886</sub> | 3.92 ms<br><sub>3.56–4.33</sub> | 4.53× ~ |
| native/export/LGBMRegressor | 818 µs<br><sub>785–833</sub> | 1.13 ms<br><sub>1.04–1.61</sub> | 1.38× ~ | 819 µs<br><sub>799–829</sub> | 596 µs<br><sub>569 µs–1.09 ms</sub> | **0.73×** ~ |
| native/export/XGBRegressor | 2.42 ms<br><sub>2.4–2.43</sub> | 1.99 ms<br><sub>1.91–2.33</sub> | **0.82×** ~ | 2.08 ms<br><sub>2.05–2.12</sub> | 2.34 ms<br><sub>2.29–2.41</sub> | 1.13× |
| native/predict/CatBoostRegressor | 152 µs<br><sub>149–155</sub> | 232 µs<br><sub>213–273</sub> | 1.53× ~ | 143 µs<br><sub>141–147</sub> | 324 µs<br><sub>313–442</sub> | 2.26× ~ |
| native/predict/LGBMRegressor | 977 µs<br><sub>969 µs–1.01 ms</sub> | 2.31 ms<br><sub>2.22–2.58</sub> | 2.37× ~ | 713 µs<br><sub>689–736</sub> | 619 µs<br><sub>600 µs–1.05 ms</sub> | **0.87×** ~ |
| native/predict/XGBRegressor | 799 µs<br><sub>796–802</sub> | 1.17 ms<br><sub>1.12–1.39</sub> | 1.47× ~ | 571 µs<br><sub>539–599</sub> | 839 µs<br><sub>820 µs–1.06 ms</sub> | 1.47× ~ |

[Back to contents](#contents)

## The stats and chart cache

rusmlai's own cache files. Python has no counterpart.

### Cache files (`cache`)

| benchmark | rusmlai, one core | Python, one core | ratio | rusmlai, all cores | Python, all cores | ratio |
|---|---|---|---|---|---|---|
| append_plot | 9.65 µs<br><sub>9.38–10.6</sub> |  |  | 9.82 µs<br><sub>9.57–10.5</sub> |  |  |
| cache_path | 0.213 µs<br><sub>0.206–0.22</sub> |  |  | 0.205 µs<br><sub>0.199–0.21</sub> |  |  |
| file_fingerprint | 0.631 µs<br><sub>0.608–0.667</sub> |  |  | 0.623 µs<br><sub>0.604–0.71</sub> |  |  |
| read_columns | 16.3 µs<br><sub>16–17.5</sub> |  |  | 16.8 µs<br><sub>16.6–17.7</sub> |  |  |
| read_plots/10 | 14.9 µs<br><sub>14.3–16</sub> |  |  | 15.3 µs<br><sub>15–15.6</sub> |  |  |
| read_plots/1000 | 1.28 ms<br><sub>1.25–1.4</sub> |  |  | 1.31 ms<br><sub>1.3–1.35</sub> |  |  |
| write_columns | 58.2 µs<br><sub>54.1–63.3</sub> |  |  | 59 µs<br><sub>55.7–67.2</sub> |  |  |
| plot/hit | 0.19 µs<br><sub>0.188–0.217</sub> |  |  | 0.265 µs<br><sub>0.259–0.287</sub> |  |  |
| plot/miss | 12.7 µs<br><sub>12.2–15.9</sub> |  |  | 13 µs<br><sub>12.5–17.9</sub> |  |  |

[Back to contents](#contents)

## Find a model or class

Every table that has a row for it.

| name | tables |
|---|---|
| AdaBoostClassifier | [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [AdaBoost with 100 rounds, S6E12](#adaboost-with-100-rounds-s6e12) · [models: boosting](#models-boosting) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| BaggingClassifier | [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [models: forests](#models-forests) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| BaggingRegressor | [Regression on S6E1](#regression-on-s6e1) · [models: forests](#models-forests) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| CalibrationDisplay | [extras: model charts](#extras-model-charts) · [coverage: metrics, charts and searches](#coverage-metrics-charts-and-searches) |
| CatBoostClassifier | [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [CatBoost](#catboost-catboost) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| CatBoostRegressor | [Regression on S6E1](#regression-on-s6e1) · [CatBoost](#catboost-catboost) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) · [Save, load and export](#save-load-and-export-persist) |
| CategoricalNB | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| ConfusionMatrixDisplay | [extras: model charts](#extras-model-charts) · [coverage: metrics, charts and searches](#coverage-metrics-charts-and-searches) |
| CountEncoder | [extras: encoders and splitters](#extras-encoders-and-splitters) · [coverage: pipelines and preprocessing](#coverage-pipelines-and-preprocessing) |
| DecisionBoundaryDisplay | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| DecisionTreeClassifier | [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [models: trees](#models-trees) · [extras: metrics and curves](#extras-metrics-and-curves) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| DecisionTreeRegressor | [Regression on S6E1](#regression-on-s6e1) · [models: trees](#models-trees) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| DummyRegressor | [Regression on S6E1](#regression-on-s6e1) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| ElasticNet | [Regression on S6E1](#regression-on-s6e1) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| ExtraTreesClassifier | [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [extras: encoders and splitters](#extras-encoders-and-splitters) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| ExtraTreesRegressor | [Regression on S6E1](#regression-on-s6e1) · [extras: encoders and splitters](#extras-encoders-and-splitters) · [coverage: fit](#coverage-fit) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| GaussianNB | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| GridSearchCV | [models: boosting](#models-boosting) · [extras: encoders and splitters](#extras-encoders-and-splitters) · [coverage: metrics, charts and searches](#coverage-metrics-charts-and-searches) |
| GroupKFold | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| HillClimbing | [Hill climbing](#hill-climbing-hill) |
| HistGradientBoostingClassifier | [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [models: boosting](#models-boosting) · [coverage: fit](#coverage-fit) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| HistGradientBoostingRegressor | [Regression on S6E1](#regression-on-s6e1) · [models: boosting](#models-boosting) · [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) · [coverage: fit](#coverage-fit) · [coverage: metrics, charts and searches](#coverage-metrics-charts-and-searches) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| KBinsDiscretizer | [extras: encoders and splitters](#extras-encoders-and-splitters) · [coverage: pipelines and preprocessing](#coverage-pipelines-and-preprocessing) |
| KFold | [extras: encoders and splitters](#extras-encoders-and-splitters) |
| Lasso | [Regression on S6E1](#regression-on-s6e1) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| LearningCurveDisplay | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| LGBMClassifier | [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [models: gradient boosting libraries](#models-gradient-boosting-libraries) · [coverage: fit](#coverage-fit) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| LGBMRanker | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| LGBMRegressor | [Regression on S6E1](#regression-on-s6e1) · [models: gradient boosting libraries](#models-gradient-boosting-libraries) · [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) · [coverage: fit](#coverage-fit) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) · [Save, load and export](#save-load-and-export-persist) |
| LinearExplainer | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| LinearRegression | [Regression on S6E1](#regression-on-s6e1) · [models: linear models](#models-linear-models) · [extras: metrics and curves](#extras-metrics-and-curves) · [coverage: metrics, charts and searches](#coverage-metrics-charts-and-searches) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| LogisticRegression | [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [models: logistic regression](#models-logistic-regression) · [extras: metrics and curves](#extras-metrics-and-curves) · [coverage: pipelines and preprocessing](#coverage-pipelines-and-preprocessing) · [coverage: metrics, charts and searches](#coverage-metrics-charts-and-searches) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| LogisticRegressionCV | [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [models: logistic regression](#models-logistic-regression) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| PCA | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| PrecisionRecallDisplay | [extras: model charts](#extras-model-charts) · [coverage: metrics, charts and searches](#coverage-metrics-charts-and-searches) |
| PredictionErrorDisplay | [extras: model charts](#extras-model-charts) · [coverage: metrics, charts and searches](#coverage-metrics-charts-and-searches) |
| QuantileTransformer | [extras: encoders and splitters](#extras-encoders-and-splitters) · [coverage: pipelines and preprocessing](#coverage-pipelines-and-preprocessing) |
| RandomForestClassifier | [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [models: forests](#models-forests) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| RandomForestRegressor | [Regression on S6E1](#regression-on-s6e1) · [models: forests](#models-forests) · [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) · [coverage: fit](#coverage-fit) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) · [Save, load and export](#save-load-and-export-persist) |
| RandomizedSearchCV | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| RandomOverSampler | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| RandomUnderSampler | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| RepeatedKFold | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| Ridge | [Regression on S6E1](#regression-on-s6e1) · [models: linear models](#models-linear-models) · [coverage: pipelines and preprocessing](#coverage-pipelines-and-preprocessing) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| RidgeClassifier | [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [models: logistic regression](#models-logistic-regression) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| RidgeCV | [Regression on S6E1](#regression-on-s6e1) · [extras: encoders and splitters](#extras-encoders-and-splitters) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| RocCurveDisplay | [extras: model charts](#extras-model-charts) · [coverage: metrics, charts and searches](#coverage-metrics-charts-and-searches) |
| ShuffleSplit | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| SimpleImputer | [coverage: pipelines and preprocessing](#coverage-pipelines-and-preprocessing) |
| StackingClassifier | [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [extras: encoders and splitters](#extras-encoders-and-splitters) · [coverage: pipelines and preprocessing](#coverage-pipelines-and-preprocessing) |
| StackingRegressor | [Regression on S6E1](#regression-on-s6e1) · [coverage: fit](#coverage-fit) · [coverage: pipelines and preprocessing](#coverage-pipelines-and-preprocessing) |
| StratifiedKFold | [extras: encoders and splitters](#extras-encoders-and-splitters) · [coverage: metrics, charts and searches](#coverage-metrics-charts-and-searches) |
| TargetEncoder | [extras: encoders and splitters](#extras-encoders-and-splitters) · [coverage: pipelines and preprocessing](#coverage-pipelines-and-preprocessing) |
| TimeSeriesSplit | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| XGBClassifier | [Two classes, S6E12](#two-classes-s6e12) · [Three classes, S6E4](#three-classes-s6e4) · [models: gradient boosting libraries](#models-gradient-boosting-libraries) · [coverage: fit](#coverage-fit) · [coverage: save and export](#coverage-save-and-export) · [coverage: load](#coverage-load) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) |
| XGBRanker | [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) |
| XGBRegressor | [Regression on S6E1](#regression-on-s6e1) · [models: gradient boosting libraries](#models-gradient-boosting-libraries) · [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) · [coverage: fit](#coverage-fit) · [coverage: load a run from the journal](#coverage-load-a-run-from-the-journal) · [Save, load and export](#save-load-and-export-persist) |

[Back to contents](#contents)

## Every row where Python was faster

A row is here if Python was faster on one core or on all cores. A **bold** ratio is the mode where it was. Rows are sorted into faster and slower by the unrounded ratio, so a bold 1.00× means Python was ahead by less than 0.5%. The times are in the table each row links to.

| table | benchmark | ratio, one core | ratio, all cores |
|---|---|---|---|
| [Regression on S6E1](#regression-on-s6e1) | DummyRegressor fit | **0.16×** ~ | **0.16×** |
| [Regression on S6E1](#regression-on-s6e1) | DummyRegressor predict | **0.45×** ~ | 1.72× |
| [Regression on S6E1](#regression-on-s6e1) | XGBRegressor predict | **0.86×** | 1.65× |
| [Regression on S6E1](#regression-on-s6e1) | LGBMRegressor fit | 1.28× | **0.85×** |
| [Two classes, S6E12](#two-classes-s6e12) | XGBClassifier predict | **0.78×** | 1.48× |
| [Two classes, S6E12](#two-classes-s6e12) | LGBMClassifier fit | 1.02× | **0.87×** |
| [Three classes, S6E4](#three-classes-s6e4) | LogisticRegression predict | **0.66×** ~ | 3.32× |
| [Three classes, S6E4](#three-classes-s6e4) | LogisticRegressionCV predict | **0.65×** | 1.89× ~ |
| [Three classes, S6E4](#three-classes-s6e4) | RidgeClassifier predict | **0.63×** | 2.42× |
| [Three classes, S6E4](#three-classes-s6e4) | XGBClassifier fit | **0.97×** | 1.04× |
| [Three classes, S6E4](#three-classes-s6e4) | XGBClassifier predict | **0.66×** | 1.05× |
| [Three classes, S6E4](#three-classes-s6e4) | LGBMClassifier fit | **0.86×** | **0.76×** |
| [Three classes, S6E4](#three-classes-s6e4) | CatBoostClassifier predict | **0.44×** | **0.81×** |
| [Three classes, S6E4](#three-classes-s6e4) | StackingClassifier fit | **0.64×** | 1.20× |
| [models: gradient boosting libraries](#models-gradient-boosting-libraries) | gbm/fit/LGBMClassifier | 1.29× | **0.89×** ~ |
| [models: gradient boosting libraries](#models-gradient-boosting-libraries) | gbm/fit/LGBMRegressor | 1.26× | **0.74×** ~ |
| [models: gradient boosting libraries](#models-gradient-boosting-libraries) | gbm/fit/LGBMRegressor/categorical | 1.31× | **0.82×** |
| [models: gradient boosting libraries](#models-gradient-boosting-libraries) | gbm/predict/XGBRegressor | **0.84×** | **0.78×** |
| [models: gradient boosting libraries](#models-gradient-boosting-libraries) | gbm/predict_proba/XGBClassifier | **0.84×** | **0.73×** ~ |
| [CatBoost](#catboost-catboost) | fit/CatBoostClassifier | 1.17× | **0.93×** ~ |
| [CatBoost](#catboost-catboost) | predict_proba/CatBoostClassifier | **0.90×** ~ | **0.76×** ~ |
| [Hill climbing](#hill-climbing-hill) | predict/HillClimbing | **0.22×** ~ | **0.24×** ~ |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | fit/HistGradientBoostingRegressor/monotonic_cst | 1.43× ~ | **0.76×** |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | fit/LGBMRanker | **0.41×** | **0.36×** |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | fit/LGBMRegressor/dart | 2.05× | **0.96×** ~ |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | fit/LGBMRegressor/goss | 1.30× | **0.53×** |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | fit/LGBMRegressor/interaction_constraints | 1.41× | **0.61×** ~ |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | fit/LGBMRegressor/rf | 1.33× | **0.50×** |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | fit/PCA | **0.73×** | 1.15× |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | fit/PCA/randomized | **0.92×** | 1.24× |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | fit/XGBRanker | **1.00×** | **0.87×** ~ |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | fit/XGBRegressor/monotone_constraints | 1.14× | **0.73×** |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | predict/XGBRanker | **0.86×** | **0.72×** ~ |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | shap/LGBMRegressor | **0.79×** | **0.81×** |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | shap/XGBRegressor | **0.43×** | **0.41×** ~ |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | skops/HistGradientBoostingRegressor | 1.18× ~ | **0.75×** ~ |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | skops/RandomForestRegressor | **0.77×** ~ | **0.75×** |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | split/GroupKFold | **0.34×** ~ | **0.39×** |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | split/TimeSeriesSplit | **0.78×** ~ | **0.77×** ~ |
| [Ranking, SHAP, boosting modes, searches, naive Bayes, PCA, samplers](#ranking-shap-boosting-modes-searches-naive-bayes-pca-samplers-features) | transform/PCA | **0.37×** | **0.48×** |
| [Reading, tables and splits](#reading-tables-and-splits-dataset) | csv_parse | **0.67×** | **0.64×** |
| [Reading, tables and splits](#reading-tables-and-splits-dataset) | read_csv/cold | **0.78×** | 2.05× |
| [Reading, tables and splits](#reading-tables-and-splits-dataset) | read_csv/warm | **0.36×** | **0.44×** |
| [Reading, tables and splits](#reading-tables-and-splits-dataset) | io/read_csv/tsv | **0.77×** | 2.07× |
| [Reading, tables and splits](#reading-tables-and-splits-dataset) | io/read_csv/tsv/warm | **0.35×** | **0.42×** |
| [Reading, tables and splits](#reading-tables-and-splits-dataset) | table/describe | **0.75×** | 1.95× |
| [Reading, tables and splits](#reading-tables-and-splits-dataset) | table/info | **0.07×** ~ | **0.18×** ~ |
| [Column stats](#column-stats-metadata) | stats/categorical/exam_difficulty | **0.88×** | 2.55× |
| [pandas methods](#pandas-methods-clean) | corr | **0.85×** ~ | 1.76× |
| [pandas methods](#pandas-methods-clean) | diff | **0.31×** ~ | **0.47×** |
| [pandas methods](#pandas-methods-clean) | iloc | **0.33×** ~ | **0.25×** ~ |
| [pandas methods](#pandas-methods-clean) | max | **1.00×** | 2.33× |
| [pandas methods](#pandas-methods-clean) | mean | **0.22×** | **0.21×** |
| [pandas methods](#pandas-methods-clean) | nlargest | **0.72×** | **0.81×** |
| [pandas methods](#pandas-methods-clean) | nsmallest | **0.61×** ~ | **0.69×** ~ |
| [pandas methods](#pandas-methods-clean) | std | **0.88×** | **0.93×** |
| [pandas methods](#pandas-methods-clean) | var | **0.86×** | **0.92×** |
| [Transformers](#transformers-preprocess) | fit/imputer_mean | **0.51×** ~ | **0.64×** |
| [Transformers](#transformers-preprocess) | fit_transform/imputer_mean | **0.99×** ~ | 1.27× |
| [Transformers](#transformers-preprocess) | fit/imputer_most_frequent_numeric | **0.94×** | 1.71× |
| [Transformers](#transformers-preprocess) | fit/maxabs_scaler | **0.39×** | **0.83×** ~ |
| [Transformers](#transformers-preprocess) | transform/maxabs_scaler | **0.94×** ~ | 1.44× |
| [Transformers](#transformers-preprocess) | fit_transform/maxabs_scaler | **0.55×** ~ | 1.09× |
| [Transformers](#transformers-preprocess) | fit/minmax_scaler | **0.30×** | **0.49×** |
| [Transformers](#transformers-preprocess) | transform/minmax_scaler | **0.92×** ~ | 1.19× ~ |
| [Transformers](#transformers-preprocess) | fit_transform/minmax_scaler | **0.50×** | **0.82×** |
| [Transformers](#transformers-preprocess) | transform/robust_scaler | **0.91×** | 1.20× |
| [Transformers](#transformers-preprocess) | fit/standard_scaler | **0.88×** | 1.57× ~ |
| [Transformers](#transformers-preprocess) | transform/standard_scaler | **0.91×** ~ | 1.21× ~ |
| [Transformers](#transformers-preprocess) | fit_transform/standard_scaler | **0.88×** | 1.41× ~ |
| [extras: metrics and curves](#extras-metrics-and-curves) | metric/r2_score | 1.00× ~ | **0.99×** |
| [coverage: fit](#coverage-fit) | fit/HistGradientBoostingRegressor/absolute_error | 1.25× | **0.93×** |
| [coverage: fit](#coverage-fit) | fit/HistGradientBoostingRegressor/early_stopping | 1.35× | **0.88×** |
| [coverage: fit](#coverage-fit) | fit/HistGradientBoostingRegressor/gamma | 1.37× | **0.85×** |
| [coverage: fit](#coverage-fit) | fit/HistGradientBoostingRegressor/poisson | 1.25× | **0.81×** |
| [coverage: fit](#coverage-fit) | fit/LGBMRegressor/fair | **0.83×** | **0.44×** |
| [coverage: fit](#coverage-fit) | fit/LGBMRegressor/gamma | 1.05× | **0.47×** |
| [coverage: fit](#coverage-fit) | fit/LGBMRegressor/huber | 1.31× | **0.53×** |
| [coverage: fit](#coverage-fit) | fit/LGBMRegressor/poisson | **1.00×** | **0.43×** |
| [coverage: fit](#coverage-fit) | fit/LGBMRegressor/quantile | **0.96×** ~ | **0.44×** ~ |
| [coverage: fit](#coverage-fit) | fit/LGBMRegressor/regression_l1 | **1.00×** ~ | **0.45×** |
| [coverage: fit](#coverage-fit) | fit/LGBMRegressor/tweedie | 1.05× | **0.48×** |
| [coverage: fit](#coverage-fit) | fit/XGBRegressor/count:poisson | 1.01× | **0.71×** ~ |
| [coverage: fit](#coverage-fit) | fit/XGBRegressor/reg:gamma | **0.93×** ~ | **0.64×** ~ |
| [coverage: fit](#coverage-fit) | fit/XGBRegressor/reg:pseudohubererror | **0.98×** | **0.76×** ~ |
| [coverage: fit](#coverage-fit) | fit/XGBRegressor/reg:quantileerror | 1.13× | **0.87×** |
| [coverage: fit](#coverage-fit) | fit/XGBRegressor/reg:tweedie | 1.08× | **0.69×** |
| [coverage: fit](#coverage-fit) | fit_eval_set/HistGradientBoostingClassifier | 1.51× | **0.92×** |
| [coverage: fit](#coverage-fit) | fit_eval_set/HistGradientBoostingRegressor | 1.36× | **0.89×** |
| [coverage: fit](#coverage-fit) | fit_eval_set/LGBMClassifier | **0.97×** ~ | **0.45×** |
| [coverage: fit](#coverage-fit) | fit_eval_set/LGBMRegressor | 1.14× | **0.53×** |
| [coverage: fit](#coverage-fit) | fit_eval_set/XGBClassifier | 1.17× | **0.66×** |
| [coverage: pipelines and preprocessing](#coverage-pipelines-and-preprocessing) | preprocess/fit_transform/KBinsDiscretizer/ordinal | **0.92×** | 1.29× |
| [coverage: pipelines and preprocessing](#coverage-pipelines-and-preprocessing) | preprocess/fit_transform/SimpleImputer/nulls/add_indicator | **0.61×** ~ | **0.93×** |
| [coverage: pipelines and preprocessing](#coverage-pipelines-and-preprocessing) | preprocess/fit_transform/SimpleImputer/nulls/mean | **0.67×** | **0.80×** |
| [coverage: pipelines and preprocessing](#coverage-pipelines-and-preprocessing) | transform/StackingClassifier | **0.97×** ~ | 1.69× ~ |
| [coverage: save and export](#coverage-save-and-export) | save/BaggingClassifier | **0.98×** ~ | **0.97×** |
| [coverage: save and export](#coverage-save-and-export) | save/BaggingRegressor | 1.36× ~ | **0.73×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/CatBoostClassifier | **0.08×** ~ | **0.18×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/CatBoostRegressor | **0.20×** ~ | **0.14×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/DecisionTreeClassifier | **0.47×** ~ | **0.47×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/DecisionTreeRegressor | 1.07× ~ | **0.58×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/DummyRegressor | **0.03×** ~ | **0.04×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/ElasticNet | **0.06×** ~ | **0.06×** |
| [coverage: save and export](#coverage-save-and-export) | save/ExtraTreesClassifier | **0.55×** ~ | 1.14× |
| [coverage: save and export](#coverage-save-and-export) | save/ExtraTreesRegressor | 1.33× ~ | **0.70×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/HistGradientBoostingClassifier | 2.87× ~ | **0.90×** |
| [coverage: save and export](#coverage-save-and-export) | save/HistGradientBoostingRegressor | 2.92× ~ | **0.75×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/LGBMClassifier | **0.96×** ~ | **0.93×** |
| [coverage: save and export](#coverage-save-and-export) | save/LGBMRegressor | **0.78×** ~ | **0.59×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/Lasso | **0.05×** ~ | **0.06×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/LinearRegression | **0.08×** ~ | **0.07×** |
| [coverage: save and export](#coverage-save-and-export) | save/LogisticRegression | **0.11×** ~ | **0.10×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/LogisticRegressionCV | **0.20×** ~ | **0.18×** |
| [coverage: save and export](#coverage-save-and-export) | save/Pipeline(Ridge) | **0.31×** ~ | **0.30×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/RandomForestClassifier | **0.42×** ~ | **0.91×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/Ridge | **0.06×** ~ | **0.05×** |
| [coverage: save and export](#coverage-save-and-export) | save/RidgeCV | **0.06×** ~ | **0.06×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/RidgeClassifier | **0.10×** ~ | **0.09×** ~ |
| [coverage: save and export](#coverage-save-and-export) | save/XGBClassifier | **0.57×** ~ | **0.57×** ~ |
| [coverage: save and export](#coverage-save-and-export) | export/LGBMClassifier | **0.95×** ~ | **0.95×** ~ |
| [coverage: save and export](#coverage-save-and-export) | export/XGBClassifier | **0.95×** ~ | 1.19× ~ |
| [Save, load and export](#save-load-and-export-persist) | export/XGBRegressor | **0.99×** ~ | 1.15× |
| [Save, load and export](#save-load-and-export-persist) | save/XGBRegressor | **0.95×** ~ | **0.48×** ~ |
| [Save, load and export](#save-load-and-export-persist) | native/export/LGBMRegressor | 1.38× ~ | **0.73×** ~ |
| [Save, load and export](#save-load-and-export-persist) | native/export/XGBRegressor | **0.82×** ~ | 1.13× |
| [Save, load and export](#save-load-and-export-persist) | native/predict/LGBMRegressor | 2.37× ~ | **0.87×** ~ |

[Back to contents](#contents) · [Back to the README](../README.md#speed)
