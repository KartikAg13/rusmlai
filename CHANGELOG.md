# Changelog

## 1.0.1

- Excel files are read with calamine 0.41, which opens some `.xlsx` and `.xlsb` files that 1.0.0 could not.
- A shorter README, with an example that runs from a clone. Every benchmark result is in `benches/RESULTS.md`.
- The library's functions are the same as in 1.0.0.

## 1.0.0

The first release. It needs Rust 1.100 or newer.

### Data

- `read_csv`, `read_parquet`, `read_excel`, `read_sql` (SQLite, PostgreSQL, MySQL) and `to_csv`. Column stats are cached next to the file.
- `info`, `describe`, `metadata`, column roles (identifier and constant columns stay out of a fit) and `information_gain`.
- pandas' methods for cleaning and reshaping: `dropna`, `fillna`, `astype`, `rename`, `query`, `drop_duplicates`, `sample`, `sort_values`, `value_counts`, `merge`, `concat`, `groupby`, `pivot_table`, `melt`, `get_dummies`, `assign`, `rank` and more.

### Charts

- `bar`, `countplot`, `describe_bar`, `pie`, `hist`, `boxplot`, `stripplot`, `violinplot`, `kdeplot`, `qqplot`, `heatmap`, `corrplot`, `scatter`, `plot`, `regplot`, `pairplot`, `missing` and `missing_matrix`, saved as SVG or PNG.
- Model charts: `ConfusionMatrixDisplay`, `RocCurveDisplay`, `PrecisionRecallDisplay`, `PredictionErrorDisplay`, `CalibrationDisplay`, `LearningCurveDisplay`, `DecisionBoundaryDisplay`, SHAP beeswarms and scree plots.

### Preprocessing

- `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`, `SimpleImputer`, `OneHotEncoder`, `OrdinalEncoder`, `LabelEncoder`, `CountEncoder`, `TargetEncoder`, `KBinsDiscretizer`, `QuantileTransformer`, `PCA`, `RandomOverSampler` and `RandomUnderSampler`.
- `ColumnTransformer`, `Pipeline` and `train_test_split`.

### Models

- Linear: `LinearRegression` (with `summary`), `Ridge`, `Lasso`, `ElasticNet`, `RidgeCV`, `RidgeClassifier`, `LogisticRegression`, `LogisticRegressionCV`.
- Trees and ensembles: `DecisionTree*`, `RandomForest*`, `ExtraTrees*`, `Bagging*`, `AdaBoostClassifier`, `HistGradientBoosting*`, `Stacking*`, `HillClimbing`.
- Boosters under their libraries' names: `XGBRegressor`, `XGBClassifier`, `LGBMRegressor`, `LGBMClassifier`, `CatBoostRegressor`, `CatBoostClassifier`.
- Ranking: `XGBRanker`, `LGBMRanker` and `ndcg_score`.
- Also `GaussianNB`, `CategoricalNB` and `DummyRegressor`.
- Monotone and interaction constraints, `class_weight`, DART, GOSS and `warm_start`, on the models whose library has them.

### Evaluation

- scikit-learn's metrics, such as `r2_score`, `mean_squared_error`, `accuracy_score`, `roc_auc_score`, `log_loss`, `classification_report` and `confusion_matrix`.
- `GridSearchCV`, `RandomizedSearchCV`, `cross_val_score`, `cross_val_predict`, `learning_curve` and `validation_curve`.
- `KFold`, `StratifiedKFold`, `GroupKFold`, `ShuffleSplit`, `TimeSeriesSplit` and `RepeatedKFold`.
- SHAP values (`TreeExplainer`, `LinearExplainer`) and `permutation_importance`.

### Saving and loading

- `save` and `load`, the XGBoost, LightGBM and CatBoost model files, and `save_skops` for Python.
- Fitted models are cached next to the data, and every run goes into an offline journal page.
