# `rusmlai` Engineering, Bug & Python-Parity Review

**Reviewed Repository:** `/home/kartikag234/Documents/rusmlai` (`rusmlai v0.9.0`, ~48.5k lines across `src/` and `tests/`)  
**Reference Python Environment Verified Against:** Python `3.15` with `pandas 3.1.1`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `lightgbm 4.7.0` (`catboost` not installed)  
**Review Policy:** Read-only code & behavior audit; **zero repository source/test files were modified**.

---

## Quick Navigation
1. [Executive Summary & Honest Verdict](#1-executive-summary--honest-verdict)
2. [Baseline Test, Lint & Parity Verification Results](#2-baseline-test-lint--parity-verification-results)
3. [Critical & High-Severity Bugs (With Exact Locations & Repros)](#3-critical--high-severity-bugs-with-exact-locations--repros)
4. [Test Suite Critique ("Are Tests Written Just to Pass?")](#4-test-suite-critique-are-tests-written-just-to-pass)
5. [Python Naming, Defaults & Output Parity Audit](#5-python-naming-defaults--output-parity-audit)
6. [Where `rusmlai` Lacks vs the Python ML Ecosystem](#6-where-rusmlai-lacks-vs-the-python-ml-ecosystem)
7. [Redundant Code & Maintainability Audit](#7-redundant-code--maintainability-audit)
8. [Other Notable Findings (Safety, UX, Docs Drift)](#8-other-notable-findings-safety-ux-docs-drift)

---

## 1. Executive Summary & Honest Verdict

**What `rusmlai` already does exceptionally well:**
- **Strong core engineering for tabular supervised ML in pure Rust:** Polars-backed `Dataset`, chunked `faer` linear algebra in [`src/models/design.rs`](file:///home/kartikag234/Documents/rusmlai/src/models/design.rs) / [`src/models/linear.rs`](file:///home/kartikag234/Documents/rusmlai/src/models/linear.rs) / [`src/models/logistic.rs`](file:///home/kartikag234/Documents/rusmlai/src/models/logistic.rs), a fast `u8`/`u16` quantized histogram engine in [`src/models/hist.rs`](file:///home/kartikag234/Documents/rusmlai/src/models/hist.rs), and cached column metadata ([`src/metadata/mod.rs`](file:///home/kartikag234/Documents/rusmlai/src/metadata/mod.rs)) yield genuinely competitive CPU throughput and low memory overhead without Python/C++ FFI headaches.
- **High accuracy on standard tabular happy paths:** When run on clean tabular datasets matching Kaggle S6E1/S6E2 shapes, core metrics, scalers, `LinearRegression`, `Ridge`, `LogisticRegression`, `HistGradientBoosting*`, `XGB*` (at `max_bin <= 255`), and `AdaBoostClassifier` align closely with scikit-learn/XGBoost/LightGBM.
- **Clean compilation & discipline:** Zero Clippy warnings across all targets, thoughtful symlink-safe cache writes (`O_NOFOLLOW`), HTML/SVG escaping, and a cohesive fluent API (`prelude::*`) that compiles into single static binaries.

**Honest verdict on *"defeating Python and its machine learning empire"*:**
At `v0.9.0`, `rusmlai` is **not ready to displace Python's ML stack** outside standard dense tabular workflows (`linear`, `trees`, `RF/ExtraTrees`, `HGB/XGB/LGBM/CatBoost`, basic plots). Beyond large algorithmic gaps (zero unsupervised learning, zero PCA/SVD/kNN/SVM/Naive Bayes/neural nets, zero sparse matrix support, zero text vectorizers, zero Bayesian/randomized tuning, no GPU training), **this review uncovered multiple runtime panics (`index out of bounds` in tree histograms with `max_bins >= 256`, slice panic in `KBinsDiscretizer`), silent mathematical corruption (`-7.0` initial prediction on positive data in weighted LightGBM quantile, slope distortion up to 3× in `regplot` under `.ylim()`, `NaN`/`inf` SVG output on `.hue_order(&[])`, silent `NaN` in `TargetEncoder::smooth(0.0)`), silent cache loss (`Pipeline` + `TargetEncoder`), and pandas behavioral regressions (`Dataset::clip`, `Dataset::value_counts` keeping `NaN`)**. Worse, several existing unit tests gave false confidence because their test inputs skirted the failing branches.

---

## 2. Baseline Test, Lint & Parity Verification Results

Every check below was executed in this review session against the existing working tree:

| Check | Command | Exact Outcome |
|---|---|---|
| Unit + integration + doc tests | `cargo test --offline` | **755 passed, 0 failed, 10 ignored**: `src/lib.rs` (223 passed); `tests/dataset_ops` (3), `tests/errors` (26), `tests/kaggle` (0 run, **8 ignored**), `tests/models` (51), `tests/plot_cache` (4), `tests/plot_edge_cases` (3), `tests/plot_numbers` (6), `tests/preprocess` (4), `tests/properties` (13), `tests/read` (2 passed, **2 ignored** Postgres/MySQL), `tests/read_csv` (8), `tests/roles` (3); Doc-tests (404 passed + 5 passed = 409) |
| Ignored Kaggle fixture suite | `cargo test --test kaggle -- --ignored --nocapture` | **8 passed, 0 failed** in `645.93s` (debug profile; notably printed `s6e2 bag 10 trees leaf 5 seed 0/1/2: ... oob NaN` and `s6e1 bag ... oob NaN`) |
| Linter | `cargo clippy --all-targets --offline` | Exited `0`, **0 warnings** |
| Doc-block Python parity script | `python3 bench-python/doc_python.py` | Exited `1`: **197 of 200 blocks passed**; **3 failed** (`src/models/catboost.rs` lines `1156`, `1234`, `1325`) solely because `catboost` Python package is not installed (`ModuleNotFoundError: No module named 'catboost'`). Emitted `FutureWarning` for `TargetEncoder.shuffle`/`random_state` (removed in sklearn 1.11) and `UndefinedMetricWarning` in `classification_report` |
| Targeted bug reproduction harness | Scratch Rust binary (`verify_bugs`, linked via path to `rusmlai`) vs Python 3.15 scripts | Reproduced every crash, math divergence, state loss, and SVG defect reported in Section 3 |

*(Note: `cargo bench` was **not** run, respecting [`CLAUDE.md`](file:///home/kartikag234/Documents/rusmlai/CLAUDE.md) hang/runtime warnings. Notice also that running `tests/kaggle.rs` wrote cache artifacts into `target/tmp/kaggle/metadata/`.)*

---

## 3. Critical & High-Severity Bugs (With Exact Locations & Repros)

### 3.1 [CRITICAL / PANIC] Out-of-bounds panic in histogram engine for `max_bins >= 256`
- **Where:** [`src/models/hist.rs:1794-1805`](file:///home/kartikag234/Documents/rusmlai/src/models/hist.rs#L1794-L1805), exposed by:
  - [`DecisionTreeClassifier`/`DecisionTreeRegressor::max_bins`](file:///home/kartikag234/Documents/rusmlai/src/models/tree.rs#L1118) (`2..=65_535`)
  - [`XGBRegressor`/`XGBClassifier::max_bin`](file:///home/kartikag234/Documents/rusmlai/src/models/xgboost.rs#L344) (`2..=65_536`)
  - [`LGBMRegressor`/`LGBMClassifier::max_bin`](file:///home/kartikag234/Documents/rusmlai/src/models/lightgbm.rs#L359) (`2..=65_535`)
- **Code defect (`src/models/hist.rs:1799-1801`):**
  ```rust
  } else {
      let mut seen: [u64; 4] = [0; 4];
      self.fill(f, rows, along, h, |bin| seen[bin >> 6] |= 1 << (bin & 63));
  ```
  `seen` is a fixed `[u64; 4]` bitset (256 bits, valid word indices `0..=3`), assuming `bin < 256`. Whenever `Codes::Wide` (`max_bins >= 256` and `slots > 256`), an impure non-leaf child has `rows.len() < slots`, and any row in that child carries `bin >= 256`, `seen[bin >> 6]` panics out of bounds (`bin = 256` -> index `4`).
- **Verified Reproduction:**
  - `DecisionTreeRegressor::new().max_bins(600).max_depth(3).try_fit(&ds, "y")` on 600 rows (`x = 0..600`, `y = 0` for `x < 150` else `100 + (x % 5)`) **panicked** at `src/models/hist.rs:1801:48`: `index out of bounds: the len is 4 but the index is 4`.
  - `XGBRegressor::new().max_bin(600).n_estimators(1).max_depth(3).try_fit(&ds, "y")` **panicked identically** at `src/models/hist.rs:1801:48`.
  - *(Why existing tests missed it: see [Section 4](#4-test-suite-critique-are-tests-written-just-to-pass). Note `LGBMRegressor` didn't hit `slots > 256` on 600 rows only because default `min_data_in_bin = 3` merged bins to `<= 200`; `>= 1800` distinct rows would trigger the exact same panic.)*

---

### 3.2 [CRITICAL / MATH] Weighted quantile interpolation bug in `LightGBM` (`-7.0` on non-negative targets)
- **Where:** [`src/models/boosting.rs:658-669`](file:///home/kartikag234/Documents/rusmlai/src/models/boosting.rs#L658-L669)
- **Code defect:**
  ```rust
  Rules::Lightgbm => {
      let threshold: f64 = cdf[n - 1] * q;
      let at: usize = cdf.partition_point(|c| *c <= threshold).min(n - 1);
      if at == 0 || at == n - 1 {
          return value(at);
      }
      let (v1, v2): (f64, f64) = (value(at - 1), value(at));
      match cdf[at + 1] - cdf[at] >= 1.0 {
          true => (threshold - cdf[at]) / (cdf[at + 1] - cdf[at]) * (v2 - v1) + v1,
          false => v1,
      }
  }
  ```
  1. `cdf.partition_point(|c| *c <= threshold)` finds the first index `at` where `cdf[at] > threshold`, meaning `threshold < cdf[at]` (`cdf[at - 1] <= threshold < cdf[at]`).
  2. Computing `(threshold - cdf[at])` therefore produces a **negative numerator**, extrapolating *backwards* below `v1 = value(at - 1)`.
  3. Checking `cdf[at + 1] - cdf[at] >= 1.0` inspects the *next* bin's weight instead of `(cdf[at] - cdf[at - 1])`!
- **Verified Reproduction (`y = [0.0, 10.0, 20.0, 100.0]`, `sample_weight = [1.0, 1.0, 1.0, 10.0]`, `objective="quantile"`, `alpha=0.1`, `n_estimators=1`, `min_child_samples=100`):**
  - **Python `lightgbm 4.7.0`:** predicts **`+3.0000002`** (linearly interpolating `1.3` between `(w=1 -> 0.0)` and `(w=2 -> 10.0)`).
  - **`rusmlai::LGBMRegressor`:** predicts **`-7.0`** — strictly less than the minimum target value (`0.0`)!
- **Related Validation Bug (`src/models/lightgbm.rs:496-498`):** `LGBMRegressor::alpha` only calls `above_zero("alpha", alpha)`, omitting an upper-bound `< 1.0` check for `quantile`. `LGBMRegressor::new().objective("quantile").alpha(1.5).try_fit(...)` succeeded (`Ok`) silently.

---

### 3.3 [CRITICAL / PANIC] `KBinsDiscretizer` slice-index panic on sub-`1e-8` bin ranges
- **Where:** [`src/preprocess/binning.rs:236-242`](file:///home/kartikag234/Documents/rusmlai/src/preprocess/binning.rs#L236-L242) and panic at `src/preprocess/binning.rs:360:39`
- **Bug:** When quantile edges are closer than `1e-8`, deduplication keeps only `edges[0]`, dropping bins to `< 2` edges without preventing an invalid slice `1..0` downstream in quantile transformation.
- **Verified Reproduction:**
  - `KBinsDiscretizer::new().n_bins(3).strategy("quantile").fit_transform(&ds)` on finite distinct values `[0.0, 1e-9, 2e-9, 3e-9, 4e-9, 5e-9]` prints warning `[rusmlai warning] bins narrower than 1e-8 in column 'x' are removed; consider fewer bins` and **panics**: `slice index starts at 1 but ends at 0` at `src/preprocess/binning.rs:360:39`.
  - *(Note: Python `scikit-learn 1.9.1` `KBinsDiscretizer(n_bins=3, strategy="uniform")` on `[0.0, 2e-9, 5e-9]` returns `[0, 1, 2]` with edges `[0.0, 1.667e-9, 3.333e-9, 5e-9]`.)*

---

### 3.4 [HIGH / MATH] `TargetEncoder::smooth(0.0)` outputs `NaN` on missing fold category
- **Where:** [`src/preprocess/target_encoder.rs:352-353`](file:///home/kartikag234/Documents/rusmlai/src/preprocess/target_encoder.rs#L352-L353)
- **Code defect:**
  ```rust
  match self.smooth {
      Some(m) => (0..k).map(|c| (sums[c] + m * mean) / (counts[c] + m)).collect(),
  ```
  When `smooth(0.0)` (`m == 0.0`) and a category never occurred in the other training folds (`counts[c] == 0.0`, `sums[c] == 0.0`), `(0.0 + 0.0) / (0.0 + 0.0)` produces `NaN`.
- **Verified Reproduction (`c = ["a","a","a","b"], y = [0, 1, 0, 1], smooth = 0.0, cv = 2, shuffle = false`):**
  - **Python `sklearn.preprocessing.TargetEncoder`:** returns `[0.0, 0.0, 0.5, 0.5]` (falls back to prior when denominator is zero).
  - **`rusmlai::TargetEncoder`:** returns `[0.0, 0.0, 0.5, NaN]` (poisons downstream estimators with `NaN`).

---

### 3.5 [HIGH / STATE] `Pipeline` + `TargetEncoder` breaks CSV `ModelCache` persistence & hash consistency
- **Where:** [`src/preprocess/column_transformer.rs:233-242`](file:///home/kartikag234/Documents/rusmlai/src/preprocess/column_transformer.rs#L233-L242) and [`src/pipeline.rs:143-158`](file:///home/kartikag234/Documents/rusmlai/src/pipeline.rs#L143-L158)
- **Code defect:**
  1. When `ColumnTransformer` contains a target-supervised step (`try_fit_with_target`, i.e., `TargetEncoder`), `column_transformer.rs:242` finishes with `Ok(Some(Dataset::new(frame, "")))`, **erasing `metadata.filepath` to `""`**. That directly violates [`docs/data-processing.md:291`](file:///home/kartikag234/Documents/rusmlai/docs/data-processing.md#L291) (*"Transforms now keep the CSV's path (`metadata.filepath`), so a `Pipeline`'s model finds the CSV's model cache"*).
  2. Separately, [`src/pipeline.rs:145`](file:///home/kartikag234/Documents/rusmlai/src/pipeline.rs#L145) hashes `input = self.fit_prep(dataset, &record.target)?` *before* `self.model.try_load_run(&input, run)` (`Line 157`), whereas `try_fit` drops `Identifier` columns via `models::trainable`.
- **Verified Reproduction:** Fitting `Pipeline::new(ColumnTransformer::new().add("te", &["c"], steps![TargetEncoder::new().target_type("continuous")]).remainder("passthrough"), LinearRegression::new())` on a `read_csv` dataset with `set_cache(true)` returned `Ok(())`, yet `pipe.model.run().is_some()` was **`false`** and `metadata/models/` was never created.

---

### 3.6 [HIGH / PARITY] `Dataset` pandas regressions (`clip`, `value_counts`, `round`, `melt`, `fillna`)
- **Where:** [`src/dataset/clean.rs:219-227`](file:///home/kartikag234/Documents/rusmlai/src/dataset/clean.rs#L219-L227), [`src/dataset/clean.rs:520-525`](file:///home/kartikag234/Documents/rusmlai/src/dataset/clean.rs#L520-L525), [`src/dataset/ops.rs:370-373`](file:///home/kartikag234/Documents/rusmlai/src/dataset/ops.rs#L370-L373), [`src/dataset/ops.rs:1090-1104`](file:///home/kartikag234/Documents/rusmlai/src/dataset/ops.rs#L1090-L1104), [`src/dataset/ops.rs:1129-1132`](file:///home/kartikag234/Documents/rusmlai/src/dataset/ops.rs#L1129-L1132)
- **Verified Reproductions vs `pandas 3.1.1`:**
  1. **`Dataset::clip(8.0, 2.0)` (`lower > upper`):** `ops.rs:1093-1098` tests both conditions against the *original* `col(c)`. On `[1.0, 5.0, 10.0, f64::NAN]`:
     - **Python `pandas`:** `[2.0, 5.0, 8.0, NaN]` (upper wins consistently and preserves `NaN`).
     - **`rusmlai`:** **`[8.0, 2.0, 2.0, 2.0]`** — corrupts every element AND turns `NaN` into `2.0`!
  2. **`Dataset::value_counts("a", false)` (`clean.rs:522-523`):** Only filters `.is_not_null()`, forgetting float `NaN`!
     - **Python `pandas`:** drops `NaN` (`{1.0: 1, 2.0: 1}`).
     - **`rusmlai`:** keeps `NaN` as a frequent category (`NaN | 2`, `1.0 | 1`, `2.0 | 1`), contradicting [`docs/data-processing.md:97`](file:///home/kartikag234/Documents/rusmlai/docs/data-processing.md#L97).
  3. **`Dataset::round` (`ops.rs:1129-1132`):** `(v * scale).round_ties_even() / scale` overflows `1e308` at `.round(2)` to **`inf`**, and unconditionally casts `Float32` columns to `Float64` (`round f32 dtypes: ["f64"]`).
  4. **`Dataset::try_melt(&["id"], &[])` (`ops.rs:370-373`):** Fails with Polars error `"no data: empty container given"` when `vars.is_empty()` instead of returning an empty unpivoted frame.
  5. **`Dataset::try_fillna` (`clean.rs:219-227`):** Checks `if column.null_count() > 0` before applying `value.lit()`. Verified live: `try_fillna(&[("s", Scalar::from(99_i64))])` on a non-null `String` column succeeds (`Ok`) silently, masking schema/type errors until a null appears in production data.

---

### 3.7 [HIGH / MODEL] `RandomForest` `Bag` sample-count inflation under `class_weight`, plus OOB `NaN`
- **Where:** [`src/models/forest.rs:145-152, 87`](file:///home/kartikag234/Documents/rusmlai/src/models/forest.rs#L145-L152)
- **Code defect:** `Bag::new` sums `total += f64::from(w) * rows.len() as f64` into `weight` and passes `p.draws(rows, weight)` (`weight` = weighted sum instead of unweighted `rows`).
- **Verified Reproduction:**
  - On 100 rows (`50` class `"0"`, `50` class `"1"`), `RandomForestClassifier::new().n_estimators(1).max_depth(1).max_samples(0.5).class_weight([("0", 5.0), ("1", 5.0)])` produced root `n_node_samples = 89` (`89 > 50`!). Why: it computed `0.5 * 500 = 250` weighted bootstrap draws instead of `0.5 * 100 = 50`! (`1 - (1 - 1/100)^250 ≈ 91.9%` unique rows -> `89`).
  - `RandomForestRegressor` with `oob_score(true)` on constant `y = [5.0; 6]` sets `oob_score_ = Some(NaN)`. And `tests/kaggle.rs` logs `s6e2 bag ... oob NaN` when `Bagging*` leaves OOB unrequested/NaN.

---

### 3.8 [HIGH / PLOT GEOMETRY & SVG] `regplot` slope distortion, `NaN`/`inf` SVG, and normalization/dedup bugs
- **Where:** [`src/plot/xy.rs:473-475, 642-655`](file:///home/kartikag234/Documents/rusmlai/src/plot/xy.rs#L642-L655), [`src/plot/svg.rs:443`](file:///home/kartikag234/Documents/rusmlai/src/plot/svg.rs#L443), [`src/plot/style.rs:995-1003, 1046-1059`](file:///home/kartikag234/Documents/rusmlai/src/plot/style.rs#L1046-L1059), [`src/plot/dist.rs:441-445, 696, 736`](file:///home/kartikag234/Documents/rusmlai/src/plot/dist.rs#L696), [`src/plot/pair.rs:135-140`](file:///home/kartikag234/Documents/rusmlai/src/plot/pair.rs#L135-L140)
- **Verified Reproductions:**
  1. **`regplot` + `.ylim()` bends the regression line slope:** On `y = 0 + 1 * x` (`x = [0..=3]`), `.ylim(1.0, 2.0)` individually clamped the endpoints `(0, 0)` and `(3, 3)` via `YScale::y` (`v.clamp(self.lo, self.hi)`). Inspected SVG output: `<line x1="72.00" y1="399.00" x2="684.00" y2="114.00" ...><title>y = 0 + 1 × x</title></line>` (`y=399` is data `y=1.0`, `y=114` is `y=2.0`) — drawing a line with **slope `0.333`** instead of **`1.0`**! *(Compare with `render_qq` in [`src/plot/density.rs:856-860`](file:///home/kartikag234/Documents/rusmlai/src/plot/density.rs#L856-L860), which explicitly warns: `"Pinning its ends to the edges would bend its slope"`.)*
  2. **`.hue_order(&[])` emits broken SVG with `NaN` and `inf`:** `df.try_kdeplot("x", "y").unwrap().hue_order(&[]).svg()` returns `Ok(...)` containing literal **`NaN` and `inf`** coordinates because empty group arrays fall into `svg::extent(&[]) = (INF, -INF)`.
  3. **`hist().xlim().percent().kde()` mis-scales KDE by 2×:** On uniform `0..100` with `xlim(0.0, 50.0)`, `hist` SVG draws `20%` bars cleanly at top `y = 132.02px`, while the KDE `<path d="M72.00,260.93 ...">` renders at **half height** because bars sum post-`xlim` counts (`50` rows, `dist.rs:696`) while `.kde()` normalizes by pre-`xlim` `fine[j].iter().sum()` (`100` rows, `dist.rs:736`).
  4. **`pairplot(&["x1", "x1"], "")` fails to deduplicate:** Emits duplicate panels (`'>x1<'` appears `8` times instead of deduplicating), contradicting `src/plot/pair.rs:32` (`"A column named twice is drawn once"`). Also never checks `sample.height() == 0`.
  5. **All-null `hue` in `try_hist`:** `fine_bins` (`dist.rs:441-445`) skips `result.is_empty()` check; an all-null `hue` column succeeds (`Ok`, `2179` SVG bytes) with an empty plot instead of `EmptyResult`.
  6. **`regplot` with `hue` (`xy.rs:473-475`):** Draws colored dots per hue group alongside a single **pooled global OLS line** ignoring `hue` (dangerous under Simpson's paradox; seaborn separates `regplot` [no hue] from `lmplot` [per-hue lines], even noted in [`bench-python/s6e2.py:120`](file:///home/kartikag234/Documents/rusmlai/bench-python/s6e2.py#L120)).

---

### 3.9 [MEDIUM / HAZARD & NUMERICS] Additional Confirmed Code Bugs
- **`ColumnRole::Identifier` false-positive feature dropping ([`src/metadata/dataset/role.rs:76-85`](file:///home/kartikag234/Documents/rusmlai/src/metadata/dataset/role.rs#L76-L85)):** `id_like` flags any column whose name `starts_with("roll")` or contains `"uuid"`, `"guid"`, `"email"`, `"e-mail"`, `"phone"` when `>= 50%` distinct. Verified live: integer `"rolling_seq"` and string `"user_email"` were silently tagged `Identifier` and auto-dropped from `LinearRegression::fit`. Real ML features like `rolling_count`, `email_domain`, or `phone_hash` silently vanish from training and `corrplot`/`pairplot`.
- **`XGBClassifier::base_score(0.0)` silent `-inf` margin ([`src/models/xgboost.rs:97-104`](file:///home/kartikag234/Documents/rusmlai/src/models/xgboost.rs#L97-L104)):** `(score / (1.0 - score)).ln()` on `0.0`, `1.0`, or `< 0.0` is never validated, pinning `XGBClassifier(base_score=0.0)` predictions to exact `[1.0, 0.0]` (`-inf` margin; Python `xgb.XGBClassifier` avoids `-inf` collapse and outputs `[0.99999666, 3.32e-06]`), while negative/invalid `base_score` produces `NaN`.
- **`metrics::f1_score` single-class binary discrepancy ([`src/metrics.rs:716-717`](file:///home/kartikag234/Documents/rusmlai/src/metrics.rs#L716-L717)):** Verified live: `f1_score(&[0; 5], &[0; 5], "", "binary")` returns **`1.0`**, whereas `sklearn.metrics.f1_score([0,0,0], [0,0,0])` returns **`0.0`** (with `UndefinedMetricWarning`).
- **`SimpleImputer` all-null `String` bug ([`src/preprocess/imputer.rs:229-230`](file:///home/kartikag234/Documents/rusmlai/src/preprocess/imputer.rs#L229-L230)):** With `.keep_empty_features(true).strategy("most_frequent")`, an all-null `String` column fills `lit(0)` (type mismatch).
- **`Linear` KKT gap dimensional mismatch ([`src/models/linear.rs:114-126`](file:///home/kartikag234/Documents/rusmlai/src/models/linear.rs#L114-L126)):** `Penalty::gap` when `l1 == 0.0 && positive == true` sums `g^2` and compares against `tol * ||y||^2`, which is scale-dependent rather than coordinate-KKT invariant.
- **`CatBoost` float rounding & missing CTR ([`src/models/catboost.rs:135-137, 168, 259-267`](file:///home/kartikag234/Documents/rusmlai/src/models/catboost.rs#L135-L137)):** `midpoint(below, above) = (below / 2.0 + above / 2.0) as f32 as f64` can round up to `>= above`, sending `above` values into the left branch at prediction time; `target_statistics` falls back to `unknown: prior` instead of missing-bin statistics.
- **`hist::bin` quantile last-bin init ([`src/models/hist.rs:392`](file:///home/kartikag234/Documents/rusmlai/src/models/hist.rs#L392)):** `edges = vec![(INF, -INF); bins]` leaves the last bin's `(min, max)` as `(INF, -INF)` if `max(values) == tops.last()`.
- **Plot default `y = 0` anchoring (`dist.rs`, `density.rs`, `xy.rs`):** `scatter`, `regplot`, `boxplot`, `violinplot`, and `stripplot` call `svg::range()`, forcing `0.0` into the y-axis even for data clustered around `[500, 510]`, unlike seaborn/matplotlib (`plot` and `qqplot` use `extent`).

---

## 4. Test Suite Critique ("Are Tests Written Just to Pass?")

### Where the tests are genuinely strong
1. **Tight Python parity anchors in Kaggle/unit tests:** `tests/kaggle.rs` and several unit tests assert exact multi-digit parity (e.g., `LinearRegression`/`Ridge` to ~`1e-12`, `DecisionTree` exact node counts on 630k rows: `12081`, `6261`, `143207`, `978073`; `HistGradientBoostingClassifier` test accuracy `0.887913` on S6E2).
2. **Real mathematical invariants in [`tests/properties.rs`](file:///home/kartikag234/Documents/rusmlai/tests/properties.rs):** Uses `proptest` to check algebraic properties (standardization zero mean & unit variance, inverse transform round-trips, `OneHotEncoder` row sums, quantile monotonicity).
3. **Hostile visual edge tests:** [`tests/plot_edge_cases.rs`](file:///home/kartikag234/Documents/rusmlai/tests/plot_edge_cases.rs) and [`tests/plot_numbers.rs`](file:///home/kartikag234/Documents/rusmlai/tests/plot_numbers.rs) catch NaN, single-row, non-ASCII, and tiny/huge formatting hazards better than typical plotting libraries.

### Critical Blind Spots & "Pass-by-Construction" Weaknesses
1. **Wide-bin tests accidentally dodged the `hist.rs:1800` panic:**
   - [`src/models/tree.rs:1967`](file:///home/kartikag234/Documents/rusmlai/src/models/tree.rs#L1967) sets `max_bins(2000)` but tests a step function whose children are pure leaves (`is_leaf == true`), bypassing `search_rows` in [`src/models/hist.rs:1800`](file:///home/kartikag234/Documents/rusmlai/src/models/hist.rs#L1800).
   - [`src/models/lightgbm.rs:784`](file:///home/kartikag234/Documents/rusmlai/src/models/lightgbm.rs#L784) (`two_byte_codes_grow_the_same_trees`) sets `max_bin(1000)` on data with `<= 101` unique values (`bin <= 100`, `100 >> 6 == 1 < 4`), never exercising indices `>= 256`. Result: a panicking bug shipped under tests explicitly claiming to cover `u16` codes.
2. **Over-loose thresholds in [`tests/models.rs`](file:///home/kartikag234/Documents/rusmlai/tests/models.rs):** `Plain`/`Nulls`/`Text` matrix checks assert only coarse sanity (`r2 > 0.5`, `accuracy > 0.75`) on synthetic 300-row LCG data — far too weak to catch a 2× regularization error, wrong weighted quantile interpolation (`-7.0`), or convergence failure.
3. **Silent `NaN` in passing test output:** Running `cargo test --test kaggle -- --ignored --nocapture` passes all 8 tests while literally printing `oob NaN` (`s6e2 bag 10 trees leaf 5 seed 0/1/2` and `s6e1 bag 10 trees leaf 5 seed 0/1/2`) to stderr without failing or warning.
4. **Hard-coded untracked oracle snapshots:** Code comments cite external analysis scripts (`analysis/2026-11-*/...`) that do not exist in the repository (`analysis/` is absent). And [`bench-python/doc_python.py`](file:///home/kartikag234/Documents/rusmlai/bench-python/doc_python.py) only verifies *doc examples* (currently failing 3/200 blocks due to missing `catboost`), not edge-case runtime output parity against installed Python libraries.
5. **Untested high-risk branches confirmed broken in this audit:** Weighted `LGBMRegressor` `quantile`; invalid `LGBM::alpha >= 1`; `XGBClassifier::base_score` at `{0, 1, <0}`; `KBinsDiscretizer` sub-`1e-8` edge collapse; `TargetEncoder(smooth=0)` unseen category fold; `Pipeline + TargetEncoder` `ModelCache`/`try_load_run`; `RandomForest` `max_samples` + `class_weight` interaction & constant-`y` OOB; `RidgeClassifier` binary + `class_weight`; `Dataset::clip(lower > upper)`; `Dataset::value_counts` with `NaN`; `Dataset::round(1e308, 2)` & `f32`; `Dataset::try_melt` empty `value_vars`; `Dataset::try_fillna` type mismatch on zero-null columns; `regplot` + `.ylim()` slope; `.hue_order(&[])`; `pairplot` duplicates; `hist().xlim().percent().kde()`.

---

## 5. Python Naming, Defaults & Output Parity Audit

*Reference: [`site/docs/names.html`](file:///home/kartikag234/Documents/rusmlai/site/docs/names.html), [`bench-python/`](file:///home/kartikag234/Documents/rusmlai/bench-python), and direct Rust/Python runs.*

### Deliberate Idiomatic Differences (Acceptable, mostly documented)
- Builder setters (`Ridge::new().alpha(0.5)`) replace Python keyword args, `pred` / `try_pred` pairs (`#[track_caller]`) replace exception throwing, and `Pipeline` wraps a `ColumnTransformer` + model (`steps![...]`).
- Sentinel empty strings `""` replace `None` in many signatures (`train_test_split(..., stratify="")`, `bar(x, y, hue="", estimator="")`, `f1_score(..., pos_label="", average)`). *Critique:* `" "` or an accidental empty `"average"` triggers panics (`average =  is not valid`), whereas `Option<&str>` or separate methods like `countplot` is safer in Rust.

### Behavioral & Naming Divergences That Will Surprise Python Users

| Component | Python Behavior (`pandas`/`sklearn`/`xgb`/`lgb`) | `rusmlai` Behavior | Verdict |
|---|---|---|---|
| **`SimpleImputer::new()`** | Defaults `missing_values = np.nan` | Defaults to Polars `null` ONLY; **leaves `f64::NAN` untouched** unless `.missing_values(f64::NAN)` is set | **Breaking default trap** for CSV/Parquet floats containing `NaN` |
| **`DecisionTree*`** | Exact CART split over all sorted values; random tie break | Quantized histogram (`max_bins(255)` default!), deterministic tie break, + `max_bins >= 256` panic bug | Different algorithm on `> 255` unique values |
| **`LGBMRegressor` weighted quantile** | `alpha=0.1` -> `+3.0000002` | `alpha=0.1` -> **`-7.0`** (`boosting.rs:666` negative interp bug) | **Output parity failure** |
| **`XGBClassifier` `base_score=0.0`** | Clamps/avoids `-inf`, finite `predict_proba` | Computes `ln(0 / 1) = -inf`, pins `predict_proba` to `[1.0, 0.0]` | **Output parity failure** |
| **`TargetEncoder(smooth=0.0)`** | Falls back to global prior on zero fold count (no `NaN`) | Emits `0.0 / 0.0 = NaN` | **Output parity failure** |
| **`Dataset::clip(8, 2)`** | `[2.0, 5.0, 8.0, NaN]` | `[8.0, 2.0, 2.0, 2.0]` (turns `NaN` to `2.0` too) | **Output parity failure** |
| **`Dataset::value_counts`** | Drops float `NaN` | Counts `NaN` as a frequent value | **Output parity failure** |
| **`Dataset::round`** | Preserves `float32` dtype | Widens `Float32` -> `Float64`, overflows `1e308` at `.round(2)` | Dtype/overflow divergence |
| **`f1_score([0..0],[0..0],"binary")`** | `0.0` (default `pos_label=1` + warning) | `1.0` when `pos_label == ""` | Single-class edge mismatch |
| **`sample_weight` API** | `fit(X, y, sample_weight=w)` public across sklearn/XGB/LGBM/CatBoost | `try_train_weighted` is crate-private on `Model`; **no public `.fit_weighted` on models**; `LogisticRegression` lacks even `class_weight` | Missing major workflow API |
| **`Pipeline` + `TargetEncoder` cache** | N/A (`ModelCache` is `rusmlai`-specific) | Silently wipes `filepath = ""`, disabling `ModelCache` | Contract bug (`docs/data-processing.md:291`) |
| **`linear_model!` struct fields** | `Ridge` has `coef_`, `intercept_`, `n_iter_` (when iterative); `Lasso` has `dual_gap_`, `n_iter_`; `LinearRegression` has `rank_`, `singular_` | All 4 models (`LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`) expose `n_iter_`, `dual_gap_`, `rank_`, `singular_` unconditionally | Misleading API surface (fields meaningless depending on model) |
| **`RandomForest` + `max_samples` + `class_weight`** | Draws `max_samples * n_samples` rows | Draws `max_samples * sum(class_weights * counts)` rows (`89 > 50` unique rows observed!) | **Silent over-sampling bug** |
| **RNG consistency** | Single `np.random` / `random_state` conventions | Mixes SplitMix64 (`dataset::split::Rng`) for `train_test_split` with `Mt19937` for `KFold`/`StratifiedKFold`/`sample` | Seed portability mismatch |
| **`prelude` + `polars::prelude` import** | Clean `pd` + `np` import | Importing `rusmlai::prelude::*` + `rusmlai::polars::prelude::*` causes **`Scalar` ambiguity (`E0659`)** | Ergonomic friction |
| **`ColumnRole::Identifier`** | Never auto-drops columns | Auto-drops `"rolling_*"`, `"*email*"`, `"*phone*"` with `>= 50%` distinct values | Surprise silent column dropping |
| **`Figure` Drop behavior** | Must explicitly `savefig()` | Dropping any un-`.svg()` `Figure` silently renders & writes PNG/SVG to disk in `Drop` | Unexpected side-effect I/O |

---

## 6. Where `rusmlai` Lacks vs the Python ML Ecosystem

Even if every bug in Section 3 is fixed tomorrow, a user migrating from `pandas + scikit-learn + xgboost + lightgbm + catboost + seaborn + scipy + statsmodels` runs into major missing capabilities:

1. **Unimplemented Core ML Families (even listed in [`bench-python/models.py`](file:///home/kartikag234/Documents/rusmlai/bench-python/models.py) & [`docs/models.md`](file:///home/kartikag234/Documents/rusmlai/docs/models.md)):**
   - **Clustering:** `KMeans`, `MiniBatchKMeans`, `DBSCAN`, `AgglomerativeClustering`, `GaussianMixture`, `HDBSCAN`.
   - **Dimensionality Reduction:** `PCA`, `TruncatedSVD`, `UMAP`/`t-SNE` embeddings.
   - **Neighbors, SVM, Naive Bayes, Neural Nets, Discriminant Analysis:** `KNeighborsClassifier`, `KNeighborsRegressor`, `LinearSVC`, `SVC`, `SVR`, `GaussianNB`, `MultinomialNB`, `ComplementNB`, `MLPClassifier`, `MLPRegressor`, `LinearDiscriminantAnalysis`, `GradientBoostingRegressor` (exact).
2. **Missing Preprocessing & Feature Engineering:**
   - **`PolynomialFeatures` & `VarianceThreshold`:** Documented as if present in [`docs/data-processing.md:46-47`](file:///home/kartikag234/Documents/rusmlai/docs/data-processing.md#L46-L47), **absent in `src/`**.
   - Also missing: `PowerTransformer` (Yeo-Johnson/Box-Cox), `SplineTransformer`, `FunctionTransformer`, `SelectKBest` / `SelectFromModel` / `RFE`, `KNNImputer` / `IterativeImputer`, NLP text features (`CountVectorizer`, `TfidfVectorizer`), datetime feature extractors (`dt.year`, cyclical sin/cos).
3. **Sparse Matrix Support (`CSR`/`CSC`):** `DesignMatrix` materializes dense `f64` blocks (`design.rs`). High-cardinality one-hot encodings (`> 10k` columns) or text/recommender features hit memory & compute walls where `scipy.sparse` + `sklearn` excels.
4. **Model Selection, Tuning & Validation Depth:**
   - Missing splitters: `GroupKFold`, `StratifiedGroupKFold`, `TimeSeriesSplit`, `RepeatedStratifiedKFold`, `LeaveOneOut` (only `KFold` and `StratifiedKFold` exist).
   - Missing search & helpers: `RandomizedSearchCV`, `HalvingGridSearchCV`, Optuna-style Bayesian HPO, `cross_validate` (multi-metric & return estimators), `CalibratedClassifierCV`, `VotingClassifier`/`VotingRegressor`, `MultiOutputRegressor`/`ClassifierChain`.
   - Boosting gaps: no public `sample_weight` on `.fit()`, no custom eval sets / callbacks / early stopping on public `XGB*`/`LGBM*`/`CatBoost*` API matching Python's `.fit(..., eval_set=...)`, and `CatBoost` builds **no categorical feature combinations** ([`bench-python/catboosting.py:69`](file:///home/kartikag234/Documents/rusmlai/bench-python/catboosting.py#L69)).
   - Unimplemented documented method: [`docs/data-processing.md:222`](file:///home/kartikag234/Documents/rusmlai/docs/data-processing.md#L222) documents `ColumnTransformer::named_transformers`, which does **not** exist in `src/`.
5. **No GPU Acceleration / Deep Learning / ONNX Deployment:** CPU-only; no CUDA/Metal/WebGPU training (`xgb` GPU, PyTorch/JAX); no ONNX export/import beyond custom JSON+binary run cache ([`src/models/persist.rs`](file:///home/kartikag234/Documents/rusmlai/src/models/persist.rs)).
6. **Data I/O & Statistical Gaps:**
   - Missing `to_parquet` / `to_excel`, Postgres/MySQL TLS connections (`docs/ecosystem.md:64-66` explicitly notes without TLS).
   - No `scipy.stats` hypothesis tests (KS, t-test, chi-square, Mann-Whitney) or GLMs/time-series models (`statsmodels`) beyond OLS [`OlsSummary`](file:///home/kartikag234/Documents/rusmlai/src/models/summary.rs).
7. **Plotting Gaps:** Static SVG/PNG only (no interactive zooming/brushing), no `jointplot`/`FacetGrid`/subplots, no confidence intervals / error bars (`regplot(ci=95)`, `plot(errorbar=...)`, `bar(errorbar=...)`), no log axes (`log_x`/`log_y`).
8. **Rust Compile-Time Friction for Rapid EDA:** Clean compile of `rusmlai` (Polars + faer + resvg + database drivers) takes ~1.5–2+ minutes and pulls heavy default features (MySQL, Postgres, Excel, SQLite) unconditionally with zero Cargo feature flags to disable unused I/O backends.

---

## 7. Redundant Code & Maintainability Audit

`src/` totals **45,796 lines** (`48,506` total including `tests/*.rs`) with several monolithic files (`hist.rs`: 2,684, `boosting.rs`: 2,292, `tree.rs`: 2,187, `style.rs`: 2,084, `linear.rs`: 1,861, `dataset/mod.rs`: 1,600, `catboost.rs`: 1,551, `logistic.rs`: 1,436, `dataset/ops.rs`: 1,334, `metrics.rs`: 1,287, `bar.rs`: 1,212, `dist.rs`: 1,181, `forest.rs`: 1,080). Specific redundancy hotspots:

1. **18 `macro_rules!` boilerplate generators across models & preprocessing:**
   - `tree_settings!`, `forest_settings!`, `forest_classifier!`, `forest_regressor!`, `bagging_settings!`, `boosted_model!`, `boosting_settings!`, `xgb_settings!`, `xgb_export!`, `lgbm_settings!`, `lgbm_export!`, `catboost_settings!`, `catboost_export!`, `linear_model!`, `penalty_settings!`, `descent_settings!`, `stacking_model!`, `paste_kind!`, `steps!`.
   - *Impact:* Wrapping the shared `Plan`/`boost` booster via three separate macro families (`boosting.rs`, `xgboost.rs`, `lightgbm.rs`) obscures builder divergence — e.g., why `alpha` validation was omitted in `lightgbm.rs` while `boosting.rs` has `quantile()`, why `linear_model!` exposes `dual_gap_` on `LinearRegression` and `Ridge`, and why compiler errors/docs become noisy. Refactoring shared parameter structs via `Deref`/`AsRef` or composition traits would remove hundreds of repeated lines and stop rule drift.
2. **Repeated `quantile()` implementations:** Three separate quantile routines exist in [`src/models/boosting.rs:633`](file:///home/kartikag234/Documents/rusmlai/src/models/boosting.rs#L633), [`src/metadata/dataset/stats.rs:251`](file:///home/kartikag234/Documents/rusmlai/src/metadata/dataset/stats.rs#L251), and [`src/dataset/ops.rs:698`](file:///home/kartikag234/Documents/rusmlai/src/dataset/ops.rs#L698) — and the custom one in `boosting.rs` harbored the weighted LightGBM `-7.0` bug.
3. **Repeated block/parallelism constants & binning helpers:** `BLOCK` is redefined independently in `hist.rs:51` (`1 << 14`), `boosting.rs:38` (`16_384`), `catboost.rs:44` (`1 << 15`), and `design.rs:19`; `GROUP = 4` in `hist.rs:56` and `catboost.rs:48`; histogram bin-counting appears separately in `hist.rs:308`, `plot/density.rs:101`, and `plot/dist.rs`.
4. **`#[track_caller]` / `try_*` dual-API explosion (319 occurrences of `#[track_caller]` in `src/`):** Every dataset op, plot method, metric, search function, and model method maintains both `foo` and `try_foo` twins, inflating surface area and doc duplication.
5. **Monolithic `src/plot/style.rs` (2,084 lines):** Holds 25 deferred boxed closure builders (`self.set(...)`) instead of structured chart option structs/validation, letting invalid states like `.hue_order(&[])` or `ylim`-clamped regression lines slip between deferred builder capture and late `Chart::render` execution.

---

## 8. Other Notable Findings (Safety, UX, Docs Drift)

1. **Doc claim vs `unsafe` environment-variable mutation ([`docs/plots.md:169`](file:///home/kartikag234/Documents/rusmlai/docs/plots.md#L169) vs [`src/utils/mod.rs:16-20`](file:///home/kartikag234/Documents/rusmlai/src/utils/mod.rs#L20)):** `docs/plots.md:169` asserts that in normal Rust programs, `set_theme` / `set_palette` keep choices in memory (*"since 2026-11-16, because changing the environment is unsound while other threads read it"*). However, `set_setting` in `src/utils/mod.rs:20` still unconditionally executes `unsafe { std::env::set_var(var, value) }` — technically undefined behavior on Linux/POSIX if another thread (e.g., Polars/Rayon worker pools or `reqwest`/`postgres`) reads env vars concurrently.
2. **Plot side effects in `Drop` ([`src/display.rs:307`](file:///home/kartikag234/Documents/rusmlai/src/display.rs#L307)):** Creating a `Figure` without calling `.svg()` silently spawns SVG/PNG writes to `metadata/plots/` (or `./metadata/plots/`) on drop unless `set_cache(false)` is active. Accidental temporary figures in loops or libraries silently write files to the user's directory.
3. **Stale documentation & missing claimed APIs:**
   - [`src/models/boosting.rs:1644`](file:///home/kartikag234/Documents/rusmlai/src/models/boosting.rs#L1644) falsely states XGBoost `gamma` is half of LightGBM `min_split_gain` (verified false against both `xgboost 3.4.1`/`lightgbm 4.7.0` and `rusmlai`'s own `xgboost.rs`/`lightgbm.rs`).
   - [`src/models/tree.rs:1188`](file:///home/kartikag234/Documents/rusmlai/src/models/tree.rs#L1188) claims `splitter="random"` has no setter yet, although `.splitter()` exists on both trees (`tree.rs:1282`, `tree.rs:1551`).
   - [`docs/data-processing.md:46-47, 222`](file:///home/kartikag234/Documents/rusmlai/docs/data-processing.md#L46-L47) lists `VarianceThreshold`, `PolynomialFeatures`, and `ColumnTransformer::named_transformers`, none of which exist in `src/`.
   - [`docs/bench-vs-python.md:7`](file:///home/kartikag234/Documents/rusmlai/docs/bench-vs-python.md#L7) says XGBoost/LightGBM are not installed/benched yet despite [`bench-python/gbm.py`](file:///home/kartikag234/Documents/rusmlai/bench-python/gbm.py) existing in the repo.
4. **Heavy unconditional dependency tree ([`docs/ecosystem.md:40-67`](file:///home/kartikag234/Documents/rusmlai/docs/ecosystem.md#L40-L67)):** `polars` + `faer` + `resvg`/`usvg` + `rusqlite` (bundled C SQLite) + `postgres` + `mysql` + `calamine` + `reqwest` are compiled unconditionally for every downstream user, even those only wanting linear models or CSV preprocessing.
5. **Working tree cleanliness note:** Before this audit began, several files in the repository already had local uncommitted modifications/additions (`Cargo.lock`, `src/models/{bagging,search,xgboost}.rs`, `src/plot/{heat,model}.rs`, `src/preprocess/scaler.rs`, `tests/{errors,properties}.rs`, `tests/models.rs`, `tests/properties.proptest-regressions`). No repository source or test files were edited during this review; only this report (`review_hydrogen.md`) was added.

---

## Priority Fix Checklist (If Addressing Bugs Next)
1. **Immediate crash fixes:** Replace `[u64; 4]` in [`src/models/hist.rs:1800`](file:///home/kartikag234/Documents/rusmlai/src/models/hist.rs#L1800) with dynamic bitset sizing for `slots > 256`; guard `kept.len() < 2` cleanly in [`src/preprocess/binning.rs:236-242, 360`](file:///home/kartikag234/Documents/rusmlai/src/preprocess/binning.rs#L236-L242).
2. **Immediate math/parity fixes:** Fix weighted `Rules::Lightgbm` CDF bounds in [`src/models/boosting.rs:658-669`](file:///home/kartikag234/Documents/rusmlai/src/models/boosting.rs#L658-L669); handle `0.0` fold denominator in [`TargetEncoder::smooth(0.0)`](file:///home/kartikag234/Documents/rusmlai/src/preprocess/target_encoder.rs#L352-L353); fix [`Bag::new`](file:///home/kartikag234/Documents/rusmlai/src/models/forest.rs#L145-L152) draw count when `class_weight` is active; fix [`Dataset::clip`](file:///home/kartikag234/Documents/rusmlai/src/dataset/ops.rs#L1090-L1104) (`lower > upper` + `NaN`) and [`Dataset::value_counts`](file:///home/kartikag234/Documents/rusmlai/src/dataset/clean.rs#L520-L525) (`NaN` filtering).
3. **Cache, plotting & validation:** Preserve `metadata.filepath` in [`ColumnTransformer::try_fit_with_target`](file:///home/kartikag234/Documents/rusmlai/src/preprocess/column_transformer.rs#L242); clip `regplot` lines by intersecting viewport bounds like `render_qq` instead of clamping endpoints via `YScale::y`; reject `.hue_order(&[])` / `.order(&[])`, all-null `hue` in `hist`, invalid `base_score` in `xgboost.rs`, and `alpha >= 1.0` in `lightgbm.rs`; normalize `hist().kde()` over post-`xlim` counts; deduplicate `pairplot` columns.
4. **Upgrade test suite:** Add adversarial/boundary tests for every item above (`max_bins=600` with impure children, weighted quantile, `smooth(0.0)`, `Pipeline + TargetEncoder` cache hit, `clip(8,2)`, `NaN` `value_counts`, `regplot` + `.ylim()`), fail tests when unexpected `NaN` OOB/predictions appear, and re-run Python parity checks directly in CI/tests.
