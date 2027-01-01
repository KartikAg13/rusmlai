# CLAUDE.md

Rules for Claude Code in this repository. [CONTRIBUTING.md](CONTRIBUTING.md) has the setup and where each part of the code lives.

rusmlai is a Rust library (edition 2024, Polars 0.55) for tabular machine learning with pandas, scikit-learn and seaborn names.

## Commands

```sh
cargo clippy --all-targets           # also type-checks: no separate `cargo check`
cargo test                           # with .venv active, or the Python round-trip test skips itself
cargo test -- --ignored              # Kaggle tests; tests/download-s6.sh fetches the files
python3 benches/python/doc_python.py   # runs the Python twin of every doc example
```

Ask before `cargo bench` (with `--no-run` too) or any release build. A cold one builds release Polars on every core and has frozen the maintainer's laptop. Run one heavy job at a time.

## Branches and releases

- `develop` takes pull requests only, squash-merged. A release is `develop` merged into `main` with a merge commit.
- CI runs fmt and clippy on the Rust version in `.github/workflows/ci.yml`. Raise it in a pull request of its own.
- README.md and `site/` promise nothing about later versions.
- A push to `main` that changes `site/` deploys the website.

## API

- Names and defaults follow scikit-learn, pandas and seaborn. `random_state` is 42. One type per scikit-learn or booster-library class.
- A public method does not return `Result`: the logic is in `try_foo`, and `foo` is a `#[track_caller]` wrapper that calls `.or_fatal()`.
- One `thiserror` enum per module. Every reachable error variant has a test in `tests/errors.rs`.
- Public enums and all-public structs that can grow are `#[non_exhaustive]`.
- What `fit` learns ends in `_`; settings do not. An empty `&str` means "not used".
- Docs of an item with a Python counterpart end with `Python:` and one ```` ```python ```` block.
- Missing values stay missing, never a silent `0.0`.
- Some differences from scikit-learn and pandas are deliberate: `predict` reads features by name and fails on a missing one, extreme values give an error or a finite result instead of NaN or inf, and a seed above 2^32 - 1 is an error. Do not "fix" them back to parity.

## Traps

- Build column expressions with `crate::utils::col`, never Polars' `col`, which reads `"*"` and `"^...$"` as patterns.
- No process-wide state in a `static`: evcxr gives every notebook cell its own copy. Use `utils::set_setting`.
- A wrapper model delegates the hidden `Model` hooks (`cant_save`, `picks_columns`, `checks_own_rows`, `prep_state`, `try_restore_prep`, `try_explain`, `holds`, `query`, `shared_setting`, `try_train_each`). A wrapper transformer delegates `Transform::reads_numbers`.
- A transformer whose fit fails changes nothing (`preprocess::all_or_nothing`).
- `Dataset` holds the table and its stats, never fitted models or journal runs.

## Caches (`metadata/`, next to the data file)

- When what is stored, or how it is computed, changes, raise `STATS_VERSION`, `PLOTS_VERSION` or `RUNS_VERSION`. Without that, users get stale results.
- Write through `metadata::utils::write_cache` (no symlinks, atomic rename). A stale or broken file is a miss, never a panic.

## Training code

- Matrix products and solves go through `faer`, with `Par::Seq` inside our own tasks.
- Parallel work runs on Polars' pool (`THREAD_POOL.install`), with fixed chunk bounds so a sum does not depend on the thread count.
- Check a model against the real library on fixed data, not only for speed. `tests/parity/` holds the Python scripts whose numbers the tests compare against.

## History

`docs/` is local and not in git. It holds the design docs and `docs/claude-log.md`, the full development log: what was built when, and why.
