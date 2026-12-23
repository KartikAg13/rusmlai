//! Helpers every module shares.

use std::{
    fs::OpenOptions,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Mutex, PoisonError},
};

use polars::prelude::{
    ChunkApply, DataType, Expr, IntoSeries, NamedFrom, PlSmallStr, PolarsResult, Series,
};

use crate::display::in_notebook;

/// What `set_theme`, `set_palette`, `set_cache` and `set_warnings` chose in a program, by
/// variable name.
static SETTINGS: Mutex<Vec<(&'static str, String)>> = Mutex::new(Vec::new());

/// Sets a rusmlai-wide setting. In a program it stays in this process's memory. In a notebook
/// it goes into a small file of the kernel process ([`notebook_file`]): evcxr builds each cell
/// with its own copy of rusmlai's statics, so memory is not shared from cell to cell, and
/// `std::env::set_var` is unsound while another thread may read the environment. When that
/// file can't be written, the setting holds in this cell only, with a warning.
pub(crate) fn set_setting(var: &'static str, value: &str) {
    if in_notebook() {
        let mut kept: Vec<(String, String)> = notebook_settings();
        kept.retain(|(name, _)| name != var);
        kept.push((var.into(), value.into()));
        let text: String = kept
            .iter()
            .map(|(name, value)| format!("{name}={value}\n"))
            .collect();
        match keep(&notebook_file(), &text) {
            Ok(()) => {
                // An earlier failed write of this cell left the value here, and it would win.
                SETTINGS
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .retain(|(name, _)| *name != var);
                return;
            }
            Err(error) => {
                crate::error::warn(format!("{var} = {value} holds in this cell only: {error}"))
            }
        }
    }
    let mut settings = SETTINGS.lock().unwrap_or_else(PoisonError::into_inner);
    settings.retain(|(name, _)| *name != var);
    settings.push((var, value.to_string()));
}

/// A setting: what [`set_setting`] chose in this program (or this cell, when the notebook file
/// failed), else in this notebook's kernel, else the environment variable `var`, set by the
/// shell.
pub(crate) fn setting(var: &str) -> Option<String> {
    let mine: Option<String> = {
        let settings = SETTINGS.lock().unwrap_or_else(PoisonError::into_inner);
        settings
            .iter()
            .find(|(name, _)| *name == var)
            .map(|(_, value)| value.clone())
    };
    mine.or_else(|| {
        let kept: Vec<(String, String)> = if in_notebook() {
            notebook_settings()
        } else {
            Vec::new()
        };
        kept.into_iter()
            .find(|(name, _)| name == var)
            .map(|(_, value)| value)
    })
    .or_else(|| std::env::var(var).ok())
}

/// The file of a notebook kernel's settings, one `VAR=value` line each: named after the
/// process, in the user's own runtime folder when the system has one (`XDG_RUNTIME_DIR`).
// ponytail: a later kernel with the same process id, before the folder is cleared (logout or
// reboot), starts with the old kernel's settings; add the process start time to the name if
// that happens.
fn notebook_file() -> PathBuf {
    let dir: PathBuf =
        std::env::var_os("XDG_RUNTIME_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
    dir.join(format!("rusmlai-{}.settings", std::process::id()))
}

/// Writes `text` to a new file next to `path`, then renames it to `path`. In a shared folder
/// (`/tmp`) another user's file at either name makes it fail instead of writing into theirs.
fn keep(path: &Path, text: &str) -> std::io::Result<()> {
    let spare: PathBuf = path.with_extension("settings.new");
    let _ = std::fs::remove_file(&spare);
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&spare)?
        .write_all(text.as_bytes())?;
    std::fs::rename(&spare, path)
}

/// The settings that the cells of this notebook chose so far: none from a link, or from a
/// file another user owns.
fn notebook_settings() -> Vec<(String, String)> {
    let mut text: String = String::new();
    if let Ok(mut file) =
        crate::metadata::utils::no_symlink(OpenOptions::new().read(true)).open(notebook_file())
    {
        #[cfg(unix)]
        // SAFETY: geteuid has no preconditions and can't fail.
        let mine: bool = file.metadata().is_ok_and(|meta| {
            std::os::unix::fs::MetadataExt::uid(&meta) == unsafe { libc::geteuid() }
        });
        #[cfg(not(unix))]
        let mine: bool = true;
        if mine {
            let _ = file.read_to_string(&mut text);
        }
    }
    (text.lines())
        .filter_map(|line| line.split_once('='))
        .map(|(name, value)| (name.into(), value.into()))
        .collect()
}

/// The column with exactly this name. Polars' own `col` reads `"*"` as every column and
/// `"^...$"` as a regex, so a CSV whose header holds such a name would select the wrong
/// columns. Every query in this crate goes through this function instead.
pub(crate) fn col(name: impl Into<PlSmallStr>) -> Expr {
    Expr::Column(name.into())
}

/// `column` as text. Polars casts no duration to text, so a duration prints as Polars shows
/// it (`1d 12h`).
pub(crate) fn as_text(column: &polars::prelude::Column) -> PolarsResult<polars::prelude::Column> {
    // A time zone's local time needs Polars' `timezones` (a zone database): the UTC instant it
    // holds, as the stats' counts have it (their cast back from integers drops the zone).
    if let DataType::Datetime(unit, Some(_)) = column.dtype() {
        return column
            .cast(&DataType::Datetime(*unit, None))?
            .cast(&DataType::String);
    }
    if !matches!(column.dtype(), DataType::Duration(_)) {
        return column.cast(&DataType::String);
    }
    let texts: Vec<Option<String>> = (0..column.len())
        .map(|i| {
            column
                .get(i)
                .ok()
                .filter(|v| !v.is_null())
                .map(|v| v.to_string())
        })
        .collect();
    Ok(Series::new(column.name().clone(), texts).into())
}

/// The count of `unit` in a duration printed as Polars shows it (`1m 30s`, `-1d -1h`, `1500µs`):
/// the way back from [`as_text`]. `None` for any other text.
pub(crate) fn duration_from_text(text: &str, unit: polars::prelude::TimeUnit) -> Option<i64> {
    use polars::prelude::TimeUnit;
    let mut nanos: i128 = 0;
    for part in text.split(' ') {
        let at: usize = part.find(|c: char| c.is_alphabetic() || c == 'µ')?;
        let (number, name): (&str, &str) = part.split_at(at);
        let per: i128 = match name {
            "ns" => 1,
            "µs" => 1_000,
            "ms" => 1_000_000,
            "s" => 1_000_000_000,
            "m" => 60_000_000_000,
            "h" => 3_600_000_000_000,
            "d" => 86_400_000_000_000,
            _ => return None,
        };
        nanos = nanos.checked_add(number.parse::<i128>().ok()?.checked_mul(per)?)?;
    }
    let per_unit: i128 = match unit {
        TimeUnit::Nanoseconds => 1,
        TimeUnit::Microseconds => 1_000,
        TimeUnit::Milliseconds => 1_000_000,
    };
    // Whole units only: 1500µs is no millisecond.
    (nanos % per_unit == 0)
        .then(|| i64::try_from(nanos / per_unit).ok())
        .flatten()
}

/// [`as_text`] of a series.
pub(crate) fn series_as_text(series: &Series) -> PolarsResult<Series> {
    Ok(as_text(&series.clone().into())?.take_materialized_series())
}

/// Whether float64 holds every value of `series` exactly: booleans, and integers of at most
/// 2^53 either way (2^53 + 1 reads as 2^53). False for any other type.
pub(crate) fn exact_in_f64(series: &Series) -> bool {
    let limit: i64 = 1 << 53;
    match series.dtype() {
        DataType::Boolean => true,
        dtype if dtype.is_integer() => (series.strict_cast(&DataType::Int64).ok())
            .and_then(|ints| {
                ints.i64()
                    .ok()
                    .map(|c| c.iter().flatten().all(|v| (-limit..=limit).contains(&v)))
            })
            .unwrap_or(false),
        _ => false,
    }
}

/// The name of a group_by's row count beside key column `key`: never the key's own name.
pub(crate) fn count_name(key: &str) -> &'static str {
    if key == "\0count" {
        "\0count\0"
    } else {
        "\0count"
    }
}

/// `s` with every -0.0 as 0.0, in a float series: pandas, numpy's `unique` and scikit-learn take
/// them as one value, Polars' text and `total_cmp` as two.
pub(crate) fn plus_zero(s: &Series) -> PolarsResult<Series> {
    if !s.dtype().is_float() {
        return Ok(s.clone());
    }
    let zeroed: Series = s
        .cast(&DataType::Float64)?
        .f64()?
        .apply_values(|v| if v == 0.0 { 0.0 } else { v })
        .into_series();
    zeroed.with_name(s.name().clone()).cast(s.dtype())
}

/// The edit distance between two names (insert, delete or change one character, or swap
/// two neighbours: the optimal string alignment distance), ignoring case.
fn distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (
        a.to_lowercase().chars().collect(),
        b.to_lowercase().chars().collect(),
    );
    let mut d: Vec<Vec<usize>> = vec![vec![0; b.len() + 1]; a.len() + 1];
    (0..=a.len()).for_each(|i| d[i][0] = i);
    (0..=b.len()).for_each(|j| d[0][j] = j);
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let change: usize = usize::from(a[i - 1] != b[j - 1]);
            d[i][j] = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + change);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                d[i][j] = d[i][j].min(d[i - 2][j - 2] + 1);
            }
        }
    }
    d[a.len()][b.len()]
}

/// A Polars error without the query plan Polars appends (it shows internal steps), and with the
/// next step for join keys of two types.
pub(crate) fn polars_message(error: &polars::error::PolarsError) -> String {
    let text: String = error.to_string();
    let message: &str = text
        .split("\n\nResolved plan until failure")
        .next()
        .unwrap_or(&text);
    match message.contains("join keys") {
        true => format!("{message}: cast one side with Dataset::astype"),
        false => message.to_string(),
    }
}

/// " Did you mean 'x'?" for the name of `available` (a comma-separated list) closest to
/// `wanted`, when it is close: at most a third of the name's characters apart, or the same
/// name in another case. Empty otherwise.
pub(crate) fn did_you_mean(wanted: &str, available: &str) -> String {
    let best: Option<(usize, &str)> = available
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty() && *name != wanted)
        .map(|name| (distance(wanted, name), name))
        .min_by_key(|(d, _)| *d);
    match best {
        Some((d, name)) if d <= (wanted.chars().count() / 3).max(1) => {
            format!(" Did you mean '{name}'?")
        }
        _ => String::new(),
    }
}

#[cfg(test)]
mod did_you_mean_tests {
    use super::*;

    #[test]
    fn a_close_name_is_suggested_and_a_far_one_is_not() {
        assert_eq!(did_you_mean("nmae", "id,name,age"), " Did you mean 'name'?");
        assert_eq!(did_you_mean("CGPA", "id,cgpa"), " Did you mean 'cgpa'?");
        assert_eq!(
            did_you_mean("study_hour", "study_hours,age"),
            " Did you mean 'study_hours'?"
        );
        assert_eq!(did_you_mean("grade", "id,name,age"), "");
        assert_eq!(did_you_mean("x", ""), "");
    }
}

#[cfg(test)]
mod notebook_tests {
    use super::*;

    /// Run by [`a_notebook_setting_goes_to_a_file_not_the_environment`] in a child process
    /// that looks like an evcxr kernel.
    #[test]
    #[ignore = "run in a notebook-like child process"]
    fn notebook_child() {
        set_setting("RUSMLAI_THEME", "light");
        set_setting("RUSMLAI_CACHE", "off");
        set_setting("RUSMLAI_THEME", "dark");
        assert_eq!(setting("RUSMLAI_THEME").as_deref(), Some("dark"));
        assert!(std::env::var_os("RUSMLAI_THEME").is_none());
    }

    #[test]
    fn a_notebook_setting_goes_to_a_file_not_the_environment() {
        let dir: PathBuf = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/target/tmp/notebook-settings"
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "utils::notebook_tests::notebook_child",
                "--ignored",
                "--quiet",
            ])
            .env("EVCXR_IS_RUNTIME", "1")
            .env("XDG_RUNTIME_DIR", &dir)
            .env_remove("RUSMLAI_THEME")
            .output()
            .unwrap();
        assert!(
            child.status.success(),
            "{}",
            String::from_utf8_lossy(&child.stdout)
        );
        let file: PathBuf = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| path.to_string_lossy().ends_with(".settings"))
            .unwrap();
        let text: String = std::fs::read_to_string(&file).unwrap();
        std::fs::remove_file(file).unwrap();
        // The new file was renamed over the old one, so none is left behind.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        assert_eq!(text, "RUSMLAI_CACHE=off\nRUSMLAI_THEME=dark\n");
    }
}
