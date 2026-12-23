//! File helpers for the cache: paths, fingerprints and JSONL.

use std::{
    borrow::Cow,
    fs::{self, Metadata, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

use polars::{datatypes::DataType, frame::DataFrame};
use serde::{Serialize, de::DeserializeOwned};

use crate::metadata::{
    constants::{CACHE_DIRECTORY, PLOTS_VERSION},
    error::MetadataError,
};

/// The first value of column `name` as `f64`; NaN if it is null.
pub fn unwrap_f64(frame: &DataFrame, name: &str) -> Result<f64, MetadataError> {
    Ok(frame
        .column(name)?
        .cast(&DataType::Float64)?
        .f64()?
        .get(0)
        .unwrap_or(f64::NAN))
}

/// `(size in bytes, mtime in nanoseconds)` of a file, the key that decides if a cache is stale.
/// Nanoseconds, so a rewrite of the same size within one second is still seen. A time before
/// 1970 is its distance back, negated as a two's-complement `i64` (past 2^63, where no later
/// time lands before 2262), so two such times stay apart; before 1678 it has no fingerprint,
/// and so no cache.
pub fn file_fingerprint(path: impl AsRef<Path>) -> io::Result<(u64, u64)> {
    let meta: Metadata = fs::metadata(path)?;
    let mtime: u64 = match meta.modified()?.duration_since(UNIX_EPOCH) {
        Ok(since) => since.as_nanos() as u64,
        Err(before) => i64::try_from(before.duration().as_nanos())
            .map_err(io::Error::other)?
            .wrapping_neg() as u64,
    };
    Ok((meta.len(), mtime))
}

/// Where the cache file with `suffix` for `csv` lives: `{csv dir}/metadata/{stem}{suffix}`. A
/// file other than a CSV keeps its whole name (`train.parquet.json`), so `train.csv` and
/// `train.parquet` in one folder never share a cache.
///
/// ```
/// use std::path::Path;
/// use rusmlai::metadata::utils::cache_path;
/// let path = cache_path(Path::new("data/train.csv"), ".json");
/// assert_eq!(path, Path::new("data/metadata/train.json"));
/// let other = cache_path(Path::new("data/train.parquet"), ".json");
/// assert_eq!(other, Path::new("data/metadata/train.parquet.json"));
/// ```
pub fn cache_path(csv: &Path, suffix: &str) -> PathBuf {
    let is_csv: bool = csv
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("csv"));
    let name = if is_csv {
        csv.file_stem()
    } else {
        csv.file_name()
    };
    let stem: Cow<str> = name.unwrap_or_default().to_string_lossy();
    csv.with_file_name(CACHE_DIRECTORY)
        .join(format!("{stem}{suffix}"))
}

/// The entries of a JSONL file whose first line is `fingerprint` and [`PLOTS_VERSION`]. `None`
/// if the file is missing or that line differs; lines that don't parse are skipped.
pub fn read_jsonl<T: DeserializeOwned>(path: &Path, fingerprint: (u64, u64)) -> Option<Vec<T>> {
    // Bytes: a line cut inside a multibyte character is no UTF-8, and must not take the rest.
    let bytes: Vec<u8> = fs::read(path).ok()?;
    let mut lines = bytes.split(|b| *b == b'\n');
    if serde_json::from_slice::<(u64, u64, u32)>(lines.next()?).ok()?
        != (fingerprint.0, fingerprint.1, PLOTS_VERSION)
    {
        return None;
    }
    Some(
        lines
            .filter_map(|line| serde_json::from_slice(line).ok())
            .collect(),
    )
}

/// Whether the JSONL file at `path` starts with `fingerprint` and [`PLOTS_VERSION`], the line
/// [`read_jsonl`] checks. Reads that line only.
// ponytail: a newer read can rewrite the file between this check and the append; a lock if
// two processes ever share a CSV.
pub(crate) fn starts_with(path: &Path, fingerprint: (u64, u64)) -> bool {
    use std::io::BufRead;
    let mut first: String = String::new();
    let read = fs::File::open(path)
        .map(io::BufReader::new)
        .and_then(|mut f| f.read_line(&mut first));
    read.is_ok()
        && serde_json::from_str::<(u64, u64, u32)>(first.trim_end()).ok()
            == Some((fingerprint.0, fingerprint.1, PLOTS_VERSION))
}

/// `options` that refuse to open a symlink in place of the file (Unix): a cache next to a CSV
/// in a shared folder like `/tmp` can then not be sent elsewhere by a link that someone else
/// put there (`/tmp/metadata/train.json -> ~/.bashrc`). The write fails, which is a warning.
// ponytail: checks the file only; a `metadata` folder that is itself a planted link still
// moves the writes into the folder it points to. Open each folder with O_NOFOLLOW if needed.
pub(crate) fn no_symlink(options: &mut OpenOptions) -> &mut OpenOptions {
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(options, libc::O_NOFOLLOW);
    options
}

/// `e` with the file it was about, in full: an `io::Error` alone names none.
pub(crate) fn at_path(e: io::Error, verb: &str, path: &Path) -> io::Error {
    let path: PathBuf = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    io::Error::new(
        e.kind(),
        format!("could not {verb} {}: {e}", path.display()),
    )
}

/// Writes `bytes` to the cache file at `path`, creating its folder. A symlink there is refused,
/// as [`no_symlink`] refuses it; the file is replaced whole ([`replace_file`]).
pub(crate) fn write_cache(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        fs::create_dir_all(dir)?;
    }
    if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(io::Error::other(
            "it is a symlink, which a cache file never is",
        ));
    }
    replace_file(path, |file| file.write_all(bytes))
}

/// Writes a new file next to `path` with `write`, then renames it over `path`: a crashed
/// process or a failed write leaves the old file whole, and a reader never sees half of the new
/// one. The new file keeps the old one's permissions. Only a caller that syncs in `write`
/// (`Model::save`) also survives a power cut; a cache file is rebuilt instead.
pub(crate) fn replace_file(
    path: &Path,
    write: impl FnOnce(&mut fs::File) -> io::Result<()>,
) -> io::Result<()> {
    let name: Cow<str> = path
        .file_name()
        .ok_or_else(|| io::Error::other("no file name"))?
        .to_string_lossy();
    // A counter too, so two threads of one process never pick the same name.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n: u64 = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos: u32 = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let temp: PathBuf =
        path.with_file_name(format!(".{name}.{}-{nanos}-{n}.tmp", std::process::id()));
    let written = no_symlink(OpenOptions::new().write(true).create_new(true))
        .open(&temp)
        .and_then(|mut file| {
            write(&mut file)?;
            match fs::metadata(path) {
                Ok(old) => file.set_permissions(old.permissions()),
                Err(_) => Ok(()),
            }
        })
        .and_then(|()| fs::rename(&temp, path));
    if written.is_err() {
        let _ = fs::remove_file(&temp);
    }
    written
}

/// Writes `fingerprint` and [`PLOTS_VERSION`], then one line per entry, replacing the file.
pub fn write_jsonl<T: Serialize>(
    path: &Path,
    fingerprint: (u64, u64),
    entries: &[T],
) -> io::Result<()> {
    let mut out: String =
        serde_json::to_string(&(fingerprint.0, fingerprint.1, PLOTS_VERSION))? + "\n";
    for entry in entries {
        out += &(serde_json::to_string(entry)? + "\n");
    }
    write_cache(path, out.as_bytes())?;
    print_saved(path);
    Ok(())
}

/// Appends one line. Fails with `NotFound` if the file doesn't exist.
pub fn append_jsonl<T: Serialize>(path: &Path, entry: &T) -> io::Result<()> {
    let line: String = serde_json::to_string(entry)?;
    let mut file: fs::File = no_symlink(OpenOptions::new().read(true).append(true)).open(path)?;
    append_line(&mut file, &line)?;
    print_saved(path);
    Ok(())
}

/// Writes `line` and a newline at the end of `file` (opened to read and append). A line cut by
/// a crash has no newline: a fresh one starts first, so this record is not glued to the
/// broken one and lost with it.
pub(crate) fn append_line(file: &mut fs::File, line: &str) -> io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut last: [u8; 1] = *b"\n";
    if file.metadata()?.len() > 0 {
        file.seek(SeekFrom::End(-1))?;
        file.read_exact(&mut last)?;
    }
    let start: &str = if last[0] == b'\n' { "" } else { "\n" };
    file.write_all(format!("{start}{line}\n").as_bytes())
}

/// Tells the user the full path of a file that was just created or updated.
pub(crate) fn print_saved(path: &Path) {
    let full: PathBuf = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    println!("[rusmlai] saved {}", full.display());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty folder of its own under `target/tmp/` (unit tests get no `CARGO_TARGET_TMPDIR`).
    fn scratch(name: &str) -> PathBuf {
        let dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp/utils")
            .join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn cache_path_keeps_the_stem_and_sits_in_metadata() {
        let p = |csv: &str, suffix: &str| cache_path(Path::new(csv), suffix);
        assert_eq!(
            p("data/data.v2.csv", ".json"),
            Path::new("data/metadata/data.v2.json")
        );
        assert_eq!(
            p("train.csv", ".plots.jsonl"),
            Path::new("metadata/train.plots.jsonl")
        );
    }

    #[test]
    fn read_jsonl_rejects_bad_files_and_skips_broken_lines() {
        let dir: PathBuf = scratch("read");
        let path: PathBuf = dir.join("x.jsonl");
        assert!(read_jsonl::<u32>(&path, (1, 2)).is_none()); // missing
        fs::write(&path, "").unwrap();
        assert!(read_jsonl::<u32>(&path, (1, 2)).is_none()); // empty
        fs::write(&path, "not json\n1\n").unwrap();
        assert!(read_jsonl::<u32>(&path, (1, 2)).is_none()); // bad header
        fs::write(&path, "[9,9,1]\n1\n").unwrap();
        assert!(read_jsonl::<u32>(&path, (1, 2)).is_none()); // stale fingerprint
        fs::write(&path, "[1,2]\n1\n").unwrap();
        assert!(read_jsonl::<u32>(&path, (1, 2)).is_none()); // no version: before PLOTS_VERSION
        fs::write(&path, "[1,2,0]\n1\n").unwrap();
        assert!(read_jsonl::<u32>(&path, (1, 2)).is_none()); // an older version
        fs::write(&path, format!("[1,2,{PLOTS_VERSION}]\n1\n2\n{{\"cut")).unwrap();
        assert_eq!(read_jsonl::<u32>(&path, (1, 2)), Some(vec![1, 2])); // broken last line
    }

    #[test]
    fn write_append_read_round_trip() {
        let path: PathBuf = scratch("round").join("deeper").join("x.jsonl");
        write_jsonl(&path, (3, 4), &["a".to_string()]).unwrap();
        append_jsonl(&path, &"b".to_string()).unwrap();
        assert_eq!(
            read_jsonl::<String>(&path, (3, 4)),
            Some(vec!["a".into(), "b".into()])
        );
    }

    #[test]
    fn append_to_a_missing_file_is_an_error() {
        let path: PathBuf = scratch("append").join("none.jsonl");
        let err: io::Error = append_jsonl(&path, &1).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }

    #[test]
    fn fingerprint_changes_when_the_file_grows() {
        let path: PathBuf = scratch("fingerprint").join("x.csv");
        fs::write(&path, "a\n1\n").unwrap();
        let before: (u64, u64) = file_fingerprint(&path).unwrap();
        fs::write(&path, "a\n1\n2\n").unwrap();
        assert_ne!(file_fingerprint(&path).unwrap(), before);
    }

    #[test]
    fn unwrap_f64_gives_nan_for_a_null() {
        let frame: DataFrame = polars::df!("x" => [None::<f64>]).unwrap();
        assert!(unwrap_f64(&frame, "x").unwrap().is_nan());
        assert!(
            unwrap_f64(&frame, "missing")
                .is_err_and(|e| format!("{e:?}").starts_with(r#"Polars(ColumnNotFound(ErrString"#))
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_cache_write_never_follows_a_planted_symlink() {
        let dir: PathBuf = scratch("symlink");
        let victim: PathBuf = dir.join("victim.txt");
        fs::write(&victim, "keep").unwrap();
        let link: PathBuf = dir.join("metadata").join("train.json");
        fs::create_dir_all(link.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&victim, &link).unwrap();
        assert!(
            write_cache(&link, b"overwritten").is_err_and(|e| e.to_string().contains("symlink"))
        );
        assert!(append_jsonl(&link, &1).is_err_and(|e| e.raw_os_error() == Some(libc::ELOOP)));
        assert_eq!(fs::read_to_string(&victim).unwrap(), "keep");
    }

    #[test]
    fn a_rewrite_replaces_the_file_whole_and_leaves_no_temp_file() {
        let dir: PathBuf = scratch("replace");
        let path: PathBuf = dir.join("metadata").join("train.json");
        write_cache(&path, b"old").unwrap();
        // A write that fails halfway keeps the old file.
        let failed = replace_file(&path, |file| {
            file.write_all(b"half")?;
            Err(io::Error::other("disk full"))
        });
        assert!(failed.is_err_and(|e| e.to_string() == "disk full"));
        assert_eq!(fs::read_to_string(&path).unwrap(), "old");
        write_cache(&path, b"new").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "new");
        assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
    }
}
