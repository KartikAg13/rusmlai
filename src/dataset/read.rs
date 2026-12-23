//! Readers besides [`read_csv`](crate::prelude::read_csv): Parquet, Excel and SQL. Each one
//! gives a [`Dataset`] with the stats of every column, like `read_csv`.

use std::{borrow::Cow, fs::File, path::Path};

use calamine::{Data, Reader, open_workbook_auto};
use polars::{
    error::PolarsError,
    frame::DataFrame,
    io::{SerReader, parquet::read::ParquetReader},
    prelude::{Column, DataType, NamedFrom, Series, TimeUnit},
};

use crate::{
    dataset::{Dataset, error::DatasetError, existing},
    error::OrFatal,
    metadata::Metadata,
};

/// One value of a sheet or a database row, before its column gets a type.
#[derive(Debug, Clone, PartialEq)]
enum Cell {
    Null,
    Int(i64),
    /// A MySQL `BIGINT UNSIGNED` past `i64::MAX`.
    UInt(u64),
    Float(f64),
    Bool(bool),
    Text(String),
    /// An Excel duration, in days.
    Duration(f64),
}

/// The column names and the rows of a sheet or a query.
type Rows = (Vec<String>, Vec<Vec<Cell>>);

/// A whole number that an `f64` holds exactly, so it can be an `Int64`.
fn whole(v: f64) -> bool {
    v.fract() == 0.0 && v.abs() < 9.0e15
}

/// The cells of a column with its text cells read as numbers (every text cell must be one, beside
/// numbers) or as true / false (beside booleans), as pandas does; `None` when the column has no
/// text cell or some text stays text.
fn numbers_of_text(cells: &[Cell]) -> Option<Vec<Cell>> {
    if !cells.iter().any(|c| matches!(c, Cell::Text(_))) {
        return None;
    }
    let numeric = |c: &Cell| match c {
        Cell::Text(t) => {
            let t: &str = t.trim();
            match (t.parse::<i64>(), t.parse::<u64>()) {
                (Ok(v), _) => Some(Cell::Int(v)),
                (_, Ok(v)) => Some(Cell::UInt(v)), // two ids past i64 stay two
                // Past u64 a whole number keeps its digits as text (pandas: Python ints), not a
                // rounded float.
                _ if t
                    .trim_start_matches(['+', '-'])
                    .bytes()
                    .all(|b| b.is_ascii_digit())
                    && !t.is_empty() =>
                {
                    None
                }
                // "NAN" is a word to pandas, where Rust's parse reads it as the number.
                _ if t.trim_start_matches(['+', '-']).eq_ignore_ascii_case("nan") => None,
                _ => t
                    .parse::<f64>()
                    .ok()
                    .filter(|_| !t.is_empty())
                    .map(Cell::Float),
            }
        }
        Cell::Int(_) | Cell::UInt(_) | Cell::Float(_) | Cell::Null => Some(c.clone()),
        _ => None,
    };
    let boolean = |c: &Cell| match c {
        Cell::Text(t) => match t.as_str() {
            "True" | "TRUE" | "true" => Some(Cell::Bool(true)),
            "False" | "FALSE" | "false" => Some(Cell::Bool(false)),
            _ => None,
        },
        Cell::Bool(_) | Cell::Null => Some(c.clone()),
        _ => None,
    };
    cells
        .iter()
        .map(numeric)
        .collect::<Option<Vec<Cell>>>()
        .or_else(|| cells.iter().map(boolean).collect())
}

/// One column of cells, typed like pandas and `read_csv`: whole numbers are `Int64`, other
/// numbers `Float64`, true / false `Boolean`, durations `Duration`, anything else (or a mix)
/// text. A null stays null. A whole float is an `Int64` only with `whole_floats` (Excel, where
/// every number is a float, as pandas' `read_excel`); a database's REAL stays a float, -0.0 too.
fn typed(name: &str, cells: &[Cell], whole_floats: bool) -> Column {
    // pandas' `read_excel` reads text cells like a CSV's: "001" is 1, "true" is true, where the
    // whole column of its cells allows it.
    let coerced: Option<Vec<Cell>> = if whole_floats {
        numbers_of_text(cells)
    } else {
        None
    };
    let original: &[Cell] = cells; // text stays as written ("-001", not "-1") when no type fits
    let cells: &[Cell] = coerced.as_deref().unwrap_or(cells);
    let mut values = cells.iter().filter(|c| **c != Cell::Null).peekable();
    let some: bool = values.peek().is_some();
    let all =
        |test: &dyn Fn(&Cell) -> bool| some && cells.iter().filter(|c| **c != Cell::Null).all(test);
    let series: Series = if all(&|c| {
        matches!(c, Cell::Int(_)) || matches!(c, Cell::Float(v) if whole_floats && whole(*v))
    }) {
        let ints: Vec<Option<i64>> = cells
            .iter()
            .map(|c| match c {
                Cell::Int(v) => Some(*v),
                Cell::Float(v) => Some(*v as i64),
                _ => None,
            })
            .collect();
        Series::new(name.into(), ints)
    } else if all(&|c| {
        matches!(c, Cell::UInt(_))
            || matches!(c, Cell::Int(v) if *v >= 0)
            || matches!(c, Cell::Float(v) if whole_floats && whole(*v) && *v >= 0.0)
    }) {
        // pandas' uint64: every value exact, so two keys past i64::MAX stay two. Excel
        // keeps its numbers as floats, so a whole one beside them is a key too.
        let uints: Vec<Option<u64>> = cells
            .iter()
            .map(|c| match c {
                Cell::Int(v) => Some(*v as u64),
                Cell::UInt(v) => Some(*v),
                Cell::Float(v) => Some(*v as u64),
                _ => None,
            })
            .collect();
        Series::new(name.into(), uints)
    } else if all(&|c| matches!(c, Cell::Int(_) | Cell::UInt(_) | Cell::Float(_)))
            // pandas: a u64 past i64::MAX with a float is float64, with a negative object.
            // An Excel number that is whole counts as an integer here ([-1, u64::MAX] is text).
            && (cells.iter().any(|c| matches!(c, Cell::Float(v) if !(whole_floats && whole(*v)))) || !cells.iter().any(|c| matches!(c, Cell::UInt(_))))
    {
        let floats: Vec<Option<f64>> = cells
            .iter()
            .map(|c| match c {
                Cell::Int(v) => Some(*v as f64),
                Cell::UInt(v) => Some(*v as f64),
                Cell::Float(v) => Some(*v),
                _ => None,
            })
            .collect();
        Series::new(name.into(), floats)
    } else if all(&|c| matches!(c, Cell::Duration(_))) {
        // pandas 3's timedelta: microseconds.
        let micros: Vec<Option<f64>> = cells
            .iter()
            .map(|c| match c {
                Cell::Duration(days) => Some((days * 86_400e6).round()),
                _ => None,
            })
            .collect();
        // A span past i64 microseconds (or NaN) would saturate in `as i64`: text, like a failed cast.
        if micros
            .iter()
            .flatten()
            .any(|m| !(i64::MIN as f64..i64::MAX as f64).contains(m))
        {
            return typed_text(name, original);
        }
        let nanos: Vec<Option<i64>> = micros.iter().map(|m| m.map(|m| m as i64)).collect();
        let duration: DataType = DataType::Duration(TimeUnit::Microseconds);
        return Series::new(name.into(), nanos)
            .cast(&duration)
            .map_or_else(|_| typed_text(name, original), Column::from);
    } else if all(&|c| matches!(c, Cell::Bool(_))) {
        let bools: Vec<Option<bool>> = cells
            .iter()
            .map(|c| match c {
                Cell::Bool(v) => Some(*v),
                _ => None,
            })
            .collect();
        Series::new(name.into(), bools)
    } else {
        return typed_text(name, original);
    };
    series.into()
}

/// The cells as text, a duration as its days.
fn typed_text(name: &str, cells: &[Cell]) -> Column {
    let texts: Vec<Option<String>> = cells
        .iter()
        .map(|c| match c {
            Cell::Null => None,
            Cell::Int(v) => Some(v.to_string()),
            Cell::UInt(v) => Some(v.to_string()),
            Cell::Float(v) | Cell::Duration(v) => Some(v.to_string()),
            Cell::Bool(v) => Some(v.to_string()),
            Cell::Text(v) => Some(v.clone()),
        })
        .collect();
    Series::new(name.into(), texts).into()
}

/// The text pandas reads as a missing value by default (`read_csv` and `read_excel`'s
/// `na_values`): `pandas._libs.parsers.STR_NA_VALUES`.
pub(crate) const NA_VALUES: [&str; 19] = [
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
    "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
];

/// `names` with a repeated name as `.1`, `.2`, ... like pandas 3, which never gives a repeat
/// a name another column already has: `a, a, a.1` is `a, a.2, a.1`.
pub(crate) fn unique_names(names: Vec<String>) -> Vec<String> {
    let given: std::collections::HashSet<String> = names.iter().cloned().collect();
    let mut used: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut unique: Vec<String> = Vec::with_capacity(names.len());
    for name in names {
        let mut candidate: String = name.clone();
        let mut n: usize = 0;
        while used.contains(&candidate) || (n > 0 && given.contains(&candidate)) {
            n += 1;
            candidate = format!("{name}.{n}");
        }
        used.insert(candidate.clone());
        unique.push(candidate);
    }
    unique
}

/// The bytes of the CSV at `path` as pandas tokenizes them, or `None` when Polars reads the file
/// as it is. pandas skips a line that is empty or holds only spaces, tabs (no tab in a TSV, where
/// it parts empty fields) and a `\r`, outside quotes, above the header too (`skip_blank_lines`);
/// Polars reads it as a row of nulls, and spaces as text that turns a number column into text.
/// pandas reads a quote inside an unquoted field (`5ft 10"`) as text, where Polars fails the
/// read: such a field is quoted, its quotes doubled; and bytes after a closing quote (`"a"b`)
/// as part of the field (`ab`). pandas ends a line at a lone `\r` (old Mac files), which
/// Polars reads as text, so the whole file was one header line: it becomes `\n`.
pub(crate) fn cleaned_csv(path: &Path, separator: u8) -> std::io::Result<Option<Vec<u8>>> {
    use std::io::Read;
    // A quick pass in chunks (3 ms for 44 MB): a blank line needs a newline, or the start,
    // followed by a blank byte, so a file without that pair is never held in memory.
    let mut file: File = File::open(path)?;
    let (mut chunk, mut before, mut maybe, mut first): (Vec<u8>, u8, bool, bool) =
        (vec![0; 1 << 20], b'\n', false, true);
    while !maybe {
        match file.read(&mut chunk)? {
            0 => break,
            n => {
                // A byte order mark is not the first line's start: a blank line after it is.
                let from: usize =
                    if std::mem::take(&mut first) && chunk[..n].starts_with(b"\xef\xbb\xbf") {
                        3
                    } else {
                        0
                    };
                maybe = maybe_blank(before, &chunk[from..n]) || chunk[..n].contains(&b'"');
                before = if from < n { chunk[n - 1] } else { before };
            }
        }
    }
    maybe |= before == b'\r'; // the last byte: a lone \r
    if !maybe {
        return Ok(None);
    }
    // ponytail: a file past the quick pass (lines that start with a space, any quote) is held
    // twice in memory, the bytes and the kept copy; stream both scans in chunks if a big one needs it.
    let bytes: Vec<u8> = std::fs::read(path)?;
    // A UTF-8 byte order mark is before the first field, not in it: a quote after it opens.
    let bom: usize = if bytes.starts_with(b"\xef\xbb\xbf") {
        3
    } else {
        0
    };
    let mut scan: BlankLines = BlankLines::new(separator);
    if !scan.feed(&bytes[bom..], None) && !scan.finish() {
        return Ok(None); // only a line that starts with a space, a blank line or a quote inside quotes
    }
    let mut kept: Vec<u8> = Vec::with_capacity(bytes.len());
    kept.extend_from_slice(&bytes[..bom]);
    let mut scan: BlankLines = BlankLines::new(separator);
    scan.feed(&bytes[bom..], Some(&mut kept));
    scan.close(&mut kept);
    Ok(Some(kept))
}

/// True when `bytes` (after the byte `before`) hold a newline followed by a blank byte, which
/// every blank line starts with. Branch-free over blocks, so it vectorizes.
fn maybe_blank(before: u8, bytes: &[u8]) -> bool {
    let blank = |b: u8| (b == b'\n') | (b == b'\r') | (b == b' ') | (b == b'\t');
    // A pair that starts a blank line, or a \r without its \n.
    let pair = |a: u8, b: u8| ((a == b'\n') & blank(b)) | ((a == b'\r') & (b != b'\n'));
    let mut hit: bool = bytes.first().is_some_and(|b| pair(before, *b));
    // Each block of `bytes` beside the same block one byte on, so pairs across blocks count.
    for (now, next) in bytes
        .chunks(4096)
        .zip(bytes.get(1..).unwrap_or_default().chunks(4096))
    {
        if hit {
            break;
        }
        hit = now
            .iter()
            .zip(next)
            .fold(false, |h, (a, b)| h | pair(*a, *b));
    }
    hit
}

/// Where a scan of CSV bytes is: pandas' tokenizer, where a quote opens only at a field's start.
#[derive(Clone, Copy)]
enum Scan {
    /// Only blank bytes on this line so far (held back until the line shows data).
    LineStart,
    FieldStart,
    Unquoted,
    /// An unquoted field that holds a quote: written quoted, closed at its end.
    Requoted,
    Quoted,
    /// A quote inside quotes: the end of the field, or the first of `""`.
    QuoteInQuoted,
}

/// A scan for blank lines and quotes inside unquoted fields that keeps its place across chunks.
struct BlankLines {
    separator: u8,
    state: Scan,
    held: Vec<u8>,
    /// Where the current field starts in `out`.
    field: usize,
}

impl BlankLines {
    fn new(separator: u8) -> Self {
        Self {
            separator,
            state: Scan::LineStart,
            held: Vec::new(),
            field: 0,
        }
    }

    /// Reads `bytes`, copying every byte of a line that is not blank into `out`, and quoting an
    /// unquoted field that holds a quote; true when a blank line or such a quote was in them.
    fn feed(&mut self, bytes: &[u8], mut out: Option<&mut Vec<u8>>) -> bool {
        let mut found: bool = false;
        for (i, &b) in bytes.iter().enumerate() {
            // A \r without its \n, outside quotes, ends the line, as in pandas. (`bytes` is the
            // whole file, so the next byte is there.)
            let lone: bool = b == b'\r'
                && bytes.get(i + 1) != Some(&b'\n')
                && !matches!(self.state, Scan::Quoted);
            found |= lone;
            let b: u8 = if lone { b'\n' } else { b };
            if let Scan::LineStart = self.state {
                match b {
                    b'\n' => {
                        (found, self.held) = (true, Vec::new());
                        continue;
                    }
                    b' ' | b'\r' => {
                        self.held.push(b);
                        continue;
                    }
                    b'\t' if self.separator != b'\t' => {
                        self.held.push(b);
                        continue;
                    }
                    _ => {
                        // Spaces before the first byte are the field's: a quote after them is
                        // text, as pandas reads ` "x` (no `skipinitialspace`).
                        self.state = if self.held.is_empty() {
                            Scan::FieldStart
                        } else {
                            Scan::Unquoted
                        };
                        if let Some(out) = out.as_deref_mut() {
                            self.field = out.len();
                            out.append(&mut self.held);
                        }
                        self.held.clear();
                    }
                }
            }
            let (separator, newline): (bool, bool) = (b == self.separator, b == b'\n');
            if let Some(out) = out.as_deref_mut() {
                match self.state {
                    Scan::Unquoted if b == b'"' => {
                        out.insert(self.field, b'"');
                        out.extend_from_slice(b"\"\"");
                    }
                    Scan::Requoted if b == b'"' => out.extend_from_slice(b"\"\""),
                    // `"a"b` is `ab` in pandas: the closing quote moves to the field's end.
                    Scan::QuoteInQuoted if !(separator || newline || b == b'\r' || b == b'"') => {
                        out.pop();
                        out.push(b);
                    }
                    Scan::Requoted if separator || newline => {
                        Self::close_field(out, newline);
                        out.push(b);
                    }
                    _ => out.push(b),
                }
                if separator {
                    self.field = out.len();
                }
            }
            self.state = match self.state {
                Scan::FieldStart if b == b'"' => Scan::Quoted,
                Scan::Quoted if b == b'"' => Scan::QuoteInQuoted,
                Scan::Quoted => Scan::Quoted,
                Scan::QuoteInQuoted if b == b'"' => Scan::Quoted,
                _ if newline => Scan::LineStart,
                _ if separator => Scan::FieldStart,
                Scan::Unquoted if b == b'"' => {
                    found = true;
                    Scan::Requoted
                }
                Scan::Requoted => Scan::Requoted,
                Scan::QuoteInQuoted if b == b'\r' => Scan::QuoteInQuoted, // the \r of \r\n
                Scan::QuoteInQuoted => {
                    found = true;
                    Scan::Requoted
                }
                _ => Scan::Unquoted,
            };
        }
        found
    }

    /// The closing quote of a requoted field, before the `\r` of a `\r\n` line end.
    fn close_field(out: &mut Vec<u8>, newline: bool) {
        match out.last() {
            Some(b'\r') if newline => out.insert(out.len() - 1, b'"'),
            _ => out.push(b'"'),
        }
    }

    /// The end of the file: closes a requoted last field (and a `\r` stays outside it).
    fn close(&mut self, out: &mut Vec<u8>) {
        if let Scan::Requoted = self.state {
            Self::close_field(out, true);
        }
    }

    /// The end of the file: true when its last line, with no newline after it, is blank.
    fn finish(&mut self) -> bool {
        matches!(self.state, Scan::LineStart) && !std::mem::take(&mut self.held).is_empty()
    }
}

/// The table of `rows`. A repeated name gets `.1`, `.2`, ... like pandas. `whole_floats`: see
/// [`typed`].
fn frame((names, rows): Rows, whole_floats: bool) -> Result<DataFrame, DatasetError> {
    let unique: Vec<String> = unique_names(names);
    let columns: Vec<Column> = unique
        .iter()
        .enumerate()
        .map(|(j, name)| {
            let cells: Vec<Cell> = rows
                .iter()
                .map(|row| row.get(j).cloned().unwrap_or(Cell::Null))
                .collect();
            typed(name, &cells, whole_floats)
        })
        .collect();
    Ok(DataFrame::new(rows.len(), columns)?)
}

/// `dataframe` with its stats computed now, under `path` (charts and models use its folder).
fn dataset(dataframe: DataFrame, path: &str) -> Result<Dataset, DatasetError> {
    let metadata: Metadata = Metadata::try_new(&dataframe, path)?;
    Ok(Dataset {
        dataframe,
        metadata,
    })
}

/// [`read_parquet`] that returns an error instead of panicking.
///
/// # Errors
///
/// [`DatasetError::FileNotFound`] when there is no file at `path`, and
/// [`DatasetError::Read`] when it isn't a Parquet file.
pub fn try_read_parquet(path: impl AsRef<Path>) -> Result<Dataset, DatasetError> {
    let path: &Path = path.as_ref();
    existing(path)?;
    // One chunk per column, like `read_csv`: Parquet comes in one chunk per row group.
    let mut dataframe: DataFrame = ParquetReader::new(File::open(path).map_err(|e| read(path, e))?)
        .set_rechunk(true)
        .finish()
        .map_err(|e| read(path, e))?;
    // A decimal column as float64, the type every number column here takes.
    for name in dataframe.get_column_names_owned() {
        let column: &Column = &dataframe.columns()[dataframe
            .get_column_index(&name)
            .expect("a name of the frame")];
        if matches!(column.dtype(), DataType::Decimal(..)) {
            let float: Column = column.cast(&DataType::Float64)?;
            dataframe.with_column(float)?;
        }
    }
    let metadata: Metadata = Metadata::try_load(&dataframe, path)?;
    Ok(Dataset {
        dataframe,
        metadata,
    })
}

/// Reads a Parquet file into a [`Dataset`], with the stats cached next to it like
/// [`read_csv`](crate::prelude::read_csv) (`metadata/{name}.parquet.json`). The column types
/// come from the file. (pandas: `pd.read_parquet`)
///
/// # Panics
///
/// If the file doesn't exist or isn't Parquet. [`try_read_parquet`] returns these as errors.
///
/// # Examples
///
/// Basic:
/// ```
/// use rusmlai::prelude::*;
///
/// let ds = read_parquet("tests/fixtures/data/students.parquet");
/// assert_eq!(ds.shape(), (12, 6));
/// ```
///
/// Advanced: the file keeps its types, so `age` stays whole numbers with one null:
/// ```
/// # use rusmlai::prelude::*;
/// let ds = read_parquet("tests/fixtures/data/students.parquet");
/// assert_eq!(ds.dtypes(), ["i64", "str", "i64", "f64", "str", "bool"]);
/// assert_eq!(ds.try_column_info("age").unwrap().null_count, 1);
/// ```
///
/// Edge case: a missing file panics with the path and the working directory:
/// ```should_panic
/// rusmlai::prelude::read_parquet("does/not/exist.parquet"); // panics: file not found at ...
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// ds = pd.read_parquet("tests/fixtures/data/students.parquet")
/// assert ds.shape == (12, 6)
/// assert ds["age"].isna().sum() == 1
/// ```
#[track_caller]
pub fn read_parquet(path: impl AsRef<Path>) -> Dataset {
    try_read_parquet(path).or_fatal()
}

/// Why Polars could not read the CSV at `path`: the file, the line with too many fields as
/// pandas names it, and how to fix bytes that are not UTF-8.
pub(crate) fn csv_error(path: &Path, error: PolarsError) -> DatasetError {
    let tab: bool = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("tsv"));
    let (separator, name): (u8, &str) = if tab { (b'\t', "tab") } else { (b',', "comma") };
    let reason: String = error.to_string();
    if reason.contains("more fields")
        && let Some((line, fields, header)) = std::fs::read(path)
            .ok()
            .and_then(|text| long_line(&text, separator))
    {
        return read(
            path,
            format!(
                "line {line} has {fields} fields, but the header has {header}: quote a field that holds a {name}, or fix that line"
            ),
        );
    }
    if reason.contains("utf-8") {
        return read(
            path,
            format!(
                "{reason}: the file is not UTF-8. Convert it first, for example with iconv -f latin1 -t utf-8"
            ),
        );
    }
    read(path, reason)
}

/// The first line of a CSV with more fields than its header: (line, its fields, the header's).
/// A quote opens a quoted part only at the start of a field, as in pandas.
fn long_line(text: &[u8], separator: u8) -> Option<(usize, usize, usize)> {
    let text: &[u8] = text.strip_prefix(b"\xef\xbb\xbf").unwrap_or(text);
    // The line being read and the one its record began on; the record's fields so far.
    let (mut line, mut start, mut fields, mut header) = (1, 1, 1, 0);
    let (mut quoted, mut at_start, mut closed, mut blank) = (false, true, false, true);
    for (i, &byte) in text.iter().chain(b"\n").enumerate() {
        let after_quote: bool = std::mem::take(&mut closed);
        match byte {
            b'"' if quoted => (quoted, closed) = (false, true),
            b'"' if at_start || after_quote => quoted = true,
            _ if quoted => {}
            b'\n' | b'\r' => {
                if !blank {
                    if header == 0 {
                        header = fields;
                    } else if fields > header {
                        return Some((start, fields, header));
                    }
                }
                (fields, blank) = (1, true);
            }
            _ if byte == separator => fields += 1,
            _ => {}
        }
        at_start = !quoted && (byte == separator || byte == b'\n' || byte == b'\r');
        blank &= matches!(byte, b' ' | b'\t' | b'\r' | b'\n');
        if byte == b'\n' || (byte == b'\r' && text.get(i + 1) != Some(&b'\n')) {
            line += 1;
            if !quoted {
                start = line;
            }
        }
    }
    None
}

/// A [`DatasetError::Read`] of `path`.
fn read(path: &Path, reason: impl ToString) -> DatasetError {
    DatasetError::Read {
        what: path.display().to_string(),
        reason: reason.to_string(),
    }
}

/// A sheet cell. A date is `2024-01-05` (with ` 13:45:00` when it has a time), a duration a
/// duration (pandas' timedelta), and an error cell (`#DIV/0!`) null.
fn excel(cell: &Data) -> Cell {
    match cell {
        Data::Int(v) => Cell::Int(*v),
        Data::Float(v) => Cell::Float(*v),
        Data::Bool(v) => Cell::Bool(*v),
        Data::String(v) if NA_VALUES.contains(&v.as_str()) => Cell::Null, // as pandas' read_excel
        Data::String(v) | Data::DateTimeIso(v) | Data::DurationIso(v) => Cell::Text(v.clone()),
        Data::DateTime(v) if v.is_datetime() => v.as_datetime().map_or(Cell::Null, |t| {
            let text: String = t.to_string();
            Cell::Text(text.strip_suffix(" 00:00:00").unwrap_or(&text).to_string())
        }),
        Data::DateTime(v) => Cell::Duration(v.as_f64()),
        Data::Error(_) | Data::Empty => Cell::Null,
    }
}

/// [`read_excel`] that returns an error instead of panicking.
///
/// # Errors
///
/// - [`DatasetError::FileNotFound`] when there is no file at `path`.
/// - [`DatasetError::SheetNotFound`] for an unknown sheet. The message lists the sheets.
/// - [`DatasetError::Read`] when the file isn't a workbook.
///
/// ```
/// use rusmlai::prelude::*;
/// let error = try_read_excel("tests/fixtures/data/students.xlsx", "nope").unwrap_err();
/// assert!(matches!(&error, DatasetError::SheetNotFound { available, .. } if available.contains("top")));
/// let error = try_read_excel("tests/fixtures/data/students.csv", "").unwrap_err();
/// assert!(matches!(error, DatasetError::Read { .. }));
/// ```
pub fn try_read_excel(path: impl AsRef<Path>, sheet_name: &str) -> Result<Dataset, DatasetError> {
    let path: &Path = path.as_ref();
    existing(path)?;
    let mut book = open_workbook_auto(path).map_err(|e| read(path, e))?;
    let sheets: Vec<String> = book.sheet_names();
    let sheet: &str = match sheet_name {
        "" => sheets.first().map_or("", String::as_str),
        name => name,
    };
    if !sheets.iter().any(|s| s == sheet) {
        return Err(DatasetError::SheetNotFound {
            sheet: sheet.into(),
            available: sheets.join(", "),
        });
    }
    let range = book.worksheet_range(sheet).map_err(|e| read(path, e))?;
    // pandas reads from A1: blank rows above the used cells and blank columns left of them are
    // part of the table (the header row then blank, so every name "Unnamed: i").
    let (top, left): (usize, usize) = range
        .start()
        .map_or((0, 0), |(r, c)| (r as usize, c as usize));
    let width: usize = if range.is_empty() {
        0
    } else {
        left + range.width()
    };
    let mut lines = range.rows();
    let header: Vec<&Data> = match top {
        0 => lines
            .next()
            .map(|line| line.iter().collect())
            .unwrap_or_default(),
        _ => Vec::new(),
    };
    let names: Vec<String> = (0..width)
        .map(|i| match i.checked_sub(left).and_then(|j| header.get(j)) {
            // An empty text header is no name either, as in `read_csv` and pandas.
            None | Some(Data::Empty) => format!("Unnamed: {i}"),
            Some(Data::String(s)) if s.is_empty() => format!("Unnamed: {i}"),
            Some(cell) => cell.to_string(),
        })
        .collect();
    let blank: usize = top.saturating_sub(1); // the rows between the header and the used cells
    let rows: Vec<Vec<Cell>> = std::iter::repeat_n(Vec::new(), blank)
        .chain(lines.map(|line| {
            std::iter::repeat_n(Cell::Null, left)
                .chain(line.iter().map(excel))
                .collect()
        }))
        .collect();
    dataset(frame((names, rows), true)?, &path.to_string_lossy())
}

/// Reads one sheet of an Excel or OpenDocument workbook (`.xlsx`, `.xlsm`, `.xlsb`, `.xls`,
/// `.ods`) into a [`Dataset`]. The first row names the columns. (pandas: `pd.read_excel`)
///
/// `sheet_name = ""` reads the first sheet, like pandas' `sheet_name=0`. Each column gets a
/// type like `read_csv` gives: whole numbers are `i64`, other numbers `f64`, true / false
/// `bool`, and anything else, dates included (`2024-01-05`), text. An empty cell is null. A
/// workbook has several sheets, so the stats are computed on every read, not cached.
///
/// # Panics
///
/// If the file or the sheet doesn't exist, or the file isn't a workbook. [`try_read_excel`]
/// returns these as errors.
///
/// # Examples
///
/// Basic: the first sheet:
/// ```
/// use rusmlai::prelude::*;
///
/// let ds = read_excel("tests/fixtures/data/students.xlsx", "");
/// assert_eq!(ds.shape(), (12, 6));
/// assert_eq!(ds.dtypes(), ["i64", "str", "i64", "f64", "str", "bool"]);
/// ```
///
/// Advanced: a sheet by name, and the old `.xls` format:
/// ```
/// # use rusmlai::prelude::*;
/// let top = read_excel("tests/fixtures/data/students.xlsx", "top");
/// assert_eq!(top.columns(), ["name", "cgpa"]);
/// let old = read_excel("tests/fixtures/data/students.xls", "");
/// assert_eq!(old.shape(), (12, 6));
/// ```
///
/// Edge case: an unknown sheet lists the sheets there are:
/// ```
/// # use rusmlai::prelude::*;
/// let err = try_read_excel("tests/fixtures/data/students.xlsx", "grades").unwrap_err();
/// assert_eq!(err.to_string(), "sheet 'grades' not found. Sheets: students, top");
/// ```
///
/// Python:
///
/// ```python
/// import pandas as pd
/// ds = pd.read_excel("tests/fixtures/data/students.xlsx")
/// assert ds.shape == (12, 6)
/// top = pd.read_excel("tests/fixtures/data/students.xlsx", sheet_name="top")
/// assert top.columns.tolist() == ["name", "cgpa"]
/// old = pd.read_excel("tests/fixtures/data/students.xls")  # needs xlrd
/// assert old.shape == (12, 6)
/// ```
#[track_caller]
pub fn read_excel(path: impl AsRef<Path>, sheet_name: &str) -> Dataset {
    try_read_excel(path, sheet_name).or_fatal()
}

/// `con` without its password, for messages: `postgresql://user:secret@host/db` shows as
/// `postgresql://…@host/db`.
fn redacted(con: &str) -> Cow<'_, str> {
    match (con.find("://"), con.rfind('@')) {
        (Some(scheme), Some(at)) if at > scheme => {
            format!("{}…{}", &con[..scheme + 3], &con[at..]).into()
        }
        _ => con.into(),
    }
}

/// The rows of `sql` on the SQLite file `path`, opened read-only.
fn sqlite(sql: &str, path: &str) -> Result<Rows, String> {
    use rusqlite::{Connection, OpenFlags, types::ValueRef};
    let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| e.to_string())?;
    let mut statement = db.prepare(sql).map_err(|e| e.to_string())?;
    let names: Vec<String> = statement.column_names().map(str::to_string).collect();
    let mut found = statement.query([]).map_err(|e| e.to_string())?;
    let mut rows: Vec<Vec<Cell>> = Vec::new();
    // SQLite keeps a type per value, so a column can hold 7 and '7': read as text, with a warning.
    let (mut numbers, mut texts): (Vec<bool>, Vec<bool>) =
        (vec![false; names.len()], vec![false; names.len()]);
    while let Some(row) = found.next().map_err(|e| e.to_string())? {
        let mut cells: Vec<Cell> = Vec::with_capacity(names.len());
        for (i, name) in names.iter().enumerate() {
            cells.push(match row.get_ref(i).map_err(|e| e.to_string())? {
                ValueRef::Null => Cell::Null,
                ValueRef::Integer(v) => Cell::Int(v),
                ValueRef::Real(v) => Cell::Float(v),
                ValueRef::Text(v) => {
                    texts[i] = true;
                    Cell::Text(String::from_utf8_lossy(v).into_owned())
                }
                ValueRef::Blob(_) => {
                    return Err(format!(
                        "column '{name}' holds binary data (BLOB): leave it out of the query"
                    ));
                }
            });
        }
        for (i, cell) in cells.iter().enumerate() {
            numbers[i] |= matches!(cell, Cell::Int(_) | Cell::Float(_));
        }
        rows.push(cells);
    }
    // Such a column reads as text (pandas: object), so '' or 'N/A' in an INTEGER column does not
    // lose every other column.
    for i in (0..names.len()).filter(|i| numbers[*i] && texts[*i]) {
        crate::error::warn(format_args!(
            "column '{}' holds both numbers and text: read as text (7 and '7' become one value); CAST it in the query to choose",
            names[i]
        ));
    }
    Ok((names, rows))
}

/// The rows of `sql` on the PostgreSQL server at `url`, without TLS.
fn postgres(sql: &str, url: &str) -> Result<Rows, String> {
    use postgres::{Client, NoTls};
    let mut client: Client = Client::connect(url, NoTls).map_err(|e| e.to_string())?;
    let statement = client.prepare(sql).map_err(|e| e.to_string())?;
    let names: Vec<String> = (statement.columns().iter())
        .map(|c| c.name().to_string())
        .collect();
    let found = client.query(&statement, &[]).map_err(|e| e.to_string())?;
    let rows = found.iter().map(|row| {
        (row.columns().iter().enumerate())
            .map(|(i, column)| {
                let cell = match column.type_().name() {
                    "bool" => row.try_get::<_, Option<bool>>(i).map(|v| v.map(Cell::Bool)),
                    "int2" => row
                        .try_get::<_, Option<i16>>(i)
                        .map(|v| v.map(|v| Cell::Int(v.into()))),
                    "int4" => row
                        .try_get::<_, Option<i32>>(i)
                        .map(|v| v.map(|v| Cell::Int(v.into()))),
                    "int8" => row.try_get::<_, Option<i64>>(i).map(|v| v.map(Cell::Int)),
                    "float4" => row
                        .try_get::<_, Option<f32>>(i)
                        .map(|v| v.map(|v| Cell::Float(v.into()))),
                    "float8" => row.try_get::<_, Option<f64>>(i).map(|v| v.map(Cell::Float)),
                    "text" | "varchar" | "bpchar" | "name" => row
                        .try_get::<_, Option<String>>(i)
                        .map(|v| v.map(Cell::Text)),
                    other => {
                        let name: &str = column.name();
                        return Err(format!(
                            "column '{name}' has the type {other}: cast it in the query, \
                             like {name}::float8 or {name}::text"
                        ));
                    }
                };
                cell.map(|c| c.unwrap_or(Cell::Null))
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<Cell>, String>>()
    });
    Ok((names, rows.collect::<Result<_, _>>()?))
}

/// The rows of `sql` on the MySQL server at `url`, without TLS.
fn mysql(sql: &str, url: &str) -> Result<Rows, String> {
    use mysql::{Conn, Opts, Value, consts::ColumnType as T, prelude::Queryable};
    let opts: Opts = Opts::from_url(url).map_err(|e| e.to_string())?;
    let mut conn: Conn = Conn::new(opts).map_err(|e| e.to_string())?;
    let found = conn.query_iter(sql).map_err(|e| e.to_string())?;
    let columns = found.columns();
    let names: Vec<String> = (columns.as_ref().iter())
        .map(|c| c.name_str().into_owned())
        .collect();
    let kinds: Vec<T> = columns.as_ref().iter().map(|c| c.column_type()).collect();
    let mut rows: Vec<Vec<Cell>> = Vec::new();
    for row in found {
        let row = row.map_err(|e| e.to_string())?;
        let cells = (0..names.len()).map(|i| match row.as_ref(i).unwrap_or(&Value::NULL) {
            Value::NULL => Cell::Null,
            Value::Int(v) => Cell::Int(*v),
            Value::UInt(v) => i64::try_from(*v).map_or(Cell::UInt(*v), Cell::Int),
            Value::Float(v) => Cell::Float((*v).into()),
            Value::Double(v) => Cell::Float(*v),
            // The text protocol sends every value as text: the column type says what it is.
            Value::Bytes(v) => {
                let text: String = String::from_utf8_lossy(v).into_owned();
                match kinds[i] {
                    T::MYSQL_TYPE_TINY
                    | T::MYSQL_TYPE_SHORT
                    | T::MYSQL_TYPE_INT24
                    | T::MYSQL_TYPE_LONG
                    | T::MYSQL_TYPE_LONGLONG
                    // An UNSIGNED BIGINT past i64::MAX stays exact, as the binary protocol's.
                    | T::MYSQL_TYPE_YEAR => match (text.parse::<i64>(), text.parse::<u64>()) {
                        (Ok(v), _) => Cell::Int(v),
                        (_, Ok(v)) => Cell::UInt(v),
                        _ => Cell::Text(text),
                    },
                    T::MYSQL_TYPE_FLOAT
                    | T::MYSQL_TYPE_DOUBLE
                    | T::MYSQL_TYPE_DECIMAL
                    | T::MYSQL_TYPE_NEWDECIMAL => {
                        text.parse().map_or(Cell::Text(text), Cell::Float)
                    }
                    _ => Cell::Text(text),
                }
            }
            other => Cell::Text(other.as_sql(true).trim_matches('\'').to_string()),
        });
        rows.push(cells.collect());
    }
    Ok((names, rows))
}

/// [`read_sql`] that returns an error instead of panicking.
///
/// # Errors
///
/// - [`DatasetError::FileNotFound`] when `con` is a SQLite file that doesn't exist. No empty
///   database is created.
/// - [`DatasetError::InvalidOption`] when `con` is a URL of another kind, like SQLAlchemy's
///   `sqlite:///data.db`.
/// - [`DatasetError::Read`] when the connection or the query fails. The message shows `con`
///   without its password.
///
/// ```
/// use rusmlai::prelude::*;
/// let error = try_read_sql("SELECT * FROM nope", "tests/fixtures/data/students.db").unwrap_err();
/// assert!(matches!(error, DatasetError::Read { .. }));
/// let error = try_read_sql("SELECT 1", "tests/fixtures/data/no-such.db").unwrap_err();
/// assert!(matches!(error, DatasetError::FileNotFound { .. }));
/// ```
pub fn try_read_sql(sql: &str, con: &str) -> Result<Dataset, DatasetError> {
    let server: bool = ["postgresql://", "postgres://", "mysql://"]
        .iter()
        .any(|scheme| con.starts_with(scheme));
    if !server {
        // "sqlite:///data.db" and "postgresql+psycopg2://..." are SQLAlchemy's, not a path.
        let url: bool = con.split_once(":/").is_some_and(|(scheme, _)| {
            scheme.len() > 1
                && scheme
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '+')
        });
        if url && !Path::new(con).is_file() {
            return Err(DatasetError::InvalidOption {
                option: "con",
                value: redacted(con).into_owned(),
                expected: "a SQLite file path (\"data.db\"), or a postgresql://, postgres:// or mysql:// URL",
            });
        }
        existing(Path::new(con))?;
    }
    let rows: Rows = match con {
        _ if con.starts_with("mysql://") => mysql(sql, con),
        _ if server => postgres(sql, con),
        _ => sqlite(sql, con),
    }
    // A statement with no result columns returns no table (pandas: "This result object does
    // not return rows"), never an empty one.
    .and_then(|rows| match rows.0.is_empty() {
        true => Err("the statement returns no columns: read_sql reads a query (SELECT ...)".into()),
        false => Ok(rows),
    })
    .map_err(|reason| DatasetError::Read {
        what: redacted(con).into_owned(),
        reason,
    })?;
    dataset(frame(rows, false)?, if server { "" } else { con })
}

/// The result of a SQL query as a [`Dataset`], with the stats of every column.
/// (pandas: `pd.read_sql(sql, con)`)
///
/// `con` is a SQLite file, or a server URL: `postgresql://user:password@host:5432/db` or
/// `mysql://user:password@host:3306/db` (no TLS). A SQLite file is opened read-only, and its
/// folder holds the chart and model files, like a CSV's; a server's dataset is in memory. A
/// query's rows can change between reads, so the stats are not cached.
///
/// Each column gets a type like `read_csv` gives: whole numbers are `i64`, other numbers
/// `f64`, and text stays text. SQLite has no true / false type, so a boolean column is 0 / 1.
/// PostgreSQL types other than numbers, booleans and text (`numeric`, dates) fail with a hint
/// to cast them in the query (`price::float8`, `day::text`); MySQL gives them as text.
///
/// # Panics
///
/// If the database can't be reached or the query fails. [`try_read_sql`] returns these as
/// errors.
///
/// # Examples
///
/// Basic: a SQLite file:
/// ```
/// use rusmlai::prelude::*;
///
/// let ds = read_sql("SELECT * FROM students", "tests/fixtures/data/students.db");
/// assert_eq!(ds.shape(), (12, 6));
/// ```
///
/// Advanced: a query, and a server:
/// ```no_run
/// # use rusmlai::prelude::*;
/// let passed = read_sql(
///     "SELECT age, cgpa FROM students WHERE passed = 1",
///     "tests/fixtures/data/students.db",
/// );
/// let ds = read_sql("SELECT * FROM students", "postgresql://me:secret@localhost:5432/school");
/// let ds = read_sql("SELECT * FROM students", "mysql://me:secret@localhost:3306/school");
/// ```
///
/// Edge case: a SQLite file that doesn't exist is an error, not a new empty database:
/// ```
/// # use rusmlai::prelude::*;
/// assert!(try_read_sql("SELECT 1", "does/not/exist.db").is_err());
/// assert!(!std::path::Path::new("does/not/exist.db").exists());
/// ```
///
/// Python:
///
/// ```python
/// import sqlite3
/// import pandas as pd
/// con = sqlite3.connect("tests/fixtures/data/students.db")
/// ds = pd.read_sql("SELECT * FROM students", con)
/// assert ds.shape == (12, 6)
/// ```
#[track_caller]
pub fn read_sql(sql: &str, con: &str) -> Dataset {
    try_read_sql(sql, con).or_fatal()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quote_after_spaces_opens_nothing() {
        // pandas reads ` "x` as text, so the blank line after it is a blank line (2 rows).
        let mut kept: Vec<u8> = Vec::new();
        assert!(BlankLines::new(b',').feed(b"h,k\n \"x,1\n\n2,3\n", Some(&mut kept)));
        assert_eq!(kept, b"h,k\n\" \"\"x\",1\n2,3\n");
    }

    #[test]
    fn a_quote_inside_an_unquoted_field_is_quoted() {
        let clean = |text: &[u8]| {
            let (mut kept, mut scan): (Vec<u8>, BlankLines) = (Vec::new(), BlankLines::new(b','));
            scan.feed(text, Some(&mut kept));
            scan.close(&mut kept);
            String::from_utf8(kept).unwrap()
        };
        assert_eq!(clean(b"h,x\n5ft 10\",1\n"), "h,x\n\"5ft 10\"\"\",1\n");
        assert_eq!(
            clean(b"a\"b\"c\r\nd\"\r\n"),
            "\"a\"\"b\"\"c\"\r\n\"d\"\"\"\r\n"
        );
        assert_eq!(clean(b"h,x\n1,5\""), "h,x\n1,\"5\"\"\"");
        // Quoted fields stay as written; bytes after a closing quote join the field, as pandas
        // reads `"a"b"c` as `ab"c`.
        assert_eq!(
            clean(b"\"q,\"\"1\",3\n\"a\"b\"c,4\n"),
            "\"q,\"\"1\",3\n\"ab\"\"c\",4\n"
        );
    }

    #[test]
    fn excel_text_past_u64_and_text_that_fits_no_type_stay_as_written() {
        // pandas: Python ints for the first (text here), and the strings for the second.
        let text = |t: &str| Cell::Text(t.into());
        let big: Column = typed("x", &[text("123456789012345678901234"), text("5")], true);
        assert_eq!(
            (big.dtype(), big.str().unwrap().get(0)),
            (&DataType::String, Some("123456789012345678901234"))
        );
        let padded: Column = typed("x", &[text("0018446744073709551615"), text("-001")], true);
        assert_eq!(
            padded
                .str()
                .unwrap()
                .iter()
                .flatten()
                .collect::<Vec<&str>>(),
            ["0018446744073709551615", "-001"]
        );
    }

    fn dtype(cells: &[Cell]) -> String {
        typed("x", cells, true).dtype().to_string()
    }

    #[test]
    fn a_column_gets_the_narrowest_type_that_holds_every_cell() {
        use Cell::*;
        assert_eq!(dtype(&[Int(1), Float(2.0), Null]), "i64");
        assert_eq!(dtype(&[Int(1), Float(2.5)]), "f64");
        assert_eq!(dtype(&[Bool(true), Null]), "bool");
        assert_eq!(dtype(&[Int(1), Text("a".into())]), "str");
        assert_eq!(dtype(&[Bool(true), Int(1)]), "str");
        assert_eq!(dtype(&[Null, Null]), "str"); // like an empty CSV column
        assert_eq!(dtype(&[Float(1e300)]), "f64"); // too big for i64
        assert_eq!(dtype(&[Duration(1.5), Null]), "duration[μs]");
        // An Excel number is a float: whole beside keys past i64::MAX, it is a key too
        // (pandas 3.1.1: uint64), and a whole negative makes the column text (object).
        let keys: Column = typed("k", &[Float(1.0), UInt(u64::MAX), UInt(u64::MAX - 1)], true);
        assert_eq!(
            keys.u64()
                .unwrap()
                .into_no_null_iter()
                .collect::<Vec<u64>>(),
            [1, u64::MAX, u64::MAX - 1]
        );
        assert_eq!(dtype(&[Float(-1.0), UInt(u64::MAX)]), "str");
        // A database's REAL stays a float, and keeps the sign of -0.0 (pandas.read_sql).
        let real: Column = typed("x", &[Float(-0.0), Float(1.0)], false);
        assert_eq!(real.dtype().to_string(), "f64");
        assert!(real.f64().unwrap().get(0).unwrap().is_sign_negative());
    }

    #[test]
    fn an_unsigned_bigint_past_i64_stays_exact() {
        use Cell::*;
        let top: u64 = 1 << 63;
        let keys: Column = typed("k", &[UInt(top), UInt(top + 1), Int(5), Null], false);
        assert_eq!(keys.dtype(), &DataType::UInt64);
        assert_eq!(
            keys.u64().unwrap().iter().collect::<Vec<_>>(),
            [Some(top), Some(top + 1), Some(5), None]
        );
        assert_eq!(dtype(&[UInt(top), Int(-1)]), "str"); // pandas: object
        assert_eq!(dtype(&[UInt(top), Float(0.5)]), "f64"); // pandas: float64
        let ds = crate::dataset::Dataset::new(DataFrame::new(4, vec![keys]).unwrap(), "");
        assert!(ds.try_fill_stats().is_ok());
    }

    #[test]
    fn text_cells_of_big_whole_numbers_stay_exact_and_the_word_nan_stays_text() {
        use Cell::*;
        let top: u64 = 1 << 63;
        let ids: Vec<Cell> = [top, top + 1, 1]
            .iter()
            .map(|v| Text(v.to_string()))
            .collect();
        let read: Column = typed("k", &numbers_of_text(&ids).unwrap(), true);
        assert_eq!(
            read.u64().unwrap().iter().collect::<Vec<_>>(),
            [Some(top), Some(top + 1), Some(1)]
        ); // pandas: uint64
        assert!(numbers_of_text(&[Text("NAN".into()), Text("1.0".into())]).is_none()); // pandas: str
        assert!(numbers_of_text(&[Text("-nan".into()), Int(1)]).is_none());
        assert!(numbers_of_text(&[Text("1.5".into()), Int(1)]).is_some());
    }

    #[test]
    fn repeated_names_are_numbered_like_pandas() {
        let names: Vec<String> = ["a", "a", "a"].map(String::from).to_vec();
        let frame: DataFrame = frame((names, vec![vec![Cell::Int(1); 3]]), true).unwrap();
        let columns: Vec<&str> = frame.columns().iter().map(|c| c.name().as_str()).collect();
        assert_eq!(columns, ["a", "a.1", "a.2"]);
        // pandas 3 never gives a repeat a name another column has: a, a, a.1 is a, a.2, a.1.
        let names = |n: &[&str]| unique_names(n.iter().map(|s| s.to_string()).collect());
        assert_eq!(names(&["a", "a", "a.1"]), ["a", "a.2", "a.1"]);
        assert_eq!(
            names(&["a", "a", "a.1", "a.1"]),
            ["a", "a.2", "a.1", "a.1.1"]
        );
    }

    #[test]
    fn a_password_never_reaches_a_message() {
        assert_eq!(
            redacted("postgresql://me:secret@db:5432/x"),
            "postgresql://…@db:5432/x"
        );
        assert_eq!(redacted("data/school.db"), "data/school.db");
    }
}
