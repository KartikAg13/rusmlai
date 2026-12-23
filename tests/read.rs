//! Every reader gives the table of `students.csv`: TSV, Parquet, Excel and SQLite here, and
//! PostgreSQL / MySQL when `RUSMLAI_TEST_POSTGRES` / `RUSMLAI_TEST_MYSQL` hold the URL of a
//! server whose `students` table holds that CSV (`cargo test --test read -- --ignored`).

use rusmlai::prelude::*;

const DATA: &str = "tests/fixtures/data";

/// Every cell of `ds` is the CSV's, column by column in the CSV's type, and so is every
/// column's type except those in `other_types` (a backend that stores them another way).
fn same_as_the_csv(ds: &Dataset, source: &str, other_types: &[&str]) {
    let csv: Dataset = read_csv(format!("{DATA}/students.csv"));
    assert_eq!(ds.columns(), csv.columns(), "{source}");
    for column in csv.columns() {
        let theirs = csv
            .dataframe()
            .column(&column)
            .unwrap()
            .as_materialized_series();
        let ours = ds
            .dataframe()
            .column(&column)
            .unwrap()
            .as_materialized_series();
        if !other_types.contains(&column.as_str()) {
            assert_eq!(
                ours.dtype(),
                theirs.dtype(),
                "{source}: the type of {column}"
            );
        }
        let ours = ours.cast(theirs.dtype()).unwrap();
        assert!(
            ours.equals_missing(theirs),
            "{source}: {column}\n{ours}\n{theirs}"
        );
    }
}

#[test]
fn every_file_format_reads_the_same_table() {
    same_as_the_csv(&read_csv(format!("{DATA}/students.tsv")), "tsv", &[]);
    same_as_the_csv(
        &read_parquet(format!("{DATA}/students.parquet")),
        "parquet",
        &[],
    );
    same_as_the_csv(
        &read_excel(format!("{DATA}/students.xlsx"), ""),
        "xlsx",
        &[],
    );
    same_as_the_csv(&read_excel(format!("{DATA}/students.xls"), ""), "xls", &[]);
    let db: String = format!("{DATA}/students.db");
    // SQLite and MySQL have no boolean type: `passed` comes back as 0 / 1, as in pandas.
    same_as_the_csv(
        &read_sql("SELECT * FROM students", &db),
        "sqlite",
        &["passed"],
    );
}

#[test]
fn a_server_password_never_reaches_an_error_message() {
    for url in [
        "postgresql://me:hunter2@127.0.0.1:1/school",
        "mysql://me:hunter2@127.0.0.1:1/school",
    ] {
        let err: String = try_read_sql("SELECT 1", url).unwrap_err().to_string();
        assert!(
            err.contains("127.0.0.1:1") && !err.contains("hunter2"),
            "{err}"
        );
    }
}

/// The URL in `var`, or `None` with a note that the test was skipped.
fn server(var: &str) -> Option<String> {
    let url: Option<String> = std::env::var(var).ok();
    if url.is_none() {
        eprintln!("skipped: set {var} to a server URL");
    }
    url
}

const COLUMNS: &str = "SELECT id, name, age, cgpa, batch, passed FROM students ORDER BY id";

#[test]
#[ignore = "needs a PostgreSQL server in RUSMLAI_TEST_POSTGRES"]
fn postgres_reads_the_same_table() {
    let Some(url) = server("RUSMLAI_TEST_POSTGRES") else {
        return;
    };
    same_as_the_csv(&read_sql(COLUMNS, &url), "postgres", &[]);
    // `numeric` has no f64 reading of its own: the message says how to cast it.
    let err: String = try_read_sql("SELECT fee FROM students", &url)
        .unwrap_err()
        .to_string();
    assert!(err.contains("fee::float8"), "{err}");
}

#[test]
#[ignore = "needs a MySQL server in RUSMLAI_TEST_MYSQL"]
fn mysql_reads_the_same_table() {
    let Some(url) = server("RUSMLAI_TEST_MYSQL") else {
        return;
    };
    same_as_the_csv(&read_sql(COLUMNS, &url), "mysql", &["passed"]);
}

/// A file of `text` under `target/tmp/read`, named `name`, with the cache off for its reads.
fn file(name: &str, text: &str) -> std::path::PathBuf {
    set_cache(false);
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp/read");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path
}

#[test]
fn csv_headers_are_named_as_pandas_names_them() {
    // pd.read_csv: "a,a,a.1" is a, a.2, a.1; a blank header is "Unnamed: 0".
    let ds: Dataset = read_csv(file("repeated.csv", "a,a,a.1\n10,20,30\n"));
    assert_eq!(ds.columns(), ["a", "a.2", "a.1"]);
    assert_eq!(ds.to_list("a.1"), [30.0]);
    assert_eq!(ds.to_list("a.2"), [20.0]);
    let blank: Dataset = read_csv(file("blank.csv", ",v\n23,4\n"));
    assert_eq!(blank.columns(), ["Unnamed: 0", "v"]);
    assert_eq!(blank.to_list("Unnamed: 0"), [23.0]);
    // A header that only looks like Polars' renaming keeps its name.
    let spelled: Dataset = read_csv(file("spelled.csv", "a,a_duplicated_0\n10,20\n"));
    assert_eq!(spelled.columns(), ["a", "a_duplicated_0"]);
    assert_eq!(spelled.to_list("a_duplicated_0"), [20.0]);
}

#[test]
fn blank_lines_are_no_rows_as_in_pandas() {
    // pd.read_csv skips a line that is empty or only spaces and tabs (skip_blank_lines), above
    // the header too. Polars read each as a row of nulls, and "   " turned x into text.
    let cases: [(&str, &str); 7] = [
        ("middle.csv", "x,y\n1,a\n\n2,b\n"),
        ("trailing.csv", "x,y\n1,a\n2,b\n\n\n"),
        ("spaces.csv", "x,y\n1,a\n   \n2,b\n"),
        ("tabs.csv", "x,y\n1,a\n \t \n2,b"),
        ("crlf.csv", "x,y\r\n1,a\r\n\r\n2,b\r\n"),
        ("above.csv", "\n  \nx,y\n1,a\n2,b\n"),
        ("last.csv", "x,y\n1,a\n2,b\n  "),
    ];
    for (name, text) in cases {
        let ds: Dataset = read_csv(file(name, text));
        assert_eq!(ds.columns(), ["x", "y"], "{name}");
        assert_eq!(ds.dtypes(), ["i64", "str"], "{name}");
        assert_eq!(ds.to_list("x"), [1.0, 2.0], "{name}");
    }
    assert_eq!(
        read_csv(file("one.csv", "x\n1\n\n2\n")).to_list("x"),
        [1.0, 2.0]
    );
    // Rows all the same: a line of empty fields, a blank line inside quotes, and in a TSV a
    // line of one tab (a row of NaN there, as in pandas).
    assert_eq!(
        read_csv(file("commas.csv", "x,y\n1,a\n,\n2,b\n")).height(),
        3
    );
    let quoted: Dataset = read_csv(file("quoted.csv", "x,y\n1,\"a\n\nb\"\n\n2,c\n"));
    assert_eq!(quoted.to_list("x"), [1.0, 2.0]);
    assert_eq!(
        quoted
            .dataframe()
            .column("y")
            .unwrap()
            .str()
            .unwrap()
            .get(0),
        Some("a\n\nb")
    );
    let tsv: Dataset = read_csv(file("tab.tsv", "x\ty\n1\t2\n\t\n \n3\t4\n"));
    assert_eq!(tsv.height(), 3);
    assert!(tsv.to_list("x")[1].is_nan());
}

#[test]
fn text_past_the_first_hundred_rows_reads_as_text() {
    // pandas reads the column as text; Polars' guess from 100 rows failed the read.
    let text: String = format!("v\n{}end\n", "1\n".repeat(150));
    let ds: Dataset = read_csv(file("late.csv", &text));
    assert_eq!(ds.shape(), (151, 1));
    assert_eq!(ds.dtypes(), ["str"]);
}

#[test]
fn an_excel_sheet_reads_from_a1_and_keeps_durations() {
    // pd.read_excel(.., "offset"): (3, 2), Unnamed: 0 and Unnamed: 1, [nan, x, 9] in the second.
    let offset: Dataset = read_excel(format!("{DATA}/layout.xlsx"), "offset");
    assert_eq!(offset.shape(), (3, 2));
    assert_eq!(offset.columns(), ["Unnamed: 0", "Unnamed: 1"]);
    let second: Vec<Option<String>> = (offset
        .dataframe()
        .column("Unnamed: 1")
        .unwrap()
        .str()
        .unwrap())
    .iter()
    .map(|v| v.map(str::to_string))
    .collect();
    assert_eq!(second, [None, Some("x".into()), Some("9".into())]);
    // 36 and 12 hours: pandas' timedelta64[us], not 1.5 and 0.5 days as numbers.
    let durations: Dataset = read_excel(format!("{DATA}/layout.xlsx"), "durations");
    assert_eq!(durations.dtypes(), ["duration[μs]"]);
    let micros: Vec<f64> = durations
        .dataframe()
        .column("t")
        .unwrap()
        .to_physical_repr()
        .cast(&rusmlai::polars::prelude::DataType::Float64)
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    assert_eq!(micros, [36.0 * 3600e6, 12.0 * 3600e6]);
    // A duration column also prints, summarizes and writes (Polars casts none to text).
    durations.try_info().unwrap();
    durations.try_describe().unwrap();
    let mut copy: Dataset = read_excel(format!("{DATA}/layout.xlsx"), "durations");
    copy.to_csv(file("durations.csv", ""));
}

#[test]
fn sqlite_keeps_real_floats_and_reads_mixed_columns_as_text() {
    // An empty file is an empty SQLite database, enough for a query of literals.
    let db = file("empty.db", "");
    let db: &str = db.to_str().unwrap();
    // pd.read_sql: float64 [-0.0, 1.0].
    let real: Dataset = read_sql("SELECT -0.0 AS x UNION ALL SELECT 1.0", db);
    assert_eq!(real.dtypes(), ["f64"]);
    assert!(real.to_list("x")[0].is_sign_negative());
    // pd.read_sql: an object column [7, '7', 'N/A']. Here text, and the other columns stay
    // (a CSV imported into a typed table leaves such cells in an INTEGER column).
    let mixed: Dataset = read_sql(
        "SELECT 7 AS x, 1 AS y UNION ALL SELECT '7', 2 UNION ALL SELECT 'N/A', 3",
        db,
    );
    assert_eq!(mixed.dtypes(), ["str", "i64"]);
    let x: Vec<Option<String>> = (mixed.dataframe().column("x").unwrap().str().unwrap())
        .iter()
        .map(|v| v.map(str::to_string))
        .collect();
    assert_eq!(x, [Some("7".into()), Some("7".into()), Some("N/A".into())]);
    assert_eq!(mixed.to_list("y"), [1.0, 2.0, 3.0]);
}

#[test]
fn a_quote_inside_an_unquoted_field_is_text_as_in_pandas() {
    // pd.read_csv reads `5ft 10"` as written; Polars failed the whole read ("CSV malformed").
    let text = |ds: &Dataset, column: &str| -> Vec<String> {
        let values = ds.dataframe().column(column).unwrap().str().unwrap();
        values
            .iter()
            .map(|v| v.unwrap_or_default().to_string())
            .collect()
    };
    let ds: Dataset = read_csv(file("height.csv", "h,x\n5ft 10\",1\na\"b\"c,2\n \"x,3\n"));
    assert_eq!(ds.dtypes(), ["str", "i64"]);
    assert_eq!(text(&ds, "h"), ["5ft 10\"", "a\"b\"c", " \"x"]);
    assert_eq!(ds.to_list("x"), [1.0, 2.0, 3.0]);
    // A quoted field keeps its comma, a line end of \r\n stays out of the value, the header and
    // a last line without a newline are cleaned too.
    let mixed: Dataset = read_csv(file("mixed.csv", "a\"b,x\r\n\"q,1\",3\r\nab\"c,4\""));
    assert_eq!(mixed.columns(), ["a\"b", "x"]);
    assert_eq!(text(&mixed, "a\"b"), ["q,1", "ab\"c"]);
    assert_eq!(text(&mixed, "x"), ["3", "4\""]);
    let tsv: Dataset = read_csv(file("height.tsv", "h\tx\n5ft 10\"\t1\n"));
    assert_eq!(text(&tsv, "h"), ["5ft 10\""]);
}

#[test]
fn a_column_of_missing_values_only_reads_as_float64() {
    // pandas: float64 for empty, "NA" and "" fields alike; Polars read text.
    let ds: Dataset = read_csv(file("empty_column.csv", "a,b,c\n1,,NA\n2,,\"\"\n"));
    assert_eq!(ds.dtypes(), ["i64", "f64", "f64"]);
    assert!(ds.to_list("b").iter().all(|v| v.is_nan()));
    // The header alone has no rows: text, as pandas' object.
    assert_eq!(read_csv(file("header_only.csv", "a\n")).dtypes(), ["str"]);
}
