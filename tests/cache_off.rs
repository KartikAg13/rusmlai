//! `set_cache(false)` after a read: in a binary of its own, as the setting is the process's.

mod common;

use std::path::PathBuf;

use common::{cache_file, lines, scratch_csv};
use rusmlai::prelude::*;

#[test]
fn a_dataset_read_with_the_cache_on_writes_no_chart_once_it_is_off() {
    let csv: PathBuf = scratch_csv("cache_off_after_read");
    let plots: PathBuf = cache_file(&csv, ".plots.jsonl");
    let ds: Dataset = read_csv(&csv);
    assert_eq!(lines(&plots), 1);
    set_cache(false);
    ds.hist("cgpa", "", 10).svg();
    assert_eq!(lines(&plots), 1);
}
