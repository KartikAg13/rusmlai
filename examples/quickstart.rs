//! The whole loop on a table of 12 students: load it, look at it, chart it, preprocess it,
//! train a model and score it. From a clone of the repository:
//!
//! ```sh
//! cargo run --example quickstart
//! ```

use rusmlai::prelude::*;

fn main() {
    // 12 students: id, name, age, cgpa, batch, passed. Some cells are empty.
    let ds: Dataset = read_csv("tests/fixtures/data/students.csv");
    ds.head(5);
    ds.describe();

    // In a program, a chart saves itself as a PNG and prints where.
    ds.countplot("batch", "passed")
        .title("Who passed, by batch");

    let (train, test) = train_test_split(&ds, 0.25, 42, "passed");
    let numbers = steps![SimpleImputer::new(), StandardScaler::new()];
    let prep = ColumnTransformer::new()
        .add("num", &["age", "cgpa"], numbers)
        .add("cat", &["batch"], steps![OneHotEncoder::new()]);
    let mut model = Pipeline::new(prep, LogisticRegression::new());
    model.fit(&train, "passed");
    println!("test accuracy: {:.2}", model.score(&test, "passed"));
}
