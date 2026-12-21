//! Temporary: many models on one CSV, to look at the journal page with many runs.
use rusmlai::{prelude::*, steps};

const NUM: [&str; 4] = ["age", "study_hours", "class_attendance", "sleep_hours"];
const CAT: [&str; 7] = ["gender", "course", "internet_access", "sleep_quality", "study_method", "facility_rating", "exam_difficulty"];

fn prep(num: &[&str], cat: &[&str]) -> ColumnTransformer {
    ColumnTransformer::new()
        .add("num", num, steps![StandardScaler::new()])
        .add("cat", cat, steps![OneHotEncoder::new()])
}

fn regress<M: Regressor + Clone>(model: M, train: &Dataset, test: &Dataset) {
    let mut pipe = Pipeline::new(prep(&NUM, &CAT), model);
    pipe.fit(train, "exam_score");
    pipe.score(train, "exam_score");
    pipe.score(test, "exam_score");
}

fn main() {
    let dir = std::path::Path::new("target/tmp/journal-mockup");
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let mut sample = read_csv("tests/fixtures/s6e1/train.csv").sample(4000, 42).drop(&["id"]);
    sample.to_csv(dir.join("s6e1-sample.csv"));
    let ds = read_csv(dir.join("s6e1-sample.csv"));
    let (train, test) = train_test_split(&ds, 0.2, 42, "");

    regress(DummyRegressor::new(), &train, &test);
    regress(LinearRegression::new(), &train, &test);
    for alpha in [0.1, 1.0, 10.0] {
        regress(Ridge::new().alpha(alpha), &train, &test);
    }
    regress(Lasso::new().alpha(0.1), &train, &test);
    regress(ElasticNet::new().alpha(0.1), &train, &test);
    regress(DecisionTreeRegressor::new().max_depth(6), &train, &test);
    regress(RandomForestRegressor::new().n_estimators(50).max_depth(10), &train, &test);
    regress(ExtraTreesRegressor::new().n_estimators(50).max_depth(10), &train, &test);
    regress(HistGradientBoostingRegressor::new(), &train, &test);
    regress(XGBRegressor::new().n_estimators(150), &train, &test);
    regress(LGBMRegressor::new().n_estimators(150), &train, &test);
    regress(CatBoostRegressor::new().iterations(200), &train, &test);
    // Fit only, never scored.
    Pipeline::new(prep(&NUM, &CAT), Ridge::new().alpha(100.0)).fit(&train, "exam_score");

    // A classifier on another target of the same CSV.
    let cats: Vec<&str> = CAT.iter().copied().filter(|c| *c != "sleep_quality").collect();
    let mut nums: Vec<&str> = NUM.to_vec();
    nums.push("exam_score");
    let mut clf = Pipeline::new(prep(&nums, &cats), LogisticRegression::new());
    clf.fit(&train, "sleep_quality");
    clf.score(&train, "sleep_quality");
    clf.score(&test, "sleep_quality");

    println!("journal: {}", ds.try_journal().unwrap().display());
}
