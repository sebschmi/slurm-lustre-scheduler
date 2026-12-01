//! Helper of `bench/statistical_acceptance.py` (not part of the product):
//! fits sls-predict on a training CSV (the `import-history` format),
//! optionally takes calibration runs, and prints mu and sd (log seconds, log
//! bytes) for every row of a test CSV.
//!
//! `eval_predict <train.csv> <calib.csv|-> <test.csv> [--refit]`
//! - without `--refit`, the calibration runs are observed by the fitted
//!   model (calibration without a refit);
//! - with `--refit`, they are added to the history and the model is refit.

use std::fs::File;
use std::io::{BufWriter, Write};

use sls_predict::{FitOptions, PredictSettings, Predictor};
use sls_schema::RunId;

fn read(path: &str, run: u64) -> Vec<sls_schema::history::HistoryRecord> {
    if path == "-" {
        return Vec::new();
    }
    let run = RunId::from_parts(1_800_000_000 + run, run);
    sls_predict::import::records_from_csv(File::open(path).expect(path), &run, 0.0)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let refit = args.iter().any(|a| a == "--refit");
    let train = read(&args[1], 1);
    let calib = read(&args[2], 2);
    let test = read(&args[3], 3);
    let mut p = Predictor::new(PredictSettings::default());
    p.add_history(&train);
    if refit {
        p.add_history(&calib);
        p.fit_all(FitOptions::default());
    } else {
        p.fit_all(FitOptions::default());
        p.observe(&calib);
    }
    let out = std::io::stdout();
    let mut out = BufWriter::new(out.lock());
    writeln!(out, "mu_t,sd_t,mu_m,sd_m").unwrap();
    for r in &test {
        let m = p
            .model(&r.rule)
            .expect("every test rule is in the training data");
        let x = m.predict(r);
        writeln!(out, "{},{},{},{}", x.time.mu, x.time.sd, x.mem.mu, x.mem.sd).unwrap();
    }
}
