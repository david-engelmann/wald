#![forbid(unsafe_code)]
//! CLI for sequential eval regression checks from JSONL pass/fail histories.

use std::fs::File;
use std::io::{self, BufReader};
use std::process::ExitCode;

use wald::cli::{evaluate_history, parse_jsonl_observations, CliConfig, CliTest};

fn print_help() {
    eprintln!(
        "wald: sequential pass/fail monitor for AI evals (JSONL -> JSON verdict)\n\n\
         USAGE:\n  wald [OPTIONS] [FILE|-]\n\n\
         OPTIONS:\n  \
           --null-rate <p0>      Tolerable boundary failure rate in (0,1) [default: 0.15]\n  \
           --alt-rate <p1>       Alternative unacceptable rate in (p0,1) [default: 0.30]\n  \
           --alpha <alpha>       False-alarm limit under null [default: 0.05]\n  \
           --beta <beta>         Type-II error bound for early healthy stop [default: 0.05]\n  \
           --test <mode>         eprocess | eprocess-reject-only | sprt | group-seq [default: eprocess]\n  \
           --field <name>        JSON object key to read\n  \
           --higher-is-failure   Treat 1.0/true as failure (use with --field)\n  \
           --higher-is-pass      Treat 1.0/true as pass (invert value to 1-x)\n  \
           --max-n <N>           Horizon for 10-look group-seq spacing [default: 200]\n  \
           -h, --help            Print help\n\n\
         EXIT CODES:\n  \
           0  healthy\n  \
           2  regressed\n  \
           3  undecided\n  \
           1  invalid usage or input"
    );
}

fn run() -> Result<i32, String> {
    let mut cfg = CliConfig::default();
    let mut field: Option<String> = None;
    let mut higher_is_failure: Option<bool> = None;
    let mut input_path: Option<String> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(0);
            }
            "--null-rate" | "--p0" => {
                let val = args
                    .next()
                    .ok_or_else(|| format!("missing value for {arg}"))?;
                cfg.null_rate = val
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --null-rate: {val}"))?;
            }
            "--alt-rate" | "--p1" => {
                let val = args
                    .next()
                    .ok_or_else(|| format!("missing value for {arg}"))?;
                cfg.alt_rate = val
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --alt-rate: {val}"))?;
            }
            "--alpha" => {
                let val = args.next().ok_or("missing value for --alpha")?;
                cfg.alpha = val
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --alpha: {val}"))?;
            }
            "--beta" => {
                let val = args.next().ok_or("missing value for --beta")?;
                cfg.beta = val
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --beta: {val}"))?;
            }
            "--max-n" => {
                let val = args.next().ok_or("missing value for --max-n")?;
                cfg.max_n = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-n: {val}"))?;
            }
            "--field" => {
                field = Some(args.next().ok_or("missing value for --field")?);
            }
            "--higher-is-failure" => higher_is_failure = Some(true),
            "--higher-is-pass" => higher_is_failure = Some(false),
            "--test" => {
                let val = args.next().ok_or("missing value for --test")?;
                cfg.test = match val.as_str() {
                    "eprocess" => CliTest::Eprocess,
                    "eprocess-reject-only" => CliTest::EprocessRejectOnly,
                    "sprt" => CliTest::Sprt,
                    "group-seq" => CliTest::GroupSeq,
                    other => {
                        return Err(format!(
                            "unknown --test '{other}' (expected eprocess, eprocess-reject-only, sprt, group-seq)"
                        ))
                    }
                };
            }
            "-" => {
                if input_path.is_some() {
                    return Err("unexpected extra positional argument '-'".to_string());
                }
                input_path = Some("-".to_string());
            }
            s if s.starts_with("--") => {
                return Err(format!("unknown flag '{s}'"));
            }
            s => {
                if input_path.is_some() {
                    return Err(format!("unexpected positional argument '{s}'"));
                }
                input_path = Some(s.to_string());
            }
        }
    }

    let obs = match input_path.as_deref() {
        None | Some("-") => {
            let stdin = io::stdin();
            parse_jsonl_observations(stdin.lock(), field.as_deref(), higher_is_failure)?
        }
        Some(path) => {
            let file = File::open(path).map_err(|e| format!("failed to open '{path}': {e}"))?;
            parse_jsonl_observations(BufReader::new(file), field.as_deref(), higher_is_failure)?
        }
    };

    let report = evaluate_history(&obs, &cfg).map_err(|e| e.to_string())?;
    let json = serde_json::to_string(&report).map_err(|e| e.to_string())?;
    println!("{json}");
    Ok(report.verdict.exit_code())
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code as u8),
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(1)
        }
    }
}
