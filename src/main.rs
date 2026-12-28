//! `etctool-rs` binary entry point.

#![forbid(unsafe_code)]

use std::process::ExitCode;

fn main() -> ExitCode {
    etc2_rs::cli::run_from_args(std::env::args_os())
}
