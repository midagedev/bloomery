//! Running one test of this test binary in a process of its own, for a test
//! of what a process does at its end or to its own standard handles.

use std::process::{Child, Command, Output, Stdio};

/// The argument that makes a test the body of the fresh process: a filter no
/// test is named, so it selects nothing by itself.
const FRESH: &str = "a-fresh-process-of-the-os-tests";

/// The case this process was started for, when it is a fresh process
/// ([`run`]); `None` in the test run itself.
pub(crate) fn case() -> Option<String> {
    std::env::args().skip_while(|a| a != FRESH).nth(1)
}

/// Runs the test `name` (its libtest name from the crate root) in a fresh
/// process of this test binary, told it is the `case`, with its output
/// captured.
pub(crate) fn run(name: &str, case: &str) -> Output {
    let mut command = Command::new(std::env::current_exe().expect("the test binary"));
    command
        .args(["--exact", name, FRESH, case, "--nocapture"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    crate::spawn(&mut command)
        .and_then(Child::wait_with_output)
        .expect("the fresh process")
}
