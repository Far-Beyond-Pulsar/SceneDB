//! For tests that need a GPU. On a machine or container with no driver there is
//! no adapter, and such a test is skipped: it says so and returns.
//!
//! Set `PULSAR_REQUIRE_GPU=1` where a GPU is expected, so that a broken driver
//! fails the tests and does not pass as skips.
//!
//! ```ignore
//! let Some(adapter) = gpu_test::adapter_or_skip(found) else {
//!     return;
//! };
//! ```

use std::fmt::Display;
use std::io::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// The environment variable that turns a missing adapter into a failure.
pub const REQUIRE_GPU: &str = "PULSAR_REQUIRE_GPU";

/// The adapter that was asked for, or `None` when there is none: the calling
/// test returns. Only the adapter is optional; a device that an adapter
/// refuses is a failure.
///
/// # Panics
///
/// Where [`REQUIRE_GPU`] is set and there is no adapter.
#[must_use]
pub fn adapter_or_skip<A, E: Display>(found: Result<A, E>) -> Option<A> {
    let required = std::env::var_os(REQUIRE_GPU).is_some_and(|v| !v.is_empty() && v != "0");
    found.map_err(|error| skip(&error, required)).ok()
}

fn skip(error: &dyn Display, required: bool) {
    assert!(
        !required,
        "{REQUIRE_GPU} is set and there is no GPU adapter: {error}"
    );
    let thread = std::thread::current();
    let test = thread.name().unwrap_or("a test");
    // Written past the harness, which shows a passing test's `eprintln!` to nobody.
    let _ = writeln!(
        std::io::stderr(),
        "SKIPPED {test}: no GPU adapter ({error})"
    );
}

/// Run `work`, which must panic with a message that contains `expected`.
///
/// For a test that may be skipped: `#[should_panic]` fails a test that returns.
pub fn assert_panics<R>(expected: &str, work: impl FnOnce() -> R) {
    let Err(panic) = catch_unwind(AssertUnwindSafe(work)) else {
        panic!("expected a panic with \"{expected}\"");
    };
    let message = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap_or_default();
    assert!(
        message.contains(expected),
        "expected a panic with \"{expected}\", got \"{message}\""
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_adapter_is_a_skip() {
        skip(&"none", false);
    }

    #[test]
    fn a_missing_adapter_fails_where_one_is_required() {
        assert_panics(REQUIRE_GPU, || skip(&"none", true));
    }
}
