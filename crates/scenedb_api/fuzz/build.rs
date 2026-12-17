// profiling_impl's bundled SQLite is not resolved when the profiler is linked into a fuzz binary on
// Linux (the C objects of its bundled build never reach the link), so link the system library.
fn main() {
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-lib=sqlite3");
    }
}
