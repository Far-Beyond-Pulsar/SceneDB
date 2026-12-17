//! Fuzzes `ReplicationRegistry::from_handshake` — parsed once per
//! connection, but still untrusted-peer-controlled input.
#![no_main]

use libfuzzer_sys::fuzz_target;
use pulsar_scenedb::ReplicationRegistry;

fuzz_target!(|data: &[u8]| {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        scenedb_impl::install_static();
        profiling::boundary::install(profiling_impl::profiling_impl_api());
    });
    let _ = ReplicationRegistry::from_handshake(data);
});
