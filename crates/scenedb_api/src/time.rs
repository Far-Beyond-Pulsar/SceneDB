#![allow(unused_imports)]
use std::time::Duration;

#[derive(Clone, Copy, Debug)]
pub struct GameTime {
    pub elapsed: Duration,
    pub delta: Duration,
    pub tick: u64,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct GameTimeTimeFns via (crate::boundary::api().time_gametime);
    impl GameTime {
        pub fn delta_secs(&self) -> f32;
        pub fn delta_secs_f64(&self) -> f64;
        pub fn elapsed_secs(&self) -> f32;
    }
}
