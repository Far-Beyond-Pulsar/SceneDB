#[allow(unused_imports)]
pub use pulsar_scenedb::time::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::time::Duration;



pub(crate) trait GameTimeTimeImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_delta_secs(&self) -> f32;
    #[allow(dead_code, clippy::all)]
    fn imp_delta_secs_f64(&self) -> f64;
    #[allow(dead_code, clippy::all)]
    fn imp_elapsed_secs(&self) -> f32;
}

impl GameTimeTimeImpl for GameTime {
    #[inline]
     fn imp_delta_secs(&self) -> f32 {
        self.delta.as_secs_f32()
    }

    #[inline]
     fn imp_delta_secs_f64(&self) -> f64 {
        self.delta.as_secs_f64()
    }

    #[inline]
     fn imp_elapsed_secs(&self) -> f32 {
        self.elapsed.as_secs_f32()
    }

}

pub(crate) const API_TIME_GAMETIME: pulsar_scenedb::time::GameTimeTimeFns = pulsar_scenedb::time::GameTimeTimeFns {
    delta_secs: <GameTime as GameTimeTimeImpl>::imp_delta_secs,
    delta_secs_f64: <GameTime as GameTimeTimeImpl>::imp_delta_secs_f64,
    elapsed_secs: <GameTime as GameTimeTimeImpl>::imp_elapsed_secs,
};

