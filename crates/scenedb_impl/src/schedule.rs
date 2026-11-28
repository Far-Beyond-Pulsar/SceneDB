#[allow(unused_imports)]
pub use pulsar_scenedb::schedule::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::time::GameTime;

use crate::world::World;





pub(crate) trait ScheduleScheduleImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_run(&mut self, world: &mut World, time: GameTime);
}

impl ScheduleScheduleImpl for Schedule {
     fn imp_new() -> Self {
        Self::default()
    }

    /// Execute all registered systems in order.
    ///
    /// Each system receives `&mut world` and `time`.  Profiling scopes are
    /// emitted for the overall run and for each named system.
     fn imp_run(&mut self, world: &mut World, time: GameTime) {
        profiling::profile_scope!("Schedule::run");
        for (name, system) in &mut self.systems {
            profiling::profile_scope!(format!("Schedule::System::{}", name));
            system(world, time);
        }
    }

}

pub(crate) const API_SCHEDULE_SCHEDULE: pulsar_scenedb::schedule::ScheduleScheduleFns = pulsar_scenedb::schedule::ScheduleScheduleFns {
    new: <Schedule as ScheduleScheduleImpl>::imp_new,
    run: <Schedule as ScheduleScheduleImpl>::imp_run,
};

