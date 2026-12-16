//! Which CPUs a thread may run on, by what it does.
//!
//! `AE_PLACE` chooses the policy, for comparing them:
//!
//! - `class` (the default): work a frame or a tick waits for stays on the
//!   fast cores, the rest on the efficient ones. The scheduler picks the CPU
//!   within the class. On a machine whose cores are all alike this places
//!   nothing.
//! - `cores`: also one physical core for each thread of the sim's pool, and
//!   the render thread on the fast cores left ([`configure`]); without
//!   efficient cores nav's jobs go there too.
//! - `off`: every thread anywhere.
//!
//! `AE_PLACE=class,jobs=fast` moves nav's jobs to the fast cores.

use crate::topology::{Class, Topology, topology};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// What a thread does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Runs the sim's ticks, or waits for the pool to.
    Sim,
    /// Thread `index` of a pool of `size` that runs the sim's parallel work.
    SimPool { index: usize, size: usize },
    /// Builds or records frames.
    Render,
    /// Nav's flow fields and repairs: they have ticks to finish in, but a
    /// tick waits for one that is late.
    Jobs,
    /// Nothing waits for it.
    Background,
    /// Uses the whole machine for a while (loading).
    Anywhere,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Policy {
    Off,
    Class,
    Cores,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Config {
    policy: Policy,
    jobs: Class,
}

impl Config {
    fn parse(text: &str) -> Result<Self, String> {
        let mut config = Self {
            policy: Policy::Class,
            jobs: Class::Efficient,
        };
        for word in text.split(',').map(str::trim).filter(|w| !w.is_empty()) {
            match word {
                "off" => config.policy = Policy::Off,
                "class" => config.policy = Policy::Class,
                "cores" => config.policy = Policy::Cores,
                "jobs=fast" => config.jobs = Class::Fast,
                "jobs=efficient" => config.jobs = Class::Efficient,
                _ => return Err(format!("AE_PLACE: unknown `{word}`")),
            }
        }
        Ok(config)
    }
}

/// The sim pool's threads under `cores` (0: not configured).
static SIM_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Say how many threads the process's sim pool has, before it or the render
/// thread starts. `AE_PLACE=cores` needs it, and gives single cores to the
/// threads of a pool of that size only. For a process that runs one sim: two
/// would share the cores.
pub fn configure(sim_threads: usize) {
    SIM_THREADS.store(sim_threads, Ordering::Relaxed);
}

/// The CPUs `role` may use; `None` leaves the thread as it is.
fn cpus(t: &Topology, config: Config, sim_threads: usize, role: Role) -> Option<Vec<usize>> {
    if config.policy == Policy::Off {
        return None;
    }
    let of = |class: Class| match t.of(class) {
        ids if ids.is_empty() => t.all(),
        ids => ids,
    };
    let fast = t.cores(Class::Fast);
    // A core is left for the render thread, or no thread gets one alone.
    let single = config.policy == Policy::Cores && sim_threads > 0 && sim_threads < fast.len();
    Some(match role {
        Role::SimPool { index, size } if single && size == sim_threads => fast[index].clone(),
        Role::Render if single => fast[sim_threads..].concat(),
        Role::Jobs if single && !t.is_hybrid() => fast[sim_threads..].concat(),
        Role::Sim | Role::SimPool { .. } | Role::Render => of(Class::Fast),
        Role::Jobs => of(config.jobs),
        Role::Background => of(Class::Efficient),
        Role::Anywhere => t.all(),
    })
}

/// Keep the calling thread on the CPUs for `role`. Threads it starts later
/// inherit them, so a thread that starts others for another purpose calls
/// this for each. A CPU the system refuses leaves the thread as it was:
/// placement is never needed for a right result.
pub fn place(role: Role) {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    let config = *CONFIG.get_or_init(|| {
        let text = std::env::var("AE_PLACE").unwrap_or_default();
        Config::parse(&text).unwrap_or_else(|e| panic!("{e}"))
    });
    if let Some(cpus) = cpus(topology(), config, SIM_THREADS.load(Ordering::Relaxed), role) {
        set(&cpus);
    }
}

/// The CPUs the process may use: its main thread's, which is never placed.
#[cfg(target_os = "linux")]
pub(crate) fn allowed() -> Vec<usize> {
    // SAFETY: the set is plain data of the size given.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        let size = std::mem::size_of::<libc::cpu_set_t>();
        if libc::sched_getaffinity(libc::getpid(), size, &mut set) != 0 {
            return (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect();
        }
        (0..libc::CPU_SETSIZE as usize)
            .filter(|&c| libc::CPU_ISSET(c, &set))
            .collect()
    }
}

#[cfg(target_os = "linux")]
fn set(cpus: &[usize]) {
    // SAFETY: the set is plain data of the size given; 0 is this thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus {
            libc::CPU_SET(c, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

/// Not built yet elsewhere: the scheduler decides.
#[cfg(not(target_os = "linux"))]
fn set(_cpus: &[usize]) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::tests::{ryzen, spark};

    fn config(text: &str) -> Config {
        Config::parse(text).unwrap()
    }

    #[test]
    fn classes_split_a_hybrid_machine() {
        let t = spark();
        let at = |c: &str, role| cpus(&t, config(c), 8, role).unwrap();
        let (fast, efficient) = (t.of(Class::Fast), t.of(Class::Efficient));
        for role in [Role::Sim, Role::SimPool { index: 3, size: 8 }, Role::Render] {
            assert_eq!(at("", role), fast);
        }
        assert_eq!(at("", Role::Background), efficient);
        assert_eq!(at("class", Role::Jobs), efficient);
        assert_eq!(at("class,jobs=fast", Role::Jobs), fast);
        assert_eq!(at("", Role::Anywhere).len(), 20);
        assert_eq!(cpus(&t, config("off"), 8, Role::Sim), None);
        assert!(Config::parse("clas").is_err());
    }

    #[test]
    fn cores_gives_the_pool_one_each_and_render_the_rest() {
        let t = ryzen();
        let at = |threads, role| cpus(&t, config("cores"), threads, role).unwrap();
        assert_eq!(at(8, Role::SimPool { index: 0, size: 8 }), [0, 12]);
        assert_eq!(at(8, Role::SimPool { index: 7, size: 8 }), [7, 19]);
        assert_eq!(at(8, Role::Render), [8, 20, 9, 21, 10, 22, 11, 23]);
        assert_eq!(at(8, Role::Jobs), at(8, Role::Render));
        // Another pool, or no core left over: the whole class.
        assert_eq!(at(8, Role::SimPool { index: 0, size: 4 }).len(), 24);
        assert_eq!(at(12, Role::SimPool { index: 0, size: 12 }).len(), 24);
        assert_eq!(at(0, Role::Render).len(), 24);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_placed_thread_keeps_to_its_cpus() {
        let first = topology().cpus[0].id;
        std::thread::spawn(move || {
            set(&[first]);
            let status = std::fs::read_to_string("/proc/thread-self/status").unwrap();
            let list = status
                .lines()
                .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
                .unwrap();
            assert_eq!(list.trim(), first.to_string());
        })
        .join()
        .unwrap();
    }
}
