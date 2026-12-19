//! Which CPUs a thread may run on, by what it does.
//!
//! The default is `class` on a machine with fast and efficient cores, and
//! `cores` on one whose cores are all alike, if the sim's pool leaves three
//! or more (else nothing is placed). `AE_PLACE` chooses another policy:
//!
//! - `class`: work a frame or a tick waits for stays on the fast cores, the
//!   rest on the efficient ones. The scheduler picks the CPU within the
//!   class. Where all cores are alike this places nothing.
//! - `cores`: also one physical core for each thread of the sim's pool, and
//!   the render thread on the fast cores left ([`configure`]); without
//!   efficient cores nav's jobs go there too.
//!   Two processes get the same cores: run sims side by side with `off`.
//! - `off`: every thread anywhere.
//!
//! `AE_PLACE=class,jobs=fast` moves nav's jobs to the fast cores.
//!
//! On Windows the default is `off` until placement is measured there;
//! `AE_PLACE=auto` gives the default above. A placed thread prefers its CPUs
//! there (CPU sets) and is not held to them. On other systems nothing is
//! placed.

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
    /// By the machine: `class` or `cores`.
    Auto,
    Off,
    Class,
    Cores,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Config {
    policy: Policy,
    jobs: Class,
}

/// The cores the sim's pool leaves where `cores` is the default: the render
/// thread and nav's jobs (two threads at least) share them.
const SPARE: usize = 3;

impl Config {
    /// `default` is the policy where `text` names none.
    fn parse(text: &str, default: Policy) -> Result<Self, String> {
        let mut config = Self {
            policy: default,
            jobs: Class::Efficient,
        };
        for word in text.split(',').map(str::trim).filter(|w| !w.is_empty()) {
            match word {
                "auto" => config.policy = Policy::Auto,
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

/// The process's, from `AE_PLACE`.
fn config() -> Config {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        let default = if cfg!(windows) { Policy::Off } else { Policy::Auto };
        let text = std::env::var("AE_PLACE").unwrap_or_default();
        Config::parse(&text, default).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// Whether the pools are sized by the machine's cores. On Windows only where
/// threads are placed too, so that the default there stays as it was.
pub(crate) fn sized_by_cores() -> bool {
    cfg!(target_os = "linux") || (cfg!(windows) && config().policy != Policy::Off)
}

/// The sim pool's threads under `cores` (0: not configured).
static SIM_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Say how many threads the process's sim pool has, before it or the render
/// thread starts. The policy `cores` needs it, and gives single cores to the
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
    let spare = fast.len().saturating_sub(sim_threads);
    let single = sim_threads > 0
        && match config.policy {
            // A core is left for the render thread, or no thread gets one alone.
            Policy::Cores => spare > 0,
            Policy::Auto => !t.is_hybrid() && spare >= SPARE,
            Policy::Class | Policy::Off => false,
        };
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

/// Keep the calling thread on the CPUs for `role`. On Linux threads it starts
/// later inherit them, so a thread that starts others for another purpose
/// calls this for each. A CPU the system refuses leaves the thread as it was:
/// placement is never needed for a right result.
pub fn place(role: Role) {
    if let Some(cpus) = cpus(topology(), config(), SIM_THREADS.load(Ordering::Relaxed), role) {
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

#[cfg(windows)]
fn set(cpus: &[usize]) {
    crate::windows::select(cpus);
}

/// Not built elsewhere: the scheduler decides.
#[cfg(not(any(target_os = "linux", windows)))]
fn set(_cpus: &[usize]) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::tests::{ryzen, spark};

    fn config(text: &str) -> Config {
        Config::parse(text, Policy::Auto).unwrap()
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
        assert_eq!(at("", Role::SimPool { index: 3, size: 8 }).len(), 10);
        assert_eq!(cpus(&t, config("off"), 8, Role::Sim), None);
        assert!(Config::parse("clas", Policy::Auto).is_err());
        // Where `off` is the default, `auto` asks for the machine's own.
        let parse = |text| Config::parse(text, Policy::Off).unwrap();
        assert_eq!(parse("jobs=fast").policy, Policy::Off);
        assert_eq!(parse("auto"), config(""));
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

    #[test]
    fn equal_cores_are_given_singly_by_default_where_enough_are_left() {
        let t = ryzen();
        let first = |c: &str, threads| {
            let role = Role::SimPool {
                index: 0,
                size: threads,
            };
            cpus(&t, config(c), threads, role).unwrap().len()
        };
        assert_eq!((first("", 8), first("", 9)), (2, 2));
        assert_eq!((first("", 10), first("cores", 10)), (24, 2));
        assert_eq!(first("class", 8), 24);
        assert_eq!(
            cpus(&t, config(""), 8, Role::Jobs),
            cpus(&t, config("cores"), 8, Role::Jobs)
        );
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
