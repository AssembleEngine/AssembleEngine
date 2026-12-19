//! The CPUs the process may use: fast and efficient cores, SMT siblings and
//! the groups that share a last-level cache.

use std::sync::OnceLock;

/// A CPU's kind. On a machine whose cores are all alike every one is `Fast`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Fast,
    Efficient,
}

/// One logical CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cpu {
    /// The system's: on Windows a CPU set's id, not the processor's number.
    pub id: usize,
    pub class: Class,
    /// The physical core: the lowest id among its SMT siblings.
    pub core: usize,
    /// The last-level cache: the lowest id among the CPUs that share it.
    pub cache: usize,
}

/// The CPUs the process may use, by id.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Topology {
    pub cpus: Vec<Cpu>,
}

/// A CPU below this share of the fastest one's capacity is `Efficient`.
/// Cores of one kind differ by a few percent (a DGX Spark's X925s have
/// 997-1024, its A725s 718-731), so equality is not the test.
const FAST_PERCENT: usize = 85;

impl Topology {
    /// `(id, capacity, core, cache)` of each CPU.
    pub fn new(cpus: impl IntoIterator<Item = (usize, usize, usize, usize)>) -> Self {
        let cpus: Vec<_> = cpus.into_iter().collect();
        let most = cpus.iter().map(|c| c.1).max().unwrap_or(0);
        let class = |capacity: usize| match capacity * 100 >= most * FAST_PERCENT {
            true => Class::Fast,
            false => Class::Efficient,
        };
        Self {
            cpus: cpus
                .into_iter()
                .map(|(id, capacity, core, cache)| Cpu {
                    id,
                    class: class(capacity),
                    core,
                    cache,
                })
                .collect(),
        }
    }

    pub fn is_hybrid(&self) -> bool {
        self.cpus.iter().any(|c| c.class == Class::Efficient)
    }

    /// Every CPU's id.
    pub fn all(&self) -> Vec<usize> {
        self.cpus.iter().map(|c| c.id).collect()
    }

    /// The ids of the CPUs of `class`.
    pub fn of(&self, class: Class) -> Vec<usize> {
        self.cpus.iter().filter(|c| c.class == class).map(|c| c.id).collect()
    }

    /// The physical cores of `class`, each as its CPUs' ids: the cache group
    /// with the most of them first, so threads placed in order share a cache
    /// for as long as they fit.
    pub fn cores(&self, class: Class) -> Vec<Vec<usize>> {
        let mut cores: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        for c in self.cpus.iter().filter(|c| c.class == class) {
            match cores.iter_mut().find(|(core, ..)| *core == c.core) {
                Some((.., ids)) => ids.push(c.id),
                None => cores.push((c.core, c.cache, vec![c.id])),
            }
        }
        let sizes: Vec<(usize, usize)> = cores.iter().map(|c| (c.0, c.1)).collect();
        let size = |cache: usize| sizes.iter().filter(|c| c.1 == cache).count();
        cores.sort_by_key(|&(core, cache, _)| (std::cmp::Reverse(size(cache)), cache, core));
        cores.into_iter().map(|c| c.2).collect()
    }
}

/// The machine's, read once: the CPUs the process was allowed when this was
/// first called.
pub fn topology() -> &'static Topology {
    static TOPOLOGY: OnceLock<Topology> = OnceLock::new();
    TOPOLOGY.get_or_init(read)
}

/// `"0-3,8"` as ids.
#[cfg(any(target_os = "linux", test))]
fn parse_list(list: &str) -> Vec<usize> {
    let parts = list.trim().split(',').filter(|p| !p.is_empty());
    parts
        .filter_map(|part| {
            let (a, b) = part.split_once('-').unwrap_or((part, part));
            Some(a.parse().ok()?..=b.parse().ok()?)
        })
        .flatten()
        .collect()
}

#[cfg(target_os = "linux")]
fn read() -> Topology {
    let text = |path: String| std::fs::read_to_string(path).ok();
    let allowed = crate::place::allowed();
    // Intel's hybrid parts list their efficient cores here on kernels that
    // give every CPU the same capacity.
    let atoms = text("/sys/devices/cpu_atom/cpus".into()).map_or_else(Vec::new, |l| parse_list(&l));
    let cpus = allowed.into_iter().map(|id| {
        let of = |file: &str| text(format!("/sys/devices/system/cpu/cpu{id}/{file}"));
        let first = |file: &str| of(file).and_then(|l| parse_list(&l).into_iter().min());
        let capacity = of("cpu_capacity").and_then(|c| c.trim().parse().ok()).unwrap_or(1024);
        let capacity = if atoms.contains(&id) {
            capacity.min(512)
        } else {
            capacity
        };
        let core = first("topology/thread_siblings_list").unwrap_or(id);
        let cache = first("cache/index3/shared_cpu_list")
            .or_else(|| first("cache/index2/shared_cpu_list"))
            .unwrap_or(0);
        (id, capacity, core, cache)
    });
    Topology::new(cpus)
}

#[cfg(windows)]
fn read() -> Topology {
    match crate::windows::cpu_sets() {
        sets if sets.is_empty() => alike(),
        sets => from_cpu_sets(&sets),
    }
}

/// Elsewhere the scheduler places the threads.
#[cfg(not(any(target_os = "linux", windows)))]
fn read() -> Topology {
    alike()
}

/// One of Windows' CPU sets (a logical CPU). `index`, `core` and `cache`
/// count within the processor group.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CpuSet {
    pub id: usize,
    pub group: u16,
    #[cfg_attr(not(windows), allow(dead_code))]
    pub index: u8,
    pub core: u8,
    pub cache: u8,
    /// Windows' `EfficiencyClass`: higher is faster. Alike cores have one
    /// value.
    pub speed: u8,
}

/// The fastest class is `Fast`, the others `Efficient`: Windows ranks the
/// kinds of core and does not say by how much they differ.
#[cfg(any(windows, test))]
fn from_cpu_sets(sets: &[CpuSet]) -> Topology {
    let most = sets.iter().map(|s| s.speed).max().unwrap_or(0);
    let first = |same: &dyn Fn(&CpuSet) -> bool| {
        let ids = sets.iter().filter(|s| same(s)).map(|s| s.id);
        ids.min().expect("a set is like itself")
    };
    Topology::new(sets.iter().map(|s| {
        let capacity = if s.speed == most { 1024 } else { 512 };
        let core = first(&|o| (o.group, o.core) == (s.group, s.core));
        let cache = first(&|o| (o.group, o.cache) == (s.group, s.cache));
        (s.id, capacity, core, cache)
    }))
}

/// Every CPU as a fast core of its own, where the system does not say.
#[cfg(not(target_os = "linux"))]
fn alike() -> Topology {
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    Topology::new((0..n).map(|id| (id, 1024, id, 0)))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A DGX Spark: two clusters of five A725s and five X925s.
    pub(crate) fn spark() -> Topology {
        Topology::new((0..20).map(|id| {
            let capacity = match id {
                0..=4 => 718,
                5..=9 => 997,
                10..=14 => 731,
                _ => 1017 + id - 15,
            };
            (id, capacity, id, id / 10 * 10)
        }))
    }

    /// A Ryzen 9 5900X: 12 cores of two threads, two caches of six cores.
    pub(crate) fn ryzen() -> Topology {
        Topology::new((0..24).map(|id| (id, 1024, id % 12, id % 12 / 6 * 6)))
    }

    #[test]
    fn lists_parse() {
        assert_eq!(parse_list("0-2,5,7-8\n"), [0, 1, 2, 5, 7, 8]);
        assert!(parse_list("\n").is_empty());
    }

    #[test]
    fn cores_are_split_by_capacity() {
        let t = spark();
        assert!(t.is_hybrid());
        assert_eq!(t.of(Class::Efficient), [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]);
        assert_eq!(t.cores(Class::Fast).concat(), [5, 6, 7, 8, 9, 15, 16, 17, 18, 19]);
        assert!(!ryzen().is_hybrid());
    }

    #[test]
    fn cpu_sets_give_classes_cores_and_caches() {
        // Two fast cores of two threads, then four efficient ones; one cache.
        let hybrid = |group: u16| {
            (0..8u8).map(move |i| CpuSet {
                id: 256 + usize::from(group) * 8 + usize::from(i),
                group,
                index: i,
                core: if i < 4 { i / 2 * 2 } else { i },
                cache: 0,
                speed: u8::from(i < 4),
            })
        };
        let t = from_cpu_sets(&hybrid(0).collect::<Vec<_>>());
        assert_eq!(t.cores(Class::Fast), [[256, 257], [258, 259]]);
        assert_eq!(t.of(Class::Efficient), [260, 261, 262, 263]);
        assert!(t.cpus.iter().all(|c| c.cache == 256));
        // The same numbers in another group are other cores and caches.
        let t = from_cpu_sets(&hybrid(0).chain(hybrid(1)).collect::<Vec<_>>());
        assert_eq!(t.cores(Class::Fast).len(), 4);
        assert_eq!(t.cpus[15].cache, 264);
        // Alike cores have one class, whatever its number.
        let alike: Vec<_> = hybrid(0).map(|s| CpuSet { speed: 0, ..s }).collect();
        assert!(!from_cpu_sets(&alike).is_hybrid());
    }

    #[test]
    fn cores_keep_their_siblings_and_fill_one_cache_first() {
        let cores = ryzen().cores(Class::Fast);
        assert_eq!(cores.len(), 12);
        assert_eq!(cores[0], [0, 12]);
        assert_eq!(cores[6], [6, 18]);
        // With a core of the first cache taken away, the second is the larger.
        let part = Topology {
            cpus: ryzen().cpus.into_iter().filter(|c| c.core != 2).collect(),
        };
        assert_eq!(part.cores(Class::Fast)[0], [6, 18]);
    }
}
