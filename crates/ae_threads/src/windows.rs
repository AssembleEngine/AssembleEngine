//! Windows' CPU sets: which the process may use, and a thread's choice of
//! them. A choice is a preference: the system runs a thread elsewhere while
//! its CPUs are parked, and an affinity mask comes before it.

use crate::topology::CpuSet;
use std::mem::size_of;
use std::ptr::{null_mut, read_unaligned};
use windows_sys::Win32::System::SystemInformation::{
    CpuSetInformation, GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION, SYSTEM_CPU_SET_INFORMATION_ALLOCATED,
    SYSTEM_CPU_SET_INFORMATION_ALLOCATED_TO_TARGET_PROCESS,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask, SetThreadSelectedCpuSets,
};

/// The CPU sets the process may use; none if the system does not say.
pub(crate) fn cpu_sets() -> Vec<CpuSet> {
    let mut sets = all_cpu_sets();
    // The mask speaks of one processor group (64 CPUs), and does not say
    // which: with several groups the system applies it, not this list.
    if sets.iter().all(|s| s.group == 0)
        && let Some(mask) = affinity_mask()
    {
        sets.retain(|s| mask >> s.index & 1 == 1);
    }
    sets
}

/// Every CPU set but those reserved for other processes.
fn all_cpu_sets() -> Vec<CpuSet> {
    let mut bytes = 0;
    // SAFETY: no buffer, of length 0: the call only writes the length needed.
    unsafe { GetSystemCpuSetInformation(null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u8; bytes as usize];
    // SAFETY: the buffer has the length given.
    let ok =
        unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    if ok == 0 {
        return Vec::new();
    }
    let mut sets = Vec::new();
    let mut rest = &buffer[..buffer.len().min(bytes as usize)];
    while rest.len() >= size_of::<SYSTEM_CPU_SET_INFORMATION>() {
        // SAFETY: `rest` holds a whole record, and any bytes are a valid one.
        let record: SYSTEM_CPU_SET_INFORMATION = unsafe { read_unaligned(rest.as_ptr().cast()) };
        // Records may grow in later versions: each says its own size.
        let size = record.Size as usize;
        if size == 0 || size > rest.len() {
            break;
        }
        rest = &rest[size..];
        if record.Type != CpuSetInformation {
            continue;
        }
        // SAFETY: the type says which field of the union is set; the flags
        // are plain bits.
        let (set, flags) = unsafe {
            let set = record.Anonymous.CpuSet;
            (set, u32::from(set.Anonymous1.AllFlags))
        };
        let reserved = flags & SYSTEM_CPU_SET_INFORMATION_ALLOCATED != 0
            && flags & SYSTEM_CPU_SET_INFORMATION_ALLOCATED_TO_TARGET_PROCESS == 0;
        if !reserved {
            sets.push(CpuSet {
                id: set.Id as usize,
                group: set.Group,
                index: set.LogicalProcessorIndex,
                core: set.CoreIndex,
                cache: set.LastLevelCacheIndex,
                speed: set.EfficiencyClass,
            });
        }
    }
    sets
}

/// The process's affinity mask, if the system gives one.
fn affinity_mask() -> Option<usize> {
    let (mut process, mut system) = (0, 0);
    // SAFETY: both are written by the call.
    let ok = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) };
    (ok != 0 && process != 0).then_some(process)
}

/// Prefer the CPU sets `ids` for the calling thread.
pub(crate) fn select(ids: &[usize]) {
    let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
    // SAFETY: the list has the length given.
    unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), ids.as_ptr(), ids.len() as u32) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::topology;
    use windows_sys::Win32::System::Threading::GetThreadSelectedCpuSets;

    #[test]
    fn the_machine_says_its_cpu_sets() {
        let sets = cpu_sets();
        assert!(!sets.is_empty());
        let t = topology();
        assert_eq!(t.cpus.len(), sets.len());
        // Siblings are one core: alike, and behind one cache.
        for c in &t.cpus {
            let first = t.cpus.iter().find(|o| o.id == c.core).unwrap();
            assert_eq!((first.core, first.class, first.cache), (c.core, c.class, c.cache));
        }
    }

    #[test]
    fn a_thread_keeps_the_cpu_sets_selected() {
        let all = topology().all();
        let mut some = all[..all.len().div_ceil(2)].to_vec();
        some.sort_unstable();
        std::thread::spawn(move || {
            select(&some);
            let (mut ids, mut n) = (vec![0u32; 1024], 0);
            // SAFETY: the buffer has the length given.
            let ok =
                unsafe { GetThreadSelectedCpuSets(GetCurrentThread(), ids.as_mut_ptr(), ids.len() as u32, &mut n) };
            assert_ne!(ok, 0);
            let mut ids: Vec<usize> = ids[..n as usize].iter().map(|&id| id as usize).collect();
            ids.sort_unstable();
            assert_eq!(ids, some);
        })
        .join()
        .unwrap();
    }
}
