//! `ae_profile::par`: one test, since the recorder is process-wide.
use ae_profile::par;
use std::time::Duration;

#[test]
fn sections_record_calls_pieces_threads_and_buckets() {
    // Off: nothing is recorded.
    {
        let s = par::section("off", 10, 2, false);
        let _c = s.chunk();
    }
    assert!(par::report().is_empty());

    par::enable(true);
    // Two pieces on two threads.
    {
        let s = par::section("two", 1000, 2, false);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    let _c = s.chunk();
                    std::thread::sleep(Duration::from_millis(5));
                });
            }
        });
    }
    // No pieces: the caller alone, busy for the whole section.
    for items in [3, 3, 100] {
        let _s = par::section("serial", items, 8, true);
        std::thread::sleep(Duration::from_millis(1));
    }
    // Pieces timed elsewhere, and an opaque section.
    {
        let s = par::section("external", 4, 4, true);
        let running = par::running();
        assert_eq!(running.at_start(), 1);
        s.add_chunk(2_000_000, 0, running.at_start());
        s.add_chunk(3_000_000, 1, 3);
        s.add_chunk(1_000_000, 1, 2);
    }
    drop(par::section("sort", 5000, 4, false).opaque());
    let at = std::panic::Location::caller();
    par::record_span("span", at, 4_000);
    par::record_span("span", at, 6_000);
    // A name made at run time, twice: one site.
    for _ in 0..2 {
        let name: std::sync::Arc<str> = format!("layer {}: a b", 3).into();
        drop(par::section_at(name, std::panic::Location::caller(), 1, 2, true));
    }
    par::gauge("count", 4.0);
    par::gauge("count", 2.0);
    par::gauge("count", 6.0);
    par::enable(false);
    par::gauge("count", 100.0);
    let gauges = par::gauges();
    assert_eq!(gauges.len(), 1);
    let (name, g) = gauges[0];
    assert_eq!(
        (name, g.samples, g.mean(), g.min, g.max, g.last),
        ("count", 3, 4.0, 2.0, 6.0, 6.0)
    );
    assert!(par::format_gauges(&gauges).contains("count"));

    let sites = par::report();
    let site = |name: &str| {
        sites
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("{name}"))
    };
    assert_eq!(sites.len(), 6);
    let span = site("span").total;
    assert_eq!(
        (span.calls, span.wall_ns, span.parallel_calls, span.opaque_calls),
        (2, 10_000, 0, 2)
    );
    assert!(span.parallelism().is_none());
    assert_eq!(site("layer 3: a b").total.calls, 2);

    let two = site("two");
    assert_eq!((two.pool, two.in_pool), (2, false));
    let t = two.total;
    assert_eq!(
        (t.calls, t.parallel_calls, t.chunks, t.threads, t.items),
        (1, 1, 2, 2, 1000)
    );
    assert!(t.busy_ns >= 10_000_000 && t.wall_ns >= 5_000_000, "{t:?}");
    assert!(t.parallelism().unwrap() > 1.0, "{t:?}");
    assert!(two.peak_running >= 1);
    // 1000 items: 512..1023.
    assert_eq!(two.buckets.len(), 1);
    assert_eq!(par::bucket_floor(two.buckets[0].0), 512);

    let serial = site("serial").total;
    assert_eq!(
        (serial.calls, serial.parallel_calls, serial.chunks, serial.threads),
        (3, 0, 0, 3)
    );
    assert_eq!(serial.busy_ns, serial.wall_ns);
    assert_eq!(site("serial").buckets.len(), 2);

    let ext = site("external").total;
    assert_eq!(
        (ext.chunks, ext.threads, ext.busy_ns, ext.parallel_calls),
        (3, 2, 6_000_000, 1)
    );
    assert_eq!(site("external").peak_running, 3);

    let sort = site("sort").total;
    assert_eq!((sort.opaque_calls, sort.busy_ns, sort.timed_wall_ns), (1, 0, 0));
    assert!(sort.parallelism().is_none());

    let table = par::format_report(&sites);
    for name in ["two", "serial", "external", "sort", "64+ items"] {
        assert!(table.contains(name), "{table}");
    }

    par::reset();
    assert!(par::report().is_empty() && par::gauges().is_empty());

    // Thread groups: a named thread's CPU time shows under its name.
    let before = par::threads();
    let after = std::thread::Builder::new()
        .name("par-test-7".into())
        .spawn(|| {
            let t = std::time::Instant::now();
            while t.elapsed() < Duration::from_millis(20) {
                std::hint::spin_loop();
            }
            par::threads()
        })
        .unwrap()
        .join()
        .unwrap();
    if !before.is_empty() {
        let groups = par::thread_groups(&before, &after);
        let g = groups
            .iter()
            .find(|g| g.name == "par-test-")
            .expect("the spinning thread's group");
        assert_eq!(g.threads, 1);
        assert!(g.cpu_ns >= 10_000_000, "{g:?}");
        assert!(par::format_thread_groups(&groups, 20_000_000).contains("(all)"));
    }
}
