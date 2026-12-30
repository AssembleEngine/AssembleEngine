//! The render world's triple buffer: publish and acquire, guest-chosen
//! data refused without a panic, and a writer thread against a reader
//! thread that must only ever see whole frames.

use ae_store::ComponentId;
use ae_store::pages::PagePool;
use ae_store::render::{RenderComponent, RenderWorld};
use std::sync::Arc;

const POS: ComponentId = ComponentId(0x10);
const HP: ComponentId = ComponentId(0x20);

fn world(pool_bytes: usize) -> Arc<RenderWorld> {
    let components = [
        RenderComponent {
            name: "Pos".into(),
            id: POS.0,
            size: 8,
            align: 4,
        },
        RenderComponent {
            name: "Hp".into(),
            id: HP.0,
            size: 4,
            align: 4,
        },
    ];
    Arc::new(RenderWorld::new(Box::new(Arc::new(PagePool::reserved(pool_bytes))), &components).unwrap())
}

fn bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((v as *const T).cast(), size_of::<T>()) }
}

/// Every `(entity, hp)` of the view, sorted.
fn hps(view: &ae_store::render::View<'_>, world: &RenderWorld) -> Vec<(u64, u32)> {
    let query = world.query(&[HP]).unwrap();
    let mut out = Vec::new();
    for c in view.chunks(query, &[HP]).unwrap() {
        let ids = unsafe { std::slice::from_raw_parts(c.entities, c.rows) };
        let hp = unsafe { std::slice::from_raw_parts(c.columns[0].cast::<u32>(), c.rows) };
        out.extend(ids.iter().copied().zip(hp.iter().copied()));
    }
    out.sort_unstable();
    out
}

#[test]
fn the_reader_sees_the_newest_published_frame() {
    let w = world(16 << 20);
    let (mut writer, mut reader) = (w.writer().unwrap(), w.reader().unwrap());
    assert!(w.writer().is_none() && w.reader().is_none(), "one of each");
    assert!(reader.acquire().is_none(), "nothing published yet");

    for tick in 1..=3u64 {
        let mut f = writer.begin();
        for e in 1..=tick {
            f.push(e, &[(HP, bytes(&(tick as u32 * 10))), (POS, bytes(&[1.0f32, 2.0]))])
                .unwrap();
        }
        // An unpublished frame is invisible.
        if tick == 1 {
            f.publish(tick);
            let view = reader.acquire().unwrap();
            assert_eq!(view.stamp().tick, 1);
            assert_eq!(hps(&view, &w), [(1, 10)]);
        } else {
            f.publish(tick);
        }
    }
    let view = reader.acquire().unwrap();
    assert_eq!(view.stamp().tick, 3, "frame 2 was skipped, 3 is the newest");
    assert_eq!(hps(&view, &w), [(1, 30), (2, 30), (3, 30)]);
    drop(view);
    assert_eq!(reader.acquire().unwrap().stamp().tick, 3, "no new frame: the same one");
}

#[test]
fn bad_rows_are_errors_and_leave_the_frame_as_it_was() {
    let w = world(64 << 12);
    let mut writer = w.writer().unwrap();
    let mut f = writer.begin();
    f.push(7, &[(HP, bytes(&1u32))]).unwrap();
    assert!(f.push(7, &[(HP, bytes(&2u32))]).is_err(), "an id twice");
    assert!(f.push(0, &[(HP, bytes(&2u32))]).is_err(), "the null id");
    assert!(
        f.push(8, &[(ComponentId(0x99), bytes(&2u32))]).is_err(),
        "unknown component"
    );
    assert!(f.push(8, &[(HP, bytes(&2u64))]).is_err(), "wrong size");
    assert!(
        f.push(8, &[(HP, bytes(&2u32)), (HP, bytes(&3u32))]).is_err(),
        "a component twice"
    );
    let many: Vec<u64> = (1000..1000 + (1 << 20)).collect();
    let hp = vec![0u32; many.len()];
    assert!(
        unsafe { f.copy(&[HP], many.len(), many.as_ptr(), &[hp.as_ptr().cast()]) }.is_err(),
        "past the pool"
    );
    assert_eq!(f.rows(), 1);
    f.publish(1);
    let mut reader = w.reader().unwrap();
    let view = reader.acquire().unwrap();
    assert_eq!(hps(&view, &w), [(7, 1)]);
}

#[test]
fn a_reader_never_sees_a_torn_frame() {
    const ROWS: u64 = 3000;
    const FRAMES: u64 = 400;
    let w = world(64 << 20);
    let (mut writer, mut reader) = (w.writer().unwrap(), w.reader().unwrap());
    let ids: Vec<u64> = (1..=ROWS).collect();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            for tick in 1..=FRAMES {
                let hp = vec![tick as u32; ROWS as usize];
                let pos = vec![[tick as f32, 0.0f32]; ROWS as usize];
                let mut f = writer.begin();
                // In two batches, so a frame is written in steps.
                let half = (ROWS / 2) as usize;
                unsafe {
                    f.copy(
                        &[HP, POS],
                        half,
                        ids.as_ptr(),
                        &[hp.as_ptr().cast(), pos.as_ptr().cast()],
                    )
                    .unwrap();
                    f.copy(
                        &[HP],
                        ids.len() - half,
                        ids[half..].as_ptr(),
                        &[hp[half..].as_ptr().cast()],
                    )
                    .unwrap();
                }
                f.publish(tick);
            }
        });
        let w = w.clone();
        scope.spawn(move || {
            let (mut last, mut seen) = (0, 0);
            while last < FRAMES {
                let Some(view) = reader.acquire() else { continue };
                let tick = view.stamp().tick;
                assert!(tick >= last, "frames go forward");
                let rows = hps(&view, &w);
                assert_eq!(rows.len() as u64, ROWS, "a whole frame");
                assert!(rows.iter().all(|&(_, hp)| hp == tick as u32), "one frame's values");
                seen += usize::from(tick > last);
                last = tick;
            }
            assert!(seen > 1, "the reader saw several frames");
        });
    });
}

/// `copy_runs` picks rows by runs from one source and takes a packed
/// column in destination order, into rows that cross page boundaries
/// (1,024 rows a page) in the middle of runs, after rows already there.
#[test]
fn runs_and_packed_columns_cross_page_boundaries() {
    use ae_store::render::Source;
    let w = world(64 << 20);
    let (mut writer, mut reader) = (w.writer().unwrap(), w.reader().unwrap());
    const N: usize = 3000;
    let ids: Vec<u64> = (1..=N as u64).collect();
    let hp: Vec<u32> = ids.iter().map(|&e| e as u32 * 3).collect();
    let mut f = writer.begin();
    // 700 rows first, so the next batch starts mid-page.
    let first: Vec<(usize, usize)> = vec![(0, 700)];
    let pos: Vec<[f32; 2]> = (0..700).map(|i| [i as f32, 0.5]).collect();
    unsafe {
        f.copy_runs(
            &[HP, POS],
            &first,
            ids.as_ptr(),
            &[Source::Rows(hp.as_ptr().cast()), Source::Packed(pos.as_ptr().cast())],
        )
    }
    .unwrap();
    // Then rows 700.. in runs of 1 to 7 with gaps of 1 to 3, ~1,700 rows.
    let mut runs = Vec::new();
    let (mut at, mut k) = (700, 0usize);
    while at < N {
        let len = (1 + k % 7).min(N - at);
        runs.push((at, len));
        at += len + 1 + k % 3;
        k += 1;
    }
    let picked: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
    assert!(700 + picked.len() > 2048, "the batch crosses two page boundaries");
    let packed: Vec<[f32; 2]> = picked.iter().map(|&i| [i as f32, -1.0]).collect();
    unsafe {
        f.copy_runs(
            &[HP, POS],
            &runs,
            ids.as_ptr(),
            &[Source::Rows(hp.as_ptr().cast()), Source::Packed(packed.as_ptr().cast())],
        )
    }
    .unwrap();
    assert_eq!(f.rows(), 700 + picked.len());
    f.publish(1);
    let view = reader.acquire().unwrap();
    let mut want: Vec<(u64, u32)> = (0..700)
        .chain(picked.iter().copied())
        .map(|i| (ids[i], hp[i]))
        .collect();
    want.sort_unstable();
    assert_eq!(hps(&view, &w), want);
    let query = w.query(&[POS]).unwrap();
    let mut seen = 0;
    for c in view.chunks(query, &[POS]).unwrap() {
        let es = unsafe { std::slice::from_raw_parts(c.entities, c.rows) };
        let ps = unsafe { std::slice::from_raw_parts(c.columns[0].cast::<[f32; 2]>(), c.rows) };
        for (&e, p) in es.iter().zip(ps) {
            let i = e as usize - 1;
            let y = if i < 700 { 0.5 } else { -1.0 };
            assert_eq!(*p, [i as f32, y], "entity {e}'s packed position");
            seen += 1;
        }
    }
    assert_eq!(seen, want.len());
}

/// Work ahead of the reader: a frame reaches the reader only once its work
/// is done, no work is dropped however many frames come meanwhile, and the
/// writer waits for nothing.
#[test]
fn work_ahead_reaches_the_reader_one_frame_at_a_time() {
    use std::time::Duration;
    let w = world(16 << 20);
    let (mut writer, mut reader) = (w.writer().unwrap(), w.reader().unwrap());
    let mut put = |tick: u64| {
        let mut f = writer.begin();
        f.push(tick, &[(HP, bytes(&(tick as u32 * 10)))]).unwrap();
        f.publish(tick);
    };
    let now = Duration::ZERO;
    let mut ahead = w.ahead().unwrap();
    assert!(w.ahead().is_none(), "one at a time");
    assert!(ahead.next(now).is_none(), "nothing published yet");
    put(1);
    assert!(!reader.pending() && reader.acquire().is_none(), "not worked on yet");
    let first = ahead.next(now).unwrap();
    assert_eq!(first.tick, 1);
    // The writer goes on while tick 1 is worked on, and while it waits.
    put(2);
    put(3);
    assert_eq!(hps(&ahead.current().unwrap(), &w), [(1, 10)]);
    assert!(reader.acquire().is_none(), "still worked on");
    ahead.done();
    assert!(ahead.current().is_none(), "it is the reader's now");
    put(4);
    assert!(
        ahead.next(now).is_none(),
        "tick 1 is not taken: its work is not dropped"
    );
    assert!(reader.pending());
    let view = reader.acquire().unwrap();
    assert_eq!((view.stamp().tick, hps(&view, &w)), (1, vec![(1, 10)]));
    assert!(
        view.stamp().published >= first.published,
        "published as its work was done"
    );
    drop(view);
    assert!(ahead.next(now).is_none(), "the reader has not said to go on");
    reader.go_on();
    assert_eq!(ahead.next(now).unwrap().tick, 4, "the newest, not 2 or 3");
    // The reader keeps tick 1 while 4 is worked on.
    assert_eq!(hps(&reader.current().unwrap(), &w), [(1, 10)]);
    ahead.done();
    assert_eq!(reader.acquire().unwrap().stamp().tick, 4);
    // Without it the reader takes the writer's frames again.
    put(5);
    drop(ahead);
    assert_eq!(reader.acquire().unwrap().stamp().tick, 5);
}

/// Three threads: whole frames, in order, none of the work skipped.
#[test]
fn a_worker_ahead_of_the_reader_never_sees_a_torn_frame() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    const ROWS: u64 = 1000;
    let w = world(64 << 20);
    let (mut writer, mut reader) = (w.writer().unwrap(), w.reader().unwrap());
    let mut ahead = w.ahead().unwrap();
    let (over, worked) = (AtomicBool::new(false), AtomicU64::new(0));
    let whole = |view: &ae_store::render::View<'_>| {
        let tick = view.stamp().tick;
        let rows = hps(view, &w);
        assert_eq!(rows.len() as u64, ROWS);
        assert!(rows.iter().all(|r| r.1 as u64 == tick), "torn at tick {tick}");
        tick
    };
    std::thread::scope(|s| {
        s.spawn(|| {
            for tick in 1..=400u64 {
                let mut f = writer.begin();
                let (ids, hp): (Vec<u64>, Vec<u32>) = (1..=ROWS).map(|e| (e, tick as u32)).unzip();
                unsafe { f.copy(&[HP], ids.len(), ids.as_ptr(), &[hp.as_ptr().cast()]) }.unwrap();
                f.publish(tick);
            }
            over.store(true, Ordering::Release);
        });
        s.spawn(|| {
            while worked.load(Ordering::Acquire) < 400 {
                if ahead.next(std::time::Duration::from_millis(1)).is_some() {
                    let tick = whole(&ahead.current().unwrap());
                    worked.store(tick, Ordering::Release);
                    ahead.done();
                }
            }
        });
        let mut last = 0;
        while last < 400 {
            let before = worked.load(Ordering::Acquire);
            if let Some(view) = reader.acquire() {
                let tick = whole(&view);
                assert!(tick >= last && (tick >= before || tick == last), "work skipped");
                last = tick;
            }
            reader.go_on();
        }
    });
    assert!(over.load(Ordering::Acquire));
}

#[test]
fn a_held_age_is_the_same_whenever_it_is_read() {
    use std::time::Duration;

    let world = world(16 << 20);
    let (mut writer, mut reader) = (world.writer().unwrap(), world.reader().unwrap());
    let half = Duration::from_micros(16_666);
    writer.hold_age(Some(half));
    writer.begin().publish_as(1, 2 * half, 0);
    let stamp = reader.refresh().unwrap();
    std::thread::sleep(Duration::from_millis(2));
    assert_eq!(reader.age(&stamp), half);
    writer.hold_age(None);
    std::thread::sleep(Duration::from_millis(20));
    assert!(reader.age(&stamp) > half, "the wall clock again");
}
