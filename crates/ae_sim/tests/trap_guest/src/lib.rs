//! The trap test module: one system that acts on tick 1, as the game
//! parameter says: 1 panics with a known message, 2 asks for 1.5 GiB (the
//! tests give the heap less), so the allocation fails, and 3 takes 1 GiB,
//! touches its ends and frees it (without touching the rest, so it costs
//! almost no physical memory), 4 takes the square root of -1 (a NaN the sim's
//! NaN trap stops), 5 never returns. And a stream system that takes a channel's turn without
//! being `serial`.

use ae_sdk::{Run, schedule, system};

#[system()]
fn fail(run: &Run) {
    if run.tick() != 1 {
        return;
    }
    match run.param() {
        1 => panic!("trap_guest: deliberate panic at tick {}", run.tick()),
        2 => {
            let block = vec![1u8; 3 << 29];
            std::hint::black_box(&block);
        }
        3 => {
            let mut block = Vec::<u8>::with_capacity(1 << 30);
            let spare = block.spare_capacity_mut();
            spare[0].write(1);
            spare[(1 << 30) - 1].write(2);
            std::hint::black_box(&block);
        }
        4 => {
            let x = std::hint::black_box(-1.0f32);
            std::hint::black_box(ae_sdk::math::sqrt(x));
        }
        5 => loop {
            std::hint::spin_loop();
        },
        _ => {}
    }
}

#[system(stream)]
fn turn(_: &Run) {
    ae_sdk::channel::begin(1);
}

schedule!(fail, turn);
