//! The open list of the cost searches: the cheapest entry first, the lowest
//! index among equals.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Bits of an entry that hold the index; the cost takes the rest.
const INDEX_BITS: u32 = 20;

/// Cost and index in one integer, the cost on top: one comparison orders
/// entries as `(cost, index)`.
pub struct Open(BinaryHeap<Reverse<u64>>);

impl Open {
    /// For indices below `n`.
    pub fn new(n: usize) -> Self {
        assert!(n <= 1 << INDEX_BITS, "{n} places to search");
        Self(BinaryHeap::with_capacity(256))
    }

    pub fn push(&mut self, cost: u64, index: u32) {
        // Over a million times the dearest step there is.
        assert!(cost < 1 << (64 - INDEX_BITS), "a path that costs {cost}");
        self.0.push(Reverse(cost << INDEX_BITS | index as u64));
    }

    pub fn pop(&mut self) -> Option<(u64, u32)> {
        let Reverse(e) = self.0.pop()?;
        Some((e >> INDEX_BITS, (e & ((1 << INDEX_BITS) - 1)) as u32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cheapest_comes_first_and_the_lowest_index_among_equals() {
        let mut rng = crate::rng::Rng::new(3);
        let mut open = Open::new(1 << INDEX_BITS);
        let mut all: Vec<(u64, u32)> = (0..500)
            .map(|_| (rng.range_i32(0, 40) as u64, rng.range_i32(0, 1 << INDEX_BITS) as u32))
            .chain([((1 << 44) - 1, (1 << INDEX_BITS) - 1), (0, 0)])
            .collect();
        for &(cost, index) in &all {
            open.push(cost, index);
        }
        all.sort_unstable();
        let popped: Vec<(u64, u32)> = std::iter::from_fn(|| open.pop()).collect();
        assert_eq!(popped, all);
    }
}
