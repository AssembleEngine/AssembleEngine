//! What `sort_seen` sorts and adds up with. `ae_services --test near` compiles
//! this file on the host and compares it with a plain sort and plain sums.

/// The indices of `keys` (`Near::key`: allyteam, row, column, 20 bits each of
/// the last two) by key, then index: counted by column, then by allyteam and
/// row, over the cells that hold any.
pub fn order(keys: &[u64]) -> Vec<u32> {
    let parts = |key: u64| [key >> 40, key >> 20 & 0xF_FFFF, key & 0xF_FFFF];
    let Some(&key) = keys.first() else {
        return Vec::new();
    };
    let (mut low, mut high) = (parts(key), parts(key));
    for &key in keys {
        for (k, v) in parts(key).into_iter().enumerate() {
            low[k] = low[k].min(v);
            high[k] = high[k].max(v);
        }
    }
    let [allies, rows, columns] = [0, 1, 2].map(|k| high[k] - low[k] + 1);
    // Places far apart (or allyteams): more to count in than to sort.
    let most = 4 * keys.len() as u64 + 4096;
    if allies > most || allies * rows > most || columns > most {
        let mut order: Vec<u32> = (0..keys.len() as u32).collect();
        order.sort_unstable_by_key(|&k| (keys[k as usize], k));
        return order;
    }
    let column = |key: u64| (parts(key)[2] - low[2]) as usize;
    let row = |key: u64| ((parts(key)[0] - low[0]) * rows + parts(key)[1] - low[1]) as usize;
    let (mut by_column, mut by_row) = (vec![0u32; columns as usize], vec![0u32; (allies * rows) as usize]);
    for &key in keys {
        by_column[column(key)] += 1;
        by_row[row(key)] += 1;
    }
    for counts in [&mut by_column, &mut by_row] {
        let mut at = 0;
        for c in counts.iter_mut() {
            (*c, at) = (at, at + *c);
        }
    }
    let mut across = vec![0u32; keys.len()];
    for (k, &key) in keys.iter().enumerate() {
        let at = &mut by_column[column(key)];
        across[*at as usize] = k as u32;
        *at += 1;
    }
    let mut order = vec![0u32; keys.len()];
    for k in across {
        let at = &mut by_row[row(keys[k as usize])];
        order[*at as usize] = k;
        *at += 1;
    }
    order
}

/// Two sums for each target, in a table at most half full: most units have
/// nothing in flight at them, and one look says so.
pub struct Sums {
    /// Target (0: a free place) and its sums.
    places: Vec<(u64, f32, f32)>,
    shift: u32,
}

impl Sums {
    /// Of `each` (target, not 0, and what it adds), added up in their order.
    pub fn new(each: impl ExactSizeIterator<Item = (u64, f32, f32)>) -> Self {
        let size = (2 * each.len()).next_power_of_two().max(2);
        let mut sums = Sums {
            places: vec![(0, 0.0, 0.0); size],
            shift: 64 - size.trailing_zeros(),
        };
        for (target, a, b) in each {
            let at = sums.place(target);
            let p = &mut sums.places[at];
            *p = (target, p.1 + a, p.2 + b);
        }
        sums
    }

    /// Where `target` is, or the free place it would take.
    fn place(&self, target: u64) -> usize {
        let mut at = (target.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize;
        while self.places[at].0 != target && self.places[at].0 != 0 {
            at = (at + 1) & (self.places.len() - 1);
        }
        at
    }

    /// `target`'s sums (0 with none).
    pub fn of(&self, target: u64) -> (f32, f32) {
        let (_, a, b) = self.places[self.place(target)];
        (a, b)
    }
}
