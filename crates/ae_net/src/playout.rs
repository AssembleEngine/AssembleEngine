//! The relay's clock as one client sees it: when to show each tick, and
//! which tick an order can still make.
//!
//! The relay closes bundles at an even rate, but they arrive unevenly: run
//! on arrival, the ticks would stutter. A client that shows the game runs
//! each tick when it is [`Playout::due`]: evenly, and behind the fastest
//! arrivals by what this client's own connection needs. It times every
//! arrival, and the delay is the one that all but the latest few of the last
//! [`WINDOW`] met. A long but even latency needs almost none.
//!
//! The delay moves by at most [`SLEW`] of a tick each tick: the game plays
//! that much faster or slower. Only a bundle later than the delay holds the
//! game up, and the delay then covers it at once.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Arrivals remembered: 4 s at 30 Hz.
const WINDOW: usize = 120;

/// How many of a full window may be later than the delay: a rare spike is
/// one short stop, not four seconds of slower orders.
const SPARE: usize = 2;

/// The part of a tick the delay may move by each tick.
const SLEW: f64 = 0.05;

/// The delay past the arrival it covers: the caller looks about once a
/// millisecond.
const MARGIN: f64 = 0.002;

pub struct Playout {
    period: f64,
    /// The first arrival: its tick, and when. The rest is measured from it.
    first: Option<(u64, Instant)>,
    /// How much later each bundle arrived than evenly after the first, in
    /// seconds; negative if sooner.
    lateness: VecDeque<f64>,
    /// How much later than that ticks run, in seconds.
    delay: f64,
}

impl Playout {
    /// `period` is the relay's, between two bundles.
    pub fn new(period: Duration) -> Self {
        Self {
            period: period.as_secs_f64(),
            first: None,
            lateness: VecDeque::new(),
            delay: 0.0,
        }
    }

    /// Seconds from the first arrival to `tick`'s, were they even.
    fn even(&self, tick: u64) -> f64 {
        let first = self.first.map_or(0, |(t, _)| t);
        (tick as f64 - first as f64) * self.period
    }

    /// The bundle of `tick` arrived (once each).
    pub fn arrived(&mut self, tick: u64, now: Instant) {
        let (_, start) = *self.first.get_or_insert((tick, now));
        let lateness = (now - start).as_secs_f64() - self.even(tick);
        self.lateness.push_back(lateness);
        if self.lateness.len() > WINDOW {
            self.lateness.pop_front();
        }
        // It cannot run sooner; go on evenly from there.
        self.delay = self.delay.max(lateness);
    }

    /// The soonest arrival, and the latest but for the rare ones.
    fn spread(&self) -> (f64, f64) {
        let mut v: Vec<f64> = self.lateness.iter().copied().collect();
        v.sort_by(f64::total_cmp);
        let spare = SPARE * v.len() / WINDOW;
        match v.len().checked_sub(1 + spare) {
            Some(last) => (v[0], v[last]),
            None => (0.0, 0.0),
        }
    }

    /// When `tick` runs, if its bundle is there by then.
    pub fn due(&self, tick: u64) -> Option<Instant> {
        let (_, start) = self.first?;
        let at = self.even(tick) + self.delay;
        Some(start + Duration::from_secs_f64(at.max(0.0)))
    }

    /// A tick ran: the time from its due to the next one's.
    pub fn ran(&mut self) -> Duration {
        let step = SLEW * self.period;
        let by = (self.spread().1 + MARGIN - self.delay).clamp(-step, step);
        self.delay += by;
        Duration::from_secs_f64(self.period + by)
    }

    /// How far behind the soonest arrivals ticks run now.
    pub fn held(&self) -> Duration {
        Duration::from_secs_f64((self.delay - self.spread().0).max(0.0))
    }

    /// The first tick that an order sent at `now` reaches the relay in time
    /// for, if the way there is as uneven as the way back.
    pub fn reaches(&self, now: Instant, rtt: Duration) -> u64 {
        let Some((first, start)) = self.first else { return 0 };
        let (soonest, latest) = self.spread();
        // A bundle closed half a round trip before its soonest arrival.
        let since = (now - start).as_secs_f64() - soonest + rtt.as_secs_f64() + (latest - soonest);
        first.saturating_add((since / self.period).ceil().max(0.0) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PERIOD: Duration = Duration::from_nanos(33_333_333);

    /// A game of `ticks` whose bundle `t` takes `way(t)` ms: when each tick
    /// ran, in ms after the relay closed it, and the clock at the end.
    fn play(ticks: u64, way: impl Fn(u64) -> f64) -> (Vec<f64>, Playout, Instant) {
        let start = Instant::now();
        let closed = |t: u64| start + PERIOD * t as u32;
        let mut arrivals: Vec<(Instant, u64)> = (0..ticks)
            .map(|t| (closed(t) + Duration::from_secs_f64(way(t) / 1e3), t))
            .collect();
        arrivals.sort();
        let mut arrivals = arrivals.into_iter().peekable();
        let mut p = Playout::new(PERIOD);
        let (mut now, mut next, mut here) = (start, 0, vec![false; ticks as usize]);
        let mut ran = Vec::new();
        while next < ticks {
            now += Duration::from_millis(1);
            while let Some((at, t)) = arrivals.next_if(|a| a.0 <= now) {
                here[t as usize] = true;
                p.arrived(t, at);
            }
            if here[next as usize] && p.due(next).unwrap() <= now {
                ran.push((now - closed(next)).as_secs_f64() * 1e3);
                p.ran();
                next += 1;
            }
        }
        (ran, p, now)
    }

    /// 0 to 1, the same for the same tick.
    fn noise(t: u64) -> f64 {
        (t.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f64 / (1u64 << 24) as f64
    }

    /// The biggest difference in delay between two ticks in a row.
    fn stutter(ran: &[f64]) -> f64 {
        ran.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f64::max)
    }

    #[test]
    fn an_even_latency_is_not_added_to() {
        for latency in [1.0, 40.0, 250.0] {
            let (ran, p, _) = play(300, |_| latency);
            assert!(ran[10..].iter().all(|d| *d <= latency + 4.0), "{latency}: {ran:?}");
            assert!(p.held() <= Duration::from_millis(4));
        }
    }

    /// Each connection gets the delay its own arrivals need, and no more;
    /// the ticks come evenly all the same.
    #[test]
    fn the_delay_follows_the_connection() {
        for jitter in [5.0, 20.0, 60.0] {
            let (ran, ..) = play(600, |t| 30.0 + jitter * noise(t));
            let settled = &ran[200..];
            let worst = settled.iter().copied().fold(0.0, f64::max);
            assert!(worst <= 30.0 + jitter + 5.0, "{jitter}: {worst}");
            assert!(stutter(settled) < 4.0, "{jitter}: {}", stutter(settled));
        }
    }

    /// A spike stops the game once, and the delay is back within 4 s. A
    /// connection that gets better is followed too.
    #[test]
    fn the_delay_comes_back_down() {
        let (ran, ..) = play(400, |t| if t == 200 { 150.0 } else { 30.0 });
        assert!(ran[200] >= 150.0);
        assert!(ran[320] <= 35.0, "{}", ran[320]);
        let (ran, ..) = play(600, |t| if t < 200 { 30.0 + 60.0 * noise(t) } else { 30.0 });
        assert!(ran[150] > 60.0 && ran[500] <= 35.0, "{} then {}", ran[150], ran[500]);
    }

    /// An order is meant for the first tick the relay has not closed when it
    /// arrives, however long the way is.
    #[test]
    fn orders_are_sent_for_a_tick_they_reach() {
        for way in [1.0, 20.0, 100.0, 300.0] {
            let (_, p, now) = play(300, |_| way);
            let tick = p.reaches(now, Duration::from_secs_f64(2.0 * way / 1e3));
            // Tick 299 runs now, `way` after it closed; the order takes as long.
            let there = 299.0 + 2.0 * way / (PERIOD.as_secs_f64() * 1e3);
            assert!(
                tick as f64 >= there && tick as f64 <= there + 1.5,
                "{way}: {tick} for {there}"
            );
        }
    }
}
