//! GPU profiling's data, apart from Vulkan: what a profiled frame read
//! back ([`GpuFrame`]), the window of recent frames the client's F8
//! profiling keeps ([`ProfileWindow`]), and its summary as a table and a
//! title ([`ProfileSummary`]).
//!
//! The executor ([`crate::executor::Executor::set_profile`]) times each pass
//! ([`ProfileLevel::Passes`], what the bench records as `pass/<name>`), and
//! at [`ProfileLevel::Draws`] also each draw and dispatch a pass records
//! through [`crate::executor::PassContext::span`], with its own
//! pipeline-statistics query. A frame's spans are summed per pass and
//! pipeline into [`ShaderSample`]s.

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How much the executor measures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProfileLevel {
    /// No query pools and no query commands.
    #[default]
    Off,
    /// Timestamps around each pass, and a pipeline-statistics query per
    /// pass with `pipelineStatisticsQuery` (the bench's level).
    Passes,
    /// Timestamps around each pass, and timestamps and a
    /// pipeline-statistics query around each draw and dispatch recorded
    /// through [`crate::executor::PassContext::span`]. A pass's counters are
    /// then the sum of its spans' (two statistics queries cannot be active
    /// at once). Timestamps between draws may make the GPU finish each
    /// draw before the next begins, so times may run higher than at
    /// `Passes` (not measured).
    Draws,
}

/// One pass's (or one shader's) pipeline statistics in a frame
/// (`VK_QUERY_TYPE_PIPELINE_STATISTICS`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassStatistics {
    /// Vertices and primitives the input assembly read.
    pub vertices: u64,
    pub primitives: u64,
    /// Vertex shader runs (after the post-transform cache's reuse).
    pub vertex_invocations: u64,
    /// Primitives that reached clipping, and those it passed on (the
    /// rest were outside the view).
    pub clipping_invocations: u64,
    pub clipping_primitives: u64,
    pub fragment_invocations: u64,
    pub compute_invocations: u64,
}

impl PassStatistics {
    pub(crate) const COUNTERS: usize = 7;

    pub(crate) fn from_counts(c: [u64; Self::COUNTERS]) -> Self {
        Self {
            vertices: c[0],
            primitives: c[1],
            vertex_invocations: c[2],
            clipping_invocations: c[3],
            clipping_primitives: c[4],
            fragment_invocations: c[5],
            compute_invocations: c[6],
        }
    }

    fn counts(self) -> [u64; Self::COUNTERS] {
        [
            self.vertices,
            self.primitives,
            self.vertex_invocations,
            self.clipping_invocations,
            self.clipping_primitives,
            self.fragment_invocations,
            self.compute_invocations,
        ]
    }

    /// The counter of the stage that runs most: compute for a dispatch,
    /// else the fragment or the vertex shader, with its column name.
    pub fn dominant(&self) -> (u64, &'static str) {
        if self.compute_invocations > 0
            && self.compute_invocations >= self.fragment_invocations.max(self.vertex_invocations)
        {
            (self.compute_invocations, "cs")
        } else if self.fragment_invocations >= self.vertex_invocations {
            (self.fragment_invocations, "fs")
        } else {
            (self.vertex_invocations, "vs")
        }
    }
}

impl std::ops::AddAssign for PassStatistics {
    fn add_assign(&mut self, other: Self) {
        let (a, b) = (self.counts(), other.counts());
        *self = Self::from_counts(std::array::from_fn(|i| a[i].saturating_add(b[i])));
    }
}

/// The draws and dispatches of one pipeline in one pass of a frame.
#[derive(Clone, Debug, PartialEq)]
pub struct ShaderSample {
    /// The pass, baked order.
    pub pass: u32,
    /// The pipeline's name.
    pub label: Arc<str>,
    pub draws: u32,
    /// The sum of the draws' GPU times.
    pub ms: f32,
    pub statistics: PassStatistics,
}

/// One profiled frame as read back.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuFrame {
    /// GPU ms per pass, baked order.
    pub passes: Vec<f32>,
    /// Counters per pass, baked order; empty without
    /// `pipelineStatisticsQuery`.
    pub statistics: Vec<PassStatistics>,
    /// [`ProfileLevel::Draws`]: per pass and pipeline, ordered by both.
    pub shaders: Vec<ShaderSample>,
}

/// How far back the window reaches.
pub const WINDOW: Duration = Duration::from_secs(2);
/// The most frames the window keeps.
pub const WINDOW_FRAMES: usize = 240;

/// The profiled frames of the last [`WINDOW`], at most [`WINDOW_FRAMES`].
#[derive(Debug, Default)]
pub struct ProfileWindow {
    frames: VecDeque<(Instant, GpuFrame)>,
}

impl ProfileWindow {
    /// Add a frame read back at `at`, dropping the frames that fell out.
    pub fn push(&mut self, at: Instant, frame: GpuFrame) {
        self.frames.push_back((at, frame));
        while self.frames.len() > WINDOW_FRAMES {
            self.frames.pop_front();
        }
        while self
            .frames
            .front()
            .is_some_and(|(t, _)| at.saturating_duration_since(*t) > WINDOW)
        {
            self.frames.pop_front();
        }
    }

    /// Forget every frame (a rebake, a toggle).
    pub fn reset(&mut self) {
        self.frames.clear();
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// The window's medians and maxima; `names` are the baked passes'.
    /// A shader absent from a frame counts as 0 in it. `None` while empty.
    pub fn summary(&self, names: &[String]) -> Option<ProfileSummary> {
        let n = self.frames.len();
        let (first, last) = (self.frames.front()?.0, self.frames.back()?.0);
        let frames: Vec<&GpuFrame> = self.frames.iter().map(|(_, f)| f).collect();
        let statistics = frames.iter().any(|f| !f.statistics.is_empty());
        let mut passes: Vec<PassRow> = names
            .iter()
            .enumerate()
            .map(|(p, name)| {
                let times: Vec<f32> = frames.iter().map(|f| f.passes.get(p).copied().unwrap_or(0.0)).collect();
                let counters: Vec<PassStatistics> = frames
                    .iter()
                    .map(|f| f.statistics.get(p).copied().unwrap_or_default())
                    .collect();
                PassRow {
                    row: Row {
                        name: format!("pass/{name}"),
                        draws: None,
                        median_ms: median(&times),
                        max_ms: times.iter().copied().fold(0.0, f32::max),
                        statistics: statistics.then(|| median_statistics(&counters)),
                    },
                    shaders: Vec::new(),
                }
            })
            .collect();
        // Per (pass, pipeline): a value per frame, 0 where it drew nothing.
        type Series = (Vec<f32>, Vec<f32>, Vec<PassStatistics>);
        let mut shaders: BTreeMap<(u32, Arc<str>), Series> = BTreeMap::new();
        for (i, frame) in frames.iter().enumerate() {
            for s in &frame.shaders {
                let series = shaders
                    .entry((s.pass, s.label.clone()))
                    .or_insert_with(|| (vec![0.0; n], vec![0.0; n], vec![PassStatistics::default(); n]));
                series.0[i] += s.ms;
                series.1[i] += s.draws as f32;
                series.2[i] += s.statistics;
            }
        }
        for ((pass, label), (times, draws, counters)) in shaders {
            let Some(row) = passes.get_mut(pass as usize) else {
                continue;
            };
            row.shaders.push(Row {
                name: label.to_string(),
                draws: Some(median(&draws).round() as u32),
                median_ms: median(&times),
                max_ms: times.iter().copied().fold(0.0, f32::max),
                statistics: statistics.then(|| median_statistics(&counters)),
            });
        }
        let sums: Vec<f32> = frames.iter().map(|f| f.passes.iter().sum()).collect();
        let total_of_medians = passes.iter().map(|p| p.row.median_ms).sum();
        for pass in &mut passes {
            pass.shaders.sort_by(by_cost);
        }
        passes.sort_by(|a, b| by_cost(&a.row, &b.row));
        Some(ProfileSummary {
            frames: n,
            seconds: last.saturating_duration_since(first).as_secs_f32(),
            total_of_medians,
            median_of_sums: median(&sums),
            passes,
            queries: 0,
            unmeasured: 0,
        })
    }
}

/// Costliest first: by median, then max, then name.
fn by_cost(a: &Row, b: &Row) -> std::cmp::Ordering {
    b.median_ms
        .total_cmp(&a.median_ms)
        .then(b.max_ms.total_cmp(&a.max_ms))
        .then_with(|| a.name.cmp(&b.name))
}

/// The bench's median (`ae_bench::measure::summarise`): the sorted
/// samples' element at `round((n - 1) / 2)`.
fn median(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f32::total_cmp);
    sorted[((sorted.len() - 1) as f64 * 0.5).round() as usize]
}

/// Each counter's median.
fn median_statistics(samples: &[PassStatistics]) -> PassStatistics {
    if samples.is_empty() {
        return PassStatistics::default();
    }
    let counts: Vec<[u64; PassStatistics::COUNTERS]> = samples.iter().map(|s| s.counts()).collect();
    PassStatistics::from_counts(std::array::from_fn(|c| {
        let mut column: Vec<u64> = counts.iter().map(|k| k[c]).collect();
        column.sort_unstable();
        column[((column.len() - 1) as f64 * 0.5).round() as usize]
    }))
}

/// One line of the table: a pass, or a shader under it.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// `pass/<name>` for a pass, the pipeline's name for a shader.
    pub name: String,
    /// Shaders: the median count of draws and dispatches a frame.
    pub draws: Option<u32>,
    pub median_ms: f32,
    pub max_ms: f32,
    /// Each counter's median; `None` without `pipelineStatisticsQuery`.
    pub statistics: Option<PassStatistics>,
}

/// A pass and its shaders, costliest first.
#[derive(Clone, Debug, PartialEq)]
pub struct PassRow {
    pub row: Row,
    pub shaders: Vec<Row>,
}

/// The window's summary.
#[derive(Clone, Debug, PartialEq)]
pub struct ProfileSummary {
    pub frames: usize,
    /// From the first frame's readback to the last's.
    pub seconds: f32,
    /// `gpu_total` as the bench records it: the sum of the passes' medians.
    pub total_of_medians: f32,
    /// The median of each frame's sum.
    pub median_of_sums: f32,
    /// Costliest first.
    pub passes: Vec<PassRow>,
    /// Queries the last profiled frame wrote (timestamps and statistics).
    pub queries: u32,
    /// Spans of the last frame the draw pools had no room for (they grow
    /// for the next frames).
    pub unmeasured: u32,
}

/// A column of the table after the name: its title, width and cell.
/// Add a column by adding an entry to [`COLUMNS`].
pub struct Column {
    pub title: &'static str,
    pub width: usize,
    pub cell: fn(&Row, &ProfileSummary) -> String,
}

/// A count in at most 7 characters (`-` for none).
fn count(value: u64) -> String {
    match value {
        0 => "-".into(),
        v if v < 10_000 => v.to_string(),
        v if v < 1_000_000 => format!("{:.1}k", v as f64 / 1e3),
        v if v < 1_000_000_000 => format!("{:.2}M", v as f64 / 1e6),
        v => format!("{:.2}G", v as f64 / 1e9),
    }
}

/// A ratio in at most 6 characters: four significant digits below 1,000.
fn short(value: f64) -> String {
    match value {
        v if v < 10.0 => format!("{v:.3}"),
        v if v < 100.0 => format!("{v:.2}"),
        v if v < 1_000.0 => format!("{v:.1}"),
        v if v < 1e6 => format!("{v:.0}"),
        v => format!("{:.1}M", v / 1e6),
    }
}

fn counter(row: &Row, pick: fn(&PassStatistics) -> u64) -> String {
    row.statistics.as_ref().map_or_else(|| "-".into(), |s| count(pick(s)))
}

pub const COLUMNS: &[Column] = &[
    Column {
        title: "median ms",
        width: 9,
        cell: |r, _| format!("{:.3}", r.median_ms),
    },
    Column {
        title: "max ms",
        width: 8,
        cell: |r, _| format!("{:.3}", r.max_ms),
    },
    Column {
        title: "frame",
        width: 6,
        cell: |r, s| {
            if s.total_of_medians > 0.0 {
                format!("{:.1}%", 100.0 * r.median_ms / s.total_of_medians)
            } else {
                "-".into()
            }
        },
    },
    Column {
        title: "draws",
        width: 6,
        cell: |r, _| r.draws.map_or_else(String::new, |d| d.to_string()),
    },
    Column {
        title: "ia verts",
        width: 8,
        cell: |r, _| counter(r, |s| s.vertices),
    },
    Column {
        title: "ia prims",
        width: 8,
        cell: |r, _| counter(r, |s| s.primitives),
    },
    Column {
        title: "vs inv",
        width: 8,
        cell: |r, _| counter(r, |s| s.vertex_invocations),
    },
    Column {
        title: "clip out",
        width: 8,
        cell: |r, _| counter(r, |s| s.clipping_primitives),
    },
    Column {
        title: "fs inv",
        width: 8,
        cell: |r, _| counter(r, |s| s.fragment_invocations),
    },
    Column {
        title: "cs inv",
        width: 8,
        cell: |r, _| counter(r, |s| s.compute_invocations),
    },
    Column {
        title: "ns/inv",
        width: 10,
        cell: |r, _| match r.statistics.map(|s| s.dominant()) {
            Some((invocations, stage)) if invocations > 0 => {
                format!("{} {stage}", short(r.median_ms as f64 * 1e6 / invocations as f64))
            }
            _ => "-".into(),
        },
    },
];

/// A pass rounds to `0.000` ms in the table and no shader of it shows.
fn folded(pass: &PassRow) -> bool {
    pass.row.median_ms < 0.0005 && pass.shaders.iter().all(|s| s.median_ms < 0.0005)
}

impl ProfileSummary {
    /// `GPU 4.83 ms: water 1.20, terrain 0.90, units 0.70`: the sum of
    /// the medians and the three costliest passes.
    pub fn title(&self) -> String {
        let top: Vec<String> = self
            .passes
            .iter()
            .take(3)
            .map(|p| format!("{} {:.2}", p.row.name.trim_start_matches("pass/"), p.row.median_ms))
            .collect();
        format!("GPU {:.2} ms: {}", self.total_of_medians, top.join(", "))
    }

    /// The table under `header` (lines printed first): the totals, then
    /// each pass costliest first with its shaders indented under it, the
    /// passes at 0.000 ms folded into one line at the end.
    pub fn table(&self, header: &[String]) -> String {
        let mut out = String::new();
        for line in header {
            let _ = writeln!(out, "{line}");
        }
        let _ = writeln!(
            out,
            "gpu_total {:.3} ms (sum of the medians), {:.3} ms (median of the frames' sums)",
            self.total_of_medians, self.median_of_sums
        );
        let (shown, zero): (Vec<&PassRow>, Vec<&PassRow>) = self.passes.iter().partition(|p| !folded(p));
        let name_width = shown
            .iter()
            .flat_map(|p| std::iter::once(p.row.name.len() + 2).chain(p.shaders.iter().map(|s| s.name.len() + 4)))
            .max()
            .unwrap_or(4)
            .max(4);
        let mut line = format!("{:<name_width$}", "");
        for c in COLUMNS {
            let _ = write!(line, " {:>w$}", c.title, w = c.width);
        }
        let _ = writeln!(out, "{}", line.trim_end());
        let mut row_line = |indent: usize, row: &Row| {
            let mut line = format!("{:indent$}{:<w$}", "", row.name, w = name_width - indent);
            for c in COLUMNS {
                let _ = write!(line, " {:>w$}", (c.cell)(row, self), w = c.width);
            }
            let _ = writeln!(out, "{}", line.trim_end());
        };
        for pass in &shown {
            row_line(2, &pass.row);
            for shader in pass.shaders.iter().filter(|s| s.median_ms >= 0.0005 || s.max_ms > 0.0) {
                row_line(4, shader);
            }
        }
        if !zero.is_empty() {
            let names: Vec<&str> = zero.iter().map(|p| p.row.name.as_str()).collect();
            let _ = writeln!(
                out,
                "  {} passes at 0.000 ms (skipped or empty): {}",
                zero.len(),
                names.join(", ")
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(passes: &[f32], shaders: &[(u32, &str, u32, f32, u64)]) -> GpuFrame {
        let shaders: Vec<ShaderSample> = shaders
            .iter()
            .map(|&(pass, label, draws, ms, fragments)| ShaderSample {
                pass,
                label: label.into(),
                draws,
                ms,
                statistics: PassStatistics {
                    fragment_invocations: fragments,
                    ..Default::default()
                },
            })
            .collect();
        let mut statistics = vec![PassStatistics::default(); passes.len()];
        for s in &shaders {
            statistics[s.pass as usize] += s.statistics;
        }
        GpuFrame {
            passes: passes.to_vec(),
            statistics,
            shaders,
        }
    }

    fn names(n: &[&str]) -> Vec<String> {
        n.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_window_keeps_two_seconds_and_at_most_240_frames() {
        let t0 = Instant::now();
        let mut w = ProfileWindow::default();
        for i in 0..300 {
            w.push(t0 + Duration::from_millis(i), frame(&[1.0], &[]));
        }
        assert_eq!(w.len(), WINDOW_FRAMES);
        // 100 frames a second: only the last 2 s stay.
        let mut w = ProfileWindow::default();
        for i in 0..400u64 {
            w.push(t0 + Duration::from_millis(10 * i), frame(&[1.0], &[]));
        }
        assert_eq!(w.len(), 201);
        w.reset();
        assert!(w.is_empty());
        assert!(w.summary(&names(&["a"])).is_none());
    }

    #[test]
    fn medians_maxima_totals_and_order() {
        let t0 = Instant::now();
        let mut w = ProfileWindow::default();
        // Pass b spikes in one frame: its max shows it, its median does not.
        for (i, (a, b)) in [(1.0, 0.5), (1.2, 0.5), (1.1, 3.0), (1.0, 0.6), (0.9, 0.5)]
            .iter()
            .enumerate()
        {
            w.push(t0 + Duration::from_millis(i as u64), frame(&[*a, *b, 0.0], &[]));
        }
        let s = w.summary(&names(&["a", "b", "skipped"])).unwrap();
        assert_eq!(s.frames, 5);
        let rows: Vec<(&str, f32, f32)> = s
            .passes
            .iter()
            .map(|p| (p.row.name.as_str(), p.row.median_ms, p.row.max_ms))
            .collect();
        assert_eq!(
            rows,
            [("pass/a", 1.0, 1.2), ("pass/b", 0.5, 3.0), ("pass/skipped", 0.0, 0.0)]
        );
        assert_eq!(s.total_of_medians, 1.5);
        // Sums 1.5, 1.7, 4.1, 1.6, 1.4: their median is 1.6.
        assert_eq!(s.median_of_sums, 1.6);
        assert_eq!(s.title(), "GPU 1.50 ms: a 1.00, b 0.50, skipped 0.00");
    }

    #[test]
    fn shaders_aggregate_per_pass_and_pipeline_absent_counts_zero() {
        let t0 = Instant::now();
        let mut w = ProfileWindow::default();
        // `units` draws twice in pass 0 in each frame (one sample each);
        // `sparks` only in the first frame of three.
        w.push(
            t0,
            frame(
                &[2.0, 0.1],
                &[
                    (0, "units", 2, 1.5, 4_000_000),
                    (0, "sparks", 1, 0.3, 10),
                    (1, "encode", 1, 0.1, 100),
                ],
            ),
        );
        for i in 1..3 {
            w.push(
                t0 + Duration::from_millis(i),
                frame(
                    &[1.6, 0.1],
                    &[(0, "units", 2, 1.5, 4_000_000), (1, "encode", 1, 0.1, 100)],
                ),
            );
        }
        let s = w.summary(&names(&["scene", "tail"])).unwrap();
        let scene = &s.passes[0];
        assert_eq!(scene.row.name, "pass/scene");
        let shaders: Vec<(&str, Option<u32>, f32, f32)> = scene
            .shaders
            .iter()
            .map(|r| (r.name.as_str(), r.draws, r.median_ms, r.max_ms))
            .collect();
        assert_eq!(shaders, [("units", Some(2), 1.5, 1.5), ("sparks", Some(0), 0.0, 0.3)]);
        assert_eq!(scene.row.statistics.unwrap().fragment_invocations, 4_000_000);
        assert_eq!(scene.shaders[0].statistics.unwrap().dominant(), (4_000_000, "fs"));
    }

    #[test]
    fn the_table_sorts_indents_derives_and_folds() {
        let t0 = Instant::now();
        let mut w = ProfileWindow::default();
        w.push(
            t0,
            frame(
                &[0.0, 0.5, 2.0, 0.0],
                &[
                    (2, "terrain", 4, 1.2, 2_400_000),
                    (2, "units", 1, 0.8, 800_000),
                    (1, "encode", 1, 0.5, 1_000_000),
                ],
            ),
        );
        let mut s = w.summary(&names(&["idle", "tail", "scene", "off"])).unwrap();
        s.queries = 12;
        let table = s.table(&["header".to_string()]);
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines[0], "header");
        assert_eq!(
            lines[1],
            "gpu_total 2.500 ms (sum of the medians), 2.500 ms (median of the frames' sums)"
        );
        assert!(
            lines[2].contains("median ms") && lines[2].contains("ns/inv"),
            "{}",
            lines[2]
        );
        assert!(lines[3].starts_with("  pass/scene "), "{}", lines[3]);
        assert!(lines[3].contains("80.0%"), "{}", lines[3]);
        assert!(lines[4].starts_with("    terrain "), "{}", lines[4]);
        // 1.2 ms over 2.4M fragments: 0.5 ns each; 4 draws.
        assert!(lines[4].contains("0.500 fs") && lines[4].contains(" 4 ") && lines[4].contains("2.40M"));
        assert!(lines[5].starts_with("    units "), "{}", lines[5]);
        assert!(lines[6].starts_with("  pass/tail "), "{}", lines[6]);
        assert!(lines[7].starts_with("    encode "), "{}", lines[7]);
        assert_eq!(
            lines[8],
            "  2 passes at 0.000 ms (skipped or empty): pass/idle, pass/off"
        );
        assert_eq!(lines.len(), 9);
        // Every row's cells line up under the header's columns.
        let width = lines[2].len();
        for line in &lines[3..8] {
            assert_eq!(line.len(), width, "{line:?}");
        }
    }

    #[test]
    fn counts_stay_short() {
        assert_eq!(count(0), "-");
        assert_eq!(count(9_999), "9999");
        assert_eq!(count(12_345), "12.3k");
        assert_eq!(count(2_400_000), "2.40M");
        assert_eq!(count(3_000_000_000), "3.00G");
        assert_eq!(short(0.5), "0.500");
        assert_eq!(short(165.647), "165.6");
        assert_eq!(short(19_455.999), "19456");
        assert_eq!(short(2.5e6), "2.5M");
    }
}
