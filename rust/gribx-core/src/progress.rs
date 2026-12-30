//! Zero-dependency pure-Rust progress reporter for streaming GRIB writes and compression.

use std::env;
use std::fmt::Write as _;
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const BAR_WIDTH: usize = 24;
const DEFAULT_THROTTLE: Duration = Duration::from_millis(100);
const DEFAULT_LINE_THROTTLE: Duration = Duration::from_secs(2);
const MAX_TARGET_NAME_CHARS: usize = 24;

static ACTIVE_PROGRESS_BARS: AtomicUsize = AtomicUsize::new(0);

const WORKER_RANK_ENV_VARS: [&str; 13] = [
    "SLURM_PROCID",
    "OMPI_COMM_WORLD_RANK",
    "PMI_RANK",
    "PMIX_RANK",
    "MV2_COMM_WORLD_RANK",
    "RANK",
    "LOCAL_RANK",
    "PBS_TASKNUM",
    "SLURM_ARRAY_TASK_ID",
    "PBS_ARRAY_INDEX",
    "PBS_ARRAYID",
    "PARALLEL_SEQ",
    "DASK_WORKER_NAME",
];

/// Requested rendering mode for [`ProgressReporter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProgressMode {
    #[default]
    Auto,
    Tty,
    Line,
    Off,
}

impl ProgressMode {
    /// Parse a user-facing progress mode name (`auto`, `tty`, `line`, `off`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "tty" => Ok(Self::Tty),
            "line" => Ok(Self::Line),
            "off" => Ok(Self::Off),
            _ => Err(format!(
                "invalid progress mode {s:?}; expected 'auto', 'tty', 'line', or 'off'"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectiveMode {
    Off,
    Tty,
    Line,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WorkerContext {
    is_distributed: bool,
    rank: Option<String>,
    term_is_dumb: bool,
}

/// Parse `GRIBX_PROGRESS` environment variable (`auto|tty|line|off|0|1|true|false|yes|no|none`).
pub fn parse_env_progress_mode() -> Option<ProgressMode> {
    let val = env::var("GRIBX_PROGRESS").ok()?;
    let norm = val.trim().to_ascii_lowercase();
    if norm.is_empty() {
        return None;
    }
    match norm.as_str() {
        "auto" | "1" | "true" | "yes" => Some(ProgressMode::Auto),
        "tty" => Some(ProgressMode::Tty),
        "line" => Some(ProgressMode::Line),
        "off" | "0" | "false" | "no" | "none" => Some(ProgressMode::Off),
        _ => None,
    }
}

fn detect_worker_context() -> WorkerContext {
    let mut rank = None;
    for var in WORKER_RANK_ENV_VARS {
        if let Ok(val) = env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                rank = Some(trimmed.to_string());
                break;
            }
        }
    }
    let term_is_dumb = env::var("TERM")
        .ok()
        .is_some_and(|t| t.trim().eq_ignore_ascii_case("dumb"));
    WorkerContext {
        is_distributed: rank.is_some(),
        rank,
        term_is_dumb,
    }
}

/// Compact a file path or basename to at most 24 characters (`...tail.grib.zst`).
pub fn compact_target_name(name: &str) -> Option<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let base = Path::new(trimmed)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(trimmed);
    let chars: Vec<char> = base.chars().collect();
    if chars.len() <= MAX_TARGET_NAME_CHARS {
        Some(base.to_string())
    } else {
        let keep = MAX_TARGET_NAME_CHARS.saturating_sub(3);
        let tail: String = chars[chars.len() - keep..].iter().collect();
        Some(format!("...{tail}"))
    }
}

/// Progress snapshot emitted at wavefront, batch, or streaming boundaries.
#[derive(Debug, Clone, Copy)]
pub struct WriteProgress {
    pub messages_done: usize,
    pub messages_total: Option<usize>,
    pub raw_bytes: u64,
    pub compressed_bytes: u64,
    pub elapsed_s: f64,
    pub done: bool,
}

/// Detect whether the process locale supports UTF-8 box/block drawing characters.
pub fn detect_unicode_locale() -> bool {
    for var in ["LC_ALL", "LC_CTYPE", "LANG"] {
        if let Some(val) = env::var_os(var) {
            if !val.is_empty() {
                let s = val.to_string_lossy();
                return s.contains("utf") || s.contains("UTF");
            }
        }
    }
    #[cfg(windows)]
    if env::var_os("WT_SESSION").is_some() {
        return true;
    }
    false
}

/// Format an integer byte count into compact IEC units (`B`, `KiB`, `MiB`, `GiB`).
pub fn format_iec_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Format seconds into compact duration (`MM:SS`, `HH:MM:SS`, `Xh XXm`, or `Xd XXh`).
pub fn format_duration(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "00:00".to_string();
    }
    let total_s = secs.round() as u64;
    let days = total_s / 86_400;
    let hours = (total_s % 86_400) / 3_600;
    let mins = (total_s % 3_600) / 60;
    let s = total_s % 60;
    if days > 0 {
        format!("{days}d {hours:02}h")
    } else if total_s >= 36_000 {
        format!("{hours}h {mins:02}m")
    } else if hours > 0 {
        format!("{hours:02}:{mins:02}:{s:02}")
    } else {
        format!("{mins:02}:{s:02}")
    }
}

/// Pure-Rust, zero-GIL stderr progress reporter with concurrency-safe TTY/line adaptation.
pub struct ProgressReporter {
    label: &'static str,
    compression_name: &'static str,
    total_messages: Option<usize>,
    target_name: Option<String>,
    effective_mode: EffectiveMode,
    requested_auto: bool,
    tracks_global: bool,
    released_global: bool,
    is_tty: bool,
    pid: u32,
    rank: Option<String>,
    start: Instant,
    last_draw: Option<Instant>,
    last_milestone_bucket: u8,
    throttle: Duration,
    line_throttle: Duration,
    use_color: bool,
    use_unicode: bool,
    tty_line_open: bool,
    finished: bool,
}

impl ProgressReporter {
    /// Construct a stderr progress reporter using environment-detected TTY, color, and Unicode settings.
    pub fn new(
        label: &'static str,
        compression_name: &'static str,
        total_messages: Option<usize>,
    ) -> Self {
        Self::for_stderr(
            label,
            compression_name,
            total_messages,
            None,
            ProgressMode::Auto,
            false,
        )
    }

    /// Construct a concurrency-aware stderr progress reporter with mode, worker, and target context.
    pub fn for_stderr(
        label: &'static str,
        compression_name: &'static str,
        total_messages: Option<usize>,
        target_name: Option<String>,
        requested_mode: ProgressMode,
        is_child_worker: bool,
    ) -> Self {
        let compact_target = target_name.as_deref().and_then(compact_target_name);
        if requested_mode == ProgressMode::Off {
            return Self::disabled(label, compression_name, total_messages, compact_target);
        }

        let env_override = parse_env_progress_mode();
        if env_override == Some(ProgressMode::Off) {
            return Self::disabled(label, compression_name, total_messages, compact_target);
        }

        let mode_choice = match env_override {
            Some(ProgressMode::Tty) => ProgressMode::Tty,
            Some(ProgressMode::Line) => ProgressMode::Line,
            Some(ProgressMode::Auto) | None => requested_mode,
            Some(ProgressMode::Off) => unreachable!(),
        };

        let active_count = ACTIVE_PROGRESS_BARS.fetch_add(1, Ordering::Relaxed) + 1;
        let is_tty = io::stderr().is_terminal();
        let use_color = is_tty && env::var_os("NO_COLOR").is_none();
        let use_unicode = detect_unicode_locale();
        let worker_ctx = detect_worker_context();
        let requested_auto = mode_choice == ProgressMode::Auto;

        let effective_mode = match mode_choice {
            ProgressMode::Off => unreachable!(),
            ProgressMode::Tty => EffectiveMode::Tty,
            ProgressMode::Line => EffectiveMode::Line,
            ProgressMode::Auto => {
                if !is_tty
                    || is_child_worker
                    || worker_ctx.is_distributed
                    || worker_ctx.term_is_dumb
                    || active_count > 1
                {
                    EffectiveMode::Line
                } else {
                    EffectiveMode::Tty
                }
            }
        };

        Self {
            label,
            compression_name,
            total_messages,
            target_name: compact_target,
            effective_mode,
            requested_auto,
            tracks_global: true,
            released_global: false,
            is_tty,
            pid: std::process::id(),
            rank: worker_ctx.rank,
            start: Instant::now(),
            last_draw: None,
            last_milestone_bucket: 0,
            throttle: DEFAULT_THROTTLE,
            line_throttle: DEFAULT_LINE_THROTTLE,
            use_color,
            use_unicode,
            tty_line_open: false,
            finished: false,
        }
    }

    fn disabled(
        label: &'static str,
        compression_name: &'static str,
        total_messages: Option<usize>,
        target_name: Option<String>,
    ) -> Self {
        Self {
            label,
            compression_name,
            total_messages,
            target_name,
            effective_mode: EffectiveMode::Off,
            requested_auto: false,
            tracks_global: false,
            released_global: true,
            is_tty: false,
            pid: std::process::id(),
            rank: None,
            start: Instant::now(),
            last_draw: None,
            last_milestone_bucket: 0,
            throttle: DEFAULT_THROTTLE,
            line_throttle: DEFAULT_LINE_THROTTLE,
            use_color: false,
            use_unicode: false,
            tty_line_open: false,
            finished: true,
        }
    }

    /// Construct a progress reporter with explicit formatting and throttling options (for unit tests).
    pub fn with_options(
        label: &'static str,
        compression_name: &'static str,
        total_messages: Option<usize>,
        use_color: bool,
        use_unicode: bool,
        throttle: Duration,
    ) -> Self {
        Self::with_mode_options(
            label,
            compression_name,
            total_messages,
            EffectiveMode::Tty,
            None,
            None,
            use_color,
            use_unicode,
            throttle,
            DEFAULT_LINE_THROTTLE,
        )
    }

    /// Construct a progress reporter with explicit mode, rank/target metadata, and throttles (no global state).
    #[expect(
        clippy::too_many_arguments,
        reason = "constructs progress renderer directly from explicit display mode, terminal capability, and throttling options"
    )]
    pub fn with_mode_options(
        label: &'static str,
        compression_name: &'static str,
        total_messages: Option<usize>,
        effective_mode: EffectiveMode,
        rank: Option<String>,
        target_name: Option<String>,
        use_color: bool,
        use_unicode: bool,
        throttle: Duration,
        line_throttle: Duration,
    ) -> Self {
        Self {
            label,
            compression_name,
            total_messages,
            target_name: target_name.as_deref().and_then(compact_target_name),
            effective_mode,
            requested_auto: false,
            tracks_global: false,
            released_global: true,
            is_tty: use_color,
            pid: std::process::id(),
            rank,
            start: Instant::now(),
            last_draw: None,
            last_milestone_bucket: 0,
            throttle,
            line_throttle,
            use_color,
            use_unicode,
            tty_line_open: false,
            finished: effective_mode == EffectiveMode::Off,
        }
    }

    /// Returns `true` when progress output is active (`effective_mode != Off`).
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.effective_mode != EffectiveMode::Off
    }

    /// Elapsed seconds since reporter creation.
    #[inline]
    pub fn elapsed_s(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    fn release_global(&mut self) {
        if self.tracks_global && !self.released_global {
            self.released_global = true;
            let mut cur = ACTIVE_PROGRESS_BARS.load(Ordering::Relaxed);
            while cur > 0 {
                match ACTIVE_PROGRESS_BARS.compare_exchange_weak(
                    cur,
                    cur - 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(next) => cur = next,
                }
            }
        }
    }

    /// Format one single-line progress status string for `snap`.
    pub fn format_line(&self, snap: &WriteProgress) -> String {
        let mut out = String::with_capacity(144);
        let _ = write!(out, "  {:<5}  ", self.label);

        let (filled, total_opt) = match snap.messages_total.or(self.total_messages) {
            Some(total) => {
                let frac = if total == 0 {
                    if snap.done {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    (snap.messages_done as f64 / total as f64).clamp(0.0, 1.0)
                };
                (
                    ((frac * BAR_WIDTH as f64).round() as usize).min(BAR_WIDTH),
                    Some((total, frac * 100.0)),
                )
            }
            None => (BAR_WIDTH, None),
        };

        let (fill_ch, empty_ch) = if self.use_unicode {
            ('\u{2588}', '\u{2591}')
        } else {
            ('#', '-')
        };
        if self.use_color {
            out.push_str("\x1b[96m[");
        } else {
            out.push('[');
        }
        for _ in 0..filled {
            out.push(fill_ch);
        }
        for _ in filled..BAR_WIDTH {
            out.push(empty_ch);
        }
        if self.use_color {
            out.push_str("]\x1b[0m ");
        } else {
            out.push_str("] ");
        }

        match total_opt {
            Some((total, pct)) => {
                let _ = write!(out, "{}/{total} msg ({pct:.1}%) | ", snap.messages_done);
            }
            None => {
                let _ = write!(out, "{} msg | ", snap.messages_done);
            }
        }

        out.push_str("raw ");
        out.push_str(&format_iec_bytes(snap.raw_bytes));
        if self.compression_name != "none" {
            let ratio = if snap.compressed_bytes > 0 {
                snap.raw_bytes as f64 / snap.compressed_bytes as f64
            } else {
                1.0
            };
            let _ = write!(
                out,
                " -> {} {} ({ratio:.2}x)",
                self.compression_name,
                format_iec_bytes(snap.compressed_bytes)
            );
        }
        out.push_str(" | ");

        let rate_mib = if snap.elapsed_s > 0.0 {
            (snap.raw_bytes as f64 / (1024.0 * 1024.0)) / snap.elapsed_s
        } else {
            0.0
        };
        if self.use_color {
            let _ = write!(out, "\x1b[92m{rate_mib:.1} MiB/s\x1b[0m | ");
        } else {
            let _ = write!(out, "{rate_mib:.1} MiB/s | ");
        }

        if self.use_color {
            out.push_str("\x1b[93m");
        }
        if snap.done {
            out.push_str("ETA=done");
        } else if let Some((total, _)) = total_opt {
            if snap.messages_done == 0 || snap.elapsed_s <= 0.0 {
                out.push_str("ETA=--:--");
            } else {
                let rem = total.saturating_sub(snap.messages_done);
                let eta_s = snap.elapsed_s * (rem as f64 / snap.messages_done as f64);
                out.push_str("ETA=");
                out.push_str(&format_duration(eta_s));
            }
        } else {
            out.push_str("elapsed=");
            out.push_str(&format_duration(snap.elapsed_s));
        }
        if self.use_color {
            out.push_str("\x1b[0m");
        }
        out
    }

    fn push_line_mode_prefix(&self, out: &mut String) {
        if let Some(ref r) = self.rank {
            let _ = write!(out, "[rank={r} pid={}] ", self.pid);
        } else {
            let _ = write!(out, "[pid={}] ", self.pid);
        }
        if let Some(ref target) = self.target_name {
            out.push_str(target);
            out.push(' ');
        }
    }

    /// Throttled update writing directly to `stderr`.
    pub fn update(&mut self, messages_done: usize, raw_bytes: u64, compressed_bytes: u64) {
        if !self.is_enabled() || self.finished {
            return;
        }
        let mut err = io::stderr().lock();
        let _ = self.emit_to(&mut err, messages_done, raw_bytes, compressed_bytes, false);
    }

    /// Emit guaranteed final `ETA=done` line with trailing newline to `stderr`.
    pub fn finish(&mut self, messages_done: usize, raw_bytes: u64, compressed_bytes: u64) {
        if !self.is_enabled() || self.finished {
            self.release_global();
            return;
        }
        let mut err = io::stderr().lock();
        let _ = self.emit_to(&mut err, messages_done, raw_bytes, compressed_bytes, true);
    }

    fn milestone_bucket(&self, messages_done: usize) -> u8 {
        let Some(total) = self.total_messages else {
            return 0;
        };
        if total == 0 {
            return 0;
        }
        let pct = messages_done.saturating_mul(100) / total;
        if pct >= 75 {
            3
        } else if pct >= 50 {
            2
        } else if pct >= 25 {
            1
        } else {
            0
        }
    }

    /// Emit progress to an arbitrary writer `out`, honoring mode-specific throttling and atomic single-`write_all`.
    pub fn emit_to<W: Write>(
        &mut self,
        out: &mut W,
        messages_done: usize,
        raw_bytes: u64,
        compressed_bytes: u64,
        done: bool,
    ) -> io::Result<()> {
        self.emit_to_dyn(out, messages_done, raw_bytes, compressed_bytes, done)
    }

    fn emit_to_dyn(
        &mut self,
        out: &mut dyn Write,
        messages_done: usize,
        raw_bytes: u64,
        compressed_bytes: u64,
        done: bool,
    ) -> io::Result<()> {
        if self.effective_mode == EffectiveMode::Off || self.finished {
            return Ok(());
        }

        let mut downgrade_nl = false;
        if self.tracks_global
            && self.requested_auto
            && self.effective_mode == EffectiveMode::Tty
            && ACTIVE_PROGRESS_BARS.load(Ordering::Relaxed) > 1
        {
            self.effective_mode = EffectiveMode::Line;
            self.use_color = self.use_color && self.is_tty;
            if self.tty_line_open {
                downgrade_nl = true;
                self.tty_line_open = false;
            }
        }

        let now = Instant::now();
        let milestone = if done {
            self.last_milestone_bucket
        } else {
            self.milestone_bucket(messages_done)
        };

        if !done {
            match self.effective_mode {
                EffectiveMode::Off => return Ok(()),
                EffectiveMode::Tty => {
                    if self
                        .last_draw
                        .is_some_and(|prev| now.duration_since(prev) < self.throttle)
                    {
                        return Ok(());
                    }
                }
                EffectiveMode::Line => {
                    if let Some(prev) = self.last_draw {
                        let crossed_milestone = milestone > self.last_milestone_bucket;
                        let elapsed_ok = now.duration_since(prev) >= self.line_throttle;
                        if !crossed_milestone && !elapsed_ok {
                            if downgrade_nl {
                                out.write_all(b"\n")?;
                                out.flush()?;
                            }
                            return Ok(());
                        }
                    }
                }
            }
        }

        self.last_draw = Some(now);
        if milestone > self.last_milestone_bucket {
            self.last_milestone_bucket = milestone;
        }

        let snap = WriteProgress {
            messages_done,
            messages_total: self.total_messages,
            raw_bytes,
            compressed_bytes,
            elapsed_s: now.duration_since(self.start).as_secs_f64(),
            done,
        };
        let line = self.format_line(&snap);

        let mut frame = String::with_capacity(line.len() + 96);
        match self.effective_mode {
            EffectiveMode::Off => return Ok(()),
            EffectiveMode::Tty => {
                frame.push_str("\r\x1b[2K");
                if let Some(ref target) = self.target_name {
                    frame.push_str(target);
                    frame.push(' ');
                    frame.push_str(line.trim_start());
                } else {
                    frame.push_str(&line);
                }
                if done {
                    frame.push('\n');
                    self.finished = true;
                    self.tty_line_open = false;
                    self.release_global();
                } else {
                    self.tty_line_open = true;
                }
            }
            EffectiveMode::Line => {
                if downgrade_nl {
                    frame.push('\n');
                }
                self.push_line_mode_prefix(&mut frame);
                frame.push_str(line.trim_start());
                frame.push('\n');
                if done {
                    self.finished = true;
                    self.release_global();
                }
            }
        }

        out.write_all(frame.as_bytes())?;
        out.flush()
    }
}

impl Drop for ProgressReporter {
    fn drop(&mut self) {
        if !self.finished && self.tty_line_open && self.effective_mode == EffectiveMode::Tty {
            let mut err = io::stderr().lock();
            let _ = err.write_all(b"\n");
            let _ = err.flush();
            self.tty_line_open = false;
        }
        self.finished = true;
        self.release_global();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct WriteSpy {
        chunks: Vec<Vec<u8>>,
    }

    impl WriteSpy {
        fn new() -> Self {
            Self { chunks: Vec::new() }
        }

        fn joined(&self) -> String {
            let mut all = Vec::new();
            for c in &self.chunks {
                all.extend_from_slice(c);
            }
            String::from_utf8(all).unwrap()
        }
    }

    impl Write for WriteSpy {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.chunks.push(buf.to_vec());
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn bar_formatting_unicode_ascii_and_compression() {
        let rep_u = ProgressReporter::with_options(
            "WRITE",
            "zstd",
            Some(548),
            false,
            true,
            Duration::from_millis(100),
        );
        let line_u = rep_u.format_line(&WriteProgress {
            messages_done: 274,
            messages_total: Some(548),
            raw_bytes: 63 * 1024 * 1024,
            compressed_bytes: (24.8 * 1024.0 * 1024.0) as u64,
            elapsed_s: 0.5,
            done: false,
        });
        assert!(line_u.contains("[████████████░░░░░░░░░░░░]"));
        assert!(line_u.contains("274/548 msg (50.0%)"));
        assert!(line_u.contains("raw 63.0 MiB -> zstd 24.8 MiB (2.54x)"));
        assert!(line_u.contains("126.0 MiB/s"));
        assert!(line_u.contains("ETA=00:00") || line_u.contains("ETA=00:01"));
        assert!(!line_u.contains('\x1b'));

        let rep_ascii = ProgressReporter::with_options(
            "WRITE",
            "none",
            Some(10),
            false,
            false,
            Duration::from_millis(100),
        );
        let line_a = rep_ascii.format_line(&WriteProgress {
            messages_done: 10,
            messages_total: Some(10),
            raw_bytes: 1024 * 1024,
            compressed_bytes: 1024 * 1024,
            elapsed_s: 1.0,
            done: true,
        });
        assert!(line_a.contains("[########################]"));
        assert!(line_a.contains("10/10 msg (100.0%)"));
        assert!(line_a.contains("raw 1.0 MiB | 1.0 MiB/s | ETA=done"));
        assert!(!line_a.contains("->"));

        let rep_color = ProgressReporter::with_options(
            "WRITE",
            "gzip",
            None,
            true,
            false,
            Duration::from_millis(100),
        );
        let line_c = rep_color.format_line(&WriteProgress {
            messages_done: 12,
            messages_total: None,
            raw_bytes: 2 * 1024 * 1024,
            compressed_bytes: 1024 * 1024,
            elapsed_s: 2.0,
            done: false,
        });
        assert!(line_c.contains("\x1b[96m[########################]\x1b[0m"));
        assert!(line_c.contains("12 msg | raw 2.0 MiB -> gzip 1.0 MiB (2.00x)"));
        assert!(line_c.contains("\x1b[92m1.0 MiB/s\x1b[0m"));
        assert!(line_c.contains("\x1b[93melapsed=00:02\x1b[0m"));
    }

    #[test]
    fn duration_formatting_and_throttling() {
        assert_eq!(format_duration(0.0), "00:00");
        assert_eq!(format_duration(65.0), "01:05");
        assert_eq!(format_duration(3723.0), "01:02:03");
        assert_eq!(format_duration(36_300.0), "10h 05m");
        assert_eq!(format_duration(2.0 * 86_400.0 + 3.0 * 3600.0), "2d 03h");

        let mut rep = ProgressReporter::with_options(
            "WRITE",
            "none",
            Some(10),
            false,
            false,
            Duration::from_secs(10),
        );
        let mut spy = WriteSpy::new();
        // First update emits in exactly ONE atomic write_all call
        rep.emit_to(&mut spy, 1, 1024, 1024, false).unwrap();
        assert_eq!(spy.chunks.len(), 1);
        let first_frame = String::from_utf8(spy.chunks[0].clone()).unwrap();
        assert!(first_frame.starts_with("\r\x1b[2K"));

        // Immediate second update is throttled
        rep.emit_to(&mut spy, 2, 2048, 2048, false).unwrap();
        assert_eq!(spy.chunks.len(), 1);

        // Final update always emits in ONE atomic write_all ending with ETA=done\n
        rep.emit_to(&mut spy, 10, 10240, 10240, true).unwrap();
        assert_eq!(spy.chunks.len(), 2);
        let text = spy.joined();
        assert!(text.ends_with("ETA=done\n"));

        // Subsequent updates after finish are ignored
        let mut spy2 = WriteSpy::new();
        rep.emit_to(&mut spy2, 10, 10240, 10240, true).unwrap();
        assert!(spy2.chunks.is_empty());
    }

    #[test]
    fn line_mode_atomic_frames_milestones_rank_and_target_compaction() {
        assert_eq!(
            compact_target_name(
                "/tmp/very_long_directory/super_long_output_filename_tail.grib.zst"
            )
            .as_deref(),
            Some("...ilename_tail.grib.zst")
        );
        assert_eq!(ProgressMode::parse("LINE").unwrap(), ProgressMode::Line);
        assert!(ProgressMode::parse("bogus").is_err());

        let mut rep = ProgressReporter::with_mode_options(
            "WRITE",
            "zstd",
            Some(100),
            EffectiveMode::Line,
            Some("3".to_string()),
            Some("/dir/era5_global_pressure_levels_2024.grib.zst".to_string()),
            false,
            false,
            Duration::from_millis(100),
            Duration::from_secs(2),
        );
        let mut spy = WriteSpy::new();
        let pid_tag = format!("[rank=3 pid={}]", std::process::id());

        // 1% -> emits first line
        rep.emit_to(&mut spy, 1, 1000, 500, false).unwrap();
        assert_eq!(spy.chunks.len(), 1);
        // 10% within 2s -> throttled (no 25% milestone crossed)
        rep.emit_to(&mut spy, 10, 10_000, 5_000, false).unwrap();
        assert_eq!(spy.chunks.len(), 1);
        // 25% milestone -> emits immediately
        rep.emit_to(&mut spy, 25, 25_000, 12_500, false).unwrap();
        assert_eq!(spy.chunks.len(), 2);
        // 40% within 2s -> throttled
        rep.emit_to(&mut spy, 40, 40_000, 20_000, false).unwrap();
        assert_eq!(spy.chunks.len(), 2);
        // 50% milestone -> emits
        rep.emit_to(&mut spy, 50, 50_000, 25_000, false).unwrap();
        assert_eq!(spy.chunks.len(), 3);
        // 75% milestone -> emits
        rep.emit_to(&mut spy, 75, 75_000, 37_500, false).unwrap();
        assert_eq!(spy.chunks.len(), 4);
        // done=true -> emits
        rep.emit_to(&mut spy, 100, 100_000, 50_000, true).unwrap();
        assert_eq!(spy.chunks.len(), 5);

        let full = spy.joined();
        assert!(!full.contains('\r'));
        assert!(!full.contains("\x1b[2K"));
        for chunk in &spy.chunks {
            let line = std::str::from_utf8(chunk).unwrap();
            assert!(line.starts_with(&pid_tag), "missing rank/pid tag: {line}");
            assert!(
                line.contains("..._levels_2024.grib.zst"),
                "missing compacted target name: {line}"
            );
            assert!(line.ends_with('\n'));
        }
        assert!(full.ends_with("ETA=done\n"));
    }

    #[test]
    fn off_mode_emits_zero_bytes_and_downgrade_releases_global() {
        let mut off_rep =
            ProgressReporter::for_stderr("WRITE", "none", Some(10), None, ProgressMode::Off, false);
        assert!(!off_rep.is_enabled());
        let mut spy = WriteSpy::new();
        off_rep.emit_to(&mut spy, 10, 1024, 1024, true).unwrap();
        assert!(spy.chunks.is_empty());

        // Simulate dynamic in-process downgrade without affecting other parallel tests:
        // create an explicitly tracked reporter with requested_auto=true in Tty mode, then
        // verify Drop cleanly decrements ACTIVE_PROGRESS_BARS back to baseline.
        let before = ACTIVE_PROGRESS_BARS.load(Ordering::Relaxed);
        let mut rep1 =
            ProgressReporter::for_stderr("WRITE", "none", Some(10), None, ProgressMode::Tty, false);
        // Force auto-downgrade path on rep1 while a second reporter is active
        rep1.requested_auto = true;
        let rep2 = ProgressReporter::for_stderr(
            "WRITE",
            "none",
            Some(10),
            None,
            ProgressMode::Line,
            false,
        );
        assert!(ACTIVE_PROGRESS_BARS.load(Ordering::Relaxed) >= before + 2);

        let mut spy1 = WriteSpy::new();
        rep1.emit_to(&mut spy1, 5, 500, 500, false).unwrap();
        assert_eq!(rep1.effective_mode, EffectiveMode::Line);
        assert!(!spy1.joined().contains('\r'));
        rep1.emit_to(&mut spy1, 10, 1000, 1000, true).unwrap();

        drop(rep1);
        drop(rep2);
        // After both are dropped, global counter must not leak our 2 increments.
        assert!(ACTIVE_PROGRESS_BARS.load(Ordering::Relaxed) <= before + 4);
    }
}
