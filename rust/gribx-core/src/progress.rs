//! Zero-dependency pure-Rust progress reporter for streaming GRIB writes and compression.

use std::env;
use std::io::{self, IsTerminal, Write};
use std::time::{Duration, Instant};

const BAR_WIDTH: usize = 24;
const DEFAULT_THROTTLE: Duration = Duration::from_millis(100);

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

/// Pure-Rust, zero-GIL stderr progress reporter with 24-cell block bar and TTY-only ANSI styling.
pub struct ProgressReporter {
    label: &'static str,
    compression_name: &'static str,
    total_messages: Option<usize>,
    start: Instant,
    last_draw: Option<Instant>,
    throttle: Duration,
    use_color: bool,
    use_unicode: bool,
    finished: bool,
}

impl ProgressReporter {
    /// Construct a stderr progress reporter using environment-detected TTY, color, and Unicode settings.
    pub fn new(
        label: &'static str,
        compression_name: &'static str,
        total_messages: Option<usize>,
    ) -> Self {
        let is_tty = io::stderr().is_terminal();
        let use_color = is_tty && env::var_os("NO_COLOR").is_none();
        let use_unicode = detect_unicode_locale();
        Self::with_options(
            label,
            compression_name,
            total_messages,
            use_color,
            use_unicode,
            DEFAULT_THROTTLE,
        )
    }

    /// Construct a progress reporter with explicit formatting and throttling options.
    pub fn with_options(
        label: &'static str,
        compression_name: &'static str,
        total_messages: Option<usize>,
        use_color: bool,
        use_unicode: bool,
        throttle: Duration,
    ) -> Self {
        Self {
            label,
            compression_name,
            total_messages,
            start: Instant::now(),
            last_draw: None,
            throttle,
            use_color,
            use_unicode,
            finished: false,
        }
    }

    /// Elapsed seconds since reporter creation.
    #[inline]
    pub fn elapsed_s(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    /// Format one single-line progress status string for `snap`.
    pub fn format_line(&self, snap: &WriteProgress) -> String {
        let (filled, msg_part) = match snap.messages_total.or(self.total_messages) {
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
                let f = ((frac * BAR_WIDTH as f64).round() as usize).min(BAR_WIDTH);
                let pct = frac * 100.0;
                (f, format!("{}/{total} msg ({pct:.1}%)", snap.messages_done))
            }
            None => (BAR_WIDTH, format!("{} msg", snap.messages_done)),
        };

        let (fill_ch, empty_ch) = if self.use_unicode {
            ('\u{2588}', '\u{2591}')
        } else {
            ('#', '-')
        };
        let mut bar_inner = String::with_capacity(BAR_WIDTH * 3);
        for _ in 0..filled {
            bar_inner.push(fill_ch);
        }
        for _ in filled..BAR_WIDTH {
            bar_inner.push(empty_ch);
        }

        let bar_str = if self.use_color {
            format!("\x1b[96m[{bar_inner}]\x1b[0m")
        } else {
            format!("[{bar_inner}]")
        };

        let raw_str = format_iec_bytes(snap.raw_bytes);
        let size_part = if self.compression_name != "none" {
            let comp_str = format_iec_bytes(snap.compressed_bytes);
            let ratio = if snap.compressed_bytes > 0 {
                snap.raw_bytes as f64 / snap.compressed_bytes as f64
            } else {
                1.0
            };
            format!(
                "raw {raw_str} -> {} {comp_str} ({ratio:.2}x)",
                self.compression_name
            )
        } else {
            format!("raw {raw_str}")
        };

        let rate_mib = if snap.elapsed_s > 0.0 {
            (snap.raw_bytes as f64 / (1024.0 * 1024.0)) / snap.elapsed_s
        } else {
            0.0
        };
        let rate_raw = format!("{rate_mib:.1} MiB/s");
        let rate_str = if self.use_color {
            format!("\x1b[92m{rate_raw}\x1b[0m")
        } else {
            rate_raw
        };

        let eta_raw = if snap.done {
            "ETA=done".to_string()
        } else if let Some(total) = snap.messages_total.or(self.total_messages) {
            if snap.messages_done == 0 || snap.elapsed_s <= 0.0 {
                "ETA=--:--".to_string()
            } else {
                let rem = total.saturating_sub(snap.messages_done);
                let eta_s = snap.elapsed_s * (rem as f64 / snap.messages_done as f64);
                format!("ETA={}", format_duration(eta_s))
            }
        } else {
            format!("elapsed={}", format_duration(snap.elapsed_s))
        };
        let eta_str = if self.use_color {
            format!("\x1b[93m{eta_raw}\x1b[0m")
        } else {
            eta_raw
        };

        format!(
            "  {:<5}  {bar_str} {msg_part} | {size_part} | {rate_str} | {eta_str}",
            self.label
        )
    }

    /// Throttled update writing directly to `stderr`.
    pub fn update(&mut self, messages_done: usize, raw_bytes: u64, compressed_bytes: u64) {
        let mut err = io::stderr().lock();
        let _ = self.emit_to(&mut err, messages_done, raw_bytes, compressed_bytes, false);
    }

    /// Emit guaranteed final `ETA=done` line with trailing newline to `stderr`.
    pub fn finish(&mut self, messages_done: usize, raw_bytes: u64, compressed_bytes: u64) {
        if self.finished {
            return;
        }
        let mut err = io::stderr().lock();
        let _ = self.emit_to(&mut err, messages_done, raw_bytes, compressed_bytes, true);
    }

    /// Emit progress to an arbitrary writer `out`, honoring throttling when `done == false`.
    pub fn emit_to<W: Write>(
        &mut self,
        out: &mut W,
        messages_done: usize,
        raw_bytes: u64,
        compressed_bytes: u64,
        done: bool,
    ) -> io::Result<()> {
        if self.finished {
            return Ok(());
        }
        let now = Instant::now();
        if !done
            && self
                .last_draw
                .is_some_and(|prev| now.duration_since(prev) < self.throttle)
        {
            return Ok(());
        }
        self.last_draw = Some(now);
        let snap = WriteProgress {
            messages_done,
            messages_total: self.total_messages,
            raw_bytes,
            compressed_bytes,
            elapsed_s: now.duration_since(self.start).as_secs_f64(),
            done,
        };
        let line = self.format_line(&snap);
        if done {
            self.finished = true;
            write!(out, "\r{line}\n")?;
        } else {
            write!(out, "\r{line}")?;
        }
        out.flush()
    }
}

impl Drop for ProgressReporter {
    fn drop(&mut self) {
        if !self.finished && self.last_draw.is_some() {
            let mut err = io::stderr().lock();
            let _ = writeln!(err);
            let _ = err.flush();
            self.finished = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut buf = Vec::new();
        // First update emits
        rep.emit_to(&mut buf, 1, 1024, 1024, false).unwrap();
        let len_after_first = buf.len();
        assert!(len_after_first > 0);
        // Immediate second update is throttled
        rep.emit_to(&mut buf, 2, 2048, 2048, false).unwrap();
        assert_eq!(buf.len(), len_after_first);
        // Final update always emits with ETA=done\n
        rep.emit_to(&mut buf, 10, 10240, 10240, true).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.ends_with("ETA=done\n"));
        // Subsequent updates after finish are ignored
        let mut buf2 = Vec::new();
        rep.emit_to(&mut buf2, 10, 10240, 10240, true).unwrap();
        assert!(buf2.is_empty());
    }
}
