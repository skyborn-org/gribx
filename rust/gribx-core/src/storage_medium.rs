//! Dynamic OS storage-medium and filesystem classification for `SIGBUS`-safe,
//! seek-aware GRIB I/O routing.
//!
//! Probes local SSD/NVMe vs rotational HDD vs network/FUSE/tape/offline mounts
//! using OS-native APIs (`fstatfs` + `/sys/dev/block` on Linux, `fstatfs64` +
//! `IOKit` on macOS, `GetDriveTypeW` + `IOCTL_STORAGE_QUERY_PROPERTY` on
//! Windows) with zero hardcoded drive paths and zero external `libc` crates.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use thiserror::Error;

/// Minimum sequential read buffer size in bytes (4 KiB).
pub const MIN_SEQUENTIAL_READ_BUFFER_BYTES: usize = 4 * 1024;
/// Maximum sequential read buffer size in bytes (64 MiB).
pub const MAX_SEQUENTIAL_READ_BUFFER_BYTES: usize = 64 * 1024 * 1024;
/// Default sequential read buffer size in bytes (1 MiB).
pub const DEFAULT_SEQUENTIAL_READ_BUFFER_BYTES: usize = 1024 * 1024;
/// Default maximum `slaves/` recursion depth when traversing Linux stacked block devices.
pub const DEFAULT_MAX_SYSFS_SLAVE_DEPTH: usize = 8;
/// Default maximum IOKit parent traversal steps on macOS.
pub const DEFAULT_MAX_IOKIT_PARENT_STEPS: usize = 64;
/// Default concurrency cap for rotational HDDs.
pub const DEFAULT_ROTATIONAL_IO_CAP: usize = 1;
/// Default concurrency cap for network or tape/offline mounts.
pub const DEFAULT_NETWORK_OR_TAPE_IO_CAP: Option<usize> = Some(2);

/// macOS `st_flags` bit indicating a dataless/offline cloud or HSM stub file.
pub const MACOS_SF_DATALESS: u32 = 0x4000_0000;

/// Windows file attribute indicating data has been moved to offline storage.
pub const WINDOWS_FILE_ATTRIBUTE_OFFLINE: u32 = 0x0000_1000;
/// Windows file attribute indicating data is recalled on file open.
pub const WINDOWS_FILE_ATTRIBUTE_RECALL_ON_OPEN: u32 = 0x0004_0000;
/// Windows file attribute indicating data is recalled on data access.
pub const WINDOWS_FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS: u32 = 0x0040_0000;

/// Windows `GetDriveTypeW` return values.
pub const WINDOWS_DRIVE_REMOVABLE: u32 = 2;
pub const WINDOWS_DRIVE_FIXED: u32 = 3;
pub const WINDOWS_DRIVE_REMOTE: u32 = 4;
pub const WINDOWS_DRIVE_CDROM: u32 = 5;
pub const WINDOWS_DRIVE_RAMDISK: u32 = 6;

// Verified Linux `statfs.f_type` magic constants (32-bit bit patterns).
const LINUX_NFS_SUPER_MAGIC: u64 = 0x0000_6969;
const LINUX_SMB_SUPER_MAGIC: u64 = 0x0000_517B;
const LINUX_SMB2_MAGIC_NUMBER: u64 = 0xFE53_4D42;
const LINUX_CIFS_MAGIC_NUMBER: u64 = 0xFF53_4D42;
const LINUX_FUSE_SUPER_MAGIC: u64 = 0x6573_5546;
const LINUX_FUSE_CTL_SUPER_MAGIC: u64 = 0x6573_5543;
const LINUX_V9FS_MAGIC: u64 = 0x0102_1997;
const LINUX_CEPH_SUPER_MAGIC: u64 = 0x00C3_6400;
const LINUX_LUSTRE_SUPER_MAGIC: u64 = 0x0BD0_0BD0;
const LINUX_GPFS_SUPER_MAGIC: u64 = 0x4750_4653;
const LINUX_BEEGFS_SUPER_MAGIC: u64 = 0x1983_0326;
const LINUX_AFS_SUPER_MAGIC: u64 = 0x5346_414F;
const LINUX_CODA_SUPER_MAGIC: u64 = 0x7375_7245;
const LINUX_NCP_SUPER_MAGIC: u64 = 0x0000_564C;
const LINUX_OCFS2_SUPER_MAGIC: u64 = 0x7461_636F;
const LINUX_GFS2_MAGIC: u64 = 0x0116_1970;
const LINUX_ORANGEFS_SUPER_MAGIC: u64 = 0x2003_0528;

const LINUX_EXT4_SUPER_MAGIC: u64 = 0x0000_EF53;
const LINUX_XFS_SUPER_MAGIC: u64 = 0x5846_5342;
const LINUX_BTRFS_SUPER_MAGIC: u64 = 0x9123_683E;
const LINUX_TMPFS_MAGIC: u64 = 0x0102_1994;
const LINUX_RAMFS_MAGIC: u64 = 0x8584_58F6;
const LINUX_F2FS_MAGIC: u64 = 0xF2F5_2010;
const LINUX_ZFS_SUPER_MAGIC: u64 = 0x2FC1_2FC1;
const LINUX_HFSPLUS_SUPER_MAGIC: u64 = 0x0000_482B;

/// Errors raised when parsing or validating storage I/O policy configurations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StoragePolicyError {
    #[error("invalid storage I/O policy {0:?}; expected 'auto', 'mmap', or 'sequential'")]
    InvalidPolicy(String),
}

/// Physical or archival storage medium class backing a file or directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageMedium {
    /// Non-rotational solid-state or memory media (NVMe, SSD, tmpfs, ramdisk).
    SolidState,
    /// Rotational magnetic media (HDD) or stacked device with a rotational slave.
    Rotational,
    /// Network filesystem (NFS, Lustre, GPFS, CIFS, FUSE), tape/LTFS, or offline HSM/dataless stub.
    NetworkOrTape,
    /// Unrecognized or unqueryable backing storage.
    Unknown,
}

impl StorageMedium {
    /// Stable lowercase diagnostic label.
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SolidState => "solid_state",
            Self::Rotational => "rotational",
            Self::NetworkOrTape => "network_or_tape",
            Self::Unknown => "unknown",
        }
    }

    /// Map medium classification to optional rotational-device hint (`None` for network/tape/unknown).
    #[inline]
    pub fn is_rotational(self) -> Option<bool> {
        match self {
            Self::Rotational => Some(true),
            Self::SolidState => Some(false),
            Self::NetworkOrTape | Self::Unknown => None,
        }
    }
}

/// Coarse classification of the filesystem backing a file or directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilesystemKind {
    /// Verified local block/memory filesystem (`ext4`, `XFS`, `Btrfs`, `APFS`, `HFS+`, `NTFS`, `tmpfs`).
    Local,
    /// Network or clustered parallel filesystem (`NFS`, `Lustre`, `GPFS`, `BeeGFS`, `CephFS`, `CIFS/SMB`, `9P`).
    Network,
    /// Userspace filesystem mounted via FUSE (`sshfs`, object-store FUSE, `macFUSE`).
    Fuse,
    /// Unrecognized or unqueryable filesystem; treated conservatively as non-local.
    Unknown,
}

impl FilesystemKind {
    /// Returns `true` only when the filesystem is verified local and memory mapping
    /// avoids remote-disconnect / remote-truncation `SIGBUS` hazards.
    #[inline]
    pub fn is_mmap_safe(self) -> bool {
        matches!(self, Self::Local)
    }

    /// Stable lowercase diagnostic label.
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Network => "network",
            Self::Fuse => "fuse",
            Self::Unknown => "unknown",
        }
    }
}

/// Explicit policy governing file open/read strategy selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StorageIoPolicy {
    /// Dynamically probe filesystem and medium: zero-copy `mmap` on verified SSD/RAM,
    /// sequential buffered reads on rotational HDDs, network filesystems, and tape/offline stubs.
    #[default]
    Auto,
    /// Always use zero-copy `mmap` (explicit user override).
    ForceMmap,
    /// Always use sequential buffered reads without `mmap` (explicit user override).
    ForceSequential,
}

impl StorageIoPolicy {
    /// Stable lowercase diagnostic label.
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ForceMmap => "force_mmap",
            Self::ForceSequential => "force_sequential",
        }
    }

    /// Parse a policy name (`"auto"`, `"mmap"`/`"force_mmap"`, or `"sequential"`/`"force_sequential"`).
    pub fn parse(raw: &str) -> Result<Self, StoragePolicyError> {
        let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "auto" => Ok(Self::Auto),
            "mmap" | "force_mmap" => Ok(Self::ForceMmap),
            "sequential" | "force_sequential" | "buffered" => Ok(Self::ForceSequential),
            _ => Err(StoragePolicyError::InvalidPolicy(raw.to_string())),
        }
    }

    /// Resolve policy from `GRIBX_STORAGE_IO_POLICY` or `SKYBORN_STORAGE_IO_POLICY`, defaulting to `Auto`.
    pub fn from_env() -> Self {
        for key in ["GRIBX_STORAGE_IO_POLICY", "SKYBORN_STORAGE_IO_POLICY"] {
            if let Ok(raw) = std::env::var(key) {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    if let Ok(parsed) = Self::parse(trimmed) {
                        return parsed;
                    }
                }
            }
        }
        Self::Auto
    }
}

/// Concrete read strategy resolved for opening a GRIB file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadStrategy {
    /// Zero-copy read-only `mmap` with `MADV_RANDOM` (NVMe / SSD).
    MmapRandom,
    /// Zero-copy read-only `mmap` with `MADV_SEQUENTIAL` (verified local, unknown medium).
    MmapSequential,
    /// Sequential buffered OS `read` without `mmap` (HDD, network FS, FUSE, tape/offline, or forced).
    SequentialRead,
}

impl ReadStrategy {
    /// Stable lowercase diagnostic label.
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MmapRandom => "mmap_random",
            Self::MmapSequential => "mmap_sequential",
            Self::SequentialRead => "sequential_read",
        }
    }

    /// Returns `true` when this strategy uses `mmap`.
    #[inline]
    pub fn uses_mmap(self) -> bool {
        !matches!(self, Self::SequentialRead)
    }
}

/// Typed configuration struct governing storage-medium probing and I/O read routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StorageMediumConfig {
    /// Sequential read buffer chunk size in bytes for [`ReadStrategy::SequentialRead`].
    pub sequential_read_buffer_bytes: usize,
    /// Maximum `slaves/` recursion depth when traversing Linux stacked block devices.
    pub max_sysfs_slave_depth: usize,
    /// Maximum parent traversal steps in macOS IOKit device trees.
    pub max_iokit_parent_steps: usize,
    /// Whether `StorageMedium::Unknown` on a verified `FilesystemKind::Local` mount may use
    /// sequential `mmap` (`MADV_SEQUENTIAL`) or must fall back to buffered sequential reads.
    pub mmap_local_unknown: bool,
    /// Default I/O policy when not explicitly passed.
    pub default_policy: StorageIoPolicy,
    /// Recommended I/O concurrency ceiling for rotational media.
    pub rotational_io_cap: usize,
    /// Recommended I/O concurrency ceiling for network or tape/offline mounts.
    pub network_or_tape_io_cap: Option<usize>,
}

impl Default for StorageMediumConfig {
    fn default() -> Self {
        Self {
            sequential_read_buffer_bytes: DEFAULT_SEQUENTIAL_READ_BUFFER_BYTES,
            max_sysfs_slave_depth: DEFAULT_MAX_SYSFS_SLAVE_DEPTH,
            max_iokit_parent_steps: DEFAULT_MAX_IOKIT_PARENT_STEPS,
            mmap_local_unknown: true,
            default_policy: StorageIoPolicy::Auto,
            rotational_io_cap: DEFAULT_ROTATIONAL_IO_CAP,
            network_or_tape_io_cap: DEFAULT_NETWORK_OR_TAPE_IO_CAP,
        }
    }
}

impl StorageMediumConfig {
    /// Load configuration overrides from environment variables while clamping bounds safely.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        cfg.default_policy = StorageIoPolicy::from_env();
        if let Ok(raw) = std::env::var("GRIBX_SEQUENTIAL_READ_BUFFER_BYTES") {
            if let Ok(v) = raw.trim().parse::<usize>() {
                cfg.sequential_read_buffer_bytes = v.clamp(
                    MIN_SEQUENTIAL_READ_BUFFER_BYTES,
                    MAX_SEQUENTIAL_READ_BUFFER_BYTES,
                );
            }
        }
        if let Ok(raw) = std::env::var("GRIBX_ROTATIONAL_IO_CAP") {
            if let Ok(v) = raw.trim().parse::<usize>() {
                cfg.rotational_io_cap = v.max(1);
            }
        }
        if let Ok(raw) = std::env::var("GRIBX_NETWORK_IO_CAP") {
            let trimmed = raw.trim();
            if trimmed == "0" || trimmed.eq_ignore_ascii_case("none") {
                cfg.network_or_tape_io_cap = None;
            } else if let Ok(v) = trimmed.parse::<usize>() {
                cfg.network_or_tape_io_cap = Some(v.max(1));
            }
        }
        if let Ok(raw) = std::env::var("GRIBX_MMAP_LOCAL_UNKNOWN") {
            match raw.trim().to_ascii_lowercase().as_str() {
                "0" | "false" | "no" | "off" => cfg.mmap_local_unknown = false,
                "1" | "true" | "yes" | "on" => cfg.mmap_local_unknown = true,
                _ => {}
            }
        }
        cfg
    }
}

/// Complete storage-medium diagnostic and resolved read strategy for a path or open file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorageProbeResult {
    pub path: String,
    pub filesystem_kind: FilesystemKind,
    pub medium: StorageMedium,
    pub policy: StorageIoPolicy,
    pub read_strategy: ReadStrategy,
    pub mmap_allowed: bool,
    pub sequential_read_buffer_bytes: usize,
    pub probe_source: String,
}

/// Resolve the read strategy for classified `(fs_kind, medium)` under explicit `policy` and `config`.
pub fn resolve_read_strategy(
    fs_kind: FilesystemKind,
    medium: StorageMedium,
    policy: StorageIoPolicy,
    config: &StorageMediumConfig,
) -> ReadStrategy {
    match policy {
        StorageIoPolicy::ForceMmap => ReadStrategy::MmapRandom,
        StorageIoPolicy::ForceSequential => ReadStrategy::SequentialRead,
        StorageIoPolicy::Auto => {
            if !fs_kind.is_mmap_safe() {
                return ReadStrategy::SequentialRead;
            }
            match medium {
                StorageMedium::SolidState => ReadStrategy::MmapRandom,
                StorageMedium::Rotational | StorageMedium::NetworkOrTape => {
                    ReadStrategy::SequentialRead
                }
                StorageMedium::Unknown => {
                    if config.mmap_local_unknown {
                        ReadStrategy::MmapSequential
                    } else {
                        ReadStrategy::SequentialRead
                    }
                }
            }
        }
    }
}

/// Recommend an I/O concurrency ceiling from classified filesystem, storage medium, and config.
///
/// Returns `None` on SSD/NVMe or when the capped concurrency would not strictly reduce `compute_threads`.
pub fn recommend_io_concurrency_for_medium(
    fs_kind: FilesystemKind,
    medium: StorageMedium,
    compute_threads: usize,
    config: &StorageMediumConfig,
) -> Option<usize> {
    let threads = compute_threads.max(1);
    match medium {
        StorageMedium::SolidState => None,
        StorageMedium::Rotational => {
            let cap = config.rotational_io_cap.max(1);
            (cap < threads).then_some(cap)
        }
        StorageMedium::NetworkOrTape => config
            .network_or_tape_io_cap
            .map(|c| c.max(1))
            .filter(|&cap| cap < threads),
        StorageMedium::Unknown => {
            if matches!(fs_kind, FilesystemKind::Network | FilesystemKind::Fuse) {
                config
                    .network_or_tape_io_cap
                    .map(|c| c.max(1))
                    .filter(|&cap| cap < threads)
            } else {
                None
            }
        }
    }
}

/// Classify a Linux `statfs.f_type` magic value (masked to 32 bits).
pub fn classify_linux_fs_type(f_type: u64) -> FilesystemKind {
    match f_type & 0xFFFF_FFFF {
        LINUX_FUSE_SUPER_MAGIC | LINUX_FUSE_CTL_SUPER_MAGIC => FilesystemKind::Fuse,
        LINUX_NFS_SUPER_MAGIC
        | LINUX_SMB_SUPER_MAGIC
        | LINUX_SMB2_MAGIC_NUMBER
        | LINUX_CIFS_MAGIC_NUMBER
        | LINUX_V9FS_MAGIC
        | LINUX_CEPH_SUPER_MAGIC
        | LINUX_LUSTRE_SUPER_MAGIC
        | LINUX_GPFS_SUPER_MAGIC
        | LINUX_BEEGFS_SUPER_MAGIC
        | LINUX_AFS_SUPER_MAGIC
        | LINUX_CODA_SUPER_MAGIC
        | LINUX_NCP_SUPER_MAGIC
        | LINUX_OCFS2_SUPER_MAGIC
        | LINUX_GFS2_MAGIC
        | LINUX_ORANGEFS_SUPER_MAGIC => FilesystemKind::Network,
        LINUX_EXT4_SUPER_MAGIC
        | LINUX_XFS_SUPER_MAGIC
        | LINUX_BTRFS_SUPER_MAGIC
        | LINUX_TMPFS_MAGIC
        | LINUX_RAMFS_MAGIC
        | LINUX_F2FS_MAGIC
        | LINUX_ZFS_SUPER_MAGIC
        | LINUX_HFSPLUS_SUPER_MAGIC => FilesystemKind::Local,
        _ => FilesystemKind::Unknown,
    }
}

#[cfg(target_os = "linux")]
#[inline]
fn is_linux_memory_fs_magic(f_type: u64) -> bool {
    matches!(f_type & 0xFFFF_FFFF, LINUX_TMPFS_MAGIC | LINUX_RAMFS_MAGIC)
}

/// Classify a macOS `statfs.f_fstypename` filesystem name.
pub fn classify_macos_fs_name(name: &str) -> FilesystemKind {
    let lower = name.trim().to_ascii_lowercase();
    if lower.contains("fuse") || lower == "sshfs" {
        return FilesystemKind::Fuse;
    }
    match lower.as_str() {
        "nfs" | "nfs4" | "smbfs" | "cifs" | "afpfs" | "webdav" | "ftp" | "autofs" | "lustre"
        | "gpfs" | "ceph" | "beegfs" | "glusterfs" | "9p" => FilesystemKind::Network,
        "apfs" | "hfs" | "tmpfs" => FilesystemKind::Local,
        _ => FilesystemKind::Unknown,
    }
}

/// Classify a Windows drive type from `GetDriveTypeW` plus UNC path detection.
pub fn classify_windows_drive_type(drive_type: u32, is_unc: bool) -> FilesystemKind {
    if is_unc || drive_type == WINDOWS_DRIVE_REMOTE {
        return FilesystemKind::Network;
    }
    match drive_type {
        WINDOWS_DRIVE_FIXED
        | WINDOWS_DRIVE_RAMDISK
        | WINDOWS_DRIVE_REMOVABLE
        | WINDOWS_DRIVE_CDROM => FilesystemKind::Local,
        _ => FilesystemKind::Unknown,
    }
}

fn split_windows_extended_prefix(path: &str) -> Option<(bool, &str)> {
    if let Some(rest) = path
        .strip_prefix(r"\\?\")
        .or_else(|| path.strip_prefix("//?/"))
    {
        return Some((false, rest));
    }
    if let Some(rest) = path
        .strip_prefix(r"\\.\")
        .or_else(|| path.strip_prefix("//./"))
    {
        return Some((true, rest));
    }
    None
}

/// Classify whether a Windows path string is a UNC network share and extract a
/// drive root (e.g. `"C:\\"`) when local.
pub fn parse_windows_path_root(path: &str) -> (Option<String>, bool) {
    let normalized = path.replace('/', "\\");
    if let Some((is_dot, rest)) = split_windows_extended_prefix(&normalized) {
        if rest
            .get(..4)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("UNC\\"))
        {
            return (None, true);
        }
        let mut chars = rest.chars();
        if let (Some(drive), Some(':')) = (chars.next(), chars.next()) {
            if drive.is_ascii_alphabetic() {
                return (Some(format!("{}:\\", drive.to_ascii_uppercase())), false);
            }
        }
        if rest
            .get(..7)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("volume{"))
        {
            if let Some(end) = rest.find("}\\") {
                let prefix = if is_dot { r"\\.\" } else { r"\\?\" };
                return (
                    rest.get(..=end.saturating_add(1))
                        .map(|slice| format!("{prefix}{slice}")),
                    false,
                );
            }
        }
        return (None, false);
    }
    if normalized.starts_with("\\\\") {
        return (None, true);
    }
    let mut chars = normalized.chars();
    if let (Some(drive), Some(':')) = (chars.next(), chars.next()) {
        if drive.is_ascii_alphabetic() {
            return (Some(format!("{}:\\", drive.to_ascii_uppercase())), false);
        }
    }
    (None, false)
}

/// Parse a Linux sysfs `queue/rotational` value (`"0"` = non-rotational, `"1"` = rotational).
pub fn parse_sysfs_rotational(raw: &str) -> Option<bool> {
    match raw.trim() {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

/// Candidate `queue/rotational` paths for a canonical `/sys/dev/block/<maj>:<min>`
/// target, checking both the device itself and its parent (for partitions).
pub fn sysfs_rotational_candidates(resolved_sysfs_path: &Path) -> [Option<PathBuf>; 2] {
    [
        Some(resolved_sysfs_path.join("queue").join("rotational")),
        resolved_sysfs_path
            .parent()
            .map(|parent| parent.join("queue").join("rotational")),
    ]
}

/// Extract Linux `(major, minor)` device numbers from a 64-bit `st_dev` value.
#[inline]
pub const fn linux_dev_major_minor(dev: u64) -> (u32, u32) {
    let major = (((dev >> 8) & 0x0FFF) | ((dev >> 32) & 0xFFFF_F000)) as u32;
    let minor = ((dev & 0x00FF) | ((dev >> 12) & 0xFFFF_FF00)) as u32;
    (major, minor)
}

/// Check whether a Linux file looks like an HSM/tape offline stub.
///
/// Restricted strictly to non-local (`Network` / `Fuse`) mounts so ordinary local
/// sparse files on `ext4`/`XFS`/`Btrfs`/`tmpfs` never trigger false positives.
#[inline]
pub fn is_linux_offline_stub(fs_kind: FilesystemKind, size: u64, blocks: u64) -> bool {
    matches!(fs_kind, FilesystemKind::Network | FilesystemKind::Fuse) && size > 0 && blocks == 0
}

/// Return `true` for explicit Linux tape/LTFS filesystem type hints.
pub fn is_linux_tape_fs_type(fstype: &str) -> bool {
    let lower = fstype.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "ltfs" | "fuse.ltfs" | "tape" | "fuse.tape" | "hpss" | "fuse.hpss" | "dmf" | "fuse.dmf"
    ) || lower.starts_with("fuse.ltfs.")
        || lower.starts_with("fuse.tape.")
}

/// Parse `/proc/self/mountinfo` to determine whether `major:minor` is mounted
/// with an explicit tape/LTFS filesystem type.
pub fn linux_mountinfo_is_tape(mountinfo: &str, major: u32, minor: u32) -> bool {
    let target = format!("{major}:{minor}");
    for line in mountinfo.lines() {
        let Some((left, right)) = line.split_once(" - ") else {
            continue;
        };
        if left.split_whitespace().nth(2) != Some(target.as_str()) {
            continue;
        }
        if let Some(fstype) = right.split_whitespace().next() {
            if is_linux_tape_fs_type(fstype) {
                return true;
            }
        }
    }
    false
}

/// Return `true` when macOS `st_flags` carries `SF_DATALESS`.
#[inline]
pub fn is_macos_dataless_flags(st_flags: u32) -> bool {
    (st_flags & MACOS_SF_DATALESS) != 0
}

/// Extract a BSD disk name (e.g. `"disk3s1s1"`) from macOS `statfs.f_mntfromname`.
pub fn parse_macos_bsd_disk_name(mntfromname: &str) -> Option<&str> {
    let trimmed = mntfromname.trim();
    let rest = trimmed
        .strip_prefix("/dev/rdisk")
        .map(|s| ("disk", s))
        .or_else(|| trimmed.strip_prefix("/dev/disk").map(|s| ("disk", s)))?;
    let suffix = rest.1;
    let first = suffix.as_bytes().first()?;
    if !first.is_ascii_digit() || !suffix.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return None;
    }
    let start = trimmed
        .len()
        .checked_sub(rest.0.len().saturating_add(suffix.len()))?;
    trimmed.get(start..)
}

/// Classify macOS IOKit `kIOPropertyMediumTypeKey` string values.
pub fn parse_macos_medium_type(raw: &str) -> StorageMedium {
    let norm = raw.trim().to_ascii_lowercase();
    if norm == "solid state" {
        StorageMedium::SolidState
    } else if norm == "rotational" {
        StorageMedium::Rotational
    } else {
        StorageMedium::Unknown
    }
}

/// Return `true` when Windows file attributes mark an offline or recall-on-access stub.
#[inline]
pub fn is_windows_offline_attributes(file_attributes: u32) -> bool {
    const OFFLINE_MASK: u32 = WINDOWS_FILE_ATTRIBUTE_OFFLINE
        | WINDOWS_FILE_ATTRIBUTE_RECALL_ON_OPEN
        | WINDOWS_FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS;
    (file_attributes & OFFLINE_MASK) != 0
}

/// Convert a normalized Windows volume root (`"C:\\"`, `"\\\\?\\Volume{...}\\"`,
/// or `"\\\\.\\Volume{...}\\"`) into a device path accepted by `CreateFileW`.
pub fn windows_volume_device_path(root: &str) -> Option<String> {
    let trimmed = root.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() == 3
        && bytes.first().is_some_and(u8::is_ascii_alphabetic)
        && bytes.get(1) == Some(&b':')
        && bytes.get(2).is_some_and(|b| matches!(b, b'\\' | b'/'))
    {
        if let Some(&b0) = bytes.first() {
            let drive = char::from(b0.to_ascii_uppercase());
            return Some(format!(r"\\.\{drive}:"));
        }
    }
    let norm = trimmed.replace('/', "\\");
    if norm.get(..11).is_some_and(|p| {
        p.eq_ignore_ascii_case(r"\\?\volume{") || p.eq_ignore_ascii_case(r"\\.\volume{")
    }) && norm.ends_with("}\\")
    {
        return Some(norm.trim_end_matches('\\').to_string());
    }
    None
}

/// Map Windows `DEVICE_SEEK_PENALTY_DESCRIPTOR.IncursSeekPenalty` to [`StorageMedium`].
#[inline]
pub fn parse_windows_seek_penalty(incurs_seek_penalty: u8) -> StorageMedium {
    if incurs_seek_penalty != 0 {
        StorageMedium::Rotational
    } else {
        StorageMedium::SolidState
    }
}

fn read_sysfs_direct_medium(dev_dir: &Path) -> StorageMedium {
    for candidate in sysfs_rotational_candidates(dev_dir).into_iter().flatten() {
        if let Ok(raw) = std::fs::read_to_string(candidate) {
            if let Some(flag) = parse_sysfs_rotational(&raw) {
                return if flag {
                    StorageMedium::Rotational
                } else {
                    StorageMedium::SolidState
                };
            }
        }
    }
    StorageMedium::Unknown
}

fn probe_sysfs_medium_rec(
    dev_dir: &Path,
    depth: usize,
    max_depth: usize,
    memo: &mut HashMap<PathBuf, Option<StorageMedium>>,
) -> Option<StorageMedium> {
    let canon = std::fs::canonicalize(dev_dir).unwrap_or_else(|_| dev_dir.to_path_buf());
    if let Some(&state) = memo.get(&canon) {
        return state;
    }
    memo.insert(canon.clone(), None);

    let slaves_dir = canon.join("slaves");
    if let Ok(entries) = std::fs::read_dir(&slaves_dir) {
        let mut saw_any_entry = false;
        let mut saw_resolved = false;
        let mut all_solid_state = true;
        for entry in entries.flatten() {
            saw_any_entry = true;
            if depth >= max_depth {
                memo.remove(&canon);
                return Some(StorageMedium::Unknown);
            }
            let slave_path = entry.path();
            match probe_sysfs_medium_rec(&slave_path, depth.saturating_add(1), max_depth, memo) {
                Some(StorageMedium::Rotational) => {
                    memo.insert(canon, Some(StorageMedium::Rotational));
                    return Some(StorageMedium::Rotational);
                }
                Some(StorageMedium::SolidState) => saw_resolved = true,
                Some(StorageMedium::NetworkOrTape | StorageMedium::Unknown) => {
                    saw_resolved = true;
                    all_solid_state = false;
                }
                None => {}
            }
        }
        if saw_any_entry && saw_resolved {
            let resolved = if all_solid_state {
                StorageMedium::SolidState
            } else {
                StorageMedium::Unknown
            };
            memo.insert(canon, Some(resolved));
            return Some(resolved);
        }
    }

    let direct = read_sysfs_direct_medium(&canon);
    memo.insert(canon, Some(direct));
    Some(direct)
}

/// Probe a Linux sysfs block-device directory, recursively traversing `slaves/`
/// with cycle protection and a bounded depth cap.
pub fn probe_sysfs_medium_at(dev_dir: &Path, max_depth: usize) -> StorageMedium {
    let mut memo = HashMap::new();
    probe_sysfs_medium_rec(dev_dir, 0, max_depth, &mut memo).unwrap_or(StorageMedium::Unknown)
}

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
struct DeviceCache<K: Eq + std::hash::Hash + 'static, V: Copy + 'static> {
    inner: OnceLock<Mutex<HashMap<K, V>>>,
}

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
impl<K: Eq + std::hash::Hash + 'static, V: Copy + 'static> DeviceCache<K, V> {
    const fn new() -> Self {
        Self {
            inner: OnceLock::new(),
        }
    }

    fn get(&self, key: &K) -> Option<V> {
        self.inner
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .copied()
    }

    fn get_or_insert_with(&self, key: K, probe: impl FnOnce() -> V) -> V {
        if let Some(cached) = self.get(&key) {
            return cached;
        }
        let detected = probe();
        self.inner
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, detected);
        detected
    }
}

#[cfg(target_os = "linux")]
mod linux_probe {
    use super::{
        classify_linux_fs_type, is_linux_memory_fs_magic, is_linux_offline_stub,
        linux_dev_major_minor, linux_mountinfo_is_tape, probe_sysfs_medium_at, DeviceCache,
        FilesystemKind, StorageMedium,
    };
    use core::ffi::{c_int, c_long};
    use std::fs::File;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::MetadataExt;
    use std::path::PathBuf;

    #[repr(C)]
    struct LinuxStatfs {
        f_type: c_long,
        _rest: [u64; 16],
    }

    extern "C" {
        fn fstatfs(fd: c_int, buf: *mut LinuxStatfs) -> c_int;
        fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
    }

    const POSIX_FADV_SEQUENTIAL: c_int = 2;

    static LINUX_DEV_CACHE: DeviceCache<u64, StorageMedium> = DeviceCache::new();
    static LINUX_TAPE_CACHE: DeviceCache<u64, bool> = DeviceCache::new();

    pub fn advise_sequential(file: &File) {
        // SAFETY: `file` owns a live open descriptor; `posix_fadvise` is advisory and safe for any offset/len.
        unsafe {
            let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_SEQUENTIAL);
        }
    }

    fn detect_fstatfs_raw(file: &File) -> Option<u64> {
        let mut stat = core::mem::MaybeUninit::<LinuxStatfs>::zeroed();
        // SAFETY: `file` owns a live descriptor and `stat` is a writable zeroed buffer
        // larger than `struct statfs` across 32-bit and 64-bit Linux kernels.
        let rc = unsafe { fstatfs(file.as_raw_fd(), stat.as_mut_ptr()) };
        if rc != 0 {
            return None;
        }
        // SAFETY: `fstatfs` returned 0, so `f_type` was initialized by the kernel.
        let stat = unsafe { stat.assume_init() };
        Some(u64::from_ne_bytes(i64::from(stat.f_type).to_ne_bytes()))
    }

    pub fn probe_open_file(
        file: &File,
        max_sysfs_depth: usize,
    ) -> (FilesystemKind, StorageMedium, &'static str) {
        let raw_magic = detect_fstatfs_raw(file);
        let fs_kind = raw_magic
            .map(classify_linux_fs_type)
            .unwrap_or(FilesystemKind::Unknown);

        if raw_magic.is_some_and(is_linux_memory_fs_magic) {
            return (fs_kind, StorageMedium::SolidState, "linux_fstatfs_memory");
        }

        let Ok(meta) = file.metadata() else {
            let med = if matches!(fs_kind, FilesystemKind::Network | FilesystemKind::Fuse) {
                StorageMedium::NetworkOrTape
            } else {
                StorageMedium::Unknown
            };
            return (fs_kind, med, "linux_fstatfs");
        };

        let dev = meta.dev();
        let size = meta.len();
        let blocks = meta.blocks();

        if is_linux_offline_stub(fs_kind, size, blocks) {
            return (fs_kind, StorageMedium::NetworkOrTape, "linux_offline_stub");
        }
        if matches!(fs_kind, FilesystemKind::Network | FilesystemKind::Fuse) {
            return (
                fs_kind,
                StorageMedium::NetworkOrTape,
                "linux_fstatfs_network",
            );
        }

        let (maj, min) = linux_dev_major_minor(dev);
        if matches!(fs_kind, FilesystemKind::Unknown)
            && LINUX_TAPE_CACHE.get_or_insert_with(dev, || {
                std::fs::read_to_string("/proc/self/mountinfo")
                    .ok()
                    .is_some_and(|raw| linux_mountinfo_is_tape(&raw, maj, min))
            })
        {
            return (
                fs_kind,
                StorageMedium::NetworkOrTape,
                "linux_mountinfo_tape",
            );
        }

        let medium = LINUX_DEV_CACHE.get_or_insert_with(dev, || {
            if maj == 0 {
                return StorageMedium::Unknown;
            }
            let dev_link = PathBuf::from(format!("/sys/dev/block/{maj}:{min}"));
            let Ok(resolved) = std::fs::canonicalize(&dev_link) else {
                return StorageMedium::Unknown;
            };
            probe_sysfs_medium_at(&resolved, max_sysfs_depth)
        });
        (fs_kind, medium, "linux_fstatfs_sysfs")
    }
}

#[cfg(target_os = "macos")]
mod macos_probe {
    use super::{
        classify_macos_fs_name, is_macos_dataless_flags, parse_macos_bsd_disk_name,
        parse_macos_medium_type, DeviceCache, FilesystemKind, StorageMedium,
    };
    use core::ffi::{c_char, c_int, c_void, CStr};
    use std::ffi::CString;
    use std::fs::File;
    use std::os::fd::AsRawFd;
    use std::os::macos::fs::MetadataExt as MacosMetadataExt;
    use std::os::unix::fs::MetadataExt as UnixMetadataExt;

    #[repr(C)]
    struct MacosStatfs64 {
        f_bsize: u32,
        f_iosize: i32,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        f_files: u64,
        f_ffree: u64,
        f_fsid: [i32; 2],
        f_owner: u32,
        f_type: u32,
        f_flags: u32,
        f_fssubtype: u32,
        f_fstypename: [c_char; 16],
        f_mntonname: [c_char; 1024],
        f_mntfromname: [c_char; 1024],
        f_flags_ext: u32,
        f_reserved: [u32; 7],
    }

    const _: () = assert!(core::mem::size_of::<MacosStatfs64>() == 2168);

    extern "C" {
        fn fstatfs64(fd: c_int, buf: *mut MacosStatfs64) -> c_int;
    }

    static MACOS_DEV_CACHE: DeviceCache<u64, StorageMedium> = DeviceCache::new();

    fn c_char_array_to_str<'a>(buf: &[c_char], scratch: &'a mut [u8]) -> Option<&'a str> {
        let mut len = 0usize;
        for &ch in buf.iter().take(scratch.len()) {
            if ch == 0 {
                break;
            }
            if let Some(slot) = scratch.get_mut(len) {
                *slot = u8::from_ne_bytes(ch.to_ne_bytes());
                len = len.saturating_add(1);
            }
        }
        scratch.get(..len).and_then(|s| std::str::from_utf8(s).ok())
    }

    fn detect_statfs(file: &File) -> Option<MacosStatfs64> {
        let mut stat = core::mem::MaybeUninit::<MacosStatfs64>::zeroed();
        // SAFETY: `file` owns a live descriptor and `stat` matches Darwin `__DARWIN_STRUCT_STATFS64`.
        let rc = unsafe { fstatfs64(file.as_raw_fd(), stat.as_mut_ptr()) };
        if rc != 0 {
            return None;
        }
        // SAFETY: `fstatfs64` returned 0, so `stat` was initialized by the kernel.
        Some(unsafe { stat.assume_init() })
    }

    fn probe_iokit_medium(bsd_name: &str, max_parent_steps: usize) -> StorageMedium {
        type IoObjectT = u32;
        type IoRegistryEntryT = IoObjectT;
        type IoIteratorT = IoObjectT;
        type MachPortT = u32;
        type KernReturnT = i32;
        type CfAllocatorRef = *const c_void;
        type CfTypeRef = *const c_void;
        type CfStringRef = *const c_void;
        type CfDictionaryRef = *const c_void;
        type CfMutableDictionaryRef = *mut c_void;
        type CfIndex = isize;
        type CfStringEncoding = u32;

        const K_CF_STRING_ENCODING_UTF8: CfStringEncoding = 0x0800_0100;
        const K_IO_MAIN_PORT_DEFAULT: MachPortT = 0;
        const K_IO_RETURN_SUCCESS: KernReturnT = 0;
        const K_IO_REGISTRY_ITERATE_RECURSIVELY: u32 = 0x0000_0001;
        const K_IO_REGISTRY_ITERATE_PARENTS: u32 = 0x0000_0002;

        #[link(name = "CoreFoundation", kind = "framework")]
        extern "C" {
            fn CFRelease(cf: CfTypeRef);
            fn CFGetTypeID(cf: CfTypeRef) -> usize;
            fn CFDictionaryGetTypeID() -> usize;
            fn CFStringGetTypeID() -> usize;
            fn CFStringCreateWithBytes(
                alloc: CfAllocatorRef,
                bytes: *const u8,
                num_bytes: CfIndex,
                encoding: CfStringEncoding,
                is_external_representation: u8,
            ) -> CfStringRef;
            fn CFStringGetCString(
                the_string: CfStringRef,
                buffer: *mut c_char,
                buffer_size: CfIndex,
                encoding: CfStringEncoding,
            ) -> u8;
            fn CFDictionaryGetValue(the_dict: CfDictionaryRef, key: *const c_void)
                -> *const c_void;
        }

        #[link(name = "IOKit", kind = "framework")]
        extern "C" {
            fn IOBSDNameMatching(
                main_port: MachPortT,
                options: u32,
                bsd_name: *const c_char,
            ) -> CfMutableDictionaryRef;
            fn IOServiceGetMatchingService(
                main_port: MachPortT,
                matching: CfDictionaryRef,
            ) -> IoObjectT;
            fn IORegistryEntryCreateCFProperty(
                entry: IoRegistryEntryT,
                key: CfStringRef,
                allocator: CfAllocatorRef,
                options: u32,
            ) -> CfTypeRef;
            fn IORegistryEntryCreateIterator(
                entry: IoRegistryEntryT,
                plane: *const c_char,
                options: u32,
                iterator: *mut IoIteratorT,
            ) -> KernReturnT;
            fn IOIteratorNext(iterator: IoIteratorT) -> IoObjectT;
            fn IOObjectRelease(object: IoObjectT) -> KernReturnT;
        }

        struct OwnedCf(CfTypeRef);
        impl Drop for OwnedCf {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    // SAFETY: `OwnedCf` holds a +1 retained CoreFoundation object reference.
                    unsafe {
                        CFRelease(self.0);
                    }
                }
            }
        }

        struct OwnedIo(IoObjectT);
        impl Drop for OwnedIo {
            fn drop(&mut self) {
                if self.0 != 0 {
                    // SAFETY: `OwnedIo` holds an owned IOKit object handle.
                    unsafe {
                        let _ = IOObjectRelease(self.0);
                    }
                }
            }
        }

        let make_cf_string = |bytes: &[u8]| -> Option<OwnedCf> {
            let len = CfIndex::try_from(bytes.len()).ok()?;
            // SAFETY: `bytes` points to valid UTF-8 for `len` bytes; returned ref is +1 owned.
            let s = unsafe {
                CFStringCreateWithBytes(
                    std::ptr::null(),
                    bytes.as_ptr(),
                    len,
                    K_CF_STRING_ENCODING_UTF8,
                    0,
                )
            };
            (!s.is_null()).then_some(OwnedCf(s))
        };

        let entry_medium =
            |entry: IoRegistryEntryT, dev_chars_key: CfStringRef, medium_key: CfStringRef| {
                // SAFETY: `entry` is a live IOKit registry entry and `dev_chars_key` is a live CFString.
                let raw_chars = unsafe {
                    IORegistryEntryCreateCFProperty(entry, dev_chars_key, std::ptr::null(), 0)
                };
                if raw_chars.is_null() {
                    return StorageMedium::Unknown;
                }
                let chars_guard = OwnedCf(raw_chars);
                // SAFETY: `chars_guard.0` is non-null and `CFDictionaryGetTypeID` has no preconditions.
                let is_dict = unsafe { CFGetTypeID(chars_guard.0) == CFDictionaryGetTypeID() };
                if !is_dict {
                    return StorageMedium::Unknown;
                }
                // SAFETY: `chars_guard.0` was verified to be a CFDictionary and `medium_key` is a CFString.
                let val = unsafe { CFDictionaryGetValue(chars_guard.0, medium_key) };
                if val.is_null() {
                    return StorageMedium::Unknown;
                }
                // SAFETY: `val` is a non-null borrowed CFTypeRef valid for the lifetime of `chars_guard`.
                let is_str = unsafe { CFGetTypeID(val) == CFStringGetTypeID() };
                if !is_str {
                    return StorageMedium::Unknown;
                }
                let mut buf = [0 as c_char; 64];
                let Ok(cap) = CfIndex::try_from(buf.len()) else {
                    return StorageMedium::Unknown;
                };
                // SAFETY: `val` is a verified CFString and `buf` is writable for `cap` bytes.
                let ok = unsafe {
                    CFStringGetCString(val, buf.as_mut_ptr(), cap, K_CF_STRING_ENCODING_UTF8)
                };
                if ok == 0 {
                    return StorageMedium::Unknown;
                }
                // SAFETY: `CFStringGetCString` succeeded and guarantees a NUL-terminated string in `buf`.
                let s = unsafe { CStr::from_ptr(buf.as_ptr()) };
                s.to_str()
                    .map(parse_macos_medium_type)
                    .unwrap_or(StorageMedium::Unknown)
            };

        let Ok(c_bsd_name) = CString::new(bsd_name) else {
            return StorageMedium::Unknown;
        };
        let (Some(dev_chars_key), Some(medium_key)) = (
            make_cf_string(b"Device Characteristics"),
            make_cf_string(b"Medium Type"),
        ) else {
            return StorageMedium::Unknown;
        };

        // SAFETY: `c_bsd_name` is NUL-terminated ASCII. `IOServiceGetMatchingService`
        // consumes the returned `matching` dictionary reference even when returning 0.
        let matching = unsafe { IOBSDNameMatching(K_IO_MAIN_PORT_DEFAULT, 0, c_bsd_name.as_ptr()) };
        if matching.is_null() {
            return StorageMedium::Unknown;
        }
        // SAFETY: `matching` is non-null and ownership transfers to `IOServiceGetMatchingService`.
        let start_raw = unsafe { IOServiceGetMatchingService(K_IO_MAIN_PORT_DEFAULT, matching) };
        if start_raw == 0 {
            return StorageMedium::Unknown;
        }
        let start = OwnedIo(start_raw);

        let mut saw_solid_state = false;
        match entry_medium(start.0, dev_chars_key.0, medium_key.0) {
            StorageMedium::Rotational => return StorageMedium::Rotational,
            StorageMedium::SolidState => saw_solid_state = true,
            StorageMedium::NetworkOrTape | StorageMedium::Unknown => {}
        }

        let mut iter_raw: IoIteratorT = 0;
        // SAFETY: `start.0` is live, plane name is static NUL-terminated bytes, and `iter_raw` is writable.
        let kr = unsafe {
            IORegistryEntryCreateIterator(
                start.0,
                b"IOService\0".as_ptr().cast::<c_char>(),
                K_IO_REGISTRY_ITERATE_RECURSIVELY | K_IO_REGISTRY_ITERATE_PARENTS,
                &mut iter_raw,
            )
        };
        if kr == K_IO_RETURN_SUCCESS && iter_raw != 0 {
            let iter = OwnedIo(iter_raw);
            for _ in 0..max_parent_steps {
                // SAFETY: `iter.0` is a live `io_iterator_t`.
                let parent_raw = unsafe { IOIteratorNext(iter.0) };
                if parent_raw == 0 {
                    break;
                }
                let parent = OwnedIo(parent_raw);
                match entry_medium(parent.0, dev_chars_key.0, medium_key.0) {
                    StorageMedium::Rotational => return StorageMedium::Rotational,
                    StorageMedium::SolidState => saw_solid_state = true,
                    StorageMedium::NetworkOrTape | StorageMedium::Unknown => {}
                }
            }
        }

        if saw_solid_state {
            StorageMedium::SolidState
        } else {
            StorageMedium::Unknown
        }
    }

    pub fn probe_open_file(
        file: &File,
        max_parent_steps: usize,
    ) -> (FilesystemKind, StorageMedium, &'static str) {
        let meta = file.metadata().ok();
        let bsd_flags = meta.as_ref().map_or(0, MacosMetadataExt::st_flags);
        let dev = meta.as_ref().map_or(0, UnixMetadataExt::dev);

        let Some(stat) = detect_statfs(file) else {
            let medium = if is_macos_dataless_flags(bsd_flags) {
                StorageMedium::NetworkOrTape
            } else {
                StorageMedium::Unknown
            };
            return (FilesystemKind::Unknown, medium, "macos_fstatfs64_err");
        };

        let mut fs_buf = [0u8; 16];
        let fs_name = c_char_array_to_str(&stat.f_fstypename, &mut fs_buf).unwrap_or("");
        let fs_kind = classify_macos_fs_name(fs_name);

        if is_macos_dataless_flags(bsd_flags) {
            return (fs_kind, StorageMedium::NetworkOrTape, "macos_sf_dataless");
        }
        if matches!(fs_kind, FilesystemKind::Network | FilesystemKind::Fuse) {
            return (
                fs_kind,
                StorageMedium::NetworkOrTape,
                "macos_fstatfs64_network",
            );
        }
        if fs_name.trim().eq_ignore_ascii_case("tmpfs") {
            return (fs_kind, StorageMedium::SolidState, "macos_fstatfs64_tmpfs");
        }

        let medium = MACOS_DEV_CACHE.get_or_insert_with(dev, || {
            let mut mnt_buf = [0u8; 1024];
            if fs_kind == FilesystemKind::Local {
                c_char_array_to_str(&stat.f_mntfromname, &mut mnt_buf)
                    .and_then(parse_macos_bsd_disk_name)
                    .map(|bsd| probe_iokit_medium(bsd, max_parent_steps))
                    .unwrap_or(StorageMedium::Unknown)
            } else {
                StorageMedium::Unknown
            }
        });
        (fs_kind, medium, "macos_fstatfs64_iokit")
    }
}

#[cfg(target_os = "windows")]
mod windows_probe {
    use super::{
        classify_windows_drive_type, is_windows_offline_attributes, parse_windows_path_root,
        parse_windows_seek_penalty, split_windows_extended_prefix, windows_volume_device_path,
        DeviceCache, FilesystemKind, StorageMedium, WINDOWS_DRIVE_RAMDISK,
    };
    use core::ffi::c_void;
    use std::borrow::Cow;
    use std::ffi::OsString;
    use std::fs::File;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;

    #[repr(C)]
    #[derive(Default)]
    struct WindowsFileTime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct WindowsByHandleFileInfo {
        file_attributes: u32,
        creation_time: WindowsFileTime,
        last_access_time: WindowsFileTime,
        last_write_time: WindowsFileTime,
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }

    static WINDOWS_VOL_CACHE: DeviceCache<u32, StorageMedium> = DeviceCache::new();

    fn file_info_by_handle(file: &File) -> Option<WindowsByHandleFileInfo> {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetFileInformationByHandle(
                h_file: *mut c_void,
                lp_file_information: *mut WindowsByHandleFileInfo,
            ) -> i32;
        }
        let mut info = WindowsByHandleFileInfo::default();
        // SAFETY: `file` owns a live Win32 handle and `info` is a writable `BY_HANDLE_FILE_INFORMATION`.
        let ok =
            unsafe { GetFileInformationByHandle(file.as_raw_handle().cast::<c_void>(), &mut info) };
        (ok != 0).then_some(info)
    }

    fn final_path_for_handle(file: &File, flags: u32) -> Option<String> {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetFinalPathNameByHandleW(
                h_file: *mut c_void,
                lpsz_file_path: *mut u16,
                cch_file_path: u32,
                dw_flags: u32,
            ) -> u32;
        }
        let handle = file.as_raw_handle().cast::<c_void>();
        // SAFETY: `handle` is a live open file handle; passing null/0 queries required UTF-16 length.
        let needed = unsafe { GetFinalPathNameByHandleW(handle, std::ptr::null_mut(), 0, flags) };
        if needed == 0 {
            return None;
        }
        let mut buf = vec![0u16; usize::try_from(needed).ok()?];
        // SAFETY: `buf` has capacity `needed` UTF-16 code units including trailing NUL.
        let written = unsafe { GetFinalPathNameByHandleW(handle, buf.as_mut_ptr(), needed, flags) };
        if written == 0 || written >= needed {
            return None;
        }
        let end = usize::try_from(written).ok()?;
        Some(
            OsString::from_wide(buf.get(..end)?)
                .to_string_lossy()
                .into_owned(),
        )
    }

    fn resolve_relative_with_cwd<'a>(path_str: &'a str, cwd: Option<&Path>) -> Cow<'a, str> {
        let (root_opt, is_unc) = parse_windows_path_root(path_str);
        if is_unc || root_opt.is_some() || split_windows_extended_prefix(path_str).is_some() {
            return Cow::Borrowed(path_str);
        }
        if let Some(base) = cwd {
            return Cow::Owned(base.join(path_str).to_string_lossy().into_owned());
        }
        Cow::Borrowed(path_str)
    }

    fn detect_drive_type_for_path(path: &Path) -> (FilesystemKind, u32) {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
        }
        let raw = path.to_string_lossy();
        let (root_opt, is_unc) = parse_windows_path_root(&raw);
        if is_unc {
            return (FilesystemKind::Network, 0);
        }
        let Some(root) = root_opt else {
            if split_windows_extended_prefix(&raw).is_some() {
                return (FilesystemKind::Unknown, 0);
            }
            // SAFETY: null requests the drive type of the current working directory's root.
            let drive_type = unsafe { GetDriveTypeW(std::ptr::null()) };
            return (classify_windows_drive_type(drive_type, false), drive_type);
        };
        let mut wide: Vec<u16> = std::ffi::OsStr::new(&root).encode_wide().collect();
        wide.push(0);
        // SAFETY: `wide` is NUL-terminated UTF-16.
        let drive_type = unsafe { GetDriveTypeW(wide.as_ptr()) };
        (classify_windows_drive_type(drive_type, false), drive_type)
    }

    fn probe_volume_seek_penalty(device_path: &str) -> StorageMedium {
        const FILE_SHARE_READ: u32 = 0x0000_0001;
        const FILE_SHARE_WRITE: u32 = 0x0000_0002;
        const OPEN_EXISTING: u32 = 3;
        const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;
        const STORAGE_DEVICE_SEEK_PENALTY_PROPERTY: u32 = 7;
        const PROPERTY_STANDARD_QUERY: u32 = 0;
        const MIN_SEEK_PENALTY_BYTES: usize = 9;
        let invalid_handle = std::ptr::without_provenance_mut::<c_void>(usize::MAX);

        #[repr(C)]
        struct StoragePropertyQuery {
            property_id: u32,
            query_type: u32,
            additional_parameters: [u8; 1],
        }

        #[repr(C)]
        #[derive(Default)]
        struct DeviceSeekPenaltyDescriptor {
            version: u32,
            size: u32,
            incurs_seek_penalty: u8,
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn CreateFileW(
                lp_file_name: *const u16,
                dw_desired_access: u32,
                dw_share_mode: u32,
                lp_security_attributes: *mut c_void,
                dw_creation_disposition: u32,
                dw_flags_and_attributes: u32,
                h_template_file: *mut c_void,
            ) -> *mut c_void;
            fn DeviceIoControl(
                h_device: *mut c_void,
                dw_io_control_code: u32,
                lp_in_buffer: *const c_void,
                n_in_buffer_size: u32,
                lp_out_buffer: *mut c_void,
                n_out_buffer_size: u32,
                lp_bytes_returned: *mut u32,
                lp_overlapped: *mut c_void,
            ) -> i32;
            fn CloseHandle(h_object: *mut c_void) -> i32;
        }

        struct OwnedHandle(*mut c_void);
        impl Drop for OwnedHandle {
            fn drop(&mut self) {
                if !self.0.is_null()
                    && self.0 != std::ptr::without_provenance_mut::<c_void>(usize::MAX)
                {
                    // SAFETY: `OwnedHandle` holds a valid open Win32 handle.
                    unsafe {
                        let _ = CloseHandle(self.0);
                    }
                }
            }
        }

        let mut wide: Vec<u16> = std::ffi::OsStr::new(device_path).encode_wide().collect();
        wide.push(0);
        // SAFETY: `wide` is NUL-terminated UTF-16 and `dw_desired_access = 0` performs metadata-only open.
        let raw_handle = unsafe {
            CreateFileW(
                wide.as_ptr(),
                0,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null_mut(),
                OPEN_EXISTING,
                0,
                std::ptr::null_mut(),
            )
        };
        if raw_handle.is_null() || raw_handle == invalid_handle {
            return StorageMedium::Unknown;
        }
        let handle = OwnedHandle(raw_handle);

        let query = StoragePropertyQuery {
            property_id: STORAGE_DEVICE_SEEK_PENALTY_PROPERTY,
            query_type: PROPERTY_STANDARD_QUERY,
            additional_parameters: [0],
        };
        let mut desc = DeviceSeekPenaltyDescriptor::default();
        let mut bytes_returned: u32 = 0;
        let Ok(in_len) = u32::try_from(core::mem::size_of::<StoragePropertyQuery>()) else {
            return StorageMedium::Unknown;
        };
        let Ok(out_len) = u32::try_from(core::mem::size_of::<DeviceSeekPenaltyDescriptor>()) else {
            return StorageMedium::Unknown;
        };
        // SAFETY: `handle.0` is open; `query` and `desc` match the declared byte sizes.
        let ok = unsafe {
            DeviceIoControl(
                handle.0,
                IOCTL_STORAGE_QUERY_PROPERTY,
                std::ptr::from_ref(&query).cast::<c_void>(),
                in_len,
                std::ptr::from_mut(&mut desc).cast::<c_void>(),
                out_len,
                &mut bytes_returned,
                std::ptr::null_mut(),
            )
        };
        if ok == 0
            || usize::try_from(bytes_returned)
                .ok()
                .is_none_or(|n| n < MIN_SEEK_PENALTY_BYTES)
        {
            return StorageMedium::Unknown;
        }
        parse_windows_seek_penalty(desc.incurs_seek_penalty)
    }

    pub fn probe_path_only(path: &Path) -> (FilesystemKind, StorageMedium, &'static str) {
        let cwd = std::env::current_dir().ok();
        let raw_str = path.to_string_lossy();
        let effective = resolve_relative_with_cwd(&raw_str, cwd.as_deref());
        let (fs_kind, drive_type) = detect_drive_type_for_path(Path::new(effective.as_ref()));
        if fs_kind == FilesystemKind::Network {
            return (
                fs_kind,
                StorageMedium::NetworkOrTape,
                "windows_drive_remote",
            );
        }
        if drive_type == WINDOWS_DRIVE_RAMDISK {
            return (fs_kind, StorageMedium::SolidState, "windows_drive_ramdisk");
        }
        if fs_kind != FilesystemKind::Local {
            return (fs_kind, StorageMedium::Unknown, "windows_drive_type");
        }
        let (root_opt, is_unc) = parse_windows_path_root(&effective);
        if is_unc {
            return (
                FilesystemKind::Network,
                StorageMedium::NetworkOrTape,
                "windows_unc",
            );
        }
        let Some(dev_path) = root_opt.as_deref().and_then(windows_volume_device_path) else {
            return (fs_kind, StorageMedium::Unknown, "windows_drive_type");
        };
        let med = probe_volume_seek_penalty(&dev_path);
        (fs_kind, med, "windows_seek_penalty")
    }

    pub fn probe_open_file(
        file: &File,
        path: Option<&Path>,
    ) -> (FilesystemKind, StorageMedium, &'static str) {
        const VOLUME_NAME_DOS: u32 = 0x0;
        const VOLUME_NAME_GUID: u32 = 0x1;

        let info = file_info_by_handle(file);
        let file_attrs = info.as_ref().map_or(0, |i| i.file_attributes);
        let volume_serial = info.as_ref().map_or(0, |i| i.volume_serial_number);

        let handle_dos = final_path_for_handle(file, VOLUME_NAME_DOS);
        let (fs_kind, drive_type) = handle_dos
            .as_deref()
            .map(Path::new)
            .or(path)
            .map(detect_drive_type_for_path)
            .unwrap_or((FilesystemKind::Unknown, 0));

        if is_windows_offline_attributes(file_attrs) {
            return (
                fs_kind,
                StorageMedium::NetworkOrTape,
                "windows_offline_attr",
            );
        }
        if fs_kind == FilesystemKind::Network {
            return (
                fs_kind,
                StorageMedium::NetworkOrTape,
                "windows_drive_remote",
            );
        }
        if drive_type == WINDOWS_DRIVE_RAMDISK {
            return (fs_kind, StorageMedium::SolidState, "windows_drive_ramdisk");
        }
        if fs_kind != FilesystemKind::Local {
            return (fs_kind, StorageMedium::Unknown, "windows_drive_type");
        }
        if volume_serial != 0 {
            if let Some(cached) = WINDOWS_VOL_CACHE.get(&volume_serial) {
                return (fs_kind, cached, "windows_seek_penalty_cached");
            }
        }
        let handle_guid = final_path_for_handle(file, VOLUME_NAME_GUID).or(handle_dos);
        let owned_raw;
        let raw: &str = if let Some(ref resolved) = handle_guid {
            resolved.as_str()
        } else if let Some(p) = path {
            owned_raw = p.to_string_lossy().into_owned();
            &owned_raw
        } else {
            return (fs_kind, StorageMedium::Unknown, "windows_drive_type");
        };
        let cwd = std::env::current_dir().ok();
        let effective = resolve_relative_with_cwd(raw, cwd.as_deref());
        let (root_opt, is_unc) = parse_windows_path_root(&effective);
        if is_unc {
            return (
                FilesystemKind::Network,
                StorageMedium::NetworkOrTape,
                "windows_unc",
            );
        }
        let Some(dev_path) = root_opt.as_deref().and_then(windows_volume_device_path) else {
            return (fs_kind, StorageMedium::Unknown, "windows_drive_type");
        };
        let med = if volume_serial != 0 {
            WINDOWS_VOL_CACHE
                .get_or_insert_with(volume_serial, || probe_volume_seek_penalty(&dev_path))
        } else {
            probe_volume_seek_penalty(&dev_path)
        };
        (fs_kind, med, "windows_seek_penalty")
    }
}

/// Issue sequential OS readahead advice on an open file when available (Linux `POSIX_FADV_SEQUENTIAL`).
#[inline]
pub fn advise_file_sequential(file: &File) {
    #[cfg(target_os = "linux")]
    linux_probe::advise_sequential(file);
    #[cfg(not(target_os = "linux"))]
    let _ = file;
}

/// Probe an already-open [`File`] for its filesystem kind, storage medium, and resolved read strategy.
pub fn probe_open_file_storage(
    file: &File,
    path: Option<&Path>,
    policy: StorageIoPolicy,
    config: &StorageMediumConfig,
) -> StorageProbeResult {
    let (fs_kind, medium, source) = {
        #[cfg(target_os = "linux")]
        {
            let _ = path;
            linux_probe::probe_open_file(file, config.max_sysfs_slave_depth)
        }
        #[cfg(target_os = "macos")]
        {
            let _ = path;
            macos_probe::probe_open_file(file, config.max_iokit_parent_steps)
        }
        #[cfg(target_os = "windows")]
        {
            windows_probe::probe_open_file(file, path)
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        {
            let _ = (file, path);
            (FilesystemKind::Unknown, StorageMedium::Unknown, "generic")
        }
    };
    let read_strategy = resolve_read_strategy(fs_kind, medium, policy, config);
    StorageProbeResult {
        path: path
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<open_fd>".to_string()),
        filesystem_kind: fs_kind,
        medium,
        policy,
        read_strategy,
        mmap_allowed: read_strategy.uses_mmap(),
        sequential_read_buffer_bytes: config.sequential_read_buffer_bytes,
        probe_source: source.to_string(),
    }
}

fn find_existing_ancestor(path: &Path) -> PathBuf {
    for anc in path.ancestors() {
        if !anc.as_os_str().is_empty() && anc.exists() {
            return anc.to_path_buf();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// Probe the storage medium and read policy for `path` (or the current working directory if `None`).
pub fn probe_storage_medium_with_config(
    path: Option<&Path>,
    policy: Option<StorageIoPolicy>,
    config: &StorageMediumConfig,
) -> StorageProbeResult {
    let eff_policy = policy.unwrap_or(config.default_policy);
    let target = match path {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    };
    let existing = if target.exists() {
        target.clone()
    } else {
        find_existing_ancestor(&target)
    };

    if let Ok(file) = File::open(&existing) {
        let mut res = probe_open_file_storage(&file, Some(&target), eff_policy, config);
        res.path = target.display().to_string();
        return res;
    }

    #[cfg(target_os = "windows")]
    {
        let (fs_kind, medium, source) = windows_probe::probe_path_only(&existing);
        let read_strategy = resolve_read_strategy(fs_kind, medium, eff_policy, config);
        return StorageProbeResult {
            path: target.display().to_string(),
            filesystem_kind: fs_kind,
            medium,
            policy: eff_policy,
            read_strategy,
            mmap_allowed: read_strategy.uses_mmap(),
            sequential_read_buffer_bytes: config.sequential_read_buffer_bytes,
            probe_source: source.to_string(),
        };
    }

    #[cfg(not(target_os = "windows"))]
    {
        let read_strategy = resolve_read_strategy(
            FilesystemKind::Unknown,
            StorageMedium::Unknown,
            eff_policy,
            config,
        );
        StorageProbeResult {
            path: target.display().to_string(),
            filesystem_kind: FilesystemKind::Unknown,
            medium: StorageMedium::Unknown,
            policy: eff_policy,
            read_strategy,
            mmap_allowed: read_strategy.uses_mmap(),
            sequential_read_buffer_bytes: config.sequential_read_buffer_bytes,
            probe_source: "unreadable_fallback".to_string(),
        }
    }
}

/// Probe the storage medium for `path` (or cwd if `None`) using environment-resolved configuration.
pub fn probe_storage_medium(path: Option<&Path>) -> StorageProbeResult {
    let config = StorageMediumConfig::from_env();
    probe_storage_medium_with_config(path, Some(config.default_policy), &config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_fs_classification_covers_network_fuse_local_and_unknown() {
        assert_eq!(classify_linux_fs_type(0x6969), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0x0BD0_0BD0), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0x4750_4653), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0x1983_0326), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0x00C3_6400), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0xFF53_4D42), FilesystemKind::Network);
        assert_eq!(
            classify_linux_fs_type(0xFFFF_FFFF_FF53_4D42),
            FilesystemKind::Network
        );
        assert_eq!(classify_linux_fs_type(0xFE53_4D42), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0x0102_1997), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0x6573_5546), FilesystemKind::Fuse);
        assert_eq!(classify_linux_fs_type(0x6573_5543), FilesystemKind::Fuse);
        assert_eq!(classify_linux_fs_type(0xEF53), FilesystemKind::Local);
        assert_eq!(classify_linux_fs_type(0x5846_5342), FilesystemKind::Local);
        assert_eq!(classify_linux_fs_type(0x9123_683E), FilesystemKind::Local);
        assert_eq!(classify_linux_fs_type(0x0102_1994), FilesystemKind::Local);
        assert_eq!(classify_linux_fs_type(0x1234_5678), FilesystemKind::Unknown);
        assert!(FilesystemKind::Local.is_mmap_safe());
        assert!(!FilesystemKind::Network.is_mmap_safe());
        assert!(!FilesystemKind::Fuse.is_mmap_safe());
        assert!(!FilesystemKind::Unknown.is_mmap_safe());
    }

    #[test]
    fn macos_fs_classification_covers_network_fuse_local_and_unknown() {
        assert_eq!(classify_macos_fs_name("nfs"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("smbfs"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("lustre"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("gpfs"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("beegfs"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("ceph"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("glusterfs"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("9p"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("macfuse"), FilesystemKind::Fuse);
        assert_eq!(classify_macos_fs_name("osxfuse"), FilesystemKind::Fuse);
        assert_eq!(classify_macos_fs_name("fuse-t"), FilesystemKind::Fuse);
        assert_eq!(classify_macos_fs_name("sshfs"), FilesystemKind::Fuse);
        assert_eq!(classify_macos_fs_name("apfs"), FilesystemKind::Local);
        assert_eq!(classify_macos_fs_name("hfs"), FilesystemKind::Local);
        assert_eq!(classify_macos_fs_name("tmpfs"), FilesystemKind::Local);
        assert_eq!(classify_macos_fs_name("mystery"), FilesystemKind::Unknown);
    }

    #[test]
    fn windows_drive_and_unc_classification_work() {
        assert_eq!(
            parse_windows_path_root(r"\\server\share\data.grib2"),
            (None, true)
        );
        assert_eq!(
            parse_windows_path_root(r"\\?\UNC\server\share\data.grib2"),
            (None, true)
        );
        assert_eq!(
            parse_windows_path_root(r"\\?\c:\data\a.grib2"),
            (Some("C:\\".to_string()), false)
        );
        assert_eq!(
            parse_windows_path_root(r"//./d:/data/a.grib2"),
            (Some("D:\\".to_string()), false)
        );
        assert_eq!(
            parse_windows_path_root(r"\\?\Volume{1234-5678}\data.grib2"),
            (Some(r"\\?\Volume{1234-5678}\".to_string()), false)
        );
        assert_eq!(
            classify_windows_drive_type(WINDOWS_DRIVE_FIXED, true),
            FilesystemKind::Network
        );
        assert_eq!(
            classify_windows_drive_type(WINDOWS_DRIVE_REMOTE, false),
            FilesystemKind::Network
        );
        assert_eq!(
            classify_windows_drive_type(WINDOWS_DRIVE_FIXED, false),
            FilesystemKind::Local
        );
        assert_eq!(
            classify_windows_drive_type(WINDOWS_DRIVE_RAMDISK, false),
            FilesystemKind::Local
        );
        assert_eq!(
            classify_windows_drive_type(0, false),
            FilesystemKind::Unknown
        );
    }

    #[test]
    fn read_strategy_routing_protects_hdd_and_network_while_keeping_ssd_mmap() {
        let cfg = StorageMediumConfig::default();
        assert_eq!(
            resolve_read_strategy(
                FilesystemKind::Local,
                StorageMedium::SolidState,
                StorageIoPolicy::Auto,
                &cfg,
            ),
            ReadStrategy::MmapRandom
        );
        assert_eq!(
            resolve_read_strategy(
                FilesystemKind::Local,
                StorageMedium::Rotational,
                StorageIoPolicy::Auto,
                &cfg,
            ),
            ReadStrategy::SequentialRead
        );
        assert_eq!(
            resolve_read_strategy(
                FilesystemKind::Network,
                StorageMedium::NetworkOrTape,
                StorageIoPolicy::Auto,
                &cfg,
            ),
            ReadStrategy::SequentialRead
        );
        assert_eq!(
            resolve_read_strategy(
                FilesystemKind::Fuse,
                StorageMedium::NetworkOrTape,
                StorageIoPolicy::Auto,
                &cfg,
            ),
            ReadStrategy::SequentialRead
        );
        assert_eq!(
            resolve_read_strategy(
                FilesystemKind::Unknown,
                StorageMedium::Unknown,
                StorageIoPolicy::Auto,
                &cfg,
            ),
            ReadStrategy::SequentialRead
        );
        assert_eq!(
            resolve_read_strategy(
                FilesystemKind::Local,
                StorageMedium::Unknown,
                StorageIoPolicy::Auto,
                &cfg,
            ),
            ReadStrategy::MmapSequential
        );
        let strict_cfg = StorageMediumConfig {
            mmap_local_unknown: false,
            ..cfg
        };
        assert_eq!(
            resolve_read_strategy(
                FilesystemKind::Local,
                StorageMedium::Unknown,
                StorageIoPolicy::Auto,
                &strict_cfg,
            ),
            ReadStrategy::SequentialRead
        );
        assert_eq!(
            resolve_read_strategy(
                FilesystemKind::Network,
                StorageMedium::NetworkOrTape,
                StorageIoPolicy::ForceMmap,
                &cfg,
            ),
            ReadStrategy::MmapRandom
        );
        assert_eq!(
            resolve_read_strategy(
                FilesystemKind::Local,
                StorageMedium::SolidState,
                StorageIoPolicy::ForceSequential,
                &cfg,
            ),
            ReadStrategy::SequentialRead
        );
    }

    #[test]
    fn policy_parsing_and_concurrency_recommendations() {
        let cfg = StorageMediumConfig::default();
        assert_eq!(
            StorageIoPolicy::parse("auto").unwrap(),
            StorageIoPolicy::Auto
        );
        assert_eq!(
            StorageIoPolicy::parse("force-sequential").unwrap(),
            StorageIoPolicy::ForceSequential
        );
        assert_eq!(
            StorageIoPolicy::parse("MMAP").unwrap(),
            StorageIoPolicy::ForceMmap
        );
        assert!(StorageIoPolicy::parse("bogus").is_err());

        assert_eq!(
            recommend_io_concurrency_for_medium(
                FilesystemKind::Local,
                StorageMedium::SolidState,
                8,
                &cfg,
            ),
            None
        );
        assert_eq!(
            recommend_io_concurrency_for_medium(
                FilesystemKind::Local,
                StorageMedium::Rotational,
                8,
                &cfg,
            ),
            Some(1)
        );
        assert_eq!(
            recommend_io_concurrency_for_medium(
                FilesystemKind::Network,
                StorageMedium::NetworkOrTape,
                8,
                &cfg,
            ),
            Some(2)
        );
        assert_eq!(linux_dev_major_minor((8 << 8) | 1), (8, 1));
        assert_eq!(linux_dev_major_minor((259 << 8) | 0), (259, 0));
    }

    #[test]
    fn offline_stub_and_platform_helpers() {
        assert!(!is_linux_offline_stub(FilesystemKind::Local, 4096, 0));
        assert!(is_linux_offline_stub(FilesystemKind::Network, 4096, 0));
        assert!(is_linux_offline_stub(FilesystemKind::Fuse, 1024, 0));

        let mountinfo = "\
32 24 8:1 / / rw - ext4 /dev/sda1 rw\n\
35 24 0:42 / /mnt/archive rw - fuse.ltfs /dev/nst0 rw\n";
        assert!(!linux_mountinfo_is_tape(mountinfo, 8, 1));
        assert!(linux_mountinfo_is_tape(mountinfo, 0, 42));

        assert!(is_macos_dataless_flags(MACOS_SF_DATALESS));
        assert_eq!(
            parse_macos_bsd_disk_name("/dev/disk3s1s1"),
            Some("disk3s1s1")
        );
        assert_eq!(
            parse_macos_medium_type("Solid State"),
            StorageMedium::SolidState
        );
        assert_eq!(
            parse_macos_medium_type("Rotational"),
            StorageMedium::Rotational
        );
        assert!(is_windows_offline_attributes(
            WINDOWS_FILE_ATTRIBUTE_OFFLINE
        ));
        assert_eq!(
            windows_volume_device_path(r"c:\").as_deref(),
            Some(r"\\.\C:")
        );
        assert_eq!(parse_windows_seek_penalty(0), StorageMedium::SolidState);
        assert_eq!(parse_windows_seek_penalty(1), StorageMedium::Rotational);
    }

    #[cfg(unix)]
    #[test]
    fn sysfs_slaves_traversal_handles_hdd_ssd_and_cycles() {
        use std::os::unix::fs::symlink;

        let dir = std::env::temp_dir().join(format!(
            "gribx_sysfs_test_{}_{}",
            std::process::id(),
            DEFAULT_MAX_SYSFS_SLAVE_DEPTH
        ));
        crate::test_support::remove_dir_recursive(&dir);
        let make_dev = |name: &str, rot: Option<&str>| {
            let d = dir.join(name);
            std::fs::create_dir_all(d.join("slaves")).unwrap();
            if let Some(v) = rot {
                std::fs::create_dir_all(d.join("queue")).unwrap();
                std::fs::write(d.join("queue").join("rotational"), v).unwrap();
            }
            d
        };

        let nvme0 = make_dev("nvme0n1", Some("0\n"));
        let hdd0 = make_dev("sda", Some("1\n"));
        let dm_hdd = make_dev("dm-hdd", Some("0\n"));
        symlink(&hdd0, dm_hdd.join("slaves").join("sda")).unwrap();
        assert_eq!(
            probe_sysfs_medium_at(&dm_hdd, DEFAULT_MAX_SYSFS_SLAVE_DEPTH),
            StorageMedium::Rotational
        );

        let md_ssd = make_dev("md-ssd", None);
        symlink(&nvme0, md_ssd.join("slaves").join("nvme0n1")).unwrap();
        assert_eq!(
            probe_sysfs_medium_at(&md_ssd, DEFAULT_MAX_SYSFS_SLAVE_DEPTH),
            StorageMedium::SolidState
        );

        let cyc_a = make_dev("cyc-a", Some("0\n"));
        let cyc_b = make_dev("cyc-b", None);
        symlink(&cyc_b, cyc_a.join("slaves").join("cyc-b")).unwrap();
        symlink(&cyc_a, cyc_b.join("slaves").join("cyc-a")).unwrap();
        assert_eq!(
            probe_sysfs_medium_at(&cyc_a, DEFAULT_MAX_SYSFS_SLAVE_DEPTH),
            StorageMedium::Unknown
        );

        crate::test_support::remove_dir_recursive(&dir);
    }

    #[test]
    fn live_probe_storage_medium_succeeds_for_cwd() {
        let res = probe_storage_medium(Some(Path::new(".")));
        assert!(!res.probe_source.is_empty());
        assert_eq!(res.policy, StorageIoPolicy::Auto);
    }

    #[test]
    fn grib_file_storage_policy_routes_sequential_vs_mmap_bit_exactly() {
        use flate2::write::GzEncoder;
        use flate2::Compression;
        use std::io::Write;

        let dir = std::env::temp_dir().join(format!("gribx_policy_io_{}", std::process::id()));
        crate::test_support::remove_dir_recursive(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut spec = crate::encode::Grib2EncodeSpec::default();
        spec.parameter_category = 0;
        spec.parameter_number = 0;
        spec.type_of_first_fixed_surface = 100;
        spec.scale_factor_of_first_fixed_surface = Some(0);
        spec.scaled_value_of_first_fixed_surface = Some(50000);
        spec.grid = crate::encode::GridSpec::RegularLl {
            ni: 3,
            nj: 2,
            lat_first: 20.0,
            lat_last: 10.0,
            lon_first: 0.0,
            lon_last: 20.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let vals1 = vec![250.0_f64, 255.0, 260.0, 265.0, 270.0, 275.0];
        let vals2 = vec![280.0_f64, 285.0, 290.0, 295.0, 300.0, 305.0];
        let packing = crate::encode::PackingSpec::Simple {
            bits_per_value: 16,
            decimal_scale_factor: 0,
        };
        let msg1 = crate::encode::encode_grib2_message(
            crate::encode::InputValues::F64(&vals1),
            &spec,
            packing,
        )
        .unwrap();
        let msg2 = crate::encode::encode_grib2_message(
            crate::encode::InputValues::F64(&vals2),
            &spec,
            packing,
        )
        .unwrap();
        let mut combined = Vec::with_capacity(msg1.len() + msg2.len());
        combined.extend_from_slice(&msg1);
        combined.extend_from_slice(&msg2);

        let plain_path = dir.join("sample.grib2");
        std::fs::write(&plain_path, &combined).unwrap();

        let gz_path = dir.join("sample.grib2.gz");
        {
            let gz_file = File::create(&gz_path).unwrap();
            let mut enc = GzEncoder::new(gz_file, Compression::fast());
            enc.write_all(&combined).unwrap();
            enc.finish().unwrap();
        }

        let seq_cfg = StorageMediumConfig {
            sequential_read_buffer_bytes: MIN_SEQUENTIAL_READ_BUFFER_BYTES,
            ..StorageMediumConfig::default()
        };
        let seq_gf = crate::header::GribFile::open_with_storage_policy(
            &plain_path,
            false,
            StorageIoPolicy::ForceSequential,
            &seq_cfg,
        )
        .unwrap();
        let mmap_gf = crate::header::GribFile::open_with_storage_policy(
            &plain_path,
            false,
            StorageIoPolicy::ForceMmap,
            &StorageMediumConfig::default(),
        )
        .unwrap();

        assert!(!seq_gf.is_mmap_backed());
        assert!(mmap_gf.is_mmap_backed());
        assert_eq!(seq_gf.submessages().len(), 2);
        assert_eq!(mmap_gf.submessages().len(), 2);
        assert_eq!(seq_gf.as_bytes(), mmap_gf.as_bytes());

        // Container (.grib2.gz) sequential path also decodes identically without mmap
        let seq_gz = crate::header::GribFile::open_with_storage_policy(
            &gz_path,
            false,
            StorageIoPolicy::ForceSequential,
            &seq_cfg,
        )
        .unwrap();
        assert!(!seq_gz.is_mmap_backed());
        assert_eq!(seq_gz.submessages().len(), 2);
        assert_eq!(seq_gz.as_bytes(), mmap_gf.as_bytes());

        crate::test_support::remove_dir_recursive(&dir);
    }
}
