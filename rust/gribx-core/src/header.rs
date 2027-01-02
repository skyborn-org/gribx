//! Zero-copy `Mmap` GRIB1 & GRIB2 scanner, stateful multi-field submessage indexer,
//! and full `cfgrib 0.9.15.1` 73-key metadata extractor.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use md5::{Digest, Md5};
use memmap2::Mmap;
#[cfg(unix)]
use memmap2::{Advice, UncheckedAdvice};

use gribx_registry::time::grib1_date;
use gribx_registry::{
    compute_g2_level_from_surfaces, compute_g2_surface_level, resolve_grib1, resolve_grib2,
    ConceptCache, Grib1Fields, Grib2Fields, Registry, ResolvedMetadata, StepValue,
};

use crate::bitstream::{f32_be, signed2_opt, signed4, u16_be, u24_be, u32_be, u64_be};
use crate::error::HeaderError;
use crate::grid::{
    grib1_pv_offset_and_len_with_centre, grib2_sec4_has_pv_tail,
    grib2_sec4_is_gen_vert_height_coords, is_gen_vert_height_surface, parse_grib1_grid_with_centre,
    parse_grib2_gen_vert_height_coords_with_surface, parse_grib2_grid, read_grib1_pv_with_centre,
    read_grib2_pv, read_grib2_pv_with_surface, GenVertHeightCoords, GridInfo,
};
use crate::local_sec2::{
    parse_expver_bytes, parse_grib1_local, parse_grib2_section2, scan_grib1_local_header,
    scan_grib2_sec2_header, LocalSectionInfo,
};
use crate::pdt_ext::{
    extract_grib2_pdt_tier1, parse_grib2_pdt_full, parse_grib2_satellite_pdt, SatellitePdtInfo,
    SpecializedPdtInfo,
};

/// Byte span of one GRIB section inside [`GribFile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionSpan {
    pub offset: usize,
    pub len: usize,
}

impl SectionSpan {
    #[inline]
    pub fn slice<'a>(&self, data: &'a [u8]) -> &'a [u8] {
        &data[self.offset..self.offset + self.len]
    }
}

/// Self-contained byte index for one GRIB1 message or one GRIB2 submessage.
#[derive(Debug, Clone)]
pub struct SubmessageRef {
    pub msg_offset: usize,
    pub msg_len: usize,
    pub sub_index: u32,
    pub edition: u8,
    pub discipline: u8,
    /// `sections[1..=4]` populated for GRIB1; `sections[1..=7]` populated for GRIB2.
    pub sections: [Option<SectionSpan>; 8],
    pub md5_grid_section: [u8; 16],
}

/// Full 73-key `cfgrib`-compatible metadata record for one submessage.
#[derive(Debug, Clone)]
pub struct SubmessageMeta {
    pub resolved: ResolvedMetadata,
    pub top_level: f64,
    pub bottom_level: f64,
    pub grid: GridInfo,
    pub packing_type: String,
    pub bits_per_value: u8,
    pub drt_number: Option<u16>,
    pub ieee_precision: Option<u8>,
    pub missing_value: f64,
    pub bitmap_present: bool,
    pub number_of_missing: usize,
    pub number_of_coded_values: usize,
    pub tables_version: Option<u8>,
    pub table2_version: Option<u8>,
    pub local_tables_version: Option<u8>,
    pub significance_of_reference_time: Option<u8>,
    pub production_status: Option<u8>,
    pub type_of_processed_data: Option<u8>,
    pub type_of_generating_process: Option<u8>,
    pub background_process: Option<u8>,
    pub generating_process_identifier: Option<u8>,
    pub missing_value_management_used: Option<u8>,
    pub primary_missing_value_substitute: Option<f64>,
    pub secondary_missing_value_substitute: Option<f64>,
    pub md5_grid_section: String,
    pub number: Option<i64>,
    pub total_number: Option<i64>,
    pub direction_number: Option<i64>,
    pub frequency_number: Option<i64>,
    pub number_of_directions: Option<i64>,
    pub number_of_frequencies: Option<i64>,
    pub pv: Option<Arc<[f64]>>,
    pub has_pv: bool,
    pub gen_vert_height_coords: Option<GenVertHeightCoords>,
    pub satellite: Option<SatellitePdtInfo>,
    pub local: Option<LocalSectionInfo>,
    pub specialized_pdt: Option<SpecializedPdtInfo>,
    pub pdt_supported: bool,
    pub calendar_id_present: bool,
    pub calendar_identification_template_number: Option<u16>,
    pub type_of_calendar: Option<u8>,
    pub paleontological_offset: Option<i16>,
    pub msg_offset: usize,
    pub msg_len: usize,
    pub sub_index: u32,
}

impl SubmessageMeta {
    /// Return `true` when preserving exact decoded precision requires `float64`
    /// (`bitsPerValue > 24` or IEEE 64/128-bit float packing).
    #[inline]
    pub fn needs_float64(&self) -> bool {
        self.bits_per_value > 24 || self.ieee_precision.is_some_and(|p| p >= 2)
    }

    /// Return `true` when `PVPresent == 1` per WMO/ecCodes (`section.4.def:135-158`).
    ///
    /// GRIB2 `typeOfFirstFixedSurface == 150` (`genVertHeightCoords == 1`) always has
    /// `PVPresent == 0`, even when `NV == 6` (`nlev`, `numberOfVGridUsed`, `uuidOfVGrid`).
    #[inline]
    pub fn pv_present(&self) -> bool {
        self.has_pv && !is_gen_vert_height_surface(self.resolved.type_of_first_fixed_surface)
    }
}

/// Scalar or MARS range value used in [`FilterClause`] choices.
#[derive(Debug, Clone, PartialEq)]
pub enum FilterScalarValue {
    Int(i64),
    Float(f64),
    Str(String),
    DateRange {
        start_days: i64,
        end_days: i64,
        step_days: i64,
    },
    IntRange {
        start: i64,
        end: i64,
        step: i64,
    },
    FloatRange {
        start: f64,
        end: f64,
        step: f64,
    },
}

/// Optional `:int` / `:float` / `:str` type cast suffix on a `filter_by_keys` key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterKeyCast {
    None,
    Int,
    Float,
    Str,
}

/// One `key[:cast] in choices` predicate inside [`FilterPredicate`].
#[derive(Debug, Clone, PartialEq)]
pub struct FilterClause {
    pub raw_key: String,
    pub key: String,
    pub cast: FilterKeyCast,
    pub choices: Vec<FilterScalarValue>,
}

impl FilterClause {
    /// Parse `raw_key` (e.g. `"shortName"` or `"level:float"`) and choice values.
    /// Returns `None` if the `:type` cast suffix is unrecognized.
    pub fn new(raw_key: impl Into<String>, choices: Vec<FilterScalarValue>) -> Option<Self> {
        let raw_key = raw_key.into();
        let (key, cast) = match raw_key.split_once(':') {
            Some((k, "int")) => (k.to_string(), FilterKeyCast::Int),
            Some((k, "float")) => (k.to_string(), FilterKeyCast::Float),
            Some((k, "str")) => (k.to_string(), FilterKeyCast::Str),
            Some(_) => return None,
            None => (raw_key.clone(), FilterKeyCast::None),
        };
        Some(Self {
            raw_key,
            key,
            cast,
            choices,
        })
    }

    pub fn eq_int(raw_key: impl Into<String>, value: i64) -> Option<Self> {
        Self::new(raw_key, vec![FilterScalarValue::Int(value)])
    }

    pub fn eq_float(raw_key: impl Into<String>, value: f64) -> Option<Self> {
        Self::new(raw_key, vec![FilterScalarValue::Float(value)])
    }

    pub fn eq_str(raw_key: impl Into<String>, value: impl Into<String>) -> Option<Self> {
        Self::new(raw_key, vec![FilterScalarValue::Str(value.into())])
    }
}

/// One matched submessage returned by [`GribFile::resolve_metadata_filtered`],
/// carrying its original index in `GribFile::submessages()`.
#[derive(Debug, Clone)]
pub struct FilteredSubmessageMeta {
    pub index: usize,
    pub meta: SubmessageMeta,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tier1Key {
    Edition,
    SubCentre,
    DataDate,
    DataTime,
    Number,
    TotalNumber,
    Discipline,
    ParameterCategory,
    ParameterNumber,
    Table2Version,
    IndicatorOfParameter,
    TablesVersion,
    LocalTablesVersion,
    SignificanceOfReferenceTime,
    ProductionStatusOfProcessedData,
    ProductDefinitionTemplateNumber,
    TypeOfFirstFixedSurface,
    TypeOfSecondFixedSurface,
    Level,
    TopLevel,
    BottomLevel,
    LocalDefinitionNumber,
    ExperimentVersionNumber,
    ConstituentType,
    AerosolType,
    DirectionNumber,
    FrequencyNumber,
    NumberOfDirections,
    NumberOfFrequencies,
    SatelliteSeries,
    SatelliteNumber,
    InstrumentType,
    NumberOfSpectralBands,
    MsgOffset,
    MsgLen,
    SubIndex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tier2Key {
    TypeOfLevel,
    ParamId,
    ShortName,
    Param,
    Centre,
    DataType,
    StepType,
    MarsClass,
    MarsType,
    MarsStream,
    DatasetForLocal,
    Mtg2Switch,
    BitmapPresent,
    NumberOfMissing,
    NumberOfCodedValues,
    TypeOfProcessedData,
    MissingValueManagementUsed,
    PvPresent,
}

/// Conservative two-tier predicate for [`GribFile::resolve_metadata_filtered`].
///
/// - **Tier-1**: evaluates unambiguous raw Section 0/1/2/4 header bytes before any Section 3
///   grid parsing, MD5 hex formatting, `pv` reading, or Registry concept evaluation.
/// - **Tier-2**: evaluates only requested concept keys (`shortName`, `paramId`, `typeOfLevel`,
///   `centre`, `dataType`, `stepType`, `marsClass`, `marsType`, `marsStream`, etc.) on a
///   zero-`HashMap`-alloc header view before Section 3 grid parsing or `SubmessageMeta` build.
/// - **Safety**: any non-whitelisted, computed, or context-dependent key (`step`, `time`,
///   `valid_time`, `packingType`, `gridType`, etc.) sets `can_pushdown = false` and is safely
///   evaluated in post-filtering so zero false negatives can ever occur.
#[derive(Debug, Clone, Default)]
pub struct FilterPredicate {
    clauses: Vec<FilterClause>,
    /// `true` iff every clause in `clauses` is on the safe Tier-1/Tier-2 pushdown whitelist.
    pub can_pushdown: bool,
    /// `true` if any clause refers to a key unknown to `gribx-core` `SubmessageMeta`.
    pub has_unknown_keys: bool,
    tier1: Vec<(Tier1Key, FilterKeyCast, Vec<FilterScalarValue>)>,
    tier2: Vec<(Tier2Key, FilterKeyCast, Vec<FilterScalarValue>)>,
    post: Vec<(FilterClause, bool)>,
}

impl FilterPredicate {
    /// Empty predicate matching all submessages.
    pub fn empty() -> Self {
        Self {
            clauses: Vec::new(),
            can_pushdown: true,
            has_unknown_keys: false,
            tier1: Vec::new(),
            tier2: Vec::new(),
            post: Vec::new(),
        }
    }

    /// Build a conservative two-tier [`FilterPredicate`] from [`FilterClause`] entries.
    pub fn new(clauses: Vec<FilterClause>) -> Self {
        let mut can_pushdown = true;
        let mut has_unknown_keys = false;
        let mut tier1 = Vec::new();
        let mut tier2 = Vec::new();
        let mut post = Vec::new();

        for clause in &clauses {
            if let Some(t1) = classify_tier1_key(&clause.key, clause.cast) {
                tier1.push((t1, clause.cast, clause.choices.clone()));
            } else if let Some(t2) = classify_tier2_key(&clause.key, clause.cast) {
                tier2.push((t2, clause.cast, clause.choices.clone()));
            } else {
                can_pushdown = false;
                let known_post = is_known_post_key(&clause.key, clause.cast);
                if !known_post {
                    has_unknown_keys = true;
                }
                post.push((clause.clone(), known_post));
            }
        }

        // Order Tier-2 cheapest-first: code tables & level concept before heavy paramId/shortName.
        tier2.sort_by_key(|(k, _, _)| tier2_cost_rank(*k));

        Self {
            clauses,
            can_pushdown,
            has_unknown_keys,
            tier1,
            tier2,
            post,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.clauses.is_empty()
    }

    #[inline]
    pub fn clauses(&self) -> &[FilterClause] {
        &self.clauses
    }

    /// Evaluate whether a resolved [`SubmessageMeta`] matches all known clauses in this predicate.
    pub fn matches_meta(&self, meta: &SubmessageMeta) -> bool {
        self.clauses
            .iter()
            .all(|clause| matches_clause_on_meta(meta, clause))
    }
}

/// Thread-safe borrowed byte buffer backing for zero-copy in-memory `GribFile` instances.
pub trait SharedBytes: Send + Sync {
    fn as_slice(&self) -> &[u8];
}

struct OwnedSharedBytes(Vec<u8>);

impl SharedBytes for OwnedSharedBytes {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

enum Backing {
    Empty,
    Mmap(Mmap),
    Owned(Vec<u8>),
    Shared(Arc<dyn SharedBytes>),
    Chunks(Vec<Arc<dyn SharedBytes>>),
}

/// Memory-mapped or owned GRIB file paired with its scanned submessage table.
pub struct GribFile {
    backing: Backing,
    submessages: Vec<SubmessageRef>,
    skipped_offsets: Vec<usize>,
    submessage_chunks: Vec<u32>,
    submessage_logical_offsets: Vec<usize>,
    stream_chunk_count: usize,
}

impl GribFile {
    /// Open a GRIB file using zero-copy `mmap` (or `Empty` for 0-byte files) and index all submessages.
    pub fn open(path: &Path) -> Result<Self, HeaderError> {
        Self::open_with_options(path, false)
    }

    /// Open a GRIB file (or `.zip`/`.tar`/`.grib.gz`/`.grib.zst` container) with explicit `skip_corrupted` recovery mode,
    /// dynamically routing SSD/RAM files through zero-copy `mmap` and rotational HDD or network/FUSE/tape mounts
    /// through sequential buffered reads.
    pub fn open_with_options(path: &Path, skip_corrupted: bool) -> Result<Self, HeaderError> {
        let config = crate::storage_medium::StorageMediumConfig::from_env();
        Self::open_with_storage_policy(path, skip_corrupted, config.default_policy, &config)
    }

    /// Open a GRIB file with an explicit [`crate::storage_medium::StorageIoPolicy`] and [`crate::storage_medium::StorageMediumConfig`].
    pub fn open_with_storage_policy(
        path: &Path,
        skip_corrupted: bool,
        policy: crate::storage_medium::StorageIoPolicy,
        config: &crate::storage_medium::StorageMediumConfig,
    ) -> Result<Self, HeaderError> {
        let file = File::open(path).map_err(|source| HeaderError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let meta = file.metadata().map_err(|source| HeaderError::Io {
            path: path.display().to_string(),
            source,
        })?;
        if meta.len() == 0 {
            return Ok(Self {
                backing: Backing::Empty,
                submessages: Vec::new(),
                skipped_offsets: Vec::new(),
                submessage_chunks: Vec::new(),
                submessage_logical_offsets: Vec::new(),
                stream_chunk_count: 0,
            });
        }

        let probe =
            crate::storage_medium::probe_open_file_storage(&file, Some(path), policy, config);
        match probe.read_strategy {
            crate::storage_medium::ReadStrategy::SequentialRead => {
                crate::storage_medium::advise_file_sequential(&file);
                let bytes = Self::read_file_sequentially(
                    &file,
                    meta.len(),
                    config.sequential_read_buffer_bytes,
                )
                .map_err(|source| HeaderError::Io {
                    path: path.display().to_string(),
                    source,
                })?;
                if bytes.is_empty() {
                    return Ok(Self {
                        backing: Backing::Empty,
                        submessages: Vec::new(),
                        skipped_offsets: Vec::new(),
                        submessage_chunks: Vec::new(),
                        submessage_logical_offsets: Vec::new(),
                        stream_chunk_count: 0,
                    });
                }
                let prefix_len = bytes.len().min(512);
                if prefix_len >= 4 && bytes.get(..4) == Some(b"GRIB".as_slice()) {
                    let (submessages, skipped_offsets) =
                        scan_bytes_with_mode(&bytes, skip_corrupted);
                    return Ok(Self {
                        backing: Backing::Owned(bytes),
                        submessages,
                        skipped_offsets,
                        submessage_chunks: Vec::new(),
                        submessage_logical_offsets: Vec::new(),
                        stream_chunk_count: 0,
                    });
                }
                if let Some(kind) =
                    crate::archive::detect_container_kind_from_prefix(&bytes[..prefix_len])
                {
                    let chunks = crate::archive::open_container_bytes_with_limits(
                        bytes,
                        path,
                        kind,
                        crate::archive::DEFAULT_MAX_ARCHIVE_MEMBERS,
                        crate::archive::resolve_max_archive_bytes()?,
                    )?;
                    return Ok(Self::from_container_chunks(chunks, skip_corrupted));
                }
                let (submessages, skipped_offsets) = scan_bytes_with_mode(&bytes, skip_corrupted);
                Ok(Self {
                    backing: Backing::Owned(bytes),
                    submessages,
                    skipped_offsets,
                    submessage_chunks: Vec::new(),
                    submessage_logical_offsets: Vec::new(),
                    stream_chunk_count: 0,
                })
            }
            crate::storage_medium::ReadStrategy::MmapRandom
            | crate::storage_medium::ReadStrategy::MmapSequential => {
                // SAFETY: Read-only mapping of a verified local immutable scientific data file.
                let mmap = unsafe { Mmap::map(&file) }.map_err(|source| HeaderError::Io {
                    path: path.display().to_string(),
                    source,
                })?;

                // O(1) fast path: plain GRIB files start with `b"GRIB"` and incur zero container inspection.
                let prefix_len = mmap.len().min(512);
                if prefix_len >= 4 && &mmap[..4] == b"GRIB" {
                    #[cfg(unix)]
                    {
                        let advice = match probe.read_strategy {
                            crate::storage_medium::ReadStrategy::MmapSequential => {
                                Advice::Sequential
                            }
                            _ => Advice::Random,
                        };
                        let _ = mmap.advise(advice);
                    }
                    let (submessages, skipped_offsets) =
                        scan_bytes_with_mode(&mmap[..], skip_corrupted);
                    return Ok(Self {
                        backing: Backing::Mmap(mmap),
                        submessages,
                        skipped_offsets,
                        submessage_chunks: Vec::new(),
                        submessage_logical_offsets: Vec::new(),
                        stream_chunk_count: 0,
                    });
                }

                if let Some(kind) =
                    crate::archive::detect_container_kind_from_prefix(&mmap[..prefix_len])
                {
                    let chunks = crate::archive::open_container_chunks(Arc::new(mmap), path, kind)?;
                    return Ok(Self::from_container_chunks(chunks, skip_corrupted));
                }

                #[cfg(unix)]
                {
                    let advice = match probe.read_strategy {
                        crate::storage_medium::ReadStrategy::MmapSequential => Advice::Sequential,
                        _ => Advice::Random,
                    };
                    let _ = mmap.advise(advice);
                }
                let (submessages, skipped_offsets) =
                    scan_bytes_with_mode(&mmap[..], skip_corrupted);
                Ok(Self {
                    backing: Backing::Mmap(mmap),
                    submessages,
                    skipped_offsets,
                    submessage_chunks: Vec::new(),
                    submessage_logical_offsets: Vec::new(),
                    stream_chunk_count: 0,
                })
            }
        }
    }

    /// Return `true` when this [`GribFile`] is backed by an OS memory map.
    #[inline]
    pub fn is_mmap_backed(&self) -> bool {
        matches!(self.backing, Backing::Mmap(_))
    }

    fn from_container_chunks(chunks: Vec<Arc<dyn SharedBytes>>, skip_corrupted: bool) -> Self {
        let mut iter = chunks.into_iter();
        match (iter.next(), iter.next()) {
            (None, _) => Self {
                backing: Backing::Empty,
                submessages: Vec::new(),
                skipped_offsets: Vec::new(),
                submessage_chunks: Vec::new(),
                submessage_logical_offsets: Vec::new(),
                stream_chunk_count: 0,
            },
            (Some(single), None) => Self::from_shared_with_options(single, skip_corrupted),
            (Some(first), Some(second)) => {
                let mut all = Vec::with_capacity(iter.len() + 2);
                all.push(first);
                all.push(second);
                all.extend(iter);
                Self::from_chunks_with_options(all, skip_corrupted)
            }
        }
    }

    fn read_file_sequentially(
        mut file: &File,
        expected_len: u64,
        chunk_bytes: usize,
    ) -> std::io::Result<Vec<u8>> {
        use std::io::Read;

        let cap = usize::try_from(expected_len).unwrap_or(0);
        let mut out = Vec::with_capacity(cap);
        let buf_size = chunk_bytes.clamp(
            crate::storage_medium::MIN_SEQUENTIAL_READ_BUFFER_BYTES,
            crate::storage_medium::MAX_SEQUENTIAL_READ_BUFFER_BYTES,
        );
        let mut buf = vec![0u8; buf_size];
        loop {
            match file.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if let Some(slice) = buf.get(..n) {
                        out.extend_from_slice(slice);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }

    /// Wrap an owned byte vector and index all submessages (used for in-memory tests).
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self::from_bytes_with_options(bytes, false)
    }

    /// Wrap an owned byte vector with explicit `skip_corrupted` recovery mode.
    pub fn from_bytes_with_options(bytes: Vec<u8>, skip_corrupted: bool) -> Self {
        let (submessages, skipped_offsets) = scan_bytes_with_mode(&bytes, skip_corrupted);
        Self {
            backing: Backing::Owned(bytes),
            submessages,
            skipped_offsets,
            submessage_chunks: Vec::new(),
            submessage_logical_offsets: Vec::new(),
            stream_chunk_count: 0,
        }
    }

    /// Wrap a thread-safe shared byte buffer with zero copies.
    pub fn from_shared(shared: Arc<dyn SharedBytes>) -> Self {
        Self::from_shared_with_options(shared, false)
    }

    /// Wrap a thread-safe shared byte buffer with explicit `skip_corrupted` recovery mode.
    pub fn from_shared_with_options(shared: Arc<dyn SharedBytes>, skip_corrupted: bool) -> Self {
        let (submessages, skipped_offsets) =
            scan_bytes_with_mode(shared.as_slice(), skip_corrupted);
        Self {
            backing: Backing::Shared(shared),
            submessages,
            skipped_offsets,
            submessage_chunks: Vec::new(),
            submessage_logical_offsets: Vec::new(),
            stream_chunk_count: 0,
        }
    }

    /// Index a logical GRIB byte stream split across multiple shared chunks without
    /// concatenating whole chunks, copying only rare messages that straddle chunk boundaries.
    pub fn from_chunks_with_options(
        chunks: Vec<Arc<dyn SharedBytes>>,
        skip_corrupted: bool,
    ) -> Self {
        let mut chunks_storage = chunks;
        let input_count = chunks_storage.len();
        let (submessages, skipped_offsets, submessage_chunks, submessage_logical_offsets, stitched) = {
            let stream = ChunkStream::new(&chunks_storage[..input_count]);
            scan_chunks_with_mode(&stream, skip_corrupted)
        };
        for buf in stitched {
            chunks_storage.push(Arc::new(OwnedSharedBytes(buf)));
        }
        Self {
            backing: Backing::Chunks(chunks_storage),
            submessages,
            skipped_offsets,
            submessage_chunks,
            submessage_logical_offsets,
            stream_chunk_count: input_count,
        }
    }

    /// Copy `dst.len()` bytes starting at cumulative `logical_offset` across the backing stream.
    pub fn read_logical_range(&self, logical_offset: usize, dst: &mut [u8]) -> bool {
        match &self.backing {
            Backing::Chunks(chunks) => {
                let stream = ChunkStream::new(&chunks[..self.stream_chunk_count]);
                stream.read_exact_into(logical_offset, dst)
            }
            _ => {
                let bytes = self.as_bytes();
                if logical_offset
                    .checked_add(dst.len())
                    .is_none_or(|end| end > bytes.len())
                {
                    return false;
                }
                dst.copy_from_slice(&bytes[logical_offset..logical_offset + dst.len()]);
                true
            }
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        backing_bytes(&self.backing)
    }

    /// Return the backing byte slice containing submessage `index`.
    #[inline]
    pub fn submessage_bytes(&self, index: usize) -> &[u8] {
        match &self.backing {
            Backing::Chunks(chunks) => {
                let chunk_idx = self.submessage_chunks[index] as usize;
                chunks[chunk_idx].as_slice()
            }
            _ => self.as_bytes(),
        }
    }

    /// Return the cumulative logical byte offset of submessage `index` across the full stream.
    #[inline]
    pub fn logical_msg_offset(&self, index: usize) -> usize {
        if let Some(&off) = self.submessage_logical_offsets.get(index) {
            off
        } else {
            self.submessages[index].msg_offset
        }
    }

    /// Lazily read vertical coordinate coefficients (`PV`) for submessage `index` without
    /// requiring `read_pv = true` when resolving full metadata.
    pub fn read_submessage_pv(&self, index: usize) -> Option<Vec<f64>> {
        let sub = self.submessages.get(index)?;
        let data = self.submessage_bytes(index);
        let pv = if sub.edition == 1 {
            let centre = grib1_centre(data, sub);
            sub.sections[2].map(|s| read_grib1_pv_with_centre(s.slice(data), centre))?
        } else {
            sub.sections[4].map(|s| read_grib2_pv(s.slice(data)))?
        };
        if pv.is_empty() {
            None
        } else {
            Some(pv)
        }
    }

    #[inline]
    pub fn submessages(&self) -> &[SubmessageRef] {
        &self.submessages
    }

    #[inline]
    pub fn skipped_offsets(&self) -> &[usize] {
        &self.skipped_offsets
    }

    /// Zero-copy raw GRIB2 Section 2 slice access for submessage `index` (`None` for GRIB1
    /// where Section 2 is the Grid Description Section, or when GRIB2 has no Section 2).
    #[inline]
    pub fn submessage_section2_bytes(&self, index: usize) -> Option<&[u8]> {
        let sub = self.submessages.get(index)?;
        if sub.edition != 2 {
            return None;
        }
        let data = self.submessage_bytes(index);
        sub.sections[2].map(|s| s.slice(data))
    }

    /// Zero-copy raw local-use byte slice access for submessage `index`:
    /// GRIB2 Section 2 or GRIB1 Section 1 local tail (`&sec1[40..]`).
    #[inline]
    pub fn submessage_local_bytes(&self, index: usize) -> Option<&[u8]> {
        let sub = self.submessages.get(index)?;
        let data = self.submessage_bytes(index);
        if sub.edition == 2 {
            sub.sections[2].map(|s| s.slice(data))
        } else {
            let sec1 = sub.sections[1]?.slice(data);
            (sec1.len() > 40).then(|| &sec1[40..])
        }
    }

    /// Conservative two-tier filtered metadata resolution.
    ///
    /// Evaluates Tier-1 raw header bytes and Tier-2 minimal concept lookups **before**
    /// parsing Section 3 grids, formatting MD5 hex strings, reading `pv`, or constructing
    /// full [`SubmessageMeta`] records for unmatched submessages.
    pub fn resolve_metadata_filtered(
        &self,
        reg: &Registry,
        prefer_local_concepts: bool,
        read_pv: bool,
        predicate: &FilterPredicate,
    ) -> Vec<FilteredSubmessageMeta> {
        if predicate.is_empty() {
            return self
                .resolve_all_meta(reg, prefer_local_concepts, read_pv)
                .into_iter()
                .enumerate()
                .map(|(index, meta)| FilteredSubmessageMeta { index, meta })
                .collect();
        }

        let needs_sec2_for_tier2 = !predicate.tier2.is_empty();
        let matches_pushdown = |i: usize, concept_cache: &mut ConceptCache| -> bool {
            let sub = &self.submessages[i];
            let data = self.submessage_bytes(i);
            let logical_offset = self.logical_msg_offset(i);
            if !eval_tier1(data, sub, logical_offset, &predicate.tier1) {
                return false;
            }
            if needs_sec2_for_tier2
                && !eval_tier2(
                    data,
                    sub,
                    reg,
                    prefer_local_concepts,
                    &predicate.tier2,
                    Some(concept_cache),
                )
            {
                return false;
            }
            true
        };

        let matched_indices: Vec<usize> = if self.submessages.len() >= 256
            && (!predicate.tier1.is_empty() || !predicate.tier2.is_empty())
        {
            let flags = crate::parallel::par_collect_with_init(
                self.submessages.len(),
                64,
                ConceptCache::new,
                |concept_cache, i| matches_pushdown(i, concept_cache),
            );
            flags
                .iter()
                .enumerate()
                .filter_map(|(i, &hit)| hit.then_some(i))
                .collect()
        } else {
            let mut concept_cache = ConceptCache::new();
            (0..self.submessages.len())
                .filter(|&i| matches_pushdown(i, &mut concept_cache))
                .collect()
        };

        if matched_indices.is_empty() {
            return Vec::new();
        }

        let cache_store = self.build_meta_caches(matched_indices.iter().copied(), read_pv);
        let caches = cache_store.as_ref();

        let mut resolved_items: Vec<FilteredSubmessageMeta> = if matched_indices.len() >= 256 {
            crate::parallel::par_collect_with_init(
                matched_indices.len(),
                64,
                ConceptCache::new,
                |concept_cache, pos| {
                    let i = matched_indices[pos];
                    let sub = &self.submessages[i];
                    let mut meta = extract_submessage_meta_cached(
                        self.submessage_bytes(i),
                        sub,
                        reg,
                        prefer_local_concepts,
                        read_pv,
                        Some(&caches),
                        Some(concept_cache),
                    );
                    meta.msg_offset = self.logical_msg_offset(i);
                    FilteredSubmessageMeta { index: i, meta }
                },
            )
        } else {
            let mut concept_cache = ConceptCache::new();
            matched_indices
                .iter()
                .map(|&i| {
                    let sub = &self.submessages[i];
                    let mut meta = extract_submessage_meta_cached(
                        self.submessage_bytes(i),
                        sub,
                        reg,
                        prefer_local_concepts,
                        read_pv,
                        Some(&caches),
                        Some(&mut concept_cache),
                    );
                    meta.msg_offset = self.logical_msg_offset(i);
                    FilteredSubmessageMeta { index: i, meta }
                })
                .collect()
        };

        if !predicate.post.is_empty() {
            resolved_items.retain(|item| {
                predicate
                    .post
                    .iter()
                    .all(|(clause, known)| !*known || matches_clause_on_meta(&item.meta, clause))
            });
        }

        resolved_items
    }

    fn build_meta_caches<'a>(
        &'a self,
        indices: impl IntoIterator<Item = usize>,
        read_pv: bool,
    ) -> OwnedMetaCaches<'a> {
        let mut grids: HashMap<(u8, [u8; 16], usize, Option<u16>), GridInfo> = HashMap::new();
        let mut md5_hex: HashMap<[u8; 16], String> = HashMap::new();
        let mut pvs: HashMap<(u8, &'a [u8]), Arc<[f64]>> = HashMap::new();

        for i in indices {
            let sub = &self.submessages[i];
            let data = self.submessage_bytes(i);
            let nv = submessage_nv(data, sub);
            let centre_key = grib1_centre(data, sub);
            grids
                .entry((sub.edition, sub.md5_grid_section, nv, centre_key))
                .or_insert_with(|| {
                    if sub.edition == 1 {
                        sub.sections[2]
                            .map(|s| parse_grib1_grid_with_centre(s.slice(data), centre_key))
                            .unwrap_or_default()
                    } else {
                        let sec3 = sub.sections[3].map(|s| s.slice(data)).unwrap_or(&[]);
                        parse_grib2_grid(sec3, nv)
                    }
                });
            md5_hex
                .entry(sub.md5_grid_section)
                .or_insert_with(|| hex_lower_16(&sub.md5_grid_section));
            if read_pv {
                if let Some(raw_pv) = raw_pv_slice(data, sub) {
                    pvs.entry((sub.edition, raw_pv)).or_insert_with(|| {
                        let vec = if sub.edition == 1 {
                            sub.sections[2]
                                .map(|s| read_grib1_pv_with_centre(s.slice(data), centre_key))
                                .unwrap_or_default()
                        } else {
                            let sec4 = sub.sections[4].map(|s| s.slice(data)).unwrap_or(&[]);
                            read_grib2_pv(sec4)
                        };
                        Arc::from(vec)
                    });
                }
            }
        }

        OwnedMetaCaches {
            grids,
            md5_hex,
            pvs,
        }
    }

    /// Resolve full metadata for all indexed submessages, reusing cached grids, `pv`,
    /// and MD5 hex strings across Rayon workers for large files.
    pub fn resolve_all_meta(
        &self,
        reg: &Registry,
        prefer_local_concepts: bool,
        read_pv: bool,
    ) -> Vec<SubmessageMeta> {
        let cache_store = self.build_meta_caches(0..self.submessages.len(), read_pv);
        let caches = cache_store.as_ref();

        if self.submessages.len() >= 256 {
            crate::parallel::par_collect_with_init(
                self.submessages.len(),
                64,
                ConceptCache::new,
                |concept_cache, i| {
                    let sub = &self.submessages[i];
                    let mut meta = extract_submessage_meta_cached(
                        self.submessage_bytes(i),
                        sub,
                        reg,
                        prefer_local_concepts,
                        read_pv,
                        Some(&caches),
                        Some(concept_cache),
                    );
                    meta.msg_offset = self.logical_msg_offset(i);
                    meta
                },
            )
        } else {
            let mut concept_cache = ConceptCache::new();
            self.submessages
                .iter()
                .enumerate()
                .map(|(i, sub)| {
                    let mut meta = extract_submessage_meta_cached(
                        self.submessage_bytes(i),
                        sub,
                        reg,
                        prefer_local_concepts,
                        read_pv,
                        Some(&caches),
                        Some(&mut concept_cache),
                    );
                    meta.msg_offset = self.logical_msg_offset(i);
                    meta
                })
                .collect()
        }
    }

    /// Release OS page-cache backing from process RSS for consumed `mmap` submessages.
    ///
    /// Only advises strictly interior page-aligned intervals so adjacent un-decoded
    /// submessages never lose their boundary pages.
    pub fn release_submessage_pages(&self, subs: &[&SubmessageRef]) {
        #[cfg(unix)]
        {
            let Backing::Mmap(ref mmap) = self.backing else {
                return;
            };
            const ALIGN: usize = if cfg!(target_arch = "aarch64") {
                65536
            } else {
                4096
            };
            let max_len = mmap.len();
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(subs.len());
            for sub in subs {
                let raw_start = sub.msg_offset;
                let raw_end = sub.msg_offset.saturating_add(sub.msg_len).min(max_len);
                let aligned_start = raw_start.saturating_add(ALIGN - 1) & !(ALIGN - 1);
                let aligned_end = raw_end & !(ALIGN - 1);
                if aligned_end > aligned_start {
                    ranges.push((aligned_start, aligned_end));
                }
            }
            if ranges.is_empty() {
                return;
            }
            ranges.sort_unstable_by_key(|&(s, _)| s);
            let advise_dontneed = |start: usize, end: usize| {
                // SAFETY: Consumed immutable file-backed pages have no active wave borrows
                // and any subsequent access re-faults identical immutable bytes from disk.
                unsafe {
                    let _ =
                        mmap.unchecked_advise_range(UncheckedAdvice::DontNeed, start, end - start);
                }
            };
            let mut cur_s = ranges[0].0;
            let mut cur_e = ranges[0].1;
            for &(s, e) in &ranges[1..] {
                if s <= cur_e {
                    cur_e = cur_e.max(e);
                } else {
                    advise_dontneed(cur_s, cur_e);
                    cur_s = s;
                    cur_e = e;
                }
            }
            advise_dontneed(cur_s, cur_e);
        }
        #[cfg(not(unix))]
        {
            let _ = subs;
        }
    }

    /// Prefetch OS page-cache ranges (`MADV_WILLNEED`) on Linux for a batch of submessage indices.
    ///
    /// No-op on non-Linux targets (such as macOS where `MADV_WILLNEED` can stall synchronously)
    /// and for non-`mmap` backings.
    pub fn prefetch_submessage_indices(&self, indices: &[usize]) {
        #[cfg(target_os = "linux")]
        {
            let Backing::Mmap(ref mmap) = self.backing else {
                return;
            };
            if indices.is_empty() {
                return;
            }
            const PAGE_SIZE: usize = if cfg!(target_arch = "aarch64") {
                65536
            } else {
                4096
            };
            let spans: Vec<(usize, usize)> = indices
                .iter()
                .filter_map(|&idx| {
                    let sub = self.submessages.get(idx)?;
                    (sub.msg_len > 0)
                        .then(|| (sub.msg_offset, sub.msg_offset.saturating_add(sub.msg_len)))
                })
                .collect();
            for (s, e) in coalesce_prefetch_ranges(&spans, mmap.len(), PAGE_SIZE) {
                let _ = mmap.advise_range(Advice::WillNeed, s, e - s);
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = indices;
        }
    }

    /// Prefetch OS page-cache pages (`MADV_WILLNEED`) on Linux for one submessage when `msg_len >= 16 KiB`.
    ///
    /// No-op on non-Linux targets, for tiny submessages (`< 16 KiB`), and for non-`mmap` backings.
    pub fn prefetch_submessage_index(&self, index: usize) {
        #[cfg(target_os = "linux")]
        {
            let Backing::Mmap(ref mmap) = self.backing else {
                return;
            };
            let Some(sub) = self.submessages.get(index) else {
                return;
            };
            if sub.msg_len < 16 * 1024 {
                return;
            }
            const PAGE_SIZE: usize = if cfg!(target_arch = "aarch64") {
                65536
            } else {
                4096
            };
            if let Some((s, e)) = align_prefetch_span(
                sub.msg_offset,
                sub.msg_offset.saturating_add(sub.msg_len),
                mmap.len(),
                PAGE_SIZE,
            ) {
                let _ = mmap.advise_range(Advice::WillNeed, s, e - s);
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = index;
        }
    }
}

struct OwnedMetaCaches<'a> {
    grids: HashMap<(u8, [u8; 16], usize, Option<u16>), GridInfo>,
    md5_hex: HashMap<[u8; 16], String>,
    pvs: HashMap<(u8, &'a [u8]), Arc<[f64]>>,
}

impl<'a> OwnedMetaCaches<'a> {
    fn as_ref(&'a self) -> MetaResolveCaches<'a> {
        MetaResolveCaches {
            grids: &self.grids,
            md5_hex: &self.md5_hex,
            pvs: &self.pvs,
        }
    }
}

/// Open and resolve full submessage metadata for multiple GRIB files in parallel,
/// honoring the active scoped Rayon thread cap.
pub fn open_and_resolve_files_parallel(
    paths: &[PathBuf],
    reg: &Registry,
    prefer_local: bool,
    read_pv: bool,
    skip_corrupted: bool,
) -> Result<Vec<(Arc<GribFile>, Vec<SubmessageMeta>)>, HeaderError> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    if paths.len() == 1 {
        let gf = GribFile::open_with_options(&paths[0], skip_corrupted)?;
        let file = Arc::new(gf);
        let metas = file.resolve_all_meta(reg, prefer_local, read_pv);
        return Ok(vec![(file, metas)]);
    }
    let thread_cap = crate::planner::scoped_thread_cap().map(|c| c.min(paths.len().max(1)));
    crate::parallel::run_with_thread_cap(thread_cap, || {
        crate::parallel::par_try_collect(paths.len(), 1, |idx| {
            let gf = GribFile::open_with_options(&paths[idx], skip_corrupted)?;
            let file = Arc::new(gf);
            let metas = file.resolve_all_meta(reg, prefer_local, read_pv);
            Ok((file, metas))
        })
    })
}

#[inline]
fn align_prefetch_span(
    raw_start: usize,
    raw_end: usize,
    max_len: usize,
    page_size: usize,
) -> Option<(usize, usize)> {
    if max_len == 0 {
        return None;
    }
    let page = page_size.max(1);
    let start = raw_start.min(max_len);
    let end = raw_end.min(max_len);
    if end <= start {
        return None;
    }
    let aligned_start = (start / page) * page;
    let aligned_end = (((end - 1) / page) + 1).saturating_mul(page).min(max_len);
    (aligned_end > aligned_start).then_some((aligned_start, aligned_end))
}

/// Page-align byte spans outward (start down, end up clamped to `max_len`) and merge
/// sorted intervals only when `next_start <= cur_end.saturating_add(4096)`.
pub fn coalesce_prefetch_ranges(
    spans: &[(usize, usize)],
    max_len: usize,
    page_size: usize,
) -> Vec<(usize, usize)> {
    if spans.is_empty() || max_len == 0 {
        return Vec::new();
    }
    let mut ranges: Vec<(usize, usize)> = spans
        .iter()
        .filter_map(|&(s, e)| align_prefetch_span(s, e, max_len, page_size))
        .collect();
    if ranges.is_empty() {
        return Vec::new();
    }
    ranges.sort_unstable_by_key(|&(s, e)| (s, e));

    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    let (mut cur_s, mut cur_e) = ranges[0];
    for &(s, e) in &ranges[1..] {
        if s <= cur_e.saturating_add(4096) {
            cur_e = cur_e.max(e);
        } else {
            merged.push((cur_s, cur_e));
            cur_s = s;
            cur_e = e;
        }
    }
    merged.push((cur_s, cur_e));
    merged
}

#[inline]
fn backing_bytes(backing: &Backing) -> &[u8] {
    match backing {
        Backing::Empty => &[],
        Backing::Mmap(m) => &m[..],
        Backing::Owned(v) => v.as_slice(),
        Backing::Shared(s) => s.as_slice(),
        Backing::Chunks(chunks) => {
            if chunks.is_empty() {
                &[]
            } else if chunks.len() == 1 {
                chunks[0].as_slice()
            } else {
                #[expect(
                    clippy::panic,
                    reason = "legacy single-buffer GribFile::as_bytes API; multi-chunk callers must use submessage_bytes()"
                )]
                {
                    panic!(
                        "GribFile::as_bytes() is unsupported on multi-chunk Backing::Chunks ({} chunks); use submessage_bytes(index)",
                        chunks.len()
                    )
                }
            }
        }
    }
}

/// Phase-1 compatibility API: probe all GRIB messages/submessages in a file on disk using `mmap`.
pub fn probe_file(
    path: &Path,
    reg: &Registry,
    prefer_local_concepts: bool,
) -> Result<Vec<ResolvedMetadata>, HeaderError> {
    let gf = GribFile::open(path)?;
    Ok(gf
        .submessages()
        .iter()
        .enumerate()
        .map(|(i, sub)| {
            extract_submessage_meta(
                gf.submessage_bytes(i),
                sub,
                reg,
                prefer_local_concepts,
                false,
            )
            .resolved
        })
        .collect())
}

/// Phase-1 compatibility API: probe all GRIB1/GRIB2 messages from an in-memory slice.
pub fn probe_bytes(
    data: &[u8],
    reg: &Registry,
    prefer_local_concepts: bool,
) -> Result<Vec<ResolvedMetadata>, HeaderError> {
    let subs = scan_bytes(data);
    Ok(subs
        .iter()
        .map(|sub| extract_submessage_meta(data, sub, reg, prefer_local_concepts, false).resolved)
        .collect())
}

/// Scan `data` for all valid GRIB1 messages and GRIB2 submessages without decoding data payloads.
///
/// Handles Pitfall #1 (`>16 MiB` GRIB1 GRIBEX length hack) and Pitfall #4 (GRIB2 stateful Sec 1–6).
pub fn scan_bytes(data: &[u8]) -> Vec<SubmessageRef> {
    scan_bytes_with_mode(data, false).0
}

/// Scan `data` with configurable recovery when encountering corrupted GRIB messages.
///
/// When `skip_corrupted` is `true` and validation fails at `msg_start`, `msg_start` is
/// recorded in the returned `skipped_offsets` vector and scanning resumes at `msg_start + 4`.
pub fn scan_bytes_with_mode(data: &[u8], skip_corrupted: bool) -> (Vec<SubmessageRef>, Vec<usize>) {
    let mut out = Vec::new();
    let mut skipped = Vec::new();
    let mut gds_cache = GdsMd5Cache::new();
    let mut pos = 0usize;

    while pos + 8 <= data.len() {
        let Some(rel) = find_grib_magic(&data[pos..]) else {
            break;
        };
        let msg_start = pos + rel;
        if msg_start + 8 > data.len() {
            break;
        }
        let edition = data[msg_start + 7];
        match edition {
            1 => {
                if let Some((msg_end, sub)) = scan_grib1_message(data, msg_start, &mut gds_cache) {
                    out.push(sub);
                    pos = msg_end;
                } else if skip_corrupted {
                    skipped.push(msg_start);
                    pos = msg_start + 4;
                } else {
                    break;
                }
            }
            2 => {
                if msg_start + 16 > data.len() {
                    if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                let total_len = u64_be(&data[msg_start + 8..msg_start + 16]) as usize;
                let saved_len = out.len();
                let valid = total_len >= 20
                    && msg_start
                        .checked_add(total_len)
                        .is_some_and(|e| e <= data.len())
                    && scan_grib2_message(data, msg_start, total_len, &mut gds_cache, &mut out);
                if valid {
                    pos = msg_start + total_len;
                } else {
                    out.truncate(saved_len);
                    if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                    } else {
                        break;
                    }
                }
            }
            _ => {
                pos = msg_start + 4;
            }
        }
    }
    (out, skipped)
}

type ChunkScanResult = (
    Vec<SubmessageRef>,
    Vec<usize>,
    Vec<u32>,
    Vec<usize>,
    Vec<Vec<u8>>,
);

struct ChunkStream<'a> {
    chunks: &'a [Arc<dyn SharedBytes>],
    chunk_starts: Vec<usize>,
    total_len: usize,
}

impl<'a> ChunkStream<'a> {
    fn new(chunks: &'a [Arc<dyn SharedBytes>]) -> Self {
        let mut chunk_starts = Vec::with_capacity(chunks.len() + 1);
        let mut acc = 0usize;
        for c in chunks {
            chunk_starts.push(acc);
            acc += c.as_slice().len();
        }
        chunk_starts.push(acc);
        Self {
            chunks,
            chunk_starts,
            total_len: acc,
        }
    }

    #[inline]
    fn locate(&self, logical_pos: usize) -> Option<(usize, usize)> {
        if logical_pos >= self.total_len {
            return None;
        }
        let pp = self.chunk_starts.partition_point(|&s| s <= logical_pos);
        let idx = pp - 1;
        Some((idx, logical_pos - self.chunk_starts[idx]))
    }

    #[inline]
    fn read_byte(&self, logical_pos: usize) -> Option<u8> {
        let (idx, off) = self.locate(logical_pos)?;
        Some(self.chunks[idx].as_slice()[off])
    }

    fn read_exact_into(&self, logical_pos: usize, dst: &mut [u8]) -> bool {
        if logical_pos
            .checked_add(dst.len())
            .is_none_or(|end| end > self.total_len)
        {
            return false;
        }
        if dst.is_empty() {
            return true;
        }
        let Some((mut idx, mut off)) = self.locate(logical_pos) else {
            return false;
        };
        let mut written = 0usize;
        while written < dst.len() {
            let slice = self.chunks[idx].as_slice();
            if off < slice.len() {
                let take = (dst.len() - written).min(slice.len() - off);
                dst[written..written + take].copy_from_slice(&slice[off..off + take]);
                written += take;
            }
            idx += 1;
            off = 0;
        }
        true
    }

    fn copy_range(&self, logical_pos: usize, len: usize) -> Vec<u8> {
        let mut buf = vec![0u8; len];
        let ok = self.read_exact_into(logical_pos, &mut buf);
        debug_assert!(ok);
        buf
    }

    #[inline]
    fn eq_4bytes(&self, logical_pos: usize, expected: &[u8; 4]) -> bool {
        let mut tmp = [0u8; 4];
        self.read_exact_into(logical_pos, &mut tmp) && &tmp == expected
    }
}

fn find_grib_magic_in_chunks(stream: &ChunkStream<'_>, pos: usize) -> Option<usize> {
    let (mut idx, mut off) = stream.locate(pos)?;
    while idx < stream.chunks.len() {
        let slice = stream.chunks[idx].as_slice();
        if off < slice.len() {
            if slice.len() - off >= 4 {
                if let Some(rel) = find_grib_magic(&slice[off..]) {
                    return Some(stream.chunk_starts[idx] + off + rel);
                }
            }
            let tail_start = slice.len().saturating_sub(3).max(off);
            for local_i in tail_start..slice.len() {
                if slice[local_i] == b'G' {
                    let cand = stream.chunk_starts[idx] + local_i;
                    if stream.eq_4bytes(cand, b"GRIB") {
                        return Some(cand);
                    }
                }
            }
        }
        idx += 1;
        off = 0;
    }
    None
}

fn peek_grib1_total_len(stream: &ChunkStream<'_>, msg_start: usize) -> Option<usize> {
    let mut hdr = [0u8; 3];
    if !stream.read_exact_into(msg_start + 4, &mut hdr) {
        return None;
    }
    let raw_tlen = u24_be(&hdr);
    if (raw_tlen & 0x80_0000) == 0 {
        return (raw_tlen >= 40
            && msg_start
                .checked_add(raw_tlen)
                .is_some_and(|e| e <= stream.total_len))
        .then_some(raw_tlen);
    }

    let mut cursor = msg_start + 8;
    let mut sec1_hdr = [0u8; 8];
    if !stream.read_exact_into(cursor, &mut sec1_hdr) {
        return None;
    }
    let sec1_len = u24_be(&sec1_hdr[0..3]);
    if sec1_len < 28
        || cursor
            .checked_add(sec1_len)
            .is_none_or(|e| e > stream.total_len)
    {
        return None;
    }
    let flags = sec1_hdr[7];
    let has_sec2 = (flags & 0x80) != 0;
    let has_sec3 = (flags & 0x40) != 0;
    cursor += sec1_len;

    if has_sec2 {
        let mut sec2_hdr = [0u8; 3];
        if !stream.read_exact_into(cursor, &mut sec2_hdr) {
            return None;
        }
        let sec2_len = u24_be(&sec2_hdr);
        if sec2_len < 6
            || cursor
                .checked_add(sec2_len)
                .is_none_or(|e| e > stream.total_len)
        {
            return None;
        }
        cursor += sec2_len;
    }

    if has_sec3 {
        let mut sec3_hdr = [0u8; 3];
        if !stream.read_exact_into(cursor, &mut sec3_hdr) {
            return None;
        }
        let sec3_len = u24_be(&sec3_hdr);
        if sec3_len < 6
            || cursor
                .checked_add(sec3_len)
                .is_none_or(|e| e > stream.total_len)
        {
            return None;
        }
        cursor += sec3_len;
    }

    let mut sec4_hdr = [0u8; 3];
    if !stream.read_exact_into(cursor, &mut sec4_hdr) {
        return None;
    }
    let coded_sec4_len = u24_be(&sec4_hdr);
    let actual_total = if coded_sec4_len < 120 {
        ((raw_tlen & 0x7f_ffff) * 120)
            .checked_sub(coded_sec4_len)?
            .checked_add(4)?
    } else {
        raw_tlen
    };
    (actual_total >= 40
        && msg_start
            .checked_add(actual_total)
            .is_some_and(|e| e <= stream.total_len))
    .then_some(actual_total)
}

fn scan_chunks_with_mode(stream: &ChunkStream<'_>, skip_corrupted: bool) -> ChunkScanResult {
    let mut out = Vec::new();
    let mut skipped = Vec::new();
    let mut submessage_chunks = Vec::new();
    let mut submessage_logical_offsets = Vec::new();
    let mut stitched: Vec<Vec<u8>> = Vec::new();
    let mut gds_cache = GdsMd5Cache::new();
    let mut last_chunk_idx: Option<usize> = None;
    let mut pos = 0usize;

    while pos + 8 <= stream.total_len {
        let Some(msg_start) = find_grib_magic_in_chunks(stream, pos) else {
            break;
        };
        if msg_start + 8 > stream.total_len {
            break;
        }
        let Some(edition) = stream.read_byte(msg_start + 7) else {
            break;
        };
        match edition {
            1 => {
                let Some(total_len) = peek_grib1_total_len(stream, msg_start) else {
                    if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                };
                let Some((start_chunk, local_start)) = stream.locate(msg_start) else {
                    break;
                };
                let chunk_slice = stream.chunks[start_chunk].as_slice();
                if local_start + total_len <= chunk_slice.len() {
                    if last_chunk_idx != Some(start_chunk) {
                        gds_cache = GdsMd5Cache::new();
                        last_chunk_idx = Some(start_chunk);
                    }
                    if let Some((_end, sub)) =
                        scan_grib1_message(chunk_slice, local_start, &mut gds_cache)
                    {
                        pos = msg_start + sub.msg_len;
                        out.push(sub);
                        submessage_chunks.push(start_chunk as u32);
                        submessage_logical_offsets.push(msg_start);
                    } else if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                    } else {
                        break;
                    }
                } else if stream.eq_4bytes(msg_start + total_len - 4, b"7777") {
                    let buf = stream.copy_range(msg_start, total_len);
                    let mut tmp_cache = GdsMd5Cache::new();
                    if let Some((_end, sub)) = scan_grib1_message(&buf, 0, &mut tmp_cache) {
                        let extra_slot = (stream.chunks.len() + stitched.len()) as u32;
                        pos = msg_start + sub.msg_len;
                        stitched.push(buf);
                        out.push(sub);
                        submessage_chunks.push(extra_slot);
                        submessage_logical_offsets.push(msg_start);
                    } else if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                    } else {
                        break;
                    }
                } else if skip_corrupted {
                    skipped.push(msg_start);
                    pos = msg_start + 4;
                } else {
                    break;
                }
            }
            2 => {
                let mut len_bytes = [0u8; 8];
                if !stream.read_exact_into(msg_start + 8, &mut len_bytes) {
                    if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                let total_len_opt = usize::try_from(u64_be(&len_bytes)).ok().filter(|&len| {
                    len >= 20
                        && msg_start
                            .checked_add(len)
                            .is_some_and(|e| e <= stream.total_len)
                });
                let Some(total_len) = total_len_opt else {
                    if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                };
                let Some((start_chunk, local_start)) = stream.locate(msg_start) else {
                    break;
                };
                let chunk_slice = stream.chunks[start_chunk].as_slice();
                let saved_len = out.len();
                if local_start + total_len <= chunk_slice.len() {
                    if last_chunk_idx != Some(start_chunk) {
                        gds_cache = GdsMd5Cache::new();
                        last_chunk_idx = Some(start_chunk);
                    }
                    if scan_grib2_message(
                        chunk_slice,
                        local_start,
                        total_len,
                        &mut gds_cache,
                        &mut out,
                    ) {
                        for _ in saved_len..out.len() {
                            submessage_chunks.push(start_chunk as u32);
                            submessage_logical_offsets.push(msg_start);
                        }
                        pos = msg_start + total_len;
                    } else {
                        out.truncate(saved_len);
                        if skip_corrupted {
                            skipped.push(msg_start);
                            pos = msg_start + 4;
                        } else {
                            break;
                        }
                    }
                } else if stream.eq_4bytes(msg_start + total_len - 4, b"7777") {
                    let buf = stream.copy_range(msg_start, total_len);
                    let mut tmp_cache = GdsMd5Cache::new();
                    if scan_grib2_message(&buf, 0, total_len, &mut tmp_cache, &mut out) {
                        let extra_slot = (stream.chunks.len() + stitched.len()) as u32;
                        stitched.push(buf);
                        for _ in saved_len..out.len() {
                            submessage_chunks.push(extra_slot);
                            submessage_logical_offsets.push(msg_start);
                        }
                        pos = msg_start + total_len;
                    } else {
                        out.truncate(saved_len);
                        if skip_corrupted {
                            skipped.push(msg_start);
                            pos = msg_start + 4;
                        } else {
                            break;
                        }
                    }
                } else if skip_corrupted {
                    skipped.push(msg_start);
                    pos = msg_start + 4;
                } else {
                    break;
                }
            }
            _ => {
                pos = msg_start + 4;
            }
        }
    }

    (
        out,
        skipped,
        submessage_chunks,
        submessage_logical_offsets,
        stitched,
    )
}

#[inline]
fn find_grib_magic(haystack: &[u8]) -> Option<usize> {
    if haystack.len() >= 4 && &haystack[..4] == b"GRIB" {
        return Some(0);
    }
    haystack.windows(4).position(|w| w == b"GRIB")
}

pub(crate) struct GdsMd5Cache {
    entries: [(SectionSpan, [u8; 16]); 4],
    len: usize,
    next: usize,
}

impl GdsMd5Cache {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            entries: [(SectionSpan { offset: 0, len: 0 }, [0u8; 16]); 4],
            len: 0,
            next: 0,
        }
    }

    #[inline]
    pub(crate) fn get_or_hash(&mut self, data: &[u8], span: SectionSpan) -> [u8; 16] {
        let target = span.slice(data);
        for &(cached_span, digest) in &self.entries[..self.len] {
            if cached_span.len == span.len && cached_span.slice(data) == target {
                return digest;
            }
        }
        let digest = md5_16(target);
        self.entries[self.next] = (span, digest);
        if self.len < self.entries.len() {
            self.len += 1;
        }
        self.next = (self.next + 1) & 3;
        digest
    }
}

/// Compute the 16-byte MD5 digest of a GRIB1 Section 2 or GRIB2 Section 3 byte slice.
#[inline]
pub fn compute_grid_section_md5(slice: &[u8]) -> [u8; 16] {
    md5_16(slice)
}

/// Return `true` if a hex-encoded `md5GridSection` represents a usable grid digest
/// (non-empty, not `"undef"`/`"unknown"`, and not all-zero).
#[inline]
pub fn is_usable_grid_md5_str(md5: &str) -> bool {
    let trimmed = md5.trim();
    !trimmed.is_empty()
        && !trimmed.eq_ignore_ascii_case("undef")
        && !trimmed.eq_ignore_ascii_case("unknown")
        && trimmed.bytes().any(|b| b != b'0')
}

#[inline]
fn md5_16(slice: &[u8]) -> [u8; 16] {
    let mut hasher = Md5::new();
    hasher.update(slice);
    hasher.finalize().into()
}

#[inline]
pub(crate) fn hex_lower_16(bytes: &[u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(32);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn scan_grib1_message(
    data: &[u8],
    msg_start: usize,
    gds_cache: &mut GdsMd5Cache,
) -> Option<(usize, SubmessageRef)> {
    let raw_tlen = u24_be(&data[msg_start + 4..msg_start + 7]);
    let mut cursor = msg_start + 8;

    // Section 1
    if cursor + 3 > data.len() {
        return None;
    }
    let sec1_len = u24_be(&data[cursor..cursor + 3]);
    if sec1_len < 28 || cursor + sec1_len > data.len() {
        return None;
    }
    let sec1_span = SectionSpan {
        offset: cursor,
        len: sec1_len,
    };
    let flags = data[cursor + 7];
    let has_sec2 = (flags & 0x80) != 0;
    let has_sec3 = (flags & 0x40) != 0;
    cursor += sec1_len;

    // Section 2 (GDS)
    let mut sec2_span = None;
    let mut md5_gds = [0u8; 16];
    if has_sec2 {
        if cursor + 3 > data.len() {
            return None;
        }
        let sec2_len = u24_be(&data[cursor..cursor + 3]);
        if sec2_len < 6 || cursor + sec2_len > data.len() {
            return None;
        }
        let span = SectionSpan {
            offset: cursor,
            len: sec2_len,
        };
        sec2_span = Some(span);
        md5_gds = gds_cache.get_or_hash(data, span);
        cursor += sec2_len;
    }

    // Section 3 (BMS)
    let mut sec3_span = None;
    if has_sec3 {
        if cursor + 3 > data.len() {
            return None;
        }
        let sec3_len = u24_be(&data[cursor..cursor + 3]);
        if sec3_len < 6 || cursor + sec3_len > data.len() {
            return None;
        }
        sec3_span = Some(SectionSpan {
            offset: cursor,
            len: sec3_len,
        });
        cursor += sec3_len;
    }

    // Section 4 (BDS) — Pitfall #1 >16 MiB GRIBEX message length calculation
    if cursor + 3 > data.len() {
        return None;
    }
    let coded_sec4_len = u24_be(&data[cursor..cursor + 3]);
    let actual_total = if (raw_tlen & 0x80_0000) != 0 && coded_sec4_len < 120 {
        (raw_tlen & 0x7f_ffff)
            .checked_mul(120)?
            .checked_sub(coded_sec4_len)?
            .checked_add(4)?
    } else {
        raw_tlen
    };
    if actual_total < 40 {
        return None;
    }
    let msg_end = msg_start.checked_add(actual_total)?;
    if msg_end > data.len() {
        return None;
    }
    if &data[msg_end - 4..msg_end] != b"7777" {
        return None;
    }
    // Actual Sec 4 spans up to the 4-byte `7777` Section 5 marker!
    let actual_sec4_len = (msg_end - 4).checked_sub(cursor)?;
    if actual_sec4_len < 11 {
        return None;
    }
    let sec4_span = SectionSpan {
        offset: cursor,
        len: actual_sec4_len,
    };

    let sub = SubmessageRef {
        msg_offset: msg_start,
        msg_len: actual_total,
        sub_index: 0,
        edition: 1,
        discipline: 0,
        sections: [
            None,
            Some(sec1_span),
            sec2_span,
            sec3_span,
            Some(sec4_span),
            None,
            None,
            None,
        ],
        md5_grid_section: md5_gds,
    };
    Some((msg_end, sub))
}

fn scan_grib2_message(
    data: &[u8],
    msg_start: usize,
    total_len: usize,
    gds_cache: &mut GdsMd5Cache,
    out: &mut Vec<SubmessageRef>,
) -> bool {
    let msg_end = msg_start + total_len;
    if total_len < 20 || &data[msg_end - 4..msg_end] != b"7777" {
        return false;
    }
    let discipline = data[msg_start + 6];
    let body_end = msg_end - 4;
    let mut cursor = msg_start + 16;

    let mut sec1_opt: Option<SectionSpan> = None;
    let mut sec2_opt: Option<SectionSpan> = None;
    let mut sec3_opt: Option<SectionSpan> = None;
    let mut md5_gds = [0u8; 16];
    let mut sec4_opt: Option<SectionSpan> = None;
    let mut sec5_opt: Option<SectionSpan> = None;
    let mut sec6_opt: Option<SectionSpan> = None;
    let mut prev_sec6_opt: Option<SectionSpan> = None;
    let mut last_sec_num: Option<u8> = None;
    let mut sub_index: u32 = 0;

    while cursor < body_end {
        if cursor + 5 > body_end {
            return false;
        }
        let sec_len = u32_be(&data[cursor..cursor + 4]) as usize;
        let sec_num = data[cursor + 4];
        if sec_len < 5 || cursor + sec_len > body_end {
            return false;
        }
        match last_sec_num {
            None => {
                if sec_num != 1 {
                    return false;
                }
            }
            Some(7) => {
                if !matches!(sec_num, 2 | 3 | 4) {
                    return false;
                }
            }
            Some(prev) => {
                if sec_num <= prev {
                    return false;
                }
            }
        }
        last_sec_num = Some(sec_num);
        let span = SectionSpan {
            offset: cursor,
            len: sec_len,
        };
        cursor += sec_len;

        match sec_num {
            1 => {
                sec1_opt = Some(span);
                sec2_opt = None;
                sec3_opt = None;
                sec4_opt = None;
                sec5_opt = None;
                sec6_opt = None;
                md5_gds = [0u8; 16];
            }
            2 => {
                sec2_opt = Some(span);
                sec3_opt = None;
                sec4_opt = None;
                sec5_opt = None;
                sec6_opt = None;
                md5_gds = [0u8; 16];
            }
            3 => {
                sec3_opt = Some(span);
                md5_gds = gds_cache.get_or_hash(data, span);
                sec4_opt = None;
                sec5_opt = None;
                sec6_opt = None;
            }
            4 => {
                sec4_opt = Some(span);
                sec5_opt = None;
                sec6_opt = None;
            }
            5 => {
                sec5_opt = Some(span);
                sec6_opt = None;
            }
            6 => {
                if sec_len >= 6 && data[span.offset + 5] == 254 {
                    // Indicator 254: reuse bitmap previously defined in this GRIB2 message
                    sec6_opt = prev_sec6_opt;
                } else {
                    sec6_opt = Some(span);
                    if sec_len >= 6 && data[span.offset + 5] == 0 {
                        prev_sec6_opt = Some(span);
                    }
                }
            }
            7 => {
                if sec1_opt.is_none()
                    || sec3_opt.is_none()
                    || sec4_opt.is_none()
                    || sec5_opt.is_none()
                    || sec6_opt.is_none()
                {
                    return false;
                }
                out.push(SubmessageRef {
                    msg_offset: msg_start,
                    msg_len: total_len,
                    sub_index,
                    edition: 2,
                    discipline,
                    sections: [
                        None,
                        sec1_opt,
                        sec2_opt,
                        sec3_opt,
                        sec4_opt,
                        sec5_opt,
                        sec6_opt,
                        Some(span),
                    ],
                    md5_grid_section: md5_gds,
                });
                sub_index += 1;
            }
            _ => return false,
        }
    }
    last_sec_num == Some(7)
}

struct MetaResolveCaches<'a> {
    grids: &'a HashMap<(u8, [u8; 16], usize, Option<u16>), GridInfo>,
    md5_hex: &'a HashMap<[u8; 16], String>,
    pvs: &'a HashMap<(u8, &'a [u8]), Arc<[f64]>>,
}

/// Reusable per-file cache for seek-only header scanners (`filter.rs`).
#[derive(Default)]
pub(crate) struct FilterMetaCache {
    grids: HashMap<(u8, [u8; 16], usize, Option<u16>), GridInfo>,
    md5_hex: HashMap<[u8; 16], String>,
    concepts: ConceptCache,
}

impl FilterMetaCache {
    pub(crate) fn new() -> Self {
        Self {
            grids: HashMap::with_capacity(8),
            md5_hex: HashMap::with_capacity(8),
            concepts: ConceptCache::new(),
        }
    }

    pub(crate) fn extract_meta(
        &mut self,
        data: &[u8],
        sub: &SubmessageRef,
        reg: &Registry,
        prefer_local_concepts: bool,
    ) -> SubmessageMeta {
        let nv = submessage_nv(data, sub);
        let centre_key = if sub.edition == 1 {
            sub.sections[1]
                .map(|s| s.slice(data))
                .filter(|s| s.len() >= 5)
                .map(|s| s[4] as u16)
        } else {
            None
        };
        let key = (sub.edition, sub.md5_grid_section, nv, centre_key);
        self.grids.entry(key).or_insert_with(|| {
            if sub.edition == 1 {
                sub.sections[2]
                    .map(|s| parse_grib1_grid_with_centre(s.slice(data), centre_key))
                    .unwrap_or_default()
            } else {
                let sec3 = sub.sections[3].map(|s| s.slice(data)).unwrap_or(&[]);
                parse_grib2_grid(sec3, nv)
            }
        });
        self.md5_hex
            .entry(sub.md5_grid_section)
            .or_insert_with(|| hex_lower_16(&sub.md5_grid_section));
        let empty_pvs = HashMap::new();
        let caches = MetaResolveCaches {
            grids: &self.grids,
            md5_hex: &self.md5_hex,
            pvs: &empty_pvs,
        };
        extract_submessage_meta_cached(
            data,
            sub,
            reg,
            prefer_local_concepts,
            false,
            Some(&caches),
            Some(&mut self.concepts),
        )
    }
}

#[inline]
fn submessage_nv(data: &[u8], sub: &SubmessageRef) -> usize {
    if sub.edition == 1 {
        sub.sections[2]
            .map(|s| s.slice(data))
            .filter(|s| s.len() >= 6)
            .map(|s| s[3] as usize)
            .unwrap_or(0)
    } else {
        sub.sections[4]
            .map(|s| s.slice(data))
            .filter(|s| s.len() >= 9)
            .map(|s| u16_be(&s[5..7]) as usize)
            .unwrap_or(0)
    }
}

#[inline]
fn grib1_centre(data: &[u8], sub: &SubmessageRef) -> Option<u16> {
    if sub.edition != 1 {
        return None;
    }
    sub.sections[1]
        .map(|s| s.slice(data))
        .filter(|s| s.len() >= 5)
        .map(|s| s[4] as u16)
}

#[inline]
fn raw_pv_slice<'a>(data: &'a [u8], sub: &SubmessageRef) -> Option<&'a [u8]> {
    if sub.edition == 1 {
        let sec2 = sub.sections[2]?.slice(data);
        let (pv_off, nv) = grib1_pv_offset_and_len_with_centre(sec2, grib1_centre(data, sub))?;
        Some(&sec2[pv_off..pv_off + 4 * nv])
    } else {
        let sec4 = sub.sections[4]?.slice(data);
        if !grib2_sec4_has_pv_tail(sec4) {
            return None;
        }
        let nv = u16_be(&sec4[5..7]) as usize;
        Some(&sec4[sec4.len() - 4 * nv..])
    }
}

/// Extract only [`GridInfo`] from a [`SubmessageRef`] without registry resolution or string allocations.
pub fn extract_submessage_grid(data: &[u8], sub: &SubmessageRef) -> GridInfo {
    if sub.edition == 1 {
        let centre = sub.sections[1]
            .map(|s| s.slice(data))
            .filter(|s| s.len() >= 5)
            .map(|s| s[4] as u16);
        sub.sections[2]
            .map(|s| parse_grib1_grid_with_centre(s.slice(data), centre))
            .unwrap_or_default()
    } else {
        let nv = submessage_nv(data, sub);
        let sec3 = sub.sections[3].map(|s| s.slice(data)).unwrap_or(&[]);
        parse_grib2_grid(sec3, nv)
    }
}

/// Extract the full 73-key metadata record for one [`SubmessageRef`].
pub fn extract_submessage_meta(
    data: &[u8],
    sub: &SubmessageRef,
    reg: &Registry,
    prefer_local_concepts: bool,
    read_pv: bool,
) -> SubmessageMeta {
    extract_submessage_meta_cached(data, sub, reg, prefer_local_concepts, read_pv, None, None)
}

fn extract_submessage_meta_cached<'a>(
    data: &'a [u8],
    sub: &SubmessageRef,
    reg: &Registry,
    prefer_local_concepts: bool,
    read_pv: bool,
    caches: Option<&MetaResolveCaches<'a>>,
    concept_cache: Option<&mut ConceptCache>,
) -> SubmessageMeta {
    if sub.edition == 1 {
        extract_grib1_meta(
            data,
            sub,
            reg,
            prefer_local_concepts,
            read_pv,
            caches,
            concept_cache,
        )
    } else {
        extract_grib2_meta(
            data,
            sub,
            reg,
            prefer_local_concepts,
            read_pv,
            caches,
            concept_cache,
        )
    }
}

#[inline]
fn parse_grib1_level_fields(sec1: &[u8]) -> (Option<i64>, Option<i64>, Option<i64>) {
    if sec1.len() < 12 {
        return (None, None, None);
    }
    let indicator_of_type_of_level = sec1[9] as i64;
    let is_split_level = matches!(
        indicator_of_type_of_level,
        101 | 104 | 106 | 108 | 110 | 112 | 114 | 116 | 120 | 121 | 128 | 141
    );
    if is_split_level {
        let tl = if sec1[10] == 0xff {
            None
        } else {
            Some(sec1[10] as i64)
        };
        let bl = if sec1[11] == 0xff {
            None
        } else {
            Some(sec1[11] as i64)
        };
        (tl, tl, bl)
    } else {
        let raw_lvl = u16_be(&sec1[10..12]);
        let lvl = if raw_lvl == 0xffff {
            None
        } else {
            Some(raw_lvl as i64)
        };
        (lvl, None, None)
    }
}

#[inline]
fn grib1_bitmap_present(sec3: Option<&[u8]>) -> bool {
    sec3.is_some()
}

#[inline]
fn grib1_number_of_missing(sec3: Option<&[u8]>, n_points: usize) -> usize {
    match sec3 {
        Some(s3) if s3.len() >= 6 && u16_be(&s3[4..6]) == 0 => {
            crate::decode::scanning::BitmapRef { bytes: &s3[6..] }
                .count_valid(n_points)
                .ok()
                .map_or(0, |n_valid| n_points.saturating_sub(n_valid))
        }
        _ => 0,
    }
}

#[inline]
fn grib2_bitmap_present(sec6: Option<&[u8]>) -> bool {
    sec6.is_some_and(|s6| s6.len() >= 6 && s6[5] == 0)
}

#[inline]
fn grib2_missing_mgmt(sec5: &[u8]) -> Option<u8> {
    if sec5.len() >= 23 && matches!(u16_be(&sec5[9..11]), 2 | 3) {
        Some(sec5[22])
    } else {
        None
    }
}

/// Map WMO GRIB2 Code Table 1.4 (`typeOfProcessedData`) to its short abbreviation.
#[inline]
pub fn grib2_type_of_processed_data_abbrev(code: u8) -> Option<&'static str> {
    match code {
        0 => Some("an"),
        1 => Some("fc"),
        2 => Some("af"),
        3 => Some("cf"),
        4 => Some("pf"),
        5 => Some("cp"),
        6 => Some("sa"),
        7 => Some("ra"),
        8 => Some("ep"),
        _ => None,
    }
}

#[inline]
fn eval_type_of_processed_data(opt: Option<u8>, cast: FilterKeyCast) -> EvalVal<'static> {
    match opt {
        None => EvalVal::undef(),
        Some(c) => match cast {
            FilterKeyCast::Int => EvalVal::Int(i64::from(c)),
            FilterKeyCast::Float => EvalVal::Float(f64::from(c)),
            FilterKeyCast::None | FilterKeyCast::Str => {
                match grib2_type_of_processed_data_abbrev(c) {
                    Some(s) => EvalVal::Str(Cow::Borrowed(s)),
                    None => EvalVal::Str(Cow::Owned(c.to_string())),
                }
            }
        },
    }
}

/// Format `ecCodes`-compatible `stepRange` (`"{s}"` when start == end, else `"{s}-{e}"`).
pub fn format_step_range(start: &StepValue, end: &StepValue) -> String {
    #[inline]
    fn step_to_cow(v: &StepValue) -> Cow<'_, str> {
        match v {
            StepValue::Int(n) => Cow::Owned(n.to_string()),
            StepValue::Text(s) => Cow::Borrowed(s.as_str()),
            StepValue::Unavailable => Cow::Borrowed("unavailable"),
        }
    }
    let s = step_to_cow(start);
    let e = step_to_cow(end);
    if s == e {
        s.into_owned()
    } else {
        format!("{s}-{e}")
    }
}

/// Lazily compute the exact missing-value count for a submessage.
///
/// Returns `meta.number_of_missing` in O(1) for all formats except GRIB2 Templates `5.2`/`5.3`
/// with `missingValueManagementUsed` in `1 | 2` (with or without a Section 6 bitmap), where it
/// scans Section 7 in O(1) memory via [`crate::decode::grib2::count_grib2_complex_missing`].
#[inline]
pub fn exact_number_of_missing(data: &[u8], sub: &SubmessageRef, meta: &SubmessageMeta) -> usize {
    if matches!(meta.drt_number, Some(2 | 3))
        && matches!(meta.missing_value_management_used, Some(1 | 2))
    {
        crate::decode::grib2::count_grib2_complex_missing(data, sub, meta.grid.number_of_points)
            .unwrap_or(meta.number_of_missing)
    } else {
        meta.number_of_missing
    }
}

#[inline]
fn grib2_number_of_missing(sec5: &[u8], sec6: Option<&[u8]>, n_points: usize) -> usize {
    let Some(s6) = sec6 else {
        return 0;
    };
    if s6.len() < 6 || s6[5] != 0 {
        return 0;
    }
    if sec5.len() >= 9 {
        let n_coded = u32_be(&sec5[5..9]) as usize;
        if n_coded <= n_points {
            return n_points - n_coded;
        }
    }
    crate::decode::scanning::BitmapRef { bytes: &s6[6..] }
        .count_valid(n_points)
        .ok()
        .map_or(0, |n_valid| n_points.saturating_sub(n_valid))
}

fn extract_grib1_meta<'a>(
    data: &'a [u8],
    sub: &SubmessageRef,
    reg: &Registry,
    prefer_local_concepts: bool,
    read_pv: bool,
    caches: Option<&MetaResolveCaches<'a>>,
    concept_cache: Option<&mut ConceptCache>,
) -> SubmessageMeta {
    let sec1 = sub.sections[1].map(|s| s.slice(data)).unwrap_or(&[]);
    let sec2 = sub.sections[2].map(|s| s.slice(data));
    let sec3 = sub.sections[3].map(|s| s.slice(data));
    let sec4 = sub.sections[4].map(|s| s.slice(data)).unwrap_or(&[]);

    let table2_version = sec1[3] as i64;
    let centre = sec1[4] as i64;
    let generating_process_identifier = sec1[5] as i64;
    let grid_definition = sec2.map(|s| s[5] as i64).unwrap_or(sec1[6] as i64);
    let indicator_of_parameter = sec1[8] as i64;
    let indicator_of_type_of_level = sec1[9] as i64;
    let (level, top_level, bottom_level) = parse_grib1_level_fields(sec1);
    let sub_centre = sec1[25] as i64;

    let local_hdr = scan_grib1_local_header(sec1);
    let local = parse_grib1_local(sec1, reg);

    let fields = Grib1Fields {
        table2_version,
        centre,
        generating_process_identifier,
        grid_definition,
        indicator_of_parameter,
        indicator_of_type_of_level,
        level,
        top_level,
        bottom_level,
        year_of_century: sec1[12] as i64,
        month: sec1[13] as i64,
        day: sec1[14] as i64,
        hour: sec1[15] as i64,
        minute: sec1[16] as i64,
        unit_of_time_range: sec1[17] as i64,
        p1: sec1[18] as i64,
        p2: sec1[19] as i64,
        time_range_indicator: sec1[20] as i64,
        century: sec1[24] as i64,
        sub_centre,
        local_definition_number: local_hdr.local_definition_number,
        mars_class: local_hdr.mars_class_code,
        mars_type: local_hdr.mars_type_code,
        mars_stream: local_hdr.mars_stream_code,
        local_element_number: None,
        step_units: 1,
        prefer_local_concepts,
        extra_ints: Vec::new(),
    };

    let resolved = match concept_cache {
        Some(cc) => cc.resolve_grib1(reg, &fields),
        None => resolve_grib1(reg, &fields),
    };
    let nv = sec2
        .filter(|s| s.len() >= 6)
        .map(|s| s[3] as usize)
        .unwrap_or(0);
    let grid = caches
        .and_then(|c| {
            c.grids
                .get(&(1, sub.md5_grid_section, nv, Some(centre as u16)))
                .cloned()
        })
        .unwrap_or_else(|| {
            sec2.map(|s| parse_grib1_grid_with_centre(s, Some(centre as u16)))
                .unwrap_or_default()
        });
    let pv = if read_pv && grid.nv > 0 {
        caches
            .and_then(|c| raw_pv_slice(data, sub).and_then(|s| c.pvs.get(&(1, s)).cloned()))
            .or_else(|| sec2.map(|s| Arc::from(read_grib1_pv_with_centre(s, Some(centre as u16)))))
    } else {
        None
    };
    let md5_grid_section = caches
        .and_then(|c| c.md5_hex.get(&sub.md5_grid_section).cloned())
        .unwrap_or_else(|| hex_lower_16(&sub.md5_grid_section));

    let (packing_type, bits_per_value, ieee_precision) = parse_grib1_packing(sec4);
    let bitmap_present = grib1_bitmap_present(sec3);
    let number_of_missing = if bitmap_present {
        grib1_number_of_missing(sec3, grid.number_of_points)
    } else {
        0
    };
    let number_of_coded_values = grid.number_of_points.saturating_sub(number_of_missing);

    let top_level = resolved.level;
    let bottom_level = bottom_level.unwrap_or_else(|| level.unwrap_or(0)) as f64;
    let has_pv = grid.nv > 0 || pv.is_some();

    SubmessageMeta {
        resolved,
        top_level,
        bottom_level,
        grid,
        packing_type,
        bits_per_value,
        drt_number: None,
        ieee_precision,
        missing_value: 9999.0,
        bitmap_present,
        number_of_missing,
        number_of_coded_values,
        tables_version: None,
        table2_version: sec1.get(3).copied(),
        local_tables_version: None,
        significance_of_reference_time: None,
        production_status: None,
        type_of_processed_data: None,
        type_of_generating_process: None,
        background_process: None,
        generating_process_identifier: sec1.get(5).copied(),
        missing_value_management_used: None,
        primary_missing_value_substitute: None,
        secondary_missing_value_substitute: None,
        md5_grid_section,
        number: local_hdr.number,
        total_number: local_hdr.total_number,
        direction_number: None,
        frequency_number: None,
        number_of_directions: None,
        number_of_frequencies: None,
        has_pv,
        pv,
        gen_vert_height_coords: None,
        satellite: None,
        local,
        specialized_pdt: None,
        pdt_supported: true,
        calendar_id_present: false,
        calendar_identification_template_number: None,
        type_of_calendar: None,
        paleontological_offset: None,
        msg_offset: sub.msg_offset,
        msg_len: sub.msg_len,
        sub_index: sub.sub_index,
    }
}

fn parse_grib1_packing(sec4: &[u8]) -> (String, u8, Option<u8>) {
    if sec4.len() < 11 {
        return ("unknown".to_string(), 0, None);
    }
    let data_flag = sec4[3];
    let sh = (data_flag & 0x80) != 0;
    let complex = (data_flag & 0x40) != 0;
    let int_pts = (data_flag & 0x20) != 0;
    let add_flag = (data_flag & 0x10) != 0;
    let bpv = sec4[10];

    let packing = if !sh && !complex {
        if int_pts && add_flag {
            "grid_ieee"
        } else if add_flag {
            "grid_simple_matrix"
        } else {
            "grid_simple"
        }
    } else if sh && complex && !add_flag {
        "spectral_complex"
    } else if sh && !complex && !add_flag {
        "spectral_simple"
    } else if !sh && complex && sec4.len() >= 14 {
        let ext = sec4[13];
        let secondary = (ext & 0x20) != 0;
        let diff_width = (ext & 0x10) != 0;
        let general_ext = (ext & 0x08) != 0;
        let spd_order = (ext & 0x01) + 2 * ((ext >> 1) & 0x01);
        if diff_width && !secondary && !general_ext {
            "grid_second_order_row_by_row"
        } else if !diff_width && secondary && !general_ext {
            "grid_second_order_constant_width"
        } else if diff_width && secondary && !general_ext {
            "grid_second_order_general_grib1"
        } else if diff_width && !secondary && general_ext {
            if spd_order == 0 {
                "grid_second_order_no_SPD"
            } else {
                "grid_second_order"
            }
        } else {
            "grid_second_order"
        }
    } else {
        "unknown"
    };

    let ieee_precision = if packing == "grid_ieee" {
        sec4.get(11).copied()
    } else {
        None
    };

    (packing.to_string(), bpv, ieee_precision)
}

fn extract_grib2_meta<'a>(
    data: &'a [u8],
    sub: &SubmessageRef,
    reg: &Registry,
    prefer_local_concepts: bool,
    read_pv: bool,
    caches: Option<&MetaResolveCaches<'a>>,
    concept_cache: Option<&mut ConceptCache>,
) -> SubmessageMeta {
    let sec1 = sub.sections[1].map(|s| s.slice(data)).unwrap_or(&[]);
    let sec2 = sub.sections[2].map(|s| s.slice(data));
    let sec3 = sub.sections[3].map(|s| s.slice(data)).unwrap_or(&[]);
    let sec4 = sub.sections[4].map(|s| s.slice(data)).unwrap_or(&[]);
    let sec5 = sub.sections[5].map(|s| s.slice(data)).unwrap_or(&[]);
    let sec6 = sub.sections[6].map(|s| s.slice(data));

    let mut f = Grib2Fields::default();
    f.discipline = sub.discipline as i64;
    f.prefer_local_concepts = prefer_local_concepts;

    if sec1.len() >= 21 {
        f.centre = u16_be(&sec1[5..7]) as i64;
        f.sub_centre = u16_be(&sec1[7..9]) as i64;
        f.tables_version = sec1[9] as i64;
        f.local_tables_version = sec1[10] as i64;
        f.year = u16_be(&sec1[12..14]) as i64;
        f.month = sec1[14] as i64;
        f.day = sec1[15] as i64;
        f.hour = sec1[16] as i64;
        f.minute = sec1[17] as i64;
        f.second = sec1[18] as i64;
        f.production_status = sec1[19] as i64;
        f.type_of_processed_data = sec1[20] as i64;
    }
    let calendar_id_present = sec1.len() > 21;
    let mut calendar_identification_template_number = None;
    let mut type_of_calendar = None;
    let mut paleontological_offset = None;
    if sec1.len() >= 23 {
        let tmpl = u16_be(&sec1[21..23]);
        calendar_identification_template_number = Some(tmpl);
        match tmpl {
            0 if sec1.len() >= 24 => {
                type_of_calendar = Some(sec1[23]);
            }
            1 if sec1.len() >= 25 => {
                paleontological_offset =
                    signed2_opt(&sec1[23..25]).and_then(|v| i16::try_from(v).ok());
            }
            2 if sec1.len() >= 26 => {
                type_of_calendar = Some(sec1[23]);
                paleontological_offset =
                    signed2_opt(&sec1[24..26]).and_then(|v| i16::try_from(v).ok());
            }
            _ => {}
        }
    }

    let local = sec2
        .and_then(|s2| parse_grib2_section2(s2, f.centre, f.sub_centre, f.production_status, reg));
    if let Some(ref loc) = local {
        f.mars_class = loc.mars_class_code;
        f.mars_type = loc.mars_type_code;
        f.mars_stream = loc.mars_stream_code;
        f.destine_dataset = loc.destine_dataset;
        f.generation = loc.generation;
    }
    extract_grib2_sec3_concept_fields(sec3, &mut f);

    let mut number = None;
    let mut total_number = None;
    let mut direction_number = None;
    let mut frequency_number = None;
    let mut number_of_directions = None;
    let mut number_of_frequencies = None;
    let mut satellite = None;
    let mut specialized_pdt = None;
    let mut pdt_supported = true;

    if sec4.len() >= 9 {
        f.nv = u16_be(&sec4[5..7]) as i64;
        let pdt = u16_be(&sec4[7..9]) as i64;
        f.product_definition_template_number = pdt;
        pdt_supported = crate::pdt_ext::is_supported_pdt(pdt);
        let parsed =
            parse_grib2_pdt_full(pdt, &sec4[9..], sec4.len(), f.nv.max(0) as usize, &mut f);
        number = parsed.number;
        total_number = parsed.total_number;
        direction_number = parsed.direction_number;
        frequency_number = parsed.frequency_number;
        number_of_directions = parsed.number_of_directions;
        number_of_frequencies = parsed.number_of_frequencies;
        specialized_pdt = parsed.specialized;

        if matches!(pdt, 30 | 31..=35 | 203..=207 | 311 | 40033 | 40034) {
            satellite = parse_grib2_satellite_pdt(pdt, &sec4[9..]);
            if let Some(ref sat) = satellite {
                if number.is_none() {
                    if let Some(p) = sat.perturbation_number {
                        number = Some(p as i64);
                    }
                }
                if total_number.is_none() {
                    if let Some(tot) = sat.number_of_forecasts_in_ensemble {
                        total_number = Some(tot as i64);
                    }
                }
            }
        }
    }

    let resolved = match concept_cache {
        Some(cc) => cc.resolve_grib2(reg, &f),
        None => resolve_grib2(reg, &f),
    };
    let nv = f.nv.max(0) as usize;
    let grid = caches
        .and_then(|c| c.grids.get(&(2, sub.md5_grid_section, nv, None)).cloned())
        .unwrap_or_else(|| parse_grib2_grid(sec3, nv));
    let is_gen_vert = is_gen_vert_height_surface(f.type_of_first_fixed_surface)
        || (f.type_of_first_fixed_surface.is_none() && grib2_sec4_is_gen_vert_height_coords(sec4));
    let gen_vert_height_coords = if is_gen_vert {
        parse_grib2_gen_vert_height_coords_with_surface(sec4, Some(150))
    } else {
        None
    };
    let has_pv = grib2_sec4_has_pv_tail(sec4);
    let pv = if read_pv && has_pv {
        caches
            .and_then(|c| raw_pv_slice(data, sub).and_then(|s| c.pvs.get(&(2, s)).cloned()))
            .or_else(|| {
                let vec = read_grib2_pv_with_surface(sec4, f.type_of_first_fixed_surface);
                if vec.is_empty() {
                    None
                } else {
                    Some(Arc::from(vec))
                }
            })
    } else {
        None
    };
    let md5_grid_section = caches
        .and_then(|c| c.md5_hex.get(&sub.md5_grid_section).cloned())
        .unwrap_or_else(|| hex_lower_16(&sub.md5_grid_section));

    let (packing_type, bits_per_value, drt_number, ieee_precision) = parse_grib2_packing(sec5);
    let bitmap_present = grib2_bitmap_present(sec6);
    let number_of_missing = if bitmap_present {
        grib2_number_of_missing(sec5, sec6, grid.number_of_points)
    } else {
        0
    };
    let number_of_coded_values = if sec5.len() >= 9 {
        u32_be(&sec5[5..9]) as usize
    } else {
        grid.number_of_points.saturating_sub(number_of_missing)
    };
    let missing_value_management_used = grib2_missing_mgmt(sec5);
    let decode_sub = |slice: &[u8]| -> Option<f64> {
        match sec5[20] {
            0 => Some(f32_be(slice) as f64),
            1 => Some(signed4(slice) as f64),
            _ => None,
        }
    };
    let primary_missing_value_substitute =
        if matches!(missing_value_management_used, Some(1 | 2)) && sec5.len() >= 27 {
            decode_sub(&sec5[23..27])
        } else {
            None
        };
    let secondary_missing_value_substitute =
        if missing_value_management_used == Some(2) && sec5.len() >= 31 {
            decode_sub(&sec5[27..31])
        } else {
            None
        };
    let (type_of_generating_process, background_process, generating_process_identifier) =
        if sec4.len() >= 14 {
            (
                u8::try_from(f.type_of_generating_process).ok(),
                u8::try_from(f.background_process).ok(),
                u8::try_from(f.generating_process_identifier).ok(),
            )
        } else {
            (None, None, None)
        };

    let top_level = compute_g2_surface_level(
        f.type_of_first_fixed_surface,
        f.scale_factor_of_first_fixed_surface,
        f.scaled_value_of_first_fixed_surface,
        f.production_status,
    )
    .0;
    let bottom_level = match f.type_of_second_fixed_surface {
        Some(t2) if t2 != 255 => {
            compute_g2_surface_level(
                Some(t2),
                f.scale_factor_of_second_fixed_surface,
                f.scaled_value_of_second_fixed_surface,
                f.production_status,
            )
            .0
        }
        _ => top_level,
    };

    SubmessageMeta {
        resolved,
        top_level,
        bottom_level,
        grid,
        packing_type,
        bits_per_value,
        drt_number,
        ieee_precision,
        missing_value: 9999.0,
        bitmap_present,
        number_of_missing,
        number_of_coded_values,
        tables_version: sec1.get(9).copied(),
        table2_version: None,
        local_tables_version: sec1.get(10).copied(),
        significance_of_reference_time: sec1.get(11).copied(),
        production_status: sec1.get(19).copied(),
        type_of_processed_data: sec1.get(20).copied(),
        type_of_generating_process,
        background_process,
        generating_process_identifier,
        missing_value_management_used,
        primary_missing_value_substitute,
        secondary_missing_value_substitute,
        md5_grid_section,
        number,
        total_number,
        direction_number,
        frequency_number,
        number_of_directions,
        number_of_frequencies,
        has_pv,
        pv,
        gen_vert_height_coords,
        satellite,
        local,
        specialized_pdt,
        pdt_supported,
        calendar_id_present,
        calendar_identification_template_number,
        type_of_calendar,
        paleontological_offset,
        msg_offset: sub.msg_offset,
        msg_len: sub.msg_len,
        sub_index: sub.sub_index,
    }
}

fn parse_grib2_packing(sec5: &[u8]) -> (String, u8, Option<u16>, Option<u8>) {
    if sec5.len() < 11 {
        return ("unknown".to_string(), 0, None, None);
    }
    let drt = u16_be(&sec5[9..11]);
    let bpv = match drt {
        4 => 0,
        200 => sec5.get(11).copied().unwrap_or(0),
        _ => sec5.get(19).copied().unwrap_or(0),
    };
    let ieee_precision = match drt {
        4 => sec5.get(11).copied(),
        51 | 53 => sec5.get(34).copied(),
        50000 => sec5.get(28).copied(),
        _ => None,
    };
    let name = match drt {
        0 => "grid_simple",
        1 => "grid_simple_matrix",
        2 => "grid_complex",
        3 => "grid_complex_spatial_differencing",
        4 => "grid_ieee",
        40 | 40000 => "grid_jpeg",
        41 | 40010 => "grid_png",
        42 => "grid_ccsds",
        50 => "spectral_simple",
        51 => "spectral_complex",
        53 => "bifourier_complex",
        61 => "grid_simple_log_preprocessing",
        200 => "grid_run_length",
        50000 => "spectral_ieee",
        50001 | 50002 => "grid_second_order",
        _ => "unknown",
    };
    (name.to_string(), bpv, Some(drt), ieee_precision)
}

// ============================================================================
// Conservative Two-Tier Predicate Pushdown (Issue #27)
// ============================================================================

fn classify_tier1_key(key: &str, cast: FilterKeyCast) -> Option<Tier1Key> {
    let (tk, is_float, is_str) = match key {
        "edition" | "editionNumber" => (Tier1Key::Edition, false, false),
        "subCentre" => (Tier1Key::SubCentre, false, false),
        "dataDate" | "date" => (Tier1Key::DataDate, false, false),
        "dataTime" => (Tier1Key::DataTime, false, false),
        "number" => (Tier1Key::Number, false, false),
        "totalNumber" => (Tier1Key::TotalNumber, false, false),
        "discipline" => (Tier1Key::Discipline, false, false),
        "parameterCategory" => (Tier1Key::ParameterCategory, false, false),
        "parameterNumber" => (Tier1Key::ParameterNumber, false, false),
        "table2Version" | "gribTablesVersionNo" => (Tier1Key::Table2Version, false, false),
        "indicatorOfParameter" => (Tier1Key::IndicatorOfParameter, false, false),
        "tablesVersion" => (Tier1Key::TablesVersion, false, false),
        "localTablesVersion" => (Tier1Key::LocalTablesVersion, false, false),
        "significanceOfReferenceTime" => (Tier1Key::SignificanceOfReferenceTime, false, false),
        "productionStatusOfProcessedData" => {
            (Tier1Key::ProductionStatusOfProcessedData, false, false)
        }
        "productDefinitionTemplateNumber" => {
            (Tier1Key::ProductDefinitionTemplateNumber, false, false)
        }
        "typeOfFirstFixedSurface" => (Tier1Key::TypeOfFirstFixedSurface, false, false),
        "typeOfSecondFixedSurface" => (Tier1Key::TypeOfSecondFixedSurface, false, false),
        "level" | "levelist" => (Tier1Key::Level, true, false),
        "topLevel" => (Tier1Key::TopLevel, true, false),
        "bottomLevel" => (Tier1Key::BottomLevel, true, false),
        "localDefinitionNumber" => (Tier1Key::LocalDefinitionNumber, false, false),
        "experimentVersionNumber" => (Tier1Key::ExperimentVersionNumber, false, true),
        "constituentType" => (Tier1Key::ConstituentType, false, false),
        "aerosolType" => (Tier1Key::AerosolType, false, false),
        "directionNumber" => (Tier1Key::DirectionNumber, false, false),
        "frequencyNumber" => (Tier1Key::FrequencyNumber, false, false),
        "numberOfDirections" => (Tier1Key::NumberOfDirections, false, false),
        "numberOfFrequencies" => (Tier1Key::NumberOfFrequencies, false, false),
        "satelliteSeries" => (Tier1Key::SatelliteSeries, false, false),
        "satelliteNumber" => (Tier1Key::SatelliteNumber, false, false),
        "instrumentType" => (Tier1Key::InstrumentType, false, false),
        "NB" | "numberOfSpectralBands" => (Tier1Key::NumberOfSpectralBands, false, false),
        "msgOffset" => (Tier1Key::MsgOffset, false, false),
        "msgLen" => (Tier1Key::MsgLen, false, false),
        "subIndex" => (Tier1Key::SubIndex, false, false),
        _ => return None,
    };
    if is_float && cast == FilterKeyCast::Str {
        return None;
    }
    let _ = is_str;
    Some(tk)
}

fn classify_tier2_key(key: &str, _cast: FilterKeyCast) -> Option<Tier2Key> {
    match key {
        "typeOfLevel" | "levtype" => Some(Tier2Key::TypeOfLevel),
        "paramId" => Some(Tier2Key::ParamId),
        "shortName" => Some(Tier2Key::ShortName),
        "param" => Some(Tier2Key::Param),
        "centre" => Some(Tier2Key::Centre),
        "dataType" => Some(Tier2Key::DataType),
        "stepType" => Some(Tier2Key::StepType),
        "marsClass" => Some(Tier2Key::MarsClass),
        "marsType" => Some(Tier2Key::MarsType),
        "marsStream" => Some(Tier2Key::MarsStream),
        "datasetForLocal" => Some(Tier2Key::DatasetForLocal),
        "MTG2Switch" => Some(Tier2Key::Mtg2Switch),
        "bitmapPresent" => Some(Tier2Key::BitmapPresent),
        "numberOfMissing" => Some(Tier2Key::NumberOfMissing),
        "numberOfCodedValues" => Some(Tier2Key::NumberOfCodedValues),
        "typeOfProcessedData" => Some(Tier2Key::TypeOfProcessedData),
        "missingValueManagementUsed" => Some(Tier2Key::MissingValueManagementUsed),
        "PVPresent" => Some(Tier2Key::PvPresent),
        _ => None,
    }
}

fn tier2_cost_rank(k: Tier2Key) -> u8 {
    match k {
        Tier2Key::Centre
        | Tier2Key::DataType
        | Tier2Key::MarsClass
        | Tier2Key::MarsType
        | Tier2Key::MarsStream
        | Tier2Key::DatasetForLocal
        | Tier2Key::BitmapPresent
        | Tier2Key::NumberOfMissing
        | Tier2Key::NumberOfCodedValues
        | Tier2Key::TypeOfProcessedData
        | Tier2Key::MissingValueManagementUsed
        | Tier2Key::PvPresent => 0,
        Tier2Key::Mtg2Switch | Tier2Key::StepType => 1,
        Tier2Key::TypeOfLevel => 2,
        Tier2Key::ParamId | Tier2Key::ShortName | Tier2Key::Param => 3,
    }
}

fn is_known_post_key(key: &str, cast: FilterKeyCast) -> bool {
    let (known, is_float, is_list) = match key {
        "time" | "step" | "stepUnits" | "valid_time" | "endStep" if cast == FilterKeyCast::None => {
            return true;
        }
        "centreDescription"
        | "editionNumber"
        | "name"
        | "units"
        | "cfName"
        | "cfVarName"
        | "stepUnits"
        | "stepRange"
        | "startStep"
        | "endStep"
        | "validityDate"
        | "validityTime"
        | "tablesVersion"
        | "table2Version"
        | "gribTablesVersionNo"
        | "localTablesVersion"
        | "significanceOfReferenceTime"
        | "productionStatusOfProcessedData"
        | "typeOfProcessedData"
        | "generatingProcessIdentifier"
        | "backgroundProcess"
        | "typeOfGeneratingProcess"
        | "missingValueManagementUsed"
        | "gridDefinitionDescription"
        | "gridType"
        | "packingType"
        | "bitsPerValue"
        | "dataRepresentationTemplateNumber"
        | "numberOfPoints"
        | "bitmapPresent"
        | "numberOfMissing"
        | "numberOfCodedValues"
        | "PLPresent"
        | "PVPresent"
        | "projectionCentreFlag"
        | "NV"
        | "md5GridSection"
        | "uvRelativeToGrid"
        | "iScansNegatively"
        | "jScansPositively"
        | "jPointsAreConsecutive"
        | "alternativeRowScanning"
        | "Ni"
        | "Nx"
        | "Nj"
        | "Ny"
        | "N"
        | "Nside"
        | "orderingConvention"
        | "gridPointPosition"
        | "J"
        | "pentagonalResolutionParameterJ"
        | "K"
        | "pentagonalResolutionParameterK"
        | "M"
        | "pentagonalResolutionParameterM"
        | "Xo"
        | "Yo"
        | "dx"
        | "dy"
        | "LaR"
        | "LoR"
        | "numberOfGridUsed"
        | "numberOfGridInReference"
        | "uuidOfHGrid"
        | "uuidOfVGrid"
        | "gridName"
        | "unstructuredGridType"
        | "unstructuredGridSubtype"
        | "pdtSupported"
        | "calendarIdPresent"
        | "calendarIdentificationTemplateNumber"
        | "typeOfCalendar"
        | "paleontologicalOffset"
        | "Di"
        | "Dj"
        | "latitudeOfGridPoints"
        | "longitudeOfGridPoints" => (true, false, false),
        "missingValue"
        | "primaryMissingValueSubstitute"
        | "secondaryMissingValueSubstitute"
        | "centreLatitudeInDegrees"
        | "centreLongitudeInDegrees"
        | "latitudeOfFirstGridPointInDegrees"
        | "latitudeOfLastGridPointInDegrees"
        | "longitudeOfFirstGridPointInDegrees"
        | "longitudeOfLastGridPointInDegrees"
        | "iDirectionIncrementInDegrees"
        | "jDirectionIncrementInDegrees"
        | "angleOfRotationInDegrees"
        | "latitudeOfSouthernPoleInDegrees"
        | "longitudeOfSouthernPoleInDegrees"
        | "LaDInDegrees"
        | "LoVInDegrees"
        | "Latin1InDegrees"
        | "Latin2InDegrees"
        | "DxInMetres"
        | "DyInMetres"
        | "DiInMetres"
        | "DjInMetres"
        | "stretchingFactor"
        | "latitudeOfStretchingPoleInDegrees"
        | "longitudeOfStretchingPoleInDegrees"
        | "standardParallelInDegrees"
        | "centralLongitudeInDegrees"
        | "LapInDegrees"
        | "LopInDegrees"
        | "latitudeOfSubSatellitePointInDegrees"
        | "longitudeOfSubSatellitePointInDegrees"
        | "XpInGridLengths"
        | "YpInGridLengths"
        | "orientationOfTheGridInDegrees"
        | "NrInRadiusOfEarth"
        | "latitudeOfReferencePointInDegrees"
        | "longitudeOfReferencePointInDegrees"
        | "scaleFactorAtReferencePoint"
        | "XRInMetres"
        | "YRInMetres"
        | "X1InGridLengths"
        | "Y1InGridLengths"
        | "X2InGridLengths"
        | "Y2InGridLengths"
        | "centralWavelengthInMicrometres"
        | "nlev"
        | "numberOfVGridUsed" => (true, true, false),
        "pl" | "pv" => (true, false, true),
        _ => (false, false, false),
    };
    if !known {
        return false;
    }
    if is_list && cast != FilterKeyCast::None {
        return false;
    }
    if is_float && cast == FilterKeyCast::Str {
        return false;
    }
    true
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum EvalVal<'a> {
    Int(i64),
    Float(f64),
    Str(Cow<'a, str>),
    NonScalar,
}

impl<'a> EvalVal<'a> {
    #[inline]
    pub(crate) fn undef() -> Self {
        Self::Str(Cow::Borrowed("undef"))
    }
}

#[inline]
pub(crate) fn matches_filter_scalar(val: &EvalVal<'_>, choice: &FilterScalarValue) -> bool {
    match val {
        EvalVal::Int(a) => crate::mars::match_scalar_parts(Some(*a), None, None, choice),
        EvalVal::Float(a) => crate::mars::match_scalar_parts(None, Some(*a), None, choice),
        EvalVal::Str(a) => crate::mars::match_scalar_parts(None, None, Some(a.as_ref()), choice),
        EvalVal::NonScalar => false,
    }
}

#[inline]
pub(crate) fn matches_uuid_filter_scalar(val: &EvalVal<'_>, choice: &FilterScalarValue) -> bool {
    if let (EvalVal::Str(a), FilterScalarValue::Str(b)) = (val, choice) {
        if let Some(matched) = crate::projections::uuid_hex_eq(a.as_ref(), b) {
            return matched;
        }
    }
    matches_filter_scalar(val, choice)
}

#[inline]
fn matches_clause_on_meta(meta: &SubmessageMeta, clause: &FilterClause) -> bool {
    if clause.key == "param" {
        let sn = eval_meta_key(meta, "shortName", clause.cast);
        let pid = eval_meta_key(meta, "paramId", clause.cast);
        return clause.choices.iter().any(|c| {
            sn.as_ref().is_some_and(|v| matches_filter_scalar(v, c))
                || pid.as_ref().is_some_and(|v| matches_filter_scalar(v, c))
        });
    }
    if let Some(val) = eval_meta_key(meta, &clause.key, clause.cast) {
        return if matches!(clause.key.as_str(), "uuidOfHGrid" | "uuidOfVGrid") {
            clause
                .choices
                .iter()
                .any(|c| matches_uuid_filter_scalar(&val, c))
        } else {
            clause
                .choices
                .iter()
                .any(|c| matches_filter_scalar(&val, c))
        };
    }
    true
}

#[inline]
fn cast_int<'a>(v: i64, cast: FilterKeyCast) -> EvalVal<'a> {
    match cast {
        FilterKeyCast::None | FilterKeyCast::Int => EvalVal::Int(v),
        FilterKeyCast::Float => EvalVal::Float(v as f64),
        FilterKeyCast::Str => EvalVal::Str(Cow::Owned(v.to_string())),
    }
}

#[inline]
fn cast_opt_int<'a>(opt: Option<i64>, cast: FilterKeyCast) -> EvalVal<'a> {
    match opt {
        Some(v) => cast_int(v, cast),
        None => EvalVal::undef(),
    }
}

#[inline]
fn cast_f64<'a>(v: f64, cast: FilterKeyCast) -> EvalVal<'a> {
    match cast {
        FilterKeyCast::None | FilterKeyCast::Float => EvalVal::Float(v),
        FilterKeyCast::Int => {
            if !v.is_finite() || v < -9223372036854775808.0_f64 || v >= 9223372036854775808.0_f64 {
                EvalVal::undef()
            } else {
                EvalVal::Int(v.trunc() as i64)
            }
        }
        FilterKeyCast::Str => EvalVal::undef(),
    }
}

#[inline]
fn cast_opt_f64<'a>(opt: Option<f64>, cast: FilterKeyCast) -> EvalVal<'a> {
    match opt {
        Some(v) => cast_f64(v, cast),
        None => EvalVal::undef(),
    }
}

#[inline]
fn cast_str<'a>(s: &'a str, cast: FilterKeyCast) -> EvalVal<'a> {
    match cast {
        FilterKeyCast::None | FilterKeyCast::Str => EvalVal::Str(Cow::Borrowed(s)),
        FilterKeyCast::Int => match s.trim().parse::<i64>() {
            Ok(v) => EvalVal::Int(v),
            Err(_) => EvalVal::undef(),
        },
        FilterKeyCast::Float => match s.trim().parse::<f64>() {
            Ok(v) => EvalVal::Float(v),
            Err(_) => EvalVal::undef(),
        },
    }
}

#[inline]
fn cast_opt_str<'a>(opt: Option<&'a str>, cast: FilterKeyCast) -> EvalVal<'a> {
    match opt {
        Some(s) => cast_str(s, cast),
        None => EvalVal::undef(),
    }
}

#[inline]
fn cast_str_owned<'a>(s: String, cast: FilterKeyCast) -> EvalVal<'a> {
    match cast {
        FilterKeyCast::None | FilterKeyCast::Str => EvalVal::Str(Cow::Owned(s)),
        FilterKeyCast::Int => match s.trim().parse::<i64>() {
            Ok(v) => EvalVal::Int(v),
            Err(_) => EvalVal::undef(),
        },
        FilterKeyCast::Float => match s.trim().parse::<f64>() {
            Ok(v) => EvalVal::Float(v),
            Err(_) => EvalVal::undef(),
        },
    }
}

fn eval_tier1(
    data: &[u8],
    sub: &SubmessageRef,
    logical_offset: usize,
    clauses: &[(Tier1Key, FilterKeyCast, Vec<FilterScalarValue>)],
) -> bool {
    if clauses.is_empty() {
        return true;
    }

    let sec1 = sub.sections[1].map(|s| s.slice(data)).unwrap_or(&[]);
    let sec4 = sub.sections[4].map(|s| s.slice(data)).unwrap_or(&[]);

    // Lazily populated only when a Tier-1 clause actually touches PDT / local blocks.
    let mut pdt_cache = None;
    let mut g1_local_cache = None;
    let mut g2_sec2_cache = None;

    for (key, cast, choices) in clauses {
        let val: EvalVal<'_> = match key {
            Tier1Key::Edition => cast_int(i64::from(sub.edition), *cast),
            Tier1Key::MsgOffset => cast_int(i64::try_from(logical_offset).unwrap_or(0), *cast),
            Tier1Key::MsgLen => cast_int(i64::try_from(sub.msg_len).unwrap_or(0), *cast),
            Tier1Key::SubIndex => cast_int(i64::from(sub.sub_index), *cast),
            Tier1Key::SubCentre => {
                let sc = if sub.edition == 1 {
                    sec1.get(25).map(|&b| b as i64).unwrap_or(0)
                } else if sec1.len() >= 21 {
                    u16_be(&sec1[7..9]) as i64
                } else {
                    0
                };
                cast_int(sc, *cast)
            }
            Tier1Key::DataDate => {
                let d = if sub.edition == 1 {
                    if sec1.len() >= 25 {
                        grib1_date(
                            sec1[24] as i64,
                            sec1[12] as i64,
                            sec1[13] as i64,
                            sec1[14] as i64,
                        )
                    } else {
                        0
                    }
                } else if sec1.len() >= 21 {
                    (u16_be(&sec1[12..14]) as i64) * 10_000
                        + (sec1[14] as i64) * 100
                        + (sec1[15] as i64)
                } else {
                    2000 * 10_000 + 101
                };
                cast_int(d, *cast)
            }
            Tier1Key::DataTime => {
                let t = if sub.edition == 1 {
                    if sec1.len() >= 17 {
                        (sec1[15] as i64) * 100 + (sec1[16] as i64)
                    } else {
                        0
                    }
                } else if sec1.len() >= 21 {
                    (sec1[16] as i64) * 100 + (sec1[17] as i64)
                } else {
                    0
                };
                cast_int(t, *cast)
            }
            Tier1Key::Table2Version => {
                if sub.edition == 1 && sec1.len() >= 4 {
                    cast_int(sec1[3] as i64, *cast)
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::IndicatorOfParameter => {
                if sub.edition == 1 && sec1.len() >= 9 {
                    cast_int(sec1[8] as i64, *cast)
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::Discipline => {
                if sub.edition == 2 {
                    cast_int(i64::from(sub.discipline), *cast)
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::TablesVersion => {
                if sub.edition == 2 {
                    let tv = if sec1.len() >= 21 { sec1[9] as i64 } else { 33 };
                    cast_int(tv, *cast)
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::LocalTablesVersion => {
                if sub.edition == 2 {
                    let ltv = if sec1.len() >= 21 { sec1[10] as i64 } else { 0 };
                    cast_int(ltv, *cast)
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::SignificanceOfReferenceTime => {
                if sub.edition == 2 {
                    cast_opt_int(sec1.get(11).map(|&b| i64::from(b)), *cast)
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::ProductionStatusOfProcessedData => {
                if sub.edition == 2 {
                    cast_opt_int(sec1.get(19).map(|&b| i64::from(b)), *cast)
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::ProductDefinitionTemplateNumber => {
                if sub.edition == 2 {
                    let pdt = if sec4.len() >= 9 {
                        u16_be(&sec4[7..9]) as i64
                    } else {
                        0
                    };
                    cast_int(pdt, *cast)
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::ParameterCategory => {
                if sub.edition == 2 && sec4.len() >= 11 {
                    cast_int(sec4[9] as i64, *cast)
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::ParameterNumber => {
                if sub.edition == 2 && sec4.len() >= 11 {
                    cast_int(sec4[10] as i64, *cast)
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::Level => {
                let lvl = if sub.edition == 1 {
                    let (level, top_level, _) = parse_grib1_level_fields(sec1);
                    top_level.unwrap_or_else(|| level.unwrap_or(0)) as f64
                } else {
                    let t1 = *pdt_cache.get_or_insert_with(|| tier1_pdt_view(sec4));
                    let ps = if sec1.len() >= 21 { sec1[19] as i64 } else { 0 };
                    compute_g2_level_from_surfaces(
                        t1.type_of_first_fixed_surface,
                        t1.scale_factor_of_first_fixed_surface,
                        t1.scaled_value_of_first_fixed_surface,
                        t1.type_of_second_fixed_surface,
                        t1.scale_factor_of_second_fixed_surface,
                        t1.scaled_value_of_second_fixed_surface,
                        ps,
                    )
                    .0
                };
                cast_f64(lvl, *cast)
            }
            Tier1Key::TopLevel => {
                let lvl = if sub.edition == 1 {
                    let (level, top_level, _) = parse_grib1_level_fields(sec1);
                    top_level.unwrap_or_else(|| level.unwrap_or(0)) as f64
                } else {
                    let t1 = *pdt_cache.get_or_insert_with(|| tier1_pdt_view(sec4));
                    let ps = if sec1.len() >= 21 { sec1[19] as i64 } else { 0 };
                    compute_g2_surface_level(
                        t1.type_of_first_fixed_surface,
                        t1.scale_factor_of_first_fixed_surface,
                        t1.scaled_value_of_first_fixed_surface,
                        ps,
                    )
                    .0
                };
                cast_f64(lvl, *cast)
            }
            Tier1Key::BottomLevel => {
                let lvl = if sub.edition == 1 {
                    let (level, _, bottom_level) = parse_grib1_level_fields(sec1);
                    bottom_level.unwrap_or_else(|| level.unwrap_or(0)) as f64
                } else {
                    let t1 = *pdt_cache.get_or_insert_with(|| tier1_pdt_view(sec4));
                    let ps = if sec1.len() >= 21 { sec1[19] as i64 } else { 0 };
                    match t1.type_of_second_fixed_surface {
                        Some(t2) if t2 != 255 => {
                            compute_g2_surface_level(
                                Some(t2),
                                t1.scale_factor_of_second_fixed_surface,
                                t1.scaled_value_of_second_fixed_surface,
                                ps,
                            )
                            .0
                        }
                        _ => {
                            compute_g2_surface_level(
                                t1.type_of_first_fixed_surface,
                                t1.scale_factor_of_first_fixed_surface,
                                t1.scaled_value_of_first_fixed_surface,
                                ps,
                            )
                            .0
                        }
                    }
                };
                cast_f64(lvl, *cast)
            }
            Tier1Key::TypeOfFirstFixedSurface => {
                if sub.edition == 2 {
                    let t1 = *pdt_cache.get_or_insert_with(|| tier1_pdt_view(sec4));
                    cast_opt_int(t1.type_of_first_fixed_surface, *cast)
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::TypeOfSecondFixedSurface => {
                if sub.edition == 2 {
                    let t1 = *pdt_cache.get_or_insert_with(|| tier1_pdt_view(sec4));
                    cast_opt_int(t1.type_of_second_fixed_surface, *cast)
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::Number => {
                let n = if sub.edition == 1 {
                    g1_local_cache
                        .get_or_insert_with(|| scan_grib1_local_header(sec1))
                        .number
                } else {
                    pdt_cache.get_or_insert_with(|| tier1_pdt_view(sec4)).number
                };
                cast_opt_int(n, *cast)
            }
            Tier1Key::TotalNumber => {
                let n = if sub.edition == 1 {
                    g1_local_cache
                        .get_or_insert_with(|| scan_grib1_local_header(sec1))
                        .total_number
                } else {
                    pdt_cache
                        .get_or_insert_with(|| tier1_pdt_view(sec4))
                        .total_number
                };
                cast_opt_int(n, *cast)
            }
            Tier1Key::LocalDefinitionNumber => {
                let ldn = if sub.edition == 1 {
                    g1_local_cache
                        .get_or_insert_with(|| scan_grib1_local_header(sec1))
                        .local_definition_number
                } else {
                    let s2h = *g2_sec2_cache.get_or_insert_with(|| {
                        let sec2 = sub.sections[2].map(|s| s.slice(data));
                        let (c, sc, ps) = if sec1.len() >= 21 {
                            (
                                u16_be(&sec1[5..7]) as i64,
                                u16_be(&sec1[7..9]) as i64,
                                sec1[19] as i64,
                            )
                        } else {
                            (0, 0, 0)
                        };
                        sec2.map(|s| scan_grib2_sec2_header(s, c, sc, ps))
                            .unwrap_or_default()
                    });
                    s2h.local_definition_number
                };
                cast_opt_int(ldn, *cast)
            }
            Tier1Key::ExperimentVersionNumber => {
                let ev_bytes = if sub.edition == 1 {
                    g1_local_cache
                        .get_or_insert_with(|| scan_grib1_local_header(sec1))
                        .expver_bytes
                } else {
                    let s2h = *g2_sec2_cache.get_or_insert_with(|| {
                        let sec2 = sub.sections[2].map(|s| s.slice(data));
                        let (c, sc, ps) = if sec1.len() >= 21 {
                            (
                                u16_be(&sec1[5..7]) as i64,
                                u16_be(&sec1[7..9]) as i64,
                                sec1[19] as i64,
                            )
                        } else {
                            (0, 0, 0)
                        };
                        sec2.map(|s| scan_grib2_sec2_header(s, c, sc, ps))
                            .unwrap_or_default()
                    });
                    s2h.expver_bytes
                };
                match ev_bytes.and_then(|b| parse_expver_bytes(&b)) {
                    Some(s) => cast_str_owned(s, *cast),
                    None => EvalVal::undef(),
                }
            }
            Tier1Key::ConstituentType => {
                if sub.edition == 2 {
                    cast_opt_int(
                        pdt_cache
                            .get_or_insert_with(|| tier1_pdt_view(sec4))
                            .constituent_type,
                        *cast,
                    )
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::AerosolType => {
                if sub.edition == 2 {
                    cast_opt_int(
                        pdt_cache
                            .get_or_insert_with(|| tier1_pdt_view(sec4))
                            .aerosol_type,
                        *cast,
                    )
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::DirectionNumber => {
                if sub.edition == 2 {
                    cast_opt_int(
                        pdt_cache
                            .get_or_insert_with(|| tier1_pdt_view(sec4))
                            .direction_number,
                        *cast,
                    )
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::FrequencyNumber => {
                if sub.edition == 2 {
                    cast_opt_int(
                        pdt_cache
                            .get_or_insert_with(|| tier1_pdt_view(sec4))
                            .frequency_number,
                        *cast,
                    )
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::NumberOfDirections => {
                if sub.edition == 2 {
                    cast_opt_int(
                        pdt_cache
                            .get_or_insert_with(|| tier1_pdt_view(sec4))
                            .number_of_directions,
                        *cast,
                    )
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::NumberOfFrequencies => {
                if sub.edition == 2 {
                    cast_opt_int(
                        pdt_cache
                            .get_or_insert_with(|| tier1_pdt_view(sec4))
                            .number_of_frequencies,
                        *cast,
                    )
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::SatelliteSeries => {
                if sub.edition == 2 {
                    cast_opt_int(
                        pdt_cache
                            .get_or_insert_with(|| tier1_pdt_view(sec4))
                            .satellite_series,
                        *cast,
                    )
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::SatelliteNumber => {
                if sub.edition == 2 {
                    cast_opt_int(
                        pdt_cache
                            .get_or_insert_with(|| tier1_pdt_view(sec4))
                            .satellite_number,
                        *cast,
                    )
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::InstrumentType => {
                if sub.edition == 2 {
                    cast_opt_int(
                        pdt_cache
                            .get_or_insert_with(|| tier1_pdt_view(sec4))
                            .instrument_type,
                        *cast,
                    )
                } else {
                    EvalVal::undef()
                }
            }
            Tier1Key::NumberOfSpectralBands => {
                if sub.edition == 2 {
                    cast_opt_int(
                        pdt_cache.get_or_insert_with(|| tier1_pdt_view(sec4)).nb,
                        *cast,
                    )
                } else {
                    EvalVal::undef()
                }
            }
        };

        if !choices.iter().any(|c| matches_filter_scalar(&val, c)) {
            return false;
        }
    }
    true
}

#[inline]
fn tier1_pdt_view(sec4: &[u8]) -> crate::pdt_ext::PdtTier1Fields {
    if sec4.len() < 9 {
        return crate::pdt_ext::PdtTier1Fields::default();
    }
    let nv = u16_be(&sec4[5..7]) as usize;
    let pdt = u16_be(&sec4[7..9]) as i64;
    extract_grib2_pdt_tier1(pdt, &sec4[9..], sec4.len(), nv)
}

// ============================================================================
// Tier-2 Minimal Concept Rejection (Zero Section 3 Grid / PV / MD5 Parsing)
// ============================================================================

fn eval_tier2(
    data: &[u8],
    sub: &SubmessageRef,
    reg: &Registry,
    prefer_local_concepts: bool,
    clauses: &[(Tier2Key, FilterKeyCast, Vec<FilterScalarValue>)],
    concept_cache: Option<&mut ConceptCache>,
) -> bool {
    if clauses.is_empty() {
        return true;
    }
    let sec1 = sub.sections[1].map(|s| s.slice(data)).unwrap_or(&[]);
    let sec2 = sub.sections[2].map(|s| s.slice(data));
    let sec4 = sub.sections[4].map(|s| s.slice(data)).unwrap_or(&[]);

    let needs_full_concept = clauses.iter().any(|(k, _, _)| {
        matches!(
            k,
            Tier2Key::TypeOfLevel
                | Tier2Key::ParamId
                | Tier2Key::ShortName
                | Tier2Key::Param
                | Tier2Key::StepType
                | Tier2Key::Mtg2Switch
        )
    });

    let match_resolved_clause = |key: &Tier2Key,
                                 cast: FilterKeyCast,
                                 choices: &[FilterScalarValue],
                                 resolved_opt: &Option<ResolvedMetadata>|
     -> bool {
        let Some(r) = resolved_opt.as_ref() else {
            return false;
        };
        if matches!(key, Tier2Key::Param) {
            let sn_val = cast_str(&r.short_name, cast);
            let pid_val = cast_int(r.param_id, cast);
            return choices
                .iter()
                .any(|c| matches_filter_scalar(&sn_val, c) || matches_filter_scalar(&pid_val, c));
        }
        let val = match key {
            Tier2Key::StepType => cast_str(&r.step_type, cast),
            Tier2Key::TypeOfLevel => cast_str(&r.type_of_level, cast),
            Tier2Key::ParamId => cast_int(r.param_id, cast),
            Tier2Key::ShortName => cast_str(&r.short_name, cast),
            Tier2Key::Mtg2Switch => cast_int(r.mtg2_switch, cast),
            _ => EvalVal::undef(),
        };
        choices.iter().any(|c| matches_filter_scalar(&val, c))
    };

    if sub.edition == 1 {
        let centre = sec1.get(4).map(|&b| b as i64).unwrap_or(0);
        let sub_centre = sec1.get(25).map(|&b| b as i64).unwrap_or(0);
        let local_hdr = scan_grib1_local_header(sec1);
        let mut resolved_opt: Option<ResolvedMetadata> = None;

        if needs_full_concept {
            let table2_version = sec1[3] as i64;
            let grid_definition = sec2.map(|s| s[5] as i64).unwrap_or(sec1[6] as i64);
            let (level, top_level, bottom_level) = parse_grib1_level_fields(sec1);
            let fields = Grib1Fields {
                table2_version,
                centre,
                generating_process_identifier: sec1[5] as i64,
                grid_definition,
                indicator_of_parameter: sec1[8] as i64,
                indicator_of_type_of_level: sec1[9] as i64,
                level,
                top_level,
                bottom_level,
                year_of_century: sec1[12] as i64,
                month: sec1[13] as i64,
                day: sec1[14] as i64,
                hour: sec1[15] as i64,
                minute: sec1[16] as i64,
                unit_of_time_range: sec1[17] as i64,
                p1: sec1[18] as i64,
                p2: sec1[19] as i64,
                time_range_indicator: sec1[20] as i64,
                century: sec1[24] as i64,
                sub_centre,
                local_definition_number: local_hdr.local_definition_number,
                mars_class: local_hdr.mars_class_code,
                mars_type: local_hdr.mars_type_code,
                mars_stream: local_hdr.mars_stream_code,
                local_element_number: None,
                step_units: 1,
                prefer_local_concepts,
                extra_ints: Vec::new(),
            };
            resolved_opt = Some(match concept_cache {
                Some(cc) => cc.resolve_grib1(reg, &fields),
                None => resolve_grib1(reg, &fields),
            });
        }

        for (key, cast, choices) in clauses {
            let val: EvalVal<'_> = match key {
                Tier2Key::Centre => cast_str(reg.centre(1, centre).0, *cast),
                Tier2Key::DataType => {
                    let dt = local_hdr
                        .mars_type_code
                        .and_then(|mt| reg.mars_type(mt))
                        .unwrap_or("an");
                    cast_str(dt, *cast)
                }
                Tier2Key::MarsClass => eval_mars_code_val(
                    local_hdr.mars_class_code,
                    local_hdr.mars_class_code.and_then(|c| reg.mars_class(c)),
                    *cast,
                ),
                Tier2Key::MarsType => eval_mars_code_val(
                    local_hdr.mars_type_code,
                    local_hdr.mars_type_code.and_then(|c| reg.mars_type(c)),
                    *cast,
                ),
                Tier2Key::MarsStream => eval_mars_code_val(
                    local_hdr.mars_stream_code,
                    local_hdr.mars_stream_code.and_then(|c| reg.mars_stream(c)),
                    *cast,
                ),
                Tier2Key::DatasetForLocal => cast_str("unknown", *cast),
                Tier2Key::Mtg2Switch => cast_int(-1, *cast),
                Tier2Key::BitmapPresent => cast_int(
                    i64::from(grib1_bitmap_present(sub.sections[3].map(|s| s.slice(data)))),
                    *cast,
                ),
                Tier2Key::NumberOfMissing => {
                    let sec3 = sub.sections[3].map(|s| s.slice(data));
                    let n_missing = if grib1_bitmap_present(sec3) {
                        let n_pts = sec2
                            .map(|s| {
                                parse_grib1_grid_with_centre(s, Some(centre as u16))
                                    .number_of_points
                            })
                            .unwrap_or(0);
                        grib1_number_of_missing(sec3, n_pts)
                    } else {
                        0
                    };
                    cast_int(i64::try_from(n_missing).unwrap_or(0), *cast)
                }
                Tier2Key::NumberOfCodedValues => {
                    let sec3 = sub.sections[3].map(|s| s.slice(data));
                    let n_pts = sec2
                        .map(|s| {
                            parse_grib1_grid_with_centre(s, Some(centre as u16)).number_of_points
                        })
                        .unwrap_or(0);
                    let n_missing = if grib1_bitmap_present(sec3) {
                        grib1_number_of_missing(sec3, n_pts)
                    } else {
                        0
                    };
                    cast_int(
                        i64::try_from(n_pts.saturating_sub(n_missing)).unwrap_or(0),
                        *cast,
                    )
                }
                Tier2Key::TypeOfProcessedData => EvalVal::undef(),
                Tier2Key::MissingValueManagementUsed => EvalVal::undef(),
                Tier2Key::PvPresent => {
                    let has_pv = sec2.is_some_and(|s2| s2.len() >= 4 && s2[3] > 0);
                    cast_int(i64::from(has_pv), *cast)
                }
                Tier2Key::StepType
                | Tier2Key::TypeOfLevel
                | Tier2Key::ParamId
                | Tier2Key::ShortName
                | Tier2Key::Param => {
                    if !match_resolved_clause(key, *cast, choices, &resolved_opt) {
                        return false;
                    }
                    continue;
                }
            };
            if !choices.iter().any(|c| matches_filter_scalar(&val, c)) {
                return false;
            }
        }
        return true;
    }

    // GRIB2 Tier-2: zero Section 3 grid parsing (reads only 2 bytes of Sec 3 if present).
    let mut f = Grib2Fields::default();
    f.discipline = sub.discipline as i64;
    f.prefer_local_concepts = prefer_local_concepts;
    if sec1.len() >= 21 {
        f.centre = u16_be(&sec1[5..7]) as i64;
        f.sub_centre = u16_be(&sec1[7..9]) as i64;
        f.tables_version = sec1[9] as i64;
        f.local_tables_version = sec1[10] as i64;
        f.year = u16_be(&sec1[12..14]) as i64;
        f.month = sec1[14] as i64;
        f.day = sec1[15] as i64;
        f.hour = sec1[16] as i64;
        f.minute = sec1[17] as i64;
        f.second = sec1[18] as i64;
        f.production_status = sec1[19] as i64;
        f.type_of_processed_data = sec1[20] as i64;
    }
    if let Some(s2) = sec2 {
        let s2h = scan_grib2_sec2_header(s2, f.centre, f.sub_centre, f.production_status);
        f.mars_class = s2h.mars_class_code;
        f.mars_type = s2h.mars_type_code;
        f.mars_stream = s2h.mars_stream_code;
        f.destine_dataset = s2h.destine_dataset;
        f.generation = s2h.generation;
    }

    let resolved_opt: Option<ResolvedMetadata> = if needs_full_concept {
        if let Some(sec3_span) = sub.sections[3] {
            extract_grib2_sec3_concept_fields(sec3_span.slice(data), &mut f);
        }
        if sec4.len() >= 9 {
            f.nv = u16_be(&sec4[5..7]) as i64;
            let pdt = u16_be(&sec4[7..9]) as i64;
            f.product_definition_template_number = pdt;
            let _ = parse_grib2_pdt_full(pdt, &sec4[9..], sec4.len(), f.nv.max(0) as usize, &mut f);
        }
        Some(match concept_cache {
            Some(cc) => cc.resolve_grib2(reg, &f),
            None => resolve_grib2(reg, &f),
        })
    } else {
        None
    };

    let sec5 = sub.sections[5].map(|s| s.slice(data)).unwrap_or(&[]);
    let sec6 = sub.sections[6].map(|s| s.slice(data));

    for (key, cast, choices) in clauses {
        let val: EvalVal<'_> = match key {
            Tier2Key::Centre => cast_str(reg.centre(2, f.centre).0, *cast),
            Tier2Key::DataType => {
                let dt = f
                    .mars_type
                    .and_then(|mt| reg.mars_type(mt))
                    .or_else(|| reg.grib2_data_type(f.type_of_processed_data))
                    .unwrap_or("missing");
                cast_str(dt, *cast)
            }
            Tier2Key::MarsClass => eval_mars_code_val(
                f.mars_class,
                f.mars_class.and_then(|c| reg.mars_class(c)),
                *cast,
            ),
            Tier2Key::MarsType => eval_mars_code_val(
                f.mars_type,
                f.mars_type.and_then(|c| reg.mars_type(c)),
                *cast,
            ),
            Tier2Key::MarsStream => eval_mars_code_val(
                f.mars_stream,
                f.mars_stream.and_then(|c| reg.mars_stream(c)),
                *cast,
            ),
            Tier2Key::DatasetForLocal => cast_str(
                gribx_registry::dispatch::compute_dataset_for_local(&f),
                *cast,
            ),
            Tier2Key::BitmapPresent => cast_int(i64::from(grib2_bitmap_present(sec6)), *cast),
            Tier2Key::NumberOfMissing => {
                let g2_n_pts = || {
                    let sec3 = sub.sections[3].map(|s| s.slice(data)).unwrap_or(&[]);
                    let raw_npts = if sec3.len() >= 10 {
                        u32_be(&sec3[6..10]) as usize
                    } else {
                        0
                    };
                    if raw_npts > 0 {
                        raw_npts
                    } else {
                        parse_grib2_grid(sec3, 0).number_of_points
                    }
                };
                let n_missing = if matches!(grib2_missing_mgmt(sec5), Some(1 | 2)) {
                    let n_pts = g2_n_pts();
                    crate::decode::grib2::count_grib2_complex_missing(data, sub, n_pts)
                        .unwrap_or_else(|_| {
                            if grib2_bitmap_present(sec6) {
                                grib2_number_of_missing(sec5, sec6, n_pts)
                            } else {
                                0
                            }
                        })
                } else if grib2_bitmap_present(sec6) {
                    grib2_number_of_missing(sec5, sec6, g2_n_pts())
                } else {
                    0
                };
                cast_int(i64::try_from(n_missing).unwrap_or(0), *cast)
            }
            Tier2Key::NumberOfCodedValues => {
                let n_coded = if sec5.len() >= 9 {
                    u32_be(&sec5[5..9]) as usize
                } else {
                    let sec3 = sub.sections[3].map(|s| s.slice(data)).unwrap_or(&[]);
                    let raw_npts = if sec3.len() >= 10 {
                        u32_be(&sec3[6..10]) as usize
                    } else {
                        parse_grib2_grid(sec3, 0).number_of_points
                    };
                    let n_missing = if grib2_bitmap_present(sec6) {
                        grib2_number_of_missing(sec5, sec6, raw_npts)
                    } else {
                        0
                    };
                    raw_npts.saturating_sub(n_missing)
                };
                cast_int(i64::try_from(n_coded).unwrap_or(0), *cast)
            }
            Tier2Key::TypeOfProcessedData => {
                eval_type_of_processed_data(sec1.get(20).copied(), *cast)
            }
            Tier2Key::MissingValueManagementUsed => {
                cast_opt_int(grib2_missing_mgmt(sec5).map(i64::from), *cast)
            }
            Tier2Key::PvPresent => {
                let has_pv = grib2_sec4_has_pv_tail(sec4);
                cast_int(i64::from(has_pv), *cast)
            }
            Tier2Key::Mtg2Switch
            | Tier2Key::StepType
            | Tier2Key::TypeOfLevel
            | Tier2Key::ParamId
            | Tier2Key::ShortName
            | Tier2Key::Param => {
                if !match_resolved_clause(key, *cast, choices, &resolved_opt) {
                    return false;
                }
                continue;
            }
        };
        if !choices.iter().any(|c| matches_filter_scalar(&val, c)) {
            return false;
        }
    }
    true
}

#[inline]
fn eval_mars_code_val<'a>(
    code: Option<i64>,
    abbrev: Option<&'a str>,
    cast: FilterKeyCast,
) -> EvalVal<'a> {
    match (code, abbrev) {
        (None, _) => EvalVal::undef(),
        (Some(c), Some(s)) => match cast {
            FilterKeyCast::Int => EvalVal::Int(c),
            FilterKeyCast::Float => EvalVal::Float(c as f64),
            FilterKeyCast::None | FilterKeyCast::Str => EvalVal::Str(Cow::Borrowed(s)),
        },
        (Some(c), None) => cast_int(c, cast),
    }
}

#[inline]
fn is_leap_year_post(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

#[inline]
fn days_in_month_post(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year_post(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

fn from_grib_date_time_post(date: i64, time: i64) -> Option<i64> {
    if date <= 0 || time < 0 {
        return None;
    }
    let hour = time / 100;
    let minute = time % 100;
    let year = date / 10000;
    let month = (date / 100) % 100;
    let day = date % 100;
    if !(1..=9999).contains(&year)
        || !(1..=12).contains(&month)
        || !(1..=days_in_month_post(year, month)).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
    {
        return None;
    }
    Some(
        gribx_registry::time::days_from_civil(year, month, day) * 86400 + hour * 3600 + minute * 60,
    )
}

#[inline]
fn extract_grib2_sec3_concept_fields(sec3: &[u8], f: &mut Grib2Fields) {
    if sec3.len() >= 14 {
        f.grid_definition_template_number = u16_be(&sec3[12..14]) as i64;
        if f.grid_definition_template_number == 101 && sec3.len() >= 19 {
            f.extra_ints
                .push(("numberOfGridUsed".into(), u24_be(&sec3[15..18]) as i64));
            f.extra_ints
                .push(("numberOfGridInReference".into(), sec3[18] as i64));
        }
    }
}

fn from_grib_step_post(step: &StepValue, step_unit: i64) -> Option<f64> {
    match step {
        StepValue::Int(raw) => {
            let to_sec = gribx_registry::time::step_unit_to_seconds(step_unit)?;
            Some((*raw as i128 * i128::from(to_sec)) as f64 / 3600.0)
        }
        StepValue::Text(s) => {
            let mut text = s.trim();
            if text.is_empty() || text == "unavailable" {
                return None;
            }
            if let Some(first_ch) = text.chars().next() {
                let rest = &text[first_ch.len_utf8()..];
                if let Some(pos) = rest.find('-') {
                    text = &rest[pos + 1..];
                }
            }
            if let Some((cnt_str, unit_str)) = text.split_once('x') {
                let cnt: f64 = cnt_str.trim().parse().ok()?;
                let unit_sec: f64 = match unit_str.trim() {
                    "3h" => 10_800.0,
                    "6h" => 21_600.0,
                    "12h" => 43_200.0,
                    "15m" => 900.0,
                    "30m" => 1_800.0,
                    "10Y" => 315_360_000.0,
                    "30Y" => 946_080_000.0,
                    _ => return None,
                };
                return cnt.is_finite().then_some(cnt * unit_sec / 3600.0);
            }
            let last = text.chars().last()?;
            let suffix_sec = match last {
                's' => Some(1.0_f64),
                'm' => Some(60.0_f64),
                'h' => Some(3600.0_f64),
                'D' | 'd' => Some(86400.0_f64),
                'M' => Some(2_592_000.0_f64),
                'Y' => Some(31_536_000.0_f64),
                'C' => Some(3_153_600_000.0_f64),
                _ => None,
            };
            if let Some(unit_sec) = suffix_sec {
                let num: f64 = text[..text.len() - last.len_utf8()].trim().parse().ok()?;
                return num.is_finite().then_some(num * unit_sec / 3600.0);
            }
            let to_sec = gribx_registry::time::step_unit_to_seconds(step_unit)?;
            let num: i128 = text.trim().parse().ok()?;
            Some((num * i128::from(to_sec)) as f64 / 3600.0)
        }
        StepValue::Unavailable => None,
    }
}

fn eval_step_value_post<'a>(step: &'a StepValue, cast: FilterKeyCast) -> EvalVal<'a> {
    match step {
        StepValue::Int(v) => cast_int(*v, cast),
        StepValue::Text(s) => cast_str(s, cast),
        StepValue::Unavailable => match cast {
            FilterKeyCast::None | FilterKeyCast::Str => EvalVal::Str(Cow::Borrowed("unavailable")),
            FilterKeyCast::Int | FilterKeyCast::Float => EvalVal::undef(),
        },
    }
}

fn eval_meta_key<'a>(
    meta: &'a SubmessageMeta,
    key: &str,
    cast: FilterKeyCast,
) -> Option<EvalVal<'a>> {
    let m = &meta.resolved;
    let g = &meta.grid;
    if cast == FilterKeyCast::None {
        match key {
            "time" => {
                return Some(match from_grib_date_time_post(m.data_date, m.data_time) {
                    Some(v) => EvalVal::Int(v),
                    None => EvalVal::undef(),
                });
            }
            "step" | "endStep" => {
                return Some(match from_grib_step_post(&m.end_step, m.step_units) {
                    Some(v) => EvalVal::Float(v),
                    None => EvalVal::undef(),
                });
            }
            "stepUnits" => return Some(EvalVal::Int(1)),
            "valid_time" => {
                return Some(
                    match from_grib_date_time_post(m.validity_date, m.validity_time) {
                        Some(v) => EvalVal::Int(v),
                        None => EvalVal::undef(),
                    },
                );
            }
            _ => {}
        }
    }

    let v = match key {
        "edition" | "editionNumber" => cast_int(i64::from(m.edition), cast),
        "discipline" => cast_opt_int(m.discipline, cast),
        "parameterCategory" => cast_opt_int(m.parameter_category, cast),
        "parameterNumber" => cast_opt_int(m.parameter_number, cast),
        "indicatorOfParameter" => cast_opt_int(m.indicator_of_parameter, cast),
        "productDefinitionTemplateNumber" => {
            cast_opt_int(m.product_definition_template_number, cast)
        }
        "typeOfFirstFixedSurface" => cast_opt_int(m.type_of_first_fixed_surface, cast),
        "typeOfSecondFixedSurface" => cast_opt_int(m.type_of_second_fixed_surface, cast),
        "constituentType" => cast_opt_int(m.constituent_type, cast),
        "aerosolType" => cast_opt_int(m.aerosol_type, cast),
        "centre" => cast_str(&m.centre, cast),
        "centreDescription" => cast_str(&m.centre_description, cast),
        "subCentre" => cast_int(m.sub_centre, cast),
        "paramId" => cast_int(m.param_id, cast),
        "shortName" => cast_str(&m.short_name, cast),
        "name" => cast_str(&m.name, cast),
        "units" => cast_str(&m.units, cast),
        "cfName" => cast_str(&m.cf_name, cast),
        "cfVarName" => cast_str(&m.cf_var_name, cast),
        "typeOfLevel" | "levtype" => cast_str(&m.type_of_level, cast),
        "level" | "levelist" => {
            if cast == FilterKeyCast::Str {
                return None;
            }
            cast_f64(m.level, cast)
        }
        "topLevel" => {
            if cast == FilterKeyCast::Str {
                return None;
            }
            cast_f64(meta.top_level, cast)
        }
        "bottomLevel" => {
            if cast == FilterKeyCast::Str {
                return None;
            }
            cast_f64(meta.bottom_level, cast)
        }
        "stepUnits" => cast_int(m.step_units, cast),
        "stepType" => cast_str(&m.step_type, cast),
        "stepRange" => cast_str_owned(format_step_range(&m.start_step, &m.end_step), cast),
        "dataDate" | "date" => cast_int(m.data_date, cast),
        "dataTime" => cast_int(m.data_time, cast),
        "startStep" => eval_step_value_post(&m.start_step, cast),
        "endStep" => eval_step_value_post(&m.end_step, cast),
        "validityDate" => cast_int(m.validity_date, cast),
        "validityTime" => cast_int(m.validity_time, cast),
        "dataType" => cast_str(&m.data_type, cast),
        "gridDefinitionDescription" => cast_str(&m.grid_definition_description, cast),
        "MTG2Switch" => cast_int(m.mtg2_switch, cast),
        "datasetForLocal" => cast_str(&m.dataset_for_local, cast),
        "gridType" => cast_str(&g.grid_type, cast),
        "gridName" => cast_opt_str(m.grid_name.as_deref(), cast),
        "unstructuredGridType" => cast_opt_str(m.unstructured_grid_type.as_deref(), cast),
        "unstructuredGridSubtype" => cast_opt_str(m.unstructured_grid_subtype.as_deref(), cast),
        "pdtSupported" => cast_int(i64::from(meta.pdt_supported), cast),
        "calendarIdPresent" => cast_int(i64::from(meta.calendar_id_present), cast),
        "calendarIdentificationTemplateNumber" => cast_opt_int(
            meta.calendar_identification_template_number.map(i64::from),
            cast,
        ),
        "typeOfCalendar" => cast_opt_int(meta.type_of_calendar.map(i64::from), cast),
        "paleontologicalOffset" => cast_opt_int(meta.paleontological_offset.map(i64::from), cast),
        "centreLatitudeInDegrees" => cast_opt_f64(
            match g.ext.as_deref() {
                Some(crate::grids_ext::ExtendedGridInfo::Ncep32769(n)) => {
                    Some(n.centre_latitude_deg)
                }
                _ => None,
            },
            cast,
        ),
        "centreLongitudeInDegrees" => cast_opt_f64(
            match g.ext.as_deref() {
                Some(crate::grids_ext::ExtendedGridInfo::Ncep32769(n)) => {
                    Some(n.centre_longitude_deg)
                }
                _ => None,
            },
            cast,
        ),
        "Di" => cast_opt_int(
            match g.ext.as_deref() {
                Some(crate::grids_ext::ExtendedGridInfo::Ncep32769(n)) => n.di.map(i64::from),
                _ => None,
            },
            cast,
        ),
        "Dj" => cast_opt_int(
            match g.ext.as_deref() {
                Some(crate::grids_ext::ExtendedGridInfo::Ncep32769(n)) => n.dj.map(i64::from),
                _ => None,
            },
            cast,
        ),
        "latitudeOfGridPoints" => cast_opt_int(
            match g.ext.as_deref() {
                Some(crate::grids_ext::ExtendedGridInfo::Ncep32769(n)) => {
                    Some(i64::from(n.latitude_of_grid_points))
                }
                _ => None,
            },
            cast,
        ),
        "longitudeOfGridPoints" => cast_opt_int(
            match g.ext.as_deref() {
                Some(crate::grids_ext::ExtendedGridInfo::Ncep32769(n)) => {
                    Some(i64::from(n.longitude_of_grid_points))
                }
                _ => None,
            },
            cast,
        ),
        "packingType" => cast_str(&meta.packing_type, cast),
        "bitsPerValue" => cast_int(i64::from(meta.bits_per_value), cast),
        "dataRepresentationTemplateNumber" => cast_opt_int(meta.drt_number.map(i64::from), cast),
        "numberOfPoints" => cast_int(i64::try_from(g.number_of_points).unwrap_or(0), cast),
        "bitmapPresent" => cast_int(i64::from(meta.bitmap_present), cast),
        "numberOfMissing" => {
            if matches!(meta.drt_number, Some(2 | 3))
                && matches!(meta.missing_value_management_used, Some(1 | 2))
            {
                return None;
            }
            cast_int(i64::try_from(meta.number_of_missing).unwrap_or(0), cast)
        }
        "numberOfCodedValues" => cast_int(
            i64::try_from(meta.number_of_coded_values).unwrap_or(0),
            cast,
        ),
        "tablesVersion" => cast_opt_int(meta.tables_version.map(i64::from), cast),
        "table2Version" | "gribTablesVersionNo" => {
            cast_opt_int(meta.table2_version.map(i64::from), cast)
        }
        "localTablesVersion" => cast_opt_int(meta.local_tables_version.map(i64::from), cast),
        "significanceOfReferenceTime" => {
            cast_opt_int(meta.significance_of_reference_time.map(i64::from), cast)
        }
        "productionStatusOfProcessedData" => {
            cast_opt_int(meta.production_status.map(i64::from), cast)
        }
        "typeOfProcessedData" => eval_type_of_processed_data(meta.type_of_processed_data, cast),
        "generatingProcessIdentifier" => {
            cast_opt_int(meta.generating_process_identifier.map(i64::from), cast)
        }
        "backgroundProcess" => cast_opt_int(meta.background_process.map(i64::from), cast),
        "typeOfGeneratingProcess" => {
            cast_opt_int(meta.type_of_generating_process.map(i64::from), cast)
        }
        "missingValueManagementUsed" => {
            cast_opt_int(meta.missing_value_management_used.map(i64::from), cast)
        }
        "primaryMissingValueSubstitute" => {
            if cast == FilterKeyCast::Str {
                return None;
            }
            cast_opt_f64(meta.primary_missing_value_substitute, cast)
        }
        "secondaryMissingValueSubstitute" => {
            if cast == FilterKeyCast::Str {
                return None;
            }
            cast_opt_f64(meta.secondary_missing_value_substitute, cast)
        }
        "PLPresent" => cast_int(i64::from(g.pl.is_some()), cast),
        "PVPresent" => cast_int(i64::from(meta.pv_present()), cast),
        "missingValue" => {
            if cast == FilterKeyCast::Str {
                return None;
            }
            cast_f64(meta.missing_value, cast)
        }
        "NV" => cast_int(i64::try_from(g.nv).unwrap_or(0), cast),
        "md5GridSection" => cast_str(&meta.md5_grid_section, cast),
        "uvRelativeToGrid" => cast_int(g.uv_relative_to_grid, cast),
        "iScansNegatively" => cast_int(i64::from(g.i_scans_negatively), cast),
        "jScansPositively" => cast_int(i64::from(g.j_scans_positively), cast),
        "jPointsAreConsecutive" => cast_int(i64::from(g.j_points_are_consecutive), cast),
        "alternativeRowScanning" => cast_int(i64::from(g.alternative_row_scanning), cast),
        "msgOffset" => cast_int(i64::try_from(meta.msg_offset).unwrap_or(0), cast),
        "msgLen" => cast_int(i64::try_from(meta.msg_len).unwrap_or(0), cast),
        "subIndex" => cast_int(i64::from(meta.sub_index), cast),
        "Ni" | "Nx" => cast_opt_int(g.ni.map(i64::from), cast),
        "Nj" | "Ny" => cast_opt_int(g.nj.map(i64::from), cast),
        "N" => cast_opt_int(g.n.map(i64::from), cast),
        "Nside" => cast_opt_int(
            if g.grid_type == "healpix" {
                g.n.map(i64::from)
            } else {
                None
            },
            cast,
        ),
        "orderingConvention" => cast_opt_str(g.ordering_convention.as_deref(), cast),
        "gridPointPosition" => cast_opt_int(g.grid_point_position.map(i64::from), cast),
        "J" | "pentagonalResolutionParameterJ" => cast_opt_int(g.j_param.map(i64::from), cast),
        "K" | "pentagonalResolutionParameterK" => cast_opt_int(g.k_param.map(i64::from), cast),
        "M" | "pentagonalResolutionParameterM" => cast_opt_int(g.m_param.map(i64::from), cast),
        "number" => cast_opt_int(meta.number, cast),
        "totalNumber" => cast_opt_int(meta.total_number, cast),
        "directionNumber" => cast_opt_int(meta.direction_number, cast),
        "frequencyNumber" => cast_opt_int(meta.frequency_number, cast),
        "numberOfDirections" => cast_opt_int(meta.number_of_directions, cast),
        "numberOfFrequencies" => cast_opt_int(meta.number_of_frequencies, cast),
        "satelliteSeries" => cast_opt_int(
            meta.satellite
                .as_ref()
                .and_then(|s| s.satellite_series)
                .map(i64::from),
            cast,
        ),
        "satelliteNumber" => cast_opt_int(
            meta.satellite
                .as_ref()
                .and_then(|s| s.satellite_number)
                .map(i64::from),
            cast,
        ),
        "instrumentType" => cast_opt_int(
            meta.satellite
                .as_ref()
                .and_then(|s| s.instrument_type)
                .map(i64::from),
            cast,
        ),
        "NB" | "numberOfSpectralBands" => {
            cast_opt_int(meta.satellite.as_ref().map(|s| i64::from(s.nb)), cast)
        }
        "localDefinitionNumber" => cast_opt_int(
            meta.local.as_ref().and_then(|l| l.local_definition_number),
            cast,
        ),
        "marsClass" => match meta.local.as_ref() {
            Some(l) => eval_mars_code_val(l.mars_class_code, l.mars_class.as_deref(), cast),
            None => EvalVal::undef(),
        },
        "marsType" => match meta.local.as_ref() {
            Some(l) => eval_mars_code_val(l.mars_type_code, l.mars_type.as_deref(), cast),
            None => EvalVal::undef(),
        },
        "marsStream" => match meta.local.as_ref() {
            Some(l) => eval_mars_code_val(l.mars_stream_code, l.mars_stream.as_deref(), cast),
            None => EvalVal::undef(),
        },
        "experimentVersionNumber" => cast_opt_str(
            meta.local
                .as_ref()
                .and_then(|l| l.experiment_version_number.as_deref()),
            cast,
        ),
        "latitudeOfFirstGridPointInDegrees" => cast_opt_f64(g.lat_first, cast),
        "latitudeOfLastGridPointInDegrees" => cast_opt_f64(g.lat_last, cast),
        "longitudeOfFirstGridPointInDegrees" => cast_opt_f64(g.lon_first, cast),
        "longitudeOfLastGridPointInDegrees" => cast_opt_f64(g.lon_last, cast),
        "iDirectionIncrementInDegrees" => cast_opt_f64(g.di, cast),
        "jDirectionIncrementInDegrees" => cast_opt_f64(g.dj, cast),
        "angleOfRotationInDegrees" => cast_opt_f64(g.angle_of_rotation, cast),
        "latitudeOfSouthernPoleInDegrees" => cast_opt_f64(g.lat_south_pole, cast),
        "longitudeOfSouthernPoleInDegrees" => cast_opt_f64(g.lon_south_pole, cast),
        "LaDInDegrees" => cast_opt_f64(g.lad, cast),
        "LoVInDegrees" => cast_opt_f64(g.lov, cast),
        "Latin1InDegrees" => cast_opt_f64(g.latin1, cast),
        "Latin2InDegrees" => cast_opt_f64(g.latin2, cast),
        "DxInMetres" => cast_opt_f64(g.dx_metres, cast),
        "DyInMetres" => cast_opt_f64(g.dy_metres, cast),
        "DiInMetres" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::TransverseMercator(tm)) => {
                    Some(tm.di_metres)
                }
                _ if matches!(g.grid_type.as_str(), "mercator" | "mercator_lam") => g.dx_metres,
                _ => None,
            },
            cast,
        ),
        "DjInMetres" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::TransverseMercator(tm)) => {
                    Some(tm.dj_metres)
                }
                _ if matches!(g.grid_type.as_str(), "mercator" | "mercator_lam") => g.dy_metres,
                _ => None,
            },
            cast,
        ),
        "orientationOfTheGridInDegrees" => cast_opt_f64(
            if matches!(
                g.grid_type.as_str(),
                "polar_stereographic" | "polar_stereographic_lam"
            ) {
                g.orientation_of_grid.or(g.lov)
            } else {
                g.orientation_of_grid
            },
            cast,
        ),
        "projectionCentreFlag" => cast_opt_int(g.projection_centre_flag.map(i64::from), cast),
        "centralWavelengthInMicrometres" => cast_opt_f64(
            meta.satellite
                .as_ref()
                .and_then(|s| s.central_wavelength_um),
            cast,
        ),
        "Xo" => cast_opt_int(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::SpaceView(sv)) => Some(i64::from(sv.xo)),
                _ => None,
            },
            cast,
        ),
        "Yo" => cast_opt_int(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::SpaceView(sv)) => Some(i64::from(sv.yo)),
                _ => None,
            },
            cast,
        ),
        "dx" => cast_opt_int(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::SpaceView(sv)) => Some(i64::from(sv.dx)),
                _ => None,
            },
            cast,
        ),
        "dy" => cast_opt_int(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::SpaceView(sv)) => Some(i64::from(sv.dy)),
                _ => None,
            },
            cast,
        ),
        "LaR" => cast_opt_int(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::TransverseMercator(tm)) => {
                    Some((tm.lat0 * 1_000_000.0).round() as i64)
                }
                _ => None,
            },
            cast,
        ),
        "LoR" => cast_opt_int(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::TransverseMercator(tm)) => {
                    Some((tm.lon0 * 1_000_000.0).round() as i64)
                }
                _ => None,
            },
            cast,
        ),
        "numberOfGridUsed" => cast_opt_int(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::Unstructured(u)) => {
                    Some(i64::from(u.number_of_grid_used))
                }
                _ => None,
            },
            cast,
        ),
        "numberOfGridInReference" => cast_opt_int(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::Unstructured(u)) => {
                    Some(i64::from(u.number_of_grid_in_reference))
                }
                _ => None,
            },
            cast,
        ),
        "uuidOfHGrid" => match g.projection.as_ref() {
            Some(crate::projections::ProjectionGrid::Unstructured(u)) => {
                cast_str_owned(u.uuid_hex(), cast)
            }
            _ => EvalVal::undef(),
        },
        "nlev" => {
            if cast == FilterKeyCast::Str {
                return None;
            }
            cast_opt_f64(meta.gen_vert_height_coords.map(|gv| gv.nlev), cast)
        }
        "numberOfVGridUsed" => {
            if cast == FilterKeyCast::Str {
                return None;
            }
            cast_opt_f64(
                meta.gen_vert_height_coords
                    .map(|gv| gv.number_of_vgrid_used),
                cast,
            )
        }
        "uuidOfVGrid" => match meta.gen_vert_height_coords.as_ref() {
            Some(gv) => cast_str_owned(gv.uuid_hex(), cast),
            None => EvalVal::undef(),
        },
        "stretchingFactor" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::StretchedRotated(sr))
                    if sr.kind.has_stretching() =>
                {
                    Some(sr.stretching_factor)
                }
                _ => match g.ext.as_deref() {
                    Some(crate::grids_ext::ExtendedGridInfo::StretchedRotatedSh(sh)) => {
                        sh.stretching_factor
                    }
                    _ => None,
                },
            },
            cast,
        ),
        "latitudeOfStretchingPoleInDegrees" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::StretchedRotated(sr))
                    if sr.kind.has_stretching() =>
                {
                    Some(sr.lat_stretching_pole)
                }
                _ => match g.ext.as_deref() {
                    Some(crate::grids_ext::ExtendedGridInfo::StretchedRotatedSh(sh)) => {
                        sh.lat_stretching_pole
                    }
                    _ => None,
                },
            },
            cast,
        ),
        "longitudeOfStretchingPoleInDegrees" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::StretchedRotated(sr))
                    if sr.kind.has_stretching() =>
                {
                    Some(sr.lon_stretching_pole)
                }
                _ => match g.ext.as_deref() {
                    Some(crate::grids_ext::ExtendedGridInfo::StretchedRotatedSh(sh)) => {
                        sh.lon_stretching_pole
                    }
                    _ => None,
                },
            },
            cast,
        ),
        "standardParallelInDegrees" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::Laea(l)) => Some(l.standard_parallel),
                _ => None,
            },
            cast,
        ),
        "centralLongitudeInDegrees" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::Laea(l)) => Some(l.central_longitude),
                _ => None,
            },
            cast,
        ),
        "LapInDegrees" | "latitudeOfSubSatellitePointInDegrees" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::SpaceView(sv)) => Some(sv.lap),
                _ => None,
            },
            cast,
        ),
        "LopInDegrees" | "longitudeOfSubSatellitePointInDegrees" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::SpaceView(sv)) => Some(sv.lop),
                _ => None,
            },
            cast,
        ),
        "XpInGridLengths" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::SpaceView(sv)) => Some(sv.xp),
                _ => None,
            },
            cast,
        ),
        "YpInGridLengths" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::SpaceView(sv)) => Some(sv.yp),
                _ => None,
            },
            cast,
        ),
        "NrInRadiusOfEarth" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::SpaceView(sv)) => Some(sv.nr),
                _ => None,
            },
            cast,
        ),
        "scaleFactorAtReferencePoint" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::TransverseMercator(tm)) => {
                    Some(tm.scale_factor)
                }
                _ => None,
            },
            cast,
        ),
        "XRInMetres" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::TransverseMercator(tm)) => {
                    Some(tm.false_easting)
                }
                _ => None,
            },
            cast,
        ),
        "YRInMetres" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::TransverseMercator(tm)) => {
                    Some(tm.false_northing)
                }
                _ => None,
            },
            cast,
        ),
        "latitudeOfReferencePointInDegrees" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::TransverseMercator(tm)) => Some(tm.lat0),
                _ => None,
            },
            cast,
        ),
        "longitudeOfReferencePointInDegrees" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::TransverseMercator(tm)) => Some(tm.lon0),
                _ => None,
            },
            cast,
        ),
        "X1InGridLengths" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::TransverseMercator(tm)) => Some(tm.x1),
                _ => None,
            },
            cast,
        ),
        "Y1InGridLengths" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::TransverseMercator(tm)) => Some(tm.y1),
                _ => None,
            },
            cast,
        ),
        "X2InGridLengths" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::TransverseMercator(tm)) => Some(tm.x2),
                _ => None,
            },
            cast,
        ),
        "Y2InGridLengths" => cast_opt_f64(
            match g.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::TransverseMercator(tm)) => Some(tm.y2),
                _ => None,
            },
            cast,
        ),
        "pl" => {
            if cast != FilterKeyCast::None {
                return None;
            }
            if g.pl.is_some() {
                EvalVal::NonScalar
            } else {
                EvalVal::undef()
            }
        }
        "pv" => {
            if cast != FilterKeyCast::None {
                return None;
            }
            if meta.pv_present() {
                EvalVal::NonScalar
            } else {
                EvalVal::undef()
            }
        }
        _ => return None,
    };
    Some(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::OutputSlice;
    use crate::decode::{
        decode_batch_f32_file, decode_batch_f64_file, decode_grib_ranges, DecodeOptions, RangeSpec,
    };

    struct VecShared(Vec<u8>);

    impl SharedBytes for VecShared {
        fn as_slice(&self) -> &[u8] {
            &self.0
        }
    }

    fn wrap_chunk(bytes: &[u8]) -> Arc<dyn SharedBytes> {
        Arc::new(VecShared(bytes.to_vec()))
    }

    fn make_grib1_msg(param: u8, level: u16, vals: [u8; 4], pv_ibm: Option<&[u32]>) -> Vec<u8> {
        let mut s1 = vec![0u8; 28];
        s1[0..3].copy_from_slice(&28u32.to_be_bytes()[1..4]);
        s1[3] = 128;
        s1[4] = 98;
        s1[5] = 1;
        s1[6] = 255;
        s1[7] = 0x80; // has sec2
        s1[8] = param;
        s1[9] = 100; // isobaricInhPa
        s1[10..12].copy_from_slice(&level.to_be_bytes());
        s1[12] = 24;
        s1[13] = 1;
        s1[14] = 1;
        s1[24] = 21;

        let pv_count = pv_ibm.map_or(0, |p| p.len());
        let sec2_len = 32 + 4 * pv_count;
        let mut s2 = vec![0u8; sec2_len];
        s2[0..3].copy_from_slice(&(sec2_len as u32).to_be_bytes()[1..4]);
        s2[3] = pv_count as u8;
        s2[4] = if pv_count > 0 { 33 } else { 255 };
        s2[5] = 0; // regular_ll
        s2[6..8].copy_from_slice(&2u16.to_be_bytes());
        s2[8..10].copy_from_slice(&2u16.to_be_bytes());
        s2[10..13].copy_from_slice(&[0x01, 0x5f, 0x90]); // 90.0
        s2[16] = 0x80;
        s2[17..20].copy_from_slice(&[0x81, 0x5f, 0x90]); // -90.0
        s2[20..23].copy_from_slice(&[0x05, 0x7e, 0x40]); // 359.0
        s2[23..25].copy_from_slice(&1000u16.to_be_bytes());
        s2[25..27].copy_from_slice(&1000u16.to_be_bytes());
        if let Some(pv) = pv_ibm {
            for (i, &w) in pv.iter().enumerate() {
                s2[32 + 4 * i..36 + 4 * i].copy_from_slice(&w.to_be_bytes());
            }
        }

        let sec4_len = 11 + 4;
        let mut s4 = vec![0u8; sec4_len];
        s4[0..3].copy_from_slice(&(sec4_len as u32).to_be_bytes()[1..4]);
        s4[10] = 8; // 8 bpv
        s4[11..15].copy_from_slice(&vals);

        let total_len = 8 + s1.len() + s2.len() + s4.len() + 4;
        let mut msg = Vec::with_capacity(total_len);
        msg.extend_from_slice(b"GRIB");
        msg.extend_from_slice(&(total_len as u32).to_be_bytes()[1..4]);
        msg.push(1);
        msg.extend_from_slice(&s1);
        msg.extend_from_slice(&s2);
        msg.extend_from_slice(&s4);
        msg.extend_from_slice(b"7777");
        msg
    }

    fn make_grib2_sec3_ll() -> Vec<u8> {
        let mut s3 = vec![0u8; 72];
        s3[0..4].copy_from_slice(&72u32.to_be_bytes());
        s3[4] = 3;
        s3[6..10].copy_from_slice(&4u32.to_be_bytes());
        s3[30..34].copy_from_slice(&2u32.to_be_bytes());
        s3[34..38].copy_from_slice(&2u32.to_be_bytes());
        s3[54] = 0x30;
        s3
    }

    fn make_grib2_sec4_to_7(level: u32, vals: [f64; 4], pv: Option<&[f32]>) -> Vec<u8> {
        let nv = pv.map_or(0, |p| p.len());
        let s4_len = 34 + 4 * nv;
        let mut s4 = vec![0u8; s4_len];
        s4[0..4].copy_from_slice(&(s4_len as u32).to_be_bytes());
        s4[4] = 4;
        s4[5..7].copy_from_slice(&(nv as u16).to_be_bytes());
        s4[11] = 1;
        s4[18] = 1;
        s4[22] = 100; // isobaricInPa
        s4[24..28].copy_from_slice(&level.to_be_bytes());
        s4[28] = 255;
        if let Some(p) = pv {
            for (i, &v) in p.iter().enumerate() {
                s4[34 + 4 * i..38 + 4 * i].copy_from_slice(&v.to_be_bytes());
            }
        }

        let mut s5 = vec![0u8; 12];
        s5[0..4].copy_from_slice(&12u32.to_be_bytes());
        s5[4] = 5;
        s5[5..9].copy_from_slice(&4u32.to_be_bytes());
        s5[9..11].copy_from_slice(&4u16.to_be_bytes()); // Template 5.4 IEEE
        s5[11] = 2; // 64-bit IEEE

        let s6 = [0, 0, 0, 6, 6, 255];

        let mut s7 = Vec::with_capacity(37);
        s7.extend_from_slice(&37u32.to_be_bytes());
        s7.push(7);
        for v in vals {
            s7.extend_from_slice(&v.to_be_bytes());
        }

        let mut out = Vec::with_capacity(s4.len() + s5.len() + s6.len() + s7.len());
        out.extend_from_slice(&s4);
        out.extend_from_slice(&s5);
        out.extend_from_slice(&s6);
        out.extend_from_slice(&s7);
        out
    }

    fn make_grib2_msg(fields: &[(u32, [f64; 4], Option<&[f32]>)]) -> Vec<u8> {
        let mut msg = Vec::new();
        msg.extend_from_slice(b"GRIB\0\0\0\x02");
        let len_pos = msg.len();
        msg.extend_from_slice(&0u64.to_be_bytes());

        let mut s1 = vec![0u8; 21];
        s1[0..4].copy_from_slice(&21u32.to_be_bytes());
        s1[4] = 1;
        s1[5..7].copy_from_slice(&98u16.to_be_bytes());
        s1[9] = 35;
        s1[12..14].copy_from_slice(&2024u16.to_be_bytes());
        s1[14] = 1;
        s1[15] = 1;
        msg.extend_from_slice(&s1);
        msg.extend_from_slice(&make_grib2_sec3_ll());

        for &(level, vals, pv) in fields {
            msg.extend_from_slice(&make_grib2_sec4_to_7(level, vals, pv));
        }

        msg.extend_from_slice(b"7777");
        let total = msg.len() as u64;
        msg[len_pos..len_pos + 8].copy_from_slice(&total.to_be_bytes());
        msg
    }

    fn assert_chunks_parity(
        concat: &[u8],
        chunks: Vec<Arc<dyn SharedBytes>>,
        skip_corrupted: bool,
    ) {
        let ref_gf = GribFile::from_bytes_with_options(concat.to_vec(), skip_corrupted);
        let chunk_gf = GribFile::from_chunks_with_options(chunks, skip_corrupted);

        assert_eq!(chunk_gf.skipped_offsets(), ref_gf.skipped_offsets());
        assert_eq!(chunk_gf.submessages().len(), ref_gf.submessages().len());

        let reg = Registry::global();
        let ref_meta = ref_gf.resolve_all_meta(reg, false, false);
        let chunk_meta = chunk_gf.resolve_all_meta(reg, false, false);
        assert_eq!(chunk_meta.len(), ref_meta.len());

        for i in 0..ref_meta.len() {
            assert_eq!(
                chunk_gf.logical_msg_offset(i),
                ref_gf.submessages()[i].msg_offset
            );
            assert_eq!(chunk_meta[i].msg_offset, ref_meta[i].msg_offset);
            assert_eq!(chunk_meta[i].msg_len, ref_meta[i].msg_len);
            assert_eq!(chunk_meta[i].sub_index, ref_meta[i].sub_index);
            assert_eq!(
                chunk_meta[i].resolved.short_name,
                ref_meta[i].resolved.short_name
            );
            assert_eq!(chunk_meta[i].resolved.level, ref_meta[i].resolved.level);
            assert_eq!(chunk_meta[i].md5_grid_section, ref_meta[i].md5_grid_section);
            assert_eq!(
                chunk_meta[i].grid.number_of_points,
                ref_meta[i].grid.number_of_points
            );

            // Verify lazy read_submessage_pv parity even when resolve_all_meta had read_pv=false
            assert_eq!(chunk_gf.read_submessage_pv(i), ref_gf.read_submessage_pv(i));

            // Verify GribJump partial decode parity
            let ranges = [RangeSpec { start: 1, len: 2 }];
            let mut ref_jump = vec![0.0_f64; 2];
            let mut chunk_jump = vec![0.0_f64; 2];
            let mut ref_os = OutputSlice::F64(&mut ref_jump);
            let mut chunk_os = OutputSlice::F64(&mut chunk_jump);
            decode_grib_ranges(
                ref_gf.as_bytes(),
                &ref_gf.submessages()[i],
                &ref_meta[i].grid,
                None,
                DecodeOptions::default(),
                &ranges,
                &mut ref_os,
            )
            .unwrap();
            decode_grib_ranges(
                chunk_gf.submessage_bytes(i),
                &chunk_gf.submessages()[i],
                &chunk_meta[i].grid,
                None,
                DecodeOptions::default(),
                &ranges,
                &mut chunk_os,
            )
            .unwrap();
            assert_eq!(chunk_jump, ref_jump);
        }

        // Verify full metadata with read_pv=true
        let ref_meta_pv = ref_gf.resolve_all_meta(reg, false, true);
        let chunk_meta_pv = chunk_gf.resolve_all_meta(reg, false, true);
        for i in 0..ref_meta_pv.len() {
            assert_eq!(chunk_meta_pv[i].pv, ref_meta_pv[i].pv);
        }

        // Verify decode_batch_f64_file & decode_batch_f32_file bit-exact parity
        if !ref_meta.is_empty() {
            let indices: Vec<usize> = (0..ref_meta.len()).collect();
            let ref_grids: Vec<&GridInfo> = ref_meta.iter().map(|m| &m.grid).collect();
            let chunk_grids: Vec<&GridInfo> = chunk_meta.iter().map(|m| &m.grid).collect();
            let stride = ref_grids[0].number_of_points;

            let mut ref_f64 = vec![0.0_f64; indices.len() * stride];
            let mut chunk_f64 = vec![0.0_f64; indices.len() * stride];
            decode_batch_f64_file(
                &ref_gf,
                &indices,
                &ref_grids,
                stride,
                DecodeOptions::default(),
                &mut ref_f64,
            )
            .unwrap();
            decode_batch_f64_file(
                &chunk_gf,
                &indices,
                &chunk_grids,
                stride,
                DecodeOptions::default(),
                &mut chunk_f64,
            )
            .unwrap();
            assert_eq!(chunk_f64, ref_f64);

            let mut ref_f32 = vec![0.0_f32; indices.len() * stride];
            let mut chunk_f32 = vec![0.0_f32; indices.len() * stride];
            decode_batch_f32_file(
                &ref_gf,
                &indices,
                &ref_grids,
                stride,
                DecodeOptions::default(),
                &mut ref_f32,
            )
            .unwrap();
            decode_batch_f32_file(
                &chunk_gf,
                &indices,
                &chunk_grids,
                stride,
                DecodeOptions::default(),
                &mut chunk_f32,
            )
            .unwrap();
            assert_eq!(chunk_f32, ref_f32);
        }
    }

    #[test]
    fn chunks_whole_and_multi_message_zero_copy() {
        let m1 = make_grib1_msg(130, 500, [1, 2, 3, 4], Some(&[0x4110_0000, 0x4120_0000]));
        let m2 = make_grib2_msg(&[
            (50_000, [10.0, 20.0, 30.0, 40.0], Some(&[1.5_f32, 2.5_f32])),
            (85_000, [5.0, 6.0, 7.0, 8.0], None),
        ]);
        let m3 = make_grib1_msg(130, 850, [9, 8, 7, 6], None);

        let mut concat = Vec::new();
        concat.extend_from_slice(&m1);
        concat.extend_from_slice(&m2);
        concat.extend_from_slice(&m3);

        // Whole-message chunk + multi-message chunk
        let mut c2 = Vec::new();
        c2.extend_from_slice(&m2);
        c2.extend_from_slice(&m3);
        let chunks = vec![wrap_chunk(&m1), wrap_chunk(&c2)];
        let chunk_gf = GribFile::from_chunks_with_options(chunks.clone(), false);
        assert_eq!(chunk_gf.submessages().len(), 4);
        assert_eq!(chunk_gf.submessage_chunks, vec![0, 1, 1, 1]);
        assert_chunks_parity(&concat, chunks, false);

        // Verify lazy PV values specifically
        assert_eq!(chunk_gf.read_submessage_pv(0), Some(vec![1.0, 2.0]));
        assert_eq!(chunk_gf.read_submessage_pv(1), Some(vec![1.5, 2.5]));
        assert_eq!(chunk_gf.read_submessage_pv(2), None);
        assert_eq!(chunk_gf.read_submessage_pv(3), None);
    }

    #[test]
    fn chunks_mid_magic_mid_header_three_chunks_empty_and_1byte_splits() {
        let m1 = make_grib1_msg(130, 500, [11, 12, 13, 14], Some(&[0x4110_0000]));
        let m2 = make_grib2_msg(&[
            (10_000, [1.25, -3.5, 4.5, 0.0], Some(&[0.5_f32, 1.5_f32])),
            (20_000, [2.25, 3.5, -4.5, 8.0], None),
        ]);
        let m3 = make_grib2_msg(&[(30_000, [9.0, 8.0, 7.0, 6.0], None)]);

        let mut concat = Vec::new();
        concat.extend_from_slice(&m1);
        concat.extend_from_slice(b"junk_pad");
        concat.extend_from_slice(&m2);
        concat.extend_from_slice(&m3);

        // Split right inside m2's "GRIB" magic ("G" | "RI" | "B" + header) and span across 3 chunks + empty chunks!
        let m2_start = m1.len() + 8;
        let split1 = m2_start + 1; // ends with 'G'
        let split2 = m2_start + 3; // ends with "RI"
        let split3 = m2_start + 12; // mid-8-byte GRIB2 length
        let split4 = m2_start + m2.len() + 10; // spans m2 end and into m3

        let chunks = vec![
            wrap_chunk(&[]),
            wrap_chunk(&concat[..split1]),
            wrap_chunk(&[]),
            wrap_chunk(&concat[split1..split2]),
            wrap_chunk(&concat[split2..split3]),
            wrap_chunk(&concat[split3..split4]),
            wrap_chunk(&[]),
            wrap_chunk(&concat[split4..]),
            wrap_chunk(&[]),
        ];
        assert_chunks_parity(&concat, chunks, false);

        // Arbitrary 2-chunk splits at multiple offsets
        for split in [1, 2, 3, 7, 16, m1.len() - 2, m2_start + 2, concat.len() - 1] {
            let chunks_2 = vec![wrap_chunk(&concat[..split]), wrap_chunk(&concat[split..])];
            assert_chunks_parity(&concat, chunks_2, false);
        }

        // Extreme 1-byte chunk splits across the entire stream
        let one_byte_chunks: Vec<Arc<dyn SharedBytes>> =
            concat.iter().map(|&b| wrap_chunk(&[b])).collect();
        assert_chunks_parity(&concat, one_byte_chunks, false);
    }

    #[test]
    fn chunks_skip_corrupted_and_as_bytes_behavior() {
        let m1 = make_grib1_msg(130, 500, [1, 2, 3, 4], None);
        let m2 = make_grib2_msg(&[(50_000, [1.0, 2.0, 3.0, 4.0], None)]);

        let mut concat = Vec::new();
        // Corrupted GRIB2 with wrong trailer, plus truncated GRIB2 header at end
        concat.extend_from_slice(b"GRIB\0\0\0\x02");
        concat.extend_from_slice(&32u64.to_be_bytes());
        concat.extend_from_slice(&[0u8; 16]); // no "7777"
        concat.extend_from_slice(&m1);
        concat.extend_from_slice(b"GRIB\0\0\0\x01");
        concat.extend_from_slice(&[0u8; 40]); // corrupted GRIB1
        concat.extend_from_slice(&m2);
        concat.extend_from_slice(b"GRIB\0\0\0\x02\0\0"); // truncated GRIB2 (<16 bytes)

        let split1 = 10; // mid-corrupted header
        let split2 = 32 + m1.len() / 2; // mid-m1
        let split3 = concat.len() - 5; // mid-truncated tail
        let chunks = vec![
            wrap_chunk(&concat[..split1]),
            wrap_chunk(&concat[split1..split2]),
            wrap_chunk(&concat[split2..split3]),
            wrap_chunk(&concat[split3..]),
        ];
        assert_chunks_parity(&concat, chunks, true);

        // Empty and single-chunk as_bytes() work; multi-chunk as_bytes() panics
        let empty_gf = GribFile::from_chunks_with_options(Vec::new(), false);
        assert_eq!(empty_gf.as_bytes(), &[]);

        let single_gf = GribFile::from_chunks_with_options(vec![wrap_chunk(&m1)], false);
        assert_eq!(single_gf.as_bytes(), m1.as_slice());

        let multi_gf =
            GribFile::from_chunks_with_options(vec![wrap_chunk(&m1), wrap_chunk(&m2)], false);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = multi_gf.as_bytes();
        }));
        assert!(panicked.is_err());
    }

    fn make_grib2_rich_msg(
        cat: u8,
        num: u8,
        level_pa: u32,
        ens_number: Option<u8>,
        date: (u16, u8, u8),
        hour: u8,
        step_hours: i32,
        mars: Option<(u16, u16, u16, &[u8; 4])>,
        corrupt_sec3: bool,
    ) -> Vec<u8> {
        let mut msg = Vec::new();
        msg.extend_from_slice(b"GRIB\0\0\0\x02");
        let len_pos = msg.len();
        msg.extend_from_slice(&0u64.to_be_bytes());

        let mut s1 = vec![0u8; 21];
        s1[0..4].copy_from_slice(&21u32.to_be_bytes());
        s1[4] = 1;
        s1[5..7].copy_from_slice(&98u16.to_be_bytes());
        s1[9] = 35;
        s1[12..14].copy_from_slice(&date.0.to_be_bytes());
        s1[14] = date.1;
        s1[15] = date.2;
        s1[16] = hour;
        msg.extend_from_slice(&s1);

        if let Some((mc, mt, ms, expver)) = mars {
            let mut s2 = vec![0u8; 17];
            s2[0..4].copy_from_slice(&17u32.to_be_bytes());
            s2[4] = 2;
            s2[5..7].copy_from_slice(&1u16.to_be_bytes()); // ldn=1
            s2[7..9].copy_from_slice(&mc.to_be_bytes());
            s2[9..11].copy_from_slice(&mt.to_be_bytes());
            s2[11..13].copy_from_slice(&ms.to_be_bytes());
            s2[13..17].copy_from_slice(expver);
            msg.extend_from_slice(&s2);
        }

        let mut s3 = make_grib2_sec3_ll();
        if corrupt_sec3 {
            // Put an invalid/exotic grid template number (65530) with short len that would yield unknown grid
            s3[12..14].copy_from_slice(&65530u16.to_be_bytes());
        }
        msg.extend_from_slice(&s3);

        let (pdt, s4_len) = if ens_number.is_some() {
            (1u16, 37usize)
        } else {
            (0u16, 34usize)
        };
        let mut s4 = vec![0u8; s4_len];
        s4[0..4].copy_from_slice(&(s4_len as u32).to_be_bytes());
        s4[4] = 4;
        s4[7..9].copy_from_slice(&pdt.to_be_bytes());
        s4[9] = cat;
        s4[10] = num;
        s4[11] = 1;
        s4[17] = 1; // hours
        s4[18..22].copy_from_slice(&step_hours.to_be_bytes());
        s4[22] = 100; // isobaricInPa -> hPa
        s4[24..28].copy_from_slice(&level_pa.to_be_bytes());
        s4[28] = 255;
        if let Some(n) = ens_number {
            s4[34] = 3;
            s4[35] = n;
            s4[36] = 50;
        }
        msg.extend_from_slice(&s4);

        let mut s5 = vec![0u8; 12];
        s5[0..4].copy_from_slice(&12u32.to_be_bytes());
        s5[4] = 5;
        s5[5..9].copy_from_slice(&4u32.to_be_bytes());
        s5[9..11].copy_from_slice(&4u16.to_be_bytes());
        s5[11] = 2;
        msg.extend_from_slice(&s5);

        msg.extend_from_slice(&[0, 0, 0, 6, 6, 255]);
        msg.extend_from_slice(&37u32.to_be_bytes());
        msg.push(7);
        for v in [1.0_f64, 2.0, 3.0, 4.0] {
            msg.extend_from_slice(&v.to_be_bytes());
        }
        msg.extend_from_slice(b"7777");
        let total = msg.len() as u64;
        msg[len_pos..len_pos + 8].copy_from_slice(&total.to_be_bytes());
        msg
    }

    fn assert_filtered_equals_full(
        gf: &GribFile,
        reg: &Registry,
        pred: &FilterPredicate,
        expected_pushdown: bool,
    ) {
        assert_eq!(
            pred.can_pushdown, expected_pushdown,
            "pushdown flag mismatch"
        );
        let full = gf.resolve_all_meta(reg, false, false);
        let expected: Vec<(usize, String, f64, Option<i64>, i64)> = full
            .iter()
            .enumerate()
            .filter(|(_, m)| pred.matches_meta(m))
            .map(|(i, m)| {
                (
                    i,
                    m.resolved.short_name.clone(),
                    m.resolved.level,
                    m.number,
                    m.resolved.data_date,
                )
            })
            .collect();

        let filtered = gf.resolve_metadata_filtered(reg, false, false, pred);
        let actual: Vec<(usize, String, f64, Option<i64>, i64)> = filtered
            .iter()
            .map(|f| {
                (
                    f.index,
                    f.meta.resolved.short_name.clone(),
                    f.meta.resolved.level,
                    f.meta.number,
                    f.meta.resolved.data_date,
                )
            })
            .collect();
        assert_eq!(actual, expected, "filtered parity mismatch");
    }

    #[test]
    fn predicate_pushdown_two_tier_exact_parity_and_overlay() {
        let reg = Registry::global();
        let m0 = make_grib1_msg(130, 500, [1, 2, 3, 4], None); // t @ 500 hPa, 20240101
        let m1 = make_grib2_rich_msg(
            0,
            0,
            50_000,
            Some(3),
            (2024, 1, 2),
            6,
            12,
            Some((23, 11, 1030, b"0005")),
            false,
        ); // t @ 500 hPa, number=3
        let m2 = make_grib2_rich_msg(
            2,
            2,
            85_000,
            Some(7),
            (2024, 1, 2),
            12,
            24,
            Some((23, 11, 1030, b"0007")),
            false,
        ); // u @ 850 hPa, number=7
        let m3 = make_grib2_rich_msg(0, 0, 85_000, None, (2024, 1, 3), 0, 6, None, true); // t @ 850 hPa, exotic sec3

        let mut stream = Vec::new();
        stream.extend_from_slice(&m0);
        stream.extend_from_slice(&m1);
        stream.extend_from_slice(&m2);
        stream.extend_from_slice(&m3);

        // Test via from_shared too
        let shared: Arc<dyn SharedBytes> = Arc::new(VecShared(stream.clone()));
        let gf = GribFile::from_shared(shared);
        assert_eq!(gf.submessages().len(), 4);

        // 1. Empty predicate -> all 4
        assert_filtered_equals_full(&gf, reg, &FilterPredicate::empty(), true);

        // 2. Tier-1 only filters
        let p_ed1 = FilterPredicate::new(vec![FilterClause::eq_int("edition", 1).unwrap()]);
        assert_filtered_equals_full(&gf, reg, &p_ed1, true);

        let p_lvl = FilterPredicate::new(vec![
            FilterClause::eq_int("edition", 2).unwrap(),
            FilterClause::eq_float("level", 500.0).unwrap(),
            FilterClause::eq_int("number", 3).unwrap(),
        ]);
        let res_lvl = gf.resolve_metadata_filtered(reg, false, false, &p_lvl);
        assert_eq!(res_lvl.len(), 1);
        assert_eq!(res_lvl[0].index, 1);
        assert_filtered_equals_full(&gf, reg, &p_lvl, true);

        // 3. Tier-1 raw parameter triplet + date + expver
        let p_raw = FilterPredicate::new(vec![
            FilterClause::eq_int("discipline", 0).unwrap(),
            FilterClause::eq_int("parameterCategory", 2).unwrap(),
            FilterClause::eq_int("parameterNumber", 2).unwrap(),
            FilterClause::eq_str("experimentVersionNumber", "0007").unwrap(),
        ]);
        assert_filtered_equals_full(&gf, reg, &p_raw, true);

        // 4. Tier-2 concept filters (shortName, typeOfLevel, marsClass, marsStream, multi-choice)
        let p_t2 = FilterPredicate::new(vec![
            FilterClause::new(
                "shortName",
                vec![
                    FilterScalarValue::Str("t".into()),
                    FilterScalarValue::Str("u".into()),
                ],
            )
            .unwrap(),
            FilterClause::eq_str("typeOfLevel", "isobaricInhPa").unwrap(),
            FilterClause::eq_str("marsClass", "ea").unwrap(),
        ]);
        assert_filtered_equals_full(&gf, reg, &p_t2, true);

        // 5. Tier-1 rejects exotic/unmatched Sec3 message cleanly
        let p_skip_m3 = FilterPredicate::new(vec![
            FilterClause::eq_int("dataDate", 20240102).unwrap(),
            FilterClause::eq_str("shortName", "t").unwrap(),
        ]);
        let res_skip = gf.resolve_metadata_filtered(reg, false, false, &p_skip_m3);
        assert_eq!(res_skip.len(), 1);
        assert_eq!(res_skip[0].index, 1);
        assert_filtered_equals_full(&gf, reg, &p_skip_m3, true);

        // 6. Non-whitelisted computed keys -> can_pushdown = false, 0 false negatives
        let p_computed = FilterPredicate::new(vec![
            FilterClause::eq_str("shortName", "u").unwrap(),
            FilterClause::eq_int("step", 24).unwrap(),
        ]);
        assert_filtered_equals_full(&gf, reg, &p_computed, false);

        let p_packing = FilterPredicate::new(vec![
            FilterClause::eq_str("packingType", "grid_ieee").unwrap(),
            FilterClause::eq_int("bitsPerValue", 0).unwrap(),
        ]);
        assert_filtered_equals_full(&gf, reg, &p_packing, false);

        // 7. Casts (:str, :int) and empty choice list -> 0 matches
        let p_cast = FilterPredicate::new(vec![
            FilterClause::eq_str("edition:str", "2").unwrap(),
            FilterClause::eq_int("level:int", 850).unwrap(),
        ]);
        assert_filtered_equals_full(&gf, reg, &p_cast, true);

        let p_empty_choice =
            FilterPredicate::new(vec![FilterClause::new("shortName", vec![]).unwrap()]);
        assert_filtered_equals_full(&gf, reg, &p_empty_choice, true);
        assert!(gf
            .resolve_metadata_filtered(reg, false, false, &p_empty_choice)
            .is_empty());

        // 8. Unknown key -> can_pushdown = false & has_unknown_keys = true -> no false negative
        let p_unknown = FilterPredicate::new(vec![
            FilterClause::eq_int("edition", 2).unwrap(),
            FilterClause::eq_str("customPythonOnlyKey", "abc").unwrap(),
        ]);
        assert!(!p_unknown.can_pushdown);
        assert!(p_unknown.has_unknown_keys);
        assert_eq!(
            gf.resolve_metadata_filtered(reg, false, false, &p_unknown)
                .len(),
            3
        );

        // 9. Hot-overlay definitions_path parity
        let overlay_dir =
            std::env::temp_dir().join(format!("gribx_pushdown_overlay_{}", std::process::id()));
        let g2_local = overlay_dir.join("grib2/localConcepts/ecmf");
        std::fs::create_dir_all(&g2_local).unwrap();
        std::fs::write(
            g2_local.join("shortName.def"),
            "'custom_t' = { discipline = 0; parameterCategory = 0; parameterNumber = 0; typeOfFirstFixedSurface = 100; typeOfSecondFixedSurface = 255; }\n",
        )
        .unwrap();
        let overlay_reg = reg.with_overlay_paths(&[overlay_dir.clone()]).unwrap();
        let p_ov = FilterPredicate::new(vec![
            FilterClause::eq_int("edition", 2).unwrap(),
            FilterClause::eq_str("shortName", "custom_t").unwrap(),
        ]);
        assert_filtered_equals_full(&gf, &overlay_reg, &p_ov, true);
        let ov_res = gf.resolve_metadata_filtered(&overlay_reg, false, false, &p_ov);
        assert_eq!(ov_res.len(), 1);
        assert_eq!(ov_res[0].index, 3);
        crate::test_support::remove_dir_recursive(&overlay_dir);

        // 10. Chunked GribFile filtered parity
        let split = m0.len() + 10;
        let chunk_gf = GribFile::from_chunks_with_options(
            vec![
                Arc::new(VecShared(stream[..split].to_vec())),
                Arc::new(VecShared(stream[split..].to_vec())),
            ],
            false,
        );
        assert_filtered_equals_full(&chunk_gf, reg, &p_t2, true);
        assert_filtered_equals_full(&chunk_gf, reg, &p_computed, false);
    }

    #[test]
    fn predicate_pushdown_parallel_500_submessages_and_lightweight_table() {
        let reg = Registry::global();
        let params: &[(u8, u8)] = &[(0, 0), (0, 1), (2, 2), (2, 3), (3, 5)];
        let levels: &[u32] = &[
            1000_00, 850_00, 700_00, 500_00, 300_00, 200_00, 100_00, 50_00, 20_00, 10_00,
        ];
        let mut blob = Vec::new();
        for step in [0, 6, 12, 18, 24, 30, 36, 42, 48, 54] {
            for &(cat, num) in params {
                for &lvl in levels {
                    blob.extend_from_slice(&make_grib2_rich_msg(
                        cat,
                        num,
                        lvl,
                        Some((step % 5) as u8),
                        (2024, 2, 1),
                        0,
                        step,
                        Some((23, 11, 1030, b"0001")),
                        false,
                    ));
                }
            }
        }

        let gf = GribFile::from_bytes(blob);
        assert_eq!(gf.submessages().len(), 500);
        // Verify lightweight SubmessageRef table size (< 0.5 MiB even for 2500 msgs)
        let ref_table_bytes = gf.submessages().len() * std::mem::size_of::<SubmessageRef>();
        assert!(
            ref_table_bytes < 128 * 1024,
            "500 SubmessageRefs took {ref_table_bytes} bytes"
        );

        // Sequential reuse of the same GribFile across multiple variable queries
        let p_t_500 = FilterPredicate::new(vec![
            FilterClause::eq_str("shortName", "t").unwrap(),
            FilterClause::eq_float("level", 500.0).unwrap(),
        ]);
        assert_filtered_equals_full(&gf, reg, &p_t_500, true);
        let res_t = gf.resolve_metadata_filtered(reg, false, false, &p_t_500);
        assert_eq!(res_t.len(), 10);

        let p_u_mixed = FilterPredicate::new(vec![
            FilterClause::eq_str("shortName", "u").unwrap(),
            FilterClause::eq_float("level", 850.0).unwrap(),
            FilterClause::eq_int("step", 24).unwrap(),
        ]);
        assert_filtered_equals_full(&gf, reg, &p_u_mixed, false);
        let res_u = gf.resolve_metadata_filtered(reg, false, false, &p_u_mixed);
        assert_eq!(res_u.len(), 1);
    }

    fn make_grib2_bitmap_msg(
        n_points: u32,
        sec5_n_coded: u32,
        sec6_opt: Option<Vec<u8>>,
    ) -> Vec<u8> {
        let mut sec1 = vec![0u8; 21];
        let s1_len = sec1.len() as u32;
        sec1[0..4].copy_from_slice(&s1_len.to_be_bytes());
        sec1[4] = 1;
        sec1[5..7].copy_from_slice(&98u16.to_be_bytes());
        sec1[12..14].copy_from_slice(&2024u16.to_be_bytes());
        sec1[14] = 1;
        sec1[15] = 15;

        let mut sec3 = vec![0u8; 72];
        let s3_len = sec3.len() as u32;
        sec3[0..4].copy_from_slice(&s3_len.to_be_bytes());
        sec3[4] = 3;
        sec3[6..10].copy_from_slice(&n_points.to_be_bytes());
        sec3[30..34].copy_from_slice(&n_points.to_be_bytes());
        sec3[34..38].copy_from_slice(&1u32.to_be_bytes());

        let mut sec4 = vec![0u8; 34];
        let s4_len = sec4.len() as u32;
        sec4[0..4].copy_from_slice(&s4_len.to_be_bytes());
        sec4[4] = 4;

        let mut sec5 = vec![0u8; 21];
        let s5_len = sec5.len() as u32;
        sec5[0..4].copy_from_slice(&s5_len.to_be_bytes());
        sec5[4] = 5;
        sec5[5..9].copy_from_slice(&sec5_n_coded.to_be_bytes());

        let sec6 = sec6_opt.unwrap_or_else(|| {
            let mut s = vec![0u8; 6];
            s[0..4].copy_from_slice(&6u32.to_be_bytes());
            s[4] = 6;
            s[5] = 255;
            s
        });

        let sec7 = vec![0, 0, 0, 5, 7];

        let total =
            16 + sec1.len() + sec3.len() + sec4.len() + sec5.len() + sec6.len() + sec7.len() + 4;
        let mut msg = Vec::with_capacity(total);
        msg.extend_from_slice(b"GRIB");
        msg.extend_from_slice(&[0, 0, 0, 2]);
        msg.extend_from_slice(&(total as u64).to_be_bytes());
        msg.extend_from_slice(&sec1);
        msg.extend_from_slice(&sec3);
        msg.extend_from_slice(&sec4);
        msg.extend_from_slice(&sec5);
        msg.extend_from_slice(&sec6);
        msg.extend_from_slice(&sec7);
        msg.extend_from_slice(b"7777");
        msg
    }

    #[test]
    fn issue29_bitmap_present_number_of_missing_and_tier2_parity() {
        let reg = Registry::global();

        // 1. GRIB2 without bitmap (indicator 255)
        let m_no_bmp = make_grib2_bitmap_msg(8, 8, None);

        // 2. GRIB2 with partial-NaN inline bitmap (3 missing out of 8, sec5 n_coded = 5)
        let mut s6_partial = vec![0u8; 7];
        s6_partial[0..4].copy_from_slice(&7u32.to_be_bytes());
        s6_partial[4] = 6;
        s6_partial[5] = 0;
        s6_partial[6] = 0b1111_1000;
        let m_partial = make_grib2_bitmap_msg(8, 5, Some(s6_partial));

        // 3. GRIB2 with all-NaN inline bitmap (8 missing out of 8, sec5 n_coded = 0)
        let mut s6_all_nan = vec![0u8; 7];
        s6_all_nan[0..4].copy_from_slice(&7u32.to_be_bytes());
        s6_all_nan[4] = 6;
        s6_all_nan[5] = 0;
        s6_all_nan[6] = 0b0000_0000;
        let m_all_nan = make_grib2_bitmap_msg(8, 0, Some(s6_all_nan));

        // 4. Multi-submessage GRIB2 reusing bitmap via indicator 254
        let mut s1 = vec![0u8; 21];
        s1[0..4].copy_from_slice(&21u32.to_be_bytes());
        s1[4] = 1;
        let mut s3 = vec![0u8; 72];
        s3[0..4].copy_from_slice(&72u32.to_be_bytes());
        s3[4] = 3;
        s3[6..10].copy_from_slice(&8u32.to_be_bytes());
        s3[30..34].copy_from_slice(&8u32.to_be_bytes());
        s3[34..38].copy_from_slice(&1u32.to_be_bytes());
        let mut s4_a = vec![0u8; 34];
        s4_a[0..4].copy_from_slice(&34u32.to_be_bytes());
        s4_a[4] = 4;
        let mut s5_a = vec![0u8; 21];
        s5_a[0..4].copy_from_slice(&21u32.to_be_bytes());
        s5_a[4] = 5;
        s5_a[5..9].copy_from_slice(&6u32.to_be_bytes());
        let s6_a = vec![0, 0, 0, 7, 6, 0, 0b1111_1100]; // 6 valid, 2 missing
        let s7_a = vec![0, 0, 0, 5, 7];

        let mut s4_b = vec![0u8; 34];
        s4_b[0..4].copy_from_slice(&34u32.to_be_bytes());
        s4_b[4] = 4;
        let mut s5_b = vec![0u8; 21];
        s5_b[0..4].copy_from_slice(&21u32.to_be_bytes());
        s5_b[4] = 5;
        s5_b[5..9].copy_from_slice(&6u32.to_be_bytes());
        let s6_b_reuse = vec![0, 0, 0, 6, 6, 254];
        let s7_b = vec![0, 0, 0, 5, 7];
        let tot_multi = 16
            + s1.len()
            + s3.len()
            + s4_a.len()
            + s5_a.len()
            + s6_a.len()
            + s7_a.len()
            + s4_b.len()
            + s5_b.len()
            + s6_b_reuse.len()
            + s7_b.len()
            + 4;
        let mut m_multi = Vec::with_capacity(tot_multi);
        m_multi.extend_from_slice(b"GRIB");
        m_multi.extend_from_slice(&[0, 0, 0, 2]);
        m_multi.extend_from_slice(&(tot_multi as u64).to_be_bytes());
        for sec in [
            &s1,
            &s3,
            &s4_a,
            &s5_a,
            &s6_a,
            &s7_a,
            &s4_b,
            &s5_b,
            &s6_b_reuse,
            &s7_b,
        ] {
            m_multi.extend_from_slice(sec);
        }
        m_multi.extend_from_slice(b"7777");

        let mut stream = Vec::new();
        stream.extend_from_slice(&m_no_bmp);
        stream.extend_from_slice(&m_partial);
        stream.extend_from_slice(&m_all_nan);
        stream.extend_from_slice(&m_multi);

        let gf = GribFile::from_bytes(stream);
        let metas = gf.resolve_all_meta(reg, false, false);
        assert_eq!(metas.len(), 5);

        assert!(!metas[0].bitmap_present);
        assert_eq!(metas[0].number_of_missing, 0);

        assert!(metas[1].bitmap_present);
        assert_eq!(metas[1].number_of_missing, 3);

        assert!(metas[2].bitmap_present);
        assert_eq!(metas[2].number_of_missing, 8);

        assert!(metas[3].bitmap_present);
        assert_eq!(metas[3].number_of_missing, 2);

        assert!(metas[4].bitmap_present);
        assert_eq!(metas[4].number_of_missing, 2);

        // Fallback check: sec5_n_coded > n_points forces BitmapRef::count_valid fallback
        assert_eq!(
            grib2_number_of_missing(&[0, 0, 0, 21, 5, 0, 0, 0, 99], Some(&s6_a), 8),
            2
        );

        // Tier-2 pushdown parity for bitmapPresent and numberOfMissing
        let p_bmp1 = FilterPredicate::new(vec![FilterClause::eq_int("bitmapPresent", 1).unwrap()]);
        assert_filtered_equals_full(&gf, reg, &p_bmp1, true);
        assert_eq!(
            gf.resolve_metadata_filtered(reg, false, false, &p_bmp1)
                .len(),
            4
        );

        let p_bmp0 = FilterPredicate::new(vec![FilterClause::eq_int("bitmapPresent", 0).unwrap()]);
        assert_filtered_equals_full(&gf, reg, &p_bmp0, true);
        assert_eq!(
            gf.resolve_metadata_filtered(reg, false, false, &p_bmp0)
                .len(),
            1
        );

        let p_miss2 = FilterPredicate::new(vec![
            FilterClause::eq_int("bitmapPresent", 1).unwrap(),
            FilterClause::eq_int("numberOfMissing", 2).unwrap(),
        ]);
        assert_filtered_equals_full(&gf, reg, &p_miss2, true);
        let res_miss2 = gf.resolve_metadata_filtered(reg, false, false, &p_miss2);
        assert_eq!(res_miss2.len(), 2);
        assert_eq!(res_miss2[0].index, 3);
        assert_eq!(res_miss2[1].index, 4);

        // GRIB1 inline bitmap end-to-end test (sec1[7] = 0xc0 => GDS + BMS present)
        let mut g1_s1 = vec![0u8; 28];
        g1_s1[0..3].copy_from_slice(&[0, 0, 28]);
        g1_s1[3] = 128;
        g1_s1[4] = 98;
        g1_s1[7] = 0xc0; // GDS (0x80) + BMS (0x40)
        g1_s1[8] = 130;
        g1_s1[9] = 100;
        g1_s1[12] = 24;
        g1_s1[13] = 1;
        g1_s1[14] = 15;
        g1_s1[24] = 21;
        let mut g1_s2 = vec![0u8; 32];
        g1_s2[0..3].copy_from_slice(&[0, 0, 32]);
        g1_s2[5] = 0;
        g1_s2[6..8].copy_from_slice(&2u16.to_be_bytes());
        g1_s2[8..10].copy_from_slice(&2u16.to_be_bytes());
        let g1_s3 = vec![0, 0, 7, 0, 0, 0, 0b1010_0000]; // 2 valid bits out of 4 -> 2 missing
        let g1_s4 = vec![0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 16, 0];
        let g1_tot = 8 + g1_s1.len() + g1_s2.len() + g1_s3.len() + g1_s4.len() + 4;
        let mut g1_msg = Vec::with_capacity(g1_tot);
        g1_msg.extend_from_slice(b"GRIB");
        g1_msg.extend_from_slice(&[(g1_tot >> 16) as u8, (g1_tot >> 8) as u8, g1_tot as u8, 1]);
        g1_msg.extend_from_slice(&g1_s1);
        g1_msg.extend_from_slice(&g1_s2);
        g1_msg.extend_from_slice(&g1_s3);
        g1_msg.extend_from_slice(&g1_s4);
        g1_msg.extend_from_slice(b"7777");

        // Second GRIB1 message without bitmap (sec1[7] = 0x80 => GDS only)
        let mut g1_nobmp_s1 = g1_s1.clone();
        g1_nobmp_s1[7] = 0x80;
        let g1_nobmp_tot = 8 + g1_nobmp_s1.len() + g1_s2.len() + g1_s4.len() + 4;
        let mut g1_nobmp = Vec::with_capacity(g1_nobmp_tot);
        g1_nobmp.extend_from_slice(b"GRIB");
        g1_nobmp.extend_from_slice(&[
            (g1_nobmp_tot >> 16) as u8,
            (g1_nobmp_tot >> 8) as u8,
            g1_nobmp_tot as u8,
            1,
        ]);
        g1_nobmp.extend_from_slice(&g1_nobmp_s1);
        g1_nobmp.extend_from_slice(&g1_s2);
        g1_nobmp.extend_from_slice(&g1_s4);
        g1_nobmp.extend_from_slice(b"7777");

        let mut g1_stream = Vec::new();
        g1_stream.extend_from_slice(&g1_msg);
        g1_stream.extend_from_slice(&g1_nobmp);
        let gf1 = GribFile::from_bytes(g1_stream);
        let m1 = gf1.resolve_all_meta(reg, false, false);
        assert_eq!(m1.len(), 2);
        assert!(m1[0].bitmap_present);
        assert_eq!(m1[0].number_of_missing, 2);
        assert!(!m1[1].bitmap_present);
        assert_eq!(m1[1].number_of_missing, 0);
        assert_filtered_equals_full(&gf1, reg, &p_bmp1, true);
        assert_filtered_equals_full(&gf1, reg, &p_bmp0, true);
        assert_filtered_equals_full(&gf1, reg, &p_miss2, true);
        assert_eq!(
            gf1.resolve_metadata_filtered(reg, false, false, &p_miss2)
                .len(),
            1
        );
    }

    #[test]
    fn issue37_derived_keys_and_complex_embedded_missing_metadata() {
        let reg = Registry::global();

        // 1. GRIB1 metadata check: table2Version, generatingProcessIdentifier, editionNumber, stepRange, PLPresent, PVPresent, numberOfCodedValues
        let g1_msg = make_grib1_msg(130, 850, [1, 2, 3, 4], Some(&[0x4110_0000, 0x4120_0000]));
        let gf1 = GribFile::from_bytes(g1_msg);
        let m1 = &gf1.resolve_all_meta(reg, false, true)[0];
        assert_eq!(m1.table2_version, Some(128));
        assert_eq!(m1.tables_version, None);
        assert_eq!(m1.local_tables_version, None);
        assert_eq!(m1.significance_of_reference_time, None);
        assert_eq!(m1.production_status, None);
        assert_eq!(m1.type_of_processed_data, None);
        assert_eq!(m1.type_of_generating_process, None);
        assert_eq!(m1.background_process, None);
        assert_eq!(m1.generating_process_identifier, Some(1));
        assert_eq!(m1.missing_value_management_used, None);
        assert_eq!(m1.primary_missing_value_substitute, None);
        assert_eq!(m1.secondary_missing_value_substitute, None);
        assert_eq!(m1.number_of_coded_values, 4);
        assert_eq!(
            eval_meta_key(m1, "editionNumber", FilterKeyCast::None),
            Some(EvalVal::Int(1))
        );
        assert_eq!(
            eval_meta_key(m1, "table2Version", FilterKeyCast::None),
            Some(EvalVal::Int(128))
        );
        assert_eq!(
            eval_meta_key(m1, "generatingProcessIdentifier", FilterKeyCast::None),
            Some(EvalVal::Int(1))
        );
        assert_eq!(
            eval_meta_key(m1, "PVPresent", FilterKeyCast::None),
            Some(EvalVal::Int(1))
        );
        assert_eq!(
            eval_meta_key(m1, "PLPresent", FilterKeyCast::None),
            Some(EvalVal::Int(0))
        );
        assert_eq!(
            eval_meta_key(m1, "stepRange", FilterKeyCast::None),
            Some(EvalVal::Str(Cow::Borrowed("0")))
        );

        // 2. format_step_range tests
        assert_eq!(
            format_step_range(&StepValue::Int(0), &StepValue::Int(0)),
            "0"
        );
        assert_eq!(
            format_step_range(&StepValue::Int(6), &StepValue::Int(6)),
            "6"
        );
        assert_eq!(
            format_step_range(&StepValue::Int(0), &StepValue::Int(6)),
            "0-6"
        );
        assert_eq!(
            format_step_range(&StepValue::Int(6), &StepValue::Int(12)),
            "6-12"
        );
        assert_eq!(
            format_step_range(
                &StepValue::Text("30m".to_string()),
                &StepValue::Text("30m".to_string())
            ),
            "30m"
        );
        assert_eq!(
            format_step_range(&StepValue::Unavailable, &StepValue::Unavailable),
            "unavailable"
        );

        // 3. GRIB2 DRT 5.2 with missingValueManagementUsed=2, float & int substitutes, and Section 1/4 keys
        // 4 points: 1 group of 4 values (width=4, maxn=15, maxn2=14), values=[1, 15, 14, 2] -> 2 missing
        let mut s1 = vec![0u8; 21];
        s1[0..4].copy_from_slice(&21u32.to_be_bytes());
        s1[4] = 1;
        s1[5..7].copy_from_slice(&98u16.to_be_bytes());
        s1[9] = 35; // tablesVersion
        s1[10] = 2; // localTablesVersion
        s1[11] = 1; // significanceOfReferenceTime
        s1[12..14].copy_from_slice(&2024u16.to_be_bytes());
        s1[14] = 1;
        s1[15] = 1;
        s1[19] = 4; // productionStatusOfProcessedData (tigge)
        s1[20] = 2; // typeOfProcessedData -> "af"

        let mut s3 = make_grib2_sec3_ll();
        s3[6..10].copy_from_slice(&4u32.to_be_bytes());

        // PDT 4.8 statistical interval (0..6h) so stepRange = "0-6"
        let mut s4 = vec![0u8; 58];
        s4[0..4].copy_from_slice(&58u32.to_be_bytes());
        s4[4] = 4;
        s4[7..9].copy_from_slice(&8u16.to_be_bytes());
        s4[11] = 2; // typeOfGeneratingProcess
        s4[12] = 7; // backgroundProcess
        s4[13] = 142; // generatingProcessIdentifier
        s4[17] = 1; // hour
        s4[18..22].copy_from_slice(&0u32.to_be_bytes()); // forecast_time = 0
        s4[22] = 100;
        s4[28] = 255;
        s4[41] = 1; // nr = 1
        s4[46] = 1; // statistical processing = accum
        s4[48] = 1; // hour
        s4[49..53].copy_from_slice(&6u32.to_be_bytes()); // length = 6h

        // Section 5 Template 5.2 with mgmt=2, float substitutes (-999.0, -888.0)
        let mut s5 = vec![0u8; 47];
        s5[0..4].copy_from_slice(&47u32.to_be_bytes());
        s5[4] = 5;
        s5[5..9].copy_from_slice(&4u32.to_be_bytes());
        s5[9..11].copy_from_slice(&2u16.to_be_bytes());
        s5[19] = 8; // bpv
        s5[20] = 0; // float original values
        s5[21] = 1;
        s5[22] = 2; // mgmt = 2
        s5[23..27].copy_from_slice(&(-999.0f32).to_bits().to_be_bytes());
        s5[27..31].copy_from_slice(&(-888.0f32).to_bits().to_be_bytes());
        s5[31..35].copy_from_slice(&1u32.to_be_bytes()); // ngroups = 1
        s5[35] = 4; // ref_group_widths = 4
        s5[42..46].copy_from_slice(&4u32.to_be_bytes()); // true_len_last = 4

        let s6 = vec![0, 0, 0, 6, 6, 255];
        // Sec 7: ref(1B=10) | width(0B) | len(0B) | vals([1, 15, 14, 2] as 4-bit nibbles = 0x1F, 0xE2)
        let s7 = vec![0, 0, 0, 8, 7, 10, 0x1F, 0xE2];

        let tot = 16 + s1.len() + s3.len() + s4.len() + s5.len() + s6.len() + s7.len() + 4;
        let mut g2_float = Vec::with_capacity(tot);
        g2_float.extend_from_slice(b"GRIB\0\0\0\x02");
        g2_float.extend_from_slice(&(tot as u64).to_be_bytes());
        g2_float.extend_from_slice(&s1);
        g2_float.extend_from_slice(&s3);
        g2_float.extend_from_slice(&s4);
        g2_float.extend_from_slice(&s5);
        g2_float.extend_from_slice(&s6);
        g2_float.extend_from_slice(&s7);
        g2_float.extend_from_slice(b"7777");

        // Second GRIB2 message with typeOfOriginalFieldValues=1 (GRIB2 sign-magnitude int -77, 1234) and mgmt=1
        let mut s5_int = s5.clone();
        s5_int[20] = 1; // integer original values
        s5_int[22] = 1; // mgmt = 1 (only 15 is missing -> 1 missing)
        s5_int[23..27].copy_from_slice(&(0x8000_0000u32 | 77u32).to_be_bytes());
        s5_int[27..31].copy_from_slice(&1234u32.to_be_bytes());
        let mut g2_int = Vec::with_capacity(tot);
        g2_int.extend_from_slice(b"GRIB\0\0\0\x02");
        g2_int.extend_from_slice(&(tot as u64).to_be_bytes());
        g2_int.extend_from_slice(&s1);
        g2_int.extend_from_slice(&s3);
        g2_int.extend_from_slice(&s4);
        g2_int.extend_from_slice(&s5_int);
        g2_int.extend_from_slice(&s6);
        g2_int.extend_from_slice(&s7);
        g2_int.extend_from_slice(b"7777");

        let mut stream = Vec::new();
        stream.extend_from_slice(&g2_float);
        stream.extend_from_slice(&g2_int);

        let gf2 = GribFile::from_bytes(stream);
        let m2 = gf2.resolve_all_meta(reg, false, false);
        assert_eq!(m2.len(), 2);

        // Verify O(1) extract_grib2_meta invariant: number_of_missing stays 0 during bulk indexing
        assert_eq!(m2[0].number_of_missing, 0);
        assert_eq!(m2[1].number_of_missing, 0);
        assert_eq!(m2[0].number_of_coded_values, 4);
        assert_eq!(m2[1].number_of_coded_values, 4);

        // Verify exact_number_of_missing lazily returns 2 (mgmt=2) and 1 (mgmt=1)
        assert_eq!(
            exact_number_of_missing(gf2.submessage_bytes(0), &gf2.submessages()[0], &m2[0]),
            2
        );
        assert_eq!(
            exact_number_of_missing(gf2.submessage_bytes(1), &gf2.submessages()[1], &m2[1]),
            1
        );

        assert_eq!(m2[0].tables_version, Some(35));
        assert_eq!(m2[0].table2_version, None);
        assert_eq!(m2[0].local_tables_version, Some(2));
        assert_eq!(m2[0].significance_of_reference_time, Some(1));
        assert_eq!(m2[0].production_status, Some(4));
        assert_eq!(m2[0].type_of_processed_data, Some(2));
        assert_eq!(m2[0].type_of_generating_process, Some(2));
        assert_eq!(m2[0].background_process, Some(7));
        assert_eq!(m2[0].generating_process_identifier, Some(142));
        assert_eq!(m2[0].missing_value_management_used, Some(2));
        assert_eq!(m2[0].primary_missing_value_substitute, Some(-999.0));
        assert_eq!(m2[0].secondary_missing_value_substitute, Some(-888.0));

        assert_eq!(m2[1].missing_value_management_used, Some(1));
        assert_eq!(m2[1].primary_missing_value_substitute, Some(-77.0));
        assert_eq!(m2[1].secondary_missing_value_substitute, None);

        // Verify eval_meta_key for all new keys
        assert_eq!(
            eval_meta_key(&m2[0], "editionNumber", FilterKeyCast::None),
            Some(EvalVal::Int(2))
        );
        assert_eq!(
            eval_meta_key(&m2[0], "stepRange", FilterKeyCast::None),
            Some(EvalVal::Str(Cow::Borrowed("0-6")))
        );
        assert_eq!(
            eval_meta_key(&m2[0], "typeOfProcessedData", FilterKeyCast::None),
            Some(EvalVal::Str(Cow::Borrowed("af")))
        );
        assert_eq!(
            eval_meta_key(&m2[0], "typeOfProcessedData", FilterKeyCast::Int),
            Some(EvalVal::Int(2))
        );
        assert_eq!(
            eval_meta_key(
                &m2[0],
                "productionStatusOfProcessedData",
                FilterKeyCast::None
            ),
            Some(EvalVal::Int(4))
        );
        assert_eq!(
            eval_meta_key(&m2[0], "significanceOfReferenceTime", FilterKeyCast::None),
            Some(EvalVal::Int(1))
        );
        assert_eq!(
            eval_meta_key(&m2[0], "typeOfGeneratingProcess", FilterKeyCast::None),
            Some(EvalVal::Int(2))
        );
        assert_eq!(
            eval_meta_key(&m2[0], "backgroundProcess", FilterKeyCast::None),
            Some(EvalVal::Int(7))
        );
        assert_eq!(
            eval_meta_key(&m2[0], "generatingProcessIdentifier", FilterKeyCast::None),
            Some(EvalVal::Int(142))
        );
        assert_eq!(
            eval_meta_key(&m2[0], "numberOfCodedValues", FilterKeyCast::None),
            Some(EvalVal::Int(4))
        );
        assert_eq!(
            eval_meta_key(&m2[0], "PLPresent", FilterKeyCast::None),
            Some(EvalVal::Int(0))
        );
        assert_eq!(
            eval_meta_key(&m2[0], "PVPresent", FilterKeyCast::None),
            Some(EvalVal::Int(0))
        );

        // Verify FilterPredicate Tier-1/Tier-2 pushdown on complex numberOfMissing & derived keys
        let p_miss2 =
            FilterPredicate::new(vec![FilterClause::eq_int("numberOfMissing", 2).unwrap()]);
        assert!(p_miss2.can_pushdown);
        assert!(!p_miss2.has_unknown_keys);
        let r_miss2 = gf2.resolve_metadata_filtered(reg, false, false, &p_miss2);
        assert_eq!(r_miss2.len(), 1);
        assert_eq!(r_miss2[0].index, 0);

        let p_af = FilterPredicate::new(vec![
            FilterClause::eq_str("typeOfProcessedData", "af").unwrap(),
            FilterClause::eq_int("editionNumber", 2).unwrap(),
            FilterClause::eq_int("productionStatusOfProcessedData", 4).unwrap(),
            FilterClause::eq_int("significanceOfReferenceTime", 1).unwrap(),
            FilterClause::eq_int("missingValueManagementUsed", 1).unwrap(),
            FilterClause::eq_int("numberOfCodedValues", 4).unwrap(),
            FilterClause::eq_int("PVPresent", 0).unwrap(),
        ]);
        assert!(p_af.can_pushdown);
        assert!(!p_af.has_unknown_keys);
        let r_af = gf2.resolve_metadata_filtered(reg, false, false, &p_af);
        assert_eq!(r_af.len(), 1);
        assert_eq!(r_af[0].index, 1);

        let p_post = FilterPredicate::new(vec![
            FilterClause::eq_str("stepRange", "0-6").unwrap(),
            FilterClause::eq_float("primaryMissingValueSubstitute", -999.0).unwrap(),
            FilterClause::eq_float("secondaryMissingValueSubstitute", -888.0).unwrap(),
            FilterClause::eq_int("generatingProcessIdentifier", 142).unwrap(),
            FilterClause::eq_int("backgroundProcess", 7).unwrap(),
            FilterClause::eq_int("typeOfGeneratingProcess", 2).unwrap(),
            FilterClause::eq_int("PLPresent", 0).unwrap(),
        ]);
        assert!(!p_post.has_unknown_keys);
        let r_post = gf2.resolve_metadata_filtered(reg, false, false, &p_post);
        assert_eq!(r_post.len(), 1);
        assert_eq!(r_post[0].index, 0);

        // Conservative matches_meta alignment: complex embedded missing must not false-negative
        assert!(p_miss2.matches_meta(&m2[0]));

        // 4. GRIB2 5.2 with BOTH Section 6 bitmap (2 masked) AND 2 embedded primary missing values (6 total pts)
        let mut s3_bmp = s3.clone();
        s3_bmp[6..10].copy_from_slice(&6u32.to_be_bytes());
        s3_bmp[30..34].copy_from_slice(&3u32.to_be_bytes());
        s3_bmp[34..38].copy_from_slice(&2u32.to_be_bytes());
        let mut s5_bmp = s5.clone();
        s5_bmp[5..9].copy_from_slice(&4u32.to_be_bytes()); // 4 coded values
        s5_bmp[22] = 1; // mgmt = 1 (primary only: 15 is missing)
                        // Bitmap: 101101_00 (0xB4) -> 4 valid, 2 masked by bitmap
        let s6_bmp = vec![0, 0, 0, 7, 6, 0, 0xB4];
        // Coded values in Sec 7: [1, 15, 15, 2] -> 2 embedded primary missing + 2 bitmap missing = 4 total
        let s7_bmp = vec![0, 0, 0, 8, 7, 10, 0x1F, 0xF2];
        let tot_bmp = 16
            + s1.len()
            + s3_bmp.len()
            + s4.len()
            + s5_bmp.len()
            + s6_bmp.len()
            + s7_bmp.len()
            + 4;
        let mut g2_bmp_emb = Vec::with_capacity(tot_bmp);
        g2_bmp_emb.extend_from_slice(b"GRIB\0\0\0\x02");
        g2_bmp_emb.extend_from_slice(&(tot_bmp as u64).to_be_bytes());
        g2_bmp_emb.extend_from_slice(&s1);
        g2_bmp_emb.extend_from_slice(&s3_bmp);
        g2_bmp_emb.extend_from_slice(&s4);
        g2_bmp_emb.extend_from_slice(&s5_bmp);
        g2_bmp_emb.extend_from_slice(&s6_bmp);
        g2_bmp_emb.extend_from_slice(&s7_bmp);
        g2_bmp_emb.extend_from_slice(b"7777");

        let gf_be = GribFile::from_bytes(g2_bmp_emb);
        let m_be = gf_be.resolve_all_meta(reg, false, false);
        assert_eq!(
            exact_number_of_missing(gf_be.submessage_bytes(0), &gf_be.submessages()[0], &m_be[0]),
            4
        );
        let p_miss4 =
            FilterPredicate::new(vec![FilterClause::eq_int("numberOfMissing", 4).unwrap()]);
        assert_eq!(
            gf_be
                .resolve_metadata_filtered(reg, false, false, &p_miss4)
                .len(),
            1
        );
        assert_eq!(
            gf_be
                .resolve_metadata_filtered(reg, false, false, &p_miss2)
                .len(),
            0
        );
        assert!(p_miss4.matches_meta(&m_be[0]));
    }

    #[test]
    fn coalesce_prefetch_ranges_handles_empty_and_degenerate_inputs() {
        assert_eq!(
            coalesce_prefetch_ranges(&[], 4096, 4096),
            Vec::<(usize, usize)>::new()
        );
        assert_eq!(
            coalesce_prefetch_ranges(&[(0, 100)], 0, 4096),
            Vec::<(usize, usize)>::new()
        );
        assert_eq!(
            coalesce_prefetch_ranges(&[(100, 100), (300, 200), (5000, 6000)], 4096, 4096),
            Vec::<(usize, usize)>::new()
        );
    }

    #[test]
    fn coalesce_prefetch_ranges_aligns_outward_and_clamps_to_max_len() {
        assert_eq!(
            coalesce_prefetch_ranges(&[(4100, 8000)], 100_000, 4096),
            vec![(4096, 8192)]
        );
        // Unaligned tail clamped to max_len
        assert_eq!(
            coalesce_prefetch_ranges(&[(8000, 9000)], 9000, 4096),
            vec![(4096, 9000)]
        );
        // Span starting inside page 0 and ending past max_len
        assert_eq!(
            coalesce_prefetch_ranges(&[(17, 25_000)], 10_000, 4096),
            vec![(0, 10_000)]
        );
        // 16 KiB / 64 KiB pages (Apple Silicon / ARM64)
        assert_eq!(
            coalesce_prefetch_ranges(&[(100, 20_000)], 100_000, 16_384),
            vec![(0, 32_768)]
        );
        assert_eq!(
            coalesce_prefetch_ranges(&[(65_537, 70_000)], 80_000, 65_536),
            vec![(65_536, 80_000)]
        );
        // Zero page_size is safely guarded
        assert_eq!(
            coalesce_prefetch_ranges(&[(10, 20)], 100, 0),
            vec![(10, 20)]
        );
    }

    #[test]
    fn coalesce_prefetch_ranges_respects_4096_gap_threshold_and_sorts() {
        // Adjacent aligned pages merge
        assert_eq!(
            coalesce_prefetch_ranges(&[(10, 200), (4096, 5000)], 100_000, 4096),
            vec![(0, 8192)]
        );
        // Exact 4096-byte gap after alignment: cur_end=4096, next_start=8192 <= 4096 + 4096 -> merge
        assert_eq!(
            coalesce_prefetch_ranges(&[(10, 200), (8192, 9000)], 100_000, 4096),
            vec![(0, 12_288)]
        );
        // Gap > 4096 bytes after alignment: cur_end=4096, next_start=12288 > 8192 -> keep separate
        assert_eq!(
            coalesce_prefetch_ranges(&[(10, 200), (12_288, 13_000)], 100_000, 4096),
            vec![(0, 4096), (12_288, 16_384)]
        );
        // Unsorted, overlapping, and interleaved multi-variable spans
        assert_eq!(
            coalesce_prefetch_ranges(
                &[
                    (40_000, 45_000),
                    (100, 300),
                    (500, 5000),
                    (200, 400),
                    (9000, 10_000),
                ],
                100_000,
                4096
            ),
            vec![(0, 12_288), (36_864, 45_056)]
        );
    }

    #[test]
    fn coalesce_prefetch_ranges_avoids_usize_overflow() {
        let max_len = usize::MAX;
        let start = usize::MAX - 100;
        let res = coalesce_prefetch_ranges(&[(start, usize::MAX)], max_len, 4096);
        assert_eq!(res, vec![((start / 4096) * 4096, usize::MAX)]);
    }

    #[test]
    fn prefetch_submessage_methods_handle_owned_mmap_and_oob_safely() {
        let small = make_grib1_msg(167, 500, [0x41, 0, 0, 0], None);
        assert!(small.len() < 16 * 1024);

        let gf_owned = GribFile::from_bytes(small.clone());
        gf_owned.prefetch_submessage_index(0);
        gf_owned.prefetch_submessage_index(999);
        gf_owned.prefetch_submessage_indices(&[0, 999]);
        gf_owned.prefetch_submessage_indices(&[]);

        // Also exercise mmap-backed GribFile with both tiny (<16 KiB) and >=16 KiB messages
        let large_pv = vec![0u32; 4500]; // 4500 * 4 = 18000 bytes > 16 KiB
        let large = make_grib1_msg(130, 850, [0x42, 0, 0, 0], Some(&large_pv));
        assert!(large.len() >= 16 * 1024);

        let mut blob = small;
        blob.extend_from_slice(&large);
        let tmp_path =
            std::env::temp_dir().join(format!("gribx_prefetch_test_{}.grib", std::process::id()));
        std::fs::write(&tmp_path, &blob).unwrap();
        let gf_mmap = GribFile::open(&tmp_path).unwrap();
        assert_eq!(gf_mmap.submessages().len(), 2);
        gf_mmap.prefetch_submessage_index(0); // < 16 KiB skip path
        gf_mmap.prefetch_submessage_index(1); // >= 16 KiB path
        gf_mmap.prefetch_submessage_index(42); // OOB path
        gf_mmap.prefetch_submessage_indices(&[0, 1, 42]);
        drop(gf_mmap);
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn grib1_gribex_underflow_does_not_panic() {
        for msg_start in [0usize, 4, 8] {
            for coded_sec4_len in [0u8, 1, 5, 119] {
                let mut buf = vec![0u8; msg_start + 8 + 28 + 4];
                if msg_start >= 4 {
                    buf[0..4].copy_from_slice(b"7777");
                }
                buf[msg_start..msg_start + 8].copy_from_slice(b"GRIB\x80\x00\x00\x01");
                buf[msg_start + 8..msg_start + 11].copy_from_slice(&[0, 0, 28]);
                let s4 = msg_start + 8 + 28;
                buf[s4..s4 + 3].copy_from_slice(&[0, 0, coded_sec4_len]);
                let (subs, _) = scan_bytes_with_mode(&buf, false);
                assert!(subs.is_empty());
                let (subs_skip, _) = scan_bytes_with_mode(&buf, true);
                assert!(subs_skip.is_empty());
            }
        }
    }

    #[test]
    fn probe_file_handles_multi_member_zip_and_tar() {
        let msg_a = make_grib1_msg(130, 500, [0x41, 0, 0, 0], None);
        let msg_b = make_grib1_msg(129, 850, [0x42, 0, 0, 0], None);
        let reg = Registry::global();
        let entries: [(&str, &[u8]); 2] = [("a.grib", &msg_a), ("b.grib", &msg_b)];

        // Minimal stored-ZIP builder (method 0)
        let mut zip_bytes = Vec::new();
        let mut cd = Vec::new();
        for (name, payload) in entries {
            let lfh_off = zip_bytes.len() as u32;
            let crc = crc32fast::hash(payload);
            let nb = name.as_bytes();
            let sz = (payload.len() as u32).to_le_bytes();
            let nl = (nb.len() as u16).to_le_bytes();
            let lfh: [&[u8]; 9] = [
                b"PK\x03\x04",
                &[20, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                &crc.to_le_bytes(),
                &sz,
                &sz,
                &nl,
                &[0, 0],
                nb,
                payload,
            ];
            for part in lfh {
                zip_bytes.extend_from_slice(part);
            }
            let cd_hdr: [&[u8]; 9] = [
                b"PK\x01\x02",
                &[20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                &crc.to_le_bytes(),
                &sz,
                &sz,
                &nl,
                &[0u8; 12],
                &lfh_off.to_le_bytes(),
                nb,
            ];
            for part in cd_hdr {
                cd.extend_from_slice(part);
            }
        }
        let cd_off = zip_bytes.len() as u32;
        let cd_len = cd.len() as u32;
        zip_bytes.extend_from_slice(&cd);
        let cnt = (entries.len() as u16).to_le_bytes();
        let eocd: [&[u8]; 7] = [
            b"PK\x05\x06",
            &[0u8; 4],
            &cnt,
            &cnt,
            &cd_len.to_le_bytes(),
            &cd_off.to_le_bytes(),
            &[0, 0],
        ];
        for part in eocd {
            zip_bytes.extend_from_slice(part);
        }

        // Minimal ustar TAR builder
        let mut tar_bytes = Vec::new();
        for (name, payload) in entries {
            let mut hdr = [0u8; 512];
            hdr[..name.len()].copy_from_slice(name.as_bytes());
            hdr[100..108].copy_from_slice(b"0000644\0");
            hdr[108..116].copy_from_slice(b"0000000\0");
            hdr[116..124].copy_from_slice(b"0000000\0");
            hdr[124..136].copy_from_slice(format!("{:011o}\0", payload.len()).as_bytes());
            hdr[136..148].copy_from_slice(b"00000000000\0");
            hdr[148..156].fill(b' ');
            hdr[156] = b'0';
            hdr[257..265].copy_from_slice(b"ustar\x0000");
            let sum: u64 = hdr.iter().map(|&b| u64::from(b)).sum();
            hdr[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
            tar_bytes.extend_from_slice(&hdr);
            tar_bytes.extend_from_slice(payload);
            let pad = (512 - (payload.len() % 512)) % 512;
            tar_bytes.resize(tar_bytes.len() + pad, 0);
        }
        tar_bytes.resize(tar_bytes.len() + 1024, 0);

        let dir = std::env::temp_dir().join(format!("gribx_probe_arch_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let zip_path = dir.join("multi.zip");
        let tar_path = dir.join("multi.tar");
        std::fs::write(&zip_path, &zip_bytes).unwrap();
        std::fs::write(&tar_path, &tar_bytes).unwrap();

        for path in [&zip_path, &tar_path] {
            let res = probe_file(path, reg, false).unwrap();
            assert_eq!(res.len(), 2);
            assert_eq!(res[0].short_name, "t");
            assert_eq!(res[1].short_name, "z");
        }
        crate::test_support::remove_dir_recursive(&dir);
    }

    #[test]
    fn all_known_post_and_tier1_keys_covered_by_eval_meta_key() {
        let reg = Registry::global();
        let g2 = make_grib2_msg(&[(500, [1.0, 2.0, 3.0, 4.0], None)]);
        let gf = GribFile::from_bytes(g2);
        let meta = &gf.resolve_all_meta(reg, false, false)[0];

        let post_keys = [
            "time",
            "step",
            "stepUnits",
            "valid_time",
            "endStep",
            "centreDescription",
            "editionNumber",
            "name",
            "units",
            "cfName",
            "cfVarName",
            "stepRange",
            "startStep",
            "validityDate",
            "validityTime",
            "tablesVersion",
            "table2Version",
            "gribTablesVersionNo",
            "localTablesVersion",
            "significanceOfReferenceTime",
            "productionStatusOfProcessedData",
            "typeOfProcessedData",
            "generatingProcessIdentifier",
            "backgroundProcess",
            "typeOfGeneratingProcess",
            "missingValueManagementUsed",
            "gridDefinitionDescription",
            "gridType",
            "packingType",
            "bitsPerValue",
            "dataRepresentationTemplateNumber",
            "numberOfPoints",
            "bitmapPresent",
            "numberOfMissing",
            "numberOfCodedValues",
            "PLPresent",
            "PVPresent",
            "projectionCentreFlag",
            "NV",
            "md5GridSection",
            "uvRelativeToGrid",
            "iScansNegatively",
            "jScansPositively",
            "jPointsAreConsecutive",
            "alternativeRowScanning",
            "Ni",
            "Nx",
            "Nj",
            "Ny",
            "N",
            "Nside",
            "orderingConvention",
            "gridPointPosition",
            "J",
            "pentagonalResolutionParameterJ",
            "K",
            "pentagonalResolutionParameterK",
            "M",
            "pentagonalResolutionParameterM",
            "Xo",
            "Yo",
            "dx",
            "dy",
            "LaR",
            "LoR",
            "numberOfGridUsed",
            "numberOfGridInReference",
            "uuidOfHGrid",
            "missingValue",
            "primaryMissingValueSubstitute",
            "secondaryMissingValueSubstitute",
            "latitudeOfFirstGridPointInDegrees",
            "latitudeOfLastGridPointInDegrees",
            "longitudeOfFirstGridPointInDegrees",
            "longitudeOfLastGridPointInDegrees",
            "iDirectionIncrementInDegrees",
            "jDirectionIncrementInDegrees",
            "angleOfRotationInDegrees",
            "latitudeOfSouthernPoleInDegrees",
            "longitudeOfSouthernPoleInDegrees",
            "LaDInDegrees",
            "LoVInDegrees",
            "Latin1InDegrees",
            "Latin2InDegrees",
            "DxInMetres",
            "DyInMetres",
            "DiInMetres",
            "DjInMetres",
            "stretchingFactor",
            "latitudeOfStretchingPoleInDegrees",
            "longitudeOfStretchingPoleInDegrees",
            "standardParallelInDegrees",
            "centralLongitudeInDegrees",
            "LapInDegrees",
            "LopInDegrees",
            "latitudeOfSubSatellitePointInDegrees",
            "longitudeOfSubSatellitePointInDegrees",
            "XpInGridLengths",
            "YpInGridLengths",
            "orientationOfTheGridInDegrees",
            "NrInRadiusOfEarth",
            "latitudeOfReferencePointInDegrees",
            "longitudeOfReferencePointInDegrees",
            "scaleFactorAtReferencePoint",
            "XRInMetres",
            "YRInMetres",
            "X1InGridLengths",
            "Y1InGridLengths",
            "X2InGridLengths",
            "Y2InGridLengths",
            "centralWavelengthInMicrometres",
            "pl",
            "pv",
        ];
        for k in post_keys {
            assert!(is_known_post_key(k, FilterKeyCast::None), "not post: {k}");
            assert!(
                eval_meta_key(meta, k, FilterKeyCast::None).is_some(),
                "eval_meta_key missing post key: {k}"
            );
        }

        let tier1_keys = [
            "edition",
            "editionNumber",
            "subCentre",
            "dataDate",
            "date",
            "dataTime",
            "number",
            "totalNumber",
            "discipline",
            "parameterCategory",
            "parameterNumber",
            "table2Version",
            "gribTablesVersionNo",
            "indicatorOfParameter",
            "tablesVersion",
            "localTablesVersion",
            "significanceOfReferenceTime",
            "productionStatusOfProcessedData",
            "productDefinitionTemplateNumber",
            "typeOfFirstFixedSurface",
            "typeOfSecondFixedSurface",
            "level",
            "levelist",
            "topLevel",
            "bottomLevel",
            "localDefinitionNumber",
            "experimentVersionNumber",
            "constituentType",
            "aerosolType",
            "directionNumber",
            "frequencyNumber",
            "numberOfDirections",
            "numberOfFrequencies",
            "satelliteSeries",
            "satelliteNumber",
            "instrumentType",
            "NB",
            "numberOfSpectralBands",
            "msgOffset",
            "msgLen",
            "subIndex",
        ];
        for k in tier1_keys {
            assert!(
                eval_meta_key(meta, k, FilterKeyCast::None).is_some(),
                "eval_meta_key missing tier1 key: {k}"
            );
        }

        // Filtering on mismatched / absent values for the 20 post keys + 9 tier1 keys returns 0
        let mismatch_filters = [
            FilterClause::eq_int("Xo", 12345).unwrap(),
            FilterClause::eq_int("Yo", 12345).unwrap(),
            FilterClause::eq_int("numberOfGridUsed", 99999).unwrap(),
            FilterClause::eq_int("numberOfGridInReference", 1).unwrap(),
            FilterClause::eq_str("uuidOfHGrid", "00000000-0000-0000-0000-000000000000").unwrap(),
            FilterClause::eq_float("stretchingFactor", 2.5).unwrap(),
            FilterClause::eq_float("latitudeOfStretchingPoleInDegrees", 45.0).unwrap(),
            FilterClause::eq_float("longitudeOfStretchingPoleInDegrees", 45.0).unwrap(),
            FilterClause::eq_float("standardParallelInDegrees", 45.0).unwrap(),
            FilterClause::eq_float("centralLongitudeInDegrees", 45.0).unwrap(),
            FilterClause::eq_float("LapInDegrees", 0.0).unwrap(),
            FilterClause::eq_float("LopInDegrees", 0.0).unwrap(),
            FilterClause::eq_float("XpInGridLengths", 100.0).unwrap(),
            FilterClause::eq_float("YpInGridLengths", 100.0).unwrap(),
            FilterClause::eq_float("NrInRadiusOfEarth", 6.6).unwrap(),
            FilterClause::eq_float("scaleFactorAtReferencePoint", 0.9996).unwrap(),
            FilterClause::eq_float("XRInMetres", 500_000.0).unwrap(),
            FilterClause::eq_float("YRInMetres", 0.0).unwrap(),
            FilterClause::eq_int("pl", 4).unwrap(),
            FilterClause::eq_int("pv", 4).unwrap(),
            FilterClause::eq_int("discipline", 99).unwrap(),
            FilterClause::eq_int("parameterCategory", 99).unwrap(),
            FilterClause::eq_int("parameterNumber", 99).unwrap(),
            FilterClause::eq_int("indicatorOfParameter", 130).unwrap(),
            FilterClause::eq_int("productDefinitionTemplateNumber", 99).unwrap(),
            FilterClause::eq_int("typeOfFirstFixedSurface", 1).unwrap(),
            FilterClause::eq_int("typeOfSecondFixedSurface", 1).unwrap(),
            FilterClause::eq_int("constituentType", 5).unwrap(),
            FilterClause::eq_int("aerosolType", 5).unwrap(),
        ];
        for c in mismatch_filters {
            let pred = FilterPredicate::new(vec![c.clone()]);
            assert!(!pred.matches_meta(meta), "matches_meta leaked on {:?}", c);
            assert!(
                gf.resolve_metadata_filtered(reg, false, false, &pred)
                    .is_empty(),
                "resolve_metadata_filtered leaked on {:?}",
                c
            );
        }
    }

    #[test]
    fn mixed_centre_grib1_grid_cache_and_step_post_edge_cases() {
        // 1. Mixed-centre GRIB1 with identical GDS (DRT 192: centre 98 vs 78)
        let mut g98 = make_grib1_msg(130, 500, [0x41, 0, 0, 0], None);
        let gds_off = 8 + 28;
        g98[gds_off + 5] = 192;
        let mut g78 = g98.clone();
        g78[8 + 4] = 78;
        let mut combined = g98;
        combined.extend_from_slice(&g78);
        let gf = GribFile::from_bytes(combined);
        let reg = Registry::global();
        let metas = gf.resolve_all_meta(reg, false, false);
        assert_ne!(metas[0].grid.grid_type, metas[1].grid.grid_type);

        // FilterMetaCache must also isolate by centre
        let mut fcache = FilterMetaCache::new();
        let m0 = fcache.extract_meta(gf.as_bytes(), &gf.submessages()[0], reg, false);
        let m1 = fcache.extract_meta(gf.as_bytes(), &gf.submessages()[1], reg, false);
        assert_ne!(m0.grid.grid_type, m1.grid.grid_type);

        // 2. from_grib_step_post negative ranges, WMO step unit codes 3..=7, and multi-char units
        assert_eq!(
            gribx_registry::time::step_unit_to_seconds(3),
            Some(2_592_000)
        );
        assert_eq!(
            from_grib_step_post(&StepValue::Text("-60m--30m".into()), 0),
            Some(-0.5)
        );
        assert_eq!(
            from_grib_step_post(&StepValue::Text("0--30m".into()), 0),
            Some(-0.5)
        );
        assert_eq!(
            from_grib_step_post(&StepValue::Text("2x3h".into()), 10),
            Some(6.0)
        );
        assert_eq!(
            from_grib_step_post(&StepValue::Text("24x15m".into()), 14),
            Some(6.0)
        );
        assert_eq!(
            from_grib_step_post(&StepValue::Text("12x30m".into()), 15),
            Some(6.0)
        );
        assert_eq!(
            from_grib_step_post(&StepValue::Text("1M".into()), 3),
            Some(720.0)
        );
        assert_eq!(from_grib_step_post(&StepValue::Int(1), 3), Some(720.0));
        assert_eq!(from_grib_step_post(&StepValue::Int(1), 4), Some(8_760.0));
        assert_eq!(from_grib_step_post(&StepValue::Int(1), 5), Some(87_600.0));
        assert_eq!(from_grib_step_post(&StepValue::Int(1), 6), Some(262_800.0));
        assert_eq!(from_grib_step_post(&StepValue::Int(1), 7), Some(876_000.0));
    }

    #[test]
    fn drt_200_bpv_and_drt_51_53_precision_metadata() {
        // DRT 5.200: sec5[11] is bitsPerValue (8), sec5[19] is high byte of levelValues[1] (>24)
        let mut s5_200 = vec![0u8; 21];
        s5_200[9..11].copy_from_slice(&200u16.to_be_bytes());
        s5_200[11] = 8;
        s5_200[19] = 28;
        let (pt, bpv, drt, prec) = parse_grib2_packing(&s5_200);
        assert_eq!(pt, "grid_run_length");
        assert_eq!(bpv, 8);
        assert_eq!(drt, Some(200));
        assert_eq!(prec, None);

        // DRT 5.51 and 5.53: sec5[34] is unpackedSubsetPrecision
        for (drt_num, expected_pt) in [(51u16, "spectral_complex"), (53u16, "bifourier_complex")] {
            let mut s5 = vec![0u8; 35];
            s5[9..11].copy_from_slice(&drt_num.to_be_bytes());
            s5[19] = 16;
            s5[34] = 2;
            let (pt2, bpv2, d2, prec2) = parse_grib2_packing(&s5);
            assert_eq!(pt2, expected_pt);
            assert_eq!(bpv2, 16);
            assert_eq!(d2, Some(drt_num));
            assert_eq!(prec2, Some(2));

            let mut meta = SubmessageMeta {
                resolved: resolve_grib2(Registry::global(), &Grib2Fields::default()),
                top_level: 0.0,
                bottom_level: 0.0,
                grid: GridInfo::default(),
                packing_type: pt2,
                bits_per_value: bpv2,
                drt_number: d2,
                ieee_precision: prec2,
                missing_value: 9999.0,
                bitmap_present: false,
                number_of_missing: 0,
                number_of_coded_values: 0,
                tables_version: None,
                table2_version: None,
                local_tables_version: None,
                significance_of_reference_time: None,
                production_status: None,
                type_of_processed_data: None,
                type_of_generating_process: None,
                background_process: None,
                generating_process_identifier: None,
                missing_value_management_used: None,
                primary_missing_value_substitute: None,
                secondary_missing_value_substitute: None,
                md5_grid_section: String::new(),
                number: None,
                total_number: None,
                direction_number: None,
                frequency_number: None,
                number_of_directions: None,
                number_of_frequencies: None,
                has_pv: false,
                pv: None,
                gen_vert_height_coords: None,
                satellite: None,
                local: None,
                specialized_pdt: None,
                pdt_supported: true,
                calendar_id_present: false,
                calendar_identification_template_number: None,
                type_of_calendar: None,
                paleontological_offset: None,
                msg_offset: 0,
                msg_len: 0,
                sub_index: 0,
            };
            assert!(meta.needs_float64());
            meta.ieee_precision = Some(1);
            assert!(!meta.needs_float64());
        }
    }

    #[test]
    fn test_grib1_rotated_pv_loc_255_and_mixed_edition_pv_cache_isolation() {
        // IBM float 1.0 == 0x41100000; IEEE f32 9.0 == 0x41100000.
        // Same raw 4 bytes must decode differently across GRIB1 vs GRIB2 without cache collision.
        let shared_raw_word: u32 = 0x4110_0000;
        let g1_pv_msg = make_grib1_msg(130, 500, [0, 1, 2, 3], Some(&[shared_raw_word]));

        // Construct a minimal GRIB2 message whose PV tail has the identical 4 bytes.
        let mut s1 = vec![0u8; 21];
        s1[0..4].copy_from_slice(&21u32.to_be_bytes());
        s1[4] = 1;
        s1[5..7].copy_from_slice(&98u16.to_be_bytes());
        s1[9] = 34;
        s1[12..14].copy_from_slice(&2024u16.to_be_bytes());
        s1[14] = 1;
        s1[15] = 1;
        let mut s3 = vec![0u8; 72];
        s3[0..4].copy_from_slice(&72u32.to_be_bytes());
        s3[4] = 3;
        s3[6..10].copy_from_slice(&4u32.to_be_bytes());
        s3[30..34].copy_from_slice(&2u32.to_be_bytes());
        s3[34..38].copy_from_slice(&2u32.to_be_bytes());
        let mut s4 = vec![0u8; 34 + 4];
        let s4_len = s4.len() as u32;
        s4[0..4].copy_from_slice(&s4_len.to_be_bytes());
        s4[4] = 4;
        s4[5..7].copy_from_slice(&1u16.to_be_bytes()); // nv = 1
        s4[22] = 109;
        s4[34..38].copy_from_slice(&shared_raw_word.to_be_bytes());
        let mut s5 = vec![0u8; 21];
        s5[0..4].copy_from_slice(&21u32.to_be_bytes());
        s5[4] = 5;
        s5[5..9].copy_from_slice(&4u32.to_be_bytes());
        let mut s6 = vec![0u8; 6];
        s6[0..4].copy_from_slice(&6u32.to_be_bytes());
        s6[4] = 6;
        s6[5] = 255;
        let mut s7 = vec![0u8; 9];
        s7[0..4].copy_from_slice(&9u32.to_be_bytes());
        s7[4] = 7;

        let mut g2_pv_msg = Vec::new();
        g2_pv_msg.extend_from_slice(b"GRIB\x00\x00\x00\x02");
        let total_g2_len =
            (16 + s1.len() + s3.len() + s4.len() + s5.len() + s6.len() + s7.len() + 4) as u64;
        g2_pv_msg.extend_from_slice(&total_g2_len.to_be_bytes());
        g2_pv_msg.extend_from_slice(&s1);
        g2_pv_msg.extend_from_slice(&s3);
        g2_pv_msg.extend_from_slice(&s4);
        g2_pv_msg.extend_from_slice(&s5);
        g2_pv_msg.extend_from_slice(&s6);
        g2_pv_msg.extend_from_slice(&s7);
        g2_pv_msg.extend_from_slice(b"7777");

        let mut combined = g1_pv_msg.clone();
        combined.extend_from_slice(&g2_pv_msg);
        let gf_mixed = GribFile::from_bytes(combined);
        let metas_mixed = gf_mixed.resolve_all_meta(Registry::global(), false, true);
        assert_eq!(metas_mixed.len(), 2);
        assert_eq!(metas_mixed[0].pv.as_deref(), Some(&[1.0_f64][..]));
        assert_eq!(metas_mixed[1].pv.as_deref(), Some(&[9.0_f64][..]));

        // Rotated / stretched / Mercator / Lambert / space-view GRIB1 grids with pv_loc == 255.
        for (drt, centre, gds_len) in [
            (1u8, 98u8, 42usize),
            (3, 98, 42),
            (10, 98, 42),
            (13, 98, 42),
            (30, 98, 52),
            (60, 98, 42),
            (80, 98, 52),
            (90, 98, 38),
            (90, 78, 44),
        ] {
            let mut rot_msg = Vec::new();
            let mut gs1 = vec![0u8; 28];
            gs1[0..3].copy_from_slice(&28u32.to_be_bytes()[1..4]);
            gs1[3] = 128;
            gs1[4] = centre;
            gs1[5] = 1;
            gs1[6] = 255;
            gs1[7] = 0x80;
            gs1[8] = 130;
            gs1[9] = 109;
            gs1[10..12].copy_from_slice(&1u16.to_be_bytes());
            gs1[12] = 24;
            gs1[13] = 1;
            gs1[14] = 1;
            gs1[24] = 21;

            let sec2_len = gds_len + 8;
            let mut gs2 = vec![0u8; sec2_len];
            gs2[0..3].copy_from_slice(&(sec2_len as u32).to_be_bytes()[1..4]);
            gs2[3] = 2; // nv = 2
            gs2[4] = 255; // pv_loc == 255
            gs2[5] = drt;
            if matches!(drt, 60 | 80) {
                gs2[6..8].copy_from_slice(&1u16.to_be_bytes());
                gs2[8..10].copy_from_slice(&1u16.to_be_bytes());
                gs2[10..12].copy_from_slice(&1u16.to_be_bytes());
            } else {
                gs2[6..8].copy_from_slice(&2u16.to_be_bytes());
                gs2[8..10].copy_from_slice(&2u16.to_be_bytes());
            }
            // Write distinct nonzero words into earlier header bytes so off-by-N bugs are caught
            gs2[32..36].copy_from_slice(&0x4210_0000u32.to_be_bytes());
            if gds_len >= 42 {
                gs2[38..42].copy_from_slice(&0x4220_0000u32.to_be_bytes());
            }
            gs2[gds_len..gds_len + 4].copy_from_slice(&0x4110_0000u32.to_be_bytes()); // IBM 1.0
            gs2[gds_len + 4..gds_len + 8].copy_from_slice(&0x4120_0000u32.to_be_bytes()); // IBM 2.0

            let mut gs4 = vec![0u8; 16];
            gs4[0..3].copy_from_slice(&16u32.to_be_bytes()[1..4]);
            gs4[10] = 8;

            let tot = 8 + gs1.len() + gs2.len() + gs4.len() + 4;
            rot_msg.extend_from_slice(b"GRIB");
            rot_msg.extend_from_slice(&(tot as u32).to_be_bytes()[1..4]);
            rot_msg.push(1);
            rot_msg.extend_from_slice(&gs1);
            rot_msg.extend_from_slice(&gs2);
            rot_msg.extend_from_slice(&gs4);
            rot_msg.extend_from_slice(b"7777");

            let gf_rot = GribFile::from_bytes(rot_msg);
            let sub = &gf_rot.submessages()[0];
            assert_eq!(
                raw_pv_slice(gf_rot.submessage_bytes(0), sub),
                Some(&gs2[gds_len..gds_len + 8]),
                "drt={drt} centre={centre} raw_pv_slice mismatch"
            );
            assert_eq!(
                gf_rot.read_submessage_pv(0).as_deref(),
                Some(&[1.0_f64, 2.0_f64][..]),
                "drt={drt} centre={centre} read_submessage_pv mismatch"
            );
            assert_eq!(
                crate::grid::read_grib1_pv(&gs2).as_slice(),
                &[1.0_f64, 2.0_f64][..],
                "drt={drt} centre={centre} standalone read_grib1_pv mismatch"
            );
            let metas_rot = gf_rot.resolve_all_meta(Registry::global(), false, true);
            assert_eq!(
                metas_rot[0].pv.as_deref(),
                Some(&[1.0_f64, 2.0_f64][..]),
                "drt={drt} centre={centre} pv mismatch"
            );
        }
    }

    #[test]
    fn generalized_vertical_height_metadata_pv_cache_and_filter_contracts() {
        use crate::encode::{encode_grib2_message, Grib2EncodeSpec, GridSpec, PackingSpec};
        use crate::grid::GenVertHeightCoords;

        let uuid: [u8; 16] = [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
            0x0f, 0x10,
        ];
        let vals = [250.0_f64, 255.0, 260.0, 265.0];
        let grid = GridSpec::RegularLl {
            ni: 2,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: Some(10.0),
            dj: Some(10.0),
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };

        let gv_spec = Grib2EncodeSpec {
            grid: grid.clone(),
            type_of_first_fixed_surface: 150,
            scale_factor_of_first_fixed_surface: Some(0),
            scaled_value_of_first_fixed_surface: Some(12),
            gen_vert_height_coords: Some(GenVertHeightCoords {
                nlev: 90.0,
                number_of_vgrid_used: 3.0,
                uuid_of_vgrid: uuid,
            }),
            ..Default::default()
        };
        let hyb_spec = Grib2EncodeSpec {
            grid,
            type_of_first_fixed_surface: 105,
            scale_factor_of_first_fixed_surface: Some(0),
            scaled_value_of_first_fixed_surface: Some(1),
            pv: vec![0.0, 5000.0, 10000.0, 0.0, 0.25, 1.0],
            ..Default::default()
        };

        let packing = PackingSpec::Simple {
            bits_per_value: 16,
            decimal_scale_factor: 0,
        };
        let mut combined = encode_grib2_message(&vals[..], &gv_spec, packing).unwrap();
        combined.extend_from_slice(&encode_grib2_message(&vals[..], &hyb_spec, packing).unwrap());

        let gf = GribFile::from_bytes(combined);
        let sub0 = &gf.submessages()[0];
        assert!(raw_pv_slice(gf.submessage_bytes(0), sub0).is_none());
        assert!(gf.read_submessage_pv(0).is_none());
        assert_eq!(
            gf.read_submessage_pv(1).as_deref(),
            Some(&[0.0, 5000.0, 10000.0, 0.0, 0.25, 1.0][..])
        );

        for read_pv in [false, true] {
            let metas = gf.resolve_all_meta(Registry::global(), false, read_pv);
            assert_eq!(metas.len(), 2);
            let m0 = &metas[0];
            assert_eq!(m0.resolved.type_of_level, "generalVertical");
            assert_eq!(m0.grid.nv, 6);
            assert!(!m0.pv_present());
            assert!(m0.pv.is_none());
            assert_eq!(
                eval_meta_key(m0, "PVPresent", FilterKeyCast::None),
                Some(EvalVal::Int(0))
            );
            assert_eq!(
                eval_meta_key(m0, "pv", FilterKeyCast::None),
                Some(EvalVal::undef())
            );
            assert_eq!(
                eval_meta_key(m0, "nlev", FilterKeyCast::None),
                Some(EvalVal::Float(90.0))
            );
            assert_eq!(
                eval_meta_key(m0, "numberOfVGridUsed", FilterKeyCast::None),
                Some(EvalVal::Float(3.0))
            );
            assert_eq!(
                eval_meta_key(m0, "uuidOfVGrid", FilterKeyCast::None),
                Some(EvalVal::Str(Cow::Borrowed(
                    "0102030405060708090a0b0c0d0e0f10"
                )))
            );

            let m1 = &metas[1];
            assert!(m1.pv_present());
            assert_eq!(
                eval_meta_key(m1, "PVPresent", FilterKeyCast::None),
                Some(EvalVal::Int(1))
            );
            assert!(m1.gen_vert_height_coords.is_none());
        }

        // Pushdown PVPresent filter must match Level 150 on PVPresent=0 and hybrid on PVPresent=1
        let pred0 = FilterPredicate::new(vec![FilterClause::eq_int("PVPresent", 0).unwrap()]);
        let res0 = gf.resolve_metadata_filtered(Registry::global(), false, true, &pred0);
        assert_eq!(res0.len(), 1);
        assert_eq!(res0[0].index, 0);

        let pred1 = FilterPredicate::new(vec![FilterClause::eq_int("PVPresent", 1).unwrap()]);
        let res1 = gf.resolve_metadata_filtered(Registry::global(), false, true, &pred1);
        assert_eq!(res1.len(), 1);
        assert_eq!(res1[0].index, 1);

        // Post-filter uuidOfVGrid accepts both 32-char hex and 36-char hyphenated UUIDs
        for uuid_q in [
            "0102030405060708090a0b0c0d0e0f10",
            "01020304-0506-0708-090a-0b0c0d0e0f10",
        ] {
            let pred_u =
                FilterPredicate::new(vec![FilterClause::eq_str("uuidOfVGrid", uuid_q).unwrap()]);
            let res_u = gf.resolve_metadata_filtered(Registry::global(), false, false, &pred_u);
            assert_eq!(res_u.len(), 1);
            assert_eq!(res_u[0].index, 0);
        }
    }

    #[test]
    fn unstructured_grid_24bit_number_of_grid_used_metadata_and_filter() {
        for grid_used in [26_u32, 70_000, 16_777_215] {
            let mut sec1 = vec![0u8; 21];
            sec1[0..4].copy_from_slice(&21u32.to_be_bytes());
            sec1[4] = 1;
            sec1[5..7].copy_from_slice(&98u16.to_be_bytes());
            sec1[12..14].copy_from_slice(&2024u16.to_be_bytes());
            sec1[14] = 1;
            sec1[15] = 15;

            let mut sec3 = vec![0u8; 35];
            sec3[0..4].copy_from_slice(&35u32.to_be_bytes());
            sec3[4] = 3;
            sec3[6..10].copy_from_slice(&4u32.to_be_bytes());
            sec3[12..14].copy_from_slice(&101u16.to_be_bytes());
            sec3[14] = 6;
            sec3[15..18].copy_from_slice(&grid_used.to_be_bytes()[1..4]);
            sec3[18] = 1;

            let mut sec4 = vec![0u8; 34];
            sec4[0..4].copy_from_slice(&34u32.to_be_bytes());
            sec4[4] = 4;

            let mut sec5 = vec![0u8; 21];
            sec5[0..4].copy_from_slice(&21u32.to_be_bytes());
            sec5[4] = 5;
            sec5[5..9].copy_from_slice(&4u32.to_be_bytes());

            let sec6 = vec![0, 0, 0, 6, 6, 255];
            let sec7 = vec![0, 0, 0, 5, 7];

            let total = 16
                + sec1.len()
                + sec3.len()
                + sec4.len()
                + sec5.len()
                + sec6.len()
                + sec7.len()
                + 4;
            let mut msg = Vec::with_capacity(total);
            msg.extend_from_slice(b"GRIB");
            msg.extend_from_slice(&[0, 0, 0, 2]);
            msg.extend_from_slice(&(total as u64).to_be_bytes());
            msg.extend_from_slice(&sec1);
            msg.extend_from_slice(&sec3);
            msg.extend_from_slice(&sec4);
            msg.extend_from_slice(&sec5);
            msg.extend_from_slice(&sec6);
            msg.extend_from_slice(&sec7);
            msg.extend_from_slice(b"7777");

            let gf = GribFile::from_bytes(msg);
            let metas = gf.resolve_all_meta(Registry::global(), false, true);
            assert_eq!(metas.len(), 1);
            let meta = &metas[0];

            assert_eq!(
                eval_meta_key(meta, "numberOfGridUsed", FilterKeyCast::None),
                Some(EvalVal::Int(i64::from(grid_used)))
            );

            let mut fields = Grib2Fields::default();
            extract_grib2_sec3_concept_fields(&sec3, &mut fields);
            assert!(fields
                .extra_ints
                .contains(&("numberOfGridUsed".into(), i64::from(grid_used))));

            let pred_hit = FilterPredicate::new(vec![FilterClause::eq_int(
                "numberOfGridUsed",
                i64::from(grid_used),
            )
            .unwrap()]);
            assert!(pred_hit.matches_meta(meta));

            if grid_used >= 65_536 {
                let truncated = i64::from(grid_used & 0xFFFF);
                let pred_trunc =
                    FilterPredicate::new(vec![
                        FilterClause::eq_int("numberOfGridUsed", truncated).unwrap()
                    ]);
                assert!(!pred_trunc.matches_meta(meta));
            }
        }
    }

    #[test]
    fn section1_calendar_templates_and_unstructured_grid_name_keys() {
        let base = make_grib2_msg(&[(500, [1.0, 2.0, 3.0, 4.0], None)]);
        // Rebuild message with extended Section 1 (calendar template 2: 1B typeOfCalendar + 2B signed offset = 26B)
        let gf0 = GribFile::from_bytes(base.clone());
        let sub0 = &gf0.submessages()[0];
        let mut s1 = sub0.sections[1].unwrap().slice(&base).to_vec();
        s1.extend_from_slice(&2u16.to_be_bytes());
        s1.push(3); // typeOfCalendar = 3
        s1.extend_from_slice(&(0x8000u16 | 125u16).to_be_bytes()); // paleontologicalOffset = -125 (sign-magnitude)
        let s1_len = s1.len() as u32;
        s1[0..4].copy_from_slice(&s1_len.to_be_bytes());

        let s3 = sub0.sections[3].unwrap().slice(&base);
        let s4 = sub0.sections[4].unwrap().slice(&base);
        let s5 = sub0.sections[5].unwrap().slice(&base);
        let s6 = sub0.sections[6].unwrap().slice(&base);
        let s7 = sub0.sections[7].unwrap().slice(&base);
        let total = 16 + s1.len() + s3.len() + s4.len() + s5.len() + s6.len() + s7.len() + 4;
        let mut msg = Vec::with_capacity(total);
        msg.extend_from_slice(&base[0..8]);
        msg.extend_from_slice(&(total as u64).to_be_bytes());
        msg.extend_from_slice(&s1);
        msg.extend_from_slice(s3);
        msg.extend_from_slice(s4);
        msg.extend_from_slice(s5);
        msg.extend_from_slice(s6);
        msg.extend_from_slice(s7);
        msg.extend_from_slice(b"7777");

        let gf = GribFile::from_bytes(msg);
        let meta = &gf.resolve_all_meta(Registry::global(), false, false)[0];
        assert!(meta.calendar_id_present);
        assert_eq!(meta.calendar_identification_template_number, Some(2));
        assert_eq!(meta.type_of_calendar, Some(3));
        assert_eq!(meta.paleontological_offset, Some(-125));
        assert_eq!(
            eval_meta_key(meta, "calendarIdPresent", FilterKeyCast::None),
            Some(EvalVal::Int(1))
        );
        assert_eq!(
            eval_meta_key(meta, "paleontologicalOffset", FilterKeyCast::None),
            Some(EvalVal::Int(-125))
        );
        assert_eq!(
            eval_meta_key(meta, "pdtSupported", FilterKeyCast::None),
            Some(EvalVal::Int(1))
        );

        // Missing paleontologicalOffset sentinel (0xFFFF) decodes as None
        let mut s1_miss = sub0.sections[1].unwrap().slice(&base).to_vec();
        s1_miss.extend_from_slice(&2u16.to_be_bytes());
        s1_miss.push(3);
        s1_miss.extend_from_slice(&0xFFFFu16.to_be_bytes());
        let s1_miss_len = s1_miss.len() as u32;
        s1_miss[0..4].copy_from_slice(&s1_miss_len.to_be_bytes());
        let total_m = 16 + s1_miss.len() + s3.len() + s4.len() + s5.len() + s6.len() + s7.len() + 4;
        let mut msg_m = Vec::with_capacity(total_m);
        msg_m.extend_from_slice(&base[0..8]);
        msg_m.extend_from_slice(&(total_m as u64).to_be_bytes());
        msg_m.extend_from_slice(&s1_miss);
        msg_m.extend_from_slice(s3);
        msg_m.extend_from_slice(s4);
        msg_m.extend_from_slice(s5);
        msg_m.extend_from_slice(s6);
        msg_m.extend_from_slice(s7);
        msg_m.extend_from_slice(b"7777");
        let meta_m =
            &GribFile::from_bytes(msg_m).resolve_all_meta(Registry::global(), false, false)[0];
        assert_eq!(meta_m.paleontological_offset, None);
    }

    #[test]
    fn bottom_aliased_layers_separate_top_level_and_tier1_level_filtering() {
        use crate::encode::{encode_grib2_message, Grib2EncodeSpec, GridSpec, PackingSpec};

        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 2,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: Some(10.0),
            dj: Some(10.0),
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let vals = [1.0_f64, 2.0, 3.0, 4.0];
        let packing = PackingSpec::Simple {
            bits_per_value: 16,
            decimal_scale_factor: 0,
        };

        for (code, expected_tol) in [
            (114u8, "snowLayer"),
            (151u8, "soilLayer"),
            (152u8, "seaIceLayer"),
            (168u8, "oceanModelLayer"),
        ] {
            spec.type_of_first_fixed_surface = code;
            spec.scale_factor_of_first_fixed_surface = Some(0);
            spec.scaled_value_of_first_fixed_surface = Some(1);
            spec.type_of_second_fixed_surface = code;
            spec.scale_factor_of_second_fixed_surface = Some(0);
            spec.scaled_value_of_second_fixed_surface = Some(5);

            let msg = encode_grib2_message(&vals[..], &spec, packing).unwrap();
            let gf = GribFile::from_bytes(msg);
            let meta = &gf.resolve_all_meta(Registry::global(), false, false)[0];
            assert_eq!(meta.resolved.type_of_level, expected_tol);
            assert_eq!(meta.top_level, 1.0);
            assert_eq!(meta.bottom_level, 5.0);
            assert_eq!(meta.resolved.level, 5.0);

            let pred_level_5 =
                FilterPredicate::new(vec![FilterClause::eq_float("level", 5.0).unwrap()]);
            let pred_level_1 =
                FilterPredicate::new(vec![FilterClause::eq_float("level", 1.0).unwrap()]);
            let pred_top_1 =
                FilterPredicate::new(vec![FilterClause::eq_float("topLevel", 1.0).unwrap()]);
            let pred_bot_5 =
                FilterPredicate::new(vec![FilterClause::eq_float("bottomLevel", 5.0).unwrap()]);
            assert_eq!(
                gf.resolve_metadata_filtered(Registry::global(), false, false, &pred_level_5)
                    .len(),
                1
            );
            assert_eq!(
                gf.resolve_metadata_filtered(Registry::global(), false, false, &pred_level_1)
                    .len(),
                0
            );
            assert_eq!(
                gf.resolve_metadata_filtered(Registry::global(), false, false, &pred_top_1)
                    .len(),
                1
            );
            assert_eq!(
                gf.resolve_metadata_filtered(Registry::global(), false, false, &pred_bot_5)
                    .len(),
                1
            );
        }
    }
}
