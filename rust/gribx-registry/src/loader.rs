//! Low-RSS compact-arena binary registry loader, sorted-slice `O(log B)` parameter index, and `Arc` overlay.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use thiserror::Error;

use gribx_defc::{
    parse_concept_def, CodeTableKind, ConceptKind, CondValue, CondValueBin, EncodedRegistry,
    ModeMask, RuleEntry, EDITION_GRIB1, EDITION_GRIB2, MODE_CHEMSPLIT, MODE_LEGACY, MODE_LTE33,
    MODE_MAIN,
};

use crate::eval::{
    eval_compact_conditions, eval_compact_rule_slice, eval_conditions, BestMatch, CompactCond,
    CondAux, FieldLookup, StringPool,
};

static EMBEDDED_ZST: &[u8] = include_bytes!("../assets/eccodes-defs.bin.zst");
static GLOBAL_REGISTRY: OnceLock<Registry> = OnceLock::new();
static NEXT_REGISTRY_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_registry_id() -> u64 {
    NEXT_REGISTRY_ID.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug, Error)]
pub enum RegistryError {
    #[error("failed to decode embedded/binary registry: {0}")]
    Format(#[from] gribx_defc::format::FormatError),
    #[error("overlay I/O error at {path}: {source}")]
    OverlayIo {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("overlay parse error at {path}: {source}")]
    OverlayParse {
        path: String,
        #[source]
        source: gribx_defc::ParseError,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grib2ParamSpec {
    pub discipline: u8,
    pub parameter_category: u8,
    pub parameter_number: u8,
}

/// Fixed-surface constraints pinned by a matched GRIB2 parameter concept rule.
///
/// Outer `Option::None` means the concept rule did not constrain that field (preserve source);
/// `Some(None)` means the rule explicitly pinned the field to GRIB2 missing (`0xff` / `0xffff_ffff`);
/// `Some(Some(v))` means the rule pinned the field to value `v`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Grib2PinnedSurface {
    pub type_of_first_fixed_surface: Option<u8>,
    pub scale_factor_of_first_fixed_surface: Option<Option<i8>>,
    pub scaled_value_of_first_fixed_surface: Option<Option<u32>>,
    pub type_of_second_fixed_surface: Option<u8>,
    pub scale_factor_of_second_fixed_surface: Option<Option<i8>>,
    pub scaled_value_of_second_fixed_surface: Option<Option<u32>>,
}

impl Grib2PinnedSurface {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.type_of_first_fixed_surface.is_none()
            && self.scale_factor_of_first_fixed_surface.is_none()
            && self.scaled_value_of_first_fixed_surface.is_none()
            && self.type_of_second_fixed_surface.is_none()
            && self.scale_factor_of_second_fixed_surface.is_none()
            && self.scaled_value_of_second_fixed_surface.is_none()
    }
}

/// Map a `typeOfLevel` name to `(typeOfFirstFixedSurface, scale_multiplier_to_si)`.
pub fn type_of_level_to_grib2_surface(type_of_level: &str) -> Option<(u8, f64)> {
    match type_of_level {
        "isobaricInhPa" => Some((100, 100.0)),
        "isobaricInPa" => Some((100, 1.0)),
        "surface" => Some((1, 1.0)),
        "cloudBase" => Some((2, 1.0)),
        "cloudTop" => Some((3, 1.0)),
        "isothermZero" => Some((4, 1.0)),
        "maxWind" => Some((6, 1.0)),
        "tropopause" => Some((7, 1.0)),
        "nominalTop" => Some((8, 1.0)),
        "atmosphere" => Some((10, 1.0)),
        "meanSea" => Some((101, 1.0)),
        "heightAboveSea" => Some((102, 1.0)),
        "heightAboveGround" => Some((103, 1.0)),
        "sigma" => Some((104, 1.0)),
        "hybrid" => Some((105, 1.0)),
        "depthBelowLand" => Some((106, 1.0)),
        "theta" => Some((107, 1.0)),
        "potentialVorticity" => Some((109, 1.0)),
        "hybridHeight" => Some((118, 1.0)),
        "generalVertical" => Some((150, 1.0)),
        "depthBelowSea" => Some((160, 1.0)),
        "oceanModel" => Some((168, 1.0)),
        _ => None,
    }
}

/// Map a WMO GRIB2 `typeOfFirstFixedSurface` code to its default single-surface `typeOfLevel`.
pub fn grib2_surface_to_type_of_level(code: u8) -> Option<&'static str> {
    match code {
        1 => Some("surface"),
        2 => Some("cloudBase"),
        3 => Some("cloudTop"),
        4 => Some("isothermZero"),
        6 => Some("maxWind"),
        7 => Some("tropopause"),
        8 => Some("nominalTop"),
        10 => Some("atmosphere"),
        100 => Some("isobaricInhPa"),
        101 => Some("meanSea"),
        102 => Some("heightAboveSea"),
        103 => Some("heightAboveGround"),
        104 => Some("sigma"),
        105 => Some("hybrid"),
        106 => Some("depthBelowLand"),
        107 => Some("theta"),
        109 => Some("potentialVorticity"),
        118 => Some("hybridHeight"),
        150 => Some("generalVertical"),
        160 => Some("depthBelowSea"),
        168 => Some("oceanModel"),
        _ => None,
    }
}

/// Map a dual-surface valueless `typeOfLevel` name to
/// `(typeOfFirstFixedSurface, typeOfSecondFixedSurface)`.
#[inline]
pub fn dual_valueless_grib2_surfaces(type_of_level: &str) -> Option<(u8, u8)> {
    match type_of_level {
        "entireAtmosphere" => Some((1, 8)),
        _ => None,
    }
}

/// Map `(typeOfFirstFixedSurface, typeOfSecondFixedSurface)` to a default `typeOfLevel`,
/// disambiguating dual-surface valueless levels such as `(1, 8)` (`"entireAtmosphere"`).
#[inline]
pub fn grib2_surfaces_to_type_of_level(
    type_first: u8,
    type_second: Option<u8>,
) -> Option<&'static str> {
    match (type_first, type_second) {
        (1, Some(8)) => Some("entireAtmosphere"),
        _ => grib2_surface_to_type_of_level(type_first),
    }
}

#[derive(Debug, Clone)]
pub struct RegistryInfo {
    pub eccodes_version: String,
    pub inflate_ms: f64,
    pub compressed_bytes: usize,
    pub estimated_heap_bytes: usize,
    pub string_count: usize,
    pub key_count: usize,
    pub unique_predicates: usize,
    pub total_rule_entries: usize,
    pub scope_count: usize,
    pub code_table_count: usize,
}

#[derive(Debug, Clone, Copy)]
struct IndexedRule {
    orig_idx: u32,
    entry: RuleEntry,
}

/// Compact sorted-slice parameter index for GRIB1 (`0` HashMap bucket overhead).
#[derive(Debug, Clone, Default)]
struct ParamIndexG1 {
    rules: Vec<IndexedRule>,
    /// Sorted by `(table2Version, indicatorOfParameter)` -> `(start, len)`.
    buckets: Vec<((i64, i64), u32, u32)>,
    wildcards: (u32, u32),
    total_rules: u32,
}

/// Compact sorted-slice parameter index for GRIB2 (`0` HashMap bucket overhead).
#[derive(Debug, Clone, Default)]
struct ParamIndexG2 {
    rules: Vec<IndexedRule>,
    /// Sorted by `(discipline, parameterCategory, parameterNumber)` -> `(start, len)`.
    buckets: Vec<((i64, i64, i64), u32, u32)>,
    wildcards: (u32, u32),
    total_rules: u32,
}

#[derive(Debug, Clone)]
struct CodeEntryResolved {
    abbrev: u32,
    title: u32,
    units: u32, // u32::MAX if None
}

#[derive(Debug, Default)]
struct ArenaStrings {
    blob: String,
    offsets: Vec<u32>,
}

impl ArenaStrings {
    fn from_vec(strs: Vec<String>) -> Self {
        let total_bytes: usize = strs.iter().map(|s| s.len()).sum();
        let mut blob = String::with_capacity(total_bytes);
        let mut offsets = Vec::with_capacity(strs.len() + 1);
        offsets.push(0);
        for s in strs {
            blob.push_str(&s);
            offsets.push(blob.len() as u32);
        }
        Self { blob, offsets }
    }

    fn push(&mut self, s: &str) -> u32 {
        let id = (self.offsets.len() - 1) as u32;
        self.blob.push_str(s);
        self.offsets.push(self.blob.len() as u32);
        id
    }

    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn heap_bytes(&self) -> usize {
        self.blob.capacity() + self.offsets.capacity() * std::mem::size_of::<u32>()
    }
}

impl StringPool for ArenaStrings {
    #[inline]
    fn get_str(&self, id: u32) -> Option<&str> {
        let idx = id as usize;
        let start = *self.offsets.get(idx)? as usize;
        let end = *self.offsets.get(idx + 1)? as usize;
        Some(&self.blob[start..end])
    }
}

#[derive(Debug, Default)]
struct CompactArenaPreds {
    conds: Vec<CompactCond>,
    offsets: Vec<u32>,
    aux: CondAux,
}

impl CompactArenaPreds {
    #[inline]
    fn slice(&self, pred_id: u32) -> &[CompactCond] {
        let idx = pred_id as usize;
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        &self.conds[start..end]
    }

    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn heap_bytes(&self) -> usize {
        self.conds.capacity() * std::mem::size_of::<CompactCond>()
            + self.offsets.capacity() * std::mem::size_of::<u32>()
            + self.aux.ints.capacity() * std::mem::size_of::<i64>()
            + self.aux.floats.capacity() * std::mem::size_of::<f64>()
            + self.aux.strs.capacity() * std::mem::size_of::<u32>()
    }
}

#[derive(Debug, Default)]
struct OverlayPreds {
    conds: Vec<(u16, CondValueBin)>,
    offsets: Vec<u32>,
}

impl OverlayPreds {
    #[inline]
    fn slice(&self, pred_id: u32) -> &[(u16, CondValueBin)] {
        let idx = pred_id as usize;
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        &self.conds[start..end]
    }
}

#[derive(Debug)]
struct BaseRegistry {
    eccodes_version: String,
    inflate_ms: f64,
    strings: ArenaStrings,
    keys: Vec<String>,
    preds: CompactArenaPreds,
    scope_lookup: HashMap<(u8, String), u16>,
    lists: HashMap<(u8, u16, ConceptKind), Vec<RuleEntry>>,
    g1_param_index: HashMap<(u16, ConceptKind), ParamIndexG1>,
    g2_param_index: HashMap<(u16, ConceptKind), ParamIndexG2>,
    code_tables: HashMap<(u8, CodeTableKind, i64, i64), HashMap<i64, CodeEntryResolved>>,
}

#[derive(Debug, Default)]
struct OverlayStore {
    strings: ArenaStrings,
    keys: Vec<String>,
    preds: OverlayPreds,
    lists: HashMap<(u8, String, ConceptKind), Vec<RuleEntry>>,
}

/// Runtime registry handle: lightweight `Arc<BaseRegistry>` + optional tiny `OverlayStore`.
#[derive(Debug, Clone)]
pub struct Registry {
    id: u64,
    base: Arc<BaseRegistry>,
    overlay: Option<Arc<OverlayStore>>,
}

fn is_param_kind(kind: ConceptKind) -> bool {
    matches!(
        kind,
        ConceptKind::ParamId
            | ConceptKind::ShortName
            | ConceptKind::Name
            | ConceptKind::Units
            | ConceptKind::CfName
            | ConceptKind::CfVarName
    )
}

impl Registry {
    /// Global singleton inflated once from the embedded `ecCodes 2.51.0` zstd asset.
    pub fn global() -> &'static Self {
        GLOBAL_REGISTRY.get_or_init(|| {
            #[expect(
                clippy::expect_used,
                reason = "compile-time embedded GXRG asset validated by workspace build and tests"
            )]
            Self::from_zstd(EMBEDDED_ZST).expect("embedded ecCodes registry must decode cleanly")
        })
    }

    pub fn from_zstd(compressed: &[u8]) -> Result<Self, RegistryError> {
        let t0 = Instant::now();
        let enc = EncodedRegistry::from_zstd(compressed)?;
        let base = BaseRegistry::from_encoded(enc, t0.elapsed().as_secs_f64() * 1000.0);
        Ok(Self {
            id: next_registry_id(),
            base: Arc::new(base),
            overlay: None,
        })
    }

    /// Process-unique monotonic identifier for cache-coherency keying across distinct registries.
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Attach user `ECCODES_DEFINITION_PATH` concept `.def` overlays without cloning the base registry.
    pub fn with_overlay_paths(&self, paths: &[PathBuf]) -> Result<Self, RegistryError> {
        let mut store = OverlayStore {
            strings: ArenaStrings {
                blob: String::new(),
                offsets: vec![0],
            },
            keys: Vec::new(),
            preds: OverlayPreds {
                conds: Vec::new(),
                offsets: vec![0],
            },
            lists: HashMap::new(),
        };
        let mut key_map: HashMap<String, u16> = HashMap::new();
        let mut str_map: HashMap<String, u32> = HashMap::new();

        for base_dir in paths {
            let g1 = base_dir.join("grib1");
            if g1.is_dir() {
                load_overlay_edition(&mut store, &mut key_map, &mut str_map, EDITION_GRIB1, &g1)?;
            }
            let g2 = base_dir.join("grib2");
            if g2.is_dir() {
                load_overlay_edition(&mut store, &mut key_map, &mut str_map, EDITION_GRIB2, &g2)?;
            }
        }

        Ok(Self {
            id: next_registry_id(),
            base: Arc::clone(&self.base),
            overlay: Some(Arc::new(store)),
        })
    }

    pub fn info(&self) -> RegistryInfo {
        let list_rules: usize = self.base.lists.values().map(|v| v.len()).sum();
        let g1_rules: usize = self
            .base
            .g1_param_index
            .values()
            .map(|idx| idx.total_rules as usize)
            .sum();
        let g2_rules: usize = self
            .base
            .g2_param_index
            .values()
            .map(|idx| idx.total_rules as usize)
            .sum();
        RegistryInfo {
            eccodes_version: self.base.eccodes_version.clone(),
            inflate_ms: self.base.inflate_ms,
            compressed_bytes: EMBEDDED_ZST.len(),
            estimated_heap_bytes: self.base.estimated_heap_bytes(),
            string_count: self.base.strings.len(),
            key_count: self.base.keys.len(),
            unique_predicates: self.base.preds.len(),
            total_rule_entries: list_rules + g1_rules + g2_rules,
            scope_count: self.base.scope_lookup.len(),
            code_table_count: self.base.code_tables.len(),
        }
    }

    fn base_scope_id(&self, edition: u8, name: &str) -> Option<u16> {
        self.base
            .scope_lookup
            .get(&(edition, name.to_string()))
            .copied()
    }

    pub fn has_scope_concept(&self, edition: u8, scope_name: &str, kind: ConceptKind) -> bool {
        if let Some(sid) = self.base_scope_id(edition, scope_name) {
            if self.base.lists.contains_key(&(edition, sid, kind)) {
                return true;
            }
        }
        if let Some(ref ov) = self.overlay {
            if ov
                .lists
                .contains_key(&(edition, scope_name.to_string(), kind))
            {
                return true;
            }
        }
        false
    }

    fn eval_overlay_layer(
        &self,
        edition: u8,
        scope_name: &str,
        kind: ConceptKind,
        mode_mask: ModeMask,
        layer_idx: usize,
        orig_offset: u32,
        ctx: &dyn FieldLookup,
        best: &mut BestMatch,
    ) {
        let Some(ref ov) = self.overlay else {
            return;
        };
        let Some(rules) = ov.lists.get(&(edition, scope_name.to_string(), kind)) else {
            return;
        };
        for (i, rule) in rules.iter().enumerate() {
            if (rule.mode_mask & mode_mask) == 0 {
                continue;
            }
            let conds = ov.preds.slice(rule.pred_id);
            if let Some(cnt) = eval_conditions(conds, &ov.keys, &ov.strings, ctx) {
                best.consider(
                    cnt,
                    layer_idx,
                    orig_offset + i as u32,
                    0x8000_0000 | rule.value,
                );
            }
        }
    }

    fn resolve_value_str(&self, value_id: u32) -> Option<&str> {
        if (value_id & 0x8000_0000) != 0 {
            let ov = self.overlay.as_ref()?;
            ov.strings.get_str(value_id & 0x7fff_ffff)
        } else {
            self.base.strings.get_str(value_id)
        }
    }

    pub fn eval_concept_layers(
        &self,
        edition: u8,
        scopes: &[&str],
        kind: ConceptKind,
        mode_mask: ModeMask,
        ctx: &dyn FieldLookup,
    ) -> Option<&str> {
        let mut best = BestMatch::default();
        for (layer_idx, &scope_name) in scopes.iter().enumerate() {
            let mut base_len = 0u32;
            if let Some(sid) = self.base_scope_id(edition, scope_name) {
                if let Some(rules) = self.base.lists.get(&(edition, sid, kind)) {
                    base_len = rules.len() as u32;
                    eval_compact_rule_slice(
                        rules,
                        mode_mask,
                        layer_idx,
                        |pid| self.base.preds.slice(pid),
                        &self.base.preds.aux,
                        &self.base.keys,
                        &self.base.strings,
                        ctx,
                        &mut best,
                    );
                }
            }
            self.eval_overlay_layer(
                edition, scope_name, kind, mode_mask, layer_idx, base_len, ctx, &mut best,
            );
        }
        if best.found {
            self.resolve_value_str(best.value_id)
        } else {
            None
        }
    }

    pub fn eval_grib1_param_layers(
        &self,
        scopes: &[&str],
        kind: ConceptKind,
        table2_version: i64,
        indicator_of_parameter: i64,
        ctx: &dyn FieldLookup,
    ) -> Option<&str> {
        let mut best = BestMatch::default();
        for (layer_idx, &scope_name) in scopes.iter().enumerate() {
            let mut base_len = 0u32;
            if let Some(sid) = self.base_scope_id(EDITION_GRIB1, scope_name) {
                if let Some(index) = self.base.g1_param_index.get(&(sid, kind)) {
                    base_len = index.total_rules;
                    if let Ok(pos) = index
                        .buckets
                        .binary_search_by_key(&(table2_version, indicator_of_parameter), |b| b.0)
                    {
                        let (_, start, len) = index.buckets[pos];
                        let slice = &index.rules[start as usize..(start + len) as usize];
                        self.eval_indexed(slice, MODE_MAIN, layer_idx, ctx, &mut best);
                    }
                    let (wstart, wlen) = index.wildcards;
                    if wlen > 0 {
                        let slice = &index.rules[wstart as usize..(wstart + wlen) as usize];
                        self.eval_indexed(slice, MODE_MAIN, layer_idx, ctx, &mut best);
                    }
                }
            }
            self.eval_overlay_layer(
                EDITION_GRIB1,
                scope_name,
                kind,
                MODE_MAIN,
                layer_idx,
                base_len,
                ctx,
                &mut best,
            );
        }
        if best.found {
            self.resolve_value_str(best.value_id)
        } else {
            None
        }
    }

    pub fn eval_grib2_param_layers(
        &self,
        scopes: &[&str],
        kind: ConceptKind,
        mode_mask: ModeMask,
        discipline: i64,
        category: i64,
        number: i64,
        ctx: &dyn FieldLookup,
    ) -> Option<&str> {
        let mut best = BestMatch::default();
        for (layer_idx, &scope_name) in scopes.iter().enumerate() {
            let mut base_len = 0u32;
            if let Some(sid) = self.base_scope_id(EDITION_GRIB2, scope_name) {
                if let Some(index) = self.base.g2_param_index.get(&(sid, kind)) {
                    base_len = index.total_rules;
                    if let Ok(pos) = index
                        .buckets
                        .binary_search_by_key(&(discipline, category, number), |b| b.0)
                    {
                        let (_, start, len) = index.buckets[pos];
                        let slice = &index.rules[start as usize..(start + len) as usize];
                        self.eval_indexed(slice, mode_mask, layer_idx, ctx, &mut best);
                    }
                    let (wstart, wlen) = index.wildcards;
                    if wlen > 0 {
                        let slice = &index.rules[wstart as usize..(wstart + wlen) as usize];
                        self.eval_indexed(slice, mode_mask, layer_idx, ctx, &mut best);
                    }
                }
            }
            self.eval_overlay_layer(
                EDITION_GRIB2,
                scope_name,
                kind,
                mode_mask,
                layer_idx,
                base_len,
                ctx,
                &mut best,
            );
        }
        if best.found {
            self.resolve_value_str(best.value_id)
        } else {
            None
        }
    }

    fn eval_indexed(
        &self,
        bucket: &[IndexedRule],
        mode_mask: ModeMask,
        layer_idx: usize,
        ctx: &dyn FieldLookup,
        best: &mut BestMatch,
    ) {
        for item in bucket {
            if (item.entry.mode_mask & mode_mask) == 0 {
                continue;
            }
            let conds = self.base.preds.slice(item.entry.pred_id);
            if let Some(cnt) = eval_compact_conditions(
                conds,
                &self.base.preds.aux,
                &self.base.keys,
                &self.base.strings,
                ctx,
            ) {
                best.consider(cnt, layer_idx, item.orig_idx, item.entry.value);
            }
        }
    }

    fn lookup_table(
        &self,
        edition: u8,
        kind: CodeTableKind,
        sub1: i64,
        sub2: i64,
        code: i64,
    ) -> Option<&CodeEntryResolved> {
        self.base
            .code_tables
            .get(&(edition, kind, sub1, sub2))
            .and_then(|m| m.get(&code))
    }

    pub fn centre(&self, edition: u8, code: i64) -> (&str, &str) {
        if let Some(e) = self.lookup_table(edition, CodeTableKind::Centre, 0, 0, code) {
            (
                self.base.strings.get_str(e.abbrev).unwrap_or("unknown"),
                self.base.strings.get_str(e.title).unwrap_or("unknown"),
            )
        } else {
            ("unknown", "unknown")
        }
    }

    pub fn grib1_grid_desc(&self, code: i64) -> Option<&str> {
        self.lookup_table(EDITION_GRIB1, CodeTableKind::Grib1GridDef, 0, 0, code)
            .and_then(|e| self.base.strings.get_str(e.title))
    }

    pub fn grib2_grid_desc(&self, tables_version: i64, code: i64) -> Option<&str> {
        self.lookup_table(
            EDITION_GRIB2,
            CodeTableKind::Grib2GridDef,
            tables_version,
            0,
            code,
        )
        .or_else(|| self.lookup_table(EDITION_GRIB2, CodeTableKind::Grib2GridDef, 0, 0, code))
        .and_then(|e| self.base.strings.get_str(e.title))
    }

    pub fn grib2_data_type(&self, code: i64) -> Option<&str> {
        self.lookup_table(EDITION_GRIB2, CodeTableKind::Grib2DataType, 0, 0, code)
            .and_then(|e| self.base.strings.get_str(e.abbrev))
    }

    pub fn centre_code(&self, edition: u8, abbrev: &str) -> Option<i64> {
        let table = self
            .base
            .code_tables
            .get(&(edition, CodeTableKind::Centre, 0, 0))?;
        let mut matched: Option<i64> = None;
        for (&code, entry) in table {
            if let Some(a) = self.base.strings.get_str(entry.abbrev) {
                if a.eq_ignore_ascii_case(abbrev) {
                    matched = Some(match matched {
                        Some(prev) => prev.min(code),
                        None => code,
                    });
                }
            }
        }
        matched
    }

    pub fn grib2_data_type_code(&self, abbrev: &str) -> Option<i64> {
        let table =
            self.base
                .code_tables
                .get(&(EDITION_GRIB2, CodeTableKind::Grib2DataType, 0, 0))?;
        let mut matched: Option<i64> = None;
        for (&code, entry) in table {
            if let Some(a) = self.base.strings.get_str(entry.abbrev) {
                if a.eq_ignore_ascii_case(abbrev) {
                    matched = Some(match matched {
                        Some(prev) => prev.min(code),
                        None => code,
                    });
                }
            }
        }
        matched
    }

    /// Reverse lookup GRIB2 `(discipline, parameterCategory, parameterNumber)` from
    /// `shortName` and/or `paramId`, optionally filtered by `typeOfLevel`.
    /// Consults attached overlay definitions first before falling back to the embedded registry.
    pub fn lookup_grib2_param(
        &self,
        short_name: Option<&str>,
        param_id: Option<i64>,
        type_of_level: Option<&str>,
    ) -> Option<Grib2ParamSpec> {
        self.lookup_grib2_param_exact(short_name, param_id, type_of_level)
            .map(|(spec, _)| spec)
    }

    /// Reverse lookup GRIB2 parameter triplet and any fixed-surface constraints pinned by the
    /// matched concept rule. First attempts surface-constrained lookup using `type_of_level`; if
    /// no rule matches that surface, falls back to a surface-unconstrained lookup so callers can
    /// patch Section 4 fixed-surface metadata for cross-surface parameters (e.g. `2t`, `10u`, `msl`).
    pub fn lookup_grib2_param_with_surface(
        &self,
        short_name: Option<&str>,
        param_id: Option<i64>,
        type_of_level: Option<&str>,
    ) -> Option<(Grib2ParamSpec, Grib2PinnedSurface)> {
        self.lookup_grib2_param_exact(short_name, param_id, type_of_level)
            .or_else(|| {
                type_of_level
                    .is_some()
                    .then(|| self.lookup_grib2_param_exact(short_name, param_id, None))
                    .flatten()
            })
    }

    fn lookup_grib2_param_exact(
        &self,
        short_name: Option<&str>,
        param_id: Option<i64>,
        type_of_level: Option<&str>,
    ) -> Option<(Grib2ParamSpec, Grib2PinnedSurface)> {
        let (expected_surface, expected_second_surface) = match type_of_level {
            Some(tol) => {
                if let Some((surf, _)) = type_of_level_to_grib2_surface(tol) {
                    (Some(surf as i64), None)
                } else if let Some((t1, t2)) = dual_valueless_grib2_surfaces(tol) {
                    (Some(t1 as i64), Some(t2 as i64))
                } else {
                    (None, None)
                }
            }
            None => (None, None),
        };

        let pid_str = param_id.filter(|&id| id > 0).map(|id| id.to_string());
        let sn_str = short_name.filter(|s| !s.is_empty() && *s != "unknown");

        if self.overlay.is_some() {
            let ov_pid_hits = pid_str
                .as_deref()
                .map(|s| {
                    self.collect_g2_overlay_param_candidates(
                        ConceptKind::ParamId,
                        s,
                        expected_surface,
                        expected_second_surface,
                    )
                })
                .unwrap_or_default();
            let ov_sn_hits = sn_str
                .map(|s| {
                    self.collect_g2_overlay_param_candidates(
                        ConceptKind::ShortName,
                        s,
                        expected_surface,
                        expected_second_surface,
                    )
                })
                .unwrap_or_default();
            if let Some(hit) = Self::pick_best_param_spec(&ov_pid_hits, &ov_sn_hits) {
                return Some(hit);
            }
        }

        let pid_hits = pid_str
            .as_deref()
            .map(|s| {
                self.collect_g2_param_candidates(
                    ConceptKind::ParamId,
                    s,
                    expected_surface,
                    expected_second_surface,
                )
            })
            .unwrap_or_default();
        let sn_hits = sn_str
            .map(|s| {
                self.collect_g2_param_candidates(
                    ConceptKind::ShortName,
                    s,
                    expected_surface,
                    expected_second_surface,
                )
            })
            .unwrap_or_default();

        Self::pick_best_param_spec(&pid_hits, &sn_hits)
    }

    fn pick_best_param_spec(
        pid_hits: &[(Grib2ParamSpec, Grib2PinnedSurface, (usize, usize, u32))],
        sn_hits: &[(Grib2ParamSpec, Grib2PinnedSurface, (usize, usize, u32))],
    ) -> Option<(Grib2ParamSpec, Grib2PinnedSurface)> {
        if !pid_hits.is_empty() && !sn_hits.is_empty() {
            let mut best_both: Option<(Grib2ParamSpec, Grib2PinnedSurface, (usize, usize, u32))> =
                None;
            for &(spec, pinned, score) in pid_hits {
                if let Some(&(_, _, sn_score)) = sn_hits.iter().find(|&&(s, _, _)| s == spec) {
                    let combined = (
                        score.0.min(sn_score.0),
                        score.1.min(sn_score.1),
                        score.2.min(sn_score.2),
                    );
                    if best_both.is_none_or(|(_, _, b)| combined < b) {
                        best_both = Some((spec, pinned, combined));
                    }
                }
            }
            if let Some((spec, pinned, _)) = best_both {
                return Some((spec, pinned));
            }
        }

        if let Some(&(spec, pinned, _)) = pid_hits.first() {
            return Some((spec, pinned));
        }
        sn_hits.first().map(|&(spec, pinned, _)| (spec, pinned))
    }

    fn collect_g2_overlay_param_candidates(
        &self,
        kind: ConceptKind,
        target: &str,
        expected_surface: Option<i64>,
        expected_second_surface: Option<i64>,
    ) -> Vec<(Grib2ParamSpec, Grib2PinnedSurface, (usize, usize, u32))> {
        let Some(ov) = &self.overlay else {
            return Vec::new();
        };
        let mut candidates: Vec<(Grib2ParamSpec, Grib2PinnedSurface, (usize, usize, u32))> =
            Vec::new();
        for ((edition, scope_name, rule_kind), entries) in &ov.lists {
            if *edition != EDITION_GRIB2 || *rule_kind != kind {
                continue;
            }
            let scope_rank = match scope_name.as_str() {
                "master" => 0usize,
                "ecmf" => 1usize,
                _ => 2usize,
            };
            for (idx, item) in entries.iter().enumerate() {
                if (item.mode_mask & MODE_MAIN) == 0 {
                    continue;
                }
                if ov.strings.get_str(item.value) != Some(target) {
                    continue;
                }
                let pslice = ov.preds.slice(item.pred_id);
                let mut disc: Option<u8> = None;
                let mut cat: Option<u8> = None;
                let mut num: Option<u8> = None;
                let mut pinned = Grib2PinnedSurface::default();
                let mut extra_conds = 0usize;
                let mut contradicts = false;
                for (key_id, bv) in pslice {
                    let key = ov
                        .keys
                        .get(*key_id as usize)
                        .map(String::as_str)
                        .unwrap_or("");
                    match key {
                        "discipline" => {
                            if let CondValueBin::Int(v) = bv {
                                disc = u8::try_from(*v).ok();
                            }
                        }
                        "parameterCategory" => {
                            if let CondValueBin::Int(v) = bv {
                                cat = u8::try_from(*v).ok();
                            }
                        }
                        "parameterNumber" => {
                            if let CondValueBin::Int(v) = bv {
                                num = u8::try_from(*v).ok();
                            }
                        }
                        "typeOfFirstFixedSurface" => {
                            if let Some(surf) = expected_surface {
                                let matches = match bv {
                                    CondValueBin::Int(v) => *v == surf,
                                    CondValueBin::OneOfInt(vs) => vs.contains(&surf),
                                    _ => false,
                                };
                                if !matches {
                                    contradicts = true;
                                    break;
                                }
                            }
                            if let CondValueBin::Int(v) = bv {
                                record_pinned_surface_key(&mut pinned, key, Some(*v));
                            }
                            extra_conds += 1;
                        }
                        "typeOfSecondFixedSurface" => {
                            if let Some(surf2) = expected_second_surface {
                                let matches = match bv {
                                    CondValueBin::Int(v) => *v == surf2,
                                    CondValueBin::OneOfInt(vs) => vs.contains(&surf2),
                                    _ => false,
                                };
                                if !matches {
                                    contradicts = true;
                                    break;
                                }
                            }
                            if let CondValueBin::Int(v) = bv {
                                record_pinned_surface_key(&mut pinned, key, Some(*v));
                            }
                            extra_conds += 1;
                        }
                        _ => {
                            match bv {
                                CondValueBin::Int(v) => {
                                    record_pinned_surface_key(&mut pinned, key, Some(*v))
                                }
                                CondValueBin::Missing => {
                                    record_pinned_surface_key(&mut pinned, key, None)
                                }
                                _ => {}
                            }
                            extra_conds += 1;
                        }
                    }
                }
                if contradicts {
                    continue;
                }
                if let (Some(discipline), Some(parameter_category), Some(parameter_number)) =
                    (disc, cat, num)
                {
                    candidates.push((
                        Grib2ParamSpec {
                            discipline,
                            parameter_category,
                            parameter_number,
                        },
                        pinned,
                        (extra_conds, scope_rank, idx as u32),
                    ));
                }
            }
        }
        candidates.sort_by_key(|c| c.2);
        candidates
    }

    fn collect_g2_param_candidates(
        &self,
        kind: ConceptKind,
        target: &str,
        expected_surface: Option<i64>,
        expected_second_surface: Option<i64>,
    ) -> Vec<(Grib2ParamSpec, Grib2PinnedSurface, (usize, usize, u32))> {
        let mut candidates: Vec<(Grib2ParamSpec, Grib2PinnedSurface, (usize, usize, u32))> =
            Vec::new();
        for (scope_rank, scope_name) in ["master", "ecmf"].iter().enumerate() {
            let Some(sid) = self.base_scope_id(EDITION_GRIB2, scope_name) else {
                continue;
            };
            let Some(index) = self.base.g2_param_index.get(&(sid, kind)) else {
                continue;
            };
            for &((d, c, n), start, len) in &index.buckets {
                let (Ok(discipline), Ok(parameter_category), Ok(parameter_number)) =
                    (u8::try_from(d), u8::try_from(c), u8::try_from(n))
                else {
                    continue;
                };
                let slice = &index.rules[start as usize..(start + len) as usize];
                for item in slice {
                    if (item.entry.mode_mask & MODE_MAIN) == 0 {
                        continue;
                    }
                    if self.base.strings.get_str(item.entry.value) != Some(target) {
                        continue;
                    }
                    let pslice = self.base.preds.slice(item.entry.pred_id);
                    let mut pinned = Grib2PinnedSurface::default();
                    let mut extra_conds = 0usize;
                    let mut contradicts = false;
                    for cond in pslice {
                        let key = self
                            .base
                            .keys
                            .get(cond.key_id as usize)
                            .map(String::as_str)
                            .unwrap_or("");
                        if matches!(key, "discipline" | "parameterCategory" | "parameterNumber") {
                            continue;
                        }
                        if key == "typeOfFirstFixedSurface" {
                            if let Some(surf) = expected_surface {
                                if !cond_matches_int(cond, &self.base.preds.aux, surf) {
                                    contradicts = true;
                                    break;
                                }
                            }
                        } else if key == "typeOfSecondFixedSurface" {
                            if let Some(surf2) = expected_second_surface {
                                if !cond_matches_int(cond, &self.base.preds.aux, surf2) {
                                    contradicts = true;
                                    break;
                                }
                            }
                        }
                        if let Some(val_opt) = cond_as_int_or_missing(cond, &self.base.preds.aux) {
                            record_pinned_surface_key(&mut pinned, key, val_opt);
                        }
                        extra_conds += 1;
                    }
                    if contradicts {
                        continue;
                    }
                    let spec = Grib2ParamSpec {
                        discipline,
                        parameter_category,
                        parameter_number,
                    };
                    let score = (extra_conds, scope_rank, item.orig_idx);
                    candidates.push((spec, pinned, score));
                }
            }
        }
        candidates.sort_by_key(|c| c.2);
        candidates
    }

    pub fn mars_class(&self, code: i64) -> Option<&str> {
        self.lookup_table(EDITION_GRIB2, CodeTableKind::MarsClass, 0, 0, code)
            .and_then(|e| self.base.strings.get_str(e.abbrev))
    }

    pub fn mars_type(&self, code: i64) -> Option<&str> {
        self.lookup_table(EDITION_GRIB2, CodeTableKind::MarsType, 0, 0, code)
            .and_then(|e| self.base.strings.get_str(e.abbrev))
    }

    pub fn mars_stream(&self, code: i64) -> Option<&str> {
        self.lookup_table(EDITION_GRIB2, CodeTableKind::MarsStream, 0, 0, code)
            .and_then(|e| self.base.strings.get_str(e.abbrev))
    }

    fn lookup_grib2_table_code_by_abbrev(&self, kind: CodeTableKind, abbrev: &str) -> Option<i64> {
        let trimmed = abbrev.trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Some(table) = self.base.code_tables.get(&(EDITION_GRIB2, kind, 0, 0)) {
            let mut matched: Option<i64> = None;
            for (&code, entry) in table {
                if let Some(a) = self.base.strings.get_str(entry.abbrev) {
                    if a.eq_ignore_ascii_case(trimmed) {
                        matched = Some(match matched {
                            Some(prev) => prev.min(code),
                            None => code,
                        });
                    }
                }
            }
            if matched.is_some() {
                return matched;
            }
        }
        trimmed.parse::<i64>().ok().filter(|&v| v >= 0)
    }

    pub fn mars_class_code(&self, abbrev: &str) -> Option<i64> {
        self.lookup_grib2_table_code_by_abbrev(CodeTableKind::MarsClass, abbrev)
    }

    pub fn mars_type_code(&self, abbrev: &str) -> Option<i64> {
        self.lookup_grib2_table_code_by_abbrev(CodeTableKind::MarsType, abbrev)
    }

    pub fn mars_stream_code(&self, abbrev: &str) -> Option<i64> {
        self.lookup_grib2_table_code_by_abbrev(CodeTableKind::MarsStream, abbrev)
    }

    pub fn grib1_param_fallback(
        &self,
        centre_for_table2: i64,
        table2_version: i64,
        param: i64,
    ) -> Option<(&str, &str, Option<&str>)> {
        self.lookup_table(
            EDITION_GRIB1,
            CodeTableKind::Grib1ParamTable,
            centre_for_table2,
            table2_version,
            param,
        )
        .or_else(|| {
            self.lookup_table(
                EDITION_GRIB1,
                CodeTableKind::Grib1ParamTable,
                -1,
                table2_version,
                param,
            )
        })
        .map(|e| {
            (
                self.base.strings.get_str(e.abbrev).unwrap_or("unknown"),
                self.base.strings.get_str(e.title).unwrap_or("unknown"),
                if e.units == u32::MAX {
                    None
                } else {
                    self.base.strings.get_str(e.units)
                },
            )
        })
    }
}

impl BaseRegistry {
    fn from_encoded(enc: EncodedRegistry, inflate_ms: f64) -> Self {
        let eccodes_version = enc.strings[enc.eccodes_version as usize].clone();
        let strings = ArenaStrings::from_vec(enc.strings);

        let mut keys = Vec::with_capacity(enc.keys.len());
        let mut kid_tv = None;
        let mut kid_iop = None;
        let mut kid_disc = None;
        let mut kid_cat = None;
        let mut kid_num = None;
        for (i, &sid) in enc.keys.iter().enumerate() {
            let k = strings.get_str(sid).unwrap_or("").to_string();
            match k.as_str() {
                "table2Version" => kid_tv = Some(i as u16),
                "indicatorOfParameter" => kid_iop = Some(i as u16),
                "discipline" => kid_disc = Some(i as u16),
                "parameterCategory" => kid_cat = Some(i as u16),
                "parameterNumber" => kid_num = Some(i as u16),
                _ => {}
            }
            keys.push(k);
        }

        let total_conds: usize = enc.predicates.iter().map(|p| p.conditions.len()).sum();
        let mut conds = Vec::with_capacity(total_conds);
        let mut pred_offsets = Vec::with_capacity(enc.predicates.len() + 1);
        let mut aux = CondAux::default();
        pred_offsets.push(0);
        for p in enc.predicates {
            for (kid, val) in p.conditions {
                let cc = match val {
                    CondValueBin::Int(x) => {
                        if let Ok(x32) = i32::try_from(x) {
                            CompactCond {
                                key_id: kid,
                                tag: CompactCond::TAG_INLINE_INT,
                                aux: 0,
                                payload: x32 as u32,
                            }
                        } else {
                            let idx = aux.ints.len() as u32;
                            aux.ints.push(x);
                            CompactCond {
                                key_id: kid,
                                tag: CompactCond::TAG_BIG_INT,
                                aux: 0,
                                payload: idx,
                            }
                        }
                    }
                    CondValueBin::FloatBits(bits) => {
                        let idx = aux.floats.len() as u32;
                        aux.floats.push(f64::from_bits(bits));
                        CompactCond {
                            key_id: kid,
                            tag: CompactCond::TAG_FLOAT,
                            aux: 0,
                            payload: idx,
                        }
                    }
                    CondValueBin::Str(sid) => CompactCond {
                        key_id: kid,
                        tag: CompactCond::TAG_STR,
                        aux: 0,
                        payload: sid,
                    },
                    CondValueBin::Missing => CompactCond {
                        key_id: kid,
                        tag: CompactCond::TAG_MISSING,
                        aux: 0,
                        payload: 0,
                    },
                    CondValueBin::IntArray(arr) => {
                        let idx = aux.ints.len() as u32;
                        let alen = u8::try_from(arr.len()).unwrap_or(u8::MAX);
                        aux.ints.extend(arr.into_iter().take(alen as usize));
                        CompactCond {
                            key_id: kid,
                            tag: CompactCond::TAG_INT_ARRAY,
                            aux: alen,
                            payload: idx,
                        }
                    }
                    CondValueBin::OneOfInt(arr) => {
                        let idx = aux.ints.len() as u32;
                        let alen = u8::try_from(arr.len()).unwrap_or(u8::MAX);
                        aux.ints.extend(arr.into_iter().take(alen as usize));
                        CompactCond {
                            key_id: kid,
                            tag: CompactCond::TAG_ONE_OF_INT,
                            aux: alen,
                            payload: idx,
                        }
                    }
                    CondValueBin::OneOfStr(sids) => {
                        let idx = aux.strs.len() as u32;
                        let alen = u8::try_from(sids.len()).unwrap_or(u8::MAX);
                        aux.strs.extend(sids.into_iter().take(alen as usize));
                        CompactCond {
                            key_id: kid,
                            tag: CompactCond::TAG_ONE_OF_STR,
                            aux: alen,
                            payload: idx,
                        }
                    }
                };
                conds.push(cc);
            }
            pred_offsets.push(conds.len() as u32);
        }
        aux.ints.shrink_to_fit();
        aux.floats.shrink_to_fit();
        aux.strs.shrink_to_fit();
        let preds = CompactArenaPreds {
            conds,
            offsets: pred_offsets,
            aux,
        };

        let mut scope_lookup = HashMap::with_capacity(enc.scopes.len());
        for (i, sc) in enc.scopes.iter().enumerate() {
            let name = strings.get_str(sc.name).unwrap_or("").to_string();
            scope_lookup.insert((sc.edition, name), i as u16);
        }

        let mut lists = HashMap::new();
        let mut g1_param_index = HashMap::new();
        let mut g2_param_index = HashMap::new();

        for cl in enc.concept_lists {
            if is_param_kind(cl.kind) {
                if cl.edition == EDITION_GRIB1 {
                    let mut tagged: Vec<((i64, i64), IndexedRule)> = Vec::new();
                    let mut wilds: Vec<IndexedRule> = Vec::new();
                    for (i, &entry) in cl.rules.iter().enumerate() {
                        let pslice = preds.slice(entry.pred_id);
                        let tv = kid_tv.and_then(|k| find_int_cond(pslice, k, &preds.aux));
                        let iop = kid_iop.and_then(|k| find_int_cond(pslice, k, &preds.aux));
                        let item = IndexedRule {
                            orig_idx: i as u32,
                            entry,
                        };
                        if let (Some(tv), Some(iop)) = (tv, iop) {
                            tagged.push(((tv, iop), item));
                        } else {
                            wilds.push(item);
                        }
                    }
                    tagged.sort_by(|a, b| {
                        a.0.cmp(&b.0).then_with(|| a.1.orig_idx.cmp(&b.1.orig_idx))
                    });
                    let mut rules = Vec::with_capacity(tagged.len() + wilds.len());
                    let mut buckets = Vec::new();
                    let mut i = 0;
                    while i < tagged.len() {
                        let key = tagged[i].0;
                        let start = rules.len() as u32;
                        while i < tagged.len() && tagged[i].0 == key {
                            rules.push(tagged[i].1);
                            i += 1;
                        }
                        buckets.push((key, start, rules.len() as u32 - start));
                    }
                    let wstart = rules.len() as u32;
                    let wlen = wilds.len() as u32;
                    rules.extend(wilds);
                    rules.shrink_to_fit();
                    buckets.shrink_to_fit();
                    g1_param_index.insert(
                        (cl.scope_id, cl.kind),
                        ParamIndexG1 {
                            rules,
                            buckets,
                            wildcards: (wstart, wlen),
                            total_rules: cl.rules.len() as u32,
                        },
                    );
                } else if cl.edition == EDITION_GRIB2 {
                    let mut tagged: Vec<((i64, i64, i64), IndexedRule)> = Vec::new();
                    let mut wilds: Vec<IndexedRule> = Vec::new();
                    for (i, &entry) in cl.rules.iter().enumerate() {
                        let pslice = preds.slice(entry.pred_id);
                        let disc = kid_disc.and_then(|k| find_int_cond(pslice, k, &preds.aux));
                        let cat = kid_cat.and_then(|k| find_int_cond(pslice, k, &preds.aux));
                        let num = kid_num.and_then(|k| find_int_cond(pslice, k, &preds.aux));
                        let item = IndexedRule {
                            orig_idx: i as u32,
                            entry,
                        };
                        if let (Some(d), Some(c), Some(n)) = (disc, cat, num) {
                            tagged.push(((d, c, n), item));
                        } else {
                            wilds.push(item);
                        }
                    }
                    tagged.sort_by(|a, b| {
                        a.0.cmp(&b.0).then_with(|| a.1.orig_idx.cmp(&b.1.orig_idx))
                    });
                    let mut rules = Vec::with_capacity(tagged.len() + wilds.len());
                    let mut buckets = Vec::new();
                    let mut i = 0;
                    while i < tagged.len() {
                        let key = tagged[i].0;
                        let start = rules.len() as u32;
                        while i < tagged.len() && tagged[i].0 == key {
                            rules.push(tagged[i].1);
                            i += 1;
                        }
                        buckets.push((key, start, rules.len() as u32 - start));
                    }
                    let wstart = rules.len() as u32;
                    let wlen = wilds.len() as u32;
                    rules.extend(wilds);
                    rules.shrink_to_fit();
                    buckets.shrink_to_fit();
                    g2_param_index.insert(
                        (cl.scope_id, cl.kind),
                        ParamIndexG2 {
                            rules,
                            buckets,
                            wildcards: (wstart, wlen),
                            total_rules: cl.rules.len() as u32,
                        },
                    );
                }
            } else {
                let mut rules = cl.rules;
                rules.shrink_to_fit();
                lists.insert((cl.edition, cl.scope_id, cl.kind), rules);
            }
        }

        let mut code_tables = HashMap::with_capacity(enc.code_tables.len());
        for ct in enc.code_tables {
            let mut m = HashMap::with_capacity(ct.entries.len());
            for e in ct.entries {
                m.insert(
                    e.code,
                    CodeEntryResolved {
                        abbrev: e.abbrev,
                        title: e.title,
                        units: e.units,
                    },
                );
            }
            m.shrink_to_fit();
            code_tables.insert((ct.edition, ct.kind, ct.sub_id1, ct.sub_id2), m);
        }

        keys.shrink_to_fit();
        scope_lookup.shrink_to_fit();
        lists.shrink_to_fit();
        g1_param_index.shrink_to_fit();
        g2_param_index.shrink_to_fit();
        code_tables.shrink_to_fit();

        Self {
            eccodes_version,
            inflate_ms,
            strings,
            keys,
            preds,
            scope_lookup,
            lists,
            g1_param_index,
            g2_param_index,
            code_tables,
        }
    }

    fn estimated_heap_bytes(&self) -> usize {
        let key_bytes: usize = self.keys.iter().map(|s| s.capacity()).sum::<usize>()
            + self.keys.capacity() * std::mem::size_of::<String>();
        let list_bytes: usize = self
            .lists
            .values()
            .map(|v| v.capacity() * std::mem::size_of::<RuleEntry>())
            .sum();
        let g1_bytes: usize = self
            .g1_param_index
            .values()
            .map(|idx| {
                idx.rules.capacity() * std::mem::size_of::<IndexedRule>()
                    + idx.buckets.capacity() * std::mem::size_of::<((i64, i64), u32, u32)>()
            })
            .sum();
        let g2_bytes: usize = self
            .g2_param_index
            .values()
            .map(|idx| {
                idx.rules.capacity() * std::mem::size_of::<IndexedRule>()
                    + idx.buckets.capacity() * std::mem::size_of::<((i64, i64, i64), u32, u32)>()
            })
            .sum();
        let table_bytes: usize = self
            .code_tables
            .values()
            .map(|m| m.capacity() * std::mem::size_of::<(i64, CodeEntryResolved)>())
            .sum();
        self.strings.heap_bytes()
            + key_bytes
            + self.preds.heap_bytes()
            + list_bytes
            + g1_bytes
            + g2_bytes
            + table_bytes
    }
}

fn intern_ov_str(store: &mut OverlayStore, str_map: &mut HashMap<String, u32>, s: &str) -> u32 {
    if let Some(&id) = str_map.get(s) {
        return id;
    }
    let id = store.strings.push(s);
    str_map.insert(s.to_string(), id);
    id
}

fn intern_ov_key(store: &mut OverlayStore, key_map: &mut HashMap<String, u16>, k: &str) -> u16 {
    if let Some(&id) = key_map.get(k) {
        return id;
    }
    let id = store.keys.len() as u16;
    store.keys.push(k.to_string());
    key_map.insert(k.to_string(), id);
    id
}

fn load_overlay_edition(
    store: &mut OverlayStore,
    key_map: &mut HashMap<String, u16>,
    str_map: &mut HashMap<String, u32>,
    edition: u8,
    dir: &std::path::Path,
) -> Result<(), RegistryError> {
    load_overlay_scope_dir(store, key_map, str_map, edition, "master", dir)?;
    let local_root = dir.join("localConcepts");
    if local_root.is_dir() {
        let entries = fs::read_dir(&local_root).map_err(|source| RegistryError::OverlayIo {
            path: local_root.display().to_string(),
            source,
        })?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    load_overlay_scope_dir(store, key_map, str_map, edition, name, &p)?;
                }
            }
        }
    }
    Ok(())
}

fn load_overlay_scope_dir(
    store: &mut OverlayStore,
    key_map: &mut HashMap<String, u16>,
    str_map: &mut HashMap<String, u32>,
    edition: u8,
    scope_name: &str,
    dir: &std::path::Path,
) -> Result<(), RegistryError> {
    let mut files: Vec<(ConceptKind, &str, ModeMask)> = vec![
        (ConceptKind::ParamId, "paramId.def", MODE_MAIN),
        (ConceptKind::ShortName, "shortName.def", MODE_MAIN),
        (ConceptKind::Name, "name.def", MODE_MAIN),
        (ConceptKind::Units, "units.def", MODE_MAIN),
        (ConceptKind::CfName, "cfName.def", MODE_MAIN),
        (ConceptKind::CfVarName, "cfVarName.def", MODE_MAIN),
    ];
    if edition == EDITION_GRIB1 {
        files.push((ConceptKind::TypeOfLevel, "typeOfLevel.def", MODE_MAIN));
        files.push((ConceptKind::StepType, "stepType.def", MODE_MAIN));
    } else {
        files.extend_from_slice(&[
            (ConceptKind::ParamId, "paramId.lte33.def", MODE_LTE33),
            (
                ConceptKind::ParamId,
                "paramId.chemsplit.def",
                MODE_CHEMSPLIT,
            ),
            (ConceptKind::ParamId, "paramId.legacy.def", MODE_LEGACY),
            (ConceptKind::ShortName, "shortName.lte33.def", MODE_LTE33),
            (
                ConceptKind::ShortName,
                "shortName.chemsplit.def",
                MODE_CHEMSPLIT,
            ),
            (ConceptKind::ShortName, "shortName.legacy.def", MODE_LEGACY),
            (ConceptKind::Name, "name.lte33.def", MODE_LTE33),
            (ConceptKind::Name, "name.chemsplit.def", MODE_CHEMSPLIT),
            (ConceptKind::Name, "name.legacy.def", MODE_LEGACY),
            (ConceptKind::Units, "units.lte33.def", MODE_LTE33),
            (ConceptKind::Units, "units.chemsplit.def", MODE_CHEMSPLIT),
            (ConceptKind::Units, "units.legacy.def", MODE_LEGACY),
            (ConceptKind::CfName, "cfName.legacy.def", MODE_LEGACY),
            (ConceptKind::CfVarName, "cfVarName.legacy.def", MODE_LEGACY),
            (
                ConceptKind::TypeOfLevel,
                "typeOfLevelConcept.def",
                MODE_MAIN,
            ),
            (ConceptKind::Mtg2Switch, "MTG2SwitchConcept.def", MODE_MAIN),
            (
                ConceptKind::Mtg2SwitchViaTv,
                "MTG2SwitchViaTablesVersionConcept.def",
                MODE_MAIN,
            ),
            (
                ConceptKind::UnstructuredGridType,
                "unstructuredGridType.def",
                MODE_MAIN,
            ),
            (
                ConceptKind::UnstructuredGridSubtype,
                "unstructuredGridSubtype.def",
                MODE_MAIN,
            ),
        ]);
    }
    for (kind, fname, mode) in files {
        let p = dir.join(fname);
        if !p.is_file() {
            continue;
        }
        let src = fs::read_to_string(&p).map_err(|source| RegistryError::OverlayIo {
            path: p.display().to_string(),
            source,
        })?;
        let parsed = parse_concept_def(&src).map_err(|source| RegistryError::OverlayParse {
            path: p.display().to_string(),
            source,
        })?;
        let mut entries = Vec::with_capacity(parsed.len());
        for rule in parsed {
            let pred_id = (store.preds.offsets.len() - 1) as u32;
            for (k, v) in rule.conditions {
                let (kid, bv) = match v {
                    CondValue::Int(x) => (intern_ov_key(store, key_map, &k), CondValueBin::Int(x)),
                    CondValue::Float(f) => (
                        intern_ov_key(store, key_map, &k),
                        CondValueBin::FloatBits(f.to_bits()),
                    ),
                    CondValue::Str(s) => (
                        intern_ov_key(store, key_map, &k),
                        CondValueBin::Str(intern_ov_str(store, str_map, &s)),
                    ),
                    CondValue::Missing => {
                        (intern_ov_key(store, key_map, &k), CondValueBin::Missing)
                    }
                    CondValue::IntArray(arr) => (
                        intern_ov_key(store, key_map, &k),
                        CondValueBin::IntArray(arr),
                    ),
                    CondValue::OneOfInt { target, values } => (
                        intern_ov_key(store, key_map, &target),
                        CondValueBin::OneOfInt(values),
                    ),
                    CondValue::OneOfStr { target, values } => {
                        let mut sids = Vec::with_capacity(values.len());
                        for s in &values {
                            sids.push(intern_ov_str(store, str_map, s));
                        }
                        (
                            intern_ov_key(store, key_map, &target),
                            CondValueBin::OneOfStr(sids),
                        )
                    }
                };
                store.preds.conds.push((kid, bv));
            }
            store.preds.offsets.push(store.preds.conds.len() as u32);
            let value = intern_ov_str(store, str_map, &rule.value);
            entries.push(RuleEntry {
                pred_id,
                value,
                mode_mask: mode,
            });
        }
        store
            .lists
            .entry((edition, scope_name.to_string(), kind))
            .or_default()
            .extend(entries);
    }
    Ok(())
}

fn find_int_cond(pslice: &[CompactCond], key_id: u16, aux: &CondAux) -> Option<i64> {
    for c in pslice {
        if c.key_id == key_id {
            return match c.tag {
                CompactCond::TAG_INLINE_INT => Some((c.payload as i32) as i64),
                CompactCond::TAG_BIG_INT => Some(aux.ints[c.payload as usize]),
                _ => None,
            };
        }
    }
    None
}

fn cond_matches_int(c: &CompactCond, aux: &CondAux, target: i64) -> bool {
    match c.tag {
        CompactCond::TAG_INLINE_INT => (c.payload as i32) as i64 == target,
        CompactCond::TAG_BIG_INT => aux.ints[c.payload as usize] == target,
        CompactCond::TAG_ONE_OF_INT => {
            let start = c.payload as usize;
            let end = start + c.aux as usize;
            aux.ints[start..end].contains(&target)
        }
        _ => false,
    }
}

/// Decode a scalar condition as `Some(Some(int))`, `Some(None)` for `missing()`, or `None` for non-scalar.
#[inline]
fn cond_as_int_or_missing(c: &CompactCond, aux: &CondAux) -> Option<Option<i64>> {
    match c.tag {
        CompactCond::TAG_INLINE_INT => Some(Some((c.payload as i32) as i64)),
        CompactCond::TAG_BIG_INT => Some(Some(aux.ints[c.payload as usize])),
        CompactCond::TAG_MISSING => Some(None),
        _ => None,
    }
}

fn record_pinned_surface_key(pinned: &mut Grib2PinnedSurface, key: &str, val: Option<i64>) {
    match key {
        "typeOfFirstFixedSurface" => {
            if let Some(v) = val.and_then(|x| u8::try_from(x).ok()) {
                pinned.type_of_first_fixed_surface = Some(v);
            }
        }
        "scaleFactorOfFirstFixedSurface" => {
            pinned.scale_factor_of_first_fixed_surface = match val {
                Some(v) => i8::try_from(v)
                    .ok()
                    .filter(|&x| (-126..=127).contains(&x))
                    .map(Some),
                None => Some(None),
            };
        }
        "scaledValueOfFirstFixedSurface" => {
            pinned.scaled_value_of_first_fixed_surface = match val {
                Some(v) => u32::try_from(v).ok().map(Some),
                None => Some(None),
            };
        }
        "typeOfSecondFixedSurface" => {
            if let Some(v) = val.and_then(|x| u8::try_from(x).ok()) {
                pinned.type_of_second_fixed_surface = Some(v);
            }
        }
        "scaleFactorOfSecondFixedSurface" => {
            pinned.scale_factor_of_second_fixed_surface = match val {
                Some(v) => i8::try_from(v)
                    .ok()
                    .filter(|&x| (-126..=127).contains(&x))
                    .map(Some),
                None => Some(None),
            };
        }
        "scaledValueOfSecondFixedSurface" => {
            pinned.scaled_value_of_second_fixed_surface = match val {
                Some(v) => u32::try_from(v).ok().map(Some),
                None => Some(None),
            };
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mars_reverse_lookup_case_insensitive_and_numeric_fallback() {
        let reg = Registry::global();

        assert_eq!(reg.mars_class_code("ea"), Some(23));
        assert_eq!(reg.mars_class_code("EA"), Some(23));
        assert_eq!(reg.mars_class_code(" od "), Some(1));
        assert_eq!(reg.mars_class_code("23"), Some(23));
        assert_eq!(reg.mars_class_code("__invalid__"), None);
        assert_eq!(reg.mars_class_code(""), None);
        assert_eq!(reg.mars_class_code("-1"), None);

        assert_eq!(reg.mars_type_code("an"), Some(2));
        assert_eq!(reg.mars_type_code("AN"), Some(2));
        assert_eq!(reg.mars_type_code("fc"), Some(9));
        assert_eq!(reg.mars_type_code("pf"), Some(11));
        assert_eq!(reg.mars_type_code("9"), Some(9));
        assert_eq!(reg.mars_type_code("__invalid__"), None);

        assert_eq!(reg.mars_stream_code("oper"), Some(1025));
        assert_eq!(reg.mars_stream_code("OPER"), Some(1025));
        assert_eq!(reg.mars_stream_code("enda"), Some(1030));
        assert_eq!(reg.mars_stream_code("1030"), Some(1030));
        assert_eq!(reg.mars_stream_code("__invalid__"), None);
    }

    #[test]
    fn centre_code_deterministic_minimum_for_duplicate_abbrev() {
        let reg = Registry::global();
        for _ in 0..8 {
            assert_eq!(reg.centre_code(1, "lfpw"), Some(84));
            assert_eq!(reg.centre_code(2, "lfpw"), Some(84));
            assert_eq!(reg.centre_code(2, "LFPW"), Some(84));
        }
    }

    #[test]
    fn lookup_grib2_param_with_surface_cross_surface_and_unknowns() {
        let reg = Registry::global();

        // Backwards-compatible surface-constrained lookup remains None on mismatched surface
        assert_eq!(
            reg.lookup_grib2_param(Some("2t"), None, Some("isobaricInhPa")),
            None
        );

        // Cross-surface fallback yields triplet + pinned 2m heightAboveGround surface
        let (spec_2t, pin_2t) = reg
            .lookup_grib2_param_with_surface(Some("2t"), None, Some("isobaricInhPa"))
            .expect("2t must resolve cross-surface");
        assert_eq!(
            spec_2t,
            Grib2ParamSpec {
                discipline: 0,
                parameter_category: 0,
                parameter_number: 0,
            }
        );
        assert_eq!(pin_2t.type_of_first_fixed_surface, Some(103));
        assert_eq!(pin_2t.scale_factor_of_first_fixed_surface, Some(Some(0)));
        assert_eq!(pin_2t.scaled_value_of_first_fixed_surface, Some(Some(2)));

        let (spec_167, pin_167) = reg
            .lookup_grib2_param_with_surface(None, Some(167), Some("surface"))
            .expect("paramId 167 must resolve cross-surface");
        assert_eq!(spec_167, spec_2t);
        assert_eq!(pin_167, pin_2t);

        let (spec_10u, pin_10u) = reg
            .lookup_grib2_param_with_surface(Some("10u"), None, Some("isobaricInhPa"))
            .expect("10u must resolve cross-surface");
        assert_eq!(
            spec_10u,
            Grib2ParamSpec {
                discipline: 0,
                parameter_category: 2,
                parameter_number: 2,
            }
        );
        assert_eq!(pin_10u.type_of_first_fixed_surface, Some(103));
        assert_eq!(pin_10u.scale_factor_of_first_fixed_surface, Some(Some(0)));
        assert_eq!(pin_10u.scaled_value_of_first_fixed_surface, Some(Some(10)));

        let (spec_msl, pin_msl) = reg
            .lookup_grib2_param_with_surface(Some("msl"), None, Some("isobaricInhPa"))
            .expect("msl must resolve cross-surface");
        assert_eq!(
            spec_msl,
            Grib2ParamSpec {
                discipline: 0,
                parameter_category: 3,
                parameter_number: 0,
            }
        );
        assert_eq!(pin_msl.type_of_first_fixed_surface, Some(101));
        assert_eq!(pin_msl.scale_factor_of_first_fixed_surface, None);
        assert_eq!(pin_msl.scaled_value_of_first_fixed_surface, None);

        // Unconstrained parameter ("t") leaves pinned surface empty
        let (spec_t, pin_t) = reg
            .lookup_grib2_param_with_surface(Some("t"), None, Some("isobaricInhPa"))
            .expect("t must resolve");
        assert_eq!(spec_t, spec_2t);
        assert!(pin_t.is_empty());

        // Unknowns must return None
        assert_eq!(
            reg.lookup_grib2_param_with_surface(Some("bogus_xyz"), None, Some("isobaricInhPa")),
            None
        );
        assert_eq!(
            reg.lookup_grib2_param_with_surface(None, Some(999_999_999), Some("surface")),
            None
        );
    }
}
