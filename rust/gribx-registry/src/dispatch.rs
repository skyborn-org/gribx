//! Exact port of `ecCodes 2.51.0` metadata dispatch (`G2ConceptDir`, `MTG2Switch`, `parameters.def`, `G2Level`, `CfVarName`).

use std::borrow::Cow;
use std::collections::HashMap;

use gribx_defc::{ConceptKind, ModeMask, MODE_CHEMSPLIT, MODE_LEGACY, MODE_LTE33, MODE_MAIN};

use crate::eval::{FieldLookup, FieldMap};
use crate::loader::Registry;
use crate::time::{
    compute_validity_datetime, convert_step_units, grib1_date, grib1_steps, grib1_unit_to_seconds,
    optimal_grib2_step_unit, step_unit_abbrev,
};

#[derive(Debug, Clone, PartialEq)]
pub enum StepValue {
    Int(i64),
    Text(String),
    Unavailable,
}

#[derive(Debug, Clone)]
pub struct ResolvedMetadata {
    pub edition: u8,
    pub centre: String,
    pub centre_description: String,
    pub sub_centre: i64,
    pub param_id: i64,
    pub short_name: String,
    pub name: String,
    pub units: String,
    pub cf_name: String,
    pub cf_var_name: String,
    pub type_of_level: String,
    pub level: f64,
    pub step_units: i64,
    pub step_type: String,
    pub data_date: i64,
    pub data_time: i64,
    pub start_step: StepValue,
    pub end_step: StepValue,
    pub validity_date: i64,
    pub validity_time: i64,
    pub data_type: String,
    pub grid_definition_description: String,
    pub mtg2_switch: i64,
    pub dataset_for_local: String,
    pub discipline: Option<i64>,
    pub parameter_category: Option<i64>,
    pub parameter_number: Option<i64>,
    pub indicator_of_parameter: Option<i64>,
    pub product_definition_template_number: Option<i64>,
    pub type_of_first_fixed_surface: Option<i64>,
    pub type_of_second_fixed_surface: Option<i64>,
    pub constituent_type: Option<i64>,
    pub aerosol_type: Option<i64>,
    pub unstructured_grid_type: Option<String>,
    pub unstructured_grid_subtype: Option<String>,
    pub grid_name: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct Grib1Fields {
    pub table2_version: i64,
    pub centre: i64,
    pub generating_process_identifier: i64,
    pub grid_definition: i64,
    pub indicator_of_parameter: i64,
    pub indicator_of_type_of_level: i64,
    pub level: Option<i64>,
    pub top_level: Option<i64>,
    pub bottom_level: Option<i64>,
    pub year_of_century: i64,
    pub month: i64,
    pub day: i64,
    pub hour: i64,
    pub minute: i64,
    pub unit_of_time_range: i64,
    pub p1: i64,
    pub p2: i64,
    pub time_range_indicator: i64,
    pub century: i64,
    pub sub_centre: i64,
    pub local_definition_number: Option<i64>,
    pub mars_class: Option<i64>,
    pub mars_type: Option<i64>,
    pub mars_stream: Option<i64>,
    pub step_units: i64,
    pub prefer_local_concepts: bool,
    pub local_element_number: Option<i64>,
    pub extra_ints: Vec<(String, i64)>,
}

#[derive(Debug, Clone, Default)]
pub struct Grib2TimeRangeSpec {
    pub type_of_statistical_processing: i64,
    pub type_of_time_increment: i64,
    pub indicator_of_unit_for_time_range: i64,
    pub length_of_time_range: i64,
    pub indicator_of_unit_for_time_increment: i64,
    pub time_increment: i64,
}

#[derive(Debug, Clone)]
pub struct Grib2Fields {
    pub discipline: i64,
    pub centre: i64,
    pub sub_centre: i64,
    pub tables_version: i64,
    pub local_tables_version: i64,
    pub year: i64,
    pub month: i64,
    pub day: i64,
    pub hour: i64,
    pub minute: i64,
    pub second: i64,
    pub production_status: i64,
    pub type_of_processed_data: i64,
    pub grid_definition_template_number: i64,
    pub nv: i64,
    pub product_definition_template_number: i64,
    pub parameter_category: i64,
    pub parameter_number: i64,
    pub type_of_generating_process: i64,
    pub background_process: i64,
    pub generating_process_identifier: i64,
    pub indicator_of_unit_of_time_range: i64,
    pub forecast_time: i64,
    pub type_of_first_fixed_surface: Option<i64>,
    pub scale_factor_of_first_fixed_surface: Option<i64>,
    pub scaled_value_of_first_fixed_surface: Option<i64>,
    pub type_of_second_fixed_surface: Option<i64>,
    pub scale_factor_of_second_fixed_surface: Option<i64>,
    pub scaled_value_of_second_fixed_surface: Option<i64>,
    pub mars_class: Option<i64>,
    pub mars_type: Option<i64>,
    pub mars_stream: Option<i64>,
    pub destine_dataset: Option<i64>,
    pub generation: Option<i64>,
    pub end_of_overall_time_interval: Option<(i64, i64, i64, i64, i64, i64)>,
    pub time_ranges: Vec<Grib2TimeRangeSpec>,
    pub constituent_type: Option<i64>,
    pub aerosol_type: Option<i64>,
    pub probability_type: Option<i64>,
    pub scale_factor_of_lower_limit: Option<i64>,
    pub scaled_value_of_lower_limit: Option<i64>,
    pub scale_factor_of_upper_limit: Option<i64>,
    pub scaled_value_of_upper_limit: Option<i64>,
    pub derived_forecast: Option<i64>,
    pub percentile_value: Option<i64>,
    pub step_units: Option<i64>,
    pub prefer_local_concepts: bool,
    pub extra_ints: Vec<(String, i64)>,
    pub extra_missing: Vec<String>,
}

impl Default for Grib2Fields {
    fn default() -> Self {
        Self {
            discipline: 0,
            centre: 0,
            sub_centre: 0,
            tables_version: 33,
            local_tables_version: 0,
            year: 2000,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
            production_status: 0,
            type_of_processed_data: 255,
            grid_definition_template_number: 0,
            nv: 0,
            product_definition_template_number: 0,
            parameter_category: 0,
            parameter_number: 0,
            type_of_generating_process: 255,
            background_process: 255,
            generating_process_identifier: 0,
            indicator_of_unit_of_time_range: 1,
            forecast_time: 0,
            type_of_first_fixed_surface: None,
            scale_factor_of_first_fixed_surface: None,
            scaled_value_of_first_fixed_surface: None,
            type_of_second_fixed_surface: None,
            scale_factor_of_second_fixed_surface: None,
            scaled_value_of_second_fixed_surface: None,
            mars_class: None,
            mars_type: None,
            mars_stream: None,
            destine_dataset: None,
            generation: None,
            end_of_overall_time_interval: None,
            time_ranges: Vec::new(),
            constituent_type: None,
            aerosol_type: None,
            probability_type: None,
            scale_factor_of_lower_limit: None,
            scaled_value_of_lower_limit: None,
            scale_factor_of_upper_limit: None,
            scaled_value_of_upper_limit: None,
            derived_forecast: None,
            percentile_value: None,
            step_units: None,
            prefer_local_concepts: false,
            extra_ints: Vec::new(),
            extra_missing: Vec::new(),
        }
    }
}

fn default_cf_var_name(short_name: &str, param_id: i64) -> String {
    if short_name == "~"
        || short_name
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_digit)
    {
        if param_id == 0 {
            "unknown".to_string()
        } else {
            format!("p{param_id}")
        }
    } else {
        short_name.to_string()
    }
}

/// Concept-layer outputs for a GRIB1 message, independent of per-message timestamps and steps.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Grib1ConceptResult {
    param_id: i64,
    short_name: String,
    name: String,
    units: String,
    cf_name: String,
    cf_var_name: String,
    type_of_level: String,
    step_type: String,
}

/// Hashable cache key covering every GRIB1 field that affects concept resolution.
///
/// Per-message timestamp and step fields (`year_of_century`, `month`, `day`, `hour`,
/// `minute`, `century`, `p1`, `p2`, `step_units`) are excluded so repeated forecast
/// steps and dates share cache hits.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Grib1ConceptKey {
    table2_version: i64,
    centre: i64,
    sub_centre: i64,
    generating_process_identifier: i64,
    grid_definition: i64,
    indicator_of_parameter: i64,
    indicator_of_type_of_level: i64,
    level: Option<i64>,
    top_level: Option<i64>,
    bottom_level: Option<i64>,
    time_range_indicator: i64,
    unit_of_time_range: i64,
    local_definition_number: Option<i64>,
    local_element_number: Option<i64>,
    mars_class: Option<i64>,
    mars_type: Option<i64>,
    mars_stream: Option<i64>,
    prefer_local_concepts: bool,
    extra_ints: Vec<(String, i64)>,
}

impl Grib1ConceptKey {
    fn from_fields(f: &Grib1Fields) -> Self {
        Self {
            table2_version: f.table2_version,
            centre: f.centre,
            sub_centre: f.sub_centre,
            generating_process_identifier: f.generating_process_identifier,
            grid_definition: f.grid_definition,
            indicator_of_parameter: f.indicator_of_parameter,
            indicator_of_type_of_level: f.indicator_of_type_of_level,
            level: f.level,
            top_level: f.top_level,
            bottom_level: f.bottom_level,
            time_range_indicator: f.time_range_indicator,
            unit_of_time_range: f.unit_of_time_range,
            local_definition_number: f.local_definition_number,
            local_element_number: f.local_element_number,
            mars_class: f.mars_class,
            mars_type: f.mars_type,
            mars_stream: f.mars_stream,
            prefer_local_concepts: f.prefer_local_concepts,
            extra_ints: f.extra_ints.clone(),
        }
    }
}

/// Compact hashable representation of GRIB2 statistical time ranges affecting concepts.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TimeRangesKey {
    Empty,
    Single {
        type_of_statistical_processing: i64,
        type_of_time_increment: i64,
        indicator_of_unit_for_time_range: i64,
        length_of_time_range: i64,
    },
    Multi {
        procs: Vec<i64>,
        last_type_of_time_increment: i64,
    },
}

impl TimeRangesKey {
    fn from_slice(time_ranges: &[Grib2TimeRangeSpec]) -> Self {
        match time_ranges {
            [] => Self::Empty,
            [tr] => Self::Single {
                type_of_statistical_processing: tr.type_of_statistical_processing,
                type_of_time_increment: tr.type_of_time_increment,
                indicator_of_unit_for_time_range: tr.indicator_of_unit_for_time_range,
                length_of_time_range: tr.length_of_time_range,
            },
            many => Self::Multi {
                procs: many
                    .iter()
                    .map(|r| r.type_of_statistical_processing)
                    .collect(),
                last_type_of_time_increment: many.last().map_or(0, |r| r.type_of_time_increment),
            },
        }
    }
}

/// Concept-layer outputs for a GRIB2 message, independent of per-message timestamps and steps.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Grib2ConceptResult {
    param_id: i64,
    short_name: String,
    name: String,
    units: String,
    cf_name: String,
    cf_var_name: String,
    type_of_level: String,
    mtg2_switch: i64,
    step_type: String,
    unstructured_grid_type: Option<String>,
    unstructured_grid_subtype: Option<String>,
    grid_name: Option<String>,
}

/// Hashable cache key covering every GRIB2 field that affects concept resolution.
///
/// Per-message timestamp and step fields (`year`, `month`, `day`, `hour`, `minute`,
/// `second`, `forecast_time`, `indicator_of_unit_of_time_range`,
/// `end_of_overall_time_interval`, `step_units`) are excluded so repeated forecast
/// steps and dates share cache hits.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Grib2ConceptKey {
    discipline: i64,
    centre: i64,
    sub_centre: i64,
    tables_version: i64,
    local_tables_version: i64,
    production_status: i64,
    type_of_processed_data: i64,
    grid_definition_template_number: i64,
    nv: i64,
    product_definition_template_number: i64,
    parameter_category: i64,
    parameter_number: i64,
    type_of_generating_process: i64,
    background_process: i64,
    generating_process_identifier: i64,
    type_of_first_fixed_surface: Option<i64>,
    scale_factor_of_first_fixed_surface: Option<i64>,
    scaled_value_of_first_fixed_surface: Option<i64>,
    type_of_second_fixed_surface: Option<i64>,
    scale_factor_of_second_fixed_surface: Option<i64>,
    scaled_value_of_second_fixed_surface: Option<i64>,
    mars_class: Option<i64>,
    mars_type: Option<i64>,
    mars_stream: Option<i64>,
    generation: Option<i64>,
    time_ranges: TimeRangesKey,
    constituent_type: Option<i64>,
    aerosol_type: Option<i64>,
    probability_type: Option<i64>,
    scale_factor_of_lower_limit: Option<i64>,
    scaled_value_of_lower_limit: Option<i64>,
    scale_factor_of_upper_limit: Option<i64>,
    scaled_value_of_upper_limit: Option<i64>,
    derived_forecast: Option<i64>,
    percentile_value: Option<i64>,
    prefer_local_concepts: bool,
    extra_ints: Vec<(String, i64)>,
    extra_missing: Vec<String>,
}

impl Grib2ConceptKey {
    fn from_fields(f: &Grib2Fields) -> Self {
        Self {
            discipline: f.discipline,
            centre: f.centre,
            sub_centre: f.sub_centre,
            tables_version: f.tables_version,
            local_tables_version: f.local_tables_version,
            production_status: f.production_status,
            type_of_processed_data: f.type_of_processed_data,
            grid_definition_template_number: f.grid_definition_template_number,
            nv: f.nv,
            product_definition_template_number: f.product_definition_template_number,
            parameter_category: f.parameter_category,
            parameter_number: f.parameter_number,
            type_of_generating_process: f.type_of_generating_process,
            background_process: f.background_process,
            generating_process_identifier: f.generating_process_identifier,
            type_of_first_fixed_surface: f.type_of_first_fixed_surface,
            scale_factor_of_first_fixed_surface: f.scale_factor_of_first_fixed_surface,
            scaled_value_of_first_fixed_surface: f.scaled_value_of_first_fixed_surface,
            type_of_second_fixed_surface: f.type_of_second_fixed_surface,
            scale_factor_of_second_fixed_surface: f.scale_factor_of_second_fixed_surface,
            scaled_value_of_second_fixed_surface: f.scaled_value_of_second_fixed_surface,
            mars_class: f.mars_class,
            mars_type: f.mars_type,
            mars_stream: f.mars_stream,
            generation: f.generation,
            time_ranges: TimeRangesKey::from_slice(&f.time_ranges),
            constituent_type: f.constituent_type,
            aerosol_type: f.aerosol_type,
            probability_type: f.probability_type,
            scale_factor_of_lower_limit: f.scale_factor_of_lower_limit,
            scaled_value_of_lower_limit: f.scaled_value_of_lower_limit,
            scale_factor_of_upper_limit: f.scale_factor_of_upper_limit,
            scaled_value_of_upper_limit: f.scaled_value_of_upper_limit,
            derived_forecast: f.derived_forecast,
            percentile_value: f.percentile_value,
            prefer_local_concepts: f.prefer_local_concepts,
            extra_ints: f.extra_ints.clone(),
            extra_missing: f.extra_missing.clone(),
        }
    }
}

/// Maximum combined entries cached per [`ConceptCache`] instance before a
/// generational clear bounds per-worker heap usage on high-cardinality scans.
pub const MAX_CONCEPT_CACHE_ENTRIES: usize = 4096;

/// Per-pass cross-message concept cache with a reusable [`FieldMap`] buffer.
///
/// Scope each instance to a single file resolution pass (for example, per Rayon worker
/// via `map_init` or inside `FilterMetaCache`) so cached concept outputs are freed
/// immediately once indexing completes.
#[derive(Debug)]
pub struct ConceptCache {
    registry_id: Option<u64>,
    grib1: HashMap<Grib1ConceptKey, Grib1ConceptResult>,
    grib2: HashMap<Grib2ConceptKey, Grib2ConceptResult>,
    field_map: FieldMap<'static>,
    hits: usize,
    misses: usize,
}

impl Default for ConceptCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ConceptCache {
    /// Create a new concept cache with a pre-sized reusable [`FieldMap`] buffer.
    pub fn new() -> Self {
        Self {
            registry_id: None,
            grib1: HashMap::new(),
            grib2: HashMap::new(),
            field_map: FieldMap::with_capacity(64),
            hits: 0,
            misses: 0,
        }
    }

    /// Clear all cached concept results and reset hit/miss counters while preserving
    /// allocated buffer capacities.
    pub fn clear(&mut self) {
        self.registry_id = None;
        self.grib1.clear();
        self.grib2.clear();
        self.field_map.clear();
        self.hits = 0;
        self.misses = 0;
    }

    /// Number of concept cache hits recorded by this cache instance.
    #[inline]
    pub fn hits(&self) -> usize {
        self.hits
    }

    /// Number of concept cache misses recorded by this cache instance.
    #[inline]
    pub fn misses(&self) -> usize {
        self.misses
    }

    /// Current number of cached GRIB1 and GRIB2 concept entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.grib1.len() + self.grib2.len()
    }

    /// Returns `true` when no concept entries are cached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.grib1.is_empty() && self.grib2.is_empty()
    }

    /// Current hash-table capacity of the internal reusable [`FieldMap`] buffer.
    #[inline]
    pub fn field_map_capacity(&self) -> usize {
        self.field_map.capacity()
    }

    #[inline]
    fn ensure_registry(&mut self, reg: &Registry) {
        let id = reg.id();
        if self.registry_id != Some(id) {
            self.grib1.clear();
            self.grib2.clear();
            self.registry_id = Some(id);
        }
    }

    #[inline]
    fn enforce_entry_cap(&mut self) {
        if self.grib1.len() + self.grib2.len() >= MAX_CONCEPT_CACHE_ENTRIES {
            self.grib1.clear();
            self.grib2.clear();
        }
    }

    /// Resolve GRIB1 metadata using this cache for concept-layer outputs while
    /// computing per-message date, validity time, level, and step values fresh.
    pub fn resolve_grib1(&mut self, reg: &Registry, f: &Grib1Fields) -> ResolvedMetadata {
        self.ensure_registry(reg);
        let (centre_str, centre_desc) = reg.centre(1, f.centre);
        let key = Grib1ConceptKey::from_fields(f);
        if let Some(concepts) = self.grib1.get(&key) {
            self.hits += 1;
            return assemble_grib1_metadata(reg, f, centre_str, centre_desc, concepts);
        }
        self.misses += 1;
        let concepts = eval_grib1_concepts_with_buf(reg, f, centre_str, &mut self.field_map, |s| {
            Cow::Owned(s.to_owned())
        });
        let resolved = assemble_grib1_metadata(reg, f, centre_str, centre_desc, &concepts);
        self.enforce_entry_cap();
        self.grib1.insert(key, concepts);
        resolved
    }

    /// Resolve GRIB2 metadata using this cache for concept-layer outputs while
    /// computing per-message date, validity time, level, and step values fresh.
    pub fn resolve_grib2(&mut self, reg: &Registry, f: &Grib2Fields) -> ResolvedMetadata {
        self.ensure_registry(reg);
        let (centre_str, centre_desc) = reg.centre(2, f.centre);
        let dataset_for_local = compute_dataset_for_local(f);
        let (level, pressure_units) = compute_g2_level(f);
        let key = Grib2ConceptKey::from_fields(f);
        if let Some(concepts) = self.grib2.get(&key) {
            self.hits += 1;
            return assemble_grib2_metadata(
                reg,
                f,
                centre_str,
                centre_desc,
                dataset_for_local,
                level,
                concepts,
            );
        }
        self.misses += 1;
        let concepts = eval_grib2_concepts_with_buf(
            reg,
            f,
            centre_str,
            dataset_for_local,
            pressure_units,
            &mut self.field_map,
            |s| Cow::Owned(s.to_owned()),
        );
        let resolved = assemble_grib2_metadata(
            reg,
            f,
            centre_str,
            centre_desc,
            dataset_for_local,
            level,
            &concepts,
        );
        self.enforce_entry_cap();
        self.grib2.insert(key, concepts);
        resolved
    }
}

/// Exact port of `ecCodes` `grib1/section.1.def`.
pub fn resolve_grib1(reg: &Registry, f: &Grib1Fields) -> ResolvedMetadata {
    let mut ctx = FieldMap::with_capacity(32);
    resolve_grib1_with_buf(reg, f, &mut ctx)
}

fn resolve_grib1_with_buf<'a>(
    reg: &'a Registry,
    f: &'a Grib1Fields,
    ctx: &mut FieldMap<'a>,
) -> ResolvedMetadata {
    let (centre_str, centre_desc) = reg.centre(1, f.centre);
    let concepts = eval_grib1_concepts_with_buf(reg, f, centre_str, ctx, Cow::Borrowed);
    assemble_grib1_metadata(reg, f, centre_str, centre_desc, &concepts)
}

fn eval_grib1_concepts_with_buf<'ctx, 'in_>(
    reg: &'in_ Registry,
    f: &'in_ Grib1Fields,
    centre_str: &'in_ str,
    ctx: &mut FieldMap<'ctx>,
    lift: fn(&'in_ str) -> Cow<'ctx, str>,
) -> Grib1ConceptResult {
    let centre_for_table2 = if f.table2_version >= 128 {
        if f.centre != 98 && f.sub_centre == 98 {
            98
        } else {
            f.centre
        }
    } else {
        0
    };

    ctx.clear();
    ctx.insert_int("edition", 1);
    ctx.insert_int("table2Version", f.table2_version);
    ctx.insert_int("gribTablesVersionNo", f.table2_version);
    ctx.insert_code("centre", f.centre, lift(centre_str));
    ctx.insert_int("subCentre", f.sub_centre);
    ctx.insert_int("centreForTable2", centre_for_table2);
    ctx.insert_int(
        "generatingProcessIdentifier",
        f.generating_process_identifier,
    );
    ctx.insert_int("gridDefinition", f.grid_definition);
    ctx.insert_int("indicatorOfParameter", f.indicator_of_parameter);
    ctx.insert_int("indicatorOfTypeOfLevel", f.indicator_of_type_of_level);
    ctx.insert_int("levelType", f.indicator_of_type_of_level);
    ctx.insert_int("timeRangeIndicator", f.time_range_indicator);
    ctx.insert_int("unitOfTimeRange", f.unit_of_time_range);
    if let Some(lvl) = f.level {
        ctx.insert_int("level", lvl);
        ctx.insert_int("topLevel", lvl);
        ctx.insert_int("bottomLevel", lvl);
    } else {
        ctx.insert_missing("level");
    }
    if let Some(tl) = f.top_level {
        ctx.insert_int("topLevel", tl);
        ctx.insert_int("level", tl);
    }
    if let Some(bl) = f.bottom_level {
        ctx.insert_int("bottomLevel", bl);
    }
    if let Some(ldn) = f.local_definition_number {
        ctx.insert_int("localDefinitionNumber", ldn);
    }
    if let Some(len) = f.local_element_number {
        ctx.insert_int("localElementNumber", len);
    }
    if let Some(mc) = f.mars_class {
        if let Some(abbrev) = reg.mars_class(mc) {
            ctx.insert_code("marsClass", mc, lift(abbrev));
            ctx.insert_code("class", mc, lift(abbrev));
        } else {
            ctx.insert_int("marsClass", mc);
        }
    }
    if let Some(mt) = f.mars_type {
        if let Some(abbrev) = reg.mars_type(mt) {
            ctx.insert_code("marsType", mt, lift(abbrev));
            ctx.insert_code("type", mt, lift(abbrev));
        } else {
            ctx.insert_int("marsType", mt);
        }
    }
    if let Some(ms) = f.mars_stream {
        if let Some(abbrev) = reg.mars_stream(ms) {
            ctx.insert_code("marsStream", ms, lift(abbrev));
            ctx.insert_code("stream", ms, lift(abbrev));
        } else {
            ctx.insert_int("marsStream", ms);
        }
    }
    for (k, v) in &f.extra_ints {
        ctx.insert_int(lift(k.as_str()), *v);
    }

    // conceptsDir1 / conceptsDir2 (`grib1/section.1.def:11-17`)
    // `concept X (default, "X.def", conceptsDir2, conceptsDir1)`:
    // Action Concept loads `localDir` (last arg = conceptsDir1) FIRST, `masterDir` (conceptsDir2) SECOND!
    let scopes: [&str; 2] = if f.prefer_local_concepts {
        ["master", centre_str]
    } else {
        [centre_str, "master"]
    };
    let ecmf_scopes: [&str; 2] = ["ecmf", "master"];

    let type_of_level =
        eval_g1_with_ecmf(reg, &scopes, &ecmf_scopes, ConceptKind::TypeOfLevel, ctx)
            .unwrap_or("unknown")
            .to_string();

    let step_type = reg
        .eval_concept_layers(1, &scopes, ConceptKind::StepType, MODE_MAIN, ctx)
        .map(str::to_string)
        .unwrap_or_else(|| f.time_range_indicator.to_string());

    let param_id_str = eval_g1_param_with_ecmf(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::ParamId,
        f.table2_version,
        f.indicator_of_parameter,
        ctx,
    );
    let param_id = param_id_str
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0);

    let short_name = eval_g1_param_with_ecmf(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::ShortName,
        f.table2_version,
        f.indicator_of_parameter,
        ctx,
    )
    .unwrap_or("unknown")
    .to_string();

    let name = eval_g1_param_with_ecmf(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::Name,
        f.table2_version,
        f.indicator_of_parameter,
        ctx,
    )
    .unwrap_or("unknown")
    .to_string();

    let units = eval_g1_param_with_ecmf(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::Units,
        f.table2_version,
        f.indicator_of_parameter,
        ctx,
    )
    .unwrap_or("unknown")
    .to_string();

    let cf_name = eval_g1_param_with_ecmf(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::CfName,
        f.table2_version,
        f.indicator_of_parameter,
        ctx,
    )
    .unwrap_or("unknown")
    .to_string();

    let cf_var_name = eval_g1_param_with_ecmf(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::CfVarName,
        f.table2_version,
        f.indicator_of_parameter,
        ctx,
    )
    .map(str::to_string)
    .unwrap_or_else(|| default_cf_var_name(&short_name, param_id));

    Grib1ConceptResult {
        param_id,
        short_name,
        name,
        units,
        cf_name,
        cf_var_name,
        type_of_level,
        step_type,
    }
}

fn assemble_grib1_metadata(
    reg: &Registry,
    f: &Grib1Fields,
    centre_str: &str,
    centre_desc: &str,
    concepts: &Grib1ConceptResult,
) -> ResolvedMetadata {
    let data_date = grib1_date(f.century, f.year_of_century, f.month, f.day);
    let data_time = f.hour * 100 + f.minute;

    let step_unit = if f.step_units == 0 && grib1_unit_to_seconds(f.unit_of_time_range).is_none() {
        1
    } else {
        f.step_units
    };
    let (start_step, end_step, eff_step_unit) = match grib1_steps(
        f.p1,
        f.p2,
        f.time_range_indicator,
        f.unit_of_time_range,
        step_unit,
        &concepts.step_type,
    ) {
        Some((s, e)) => (StepValue::Int(s), StepValue::Int(e), step_unit),
        None => {
            // `G1StepRange.cc:206-210` falls back to unitOfTimeRange when unrepresentable in `h`.
            let fb_unit = match f.unit_of_time_range {
                13 => 14,
                14 => 15,
                15 | 254 => 13,
                u => u,
            };
            match grib1_steps(
                f.p1,
                f.p2,
                f.time_range_indicator,
                f.unit_of_time_range,
                fb_unit,
                &concepts.step_type,
            ) {
                Some((s, e)) => (StepValue::Int(s), StepValue::Int(e), fb_unit),
                None => (StepValue::Unavailable, StepValue::Unavailable, step_unit),
            }
        }
    };

    let (validity_date, validity_time) = match end_step {
        StepValue::Int(e) => compute_validity_datetime(data_date, data_time, e, eff_step_unit),
        StepValue::Text(_) | StepValue::Unavailable => (data_date, data_time),
    };

    let level = if let Some(tl) = f.top_level {
        tl as f64
    } else {
        f.level.unwrap_or(0) as f64
    };

    let data_type = f
        .mars_type
        .and_then(|mt| reg.mars_type(mt))
        .unwrap_or("an")
        .to_string();

    let grid_definition_description = reg
        .grib1_grid_desc(f.grid_definition)
        .unwrap_or("unknown")
        .to_string();

    ResolvedMetadata {
        edition: 1,
        centre: centre_str.to_string(),
        centre_description: centre_desc.to_string(),
        sub_centre: f.sub_centre,
        param_id: concepts.param_id,
        short_name: concepts.short_name.clone(),
        name: concepts.name.clone(),
        units: concepts.units.clone(),
        cf_name: concepts.cf_name.clone(),
        cf_var_name: concepts.cf_var_name.clone(),
        type_of_level: concepts.type_of_level.clone(),
        level,
        step_units: eff_step_unit,
        step_type: concepts.step_type.clone(),
        data_date,
        data_time,
        start_step,
        end_step,
        validity_date,
        validity_time,
        data_type,
        grid_definition_description,
        mtg2_switch: -1,
        dataset_for_local: "unknown".into(),
        discipline: None,
        parameter_category: None,
        parameter_number: None,
        indicator_of_parameter: Some(f.indicator_of_parameter),
        product_definition_template_number: None,
        type_of_first_fixed_surface: None,
        type_of_second_fixed_surface: None,
        constituent_type: None,
        aerosol_type: None,
        unstructured_grid_type: None,
        unstructured_grid_subtype: None,
        grid_name: None,
    }
}

fn eval_g1_with_ecmf<'a>(
    reg: &'a Registry,
    scopes: &[&str],
    ecmf_scopes: &[&str],
    kind: ConceptKind,
    ctx: &dyn FieldLookup,
) -> Option<&'a str> {
    if let Some(v) = reg.eval_concept_layers(1, scopes, kind, MODE_MAIN, ctx) {
        return Some(v);
    }
    reg.eval_concept_layers(1, ecmf_scopes, kind, MODE_MAIN, ctx)
}

fn eval_g1_param_with_ecmf<'a>(
    reg: &'a Registry,
    scopes: &[&str],
    ecmf_scopes: &[&str],
    kind: ConceptKind,
    tv: i64,
    iop: i64,
    ctx: &dyn FieldLookup,
) -> Option<&'a str> {
    if let Some(v) = reg.eval_grib1_param_layers(scopes, kind, tv, iop, ctx) {
        return Some(v);
    }
    reg.eval_grib1_param_layers(ecmf_scopes, kind, tv, iop, ctx)
}

/// Exact port of `ecCodes 2.51.0` `grib2/section.4.def:24-61` `datasetForLocal`.
pub fn compute_dataset_for_local(f: &Grib2Fields) -> &'static str {
    if f.production_status == 12 || f.production_status == 13 {
        if f.generation == Some(1) {
            return "destinegen1";
        }
        return "destine";
    }
    match f.production_status {
        4 | 5 => return "tigge",
        6 | 7 => return "s2s",
        8..=11 => return "uerra",
        14 | 15 => return "lcgcr",
        16 | 17 => return "wpmip",
        _ => {}
    }
    match f.mars_class {
        Some(50) => "cerise",
        Some(40) => "era6",
        Some(35 | 38) => "hydro_legacy",
        Some(42 | 43 | 48 | 49) => "hydro",
        Some(39) => "fire",
        Some(3 | 5 | 14 | 21..=24 | 30 | 33) => "era",
        Some(53) => "nextgems",
        _ => "unknown",
    }
}

fn is_pdt_chemical(pdt: i64) -> i64 {
    i64::from(matches!(pdt, 40..=43))
}

fn is_pdt_chemical_distfn(pdt: i64) -> i64 {
    i64::from(matches!(pdt, 57 | 58 | 67 | 68))
}

fn is_pdt_chemical_srcsink(pdt: i64) -> i64 {
    i64::from(matches!(pdt, 76..=79))
}

fn is_pdt_aerosol(pdt: i64) -> i64 {
    i64::from(matches!(pdt, 44..=50 | 85))
}

fn is_pdt_aerosol_optical(pdt: i64) -> i64 {
    i64::from(matches!(pdt, 48 | 49))
}

fn is_pdt_probability(pdt: i64) -> i64 {
    i64::from(matches!(pdt, 5 | 9 | 112 | 131))
}

fn is_pdt_referenceperiod_probability(pdt: i64) -> i64 {
    i64::from(matches!(pdt, 112 | 131))
}

fn is_pdt_referenceperiod(pdt: i64) -> i64 {
    i64::from(matches!(pdt, 105..=107 | 112 | 123 | 128..=136))
}

fn is_pdt_wave_period_range(pdt: i64) -> i64 {
    i64::from(matches!(pdt, 103 | 104 | 139 | 140 | 144 | 145))
}

/// Statistical PDTs (`template.4.statistical.def` included).
pub fn is_statistical_pdt(pdt: i64) -> bool {
    matches!(
        pdt,
        8..=14
            | 34
            | 42
            | 43
            | 46
            | 47
            | 61..=63
            | 67
            | 68
            | 72
            | 73
            | 78
            | 79
            | 82..=85
            | 87
            | 90
            | 91
            | 105..=107
            | 110..=112
            | 114
            | 116
            | 118
            | 120
            | 122
            | 123
            | 126
            | 127
            | 134
            | 135
            | 138
            | 144
            | 145
            | 147
            | 149
            | 151
            | 153
            | 155..=159
            | 161
            | 163
            | 165
            | 167
            | 171
            | 173..=176
            | 178
            | 182
            | 184..=187
            | 189
            | 193
            | 195..=198
            | 200
            | 202
            | 206
            | 209
            | 212
            | 213
            | 216
            | 217
            | 219
            | 221
            | 223
            | 1001
            | 40034
    )
}

/// Map WMO GRIB2 Code Table 4.10 (`typeOfStatisticalProcessing`) to its canonical
/// `stepType` abbreviation without allocating.
#[inline]
pub fn stat_proc_code_to_step_type(code: i64) -> Option<&'static str> {
    match code {
        255 => Some("instant"),
        0 => Some("avg"),
        1 => Some("accum"),
        2 => Some("max"),
        3 => Some("min"),
        4 => Some("diff"),
        5 => Some("rms"),
        6 => Some("sd"),
        7 => Some("cov"),
        8 => Some("sdiff"),
        9 => Some("ratio"),
        10 => Some("stdanom"),
        11 => Some("sum"),
        100 => Some("severity"),
        101 => Some("mode"),
        102 => Some("index"),
        _ => None,
    }
}

fn stat_proc_to_step_type(
    code: i64,
    mtg2_switch: i64,
    type_of_time_increment: i64,
) -> Cow<'static, str> {
    if mtg2_switch == 0 && code == 0 && type_of_time_increment == 1 {
        return Cow::Borrowed("avgd");
    }
    stat_proc_code_to_step_type(code)
        .map(Cow::Borrowed)
        .unwrap_or_else(|| Cow::Owned(code.to_string()))
}

fn compute_g2_step_type(
    pdt: i64,
    time_ranges: &[Grib2TimeRangeSpec],
    mtg2_switch: i64,
) -> Cow<'static, str> {
    if is_statistical_pdt(pdt) {
        let nr = time_ranges.len();
        if nr == 1 || nr == 2 {
            let tr_last = &time_ranges[nr - 1];
            stat_proc_to_step_type(
                tr_last.type_of_statistical_processing,
                mtg2_switch,
                tr_last.type_of_time_increment,
            )
        } else {
            Cow::Borrowed("multiple steps")
        }
    } else {
        Cow::Borrowed("instant")
    }
}

/// Exact port of `G2Level.cc:41-117` with fractional hPa precision preserved.
#[inline]
pub fn compute_g2_surface_level(
    type_first: Option<i64>,
    scale_first: Option<i64>,
    val_first: Option<i64>,
    production_status: i64,
) -> (f64, &'static str) {
    let Some(type_first) = type_first else {
        return (0.0, "hPa");
    };
    let Some(val_first) = val_first else {
        return (0.0, "hPa");
    };
    let mut scale_first = scale_first;
    let mut v = val_first as f64;

    if let Some(mut sf) = scale_first {
        if type_first == 109 {
            let is_tigge = production_status == 4 || production_status == 5;
            sf -= if is_tigge { 6 } else { 9 };
        }
        if sf < 0 && v != 0.0 {
            let neg = sf.saturating_neg();
            if neg <= 308 {
                v *= 10.0_f64.powi(neg as i32);
            } else {
                v *= f64::INFINITY;
            }
            sf = 0;
        } else if sf > 0 && v != 0.0 {
            // Single power-of-10 division avoids ULP drift (e.g. 28/10/10 vs 0.28)
            while sf > 308 && v != 0.0 {
                v /= 1e300;
                sf -= 300;
            }
            if v != 0.0 {
                v /= 10.0_f64.powi(sf as i32);
            }
            sf = 0;
        }
        scale_first = Some(sf);
    }

    let mut pressure_units = "hPa";
    if type_first == 100 {
        if scale_first == Some(0) && v.abs() < 100.0 {
            pressure_units = "Pa";
        } else {
            v /= 100.0;
        }
    }
    (v, pressure_units)
}

/// Return `true` when `ecCodes` `template.4.horizontal.def` aliases `level` to
/// `bottomLevel` (second fixed surface) for matching dual fixed surfaces
/// `114` (`snowLayer`), `151` (`soilLayer`), `152` (`seaIceLayer`), or `168` (`oceanModelLayer`).
#[inline]
pub fn is_g2_bottom_aliased_layer(type_first: Option<i64>, type_second: Option<i64>) -> bool {
    matches!(type_first, Some(114 | 151 | 152 | 168)) && type_first == type_second
}

/// Resolve GRIB2 `level` and `pressureUnits` from first/second fixed surface fields,
/// honoring `ecCodes` `template.4.horizontal.def` bottom-level aliasing.
#[inline]
pub fn compute_g2_level_from_surfaces(
    type_first: Option<i64>,
    scale_first: Option<i64>,
    val_first: Option<i64>,
    type_second: Option<i64>,
    scale_second: Option<i64>,
    val_second: Option<i64>,
    production_status: i64,
) -> (f64, &'static str) {
    if is_g2_bottom_aliased_layer(type_first, type_second) {
        compute_g2_surface_level(type_second, scale_second, val_second, production_status)
    } else {
        compute_g2_surface_level(type_first, scale_first, val_first, production_status)
    }
}

/// Resolve `level` and `pressureUnits` for [`Grib2Fields`].
fn compute_g2_level(f: &Grib2Fields) -> (f64, &'static str) {
    compute_g2_level_from_surfaces(
        f.type_of_first_fixed_surface,
        f.scale_factor_of_first_fixed_surface,
        f.scaled_value_of_first_fixed_surface,
        f.type_of_second_fixed_surface,
        f.scale_factor_of_second_fixed_surface,
        f.scaled_value_of_second_fixed_surface,
        f.production_status,
    )
}

/// Exact port of `ecCodes 2.51.0` `grib2` metadata resolution.
pub fn resolve_grib2(reg: &Registry, f: &Grib2Fields) -> ResolvedMetadata {
    let mut ctx = FieldMap::with_capacity(64);
    resolve_grib2_with_buf(reg, f, &mut ctx)
}

fn resolve_grib2_with_buf<'a>(
    reg: &'a Registry,
    f: &'a Grib2Fields,
    ctx: &mut FieldMap<'a>,
) -> ResolvedMetadata {
    let (centre_str, centre_desc) = reg.centre(2, f.centre);
    let dataset_for_local = compute_dataset_for_local(f);
    let (level, pressure_units) = compute_g2_level(f);
    let concepts = eval_grib2_concepts_with_buf(
        reg,
        f,
        centre_str,
        dataset_for_local,
        pressure_units,
        ctx,
        Cow::Borrowed,
    );
    assemble_grib2_metadata(
        reg,
        f,
        centre_str,
        centre_desc,
        dataset_for_local,
        level,
        &concepts,
    )
}

fn eval_grib2_concepts_with_buf<'ctx, 'in_>(
    reg: &'in_ Registry,
    f: &'in_ Grib2Fields,
    centre_str: &'in_ str,
    dataset_for_local: &'static str,
    pressure_units: &'static str,
    ctx: &mut FieldMap<'ctx>,
    lift: fn(&'in_ str) -> Cow<'ctx, str>,
) -> Grib2ConceptResult {
    ctx.clear();
    ctx.insert_int("edition", 2);
    ctx.insert_code("centre", f.centre, lift(centre_str));
    ctx.insert_int("subCentre", f.sub_centre);
    ctx.insert_int("tablesVersion", f.tables_version);
    ctx.insert_int("localTablesVersion", f.local_tables_version);
    ctx.insert_int("productionStatusOfProcessedData", f.production_status);
    ctx.insert_int("typeOfProcessedData", f.type_of_processed_data);
    ctx.insert_int("discipline", f.discipline);
    ctx.insert_int("parameterCategory", f.parameter_category);
    ctx.insert_int("parameterNumber", f.parameter_number);
    ctx.insert_int(
        "gridDefinitionTemplateNumber",
        f.grid_definition_template_number,
    );
    ctx.insert_int(
        "productDefinitionTemplateNumber",
        f.product_definition_template_number,
    );
    ctx.insert_int("typeOfGeneratingProcess", f.type_of_generating_process);
    ctx.insert_int("backgroundProcess", f.background_process);
    ctx.insert_int(
        "generatingProcessIdentifier",
        f.generating_process_identifier,
    );
    ctx.insert_int("NV", f.nv);
    ctx.insert_str("pressureUnits", pressure_units);
    ctx.insert_int(
        "genVertHeightCoords",
        i64::from(f.type_of_first_fixed_surface == Some(150)),
    );

    if let Some(v) = f.type_of_first_fixed_surface {
        ctx.insert_int("typeOfFirstFixedSurface", v);
    }
    match f.scale_factor_of_first_fixed_surface {
        Some(v) => ctx.insert_int("scaleFactorOfFirstFixedSurface", v),
        None => ctx.insert_missing("scaleFactorOfFirstFixedSurface"),
    }
    match f.scaled_value_of_first_fixed_surface {
        Some(v) => ctx.insert_int("scaledValueOfFirstFixedSurface", v),
        None => ctx.insert_missing("scaledValueOfFirstFixedSurface"),
    }
    if let Some(v) = f.type_of_second_fixed_surface {
        ctx.insert_int("typeOfSecondFixedSurface", v);
    }
    match f.scale_factor_of_second_fixed_surface {
        Some(v) => ctx.insert_int("scaleFactorOfSecondFixedSurface", v),
        None => ctx.insert_missing("scaleFactorOfSecondFixedSurface"),
    }
    match f.scaled_value_of_second_fixed_surface {
        Some(v) => ctx.insert_int("scaledValueOfSecondFixedSurface", v),
        None => ctx.insert_missing("scaledValueOfSecondFixedSurface"),
    }

    let mut mars_class_str: Option<&str> = None;
    if let Some(mc) = f.mars_class {
        if let Some(abbrev) = reg.mars_class(mc) {
            mars_class_str = Some(abbrev);
            ctx.insert_code("marsClass", mc, lift(abbrev));
            ctx.insert_code("class", mc, lift(abbrev));
        } else {
            ctx.insert_int("marsClass", mc);
        }
    }
    if let Some(mt) = f.mars_type {
        if let Some(abbrev) = reg.mars_type(mt) {
            ctx.insert_code("marsType", mt, lift(abbrev));
            ctx.insert_code("type", mt, lift(abbrev));
        } else {
            ctx.insert_int("marsType", mt);
        }
    }
    if let Some(ms) = f.mars_stream {
        if let Some(abbrev) = reg.mars_stream(ms) {
            ctx.insert_code("marsStream", ms, lift(abbrev));
            ctx.insert_code("stream", ms, lift(abbrev));
        } else {
            ctx.insert_int("marsStream", ms);
        }
    }
    if let Some(gen_val) = f.generation {
        ctx.insert_int("generation", gen_val);
    }
    if let Some(ct) = f.constituent_type {
        ctx.insert_int("constituentType", ct);
        ctx.insert_int("atmosphericChemicalConsituentType", ct);
    }
    if let Some(at) = f.aerosol_type {
        ctx.insert_int("aerosolType", at);
    }
    if let Some(pt) = f.probability_type {
        ctx.insert_int("probabilityType", pt);
    }
    if let Some(v) = f.scale_factor_of_lower_limit {
        ctx.insert_int("scaleFactorOfLowerLimit", v);
    }
    if let Some(v) = f.scaled_value_of_lower_limit {
        ctx.insert_int("scaledValueOfLowerLimit", v);
    }
    if let Some(v) = f.scale_factor_of_upper_limit {
        ctx.insert_int("scaleFactorOfUpperLimit", v);
    }
    if let Some(v) = f.scaled_value_of_upper_limit {
        ctx.insert_int("scaledValueOfUpperLimit", v);
    }
    if let Some(df) = f.derived_forecast {
        ctx.insert_int("derivedForecast", df);
    }
    if let Some(pv) = f.percentile_value {
        ctx.insert_int("percentileValue", pv);
    }
    for (k, v) in &f.extra_ints {
        ctx.insert_int(lift(k.as_str()), *v);
    }
    for k in &f.extra_missing {
        ctx.insert_missing(lift(k.as_str()));
    }

    let pdt = f.product_definition_template_number;
    ctx.insert_int("is_chemical", is_pdt_chemical(pdt));
    ctx.insert_int("is_chemical_distfn", is_pdt_chemical_distfn(pdt));
    ctx.insert_int("is_chemical_srcsink", is_pdt_chemical_srcsink(pdt));
    ctx.insert_int("is_aerosol", is_pdt_aerosol(pdt));
    ctx.insert_int("is_aerosol_optical", is_pdt_aerosol_optical(pdt));
    ctx.insert_int("is_probability_fcst", is_pdt_probability(pdt));
    ctx.insert_int(
        "is_referenceperiod_probability",
        is_pdt_referenceperiod_probability(pdt),
    );
    ctx.insert_int("is_referenceperiod", is_pdt_referenceperiod(pdt));
    ctx.insert_int("is_wave_period_range", is_pdt_wave_period_range(pdt));

    if let [tr] = f.time_ranges.as_slice() {
        ctx.insert_int(
            "typeOfStatisticalProcessing",
            tr.type_of_statistical_processing,
        );
        ctx.insert_int("typeOfTimeIncrement", tr.type_of_time_increment);
        ctx.insert_int(
            "indicatorOfUnitForTimeRange",
            tr.indicator_of_unit_for_time_range,
        );
        ctx.insert_int("lengthOfTimeRange", tr.length_of_time_range);
    } else if f.time_ranges.len() > 1 {
        let procs: Vec<i64> = f
            .time_ranges
            .iter()
            .map(|r| r.type_of_statistical_processing)
            .collect();
        ctx.insert_int_array("typeOfStatisticalProcessing", procs);
    }

    // `G2ConceptDir.cc:74-96` -> concept lookup order `[conceptsDir1, conceptsDir2]`
    let scopes: [&str; 2] = if dataset_for_local != "unknown" {
        ["master", dataset_for_local]
    } else if f.prefer_local_concepts {
        ["master", centre_str]
    } else {
        [centre_str, "master"]
    };
    let ecmf_scopes: [&str; 2] = ["ecmf", "master"];

    // `MTG2SwitchViaTablesVersion` + `Mtg2SwitchDefault` + `MTG2Switch`
    let via_tv = reg
        .eval_concept_layers(2, &scopes, ConceptKind::Mtg2SwitchViaTv, MODE_MAIN, ctx)
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0);

    let mtg2_default = if via_tv != 0 {
        if f.tables_version <= 33 {
            0
        } else if matches!(mars_class_str, Some("a5" | "cr" | "mc" | "gg")) {
            2
        } else {
            1
        }
    } else {
        1
    };

    let mtg2_switch = reg
        .eval_concept_layers(2, &scopes, ConceptKind::Mtg2Switch, MODE_MAIN, ctx)
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(mtg2_default);

    let mode_mask: ModeMask = match mtg2_switch {
        0 => MODE_LTE33,
        2 => MODE_CHEMSPLIT,
        _ => MODE_MAIN,
    };

    let step_type = compute_g2_step_type(pdt, &f.time_ranges, mtg2_switch);
    ctx.insert_str("stepType", step_type.clone());
    ctx.insert_str("stepTypeInternal", step_type.clone());

    let type_of_level = reg
        .eval_concept_layers(2, &scopes, ConceptKind::TypeOfLevel, MODE_MAIN, ctx)
        .unwrap_or("unknown")
        .to_string();

    let param_id = eval_g2_param_chain(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::ParamId,
        mode_mask,
        f,
        ctx,
    )
    .and_then(|s| s.parse::<i64>().ok())
    .unwrap_or(0);

    let short_name = eval_g2_param_chain(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::ShortName,
        mode_mask,
        f,
        ctx,
    )
    .unwrap_or("unknown")
    .to_string();

    let name = eval_g2_param_chain(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::Name,
        mode_mask,
        f,
        ctx,
    )
    .unwrap_or("unknown")
    .to_string();

    let units = eval_g2_param_chain(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::Units,
        mode_mask,
        f,
        ctx,
    )
    .unwrap_or("unknown")
    .to_string();

    // `cfName` does not have pre/post-MTG2 split; checks MAIN then LEGACY.
    let cf_name = eval_g2_param_chain(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::CfName,
        MODE_MAIN,
        f,
        ctx,
    )
    .unwrap_or("unknown")
    .to_string();

    // `cfVarName` (`parameters.def:60-61` & `CfVarName.cc:37-48`)
    let cf_var_name = reg
        .eval_grib2_param_layers(
            &scopes,
            ConceptKind::CfVarName,
            MODE_MAIN,
            f.discipline,
            f.parameter_category,
            f.parameter_number,
            ctx,
        )
        .map(str::to_string)
        .unwrap_or_else(|| default_cf_var_name(&short_name, param_id));

    let (unstructured_grid_type, unstructured_grid_subtype, grid_name) =
        if f.grid_definition_template_number == 101
            && reg.has_scope_concept(2, centre_str, ConceptKind::UnstructuredGridType)
        {
            let ug_type = reg
                .eval_concept_layers(
                    2,
                    &["master", centre_str],
                    ConceptKind::UnstructuredGridType,
                    MODE_MAIN,
                    ctx,
                )
                .unwrap_or("unknown")
                .to_string();
            let ug_sub = reg
                .eval_concept_layers(
                    2,
                    &["master", centre_str],
                    ConceptKind::UnstructuredGridSubtype,
                    MODE_MAIN,
                    ctx,
                )
                .unwrap_or("unknown")
                .to_string();
            let g_name = if ug_type == "undefined" || ug_type == "unknown" {
                ug_type.clone()
            } else {
                format!("{ug_type}_{ug_sub}")
            };
            (Some(ug_type), Some(ug_sub), Some(g_name))
        } else {
            (None, None, None)
        };

    Grib2ConceptResult {
        param_id,
        short_name,
        name,
        units,
        cf_name,
        cf_var_name,
        type_of_level,
        mtg2_switch,
        step_type: step_type.into_owned(),
        unstructured_grid_type,
        unstructured_grid_subtype,
        grid_name,
    }
}

fn assemble_grib2_metadata(
    reg: &Registry,
    f: &Grib2Fields,
    centre_str: &str,
    centre_desc: &str,
    dataset_for_local: &'static str,
    level: f64,
    concepts: &Grib2ConceptResult,
) -> ResolvedMetadata {
    let pdt = f.product_definition_template_number;
    let mtg2_switch = concepts.mtg2_switch;

    // Time & step (`template.4.point_in_time.def` vs `template.4.statistical.def`)
    let data_date = f.year * 10_000 + f.month * 100 + f.day;
    let data_time = f.hour * 100 + f.minute;
    let tr_for_opt = if is_statistical_pdt(pdt) && !f.time_ranges.is_empty() {
        let tr = if f.time_ranges.len() > 1 {
            if mtg2_switch != 0 {
                f.time_ranges
                    .iter()
                    .max_by_key(|r| {
                        let unit_sec =
                            crate::time::grib2_unit_to_seconds(r.indicator_of_unit_for_time_range)
                                .unwrap_or(0);
                        (r.length_of_time_range as i128).saturating_mul(unit_sec as i128)
                    })
                    .unwrap_or(&f.time_ranges[0])
            } else {
                f.time_ranges
                    .iter()
                    .find(|r| r.type_of_time_increment == 2)
                    .unwrap_or(&f.time_ranges[0])
            }
        } else {
            &f.time_ranges[0]
        };
        if tr.type_of_time_increment == 1 && mtg2_switch == 0 {
            None
        } else {
            Some((tr.length_of_time_range, tr.indicator_of_unit_for_time_range))
        }
    } else {
        None
    };
    let step_unit = f.step_units.unwrap_or_else(|| {
        optimal_grib2_step_unit(
            f.forecast_time,
            f.indicator_of_unit_of_time_range,
            tr_for_opt,
        )
    });
    let fmt_step = |opt: Option<i64>| -> StepValue {
        match opt {
            None => StepValue::Unavailable,
            Some(v) if step_unit == 1 => StepValue::Int(v),
            Some(v) => {
                let abbr = step_unit_abbrev(step_unit);
                if abbr.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                    StepValue::Text(format!("{v}x{abbr}"))
                } else {
                    StepValue::Text(format!("{v}{abbr}"))
                }
            }
        }
    };

    let (start_step, end_step, validity_date, validity_time) = if is_statistical_pdt(pdt) {
        let nr = f.time_ranges.len();
        if nr == 1 || nr == 2 {
            let tr_last = &f.time_ranges[nr - 1];
            let start = convert_step_units(
                f.forecast_time,
                f.indicator_of_unit_of_time_range,
                step_unit,
            );
            let end = match start {
                Some(s) => {
                    if nr == 1 {
                        if tr_last.type_of_time_increment == 1 && mtg2_switch == 0 {
                            Some(s) // ECC-1734
                        } else {
                            convert_step_units(
                                tr_last.length_of_time_range,
                                tr_last.indicator_of_unit_for_time_range,
                                step_unit,
                            )
                            .and_then(|len_u| s.checked_add(len_u))
                        }
                    } else if mtg2_switch != 0 {
                        let mut max_len_u: Option<i64> = None;
                        for r in &f.time_ranges {
                            if let Some(len_u) = convert_step_units(
                                r.length_of_time_range,
                                r.indicator_of_unit_for_time_range,
                                step_unit,
                            ) {
                                max_len_u = Some(match max_len_u {
                                    Some(prev) => prev.max(len_u),
                                    None => len_u,
                                });
                            }
                        }
                        max_len_u.and_then(|len_u| s.checked_add(len_u))
                    } else {
                        // Multiple time ranges pre-MTG2: first entry with typeOfTimeIncrement == 2 (`G2EndStep.cc:240-250`)
                        match f.time_ranges.iter().find(|r| r.type_of_time_increment == 2) {
                            Some(r) => convert_step_units(
                                r.length_of_time_range,
                                r.indicator_of_unit_for_time_range,
                                step_unit,
                            )
                            .and_then(|len_u| s.checked_add(len_u)),
                            None => Some(s),
                        }
                    }
                }
                None => None,
            };
            let (vd, vt) =
                if let Some((ey, em, ed, eh, emin, _esec)) = f.end_of_overall_time_interval {
                    if ey > 0 {
                        (ey * 10_000 + em * 100 + ed, eh * 100 + emin)
                    } else if let Some(e) = end {
                        compute_validity_datetime(data_date, data_time, e, step_unit)
                    } else {
                        (data_date, data_time)
                    }
                } else if let Some(e) = end {
                    compute_validity_datetime(data_date, data_time, e, step_unit)
                } else {
                    (data_date, data_time)
                };
            (fmt_step(start), fmt_step(end), vd, vt)
        } else {
            (
                StepValue::Unavailable,
                StepValue::Unavailable,
                data_date,
                data_time,
            )
        }
    } else {
        let s = convert_step_units(
            f.forecast_time,
            f.indicator_of_unit_of_time_range,
            step_unit,
        );
        let (vd, vt) = match s {
            Some(sv) => compute_validity_datetime(data_date, data_time, sv, step_unit),
            None => (data_date, data_time),
        };
        let sv = fmt_step(s);
        (sv.clone(), sv, vd, vt)
    };

    let data_type = f
        .mars_type
        .and_then(|mt| reg.mars_type(mt))
        .or_else(|| reg.grib2_data_type(f.type_of_processed_data))
        .unwrap_or("missing")
        .to_string();

    let grid_definition_description = reg
        .grib2_grid_desc(f.tables_version, f.grid_definition_template_number)
        .unwrap_or("unknown")
        .to_string();

    ResolvedMetadata {
        edition: 2,
        centre: centre_str.to_string(),
        centre_description: centre_desc.to_string(),
        sub_centre: f.sub_centre,
        param_id: concepts.param_id,
        short_name: concepts.short_name.clone(),
        name: concepts.name.clone(),
        units: concepts.units.clone(),
        cf_name: concepts.cf_name.clone(),
        cf_var_name: concepts.cf_var_name.clone(),
        type_of_level: concepts.type_of_level.clone(),
        level,
        step_units: step_unit,
        step_type: concepts.step_type.clone(),
        data_date,
        data_time,
        start_step,
        end_step,
        validity_date,
        validity_time,
        data_type,
        grid_definition_description,
        mtg2_switch,
        dataset_for_local: dataset_for_local.to_string(),
        discipline: Some(f.discipline),
        parameter_category: Some(f.parameter_category),
        parameter_number: Some(f.parameter_number),
        indicator_of_parameter: None,
        product_definition_template_number: Some(f.product_definition_template_number),
        type_of_first_fixed_surface: f.type_of_first_fixed_surface,
        type_of_second_fixed_surface: f.type_of_second_fixed_surface,
        constituent_type: f.constituent_type,
        aerosol_type: f.aerosol_type,
        unstructured_grid_type: concepts.unstructured_grid_type.clone(),
        unstructured_grid_subtype: concepts.unstructured_grid_subtype.clone(),
        grid_name: concepts.grid_name.clone(),
    }
}

fn eval_g2_param_chain<'a>(
    reg: &'a Registry,
    scopes: &[&str],
    ecmf_scopes: &[&str],
    kind: ConceptKind,
    mode_mask: ModeMask,
    f: &Grib2Fields,
    ctx: &dyn FieldLookup,
) -> Option<&'a str> {
    if let Some(v) = reg.eval_grib2_param_layers(
        scopes,
        kind,
        mode_mask,
        f.discipline,
        f.parameter_category,
        f.parameter_number,
        ctx,
    ) {
        return Some(v);
    }
    if let Some(v) = reg.eval_grib2_param_layers(
        ecmf_scopes,
        kind,
        mode_mask,
        f.discipline,
        f.parameter_category,
        f.parameter_number,
        ctx,
    ) {
        return Some(v);
    }
    reg.eval_grib2_param_layers(
        ecmf_scopes,
        kind,
        MODE_LEGACY,
        f.discipline,
        f.parameter_category,
        f.parameter_number,
        ctx,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::Instant;

    #[test]
    fn test_global_registry_inflate_fast() {
        let reg = Registry::global();
        let info = reg.info();
        assert_eq!(info.eccodes_version, "2.51.0");
        let max_inflate_ms = if cfg!(debug_assertions) { 750.0 } else { 25.0 };
        assert!(
            info.inflate_ms < max_inflate_ms,
            "inflate took {} ms (limit {} ms)",
            info.inflate_ms,
            max_inflate_ms
        );
        assert!(
            info.estimated_heap_bytes < 5 * 1024 * 1024,
            "estimated heap {} bytes exceeds 5 MiB",
            info.estimated_heap_bytes
        );
        assert!(info.unique_predicates > 10_000);
        println!(
            "Registry::global() inflate={:.2} ms, heap={:.2} MiB, rules={}",
            info.inflate_ms,
            info.estimated_heap_bytes as f64 / (1024.0 * 1024.0),
            info.total_rule_entries
        );
    }

    #[test]
    fn test_grib2_2t_and_mtg2_switches() {
        let reg = Registry::global();
        // 2m temperature: discipline=0, category=0, number=0, surface=103, scaled=2, scale=0
        let mut f = Grib2Fields::default();
        f.centre = 98;
        f.sub_centre = 0;
        f.tables_version = 35;
        f.discipline = 0;
        f.parameter_category = 0;
        f.parameter_number = 0;
        f.type_of_first_fixed_surface = Some(103);
        f.scale_factor_of_first_fixed_surface = Some(0);
        f.scaled_value_of_first_fixed_surface = Some(2);
        f.type_of_second_fixed_surface = Some(255);
        let r = resolve_grib2(reg, &f);
        assert_eq!(r.short_name, "2t");
        assert_eq!(r.param_id, 167);
        assert_eq!(r.type_of_level, "heightAboveGround");
        assert_eq!(r.level, 2.0);
        assert_eq!(r.cf_var_name, "t2m");
        assert_eq!(r.mtg2_switch, 1);

        // Pre-MTG2 avgd (ECC-1734): subCentre=98, tablesVersion=33 -> MTG2Switch=0
        let mut avgd = Grib2Fields::default();
        avgd.centre = 98;
        avgd.sub_centre = 98;
        avgd.tables_version = 33;
        avgd.product_definition_template_number = 8;
        avgd.forecast_time = 6;
        avgd.time_ranges.push(Grib2TimeRangeSpec {
            type_of_statistical_processing: 0,
            type_of_time_increment: 1,
            indicator_of_unit_for_time_range: 1,
            length_of_time_range: 24,
            indicator_of_unit_for_time_increment: 255,
            time_increment: 0,
        });
        let r_avgd = resolve_grib2(reg, &avgd);
        assert_eq!(r_avgd.mtg2_switch, 0);
        assert_eq!(r_avgd.step_type, "avgd");
        assert_eq!(r_avgd.end_step, StepValue::Int(6));

        // Post-MTG2 chemsplit (MTG2Switch=2): marsClass=19 ('mc'), tablesVersion=35
        let mut chem = Grib2Fields::default();
        chem.centre = 98;
        chem.sub_centre = 98;
        chem.tables_version = 35;
        chem.mars_class = Some(19);
        chem.product_definition_template_number = 40;
        let r_chem = resolve_grib2(reg, &chem);
        assert_eq!(r_chem.mtg2_switch, 2);
    }

    #[test]
    fn test_overlay_definitions_path() {
        let base_dir =
            std::env::temp_dir().join(format!("gribx_overlay_test_{}", std::process::id()));
        let g2_local = base_dir.join("grib2/localConcepts/ecmf");
        fs::create_dir_all(&g2_local).unwrap();
        fs::write(
            g2_local.join("shortName.def"),
            "'custom2t' = { discipline = 0; parameterCategory = 0; parameterNumber = 0; typeOfFirstFixedSurface = 103; scaleFactorOfFirstFixedSurface = 0; scaledValueOfFirstFixedSurface = 2; typeOfSecondFixedSurface = 255; }\n",
        )
        .unwrap();

        // Warm global first so overlay timing measures only overlay parsing & attachment.
        let base = Registry::global();
        let t0 = Instant::now();
        let reg = base.with_overlay_paths(&[base_dir.clone()]).unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let max_overlay_ms = if cfg!(debug_assertions) { 50.0 } else { 5.0 };
        assert!(
            elapsed_ms < max_overlay_ms,
            "overlay load took {elapsed_ms} ms"
        );

        let mut f = Grib2Fields::default();
        f.centre = 98;
        f.tables_version = 35;
        f.discipline = 0;
        f.parameter_category = 0;
        f.parameter_number = 0;
        f.type_of_first_fixed_surface = Some(103);
        f.scale_factor_of_first_fixed_surface = Some(0);
        f.scaled_value_of_first_fixed_surface = Some(2);
        f.type_of_second_fixed_surface = Some(255);
        let r = resolve_grib2(&reg, &f);
        assert_eq!(r.short_name, "custom2t");

        let custom_spec = reg
            .lookup_grib2_param(Some("custom2t"), None, Some("heightAboveGround"))
            .expect("overlay reverse lookup should succeed");
        assert_eq!(
            (
                custom_spec.discipline,
                custom_spec.parameter_category,
                custom_spec.parameter_number
            ),
            (0, 0, 0)
        );
        // Embedded fallback still works when overlay does not define the variable.
        let std_spec = reg
            .lookup_grib2_param(Some("tp"), None, Some("surface"))
            .expect("embedded fallback lookup should succeed");
        assert_eq!((std_spec.discipline, std_spec.parameter_category), (0, 1));

        let _ = fs::remove_file(g2_local.join("shortName.def"));
        let _ = fs::remove_dir(&g2_local);
        let _ = fs::remove_dir(base_dir.join("grib2/localConcepts"));
        let _ = fs::remove_dir(base_dir.join("grib2"));
        let _ = fs::remove_dir(&base_dir);
    }

    #[test]
    fn test_lookup_grib2_param_roundtrip() {
        let reg = Registry::global();
        let cases: &[(&str, Option<&str>, Option<(u8, i64)>, bool)] = &[
            ("t", Some("isobaricInhPa"), Some((100, 50000)), false),
            ("u", Some("isobaricInhPa"), Some((100, 50000)), false),
            ("v", Some("isobaricInhPa"), Some((100, 50000)), false),
            ("q", Some("isobaricInhPa"), Some((100, 50000)), false),
            ("z", Some("isobaricInhPa"), Some((100, 50000)), false),
            ("gh", Some("isobaricInhPa"), Some((100, 50000)), false),
            ("sp", Some("surface"), Some((1, 0)), false),
            ("msl", Some("meanSea"), Some((101, 0)), false),
            ("r", Some("isobaricInhPa"), Some((100, 50000)), false),
            ("w", Some("isobaricInhPa"), Some((100, 50000)), false),
            ("vo", Some("isobaricInhPa"), Some((100, 50000)), false),
            ("d", Some("isobaricInhPa"), Some((100, 50000)), false),
            ("2t", Some("heightAboveGround"), Some((103, 2)), false),
            ("10u", Some("heightAboveGround"), Some((103, 10)), false),
            ("10v", Some("heightAboveGround"), Some((103, 10)), false),
            ("tp", Some("surface"), Some((1, 0)), true),
        ];
        for &(sn, tol, surf, is_accum) in cases {
            let spec = reg
                .lookup_grib2_param(Some(sn), None, tol)
                .unwrap_or_else(|| panic!("lookup failed for {sn} ({tol:?})"));
            let mut f = Grib2Fields::default();
            f.centre = 98;
            f.tables_version = 31;
            f.discipline = spec.discipline as i64;
            f.parameter_category = spec.parameter_category as i64;
            f.parameter_number = spec.parameter_number as i64;
            if let Some((t1, v1)) = surf {
                f.type_of_first_fixed_surface = Some(t1 as i64);
                f.scale_factor_of_first_fixed_surface = Some(0);
                f.scaled_value_of_first_fixed_surface = Some(v1);
                f.type_of_second_fixed_surface = Some(255);
            }
            if is_accum {
                f.product_definition_template_number = 8;
                f.time_ranges.push(Grib2TimeRangeSpec {
                    type_of_statistical_processing: 1,
                    type_of_time_increment: 2,
                    indicator_of_unit_for_time_range: 1,
                    length_of_time_range: 6,
                    indicator_of_unit_for_time_increment: 255,
                    time_increment: 0,
                });
            }
            let r = resolve_grib2(reg, &f);
            println!(
                "{sn}: ({}, {}, {}) -> shortName={}, paramId={}",
                spec.discipline,
                spec.parameter_category,
                spec.parameter_number,
                r.short_name,
                r.param_id
            );
            assert_eq!(r.short_name, sn, "roundtrip mismatch for {sn}");
        }
    }

    #[test]
    fn test_statistical_end_step_overflow_does_not_panic() {
        let reg = Registry::global();
        let mut f = Grib2Fields::default();
        f.product_definition_template_number = 8;
        f.indicator_of_unit_of_time_range = 1;
        f.forecast_time = i64::MAX - 10;
        f.step_units = Some(1);
        f.time_ranges.push(Grib2TimeRangeSpec {
            type_of_statistical_processing: 1,
            type_of_time_increment: 2,
            indicator_of_unit_for_time_range: 1,
            length_of_time_range: 100,
            indicator_of_unit_for_time_increment: 255,
            time_increment: 0,
        });
        let r = resolve_grib2(reg, &f);
        assert_eq!(r.end_step, crate::StepValue::Unavailable);
    }

    #[test]
    fn grib1_unmatched_param_and_grib2_nr2_and_step_units_parity() {
        let reg = Registry::global();

        // 1. GRIB1 unmatched parameters must resolve to "unknown", never "~" or "p0"
        for (centre, tv, iop) in [(98, 172, 48), (98, 128, 61), (7, 2, 58)] {
            let mut g1 = Grib1Fields::default();
            g1.centre = centre;
            g1.table2_version = tv;
            g1.indicator_of_parameter = iop;
            g1.indicator_of_type_of_level = 1;
            g1.level = Some(0);
            g1.century = 21;
            g1.year_of_century = 24;
            g1.month = 1;
            g1.day = 1;
            let r = resolve_grib1(reg, &g1);
            assert_eq!(r.param_id, 0);
            assert_eq!(r.short_name, "unknown");
            assert_eq!(r.name, "unknown");
            assert_eq!(r.units, "unknown");
            assert_eq!(r.cf_name, "unknown");
            assert_eq!(r.cf_var_name, "unknown");
        }

        // 2. nr == 2 statistical stepType uses last time range and MTG2 endStep uses max length
        let cases: &[(i64, [i64; 2], [i64; 2], i64, [i64; 2], &str, i64)] = &[
            (20, [0, 1], [1, 2], 0, [6, 12], "accum", 12),
            (20, [1, 0], [2, 1], 0, [6, 12], "avgd", 6),
            (20, [0, 0], [1, 2], 0, [6, 12], "avg", 12),
            (20, [0, 0], [2, 1], 0, [6, 12], "avgd", 6),
            (34, [0, 1], [2, 2], 0, [6, 12], "accum", 12),
            (34, [0, 1], [1, 2], 0, [12, 6], "accum", 12),
            (34, [0, 1], [1, 1], 3, [6, 18], "accum", 21),
        ];
        for &(tv, procs, ttis, ft, lens, exp_st, exp_end) in cases {
            let mut f = Grib2Fields::default();
            f.centre = 98;
            f.sub_centre = 98;
            f.tables_version = tv;
            f.product_definition_template_number = 8;
            f.forecast_time = ft;
            for i in 0..2 {
                f.time_ranges.push(Grib2TimeRangeSpec {
                    type_of_statistical_processing: procs[i],
                    type_of_time_increment: ttis[i],
                    indicator_of_unit_for_time_range: 1,
                    length_of_time_range: lens[i],
                    indicator_of_unit_for_time_increment: 255,
                    time_increment: 0,
                });
            }
            let r = resolve_grib2(reg, &f);
            assert_eq!(
                r.step_type, exp_st,
                "tv={tv} procs={procs:?} ttis={ttis:?} lens={lens:?}"
            );
            assert_eq!(
                r.end_step,
                StepValue::Int(exp_end),
                "tv={tv} procs={procs:?} ttis={ttis:?} lens={lens:?}"
            );
        }

        // 3. Multi-character stepUnits (10=3h, 11=6h, 14=15m, 15=30m) use '{v}x{abbr}'
        for (su, ft_s, exp) in [
            (10, 21_600, "2x3h"),
            (11, 21_600, "1x6h"),
            (12, 21_600, "0x12h"),
            (14, 21_600, "24x15m"),
            (15, 21_600, "12x30m"),
        ] {
            let mut f = Grib2Fields::default();
            f.indicator_of_unit_of_time_range = 13;
            f.forecast_time = ft_s;
            f.step_units = Some(su);
            let r = resolve_grib2(reg, &f);
            assert_eq!(r.start_step, StepValue::Text(exp.to_string()));
            assert_eq!(r.end_step, StepValue::Text(exp.to_string()));
        }

        // 4. Concept fields: CAMS PM2.5 (missing 2nd size), AOD550 (missing 2nd wl), vions, GDT 101 tlat, sat 32
        let mut pm25 = Grib2Fields::default();
        pm25.centre = 98;
        pm25.tables_version = 34;
        pm25.product_definition_template_number = 44;
        pm25.discipline = 0;
        pm25.parameter_category = 20;
        pm25.parameter_number = 0;
        pm25.aerosol_type = Some(62026);
        pm25.constituent_type = Some(62026);
        pm25.type_of_first_fixed_surface = Some(1);
        pm25.type_of_second_fixed_surface = Some(255);
        pm25.extra_ints.push(("typeOfSizeInterval".into(), 5));
        pm25.extra_ints.push(("scaleFactorOfFirstSize".into(), 7));
        pm25.extra_ints.push(("scaledValueOfFirstSize".into(), 25));
        pm25.extra_missing.push("scaleFactorOfSecondSize".into());
        pm25.extra_missing.push("scaledValueOfSecondSize".into());
        let r_pm25 = resolve_grib2(reg, &pm25);
        assert_eq!(
            (r_pm25.short_name.as_str(), r_pm25.param_id),
            ("pm2p5", 210073)
        );

        let mut g101 = Grib2Fields::default();
        g101.centre = 98;
        g101.tables_version = 34;
        g101.grid_definition_template_number = 101;
        g101.discipline = 0;
        g101.parameter_category = 191;
        g101.parameter_number = 1;
        g101.extra_ints.push(("numberOfGridUsed".into(), 12));
        g101.extra_ints.push(("numberOfGridInReference".into(), 1));
        let r_g101 = resolve_grib2(reg, &g101);
        assert_eq!(
            (r_g101.short_name.as_str(), r_g101.param_id),
            ("tlat", 250003)
        );
    }

    #[test]
    fn g2_isobaric_fractional_hpa_and_pa_boundary() {
        assert_eq!(
            compute_g2_surface_level(Some(100), Some(0), Some(200), 0),
            (2.0, "hPa")
        );
        assert_eq!(
            compute_g2_surface_level(Some(100), Some(0), Some(250), 0),
            (2.5, "hPa")
        );
        assert_eq!(
            compute_g2_surface_level(Some(100), Some(0), Some(125), 0),
            (1.25, "hPa")
        );
        assert_eq!(
            compute_g2_surface_level(Some(100), Some(1), Some(2505), 0),
            (2.505, "hPa")
        );
        assert_eq!(
            compute_g2_surface_level(Some(100), Some(0), Some(50), 0),
            (50.0, "Pa")
        );
        assert_eq!(
            compute_g2_surface_level(Some(100), Some(0), Some(0), 0),
            (0.0, "Pa")
        );
        assert_eq!(
            compute_g2_surface_level(Some(100), Some(0), Some(100), 0),
            (1.0, "hPa")
        );
        assert_eq!(
            compute_g2_surface_level(Some(100), Some(0), Some(50000), 0),
            (500.0, "hPa")
        );

        let reg = Registry::global();
        let make_isobaric = |val: i64| {
            let mut f = Grib2Fields::default();
            f.centre = 98;
            f.tables_version = 31;
            f.discipline = 0;
            f.parameter_category = 0;
            f.parameter_number = 0;
            f.type_of_first_fixed_surface = Some(100);
            f.scale_factor_of_first_fixed_surface = Some(0);
            f.scaled_value_of_first_fixed_surface = Some(val);
            f.type_of_second_fixed_surface = Some(255);
            resolve_grib2(reg, &f)
        };

        let r200 = make_isobaric(200);
        assert_eq!(r200.type_of_level, "isobaricInhPa");
        assert_eq!(r200.level, 2.0);

        let r250 = make_isobaric(250);
        assert_eq!(r250.type_of_level, "isobaricInhPa");
        assert_eq!(r250.level, 2.5);

        let r50 = make_isobaric(50);
        assert_eq!(r50.type_of_level, "isobaricInPa");
        assert_eq!(r50.level, 50.0);
    }

    #[test]
    fn unstructured_grid_concepts_and_pdt_accessor_parity() {
        let reg = Registry::global();
        assert_eq!(reg.info().eccodes_version, "2.51.0");

        let mut f = Grib2Fields::default();
        f.centre = 98;
        f.grid_definition_template_number = 101;
        f.extra_ints.push(("numberOfGridUsed".into(), 5));
        f.extra_ints.push(("numberOfGridInReference".into(), 1));
        let r = resolve_grib2(reg, &f);
        assert_eq!(r.unstructured_grid_type.as_deref(), Some("eORCA1"));
        assert_eq!(r.unstructured_grid_subtype.as_deref(), Some("T"));
        assert_eq!(r.grid_name.as_deref(), Some("eORCA1_T"));

        f.extra_ints.clear();
        f.extra_ints.push(("numberOfGridUsed".into(), 0));
        f.extra_ints.push(("numberOfGridInReference".into(), 0));
        let r_undef = resolve_grib2(reg, &f);
        assert_eq!(r_undef.grid_name.as_deref(), Some("undefined"));

        f.centre = 78;
        let r_dwd = resolve_grib2(reg, &f);
        assert_eq!(r_dwd.grid_name, None);

        assert_eq!(is_pdt_chemical(40), 1);
        assert_eq!(is_pdt_chemical(43), 1);
        assert_eq!(is_pdt_chemical(210), 0);
        assert_eq!(is_pdt_probability(5), 1);
        assert_eq!(is_pdt_probability(112), 1);
        assert_eq!(is_pdt_probability(131), 1);
        assert_eq!(is_pdt_referenceperiod_probability(112), 1);
        assert_eq!(is_pdt_referenceperiod_probability(131), 1);
        assert_eq!(is_pdt_referenceperiod_probability(5), 0);
        assert_eq!(is_pdt_referenceperiod(105), 1);
        assert_eq!(is_pdt_referenceperiod(112), 1);
        assert_eq!(is_pdt_referenceperiod(123), 1);
        assert_eq!(is_pdt_referenceperiod(128), 1);
        assert_eq!(is_pdt_referenceperiod(136), 1);
        assert_eq!(is_pdt_referenceperiod(108), 0);
        assert_eq!(is_pdt_referenceperiod(111), 0);
        for pdt in [103, 104, 139, 140, 144, 145] {
            assert_eq!(is_pdt_wave_period_range(pdt), 1, "pdt {pdt}");
        }
        assert!(is_statistical_pdt(213));
        assert!(!is_statistical_pdt(1002));
        assert!(!is_statistical_pdt(1101));
    }

    #[test]
    fn atmosphere_entire_atmosphere_and_bottom_aliased_layers() {
        use crate::loader::{
            dual_valueless_grib2_surfaces, grib2_surface_to_type_of_level,
            grib2_surfaces_to_type_of_level, type_of_level_to_grib2_surface,
        };

        assert_eq!(
            type_of_level_to_grib2_surface("atmosphere"),
            Some((10, 1.0))
        );
        assert_eq!(type_of_level_to_grib2_surface("entireAtmosphere"), None);
        assert_eq!(grib2_surface_to_type_of_level(10), Some("atmosphere"));
        assert_eq!(
            dual_valueless_grib2_surfaces("entireAtmosphere"),
            Some((1, 8))
        );
        assert_eq!(
            grib2_surfaces_to_type_of_level(1, Some(8)),
            Some("entireAtmosphere")
        );
        assert_eq!(
            grib2_surfaces_to_type_of_level(10, Some(255)),
            Some("atmosphere")
        );

        let reg = Registry::global();
        let tcc_spec = reg
            .lookup_grib2_param(Some("tcc"), None, Some("entireAtmosphere"))
            .expect("tcc on entireAtmosphere must resolve");
        assert_eq!(
            (
                tcc_spec.discipline,
                tcc_spec.parameter_category,
                tcc_spec.parameter_number
            ),
            (0, 6, 1)
        );

        let mut atmo = Grib2Fields::default();
        atmo.centre = 98;
        atmo.tables_version = 35;
        atmo.type_of_first_fixed_surface = Some(10);
        atmo.type_of_second_fixed_surface = Some(255);
        let r_atmo = resolve_grib2(reg, &atmo);
        assert_eq!(r_atmo.type_of_level, "atmosphere");
        assert_eq!(r_atmo.level, 0.0);

        let mut entire = Grib2Fields::default();
        entire.centre = 98;
        entire.tables_version = 35;
        entire.type_of_first_fixed_surface = Some(1);
        entire.type_of_second_fixed_surface = Some(8);
        let r_entire = resolve_grib2(reg, &entire);
        assert_eq!(r_entire.type_of_level, "entireAtmosphere");
        assert_eq!(r_entire.level, 0.0);

        for (code, expected_tol) in [
            (114, "snowLayer"),
            (151, "soilLayer"),
            (152, "seaIceLayer"),
            (168, "oceanModelLayer"),
        ] {
            let mut layer = Grib2Fields::default();
            layer.centre = 98;
            layer.tables_version = 35;
            layer.type_of_first_fixed_surface = Some(code);
            layer.scale_factor_of_first_fixed_surface = Some(0);
            layer.scaled_value_of_first_fixed_surface = Some(1);
            layer.type_of_second_fixed_surface = Some(code);
            layer.scale_factor_of_second_fixed_surface = Some(0);
            layer.scaled_value_of_second_fixed_surface = Some(5);
            let r_layer = resolve_grib2(reg, &layer);
            assert_eq!(r_layer.type_of_level, expected_tol);
            assert_eq!(r_layer.level, 5.0);
        }

        // Non-aliased dual surface (106 depthBelowLandLayer) keeps first surface as level.
        let mut soil = Grib2Fields::default();
        soil.centre = 98;
        soil.tables_version = 35;
        soil.type_of_first_fixed_surface = Some(106);
        soil.scale_factor_of_first_fixed_surface = Some(2);
        soil.scaled_value_of_first_fixed_surface = Some(7);
        soil.type_of_second_fixed_surface = Some(106);
        soil.scale_factor_of_second_fixed_surface = Some(2);
        soil.scaled_value_of_second_fixed_surface = Some(28);
        let r_soil = resolve_grib2(reg, &soil);
        assert_eq!(r_soil.type_of_level, "depthBelowLandLayer");
        assert!((r_soil.level - 0.07).abs() < 1e-12);
    }

    #[test]
    fn exported_stat_proc_and_dataset_for_local_helpers() {
        assert_eq!(stat_proc_code_to_step_type(0), Some("avg"));
        assert_eq!(stat_proc_code_to_step_type(11), Some("sum"));
        assert_eq!(stat_proc_code_to_step_type(100), Some("severity"));
        assert_eq!(stat_proc_code_to_step_type(101), Some("mode"));
        assert_eq!(stat_proc_code_to_step_type(102), Some("index"));
        assert_eq!(stat_proc_code_to_step_type(255), Some("instant"));
        assert_eq!(stat_proc_code_to_step_type(99), None);
        assert_eq!(stat_proc_to_step_type(0, 0, 1), "avgd");
        assert_eq!(stat_proc_to_step_type(100, 0, 2), "severity");
        assert_eq!(stat_proc_to_step_type(99, 0, 2), "99");

        let mut f = Grib2Fields::default();
        f.production_status = 12;
        f.generation = Some(1);
        assert_eq!(compute_dataset_for_local(&f), "destinegen1");
        f.generation = Some(2);
        assert_eq!(compute_dataset_for_local(&f), "destine");
        f.production_status = 0;
        f.mars_class = Some(40);
        assert_eq!(compute_dataset_for_local(&f), "era6");
    }

    fn assert_resolved_eq(a: &ResolvedMetadata, b: &ResolvedMetadata) {
        assert_eq!(a.edition, b.edition);
        assert_eq!(a.centre, b.centre);
        assert_eq!(a.centre_description, b.centre_description);
        assert_eq!(a.sub_centre, b.sub_centre);
        assert_eq!(a.param_id, b.param_id);
        assert_eq!(a.short_name, b.short_name);
        assert_eq!(a.name, b.name);
        assert_eq!(a.units, b.units);
        assert_eq!(a.cf_name, b.cf_name);
        assert_eq!(a.cf_var_name, b.cf_var_name);
        assert_eq!(a.type_of_level, b.type_of_level);
        assert!((a.level - b.level).abs() < 1e-12);
        assert_eq!(a.step_units, b.step_units);
        assert_eq!(a.step_type, b.step_type);
        assert_eq!(a.data_date, b.data_date);
        assert_eq!(a.data_time, b.data_time);
        assert_eq!(a.start_step, b.start_step);
        assert_eq!(a.end_step, b.end_step);
        assert_eq!(a.validity_date, b.validity_date);
        assert_eq!(a.validity_time, b.validity_time);
        assert_eq!(a.data_type, b.data_type);
        assert_eq!(a.grid_definition_description, b.grid_definition_description);
        assert_eq!(a.mtg2_switch, b.mtg2_switch);
        assert_eq!(a.dataset_for_local, b.dataset_for_local);
        assert_eq!(a.unstructured_grid_type, b.unstructured_grid_type);
        assert_eq!(a.unstructured_grid_subtype, b.unstructured_grid_subtype);
        assert_eq!(a.grid_name, b.grid_name);
    }

    #[test]
    fn concept_cache_grib2_hits_across_timestamps_and_matches_uncached() {
        let reg = Registry::global();
        let mut cache = ConceptCache::new();
        let initial_cap = cache.field_map_capacity();
        assert!(initial_cap >= 64);

        // Two GRIB2 2m temperature messages with identical parameter/level fields
        // but different reference timestamps and forecast steps.
        let mut m1 = Grib2Fields::default();
        m1.centre = 98;
        m1.tables_version = 34;
        m1.discipline = 0;
        m1.parameter_category = 0;
        m1.parameter_number = 0;
        m1.type_of_first_fixed_surface = Some(103);
        m1.scale_factor_of_first_fixed_surface = Some(0);
        m1.scaled_value_of_first_fixed_surface = Some(2);
        m1.type_of_second_fixed_surface = Some(255);
        m1.year = 2025;
        m1.month = 1;
        m1.day = 15;
        m1.hour = 0;
        m1.minute = 0;
        m1.forecast_time = 6;

        let mut m2 = m1.clone();
        m2.year = 2025;
        m2.month = 6;
        m2.day = 20;
        m2.hour = 12;
        m2.minute = 30;
        m2.forecast_time = 24;

        let r1 = cache.resolve_grib2(reg, &m1);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 0);

        let r2 = cache.resolve_grib2(reg, &m2);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 1);

        // Identical concept outputs, distinct timestamps/steps, and exact uncached parity.
        assert_eq!(r1.short_name, "2t");
        assert_eq!(r1.param_id, r2.param_id);
        assert_eq!(r1.short_name, r2.short_name);
        assert_eq!(r1.name, r2.name);
        assert_eq!(r1.units, r2.units);
        assert_eq!(r1.cf_name, r2.cf_name);
        assert_eq!(r1.cf_var_name, r2.cf_var_name);
        assert_eq!(r1.type_of_level, r2.type_of_level);
        assert_eq!(r1.step_type, r2.step_type);
        assert_eq!(r1.mtg2_switch, r2.mtg2_switch);
        assert_ne!(r1.data_date, r2.data_date);
        assert_ne!(r1.start_step, r2.start_step);
        assert_resolved_eq(&r1, &resolve_grib2(reg, &m1));
        assert_resolved_eq(&r2, &resolve_grib2(reg, &m2));

        // Statistical PDT with different end_of_overall_time_interval shares cache hit.
        let mut s1 = m1.clone();
        s1.product_definition_template_number = 8;
        s1.time_ranges = vec![Grib2TimeRangeSpec {
            type_of_statistical_processing: 0,
            type_of_time_increment: 2,
            indicator_of_unit_for_time_range: 1,
            length_of_time_range: 6,
            indicator_of_unit_for_time_increment: 1,
            time_increment: 0,
        }];
        s1.end_of_overall_time_interval = Some((2025, 1, 15, 12, 0, 0));
        let mut s2 = s1.clone();
        s2.forecast_time = 12;
        s2.end_of_overall_time_interval = Some((2025, 1, 15, 18, 0, 0));

        let rs1 = cache.resolve_grib2(reg, &s1);
        let rs2 = cache.resolve_grib2(reg, &s2);
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hits(), 2);
        assert_eq!(rs1.validity_time, 1200);
        assert_eq!(rs2.validity_time, 1800);
        assert_resolved_eq(&rs1, &resolve_grib2(reg, &s1));
        assert_resolved_eq(&rs2, &resolve_grib2(reg, &s2));

        // Changing prefer_local_concepts or extra_ints causes a cache miss.
        let mut m3 = m1.clone();
        m3.prefer_local_concepts = true;
        let r3 = cache.resolve_grib2(reg, &m3);
        assert_eq!(cache.misses(), 3);
        assert_resolved_eq(&r3, &resolve_grib2(reg, &m3));

        let mut m4 = m1.clone();
        m4.grid_definition_template_number = 101;
        m4.extra_ints.push(("numberOfGridUsed".into(), 5));
        m4.extra_ints.push(("numberOfGridInReference".into(), 1));
        let r4 = cache.resolve_grib2(reg, &m4);
        assert_eq!(cache.misses(), 4);
        assert_eq!(r4.grid_name.as_deref(), Some("eORCA1_T"));
        assert_resolved_eq(&r4, &resolve_grib2(reg, &m4));
        assert!(cache.field_map_capacity() >= initial_cap);
    }

    #[test]
    fn concept_cache_grib1_hits_across_dates_and_steps_and_matches_uncached() {
        let reg = Registry::global();
        let mut cache = ConceptCache::new();

        let g1_a = Grib1Fields {
            table2_version: 128,
            centre: 98,
            indicator_of_parameter: 167, // 2t
            indicator_of_type_of_level: 1,
            level: Some(0),
            year_of_century: 24,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            unit_of_time_range: 1,
            p1: 0,
            p2: 0,
            time_range_indicator: 0,
            century: 21,
            step_units: 1,
            ..Default::default()
        };
        let mut g1_b = g1_a.clone();
        g1_b.year_of_century = 25;
        g1_b.month = 7;
        g1_b.day = 4;
        g1_b.hour = 12;
        g1_b.p1 = 18;

        let ra = cache.resolve_grib1(reg, &g1_a);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 0);

        let rb = cache.resolve_grib1(reg, &g1_b);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 1);

        assert_eq!(ra.short_name, "2t");
        assert_eq!(ra.short_name, rb.short_name);
        assert_eq!(ra.param_id, rb.param_id);
        assert_ne!(ra.data_date, rb.data_date);
        assert_ne!(ra.start_step, rb.start_step);
        assert_resolved_eq(&ra, &resolve_grib1(reg, &g1_a));
        assert_resolved_eq(&rb, &resolve_grib1(reg, &g1_b));
    }

    #[test]
    fn concept_cache_avoids_aba_collision_when_registry_is_replaced_in_same_slot() {
        let mut cache = ConceptCache::new();
        let mut msg = Grib2Fields::default();
        msg.centre = 98;
        msg.tables_version = 34;
        msg.discipline = 0;
        msg.parameter_category = 0;
        msg.parameter_number = 0;
        msg.type_of_first_fixed_surface = Some(103);
        msg.scale_factor_of_first_fixed_surface = Some(0);
        msg.scaled_value_of_first_fixed_surface = Some(2);
        msg.type_of_second_fixed_surface = Some(255);

        let mut slot: Option<Registry> = Some(
            Registry::global()
                .with_overlay_paths(&[])
                .expect("empty overlay registry must build"),
        );
        let addr_before = std::ptr::from_ref(slot.as_ref().expect("slot occupied")) as usize;
        let id_before = slot.as_ref().expect("slot occupied").id();

        let first = cache.resolve_grib2(slot.as_ref().expect("slot occupied"), &msg);
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 0);

        // Drop and recreate a distinct Registry directly in the exact same stack slot.
        drop(slot.take());
        slot = Some(
            Registry::global()
                .with_overlay_paths(&[])
                .expect("second empty overlay registry must build"),
        );
        let reg_after = slot.as_ref().expect("slot reoccupied");
        let addr_after = std::ptr::from_ref(reg_after) as usize;
        assert_eq!(addr_before, addr_after);
        assert_ne!(id_before, reg_after.id());

        let second = cache.resolve_grib2(reg_after, &msg);
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.misses(), 2);
        assert_resolved_eq(&first, &second);
    }

    #[test]
    fn concept_cache_enforces_entry_cap_on_high_cardinality_scans() {
        let reg = Registry::global();
        let mut cache = ConceptCache::new();
        let mut msg = Grib2Fields::default();
        msg.centre = 98;
        msg.tables_version = 34;
        msg.discipline = 0;
        msg.parameter_category = 0;
        msg.parameter_number = 0;
        msg.type_of_first_fixed_surface = Some(100);
        msg.scale_factor_of_first_fixed_surface = Some(0);
        msg.type_of_second_fixed_surface = Some(255);

        let total_unique = MAX_CONCEPT_CACHE_ENTRIES + 512;
        for i in 0..total_unique {
            msg.scaled_value_of_first_fixed_surface = Some(i as i64);
            let _ = cache.resolve_grib2(reg, &msg);
            assert!(cache.len() <= MAX_CONCEPT_CACHE_ENTRIES);
        }
        assert_eq!(cache.misses(), total_unique);
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.len(), 512);
    }

    #[test]
    fn grib1_step_unit_fallback_maps_table4_subhour_and_second_units() {
        let reg = Registry::global();
        let make_msg = |unit_of_time_range: i64, p1: i64| -> Grib1Fields {
            Grib1Fields {
                century: 21,
                year_of_century: 26,
                month: 5,
                day: 1,
                hour: 0,
                minute: 0,
                unit_of_time_range,
                p1,
                p2: 0,
                time_range_indicator: 0,
                step_units: 1,
                ..Grib1Fields::default()
            }
        };

        // Table 4 code 13 (15m) -> stepUnits 14 (15m): p1=1 => step=1 (15m = 900s), validity 00:15
        let r13 = resolve_grib1(reg, &make_msg(13, 1));
        assert_eq!(r13.step_units, 14);
        assert_eq!(r13.start_step, StepValue::Int(1));
        assert_eq!(r13.end_step, StepValue::Int(1));
        assert_eq!(r13.validity_date, 20260501);
        assert_eq!(r13.validity_time, 15);

        // Table 4 code 14 (30m) -> stepUnits 15 (30m): p1=1 => step=1 (30m = 1800s), validity 00:30
        let r14 = resolve_grib1(reg, &make_msg(14, 1));
        assert_eq!(r14.step_units, 15);
        assert_eq!(r14.start_step, StepValue::Int(1));
        assert_eq!(r14.end_step, StepValue::Int(1));
        assert_eq!(r14.validity_date, 20260501);
        assert_eq!(r14.validity_time, 30);

        // Table 4 codes 15 and 254 (1s) -> stepUnits 13 (1s): p1=30 => step=30 (30s)
        for code in [15, 254] {
            let r_sec = resolve_grib1(reg, &make_msg(code, 30));
            assert_eq!(r_sec.step_units, 13);
            assert_eq!(r_sec.start_step, StepValue::Int(30));
            assert_eq!(r_sec.end_step, StepValue::Int(30));
            assert_eq!(r_sec.validity_date, 20260501);
            assert_eq!(r_sec.validity_time, 0);

            // Exact minute multiple still converts cleanly when representable
            let r_min = resolve_grib1(reg, &make_msg(code, 60));
            assert_eq!(r_min.step_units, 13);
            assert_eq!(r_min.start_step, StepValue::Int(60));
            assert_eq!(r_min.validity_time, 1);
        }
    }
}
