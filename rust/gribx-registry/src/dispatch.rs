//! Exact port of `ecCodes 2.50.0` metadata dispatch (`G2ConceptDir`, `MTG2Switch`, `parameters.def`, `G2Level`, `CfVarName`).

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
        format!("p{param_id}")
    } else {
        short_name.to_string()
    }
}

/// Exact port of `ecCodes` `grib1/section.1.def`.
pub fn resolve_grib1(reg: &Registry, f: &Grib1Fields) -> ResolvedMetadata {
    let (centre_str, centre_desc) = reg.centre(1, f.centre);
    let centre_for_table2 = if f.table2_version >= 128 {
        if f.centre != 98 && f.sub_centre == 98 {
            98
        } else {
            f.centre
        }
    } else {
        0
    };

    let mut ctx = FieldMap::new();
    ctx.insert_int("edition", 1);
    ctx.insert_int("table2Version", f.table2_version);
    ctx.insert_int("gribTablesVersionNo", f.table2_version);
    ctx.insert_code("centre", f.centre, centre_str);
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
    if let Some(mc) = f.mars_class {
        if let Some(abbrev) = reg.mars_class(mc) {
            ctx.insert_code("marsClass", mc, abbrev);
            ctx.insert_code("class", mc, abbrev);
        } else {
            ctx.insert_int("marsClass", mc);
        }
    }
    if let Some(mt) = f.mars_type {
        if let Some(abbrev) = reg.mars_type(mt) {
            ctx.insert_code("marsType", mt, abbrev);
            ctx.insert_code("type", mt, abbrev);
        } else {
            ctx.insert_int("marsType", mt);
        }
    }
    if let Some(ms) = f.mars_stream {
        if let Some(abbrev) = reg.mars_stream(ms) {
            ctx.insert_code("marsStream", ms, abbrev);
            ctx.insert_code("stream", ms, abbrev);
        } else {
            ctx.insert_int("marsStream", ms);
        }
    }
    for (k, v) in &f.extra_ints {
        ctx.insert_int(k.clone(), *v);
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
        eval_g1_with_ecmf(reg, &scopes, &ecmf_scopes, ConceptKind::TypeOfLevel, &ctx)
            .unwrap_or("unknown")
            .to_string();

    let step_type = reg
        .eval_concept_layers(1, &scopes, ConceptKind::StepType, MODE_MAIN, &ctx)
        .map(str::to_string)
        .unwrap_or_else(|| f.time_range_indicator.to_string());

    let param_id_str = eval_g1_param_with_ecmf(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::ParamId,
        f.table2_version,
        f.indicator_of_parameter,
        &ctx,
    );
    let param_id = param_id_str
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0);

    let table_fb = reg.grib1_param_fallback(
        centre_for_table2,
        f.table2_version,
        f.indicator_of_parameter,
    );

    let short_name = eval_g1_param_with_ecmf(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::ShortName,
        f.table2_version,
        f.indicator_of_parameter,
        &ctx,
    )
    .map(str::to_string)
    .unwrap_or_else(|| {
        table_fb
            .map(|(s, _, _)| s.to_string())
            .unwrap_or_else(|| "unknown".into())
    });

    let name = eval_g1_param_with_ecmf(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::Name,
        f.table2_version,
        f.indicator_of_parameter,
        &ctx,
    )
    .map(str::to_string)
    .unwrap_or_else(|| {
        table_fb
            .map(|(_, t, _)| t.to_string())
            .unwrap_or_else(|| "unknown".into())
    });

    let units = eval_g1_param_with_ecmf(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::Units,
        f.table2_version,
        f.indicator_of_parameter,
        &ctx,
    )
    .map(str::to_string)
    .unwrap_or_else(|| {
        table_fb
            .and_then(|(_, _, u)| u.map(str::to_string))
            .unwrap_or_else(|| "unknown".into())
    });

    let cf_name = eval_g1_param_with_ecmf(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::CfName,
        f.table2_version,
        f.indicator_of_parameter,
        &ctx,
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
        &ctx,
    )
    .map(str::to_string)
    .unwrap_or_else(|| default_cf_var_name(&short_name, param_id));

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
        &step_type,
    ) {
        Some((s, e)) => (StepValue::Int(s), StepValue::Int(e), step_unit),
        None => {
            // `G1StepRange.cc:206-210` falls back to unitOfTimeRange when unrepresentable in `h`.
            let fb_unit = if f.unit_of_time_range == 254 {
                15
            } else {
                f.unit_of_time_range
            };
            match grib1_steps(
                f.p1,
                f.p2,
                f.time_range_indicator,
                f.unit_of_time_range,
                fb_unit,
                &step_type,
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
        param_id,
        short_name,
        name,
        units,
        cf_name,
        cf_var_name,
        type_of_level,
        level,
        step_units: eff_step_unit,
        step_type,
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

/// Exact port of `ecCodes 2.50.0` `grib2/section.4.def:24-61` `datasetForLocal`.
fn compute_dataset_for_local(f: &Grib2Fields) -> &'static str {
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
    i64::from(matches!(pdt, 5 | 9))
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
            | 95
            | 97..=99
            | 105..=107
    )
}

fn stat_proc_to_step_type(code: i64, mtg2_switch: i64, type_of_time_increment: i64) -> String {
    if mtg2_switch == 0 && code == 0 && type_of_time_increment == 1 {
        return "avgd".into();
    }
    match code {
        255 => "instant".into(),
        0 => "avg".into(),
        1 => "accum".into(),
        2 => "max".into(),
        3 => "min".into(),
        4 => "diff".into(),
        5 => "rms".into(),
        6 => "sd".into(),
        7 => "cov".into(),
        8 => "sdiff".into(),
        9 => "ratio".into(),
        10 => "stdanom".into(),
        11 => "sum".into(),
        100 => "severity".into(),
        101 => "mode".into(),
        102 => "index".into(),
        other => other.to_string(),
    }
}

/// Exact port of `G2Level.cc:41-117`.
fn compute_g2_level(f: &Grib2Fields) -> (f64, &'static str) {
    let Some(type_first) = f.type_of_first_fixed_surface else {
        return (0.0, "hPa");
    };
    let Some(val_first) = f.scaled_value_of_first_fixed_surface else {
        return (0.0, "hPa");
    };
    let mut scale_first = f.scale_factor_of_first_fixed_surface;
    let mut v = val_first as f64;

    if let Some(mut sf) = scale_first {
        if type_first == 109 {
            let is_tigge = f.production_status == 4 || f.production_status == 5;
            sf -= if is_tigge { 6 } else { 9 };
        }
        while sf < 0 && v != 0.0 {
            v *= 10.0;
            sf += 1;
        }
        while sf > 0 && v != 0.0 {
            v /= 10.0;
            sf -= 1;
        }
        scale_first = Some(sf);
    }

    let mut pressure_units = "hPa";
    if type_first == 100 {
        let x = (v / 100.0) as i64;
        if scale_first == Some(0) && x == 0 {
            pressure_units = "Pa";
        } else {
            v = x as f64;
        }
    }
    (v, pressure_units)
}

/// Exact port of `ecCodes 2.50.0` `grib2` metadata resolution.
pub fn resolve_grib2(reg: &Registry, f: &Grib2Fields) -> ResolvedMetadata {
    let (centre_str, centre_desc) = reg.centre(2, f.centre);
    let dataset_for_local = compute_dataset_for_local(f);

    let (level, pressure_units) = compute_g2_level(f);

    let mut ctx = FieldMap::new();
    ctx.insert_int("edition", 2);
    ctx.insert_code("centre", f.centre, centre_str);
    ctx.insert_int("subCentre", f.sub_centre);
    ctx.insert_int("tablesVersion", f.tables_version);
    ctx.insert_int("localTablesVersion", f.local_tables_version);
    ctx.insert_int("productionStatusOfProcessedData", f.production_status);
    ctx.insert_int("typeOfProcessedData", f.type_of_processed_data);
    ctx.insert_int("discipline", f.discipline);
    ctx.insert_int("parameterCategory", f.parameter_category);
    ctx.insert_int("parameterNumber", f.parameter_number);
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
            ctx.insert_code("marsClass", mc, abbrev);
            ctx.insert_code("class", mc, abbrev);
        } else {
            ctx.insert_int("marsClass", mc);
        }
    }
    if let Some(mt) = f.mars_type {
        if let Some(abbrev) = reg.mars_type(mt) {
            ctx.insert_code("marsType", mt, abbrev);
            ctx.insert_code("type", mt, abbrev);
        } else {
            ctx.insert_int("marsType", mt);
        }
    }
    if let Some(ms) = f.mars_stream {
        if let Some(abbrev) = reg.mars_stream(ms) {
            ctx.insert_code("marsStream", ms, abbrev);
            ctx.insert_code("stream", ms, abbrev);
        } else {
            ctx.insert_int("marsStream", ms);
        }
    }
    if let Some(gen_val) = f.generation {
        ctx.insert_int("generation", gen_val);
    }
    if let Some(ct) = f.constituent_type {
        ctx.insert_int("constituentType", ct);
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
        ctx.insert_int(k.clone(), *v);
    }

    let pdt = f.product_definition_template_number;
    ctx.insert_int("is_chemical", is_pdt_chemical(pdt));
    ctx.insert_int("is_chemical_distfn", is_pdt_chemical_distfn(pdt));
    ctx.insert_int("is_chemical_srcsink", is_pdt_chemical_srcsink(pdt));
    ctx.insert_int("is_aerosol", is_pdt_aerosol(pdt));
    ctx.insert_int("is_aerosol_optical", is_pdt_aerosol_optical(pdt));
    ctx.insert_int("is_probability_fcst", is_pdt_probability(pdt));
    ctx.insert_int("is_wave_period_range", i64::from(pdt == 103));

    if f.time_ranges.len() == 1 {
        let tr = &f.time_ranges[0];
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
        .eval_concept_layers(2, &scopes, ConceptKind::Mtg2SwitchViaTv, MODE_MAIN, &ctx)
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
        .eval_concept_layers(2, &scopes, ConceptKind::Mtg2Switch, MODE_MAIN, &ctx)
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(mtg2_default);

    let mode_mask: ModeMask = match mtg2_switch {
        0 => MODE_LTE33,
        2 => MODE_CHEMSPLIT,
        _ => MODE_MAIN,
    };

    // Time & step (`template.4.point_in_time.def` vs `template.4.statistical.def`)
    let data_date = f.year * 10_000 + f.month * 100 + f.day;
    let data_time = f.hour * 100 + f.minute;
    let tr_for_opt = if is_statistical_pdt(pdt) && !f.time_ranges.is_empty() {
        let tr = if f.time_ranges.len() > 1 {
            f.time_ranges
                .iter()
                .find(|r| r.type_of_time_increment == 2)
                .unwrap_or(&f.time_ranges[0])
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
            Some(v) => StepValue::Text(format!("{v}{}", step_unit_abbrev(step_unit))),
        }
    };

    let (step_type, start_step, end_step, validity_date, validity_time) = if is_statistical_pdt(pdt)
    {
        let nr = f.time_ranges.len();
        if nr == 1 || nr == 2 {
            let tr0 = &f.time_ranges[0];
            let st = stat_proc_to_step_type(
                tr0.type_of_statistical_processing,
                mtg2_switch,
                tr0.type_of_time_increment,
            );
            let start = convert_step_units(
                f.forecast_time,
                f.indicator_of_unit_of_time_range,
                step_unit,
            );
            let end = match start {
                Some(s) => {
                    if nr == 1 {
                        if tr0.type_of_time_increment == 1 && mtg2_switch == 0 {
                            Some(s) // ECC-1734
                        } else {
                            convert_step_units(
                                tr0.length_of_time_range,
                                tr0.indicator_of_unit_for_time_range,
                                step_unit,
                            )
                            .and_then(|len_u| s.checked_add(len_u))
                        }
                    } else {
                        // Multiple time ranges: first entry with typeOfTimeIncrement == 2 (`G2EndStep.cc:240-250`)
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
            (st, fmt_step(start), fmt_step(end), vd, vt)
        } else {
            (
                "multiple steps".into(),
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
        ("instant".into(), sv.clone(), sv, vd, vt)
    };

    ctx.insert_str("stepType", step_type.clone());
    ctx.insert_str("stepTypeInternal", step_type.clone());

    let type_of_level = reg
        .eval_concept_layers(2, &scopes, ConceptKind::TypeOfLevel, MODE_MAIN, &ctx)
        .unwrap_or("unknown")
        .to_string();

    let param_id = eval_g2_param_chain(
        reg,
        &scopes,
        &ecmf_scopes,
        ConceptKind::ParamId,
        mode_mask,
        f,
        &ctx,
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
        &ctx,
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
        &ctx,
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
        &ctx,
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
        &ctx,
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
            &ctx,
        )
        .map(str::to_string)
        .unwrap_or_else(|| default_cf_var_name(&short_name, param_id));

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
        param_id,
        short_name,
        name,
        units,
        cf_name,
        cf_var_name,
        type_of_level,
        level,
        step_units: step_unit,
        step_type,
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
        assert_eq!(info.eccodes_version, "2.50.0");
        let max_inflate_ms = if cfg!(debug_assertions) { 300.0 } else { 25.0 };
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
        let max_overlay_ms = if cfg!(debug_assertions) { 10.0 } else { 5.0 };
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

        fs::remove_dir_all(&base_dir).ok();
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
}
