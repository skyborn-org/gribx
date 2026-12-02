//! PyO3 extension module (`gribx._gribx_rs`) exposing single-source versioning,
//! compiled `ecCodes 2.50.0` registry info, lock-free `Mmap` `GribIndex`, and
//! zero-copy direct-into-NumPy Rayon decoders.

use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::create_exception;
use pyo3::exceptions::{PyIOError, PyIndexError, PyNotImplementedError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyString, PyTuple};

use gribx_core::{
    build_grid_coordinates, decode_batch_f32_managed, decode_batch_f64_managed, decode_submessage,
    probe_file, DecodeError, DecodeOptions, GribFile, GridCoordinates, GridInfo, OutputSlice,
    SubmessageMeta, SubmessageRef,
};
use gribx_registry::{
    resolve_grib1, resolve_grib2, Grib1Fields, Grib2Fields, Registry, ResolvedMetadata, StepValue,
};

create_exception!(
    gribx._gribx_rs,
    UnsupportedPackingError,
    PyNotImplementedError
);
create_exception!(gribx._gribx_rs, PrecisionLimitError, PyValueError);

struct SendMutPtr<T>(*mut T);
// SAFETY: Used strictly to transfer exclusive ownership of a freshly-allocated
// NumPy array backing buffer into `py.detach` while no Python thread can access it.
unsafe impl<T> Send for SendMutPtr<T> {}

fn decode_err_to_py(py: Python<'_>, err: DecodeError) -> PyErr {
    let msg = err.to_string();
    match err {
        DecodeError::UnsupportedTemplate {
            edition,
            packing_type,
            template,
            msg_offset,
            msg_len,
            sub_index,
        } => {
            let py_err = UnsupportedPackingError::new_err(msg);
            let val = py_err.value(py);
            let _ = val.setattr("edition", edition);
            let _ = val.setattr("packing_type", packing_type);
            let _ = val.setattr("template", template);
            let _ = val.setattr("msg_offset", msg_offset);
            let _ = val.setattr("msg_len", msg_len);
            let _ = val.setattr("sub_index", sub_index);
            py_err
        }
        DecodeError::PrecisionLimitExceeded {
            bits_per_value,
            max_supported,
            msg_offset,
            msg_len,
            sub_index,
        } => {
            let py_err = PrecisionLimitError::new_err(msg);
            let val = py_err.value(py);
            let _ = val.setattr("bits_per_value", bits_per_value);
            let _ = val.setattr("max_supported", max_supported);
            let _ = val.setattr("msg_offset", msg_offset);
            let _ = val.setattr("msg_len", msg_len);
            let _ = val.setattr("sub_index", sub_index);
            py_err
        }
        _ => PyValueError::new_err(msg),
    }
}

struct PyMetaCache<'a, 'py> {
    pl_cache: HashMap<&'a str, Bound<'py, PyList>>,
    pv_cache: HashMap<usize, Bound<'py, PyList>>,
    str_cache: HashMap<&'a str, Bound<'py, PyString>>,
}

impl<'a, 'py> PyMetaCache<'a, 'py> {
    fn new() -> Self {
        Self {
            pl_cache: HashMap::new(),
            pv_cache: HashMap::new(),
            str_cache: HashMap::new(),
        }
    }

    #[inline]
    fn cached_str(&mut self, py: Python<'py>, s: &'a str) -> &Bound<'py, PyString> {
        self.str_cache
            .entry(s)
            .or_insert_with(|| PyString::new(py, s))
    }

    fn cached_pl(
        &mut self,
        py: Python<'py>,
        md5_key: &'a str,
        pl: &[u32],
    ) -> PyResult<Bound<'py, PyList>> {
        if let Some(existing) = self.pl_cache.get(md5_key) {
            return Ok(existing.clone());
        }
        let created = PyList::new(py, pl.iter().copied())?;
        self.pl_cache.insert(md5_key, created.clone());
        Ok(created)
    }

    fn cached_pv(&mut self, py: Python<'py>, pv: &Arc<[f64]>) -> PyResult<Bound<'py, PyList>> {
        let ptr_key = Arc::as_ptr(pv) as *const f64 as usize;
        if let Some(existing) = self.pv_cache.get(&ptr_key) {
            return Ok(existing.clone());
        }
        let created = PyList::new(py, pv.iter().copied())?;
        self.pv_cache.insert(ptr_key, created.clone());
        Ok(created)
    }
}

#[inline]
fn set_str_item<'a, 'py>(
    d: &Bound<'py, PyDict>,
    py: Python<'py>,
    key: &Bound<'py, PyString>,
    val: &'a str,
    cache: &mut Option<&mut PyMetaCache<'a, 'py>>,
) -> PyResult<()> {
    match cache {
        Some(c) => d.set_item(key, c.cached_str(py, val)),
        None => d.set_item(key, val),
    }
}

fn populate_resolved_dict<'a, 'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    m: &'a ResolvedMetadata,
    mut cache: Option<&mut PyMetaCache<'a, 'py>>,
) -> PyResult<()> {
    d.set_item(intern!(py, "edition"), m.edition)?;
    set_str_item(d, py, intern!(py, "centre"), &m.centre, &mut cache)?;
    set_str_item(
        d,
        py,
        intern!(py, "centreDescription"),
        &m.centre_description,
        &mut cache,
    )?;
    d.set_item(intern!(py, "subCentre"), m.sub_centre)?;
    d.set_item(intern!(py, "paramId"), m.param_id)?;
    set_str_item(d, py, intern!(py, "shortName"), &m.short_name, &mut cache)?;
    set_str_item(d, py, intern!(py, "name"), &m.name, &mut cache)?;
    set_str_item(d, py, intern!(py, "units"), &m.units, &mut cache)?;
    set_str_item(d, py, intern!(py, "cfName"), &m.cf_name, &mut cache)?;
    set_str_item(d, py, intern!(py, "cfVarName"), &m.cf_var_name, &mut cache)?;
    set_str_item(
        d,
        py,
        intern!(py, "typeOfLevel"),
        &m.type_of_level,
        &mut cache,
    )?;
    d.set_item(intern!(py, "level"), m.level)?;
    d.set_item(intern!(py, "stepUnits"), m.step_units)?;
    set_str_item(d, py, intern!(py, "stepType"), &m.step_type, &mut cache)?;
    d.set_item(intern!(py, "dataDate"), m.data_date)?;
    d.set_item(intern!(py, "dataTime"), m.data_time)?;
    match &m.start_step {
        StepValue::Int(v) => d.set_item(intern!(py, "startStep"), *v)?,
        StepValue::Text(s) => d.set_item(intern!(py, "startStep"), s)?,
        StepValue::Unavailable => {
            d.set_item(intern!(py, "startStep"), intern!(py, "unavailable"))?
        }
    }
    match &m.end_step {
        StepValue::Int(v) => d.set_item(intern!(py, "endStep"), *v)?,
        StepValue::Text(s) => d.set_item(intern!(py, "endStep"), s)?,
        StepValue::Unavailable => d.set_item(intern!(py, "endStep"), intern!(py, "unavailable"))?,
    }
    d.set_item(intern!(py, "validityDate"), m.validity_date)?;
    d.set_item(intern!(py, "validityTime"), m.validity_time)?;
    set_str_item(d, py, intern!(py, "dataType"), &m.data_type, &mut cache)?;
    set_str_item(
        d,
        py,
        intern!(py, "gridDefinitionDescription"),
        &m.grid_definition_description,
        &mut cache,
    )?;
    d.set_item(intern!(py, "MTG2Switch"), m.mtg2_switch)?;
    set_str_item(
        d,
        py,
        intern!(py, "datasetForLocal"),
        &m.dataset_for_local,
        &mut cache,
    )?;
    Ok(())
}

fn resolved_to_pydict<'py>(py: Python<'py>, m: &ResolvedMetadata) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    populate_resolved_dict(py, &d, m, None)?;
    Ok(d)
}

fn submessage_meta_to_pydict<'a, 'py>(
    py: Python<'py>,
    meta: &'a SubmessageMeta,
    mut cache: Option<&mut PyMetaCache<'a, 'py>>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    populate_resolved_dict(py, &d, &meta.resolved, cache.as_deref_mut())?;
    let g = &meta.grid;
    set_str_item(&d, py, intern!(py, "gridType"), &g.grid_type, &mut cache)?;
    set_str_item(
        &d,
        py,
        intern!(py, "packingType"),
        &meta.packing_type,
        &mut cache,
    )?;
    d.set_item(intern!(py, "bitsPerValue"), meta.bits_per_value)?;
    if let Some(drt) = meta.drt_number {
        d.set_item(intern!(py, "dataRepresentationTemplateNumber"), drt)?;
    }
    d.set_item(intern!(py, "numberOfPoints"), g.number_of_points)?;
    d.set_item(intern!(py, "missingValue"), meta.missing_value)?;
    d.set_item(intern!(py, "NV"), g.nv)?;
    set_str_item(
        &d,
        py,
        intern!(py, "md5GridSection"),
        &meta.md5_grid_section,
        &mut cache,
    )?;
    d.set_item(intern!(py, "uvRelativeToGrid"), g.uv_relative_to_grid)?;
    d.set_item(
        intern!(py, "iScansNegatively"),
        i32::from(g.i_scans_negatively),
    )?;
    d.set_item(
        intern!(py, "jScansPositively"),
        i32::from(g.j_scans_positively),
    )?;
    d.set_item(
        intern!(py, "jPointsAreConsecutive"),
        i32::from(g.j_points_are_consecutive),
    )?;
    d.set_item(
        intern!(py, "alternativeRowScanning"),
        i32::from(g.alternative_row_scanning),
    )?;
    d.set_item(intern!(py, "msgOffset"), meta.msg_offset)?;
    d.set_item(intern!(py, "msgLen"), meta.msg_len)?;
    d.set_item(intern!(py, "subIndex"), meta.sub_index)?;

    if let Some(ni) = g.ni {
        d.set_item(intern!(py, "Ni"), ni)?;
        d.set_item(intern!(py, "Nx"), ni)?;
    }
    if let Some(nj) = g.nj {
        d.set_item(intern!(py, "Nj"), nj)?;
        d.set_item(intern!(py, "Ny"), nj)?;
    }
    if let Some(n) = g.n {
        d.set_item(intern!(py, "N"), n)?;
    }
    if let Some(pl) = &g.pl {
        let py_pl = match cache.as_deref_mut() {
            Some(c) => c.cached_pl(py, &meta.md5_grid_section, pl)?,
            None => PyList::new(py, pl.iter().copied())?,
        };
        d.set_item(intern!(py, "pl"), py_pl)?;
    }
    if let Some(pv) = &meta.pv {
        let py_pv = match cache.as_deref_mut() {
            Some(c) => c.cached_pv(py, pv)?,
            None => PyList::new(py, pv.iter().copied())?,
        };
        d.set_item(intern!(py, "pv"), py_pv)?;
    }
    if let Some(j) = g.j_param {
        d.set_item(intern!(py, "J"), j)?;
        d.set_item(intern!(py, "pentagonalResolutionParameterJ"), j)?;
    }
    if let Some(k) = g.k_param {
        d.set_item(intern!(py, "K"), k)?;
        d.set_item(intern!(py, "pentagonalResolutionParameterK"), k)?;
    }
    if let Some(m) = g.m_param {
        d.set_item(intern!(py, "M"), m)?;
        d.set_item(intern!(py, "pentagonalResolutionParameterM"), m)?;
    }
    if let Some(v) = g.lat_first {
        d.set_item(intern!(py, "latitudeOfFirstGridPointInDegrees"), v)?;
    }
    if let Some(v) = g.lat_last {
        d.set_item(intern!(py, "latitudeOfLastGridPointInDegrees"), v)?;
    }
    if let Some(v) = g.lon_first {
        d.set_item(intern!(py, "longitudeOfFirstGridPointInDegrees"), v)?;
    }
    if let Some(v) = g.lon_last {
        d.set_item(intern!(py, "longitudeOfLastGridPointInDegrees"), v)?;
    }
    if let Some(v) = g.di {
        d.set_item(intern!(py, "iDirectionIncrementInDegrees"), v)?;
    }
    if let Some(v) = g.dj {
        d.set_item(intern!(py, "jDirectionIncrementInDegrees"), v)?;
    }
    if let Some(v) = g.angle_of_rotation {
        d.set_item(intern!(py, "angleOfRotationInDegrees"), v)?;
    }
    if let Some(v) = g.lat_south_pole {
        d.set_item(intern!(py, "latitudeOfSouthernPoleInDegrees"), v)?;
    }
    if let Some(v) = g.lon_south_pole {
        d.set_item(intern!(py, "longitudeOfSouthernPoleInDegrees"), v)?;
    }
    if let Some(v) = g.lad {
        d.set_item(intern!(py, "LaDInDegrees"), v)?;
    }
    if let Some(v) = g.lov {
        d.set_item(intern!(py, "LoVInDegrees"), v)?;
    }
    if let Some(v) = g.latin1 {
        d.set_item(intern!(py, "Latin1InDegrees"), v)?;
    }
    if let Some(v) = g.latin2 {
        d.set_item(intern!(py, "Latin2InDegrees"), v)?;
    }
    if let Some(v) = g.dx_metres {
        d.set_item(intern!(py, "DxInMetres"), v)?;
    }
    if let Some(v) = g.dy_metres {
        d.set_item(intern!(py, "DyInMetres"), v)?;
    }
    if let Some(v) = meta.number {
        d.set_item(intern!(py, "number"), v)?;
    }
    if let Some(v) = meta.total_number {
        d.set_item(intern!(py, "totalNumber"), v)?;
    }
    if let Some(v) = meta.direction_number {
        d.set_item(intern!(py, "directionNumber"), v)?;
    }
    if let Some(v) = meta.frequency_number {
        d.set_item(intern!(py, "frequencyNumber"), v)?;
    }
    if let Some(v) = meta.number_of_directions {
        d.set_item(intern!(py, "numberOfDirections"), v)?;
    }
    if let Some(v) = meta.number_of_frequencies {
        d.set_item(intern!(py, "numberOfFrequencies"), v)?;
    }
    Ok(d)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyCast {
    None,
    Float,
    Int,
    Str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NativeKey {
    ComputedTime,
    ComputedStep,
    ComputedStepUnits,
    ComputedValidTime,
    Edition,
    Centre,
    CentreDescription,
    SubCentre,
    ParamId,
    ShortName,
    Name,
    Units,
    CfName,
    CfVarName,
    TypeOfLevel,
    Level,
    StepUnits,
    StepType,
    DataDate,
    DataTime,
    StartStep,
    EndStep,
    ValidityDate,
    ValidityTime,
    DataType,
    GridDefinitionDescription,
    Mtg2Switch,
    DatasetForLocal,
    GridType,
    PackingType,
    BitsPerValue,
    DataRepresentationTemplateNumber,
    NumberOfPoints,
    MissingValue,
    Nv,
    Md5GridSection,
    UvRelativeToGrid,
    IScansNegatively,
    JScansPositively,
    JPointsAreConsecutive,
    AlternativeRowScanning,
    MsgOffset,
    MsgLen,
    SubIndex,
    Ni,
    Nj,
    N,
    Pl,
    Pv,
    J,
    K,
    M,
    LatFirst,
    LatLast,
    LonFirst,
    LonLast,
    Di,
    Dj,
    AngleOfRotation,
    LatSouthPole,
    LonSouthPole,
    Lad,
    Lov,
    Latin1,
    Latin2,
    DxMetres,
    DyMetres,
    Number,
    TotalNumber,
    DirectionNumber,
    FrequencyNumber,
    NumberOfDirections,
    NumberOfFrequencies,
}

#[derive(Clone, Copy, Debug)]
struct KeySpec {
    key: NativeKey,
    cast: KeyCast,
}

fn compile_key_spec(item: &str) -> Option<KeySpec> {
    let (key_name, key_type_text) = match item.split_once(':') {
        Some((k, t)) => (k, t),
        None => (item, ""),
    };
    let cast = match key_type_text {
        "" => KeyCast::None,
        "float" => KeyCast::Float,
        "int" => KeyCast::Int,
        "str" => KeyCast::Str,
        _ => return None,
    };

    if cast == KeyCast::None {
        match key_name {
            "time" => {
                return Some(KeySpec {
                    key: NativeKey::ComputedTime,
                    cast,
                });
            }
            "step" | "endStep" => {
                return Some(KeySpec {
                    key: NativeKey::ComputedStep,
                    cast,
                });
            }
            "stepUnits" => {
                return Some(KeySpec {
                    key: NativeKey::ComputedStepUnits,
                    cast,
                });
            }
            "valid_time" => {
                return Some(KeySpec {
                    key: NativeKey::ComputedValidTime,
                    cast,
                });
            }
            _ => {}
        }
    }

    let (key, is_float_field, is_list_field) = match key_name {
        "edition" => (NativeKey::Edition, false, false),
        "centre" => (NativeKey::Centre, false, false),
        "centreDescription" => (NativeKey::CentreDescription, false, false),
        "subCentre" => (NativeKey::SubCentre, false, false),
        "paramId" => (NativeKey::ParamId, false, false),
        "shortName" => (NativeKey::ShortName, false, false),
        "name" => (NativeKey::Name, false, false),
        "units" => (NativeKey::Units, false, false),
        "cfName" => (NativeKey::CfName, false, false),
        "cfVarName" => (NativeKey::CfVarName, false, false),
        "typeOfLevel" => (NativeKey::TypeOfLevel, false, false),
        "level" => (NativeKey::Level, true, false),
        "stepUnits" => (NativeKey::StepUnits, false, false),
        "stepType" => (NativeKey::StepType, false, false),
        "dataDate" => (NativeKey::DataDate, false, false),
        "dataTime" => (NativeKey::DataTime, false, false),
        "startStep" => (NativeKey::StartStep, false, false),
        "endStep" => (NativeKey::EndStep, false, false),
        "validityDate" => (NativeKey::ValidityDate, false, false),
        "validityTime" => (NativeKey::ValidityTime, false, false),
        "dataType" => (NativeKey::DataType, false, false),
        "gridDefinitionDescription" => (NativeKey::GridDefinitionDescription, false, false),
        "MTG2Switch" => (NativeKey::Mtg2Switch, false, false),
        "datasetForLocal" => (NativeKey::DatasetForLocal, false, false),
        "gridType" => (NativeKey::GridType, false, false),
        "packingType" => (NativeKey::PackingType, false, false),
        "bitsPerValue" => (NativeKey::BitsPerValue, false, false),
        "dataRepresentationTemplateNumber" => {
            (NativeKey::DataRepresentationTemplateNumber, false, false)
        }
        "numberOfPoints" => (NativeKey::NumberOfPoints, false, false),
        "missingValue" => (NativeKey::MissingValue, true, false),
        "NV" => (NativeKey::Nv, false, false),
        "md5GridSection" => (NativeKey::Md5GridSection, false, false),
        "uvRelativeToGrid" => (NativeKey::UvRelativeToGrid, false, false),
        "iScansNegatively" => (NativeKey::IScansNegatively, false, false),
        "jScansPositively" => (NativeKey::JScansPositively, false, false),
        "jPointsAreConsecutive" => (NativeKey::JPointsAreConsecutive, false, false),
        "alternativeRowScanning" => (NativeKey::AlternativeRowScanning, false, false),
        "msgOffset" => (NativeKey::MsgOffset, false, false),
        "msgLen" => (NativeKey::MsgLen, false, false),
        "subIndex" => (NativeKey::SubIndex, false, false),
        "Ni" | "Nx" => (NativeKey::Ni, false, false),
        "Nj" | "Ny" => (NativeKey::Nj, false, false),
        "N" => (NativeKey::N, false, false),
        "pl" => (NativeKey::Pl, false, true),
        "pv" => (NativeKey::Pv, false, true),
        "J" | "pentagonalResolutionParameterJ" => (NativeKey::J, false, false),
        "K" | "pentagonalResolutionParameterK" => (NativeKey::K, false, false),
        "M" | "pentagonalResolutionParameterM" => (NativeKey::M, false, false),
        "latitudeOfFirstGridPointInDegrees" => (NativeKey::LatFirst, true, false),
        "latitudeOfLastGridPointInDegrees" => (NativeKey::LatLast, true, false),
        "longitudeOfFirstGridPointInDegrees" => (NativeKey::LonFirst, true, false),
        "longitudeOfLastGridPointInDegrees" => (NativeKey::LonLast, true, false),
        "iDirectionIncrementInDegrees" => (NativeKey::Di, true, false),
        "jDirectionIncrementInDegrees" => (NativeKey::Dj, true, false),
        "angleOfRotationInDegrees" => (NativeKey::AngleOfRotation, true, false),
        "latitudeOfSouthernPoleInDegrees" => (NativeKey::LatSouthPole, true, false),
        "longitudeOfSouthernPoleInDegrees" => (NativeKey::LonSouthPole, true, false),
        "LaDInDegrees" => (NativeKey::Lad, true, false),
        "LoVInDegrees" => (NativeKey::Lov, true, false),
        "Latin1InDegrees" => (NativeKey::Latin1, true, false),
        "Latin2InDegrees" => (NativeKey::Latin2, true, false),
        "DxInMetres" => (NativeKey::DxMetres, true, false),
        "DyInMetres" => (NativeKey::DyMetres, true, false),
        "number" => (NativeKey::Number, false, false),
        "totalNumber" => (NativeKey::TotalNumber, false, false),
        "directionNumber" => (NativeKey::DirectionNumber, false, false),
        "frequencyNumber" => (NativeKey::FrequencyNumber, false, false),
        "numberOfDirections" => (NativeKey::NumberOfDirections, false, false),
        "numberOfFrequencies" => (NativeKey::NumberOfFrequencies, false, false),
        _ => return None,
    };

    if is_list_field && cast != KeyCast::None {
        return None;
    }
    if is_float_field && cast == KeyCast::Str {
        return None;
    }
    Some(KeySpec { key, cast })
}

#[inline]
fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

#[inline]
fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

#[inline]
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn from_grib_date_time(date: i64, time: i64) -> Option<i64> {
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
        || !(1..=days_in_month(year, month)).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
    {
        return None;
    }
    Some(days_from_civil(year, month, day) * 86400 + hour * 3600 + minute * 60)
}

#[inline]
fn step_unit_to_seconds(step_unit: i64) -> Option<i64> {
    match step_unit {
        0 => Some(60),
        1 => Some(3600),
        2 => Some(86400),
        10 => Some(10800),
        11 => Some(21600),
        12 => Some(43200),
        13 => Some(1),
        14 => Some(900),
        15 => Some(1800),
        _ => None,
    }
}

fn from_grib_step(step: &StepValue, step_unit: i64) -> Option<f64> {
    match step {
        StepValue::Int(raw) => {
            let to_sec = step_unit_to_seconds(step_unit)?;
            Some((*raw as i128 * i128::from(to_sec)) as f64 / 3600.0)
        }
        StepValue::Text(s) => {
            let mut text = s.trim();
            if text.is_empty() || text == "unavailable" {
                return None;
            }
            if let Some(first_ch) = text.chars().next() {
                let rest = &text[first_ch.len_utf8()..];
                if let Some(pos) = rest.rfind('-') {
                    text = &rest[pos + 1..];
                }
            }
            let last = text.chars().last()?;
            let suffix_sec = match last {
                's' => Some(1.0_f64),
                'm' => Some(60.0_f64),
                'h' => Some(3600.0_f64),
                'D' | 'd' => Some(86400.0_f64),
                _ => None,
            };
            if let Some(unit_sec) = suffix_sec {
                let num: f64 = text[..text.len() - last.len_utf8()].trim().parse().ok()?;
                if !num.is_finite() {
                    return None;
                }
                return Some(num * unit_sec / 3600.0);
            }
            let to_sec = step_unit_to_seconds(step_unit)?;
            let num: i128 = text.trim().parse().ok()?;
            Some((num * i128::from(to_sec)) as f64 / 3600.0)
        }
        StepValue::Unavailable => None,
    }
}

#[inline]
fn eq_int_float(i: i64, f: f64) -> bool {
    if !f.is_finite() || f.fract() != 0.0 {
        return false;
    }
    if f < -9223372036854775808.0_f64 || f >= 9223372036854775808.0_f64 {
        return false;
    }
    (f as i64) == i
}

enum RawVal<'a> {
    Int(i64),
    Float(f64),
    Str(Cow<'a, str>),
    U32List(&'a Arc<[u32]>),
    F64List(&'a Arc<[f64]>),
}

impl<'a> RawVal<'a> {
    fn undef() -> Self {
        Self::Str(Cow::Borrowed("undef"))
    }
}

fn eval_step_value<'a>(step: &'a StepValue, cast: KeyCast) -> RawVal<'a> {
    match step {
        StepValue::Int(v) => match cast {
            KeyCast::None | KeyCast::Int => RawVal::Int(*v),
            KeyCast::Float => RawVal::Float(*v as f64),
            KeyCast::Str => RawVal::Str(Cow::Owned(v.to_string())),
        },
        StepValue::Text(s) => match cast {
            KeyCast::None | KeyCast::Str => RawVal::Str(Cow::Borrowed(s)),
            KeyCast::Int => match s.trim().parse::<i64>() {
                Ok(v) => RawVal::Int(v),
                Err(_) => RawVal::undef(),
            },
            KeyCast::Float => match s.trim().parse::<f64>() {
                Ok(v) if v.is_finite() => RawVal::Float(v),
                _ => RawVal::undef(),
            },
        },
        StepValue::Unavailable => match cast {
            KeyCast::None | KeyCast::Str => RawVal::Str(Cow::Borrowed("unavailable")),
            KeyCast::Int | KeyCast::Float => RawVal::undef(),
        },
    }
}

#[inline]
fn apply_cast_int<'a>(v: i64, cast: KeyCast) -> RawVal<'a> {
    match cast {
        KeyCast::None | KeyCast::Int => RawVal::Int(v),
        KeyCast::Float => RawVal::Float(v as f64),
        KeyCast::Str => RawVal::Str(Cow::Owned(v.to_string())),
    }
}

#[inline]
fn apply_cast_opt_int<'a>(opt: Option<i64>, cast: KeyCast) -> RawVal<'a> {
    match opt {
        Some(v) => apply_cast_int(v, cast),
        None => RawVal::undef(),
    }
}

#[inline]
fn apply_cast_f64<'a>(v: f64, cast: KeyCast) -> RawVal<'a> {
    match cast {
        KeyCast::None | KeyCast::Float => RawVal::Float(v),
        KeyCast::Int => {
            if !v.is_finite() || v < -9223372036854775808.0_f64 || v >= 9223372036854775808.0_f64 {
                RawVal::undef()
            } else {
                RawVal::Int(v.trunc() as i64)
            }
        }
        KeyCast::Str => RawVal::undef(),
    }
}

#[inline]
fn apply_cast_opt_f64<'a>(opt: Option<f64>, cast: KeyCast) -> RawVal<'a> {
    match opt {
        Some(v) => apply_cast_f64(v, cast),
        None => RawVal::undef(),
    }
}

#[inline]
fn apply_cast_str<'a>(s: &'a str, cast: KeyCast) -> RawVal<'a> {
    match cast {
        KeyCast::None | KeyCast::Str => RawVal::Str(Cow::Borrowed(s)),
        KeyCast::Int => match s.trim().parse::<i64>() {
            Ok(v) => RawVal::Int(v),
            Err(_) => RawVal::undef(),
        },
        KeyCast::Float => match s.trim().parse::<f64>() {
            Ok(v) => RawVal::Float(v),
            Err(_) => RawVal::undef(),
        },
    }
}

fn eval_key<'a>(meta: &'a SubmessageMeta, spec: KeySpec) -> RawVal<'a> {
    let m = &meta.resolved;
    let g = &meta.grid;
    match spec.key {
        NativeKey::ComputedTime => match from_grib_date_time(m.data_date, m.data_time) {
            Some(v) => RawVal::Int(v),
            None => RawVal::undef(),
        },
        NativeKey::ComputedStep => match from_grib_step(&m.end_step, m.step_units) {
            Some(v) => RawVal::Float(v),
            None => RawVal::undef(),
        },
        NativeKey::ComputedStepUnits => RawVal::Int(1),
        NativeKey::ComputedValidTime => {
            match from_grib_date_time(m.validity_date, m.validity_time) {
                Some(v) => RawVal::Int(v),
                None => RawVal::undef(),
            }
        }
        NativeKey::Edition => apply_cast_int(i64::from(m.edition), spec.cast),
        NativeKey::Centre => apply_cast_str(&m.centre, spec.cast),
        NativeKey::CentreDescription => apply_cast_str(&m.centre_description, spec.cast),
        NativeKey::SubCentre => apply_cast_int(m.sub_centre, spec.cast),
        NativeKey::ParamId => apply_cast_int(m.param_id, spec.cast),
        NativeKey::ShortName => apply_cast_str(&m.short_name, spec.cast),
        NativeKey::Name => apply_cast_str(&m.name, spec.cast),
        NativeKey::Units => apply_cast_str(&m.units, spec.cast),
        NativeKey::CfName => apply_cast_str(&m.cf_name, spec.cast),
        NativeKey::CfVarName => apply_cast_str(&m.cf_var_name, spec.cast),
        NativeKey::TypeOfLevel => apply_cast_str(&m.type_of_level, spec.cast),
        NativeKey::Level => apply_cast_f64(m.level, spec.cast),
        NativeKey::StepUnits => apply_cast_int(m.step_units, spec.cast),
        NativeKey::StepType => apply_cast_str(&m.step_type, spec.cast),
        NativeKey::DataDate => apply_cast_int(m.data_date, spec.cast),
        NativeKey::DataTime => apply_cast_int(m.data_time, spec.cast),
        NativeKey::StartStep => eval_step_value(&m.start_step, spec.cast),
        NativeKey::EndStep => eval_step_value(&m.end_step, spec.cast),
        NativeKey::ValidityDate => apply_cast_int(m.validity_date, spec.cast),
        NativeKey::ValidityTime => apply_cast_int(m.validity_time, spec.cast),
        NativeKey::DataType => apply_cast_str(&m.data_type, spec.cast),
        NativeKey::GridDefinitionDescription => {
            apply_cast_str(&m.grid_definition_description, spec.cast)
        }
        NativeKey::Mtg2Switch => apply_cast_int(m.mtg2_switch, spec.cast),
        NativeKey::DatasetForLocal => apply_cast_str(&m.dataset_for_local, spec.cast),
        NativeKey::GridType => apply_cast_str(&g.grid_type, spec.cast),
        NativeKey::PackingType => apply_cast_str(&meta.packing_type, spec.cast),
        NativeKey::BitsPerValue => apply_cast_int(i64::from(meta.bits_per_value), spec.cast),
        NativeKey::DataRepresentationTemplateNumber => {
            apply_cast_opt_int(meta.drt_number.map(i64::from), spec.cast)
        }
        NativeKey::NumberOfPoints => {
            apply_cast_int(i64::try_from(g.number_of_points).unwrap_or(0), spec.cast)
        }
        NativeKey::MissingValue => apply_cast_f64(meta.missing_value, spec.cast),
        NativeKey::Nv => apply_cast_int(i64::try_from(g.nv).unwrap_or(0), spec.cast),
        NativeKey::Md5GridSection => apply_cast_str(&meta.md5_grid_section, spec.cast),
        NativeKey::UvRelativeToGrid => apply_cast_int(g.uv_relative_to_grid, spec.cast),
        NativeKey::IScansNegatively => apply_cast_int(i64::from(g.i_scans_negatively), spec.cast),
        NativeKey::JScansPositively => apply_cast_int(i64::from(g.j_scans_positively), spec.cast),
        NativeKey::JPointsAreConsecutive => {
            apply_cast_int(i64::from(g.j_points_are_consecutive), spec.cast)
        }
        NativeKey::AlternativeRowScanning => {
            apply_cast_int(i64::from(g.alternative_row_scanning), spec.cast)
        }
        NativeKey::MsgOffset => {
            apply_cast_int(i64::try_from(meta.msg_offset).unwrap_or(0), spec.cast)
        }
        NativeKey::MsgLen => apply_cast_int(i64::try_from(meta.msg_len).unwrap_or(0), spec.cast),
        NativeKey::SubIndex => apply_cast_int(i64::from(meta.sub_index), spec.cast),
        NativeKey::Ni => apply_cast_opt_int(g.ni.map(i64::from), spec.cast),
        NativeKey::Nj => apply_cast_opt_int(g.nj.map(i64::from), spec.cast),
        NativeKey::N => apply_cast_opt_int(g.n.map(i64::from), spec.cast),
        NativeKey::Pl => match &g.pl {
            Some(pl) => RawVal::U32List(pl),
            None => RawVal::undef(),
        },
        NativeKey::Pv => match &meta.pv {
            Some(pv) => RawVal::F64List(pv),
            None => RawVal::undef(),
        },
        NativeKey::J => apply_cast_opt_int(g.j_param.map(i64::from), spec.cast),
        NativeKey::K => apply_cast_opt_int(g.k_param.map(i64::from), spec.cast),
        NativeKey::M => apply_cast_opt_int(g.m_param.map(i64::from), spec.cast),
        NativeKey::LatFirst => apply_cast_opt_f64(g.lat_first, spec.cast),
        NativeKey::LatLast => apply_cast_opt_f64(g.lat_last, spec.cast),
        NativeKey::LonFirst => apply_cast_opt_f64(g.lon_first, spec.cast),
        NativeKey::LonLast => apply_cast_opt_f64(g.lon_last, spec.cast),
        NativeKey::Di => apply_cast_opt_f64(g.di, spec.cast),
        NativeKey::Dj => apply_cast_opt_f64(g.dj, spec.cast),
        NativeKey::AngleOfRotation => apply_cast_opt_f64(g.angle_of_rotation, spec.cast),
        NativeKey::LatSouthPole => apply_cast_opt_f64(g.lat_south_pole, spec.cast),
        NativeKey::LonSouthPole => apply_cast_opt_f64(g.lon_south_pole, spec.cast),
        NativeKey::Lad => apply_cast_opt_f64(g.lad, spec.cast),
        NativeKey::Lov => apply_cast_opt_f64(g.lov, spec.cast),
        NativeKey::Latin1 => apply_cast_opt_f64(g.latin1, spec.cast),
        NativeKey::Latin2 => apply_cast_opt_f64(g.latin2, spec.cast),
        NativeKey::DxMetres => apply_cast_opt_f64(g.dx_metres, spec.cast),
        NativeKey::DyMetres => apply_cast_opt_f64(g.dy_metres, spec.cast),
        NativeKey::Number => apply_cast_opt_int(meta.number, spec.cast),
        NativeKey::TotalNumber => apply_cast_opt_int(meta.total_number, spec.cast),
        NativeKey::DirectionNumber => apply_cast_opt_int(meta.direction_number, spec.cast),
        NativeKey::FrequencyNumber => apply_cast_opt_int(meta.frequency_number, spec.cast),
        NativeKey::NumberOfDirections => apply_cast_opt_int(meta.number_of_directions, spec.cast),
        NativeKey::NumberOfFrequencies => apply_cast_opt_int(meta.number_of_frequencies, spec.cast),
    }
}

enum FilterScalar {
    Int(i64),
    Float(f64),
    Str(String),
}

fn extract_filter_scalar(obj: &Bound<'_, PyAny>) -> Option<FilterScalar> {
    if let Ok(s) = obj.extract::<String>() {
        return Some(FilterScalar::Str(s));
    }
    if obj.is_instance_of::<PyBool>() {
        let b = obj.extract::<bool>().ok()?;
        return Some(FilterScalar::Int(i64::from(b)));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Some(FilterScalar::Int(i));
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Some(FilterScalar::Float(f));
    }
    None
}

fn parse_filter_choices(val: &Bound<'_, PyAny>) -> Option<Vec<FilterScalar>> {
    if val.is_instance_of::<PyList>() || val.is_instance_of::<PyTuple>() {
        let mut out = Vec::with_capacity(val.len().ok()?);
        for item in val.try_iter().ok()? {
            let elem = item.ok()?;
            out.push(extract_filter_scalar(&elem)?);
        }
        return Some(out);
    }
    Some(vec![extract_filter_scalar(val)?])
}

#[inline]
fn matches_filter(val: &RawVal<'_>, choice: &FilterScalar) -> bool {
    match (val, choice) {
        (RawVal::Int(a), FilterScalar::Int(b)) => a == b,
        (RawVal::Float(a), FilterScalar::Float(b)) => a == b,
        (RawVal::Int(a), FilterScalar::Float(b)) => eq_int_float(*a, *b),
        (RawVal::Float(a), FilterScalar::Int(b)) => eq_int_float(*b, *a),
        (RawVal::Str(a), FilterScalar::Str(b)) => a.as_ref() == b.as_str(),
        _ => false,
    }
}

#[derive(Clone, Copy, Debug)]
enum GroupAtom {
    Int(i64),
    FloatBits(u64),
    Str(usize),
    U32List(usize),
    F64List(usize),
}

impl GroupAtom {
    #[inline]
    fn from_f64(v: f64) -> Self {
        let canon = if v == 0.0 { 0.0_f64 } else { v };
        Self::FloatBits(canon.to_bits())
    }

    #[inline]
    fn as_exact_i64_for_hash(v: f64) -> Option<i64> {
        if !v.is_finite() || v.fract() != 0.0 {
            return None;
        }
        if v < -9223372036854775808.0_f64 || v >= 9223372036854775808.0_f64 {
            return None;
        }
        Some(v as i64)
    }
}

impl PartialEq for GroupAtom {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::FloatBits(a), Self::FloatBits(b)) => a == b,
            (Self::Int(i), Self::FloatBits(b)) | (Self::FloatBits(b), Self::Int(i)) => {
                eq_int_float(*i, f64::from_bits(*b))
            }
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::U32List(a), Self::U32List(b)) => a == b,
            (Self::F64List(a), Self::F64List(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for GroupAtom {}

impl Hash for GroupAtom {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match *self {
            Self::Int(i) => {
                0u8.hash(state);
                i.hash(state);
            }
            Self::FloatBits(b) => {
                let f = f64::from_bits(b);
                if let Some(i) = Self::as_exact_i64_for_hash(f) {
                    0u8.hash(state);
                    i.hash(state);
                } else {
                    1u8.hash(state);
                    b.hash(state);
                }
            }
            Self::Str(id) => {
                2u8.hash(state);
                id.hash(state);
            }
            Self::U32List(id) => {
                3u8.hash(state);
                id.hash(state);
            }
            Self::F64List(id) => {
                4u8.hash(state);
                id.hash(state);
            }
        }
    }
}

struct F64SliceKey(Arc<[f64]>);

impl PartialEq for F64SliceKey {
    fn eq(&self, other: &Self) -> bool {
        if self.0.len() != other.0.len() {
            return false;
        }
        self.0
            .iter()
            .zip(other.0.iter())
            .all(|(&a, &b)| GroupAtom::from_f64(a) == GroupAtom::from_f64(b))
    }
}

impl Eq for F64SliceKey {}

impl Hash for F64SliceKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.len().hash(state);
        for &v in self.0.iter() {
            let bits = if v == 0.0 {
                0.0_f64.to_bits()
            } else {
                v.to_bits()
            };
            bits.hash(state);
        }
    }
}

struct FieldIndexPools<'a> {
    str_pool: Vec<Cow<'a, str>>,
    str_map: HashMap<Cow<'a, str>, usize>,
    u32_pool: Vec<Arc<[u32]>>,
    u32_map: HashMap<Arc<[u32]>, usize>,
    u32_ptr_map: HashMap<usize, usize>,
    f64_pool: Vec<Arc<[f64]>>,
    f64_map: HashMap<F64SliceKey, usize>,
    f64_ptr_map: HashMap<usize, usize>,
}

impl<'a> FieldIndexPools<'a> {
    fn new() -> Self {
        Self {
            str_pool: Vec::new(),
            str_map: HashMap::new(),
            u32_pool: Vec::new(),
            u32_map: HashMap::new(),
            u32_ptr_map: HashMap::new(),
            f64_pool: Vec::new(),
            f64_map: HashMap::new(),
            f64_ptr_map: HashMap::new(),
        }
    }

    #[inline]
    fn intern_str(&mut self, s: Cow<'a, str>) -> usize {
        if let Some(&id) = self.str_map.get(s.as_ref()) {
            return id;
        }
        let id = self.str_pool.len();
        self.str_pool.push(s.clone());
        self.str_map.insert(s, id);
        id
    }

    fn intern_u32_list(&mut self, arc: &Arc<[u32]>) -> usize {
        let ptr = Arc::as_ptr(arc) as *const u32 as usize;
        if let Some(&id) = self.u32_ptr_map.get(&ptr) {
            return id;
        }
        let id = if let Some(&existing) = self.u32_map.get(arc) {
            existing
        } else {
            let new_id = self.u32_pool.len();
            self.u32_pool.push(Arc::clone(arc));
            self.u32_map.insert(Arc::clone(arc), new_id);
            new_id
        };
        self.u32_ptr_map.insert(ptr, id);
        id
    }

    fn intern_f64_list(&mut self, arc: &Arc<[f64]>) -> usize {
        let ptr = Arc::as_ptr(arc) as *const f64 as usize;
        if let Some(&id) = self.f64_ptr_map.get(&ptr) {
            return id;
        }
        let key = F64SliceKey(Arc::clone(arc));
        let id = if let Some(&existing) = self.f64_map.get(&key) {
            existing
        } else {
            let new_id = self.f64_pool.len();
            self.f64_pool.push(Arc::clone(arc));
            self.f64_map.insert(key, new_id);
            new_id
        };
        self.f64_ptr_map.insert(ptr, id);
        id
    }
}

/// Thread-safe, lock-free handle to a memory-mapped or in-memory GRIB file and its submessages.
#[pyclass(frozen)]
struct GribIndex {
    file: Arc<GribFile>,
    metas: Arc<Vec<SubmessageMeta>>,
}

#[pymethods]
impl GribIndex {
    #[staticmethod]
    #[pyo3(signature = (path, prefer_local=false, definitions_path=None, read_pv=false, skip_corrupted=false))]
    fn open(
        py: Python<'_>,
        path: &str,
        prefer_local: bool,
        definitions_path: Option<Vec<String>>,
        read_pv: bool,
        skip_corrupted: bool,
    ) -> PyResult<Self> {
        let path_owned = path.to_string();
        let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
        let (file, metas) = py
            .detach(move || -> Result<_, gribx_core::HeaderError> {
                let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
                let gf = GribFile::open_with_options(Path::new(&path_owned), skip_corrupted)?;
                let metas = gf.resolve_all_meta(reg, prefer_local, read_pv);
                Ok((Arc::new(gf), Arc::new(metas)))
            })
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { file, metas })
    }

    #[staticmethod]
    #[pyo3(signature = (data, prefer_local=false, definitions_path=None, read_pv=false, skip_corrupted=false))]
    fn from_bytes(
        py: Python<'_>,
        data: Vec<u8>,
        prefer_local: bool,
        definitions_path: Option<Vec<String>>,
        read_pv: bool,
        skip_corrupted: bool,
    ) -> PyResult<Self> {
        let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
        let (file, metas) = py.detach(move || {
            let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
            let gf = GribFile::from_bytes_with_options(data, skip_corrupted);
            let metas = gf.resolve_all_meta(reg, prefer_local, read_pv);
            (Arc::new(gf), Arc::new(metas))
        });
        Ok(Self { file, metas })
    }

    #[getter]
    fn skipped_offsets(&self) -> Vec<usize> {
        self.file.skipped_offsets().to_vec()
    }

    fn __len__(&self) -> usize {
        self.metas.len()
    }

    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        let mut cache = PyMetaCache::new();
        for meta in self.metas.iter() {
            list.append(submessage_meta_to_pydict(py, meta, Some(&mut cache))?)?;
        }
        Ok(list)
    }

    fn meta_one<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyDict>> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        submessage_meta_to_pydict(py, &self.metas[index], None)
    }

    fn sub_index(&self, index: usize) -> PyResult<u32> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        Ok(self.metas[index].sub_index)
    }

    #[pyo3(signature = (index_keys, filter_by_keys=None))]
    fn build_field_index<'py>(
        &self,
        py: Python<'py>,
        index_keys: Vec<String>,
        filter_by_keys: Option<Bound<'py, PyDict>>,
    ) -> PyResult<Option<Bound<'py, PyList>>> {
        let mut key_specs = Vec::with_capacity(index_keys.len());
        for k in &index_keys {
            let Some(spec) = compile_key_spec(k) else {
                return Ok(None);
            };
            key_specs.push(spec);
        }

        let mut filter_specs: Vec<(KeySpec, Vec<FilterScalar>)> = Vec::new();
        if let Some(fbk) = filter_by_keys.as_ref() {
            for (k_obj, v_obj) in fbk.iter() {
                let Ok(k_str) = k_obj.extract::<String>() else {
                    return Ok(None);
                };
                let Some(spec) = compile_key_spec(&k_str) else {
                    return Ok(None);
                };
                let Some(choices) = parse_filter_choices(&v_obj) else {
                    return Ok(None);
                };
                filter_specs.push((spec, choices));
            }
        }

        let mut pools = FieldIndexPools::new();
        let mut groups: Vec<(Vec<GroupAtom>, Vec<usize>)> = Vec::new();
        let mut group_map: HashMap<Vec<GroupAtom>, usize> = HashMap::new();
        let mut row: Vec<GroupAtom> = Vec::with_capacity(key_specs.len());

        for (msg_idx, meta) in self.metas.iter().enumerate() {
            let mut matched = true;
            for (spec, choices) in &filter_specs {
                let val = eval_key(meta, *spec);
                if !choices.iter().any(|c| matches_filter(&val, c)) {
                    matched = false;
                    break;
                }
            }
            if !matched {
                continue;
            }

            row.clear();
            for &spec in &key_specs {
                let atom = match eval_key(meta, spec) {
                    RawVal::Int(i) => GroupAtom::Int(i),
                    RawVal::Float(f) => GroupAtom::from_f64(f),
                    RawVal::Str(s) => GroupAtom::Str(pools.intern_str(s)),
                    RawVal::U32List(pl) => GroupAtom::U32List(pools.intern_u32_list(pl)),
                    RawVal::F64List(pv) => GroupAtom::F64List(pools.intern_f64_list(pv)),
                };
                row.push(atom);
            }

            if let Some(&gid) = group_map.get(row.as_slice()) {
                groups[gid].1.push(msg_idx);
            } else {
                let gid = groups.len();
                let owned_row = row.clone();
                group_map.insert(owned_row.clone(), gid);
                groups.push((owned_row, vec![msg_idx]));
            }
        }

        let mut py_strs: Vec<Option<Bound<'py, PyString>>> = vec![None; pools.str_pool.len()];
        let mut py_u32s: Vec<Option<Bound<'py, PyTuple>>> = vec![None; pools.u32_pool.len()];
        let mut py_f64s: Vec<Option<Bound<'py, PyTuple>>> = vec![None; pools.f64_pool.len()];

        let out_list = PyList::empty(py);
        let mut py_atoms: Vec<Bound<'py, PyAny>> = Vec::with_capacity(key_specs.len());
        for (atoms, msg_ids) in groups {
            py_atoms.clear();
            for atom in atoms {
                let obj = match atom {
                    GroupAtom::Int(i) => i.into_pyobject(py)?.into_any(),
                    GroupAtom::FloatBits(b) => f64::from_bits(b).into_pyobject(py)?.into_any(),
                    GroupAtom::Str(id) => {
                        let s = py_strs[id]
                            .get_or_insert_with(|| PyString::new(py, &pools.str_pool[id]));
                        s.clone().into_any()
                    }
                    GroupAtom::U32List(id) => {
                        if py_u32s[id].is_none() {
                            py_u32s[id] =
                                Some(PyTuple::new(py, pools.u32_pool[id].iter().copied())?);
                        }
                        py_u32s[id].as_ref().unwrap().clone().into_any()
                    }
                    GroupAtom::F64List(id) => {
                        if py_f64s[id].is_none() {
                            py_f64s[id] =
                                Some(PyTuple::new(py, pools.f64_pool[id].iter().copied())?);
                        }
                        py_f64s[id].as_ref().unwrap().clone().into_any()
                    }
                };
                py_atoms.push(obj);
            }
            let header_tuple = PyTuple::new(py, &py_atoms)?;
            let ids_list = PyList::new(py, msg_ids.iter().copied())?;
            let entry = PyTuple::new(py, [header_tuple.into_any(), ids_list.into_any()])?;
            out_list.append(entry)?;
        }

        Ok(Some(out_list))
    }

    #[pyo3(signature = (index, dtype="float32", missing_value=f64::NAN, apply_alternative_row_scan=false))]
    fn decode_one<'py>(
        &self,
        py: Python<'py>,
        index: usize,
        dtype: &str,
        missing_value: f64,
        apply_alternative_row_scan: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        let n_points = self.metas[index].grid.number_of_points;
        let opts = DecodeOptions {
            missing_value,
            apply_alternative_row_scan,
        };
        let file = Arc::clone(&self.file);
        let metas = Arc::clone(&self.metas);

        match dtype {
            "float32" | "f32" => {
                if n_points == 0 {
                    return Ok(PyArray1::<f32>::zeros(py, 0, false).into_any());
                }
                let arr = unsafe { PyArray1::<f32>::new(py, n_points, false) };
                let ptr = SendMutPtr(arr.data());
                py.detach(move || {
                    let _ = &ptr;
                    let sub = &file.submessages()[index];
                    let grid = &metas[index].grid;
                    let out_slice = unsafe { std::slice::from_raw_parts_mut(ptr.0, n_points) };
                    let mut os = OutputSlice::F32(out_slice);
                    decode_submessage(file.as_bytes(), sub, grid, opts, &mut os)
                })
                .map_err(|e| decode_err_to_py(py, e))?;
                Ok(arr.into_any())
            }
            "float64" | "f64" => {
                if n_points == 0 {
                    return Ok(PyArray1::<f64>::zeros(py, 0, false).into_any());
                }
                let arr = unsafe { PyArray1::<f64>::new(py, n_points, false) };
                let ptr = SendMutPtr(arr.data());
                py.detach(move || {
                    let _ = &ptr;
                    let sub = &file.submessages()[index];
                    let grid = &metas[index].grid;
                    let out_slice = unsafe { std::slice::from_raw_parts_mut(ptr.0, n_points) };
                    let mut os = OutputSlice::F64(out_slice);
                    decode_submessage(file.as_bytes(), sub, grid, opts, &mut os)
                })
                .map_err(|e| decode_err_to_py(py, e))?;
                Ok(arr.into_any())
            }
            other => Err(PyValueError::new_err(format!(
                "unsupported dtype '{other}', expected 'float32' or 'float64'"
            ))),
        }
    }

    #[pyo3(signature = (indices, dtype="float32", missing_value=f64::NAN, apply_alternative_row_scan=false))]
    fn decode_batch<'py>(
        &self,
        py: Python<'py>,
        indices: Vec<usize>,
        dtype: &str,
        missing_value: f64,
        apply_alternative_row_scan: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if indices.is_empty() {
            return match dtype {
                "float32" | "f32" => Ok(PyArray2::<f32>::zeros(py, [0, 0], false).into_any()),
                "float64" | "f64" => Ok(PyArray2::<f64>::zeros(py, [0, 0], false).into_any()),
                other => Err(PyValueError::new_err(format!(
                    "unsupported dtype '{other}', expected 'float32' or 'float64'"
                ))),
            };
        }
        for &idx in &indices {
            if idx >= self.metas.len() {
                return Err(PyIndexError::new_err(format!(
                    "submessage index {idx} out of range (len={})",
                    self.metas.len()
                )));
            }
        }
        let stride = self.metas[indices[0]].grid.number_of_points;
        for &idx in &indices[1..] {
            if self.metas[idx].grid.number_of_points != stride {
                return Err(PyValueError::new_err(format!(
                    "decode_batch requires uniform numberOfPoints across indices (expected {stride}, got {} at index {idx})",
                    self.metas[idx].grid.number_of_points
                )));
            }
        }

        let opts = DecodeOptions {
            missing_value,
            apply_alternative_row_scan,
        };
        let file = Arc::clone(&self.file);
        let metas = Arc::clone(&self.metas);
        let rows = indices.len();
        let len = rows
            .checked_mul(stride)
            .ok_or_else(|| PyValueError::new_err("batch decode buffer size overflow"))?;

        match dtype {
            "float32" | "f32" => {
                if stride == 0 {
                    return Ok(PyArray2::<f32>::zeros(py, [rows, 0], false).into_any());
                }
                let arr = unsafe { PyArray2::<f32>::new(py, [rows, stride], false) };
                let ptr = SendMutPtr(arr.data());
                py.detach(move || {
                    let _ = &ptr;
                    let subs = file.submessages();
                    let targets: Vec<(&SubmessageRef, &GridInfo)> = indices
                        .iter()
                        .map(|&idx| (&subs[idx], &metas[idx].grid))
                        .collect();
                    let out_slice = unsafe { std::slice::from_raw_parts_mut(ptr.0, len) };
                    decode_batch_f32_managed(&file, &targets, stride, opts, out_slice)
                })
                .map_err(|e| decode_err_to_py(py, e))?;
                Ok(arr.into_any())
            }
            "float64" | "f64" => {
                if stride == 0 {
                    return Ok(PyArray2::<f64>::zeros(py, [rows, 0], false).into_any());
                }
                let arr = unsafe { PyArray2::<f64>::new(py, [rows, stride], false) };
                let ptr = SendMutPtr(arr.data());
                py.detach(move || {
                    let _ = &ptr;
                    let subs = file.submessages();
                    let targets: Vec<(&SubmessageRef, &GridInfo)> = indices
                        .iter()
                        .map(|&idx| (&subs[idx], &metas[idx].grid))
                        .collect();
                    let out_slice = unsafe { std::slice::from_raw_parts_mut(ptr.0, len) };
                    decode_batch_f64_managed(&file, &targets, stride, opts, out_slice)
                })
                .map_err(|e| decode_err_to_py(py, e))?;
                Ok(arr.into_any())
            }
            other => Err(PyValueError::new_err(format!(
                "unsupported dtype '{other}', expected 'float32' or 'float64'"
            ))),
        }
    }

    fn raw_message_bytes<'py>(
        &self,
        py: Python<'py>,
        index: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        let sub = &self.file.submessages()[index];
        let raw = &self.file.as_bytes()[sub.msg_offset..sub.msg_offset + sub.msg_len];
        Ok(PyBytes::new(py, raw))
    }

    fn grid_coordinates<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyDict>> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        let coords =
            build_grid_coordinates(&self.metas[index].grid).map_err(|e| decode_err_to_py(py, e))?;
        let d = PyDict::new(py);
        match coords {
            GridCoordinates::Regular1D {
                latitudes,
                longitudes,
            } => {
                d.set_item("kind", "regular_1d")?;
                d.set_item("latitudes", PyArray1::from_vec(py, latitudes))?;
                d.set_item("longitudes", PyArray1::from_vec(py, longitudes))?;
            }
            GridCoordinates::Regular2D {
                ny,
                nx,
                latitudes,
                longitudes,
            } => {
                d.set_item("kind", "regular_2d")?;
                let lat_arr = PyArray2::<f64>::zeros(py, [ny, nx], false);
                let lon_arr = PyArray2::<f64>::zeros(py, [ny, nx], false);
                unsafe {
                    lat_arr.as_slice_mut()?.copy_from_slice(&latitudes);
                    lon_arr.as_slice_mut()?.copy_from_slice(&longitudes);
                }
                d.set_item("latitudes", lat_arr)?;
                d.set_item("longitudes", lon_arr)?;
            }
            GridCoordinates::Reduced1D {
                latitudes,
                longitudes,
            } => {
                d.set_item("kind", "reduced_1d")?;
                d.set_item("latitudes", PyArray1::from_vec(py, latitudes))?;
                d.set_item("longitudes", PyArray1::from_vec(py, longitudes))?;
            }
            GridCoordinates::Spectral { j, k, m } => {
                d.set_item("kind", "spectral")?;
                d.set_item("J", j)?;
                d.set_item("K", k)?;
                d.set_item("M", m)?;
            }
            GridCoordinates::UnsupportedProjection { grid_type } => {
                d.set_item("kind", "unsupported")?;
                d.set_item("gridType", grid_type)?;
            }
        }
        Ok(d)
    }
}

fn load_registry_with_opt_overlay(
    definitions_path: Option<Vec<String>>,
) -> PyResult<Option<Registry>> {
    let Some(paths) = definitions_path else {
        return Ok(None);
    };
    if paths.is_empty() {
        return Ok(None);
    }
    let pbufs: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    let reg = Registry::global()
        .with_overlay_paths(&pbufs)
        .map_err(|e| PyIOError::new_err(e.to_string()))?;
    Ok(Some(reg))
}

#[pyfunction]
fn registry_info<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let info = Registry::global().info();
    let d = PyDict::new(py);
    d.set_item("eccodes_version", info.eccodes_version)?;
    d.set_item("inflate_ms", info.inflate_ms)?;
    d.set_item("compressed_bytes", info.compressed_bytes)?;
    d.set_item("estimated_heap_bytes", info.estimated_heap_bytes)?;
    d.set_item("string_count", info.string_count)?;
    d.set_item("key_count", info.key_count)?;
    d.set_item("unique_predicates", info.unique_predicates)?;
    d.set_item("total_rule_entries", info.total_rule_entries)?;
    d.set_item("scope_count", info.scope_count)?;
    d.set_item("code_table_count", info.code_table_count)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (path, prefer_local=false, definitions_path=None))]
fn probe_file_metadata<'py>(
    py: Python<'py>,
    path: &str,
    prefer_local: bool,
    definitions_path: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyList>> {
    let path_owned = path.to_string();
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;

    let results = py
        .detach(move || {
            let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
            probe_file(Path::new(&path_owned), reg, prefer_local)
        })
        .map_err(|e| PyIOError::new_err(e.to_string()))?;

    let list = PyList::empty(py);
    for meta in &results {
        list.append(resolved_to_pydict(py, meta)?)?;
    }
    Ok(list)
}

#[pyfunction]
#[pyo3(signature = (edition, fields, prefer_local=false, definitions_path=None))]
fn resolve_metadata<'py>(
    py: Python<'py>,
    edition: u8,
    fields: HashMap<String, i64>,
    prefer_local: bool,
    definitions_path: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());

    let meta = match edition {
        1 => {
            let mut g1 = Grib1Fields::default();
            g1.prefer_local_concepts = prefer_local;
            g1.step_units = fields.get("stepUnits").copied().unwrap_or(1);
            g1.table2_version = fields.get("table2Version").copied().unwrap_or(128);
            g1.centre = fields.get("centre").copied().unwrap_or(98);
            g1.sub_centre = fields.get("subCentre").copied().unwrap_or(0);
            g1.indicator_of_parameter = fields.get("indicatorOfParameter").copied().unwrap_or(0);
            g1.indicator_of_type_of_level =
                fields.get("indicatorOfTypeOfLevel").copied().unwrap_or(1);
            g1.level = fields.get("level").copied();
            g1.time_range_indicator = fields.get("timeRangeIndicator").copied().unwrap_or(0);
            g1.unit_of_time_range = fields.get("unitOfTimeRange").copied().unwrap_or(1);
            g1.p1 = fields.get("P1").copied().unwrap_or(0);
            g1.p2 = fields.get("P2").copied().unwrap_or(0);
            g1.century = fields
                .get("centuryOfReferenceTimeOfData")
                .copied()
                .unwrap_or(21);
            g1.year_of_century = fields.get("yearOfCentury").copied().unwrap_or(1);
            g1.month = fields.get("month").copied().unwrap_or(1);
            g1.day = fields.get("day").copied().unwrap_or(1);
            g1.hour = fields.get("hour").copied().unwrap_or(0);
            g1.minute = fields.get("minute").copied().unwrap_or(0);
            g1.grid_definition = fields.get("gridDefinition").copied().unwrap_or(0);
            g1.mars_class = fields.get("marsClass").copied();
            g1.mars_type = fields.get("marsType").copied();
            g1.mars_stream = fields.get("marsStream").copied();
            resolve_grib1(reg, &g1)
        }
        2 => {
            let mut g2 = Grib2Fields::default();
            g2.prefer_local_concepts = prefer_local;
            g2.discipline = fields.get("discipline").copied().unwrap_or(0);
            g2.centre = fields.get("centre").copied().unwrap_or(98);
            g2.sub_centre = fields.get("subCentre").copied().unwrap_or(0);
            g2.tables_version = fields.get("tablesVersion").copied().unwrap_or(35);
            g2.parameter_category = fields.get("parameterCategory").copied().unwrap_or(0);
            g2.parameter_number = fields.get("parameterNumber").copied().unwrap_or(0);
            g2.product_definition_template_number = fields
                .get("productDefinitionTemplateNumber")
                .copied()
                .unwrap_or(0);
            g2.type_of_first_fixed_surface = fields.get("typeOfFirstFixedSurface").copied();
            g2.scale_factor_of_first_fixed_surface =
                fields.get("scaleFactorOfFirstFixedSurface").copied();
            g2.scaled_value_of_first_fixed_surface =
                fields.get("scaledValueOfFirstFixedSurface").copied();
            g2.type_of_second_fixed_surface = fields.get("typeOfSecondFixedSurface").copied();
            g2.scale_factor_of_second_fixed_surface =
                fields.get("scaleFactorOfSecondFixedSurface").copied();
            g2.scaled_value_of_second_fixed_surface =
                fields.get("scaledValueOfSecondFixedSurface").copied();
            g2.mars_class = fields.get("marsClass").copied();
            g2.mars_type = fields.get("marsType").copied();
            g2.mars_stream = fields.get("marsStream").copied();
            g2.production_status = fields
                .get("productionStatusOfProcessedData")
                .copied()
                .unwrap_or(0);
            g2.type_of_processed_data = fields.get("typeOfProcessedData").copied().unwrap_or(255);
            g2.background_process = fields.get("backgroundProcess").copied().unwrap_or(255);
            g2.generating_process_identifier = fields
                .get("generatingProcessIdentifier")
                .copied()
                .unwrap_or(0);
            g2.forecast_time = fields.get("forecastTime").copied().unwrap_or(0);
            g2.year = fields.get("year").copied().unwrap_or(2024);
            g2.month = fields.get("month").copied().unwrap_or(1);
            g2.day = fields.get("day").copied().unwrap_or(1);
            g2.hour = fields.get("hour").copied().unwrap_or(0);
            g2.minute = fields.get("minute").copied().unwrap_or(0);
            g2.step_units = fields.get("stepUnits").copied();
            resolve_grib2(reg, &g2)
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported GRIB edition {other}"
            )));
        }
    };
    resolved_to_pydict(py, &meta)
}

#[pymodule]
fn _gribx_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<GribIndex>()?;
    m.add(
        "UnsupportedPackingError",
        m.py().get_type::<UnsupportedPackingError>(),
    )?;
    m.add(
        "PrecisionLimitError",
        m.py().get_type::<PrecisionLimitError>(),
    )?;
    m.add_function(wrap_pyfunction!(registry_info, m)?)?;
    m.add_function(wrap_pyfunction!(probe_file_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_metadata, m)?)?;
    Ok(())
}
