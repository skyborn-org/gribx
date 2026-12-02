//! PyO3 extension module (`gribx._gribx_rs`) exposing single-source versioning,
//! compiled `ecCodes 2.50.0` registry info, lock-free `Mmap` `GribIndex`, and
//! zero-copy direct-into-NumPy Rayon decoders.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::hash::{Hash, Hasher};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn};
use pyo3::create_exception;
use pyo3::exceptions::{PyIOError, PyIndexError, PyNotImplementedError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyBytesMethods, PyDict, PyList, PyString, PyTuple};

use gribx_core::{
    build_grid_coordinates, decode_batch_f32_managed, decode_batch_f64_managed, decode_submessage,
    encode_and_write_grib2_wavefront, encode_from_template, encode_grib2_message,
    encode_surface_level, probe_file, step_type_to_stat_proc, DecodeError, DecodeOptions,
    EncodeError, EncodeJob, EnsembleSpec, Grib2EncodeSpec, GribFile, GridCoordinates, GridInfo,
    GridSpec, InputValues, OutputSlice, PackingSpec, StatisticalSpec, SubmessageMeta,
    SubmessageRef, DEFAULT_WRITE_WAVEFRONT_BYTES,
};
use gribx_registry::{
    resolve_grib1, resolve_grib2, type_of_level_to_grib2_surface, Grib1Fields, Grib2Fields,
    Registry, ResolvedMetadata, StepValue,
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
        self.raw_message(py, index)
    }

    fn raw_message<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyBytes>> {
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

fn encode_err_to_py(err: EncodeError) -> PyErr {
    match err {
        EncodeError::Io { .. } => PyIOError::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

fn extract_f64_values(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(arr1) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        if let Ok(sl) = arr1.as_slice() {
            return Ok(sl.to_vec());
        }
        return Ok(arr1.as_array().iter().copied().collect());
    }
    if let Ok(arrd) = obj.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        if let Ok(sl) = arrd.as_slice() {
            return Ok(sl.to_vec());
        }
        return Ok(arrd.as_array().iter().copied().collect());
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        return Ok(arr32.as_array().iter().map(|&x| x as f64).collect());
    }
    obj.extract::<Vec<f64>>()
}

fn parse_packing_spec(
    packing: &str,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    precision: u8,
) -> PyResult<PackingSpec> {
    match packing {
        "simple" | "grid_simple" => Ok(PackingSpec::Simple {
            bits_per_value,
            decimal_scale_factor,
        }),
        "ieee" | "grid_ieee" => Ok(PackingSpec::Ieee { precision }),
        "png" | "grid_png" => Ok(PackingSpec::Png {
            bits_per_value,
            decimal_scale_factor,
        }),
        other => Err(PyValueError::new_err(format!(
            "unsupported GRIB2 packing '{other}', expected 'simple', 'ieee', or 'png'"
        ))),
    }
}

fn dict_opt_item<'py>(
    d: &Bound<'py, PyDict>,
    keys: &[&str],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    for &k in keys {
        if let Some(v) = d.get_item(k)? {
            if !v.is_none() {
                return Ok(Some(v));
            }
        }
    }
    Ok(None)
}

fn dict_opt_i64(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<i64>> {
    let Some(v) = dict_opt_item(d, keys)? else {
        return Ok(None);
    };
    if v.is_instance_of::<PyBool>() {
        return Ok(Some(i64::from(v.extract::<bool>()?)));
    }
    v.extract::<i64>().map(Some)
}

fn dict_opt_u8(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<u8>> {
    let Some(val) = dict_opt_i64(d, keys)? else {
        return Ok(None);
    };
    u8::try_from(val).map(Some).map_err(|_| {
        PyValueError::new_err(format!(
            "metadata key '{}'={val} out of u8 range (0..=255)",
            keys[0]
        ))
    })
}

fn dict_opt_u16(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<u16>> {
    let Some(val) = dict_opt_i64(d, keys)? else {
        return Ok(None);
    };
    u16::try_from(val).map(Some).map_err(|_| {
        PyValueError::new_err(format!("metadata key '{}'={val} out of u16 range", keys[0]))
    })
}

fn dict_opt_u32(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<u32>> {
    let Some(val) = dict_opt_i64(d, keys)? else {
        return Ok(None);
    };
    u32::try_from(val).map(Some).map_err(|_| {
        PyValueError::new_err(format!("metadata key '{}'={val} out of u32 range", keys[0]))
    })
}

fn dict_opt_f64(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<f64>> {
    let Some(v) = dict_opt_item(d, keys)? else {
        return Ok(None);
    };
    v.extract::<f64>().map(Some)
}

fn dict_opt_str(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<String>> {
    let Some(v) = dict_opt_item(d, keys)? else {
        return Ok(None);
    };
    v.extract::<String>().map(Some)
}

fn dict_opt_bool(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<bool>> {
    let Some(v) = dict_opt_item(d, keys)? else {
        return Ok(None);
    };
    if let Ok(b) = v.extract::<bool>() {
        return Ok(Some(b));
    }
    Ok(Some(v.extract::<i64>()? != 0))
}

fn parse_step_unit_code(d: &Bound<'_, PyDict>) -> PyResult<u8> {
    let Some(v) = dict_opt_item(d, &["stepUnits", "indicatorOfUnitOfTimeRange"])? else {
        return Ok(1);
    };
    if let Ok(code) = v.extract::<i64>() {
        return u8::try_from(code)
            .map_err(|_| PyValueError::new_err(format!("stepUnits {code} out of u8 range")));
    }
    let text = v.extract::<String>()?;
    match text.as_str() {
        "m" => Ok(0),
        "h" => Ok(1),
        "D" | "d" => Ok(2),
        "M" => Ok(3),
        "Y" | "y" => Ok(4),
        "3h" => Ok(10),
        "6h" => Ok(11),
        "12h" => Ok(12),
        "s" => Ok(13),
        "15m" => Ok(14),
        "30m" => Ok(15),
        other => Err(PyValueError::new_err(format!(
            "unsupported stepUnits string '{other}'"
        ))),
    }
}

fn parse_grib2_encode_spec(
    meta: Option<&Bound<'_, PyDict>>,
    n_values: usize,
) -> PyResult<Grib2EncodeSpec> {
    let Some(d) = meta else {
        return Err(PyValueError::new_err(
            "meta dict is required when template is not provided",
        ));
    };
    let reg = Registry::global();
    let mut spec = Grib2EncodeSpec::default();

    // Section 1: centre / tables / date / time / processed data type
    if let Some(v) = dict_opt_item(d, &["centre"])? {
        if let Ok(code) = v.extract::<i64>() {
            spec.centre = u16::try_from(code).map_err(|_| {
                PyValueError::new_err(format!("centre code {code} out of u16 range"))
            })?;
        } else {
            let abbrev = v.extract::<String>()?;
            let code = reg.centre_code(2, &abbrev).ok_or_else(|| {
                PyValueError::new_err(format!("unknown GRIB2 centre abbreviation '{abbrev}'"))
            })?;
            spec.centre = code as u16;
        }
    }
    if let Some(sc) = dict_opt_u16(d, &["subCentre"])? {
        spec.sub_centre = sc;
    }
    if let Some(tv) = dict_opt_u8(d, &["tablesVersion"])? {
        spec.tables_version = tv;
    }
    if let Some(ltv) = dict_opt_u8(d, &["localTablesVersion"])? {
        spec.local_tables_version = ltv;
    }
    if let Some(srt) = dict_opt_u8(d, &["significanceOfReferenceTime"])? {
        spec.significance_of_reference_time = srt;
    }
    if let Some(ps) = dict_opt_u8(d, &["productionStatusOfProcessedData"])? {
        spec.production_status = ps;
    }
    if let Some(topd) = dict_opt_u8(d, &["typeOfProcessedData"])? {
        spec.type_of_processed_data = topd;
    } else if let Some(dt) = dict_opt_str(d, &["dataType"])? {
        spec.type_of_processed_data = match dt.as_str() {
            "an" => 0,
            "fc" => 1,
            "af" => 2,
            "cf" => 3,
            "pf" => 4,
            "em" => 5,
            "es" => 6,
            other => reg
                .grib2_data_type_code(other)
                .and_then(|c| u8::try_from(c).ok())
                .ok_or_else(|| {
                    PyValueError::new_err(format!("unknown GRIB2 dataType '{other}'"))
                })?,
        };
    }

    if let Some(dd) = dict_opt_i64(d, &["dataDate"])? {
        spec.year = u16::try_from(dd / 10_000)
            .map_err(|_| PyValueError::new_err(format!("invalid dataDate {dd}")))?;
        spec.month = u8::try_from((dd / 100) % 100)
            .map_err(|_| PyValueError::new_err(format!("invalid month in dataDate {dd}")))?;
        spec.day = u8::try_from(dd % 100)
            .map_err(|_| PyValueError::new_err(format!("invalid day in dataDate {dd}")))?;
    } else {
        if let Some(y) = dict_opt_u16(d, &["year"])? {
            spec.year = y;
        }
        if let Some(m) = dict_opt_u8(d, &["month"])? {
            spec.month = m;
        }
        if let Some(day) = dict_opt_u8(d, &["day"])? {
            spec.day = day;
        }
    }
    if !(1..=12).contains(&spec.month) || !(1..=31).contains(&spec.day) {
        return Err(PyValueError::new_err(format!(
            "invalid calendar date {}-{:02}-{:02}",
            spec.year, spec.month, spec.day
        )));
    }

    if let Some(dt) = dict_opt_i64(d, &["dataTime"])? {
        let h = dt / 100;
        let m = dt % 100;
        if !(0..=23).contains(&h) || !(0..=59).contains(&m) {
            return Err(PyValueError::new_err(format!("invalid dataTime {dt}")));
        }
        spec.hour = h as u8;
        spec.minute = m as u8;
    } else {
        if let Some(h) = dict_opt_u8(d, &["hour"])? {
            spec.hour = h;
        }
        if let Some(m) = dict_opt_u8(d, &["minute"])? {
            spec.minute = m;
        }
    }
    if let Some(s) = dict_opt_u8(d, &["second"])? {
        spec.second = s;
    }

    // Parameter & level defaults
    let short_name = dict_opt_str(d, &["shortName"])?;
    let param_id = dict_opt_i64(d, &["paramId"])?;
    let mut type_of_level = dict_opt_str(d, &["typeOfLevel"])?;
    let mut level_val = dict_opt_f64(d, &["level"])?;

    let explicit_t1 = dict_opt_u8(d, &["typeOfFirstFixedSurface"])?;
    if explicit_t1.is_none() && type_of_level.is_none() {
        if let Some(sn) = short_name.as_deref() {
            match sn {
                "2t" | "2d" | "2r" | "2sh" => {
                    type_of_level = Some("heightAboveGround".to_string());
                    if level_val.is_none() {
                        level_val = Some(2.0);
                    }
                }
                "10u" | "10v" | "10si" | "10fg" => {
                    type_of_level = Some("heightAboveGround".to_string());
                    if level_val.is_none() {
                        level_val = Some(10.0);
                    }
                }
                "100u" | "100v" => {
                    type_of_level = Some("heightAboveGround".to_string());
                    if level_val.is_none() {
                        level_val = Some(100.0);
                    }
                }
                "msl" => {
                    type_of_level = Some("meanSea".to_string());
                }
                _ => {}
            }
        }
    }

    let disc_opt = dict_opt_u8(d, &["discipline"])?;
    let cat_opt = dict_opt_u8(d, &["parameterCategory"])?;
    let num_opt = dict_opt_u8(d, &["parameterNumber"])?;
    if let (Some(disc), Some(cat), Some(num)) = (disc_opt, cat_opt, num_opt) {
        spec.discipline = disc;
        spec.parameter_category = cat;
        spec.parameter_number = num;
    } else if short_name.is_some() || param_id.is_some() {
        let looked = reg
            .lookup_grib2_param(short_name.as_deref(), param_id, type_of_level.as_deref())
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "failed to resolve GRIB2 parameter triplet from shortName={short_name:?}, paramId={param_id:?}, typeOfLevel={type_of_level:?}"
                ))
            })?;
        spec.discipline = disc_opt.unwrap_or(looked.discipline);
        spec.parameter_category = cat_opt.unwrap_or(looked.parameter_category);
        spec.parameter_number = num_opt.unwrap_or(looked.parameter_number);
    } else {
        spec.discipline = disc_opt.unwrap_or(0);
        spec.parameter_category = cat_opt.unwrap_or(0);
        spec.parameter_number = num_opt.unwrap_or(0);
    }

    // Section 4: generating process, time, surfaces, ensemble, statistical, pv
    if let Some(tgp) = dict_opt_u8(d, &["typeOfGeneratingProcess"])? {
        spec.type_of_generating_process = tgp;
    }
    if let Some(bp) = dict_opt_u8(d, &["backgroundProcess"])? {
        spec.background_process = bp;
    }
    if let Some(gpi) = dict_opt_u8(d, &["generatingProcessIdentifier"])? {
        spec.generating_process_identifier = gpi;
    }

    spec.indicator_of_unit_of_time_range = parse_step_unit_code(d)?;
    let start_step = dict_opt_i64(d, &["startStep", "forecastTime"])?.unwrap_or(0);
    let end_step = dict_opt_i64(d, &["endStep"])?;
    spec.forecast_time = start_step;

    let step_type = dict_opt_str(d, &["stepType"])?;
    let explicit_stat = dict_opt_u8(d, &["typeOfStatisticalProcessing"])?;
    let stat_proc = explicit_stat.or_else(|| step_type.as_deref().and_then(step_type_to_stat_proc));
    if let Some(proc_code) = stat_proc {
        spec.statistical = Some(StatisticalSpec {
            type_of_statistical_processing: proc_code,
            end_step: end_step.unwrap_or(start_step),
            type_of_time_increment: dict_opt_u8(d, &["typeOfTimeIncrement"])?.unwrap_or(2),
        });
    }

    if let Some(num) = dict_opt_u8(d, &["number"])? {
        let total = dict_opt_u8(d, &["totalNumber"])?.unwrap_or(0);
        let ens_type =
            dict_opt_u8(d, &["typeOfEnsembleForecast"])?.unwrap_or(if num == 0 { 0 } else { 3 });
        spec.ensemble = Some(EnsembleSpec {
            type_of_ensemble_forecast: ens_type,
            perturbation_number: num,
            number_of_forecasts_in_ensemble: total,
        });
    }

    if let Some(t1) = explicit_t1 {
        spec.type_of_first_fixed_surface = t1;
        let explicit_sf1 = dict_opt_i64(d, &["scaleFactorOfFirstFixedSurface"])?
            .map(|v| i8::try_from(v).map_err(|_| PyValueError::new_err("scaleFactor1 out of i8")))
            .transpose()?;
        let explicit_sv1 = dict_opt_u32(d, &["scaledValueOfFirstFixedSurface"])?;
        if explicit_sf1.is_some() || explicit_sv1.is_some() {
            spec.scale_factor_of_first_fixed_surface = explicit_sf1;
            spec.scaled_value_of_first_fixed_surface = explicit_sv1;
        } else if let Some(lvl) = level_val {
            let mult = if t1 == 100 && type_of_level.as_deref() != Some("isobaricInPa") {
                100.0
            } else {
                1.0
            };
            let (sf, sv) = encode_surface_level(lvl * mult, t1, spec.production_status)
                .map_err(encode_err_to_py)?;
            spec.scale_factor_of_first_fixed_surface = sf;
            spec.scaled_value_of_first_fixed_surface = sv;
        }
    } else {
        let tol = type_of_level.as_deref().unwrap_or("surface");
        let (surf, mult) = type_of_level_to_grib2_surface(tol).ok_or_else(|| {
            PyValueError::new_err(format!("unsupported GRIB2 typeOfLevel '{tol}'"))
        })?;
        spec.type_of_first_fixed_surface = surf;
        let lvl = level_val.unwrap_or(0.0);
        let (sf, sv) = encode_surface_level(lvl * mult, surf, spec.production_status)
            .map_err(encode_err_to_py)?;
        spec.scale_factor_of_first_fixed_surface =
            dict_opt_i64(d, &["scaleFactorOfFirstFixedSurface"])?
                .map(|v| {
                    i8::try_from(v).map_err(|_| PyValueError::new_err("scaleFactor1 out of i8"))
                })
                .transpose()?
                .or(sf);
        spec.scaled_value_of_first_fixed_surface =
            dict_opt_u32(d, &["scaledValueOfFirstFixedSurface"])?.or(sv);
    }

    if let Some(t2) = dict_opt_u8(d, &["typeOfSecondFixedSurface"])? {
        spec.type_of_second_fixed_surface = t2;
    }
    if let Some(sf2) = dict_opt_i64(d, &["scaleFactorOfSecondFixedSurface"])? {
        spec.scale_factor_of_second_fixed_surface =
            Some(i8::try_from(sf2).map_err(|_| PyValueError::new_err("scaleFactor2 out of i8"))?);
    }
    if let Some(sv2) = dict_opt_u32(d, &["scaledValueOfSecondFixedSurface"])? {
        spec.scaled_value_of_second_fixed_surface = Some(sv2);
    }

    if let Some(pv_obj) = dict_opt_item(d, &["pv"])? {
        let pv_f64 = extract_f64_values(&pv_obj)?;
        spec.pv = pv_f64.into_iter().map(|v| v as f32).collect();
    }

    // Section 3: earth shape & grid
    if let Some(shape) = dict_opt_u8(d, &["shapeOfTheEarth"])? {
        spec.shape_of_the_earth = shape;
    }
    spec.earth_radius_metres = dict_opt_f64(d, &["earthRadiusInMetres"])?;

    let grid_type = dict_opt_str(d, &["gridType"])?.unwrap_or_else(|| "regular_ll".to_string());
    let i_neg = dict_opt_bool(d, &["iScansNegatively"])?.unwrap_or(false);
    let j_pos = dict_opt_bool(d, &["jScansPositively"])?.unwrap_or(false);
    let j_consec = dict_opt_bool(d, &["jPointsAreConsecutive"])?.unwrap_or(false);
    let alt_row = dict_opt_bool(d, &["alternativeRowScanning"])?.unwrap_or(false);
    let uv_rel = dict_opt_bool(d, &["uvRelativeToGrid"])?.unwrap_or(false);

    spec.grid = match grid_type.as_str() {
        "regular_ll" => {
            let ni = dict_opt_u32(d, &["Ni", "Nx"])?
                .ok_or_else(|| PyValueError::new_err("regular_ll grid requires 'Ni' or 'Nx'"))?;
            let nj = dict_opt_u32(d, &["Nj", "Ny"])?
                .ok_or_else(|| PyValueError::new_err("regular_ll grid requires 'Nj' or 'Ny'"))?;
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("regular_ll requires 'latitudeOfFirstGridPointInDegrees'")
                })?;
            let lat_last =
                dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("regular_ll requires 'latitudeOfLastGridPointInDegrees'")
                })?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err(
                        "regular_ll requires 'longitudeOfFirstGridPointInDegrees'",
                    )
                })?;
            let lon_last =
                dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("regular_ll requires 'longitudeOfLastGridPointInDegrees'")
                })?;
            let di = dict_opt_f64(d, &["iDirectionIncrementInDegrees"])?;
            let dj = dict_opt_f64(d, &["jDirectionIncrementInDegrees"])?;
            GridSpec::RegularLl {
                ni,
                nj,
                lat_first,
                lat_last,
                lon_first,
                lon_last,
                di,
                dj,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "rotated_ll" => {
            let ni = dict_opt_u32(d, &["Ni", "Nx"])?
                .ok_or_else(|| PyValueError::new_err("rotated_ll grid requires 'Ni' or 'Nx'"))?;
            let nj = dict_opt_u32(d, &["Nj", "Ny"])?
                .ok_or_else(|| PyValueError::new_err("rotated_ll grid requires 'Nj' or 'Ny'"))?;
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("rotated_ll requires 'latitudeOfFirstGridPointInDegrees'")
                })?;
            let lat_last =
                dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("rotated_ll requires 'latitudeOfLastGridPointInDegrees'")
                })?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err(
                        "rotated_ll requires 'longitudeOfFirstGridPointInDegrees'",
                    )
                })?;
            let lon_last =
                dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("rotated_ll requires 'longitudeOfLastGridPointInDegrees'")
                })?;
            let di = dict_opt_f64(d, &["iDirectionIncrementInDegrees"])?;
            let dj = dict_opt_f64(d, &["jDirectionIncrementInDegrees"])?;
            let lat_south_pole =
                dict_opt_f64(d, &["latitudeOfSouthernPoleInDegrees"])?.unwrap_or(-90.0);
            let lon_south_pole =
                dict_opt_f64(d, &["longitudeOfSouthernPoleInDegrees"])?.unwrap_or(0.0);
            let angle_of_rotation = dict_opt_f64(d, &["angleOfRotationInDegrees"])?.unwrap_or(0.0);
            GridSpec::RotatedLl {
                ni,
                nj,
                lat_first,
                lat_last,
                lon_first,
                lon_last,
                di,
                dj,
                lat_south_pole,
                lon_south_pole,
                angle_of_rotation,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "regular_gg" => {
            let ni = dict_opt_u32(d, &["Ni", "Nx"])?
                .ok_or_else(|| PyValueError::new_err("regular_gg grid requires 'Ni' or 'Nx'"))?;
            let nj = dict_opt_u32(d, &["Nj", "Ny"])?
                .ok_or_else(|| PyValueError::new_err("regular_gg grid requires 'Nj' or 'Ny'"))?;
            let n = dict_opt_u32(d, &["N"])?.unwrap_or(nj / 2);
            let lat_first = dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?;
            let lat_last = dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lon_last = dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?;
            let di = dict_opt_f64(d, &["iDirectionIncrementInDegrees"])?;
            GridSpec::RegularGg {
                ni,
                nj,
                n,
                lat_first,
                lat_last,
                lon_first,
                lon_last,
                di,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "reduced_gg" => {
            let pl_obj = dict_opt_item(d, &["pl"])?
                .ok_or_else(|| PyValueError::new_err("reduced_gg grid requires 'pl' list"))?;
            let pl_i64: Vec<i64> = pl_obj.extract()?;
            let mut pl = Vec::with_capacity(pl_i64.len());
            for v in pl_i64 {
                pl.push(u16::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("reduced_gg pl entry {v} out of u16 range"))
                })?);
            }
            let n = dict_opt_u32(d, &["N"])?.unwrap_or((pl.len() / 2) as u32);
            let lat_first = dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?;
            let lat_last = dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lon_last = dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?;
            GridSpec::ReducedGg {
                n,
                pl,
                lat_first,
                lat_last,
                lon_first,
                lon_last,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "mercator" => {
            let ni = dict_opt_u32(d, &["Ni", "Nx"])?
                .ok_or_else(|| PyValueError::new_err("mercator grid requires 'Ni' or 'Nx'"))?;
            let nj = dict_opt_u32(d, &["Nj", "Ny"])?
                .ok_or_else(|| PyValueError::new_err("mercator grid requires 'Nj' or 'Ny'"))?;
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("mercator requires 'latitudeOfFirstGridPointInDegrees'")
                })?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("mercator requires 'longitudeOfFirstGridPointInDegrees'")
                })?;
            let lat_last =
                dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("mercator requires 'latitudeOfLastGridPointInDegrees'")
                })?;
            let lon_last =
                dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("mercator requires 'longitudeOfLastGridPointInDegrees'")
                })?;
            let lad = dict_opt_f64(d, &["LaDInDegrees"])?.unwrap_or(0.0);
            let orientation_of_grid = dict_opt_f64(
                d,
                &[
                    "orientationOfTheGridInDegrees",
                    "orientationOfGridInDegrees",
                ],
            )?
            .unwrap_or(0.0);
            let dx_metres = dict_opt_f64(d, &["DxInMetres", "DiInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("mercator requires 'DxInMetres' or 'DiInMetres'")
            })?;
            let dy_metres = dict_opt_f64(d, &["DyInMetres", "DjInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("mercator requires 'DyInMetres' or 'DjInMetres'")
            })?;
            GridSpec::Mercator {
                ni,
                nj,
                lat_first,
                lon_first,
                lat_last,
                lon_last,
                lad,
                orientation_of_grid,
                dx_metres,
                dy_metres,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "polar_stereographic" => {
            let nx = dict_opt_u32(d, &["Nx", "Ni"])?.ok_or_else(|| {
                PyValueError::new_err("polar_stereographic grid requires 'Nx' or 'Ni'")
            })?;
            let ny = dict_opt_u32(d, &["Ny", "Nj"])?.ok_or_else(|| {
                PyValueError::new_err("polar_stereographic grid requires 'Ny' or 'Nj'")
            })?;
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err(
                        "polar_stereographic requires 'latitudeOfFirstGridPointInDegrees'",
                    )
                })?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err(
                        "polar_stereographic requires 'longitudeOfFirstGridPointInDegrees'",
                    )
                })?;
            let lad = dict_opt_f64(d, &["LaDInDegrees"])?.unwrap_or(60.0);
            let lov = dict_opt_f64(
                d,
                &[
                    "LoVInDegrees",
                    "orientationOfTheGridInDegrees",
                    "orientationOfGridInDegrees",
                ],
            )?
            .unwrap_or(0.0);
            let dx_metres = dict_opt_f64(d, &["DxInMetres", "DiInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("polar_stereographic requires 'DxInMetres'")
            })?;
            let dy_metres = dict_opt_f64(d, &["DyInMetres", "DjInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("polar_stereographic requires 'DyInMetres'")
            })?;
            let south_pole_on_plane =
                dict_opt_bool(d, &["southPoleOnPlane", "projectionCentreFlag"])?.unwrap_or(false);
            GridSpec::PolarStereographic {
                nx,
                ny,
                lat_first,
                lon_first,
                lad,
                lov,
                dx_metres,
                dy_metres,
                south_pole_on_plane,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "lambert" => {
            let nx = dict_opt_u32(d, &["Nx", "Ni"])?
                .ok_or_else(|| PyValueError::new_err("lambert grid requires 'Nx' or 'Ni'"))?;
            let ny = dict_opt_u32(d, &["Ny", "Nj"])?
                .ok_or_else(|| PyValueError::new_err("lambert grid requires 'Ny' or 'Nj'"))?;
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("lambert requires 'latitudeOfFirstGridPointInDegrees'")
                })?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("lambert requires 'longitudeOfFirstGridPointInDegrees'")
                })?;
            let lad = dict_opt_f64(d, &["LaDInDegrees"])?.unwrap_or(45.0);
            let lov = dict_opt_f64(d, &["LoVInDegrees"])?.unwrap_or(0.0);
            let dx_metres = dict_opt_f64(d, &["DxInMetres", "DiInMetres"])?
                .ok_or_else(|| PyValueError::new_err("lambert requires 'DxInMetres'"))?;
            let dy_metres = dict_opt_f64(d, &["DyInMetres", "DjInMetres"])?
                .ok_or_else(|| PyValueError::new_err("lambert requires 'DyInMetres'"))?;
            let latin1 = dict_opt_f64(d, &["Latin1InDegrees"])?.unwrap_or(lad);
            let latin2 = dict_opt_f64(d, &["Latin2InDegrees"])?.unwrap_or(latin1);
            let lat_south_pole =
                dict_opt_f64(d, &["latitudeOfSouthernPoleInDegrees"])?.unwrap_or(-90.0);
            let lon_south_pole =
                dict_opt_f64(d, &["longitudeOfSouthernPoleInDegrees"])?.unwrap_or(0.0);
            let south_pole_on_plane =
                dict_opt_bool(d, &["southPoleOnPlane", "projectionCentreFlag"])?.unwrap_or(false);
            GridSpec::Lambert {
                nx,
                ny,
                lat_first,
                lon_first,
                lad,
                lov,
                dx_metres,
                dy_metres,
                latin1,
                latin2,
                lat_south_pole,
                lon_south_pole,
                south_pole_on_plane,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "sh" => {
            let j = dict_opt_u32(d, &["J", "pentagonalResolutionParameterJ"])?
                .ok_or_else(|| PyValueError::new_err("sh grid requires 'J'"))?;
            let k = dict_opt_u32(d, &["K", "pentagonalResolutionParameterK"])?.unwrap_or(j);
            let m = dict_opt_u32(d, &["M", "pentagonalResolutionParameterM"])?.unwrap_or(j);
            GridSpec::SphericalHarmonics { j, k, m }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported GRIB2 gridType '{other}'"
            )));
        }
    };

    let (expected, _, _) = spec.grid.expected_points().map_err(encode_err_to_py)?;
    if expected != n_values {
        return Err(PyValueError::new_err(format!(
            "grid point count mismatch: expected {expected} values for gridType='{grid_type}', got {n_values}"
        )));
    }
    Ok(spec)
}

#[pyfunction]
#[pyo3(signature = (short_name=None, param_id=None, type_of_level=None))]
fn lookup_grib2_param<'py>(
    py: Python<'py>,
    short_name: Option<&str>,
    param_id: Option<i64>,
    type_of_level: Option<&str>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(spec) = Registry::global().lookup_grib2_param(short_name, param_id, type_of_level)
    else {
        return Ok(None);
    };
    let d = PyDict::new(py);
    d.set_item("discipline", spec.discipline)?;
    d.set_item("parameterCategory", spec.parameter_category)?;
    d.set_item("parameterNumber", spec.parameter_number)?;
    Ok(Some(d))
}

enum SendValues {
    BorrowedF32 { ptr: *const f32, len: usize },
    BorrowedF64 { ptr: *const f64, len: usize },
    OwnedF32(Vec<f32>),
    OwnedF64(Vec<f64>),
}

// SAFETY: Borrowed pointers point to Python NumPy/byte buffers pinned in `_owners`
// outside `py.detach(...)` for the entire duration of the Rust encode call.
unsafe impl Send for SendValues {}
// SAFETY: Read-only slice access across Rayon worker threads while `_owners` stays pinned.
unsafe impl Sync for SendValues {}

impl SendValues {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::BorrowedF32 { len, .. } | Self::BorrowedF64 { len, .. } => *len,
            Self::OwnedF32(v) => v.len(),
            Self::OwnedF64(v) => v.len(),
        }
    }

    #[inline]
    unsafe fn as_input_values(&self) -> InputValues<'_> {
        match self {
            Self::BorrowedF32 { ptr, len } => {
                if *len == 0 {
                    InputValues::F32(&[])
                } else {
                    InputValues::F32(unsafe { std::slice::from_raw_parts(*ptr, *len) })
                }
            }
            Self::BorrowedF64 { ptr, len } => {
                if *len == 0 {
                    InputValues::F64(&[])
                } else {
                    InputValues::F64(unsafe { std::slice::from_raw_parts(*ptr, *len) })
                }
            }
            Self::OwnedF32(v) => InputValues::F32(v.as_slice()),
            Self::OwnedF64(v) => InputValues::F64(v.as_slice()),
        }
    }
}

enum SendBytes {
    Borrowed { ptr: *const u8, len: usize },
    Owned(Vec<u8>),
}

// SAFETY: Borrowed pointers stay pinned in `_owners` outside `py.detach(...)`.
unsafe impl Send for SendBytes {}
// SAFETY: Read-only slice access across Rayon worker threads.
unsafe impl Sync for SendBytes {}

impl SendBytes {
    #[inline]
    unsafe fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed { ptr, len } => {
                if *len == 0 {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }
                }
            }
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn extract_input_values<'py>(
    obj: &Bound<'py, PyAny>,
    owners: &mut Vec<Py<PyAny>>,
) -> PyResult<SendValues> {
    if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        if let Ok(sl) = arr32.as_slice() {
            let ptr = sl.as_ptr();
            let len = sl.len();
            owners.push(obj.clone().unbind());
            return Ok(SendValues::BorrowedF32 { ptr, len });
        }
        return Ok(SendValues::OwnedF32(
            arr32.as_array().iter().copied().collect(),
        ));
    }
    if let Ok(arr64) = obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        if let Ok(sl) = arr64.as_slice() {
            let ptr = sl.as_ptr();
            let len = sl.len();
            owners.push(obj.clone().unbind());
            return Ok(SendValues::BorrowedF64 { ptr, len });
        }
        return Ok(SendValues::OwnedF64(
            arr64.as_array().iter().copied().collect(),
        ));
    }
    Ok(SendValues::OwnedF64(obj.extract::<Vec<f64>>()?))
}

fn extract_bytes_slice<'py>(
    obj: &Bound<'py, PyAny>,
    owners: &mut Vec<Py<PyAny>>,
) -> PyResult<SendBytes> {
    if let Ok(py_bytes) = obj.cast::<PyBytes>() {
        let sl = py_bytes.as_bytes();
        let ptr = sl.as_ptr();
        let len = sl.len();
        owners.push(obj.clone().unbind());
        return Ok(SendBytes::Borrowed { ptr, len });
    }
    Ok(SendBytes::Owned(obj.extract::<Vec<u8>>()?))
}

#[pyfunction]
#[pyo3(
    name = "encode_grib2_message",
    signature = (values, meta, packing="simple", bits_per_value=16, decimal_scale_factor=0, precision=1, template=None)
)]
#[allow(clippy::too_many_arguments)]
fn encode_grib2_message_py<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    meta: Option<Bound<'py, PyDict>>,
    packing: &str,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    precision: u8,
    template: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut owners: Vec<Py<PyAny>> = Vec::with_capacity(2);
    let send_vals = extract_input_values(values, &mut owners)?;
    let pack_spec = parse_packing_spec(packing, bits_per_value, decimal_scale_factor, precision)?;
    let bytes = if let Some(tmpl_obj) = template {
        let send_tmpl = extract_bytes_slice(tmpl_obj, &mut owners)?;
        py.detach(move || unsafe {
            encode_from_template(send_tmpl.as_slice(), send_vals.as_input_values(), pack_spec)
        })
        .map_err(encode_err_to_py)?
    } else {
        let spec = parse_grib2_encode_spec(meta.as_ref(), send_vals.len())?;
        py.detach(move || unsafe {
            encode_grib2_message(send_vals.as_input_values(), &spec, pack_spec)
        })
        .map_err(encode_err_to_py)?
    };
    drop(owners);
    Ok(PyBytes::new(py, &bytes))
}

enum OwnedEncodeJob {
    FromSpec {
        values: SendValues,
        spec: Grib2EncodeSpec,
        packing: PackingSpec,
    },
    FromTemplate {
        template: SendBytes,
        values: SendValues,
        packing: PackingSpec,
    },
}

#[pyfunction]
#[pyo3(signature = (path, messages, mode="wb"))]
fn write_grib2_messages<'py>(
    py: Python<'py>,
    path: PathBuf,
    messages: &Bound<'py, PyAny>,
    mode: &str,
) -> PyResult<usize> {
    let append = match mode {
        "wb" | "w" => false,
        "ab" | "a" => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported file mode '{other}', expected 'wb' or 'ab'"
            )));
        }
    };

    let mut owners: Vec<Py<PyAny>> = Vec::new();
    let mut owned_jobs = Vec::new();
    for item_res in messages.try_iter()? {
        let item = item_res?;
        let tup = item.cast::<PyTuple>().map_err(|_| {
            PyValueError::new_err(
                "each message entry must be a 7-tuple (values, meta, packing, bpv, dec_scale, precision, template)",
            )
        })?;
        if tup.len() != 7 {
            return Err(PyValueError::new_err(format!(
                "each message entry must have 7 items, got {}",
                tup.len()
            )));
        }
        let values = extract_input_values(&tup.get_item(0)?, &mut owners)?;
        let meta_obj = tup.get_item(1)?;
        let meta_dict: Option<Bound<'_, PyDict>> = if meta_obj.is_none() {
            None
        } else {
            Some(meta_obj.extract()?)
        };
        let packing_str: String = tup.get_item(2)?.extract()?;
        let bpv: u8 = tup.get_item(3)?.extract()?;
        let dec_scale: i16 = tup.get_item(4)?.extract()?;
        let precision: u8 = tup.get_item(5)?.extract()?;
        let tmpl_obj = tup.get_item(6)?;
        let template: Option<SendBytes> = if tmpl_obj.is_none() {
            None
        } else {
            Some(extract_bytes_slice(&tmpl_obj, &mut owners)?)
        };

        let pack_spec = parse_packing_spec(&packing_str, bpv, dec_scale, precision)?;
        if let Some(tmpl) = template {
            owned_jobs.push(OwnedEncodeJob::FromTemplate {
                template: tmpl,
                values,
                packing: pack_spec,
            });
        } else {
            let spec = parse_grib2_encode_spec(meta_dict.as_ref(), values.len())?;
            owned_jobs.push(OwnedEncodeJob::FromSpec {
                values,
                spec,
                packing: pack_spec,
            });
        }
    }

    let path_display = path.display().to_string();
    let total_bytes = py
        .detach(move || -> Result<usize, EncodeError> {
            let jobs: Vec<EncodeJob<'_>> = owned_jobs
                .iter()
                .map(|j| match j {
                    OwnedEncodeJob::FromSpec {
                        values,
                        spec,
                        packing,
                    } => EncodeJob::FromSpec {
                        values: unsafe { values.as_input_values() },
                        spec,
                        packing: *packing,
                    },
                    OwnedEncodeJob::FromTemplate {
                        template,
                        values,
                        packing,
                    } => EncodeJob::FromTemplate {
                        template: unsafe { template.as_slice() },
                        values: unsafe { values.as_input_values() },
                        packing: *packing,
                    },
                })
                .collect();
            let file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(!append)
                .append(append)
                .open(&path)
                .map_err(|source| EncodeError::Io {
                    path: path_display.clone(),
                    source,
                })?;
            let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
            let written = encode_and_write_grib2_wavefront(
                &jobs,
                &mut writer,
                DEFAULT_WRITE_WAVEFRONT_BYTES,
                &path_display,
            )?;
            writer.flush().map_err(|source| EncodeError::Io {
                path: path_display.clone(),
                source,
            })?;
            Ok(written)
        })
        .map_err(encode_err_to_py)?;

    drop(owners);
    Ok(total_bytes)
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
    m.add_function(wrap_pyfunction!(lookup_grib2_param, m)?)?;
    m.add_function(wrap_pyfunction!(encode_grib2_message_py, m)?)?;
    m.add_function(wrap_pyfunction!(write_grib2_messages, m)?)?;
    Ok(())
}
