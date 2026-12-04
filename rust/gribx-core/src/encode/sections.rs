//! GRIB2 Section 0, 1, 3, 4, and 8 builders.

use gribx_registry::time::compute_validity_datetime;

use crate::encode::packing::{encode_signed1, encode_signed4};
use crate::error::EncodeError;
use crate::grid::gaussian_latitudes;
use crate::grids_ext::{build_extended_section3, ExtendedGridSpec};
use crate::pdt_ext::ExtendedPdtSpec;
use crate::projections::{build_projection_section3, ProjectionGrid};

#[derive(Debug, Clone)]
pub enum GridSpec {
    RegularLl {
        ni: u32,
        nj: u32,
        lat_first: f64,
        lat_last: f64,
        lon_first: f64,
        lon_last: f64,
        di: Option<f64>,
        dj: Option<f64>,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    RotatedLl {
        ni: u32,
        nj: u32,
        lat_first: f64,
        lat_last: f64,
        lon_first: f64,
        lon_last: f64,
        di: Option<f64>,
        dj: Option<f64>,
        lat_south_pole: f64,
        lon_south_pole: f64,
        angle_of_rotation: f64,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    RegularGg {
        ni: u32,
        nj: u32,
        n: u32,
        lat_first: Option<f64>,
        lat_last: Option<f64>,
        lon_first: f64,
        lon_last: Option<f64>,
        di: Option<f64>,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    ReducedGg {
        n: u32,
        pl: Vec<u16>,
        lat_first: Option<f64>,
        lat_last: Option<f64>,
        lon_first: f64,
        lon_last: Option<f64>,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    Mercator {
        ni: u32,
        nj: u32,
        lat_first: f64,
        lon_first: f64,
        lat_last: f64,
        lon_last: f64,
        lad: f64,
        orientation_of_grid: f64,
        dx_metres: f64,
        dy_metres: f64,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    PolarStereographic {
        nx: u32,
        ny: u32,
        lat_first: f64,
        lon_first: f64,
        lad: f64,
        lov: f64,
        dx_metres: f64,
        dy_metres: f64,
        south_pole_on_plane: bool,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    Lambert {
        nx: u32,
        ny: u32,
        lat_first: f64,
        lon_first: f64,
        lad: f64,
        lov: f64,
        dx_metres: f64,
        dy_metres: f64,
        latin1: f64,
        latin2: f64,
        lat_south_pole: f64,
        lon_south_pole: f64,
        south_pole_on_plane: bool,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    SphericalHarmonics {
        j: u32,
        k: u32,
        m: u32,
    },
    Healpix {
        nside: u32,
        ordering_convention: u8,
        lon_first: f64,
        grid_point_position: u8,
        scanning_mode: u8,
        uv_relative_to_grid: bool,
    },
    Projection(Box<ProjectionGrid>),
}

impl GridSpec {
    pub fn expected_points(&self) -> Result<(usize, Option<u32>, Option<u32>), EncodeError> {
        let checked_mul = |a: u32, b: u32| -> Result<usize, EncodeError> {
            (a as usize)
                .checked_mul(b as usize)
                .ok_or_else(|| EncodeError::InvalidParameter {
                    msg: format!("grid dimensions {a}x{b} overflow usize"),
                })
        };
        match self {
            Self::RegularLl { ni, nj, .. } | Self::RotatedLl { ni, nj, .. } => {
                Ok((checked_mul(*ni, *nj)?, Some(*ni), Some(*nj)))
            }
            Self::RegularGg { ni, nj, .. } => Ok((checked_mul(*ni, *nj)?, Some(*ni), Some(*nj))),
            Self::ReducedGg { pl, .. } => {
                let total: usize = pl.iter().map(|&v| v as usize).sum();
                Ok((total, None, Some(pl.len() as u32)))
            }
            Self::Mercator { ni, nj, .. } => Ok((checked_mul(*ni, *nj)?, Some(*ni), Some(*nj))),
            Self::PolarStereographic { nx, ny, .. } | Self::Lambert { nx, ny, .. } => {
                Ok((checked_mul(*nx, *ny)?, Some(*nx), Some(*ny)))
            }
            Self::SphericalHarmonics { j, k, m } => {
                let total = spectral_point_count(*j, *k, *m);
                Ok((total, None, None))
            }
            Self::Healpix { nside, .. } => {
                let total = (*nside as usize)
                    .checked_mul(*nside as usize)
                    .and_then(|v| v.checked_mul(12))
                    .ok_or_else(|| EncodeError::InvalidParameter {
                        msg: format!("HEALPix nside={nside} overflows usize"),
                    })?;
                Ok((total, None, None))
            }
            Self::Projection(proj) => match proj.as_ref() {
                ProjectionGrid::Laea(g) => Ok((checked_mul(g.nx, g.ny)?, Some(g.nx), Some(g.ny))),
                ProjectionGrid::Albers(g) => Ok((checked_mul(g.nx, g.ny)?, Some(g.nx), Some(g.ny))),
                ProjectionGrid::SpaceView(g) => {
                    Ok((checked_mul(g.nx, g.ny)?, Some(g.nx), Some(g.ny)))
                }
                ProjectionGrid::TransverseMercator(g) => {
                    Ok((checked_mul(g.ni, g.nj)?, Some(g.ni), Some(g.nj)))
                }
                ProjectionGrid::Unstructured(g) => Ok((g.number_of_points as usize, None, None)),
                ProjectionGrid::StretchedRotated(g) => {
                    if let Some(ref pl) = g.pl {
                        let total: usize = pl.iter().map(|&v| v as usize).sum();
                        Ok((total, None, Some(g.nj)))
                    } else {
                        let ni = g.ni.ok_or_else(|| EncodeError::InvalidParameter {
                            msg: "regular stretched/rotated grid requires ni".to_string(),
                        })?;
                        Ok((checked_mul(ni, g.nj)?, Some(ni), Some(g.nj)))
                    }
                }
            },
        }
    }
}

#[inline]
fn spectral_point_count(j: u32, k: u32, m: u32) -> usize {
    if j == k && j == m {
        ((j as usize) + 1) * ((j as usize) + 2)
    } else {
        let mut pairs = 0usize;
        for mm in 0..=(m as usize) {
            let n_max = (k as usize).min((j as usize) + mm);
            if n_max >= mm {
                pairs += n_max - mm + 1;
            }
        }
        pairs * 2
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EnsembleSpec {
    pub type_of_ensemble_forecast: u8,
    pub perturbation_number: u8,
    pub number_of_forecasts_in_ensemble: u8,
}

#[derive(Debug, Clone, Copy)]
pub struct StatisticalSpec {
    pub type_of_statistical_processing: u8,
    pub end_step: i64,
    pub type_of_time_increment: u8,
}

#[derive(Debug, Clone)]
pub struct Grib2EncodeSpec {
    pub discipline: u8,
    pub centre: u16,
    pub sub_centre: u16,
    pub tables_version: u8,
    pub local_tables_version: u8,
    pub significance_of_reference_time: u8,
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub production_status: u8,
    pub type_of_processed_data: u8,
    pub shape_of_the_earth: u8,
    pub earth_radius_metres: Option<f64>,
    pub grid: GridSpec,
    pub parameter_category: u8,
    pub parameter_number: u8,
    pub type_of_generating_process: u8,
    pub background_process: u8,
    pub generating_process_identifier: u8,
    pub indicator_of_unit_of_time_range: u8,
    pub forecast_time: i64,
    pub type_of_first_fixed_surface: u8,
    pub scale_factor_of_first_fixed_surface: Option<i8>,
    pub scaled_value_of_first_fixed_surface: Option<u32>,
    pub type_of_second_fixed_surface: u8,
    pub scale_factor_of_second_fixed_surface: Option<i8>,
    pub scaled_value_of_second_fixed_surface: Option<u32>,
    pub ensemble: Option<EnsembleSpec>,
    pub statistical: Option<StatisticalSpec>,
    pub extended_pdt: Option<ExtendedPdtSpec>,
    pub extended_grid: Option<ExtendedGridSpec>,
    pub pv: Vec<f32>,
}

impl Default for Grib2EncodeSpec {
    fn default() -> Self {
        Self {
            discipline: 0,
            centre: 98,
            sub_centre: 0,
            tables_version: 31,
            local_tables_version: 0,
            significance_of_reference_time: 1,
            year: 2024,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
            production_status: 0,
            type_of_processed_data: 1,
            shape_of_the_earth: 6,
            earth_radius_metres: None,
            grid: GridSpec::RegularLl {
                ni: 1,
                nj: 1,
                lat_first: 0.0,
                lat_last: 0.0,
                lon_first: 0.0,
                lon_last: 0.0,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            parameter_category: 0,
            parameter_number: 0,
            type_of_generating_process: 2,
            background_process: 255,
            generating_process_identifier: 0,
            indicator_of_unit_of_time_range: 1,
            forecast_time: 0,
            type_of_first_fixed_surface: 1,
            scale_factor_of_first_fixed_surface: None,
            scaled_value_of_first_fixed_surface: None,
            type_of_second_fixed_surface: 255,
            scale_factor_of_second_fixed_surface: None,
            scaled_value_of_second_fixed_surface: None,
            ensemble: None,
            statistical: None,
            extended_pdt: None,
            extended_grid: None,
            pv: Vec::new(),
        }
    }
}

/// Map `stepType` string (`"accum"`, `"avg"`, `"max"`, `"min"`, etc.) to WMO Code Table 4.10.
pub fn step_type_to_stat_proc(step_type: &str) -> Option<u8> {
    match step_type {
        "avg" => Some(0),
        "accum" => Some(1),
        "max" => Some(2),
        "min" => Some(3),
        "diff" => Some(4),
        "rms" => Some(5),
        "sd" => Some(6),
        "cov" => Some(7),
        "sdiff" => Some(8),
        "ratio" => Some(9),
        "stdanom" => Some(10),
        "sum" => Some(11),
        _ => None,
    }
}

/// Encode a floating-point level value into WMO `(scaleFactor, scaledValue)`.
pub fn encode_surface_level(
    level_si: f64,
    surface_type: u8,
    production_status: u8,
) -> Result<(Option<i8>, Option<u32>), EncodeError> {
    if !level_si.is_finite() || level_si < 0.0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("level value {level_si} must be finite and non-negative"),
        });
    }
    if level_si == 0.0 && matches!(surface_type, 1 | 4 | 7 | 8 | 10 | 101 | 255) {
        return Ok((None, None));
    }
    let pv_shift: i8 = if surface_type == 109 {
        if production_status == 4 || production_status == 5 {
            6
        } else {
            9
        }
    } else {
        0
    };
    if level_si == 0.0 {
        return Ok((Some(pv_shift), Some(0)));
    }
    let mut best_sf: i8 = 0;
    for sf in 0..=6i8 {
        let scaled = level_si * 10.0_f64.powi(sf as i32);
        if scaled > (u32::MAX as f64) {
            break;
        }
        best_sf = sf;
        if (scaled - scaled.round()).abs() <= 1e-6 * scaled.max(1.0) {
            break;
        }
    }
    let scaled_val = (level_si * 10.0_f64.powi(best_sf as i32)).round();
    if scaled_val > (u32::MAX as f64) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("level value {level_si} overflows GRIB2 u32 scaledValue"),
        });
    }
    Ok((Some(best_sf + pv_shift), Some(scaled_val as u32)))
}

#[inline]
fn pack_scan_flags(i_neg: bool, j_pos: bool, j_consec: bool, alt_row: bool) -> u8 {
    (u8::from(i_neg) << 7)
        | (u8::from(j_pos) << 6)
        | (u8::from(j_consec) << 5)
        | (u8::from(alt_row) << 4)
}

#[inline]
fn lat_micro_i64(deg: f64) -> Result<i64, EncodeError> {
    if !deg.is_finite() || !(-90.0..=90.0).contains(&deg) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("latitude {deg} out of [-90, 90] degrees"),
        });
    }
    Ok((deg * 1_000_000.0).round() as i64)
}

#[inline]
fn deg_micro_i64(deg: f64) -> Result<i64, EncodeError> {
    if !deg.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!("non-finite angle {deg}"),
        });
    }
    Ok((deg * 1_000_000.0).round() as i64)
}

#[inline]
fn lon_micro_u32(deg: f64) -> Result<u32, EncodeError> {
    if !deg.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!("non-finite longitude {deg}"),
        });
    }
    let norm = deg.rem_euclid(360.0);
    let raw = (norm * 1_000_000.0).round() as u32;
    Ok(if raw >= 360_000_000 { 0 } else { raw })
}

#[inline]
fn metres_to_mm_u32(m: f64) -> Result<u32, EncodeError> {
    if !m.is_finite() || m < 0.0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("grid spacing in metres {m} must be finite and non-negative"),
        });
    }
    let mm = (m * 1000.0).round();
    if mm > u32::MAX as f64 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("grid spacing {m} m overflows u32 millimetres"),
        });
    }
    Ok(mm as u32)
}

fn write_earth_shape(sec3: &mut [u8], shape: u8, radius_m: Option<f64>) -> Result<(), EncodeError> {
    sec3[14] = shape;
    sec3[15..30].fill(0xff);
    if shape == 1 {
        if let Some(r) = radius_m {
            let (sf, sv) = encode_surface_level(r, 1, 0)?;
            sec3[15] = encode_signed1(sf.unwrap_or(0) as i64)?;
            sec3[16..20].copy_from_slice(&sv.unwrap_or(6_367_470).to_be_bytes());
        } else {
            sec3[15] = 0;
            sec3[16..20].copy_from_slice(&6_367_470u32.to_be_bytes());
        }
    }
    Ok(())
}

pub fn build_section0(discipline: u8, total_len: u64) -> [u8; 16] {
    let mut s0 = [0u8; 16];
    s0[0..4].copy_from_slice(b"GRIB");
    s0[6] = discipline;
    s0[7] = 2;
    s0[8..16].copy_from_slice(&total_len.to_be_bytes());
    s0
}

pub fn build_section1(spec: &Grib2EncodeSpec) -> Vec<u8> {
    let mut s1 = vec![0u8; 21];
    s1[0..4].copy_from_slice(&21u32.to_be_bytes());
    s1[4] = 1;
    s1[5..7].copy_from_slice(&spec.centre.to_be_bytes());
    s1[7..9].copy_from_slice(&spec.sub_centre.to_be_bytes());
    s1[9] = spec.tables_version;
    s1[10] = spec.local_tables_version;
    s1[11] = spec.significance_of_reference_time;
    s1[12..14].copy_from_slice(&spec.year.to_be_bytes());
    s1[14] = spec.month;
    s1[15] = spec.day;
    s1[16] = spec.hour;
    s1[17] = spec.minute;
    s1[18] = spec.second;
    s1[19] = spec.production_status;
    s1[20] = spec.type_of_processed_data;
    s1
}

fn compute_latlon_increments(
    ni: u32,
    nj: u32,
    lat1: f64,
    lat2: f64,
    lon1: f64,
    lon2: f64,
    di: Option<f64>,
    dj: Option<f64>,
    i_neg: bool,
) -> (f64, f64) {
    let di_val = if let Some(v) = di {
        v.abs()
    } else if ni > 1 {
        let l1 = lon1.rem_euclid(360.0);
        let l2 = lon2.rem_euclid(360.0);
        let span = if i_neg {
            if l1 > l2 {
                l1 - l2
            } else {
                l1 + 360.0 - l2
            }
        } else if l2 > l1 {
            l2 - l1
        } else {
            l2 + 360.0 - l1
        };
        span / ((ni - 1) as f64)
    } else {
        0.0
    };
    let dj_val = if let Some(v) = dj {
        v.abs()
    } else if nj > 1 {
        (lat2 - lat1).abs() / ((nj - 1) as f64)
    } else {
        0.0
    };
    (di_val, dj_val)
}

#[allow(clippy::too_many_arguments)]
fn write_latlon_common(
    sec3: &mut [u8],
    ni_raw: u32,
    nj_raw: u32,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    res_flags: u8,
    di_raw: u32,
    dj_or_n_raw: u32,
    scan_flags: u8,
) -> Result<(), EncodeError> {
    sec3[30..34].copy_from_slice(&ni_raw.to_be_bytes());
    sec3[34..38].copy_from_slice(&nj_raw.to_be_bytes());
    sec3[38..42].copy_from_slice(&0u32.to_be_bytes());
    sec3[42..46].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
    sec3[46..50].copy_from_slice(&encode_signed4(lat_micro_i64(lat1)?)?);
    sec3[50..54].copy_from_slice(&lon_micro_u32(lon1)?.to_be_bytes());
    sec3[54] = res_flags;
    sec3[55..59].copy_from_slice(&encode_signed4(lat_micro_i64(lat2)?)?);
    sec3[59..63].copy_from_slice(&lon_micro_u32(lon2)?.to_be_bytes());
    sec3[63..67].copy_from_slice(&di_raw.to_be_bytes());
    sec3[67..71].copy_from_slice(&dj_or_n_raw.to_be_bytes());
    sec3[71] = scan_flags;
    Ok(())
}

pub fn build_section3(spec: &Grib2EncodeSpec) -> Result<Vec<u8>, EncodeError> {
    if let Some(ref ext) = spec.extended_grid {
        return build_extended_section3(spec, ext);
    }
    let (n_points, _, _) = spec.grid.expected_points()?;
    let n_pts_u32 = u32::try_from(n_points).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("numberOfPoints {n_points} overflows u32"),
    })?;

    match &spec.grid {
        GridSpec::RegularLl {
            ni,
            nj,
            lat_first,
            lat_last,
            lon_first,
            lon_last,
            di,
            dj,
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            let mut s3 = vec![0u8; 72];
            s3[0..4].copy_from_slice(&72u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[12..14].copy_from_slice(&0u16.to_be_bytes());
            write_earth_shape(&mut s3, spec.shape_of_the_earth, spec.earth_radius_metres)?;
            let (di_v, dj_v) = compute_latlon_increments(
                *ni,
                *nj,
                *lat_first,
                *lat_last,
                *lon_first,
                *lon_last,
                *di,
                *dj,
                *i_scans_negatively,
            );
            let res_flags = 0x30 | (u8::from(*uv_relative_to_grid) << 3);
            let scan = pack_scan_flags(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            );
            write_latlon_common(
                &mut s3,
                *ni,
                *nj,
                *lat_first,
                *lon_first,
                *lat_last,
                *lon_last,
                res_flags,
                (di_v * 1_000_000.0).round() as u32,
                (dj_v * 1_000_000.0).round() as u32,
                scan,
            )?;
            Ok(s3)
        }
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
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            let mut s3 = vec![0u8; 84];
            s3[0..4].copy_from_slice(&84u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[12..14].copy_from_slice(&1u16.to_be_bytes());
            write_earth_shape(&mut s3, spec.shape_of_the_earth, spec.earth_radius_metres)?;
            let (di_v, dj_v) = compute_latlon_increments(
                *ni,
                *nj,
                *lat_first,
                *lat_last,
                *lon_first,
                *lon_last,
                *di,
                *dj,
                *i_scans_negatively,
            );
            let res_flags = 0x30 | (u8::from(*uv_relative_to_grid) << 3);
            let scan = pack_scan_flags(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            );
            write_latlon_common(
                &mut s3,
                *ni,
                *nj,
                *lat_first,
                *lon_first,
                *lat_last,
                *lon_last,
                res_flags,
                (di_v * 1_000_000.0).round() as u32,
                (dj_v * 1_000_000.0).round() as u32,
                scan,
            )?;
            s3[72..76].copy_from_slice(&encode_signed4(lat_micro_i64(*lat_south_pole)?)?);
            s3[76..80].copy_from_slice(&lon_micro_u32(*lon_south_pole)?.to_be_bytes());
            s3[80..84].copy_from_slice(&(*angle_of_rotation as f32).to_be_bytes());
            Ok(s3)
        }
        GridSpec::RegularGg {
            ni,
            nj,
            n,
            lat_first,
            lat_last,
            lon_first,
            lon_last,
            di,
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            let (def_lat1, def_lat2) = if lat_first.is_none() || lat_last.is_none() {
                let glats = gaussian_latitudes(*n as usize)
                    .map_err(|e| EncodeError::InvalidParameter { msg: e.to_string() })?;
                if *j_scans_positively {
                    (glats[glats.len() - 1], glats[0])
                } else {
                    (glats[0], glats[glats.len() - 1])
                }
            } else {
                (0.0, 0.0)
            };
            let lat1 = lat_first.unwrap_or(def_lat1);
            let lat2 = lat_last.unwrap_or(def_lat2);
            let lon2 = lon_last.unwrap_or_else(|| {
                if *ni > 0 {
                    360.0 - 360.0 / (*ni as f64)
                } else {
                    0.0
                }
            });
            let (di_v, _) = compute_latlon_increments(
                *ni,
                *nj,
                lat1,
                lat2,
                *lon_first,
                lon2,
                *di,
                None,
                *i_scans_negatively,
            );

            let mut s3 = vec![0u8; 72];
            s3[0..4].copy_from_slice(&72u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[12..14].copy_from_slice(&40u16.to_be_bytes());
            write_earth_shape(&mut s3, spec.shape_of_the_earth, spec.earth_radius_metres)?;
            let res_flags = 0x20 | (u8::from(*uv_relative_to_grid) << 3);
            let scan = pack_scan_flags(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            );
            write_latlon_common(
                &mut s3,
                *ni,
                *nj,
                lat1,
                *lon_first,
                lat2,
                lon2,
                res_flags,
                (di_v * 1_000_000.0).round() as u32,
                *n,
                scan,
            )?;
            Ok(s3)
        }
        GridSpec::ReducedGg {
            n,
            pl,
            lat_first,
            lat_last,
            lon_first,
            lon_last,
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            if pl.is_empty() {
                return Err(EncodeError::InvalidParameter {
                    msg: "reduced_gg requires non-empty pl array".to_string(),
                });
            }
            let (def_lat1, def_lat2) = if lat_first.is_none() || lat_last.is_none() {
                let glats = gaussian_latitudes(*n as usize)
                    .map_err(|e| EncodeError::InvalidParameter { msg: e.to_string() })?;
                if *j_scans_positively {
                    (glats[glats.len() - 1], glats[0])
                } else {
                    (glats[0], glats[glats.len() - 1])
                }
            } else {
                (0.0, 0.0)
            };
            let lat1 = lat_first.unwrap_or(def_lat1);
            let lat2 = lat_last.unwrap_or(def_lat2);
            let max_pl = *pl.iter().max().unwrap_or(&1).max(&1);
            let lon2 = lon_last.unwrap_or_else(|| 360.0 - 360.0 / (max_pl as f64));
            let nj = pl.len() as u32;

            let sec_len = 72 + pl.len() * 2;
            let mut s3 = vec![0u8; sec_len];
            s3[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[10] = 2; // 2 octets (u16) per pl entry
            s3[11] = 1; // interpretation: full coordinate circles
            s3[12..14].copy_from_slice(&40u16.to_be_bytes());
            write_earth_shape(&mut s3, spec.shape_of_the_earth, spec.earth_radius_metres)?;
            let res_flags = u8::from(*uv_relative_to_grid) << 3;
            let scan = pack_scan_flags(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            );
            write_latlon_common(
                &mut s3,
                0xffff_ffff,
                nj,
                lat1,
                *lon_first,
                lat2,
                lon2,
                res_flags,
                0xffff_ffff,
                *n,
                scan,
            )?;
            for (idx, &count) in pl.iter().enumerate() {
                let off = 72 + idx * 2;
                s3[off..off + 2].copy_from_slice(&count.to_be_bytes());
            }
            Ok(s3)
        }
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
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            let mut s3 = vec![0u8; 72];
            s3[0..4].copy_from_slice(&72u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[12..14].copy_from_slice(&10u16.to_be_bytes());
            write_earth_shape(&mut s3, spec.shape_of_the_earth, spec.earth_radius_metres)?;
            s3[30..34].copy_from_slice(&ni.to_be_bytes());
            s3[34..38].copy_from_slice(&nj.to_be_bytes());
            s3[38..42].copy_from_slice(&encode_signed4(lat_micro_i64(*lat_first)?)?);
            s3[42..46].copy_from_slice(&lon_micro_u32(*lon_first)?.to_be_bytes());
            s3[46] = 0x30 | (u8::from(*uv_relative_to_grid) << 3);
            s3[47..51].copy_from_slice(&encode_signed4(lat_micro_i64(*lad)?)?);
            s3[51..55].copy_from_slice(&encode_signed4(lat_micro_i64(*lat_last)?)?);
            s3[55..59].copy_from_slice(&lon_micro_u32(*lon_last)?.to_be_bytes());
            s3[59] = pack_scan_flags(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            );
            s3[60..64].copy_from_slice(&lon_micro_u32(*orientation_of_grid)?.to_be_bytes());
            s3[64..68].copy_from_slice(&metres_to_mm_u32(*dx_metres)?.to_be_bytes());
            s3[68..72].copy_from_slice(&metres_to_mm_u32(*dy_metres)?.to_be_bytes());
            Ok(s3)
        }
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
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            let mut s3 = vec![0u8; 65];
            s3[0..4].copy_from_slice(&65u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[12..14].copy_from_slice(&20u16.to_be_bytes());
            write_earth_shape(&mut s3, spec.shape_of_the_earth, spec.earth_radius_metres)?;
            s3[30..34].copy_from_slice(&nx.to_be_bytes());
            s3[34..38].copy_from_slice(&ny.to_be_bytes());
            s3[38..42].copy_from_slice(&encode_signed4(lat_micro_i64(*lat_first)?)?);
            s3[42..46].copy_from_slice(&lon_micro_u32(*lon_first)?.to_be_bytes());
            s3[46] = 0x30 | (u8::from(*uv_relative_to_grid) << 3);
            s3[47..51].copy_from_slice(&encode_signed4(lat_micro_i64(*lad)?)?);
            s3[51..55].copy_from_slice(&lon_micro_u32(*lov)?.to_be_bytes());
            s3[55..59].copy_from_slice(&metres_to_mm_u32(*dx_metres)?.to_be_bytes());
            s3[59..63].copy_from_slice(&metres_to_mm_u32(*dy_metres)?.to_be_bytes());
            s3[63] = if *south_pole_on_plane { 0x80 } else { 0 };
            s3[64] = pack_scan_flags(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            );
            Ok(s3)
        }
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
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            let mut s3 = vec![0u8; 81];
            s3[0..4].copy_from_slice(&81u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[12..14].copy_from_slice(&30u16.to_be_bytes());
            write_earth_shape(&mut s3, spec.shape_of_the_earth, spec.earth_radius_metres)?;
            s3[30..34].copy_from_slice(&nx.to_be_bytes());
            s3[34..38].copy_from_slice(&ny.to_be_bytes());
            s3[38..42].copy_from_slice(&encode_signed4(lat_micro_i64(*lat_first)?)?);
            s3[42..46].copy_from_slice(&lon_micro_u32(*lon_first)?.to_be_bytes());
            s3[46] = 0x30 | (u8::from(*uv_relative_to_grid) << 3);
            s3[47..51].copy_from_slice(&encode_signed4(lat_micro_i64(*lad)?)?);
            s3[51..55].copy_from_slice(&lon_micro_u32(*lov)?.to_be_bytes());
            s3[55..59].copy_from_slice(&metres_to_mm_u32(*dx_metres)?.to_be_bytes());
            s3[59..63].copy_from_slice(&metres_to_mm_u32(*dy_metres)?.to_be_bytes());
            s3[63] = if *south_pole_on_plane { 0x80 } else { 0 };
            s3[64] = pack_scan_flags(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            );
            s3[65..69].copy_from_slice(&encode_signed4(deg_micro_i64(*latin1)?)?);
            s3[69..73].copy_from_slice(&encode_signed4(deg_micro_i64(*latin2)?)?);
            s3[73..77].copy_from_slice(&encode_signed4(lat_micro_i64(*lat_south_pole)?)?);
            s3[77..81].copy_from_slice(&lon_micro_u32(*lon_south_pole)?.to_be_bytes());
            Ok(s3)
        }
        GridSpec::SphericalHarmonics { j, k, m } => {
            let mut s3 = vec![0u8; 28];
            s3[0..4].copy_from_slice(&28u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[12..14].copy_from_slice(&50u16.to_be_bytes());
            s3[14..18].copy_from_slice(&j.to_be_bytes());
            s3[18..22].copy_from_slice(&k.to_be_bytes());
            s3[22..26].copy_from_slice(&m.to_be_bytes());
            s3[26] = 1;
            s3[27] = 1;
            Ok(s3)
        }
        GridSpec::Healpix {
            nside,
            ordering_convention,
            lon_first,
            grid_point_position,
            scanning_mode,
            uv_relative_to_grid,
        } => crate::healpix::build_grib2_healpix_section3(&crate::healpix::HealpixParams {
            nside: *nside,
            lon_first_deg: *lon_first,
            grid_point_position: *grid_point_position,
            ordering_convention: *ordering_convention,
            scanning_mode: *scanning_mode,
            uv_relative_to_grid: *uv_relative_to_grid,
        }),
        GridSpec::Projection(proj) => build_projection_section3(proj.as_ref()),
    }
}

pub fn build_section4(spec: &Grib2EncodeSpec) -> Result<Vec<u8>, EncodeError> {
    if let Some(ref ext) = spec.extended_pdt {
        return crate::pdt_ext::build_extended_section4(spec, ext);
    }
    let pdt: u16 = match (spec.ensemble.is_some(), spec.statistical.is_some()) {
        (false, false) => 0,
        (true, false) => 1,
        (false, true) => 8,
        (true, true) => 11,
    };

    let base_len = match pdt {
        0 => 34usize,
        1 => 37usize,
        8 => 58usize,
        11 => 61usize,
        _ => unreachable!(),
    };

    let nv = u16::try_from(spec.pv.len()).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("pv length {} exceeds u16::MAX", spec.pv.len()),
    })?;
    let sec_len = base_len + spec.pv.len() * 4;
    let mut s4 = vec![0u8; sec_len];
    s4[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
    s4[4] = 4;
    s4[5..7].copy_from_slice(&nv.to_be_bytes());
    s4[7..9].copy_from_slice(&pdt.to_be_bytes());

    s4[9] = spec.parameter_category;
    s4[10] = spec.parameter_number;
    s4[11] = spec.type_of_generating_process;
    s4[12] = spec.background_process;
    s4[13] = spec.generating_process_identifier;
    s4[14..16].copy_from_slice(&0xffffu16.to_be_bytes());
    s4[16] = 0xff;
    s4[17] = spec.indicator_of_unit_of_time_range;
    s4[18..22].copy_from_slice(&encode_signed4(spec.forecast_time)?);

    s4[22] = spec.type_of_first_fixed_surface;
    s4[23] = match spec.scale_factor_of_first_fixed_surface {
        Some(sf) => encode_signed1(sf as i64)?,
        None => 0xff,
    };
    s4[24..28].copy_from_slice(
        &spec
            .scaled_value_of_first_fixed_surface
            .unwrap_or(0xffff_ffff)
            .to_be_bytes(),
    );

    s4[28] = spec.type_of_second_fixed_surface;
    s4[29] = match spec.scale_factor_of_second_fixed_surface {
        Some(sf) => encode_signed1(sf as i64)?,
        None => 0xff,
    };
    s4[30..34].copy_from_slice(
        &spec
            .scaled_value_of_second_fixed_surface
            .unwrap_or(0xffff_ffff)
            .to_be_bytes(),
    );

    let mut pos = 34usize;
    if let Some(ens) = spec.ensemble {
        s4[pos] = ens.type_of_ensemble_forecast;
        s4[pos + 1] = ens.perturbation_number;
        s4[pos + 2] = ens.number_of_forecasts_in_ensemble;
        pos += 3;
    }

    if let Some(stat) = spec.statistical {
        let data_date = (spec.year as i64) * 10_000 + (spec.month as i64) * 100 + (spec.day as i64);
        let data_time = (spec.hour as i64) * 100 + (spec.minute as i64);
        let (eyyyymmdd, ehhmm) = compute_validity_datetime(
            data_date,
            data_time,
            stat.end_step,
            spec.indicator_of_unit_of_time_range as i64,
        );
        let eyear = (eyyyymmdd / 10_000) as u16;
        let emonth = ((eyyyymmdd / 100) % 100) as u8;
        let eday = (eyyyymmdd % 100) as u8;
        let ehour = (ehhmm / 100) as u8;
        let eminute = (ehhmm % 100) as u8;

        s4[pos..pos + 2].copy_from_slice(&eyear.to_be_bytes());
        s4[pos + 2] = emonth;
        s4[pos + 3] = eday;
        s4[pos + 4] = ehour;
        s4[pos + 5] = eminute;
        s4[pos + 6] = spec.second;
        s4[pos + 7] = 1; // numberOfTimeRange
        s4[pos + 8..pos + 12].copy_from_slice(&0u32.to_be_bytes());
        s4[pos + 12] = stat.type_of_statistical_processing;
        s4[pos + 13] = stat.type_of_time_increment;
        s4[pos + 14] = spec.indicator_of_unit_of_time_range;
        let range_len = u32::try_from(stat.end_step - spec.forecast_time).map_err(|_| {
            EncodeError::InvalidParameter {
                msg: format!(
                    "statistical time range endStep ({}) < startStep ({})",
                    stat.end_step, spec.forecast_time
                ),
            }
        })?;
        s4[pos + 15..pos + 19].copy_from_slice(&range_len.to_be_bytes());
        s4[pos + 19] = 0xff;
        s4[pos + 20..pos + 24].copy_from_slice(&0u32.to_be_bytes());
        pos += 24;
    }

    for &pv_val in &spec.pv {
        s4[pos..pos + 4].copy_from_slice(&pv_val.to_be_bytes());
        pos += 4;
    }

    Ok(s4)
}
