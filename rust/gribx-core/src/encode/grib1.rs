//! Pure-Rust GRIB Edition 1 writer and multi-submessage GRIB2 message bundler.

use crate::bitstream::{ibm_to_f64, u32_be, u64_be};
use crate::encode::packing::{encode_signed2, DirectBitWriter, InputValues};
use crate::encode::sections::{build_section0, GridSpec};
use crate::error::EncodeError;
use crate::grid::gaussian_latitudes;

const IBM_MAX_F64: f64 = 7.237_005_145_973_115_5e75;

/// Convert an IEEE-754 `f64` into a 4-byte big-endian IBM System/360 32-bit float
/// matching the exact inverse of [`crate::bitstream::ibm_to_f64`].
pub fn encode_ibm_f32(val: f64) -> [u8; 4] {
    if val.is_nan() || val == 0.0 {
        return [0; 4];
    }
    let sign: u32 = if val.is_sign_negative() {
        0x8000_0000
    } else {
        0
    };
    if val.is_infinite() {
        return (sign | 0x7fff_ffff).to_be_bytes();
    }

    let ax = val.abs();
    let bits = ax.to_bits();
    let ieee_exp_biased = ((bits >> 52) & 0x7ff) as i32;
    if ieee_exp_biased == 0 {
        // IEEE subnormal is < 2^-1022, far below IBM subnormal minimum 2^-280.
        return [0; 4];
    }

    let e2 = ieee_exp_biased - 1023;
    let mut c = e2.div_euclid(4) + 65;
    if c > 127 {
        return (sign | 0x7fff_ffff).to_be_bytes();
    }

    if c < 0 {
        let pow2_280 = f64::from_bits(((280 + 1023) as u64) << 52);
        let m = (ax * pow2_280).round() as u32;
        if m <= 1 {
            return [0; 4];
        }
        if m >= 0x0100_0000 {
            let raw = sign | (1u32 << 24) | (m >> 4);
            return raw.to_be_bytes();
        }
        return (sign | m).to_be_bytes();
    }

    let exp = 4 * (c - 64) - 24; // in -280..=228
    let pow2_neg_exp = f64::from_bits(((-exp + 1023) as u64) << 52);
    let mut m = (ax * pow2_neg_exp).round() as u32;
    if m >= 0x0100_0000 {
        m >>= 4;
        c += 1;
        if c > 127 {
            return (sign | 0x7fff_ffff).to_be_bytes();
        }
    }
    if c == 0 && m <= 1 {
        return [0; 4];
    }
    let raw = sign | ((c as u32) << 24) | (m & 0x00ff_ffff);
    raw.to_be_bytes()
}

/// Encode an IEEE-754 `f64` as the largest IBM System/360 32-bit float `<= val`
/// (matching `ecCodes` `grib_ibm_nearest_smaller_to_long` for BDS `referenceValue`).
fn encode_ibm_f32_floor(val: f64) -> Result<[u8; 4], EncodeError> {
    if !val.is_finite() || val.abs() > IBM_MAX_F64 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("value {val} overflows IBM System/360 32-bit float range"),
        });
    }
    let mut raw = u32::from_be_bytes(encode_ibm_f32(val));
    if ibm_to_f64(raw) > val {
        raw = ibm_step_down(raw, val < 0.0);
    }
    Ok(raw.to_be_bytes())
}

#[inline]
fn ibm_step_down(raw: u32, is_negative: bool) -> u32 {
    if !is_negative {
        let c = (raw >> 24) & 0x7f;
        let m = raw & 0x00ff_ffff;
        if (c > 0 && m > 0x0010_0000) || (c == 0 && m > 2) {
            raw - 1
        } else if c > 0 {
            ((c - 1) << 24) | 0x00ff_ffff
        } else {
            0
        }
    } else if raw == 0 {
        0x8000_0002
    } else {
        let c = (raw >> 24) & 0x7f;
        let m = raw & 0x00ff_ffff;
        if m < 0x00ff_ffff {
            0x8000_0000 | (c << 24) | (m + 1)
        } else if c < 127 {
            0x8000_0000 | ((c + 1) << 24) | 0x0010_0000
        } else {
            0xffff_ffff
        }
    }
}

/// Encode a 3-byte big-endian WMO sign-magnitude signed integer (`-8388606..=8388607`).
#[inline]
fn encode_signed3(val: i64) -> Result<[u8; 3], EncodeError> {
    if !(-8_388_606..=8_388_607).contains(&val) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("value {val} out of WMO 3-byte sign-magnitude range (-8388606..=8388607)"),
        });
    }
    let mag = val.unsigned_abs() as u32;
    let raw = mag | if val < 0 { 0x80_0000 } else { 0 };
    let b = raw.to_be_bytes();
    Ok([b[1], b[2], b[3]])
}

#[inline]
fn write_u24_be(dst: &mut [u8], val: usize) {
    dst[0] = ((val >> 16) & 0xff) as u8;
    dst[1] = ((val >> 8) & 0xff) as u8;
    dst[2] = (val & 0xff) as u8;
}

/// Metadata and grid specification for encoding a GRIB Edition 1 message.
#[derive(Debug, Clone)]
pub struct Grib1EncodeSpec {
    pub table2_version: u8,
    pub centre: u8,
    pub generating_process_identifier: u8,
    pub grid_definition: u8,
    pub indicator_of_parameter: u8,
    pub indicator_of_type_of_level: u8,
    pub level: u16,
    pub level2: Option<u8>,
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub unit_of_time_range: u8,
    pub p1: u8,
    pub p2: u8,
    pub time_range_indicator: u8,
    pub number_included_in_average: u16,
    pub number_missing_from_averages: u8,
    pub sub_centre: u8,
    pub grid: GridSpec,
    pub pv: Vec<f64>,
}

impl Default for Grib1EncodeSpec {
    fn default() -> Self {
        Self {
            table2_version: 128,
            centre: 98,
            generating_process_identifier: 1,
            grid_definition: 255,
            indicator_of_parameter: 130,
            indicator_of_type_of_level: 100,
            level: 500,
            level2: None,
            year: 2024,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            unit_of_time_range: 1,
            p1: 0,
            p2: 0,
            time_range_indicator: 0,
            number_included_in_average: 0,
            number_missing_from_averages: 0,
            sub_centre: 0,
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
            pv: Vec::new(),
        }
    }
}

#[inline]
fn is_split_level_type(level_type: u8) -> bool {
    matches!(
        level_type,
        101 | 104 | 106 | 108 | 110 | 112 | 114 | 116 | 120 | 121 | 128 | 141
    )
}

fn build_grib1_section1(
    spec: &Grib1EncodeSpec,
    has_bitmap: bool,
    dec_scale: i16,
) -> Result<[u8; 28], EncodeError> {
    if spec.year == 0 || spec.year > 25500 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("GRIB1 year {} out of 1..=25500", spec.year),
        });
    }
    if !(1..=12).contains(&spec.month) || !(1..=31).contains(&spec.day) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("invalid GRIB1 month/day {}/{}", spec.month, spec.day),
        });
    }
    if spec.hour > 23 || spec.minute > 59 {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "invalid GRIB1 hour/minute {:02}:{:02}",
                spec.hour, spec.minute
            ),
        });
    }

    let century = ((spec.year - 1) / 100 + 1) as u8;
    let year_of_century = ((spec.year - 1) % 100 + 1) as u8;

    let mut s1 = [0u8; 28];
    write_u24_be(&mut s1[0..3], 28);
    s1[3] = spec.table2_version;
    s1[4] = spec.centre;
    s1[5] = spec.generating_process_identifier;
    s1[6] = spec.grid_definition;
    s1[7] = 0x80 | if has_bitmap { 0x40 } else { 0 };
    s1[8] = spec.indicator_of_parameter;
    s1[9] = spec.indicator_of_type_of_level;

    if let Some(l2) = spec.level2 {
        if !is_split_level_type(spec.indicator_of_type_of_level) {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "level2 specified for non-split GRIB1 level type {}",
                    spec.indicator_of_type_of_level
                ),
            });
        }
        let l1 = u8::try_from(spec.level).map_err(|_| EncodeError::InvalidParameter {
            msg: format!("split level1 {} exceeds u8::MAX", spec.level),
        })?;
        s1[10] = l1;
        s1[11] = l2;
    } else {
        s1[10..12].copy_from_slice(&spec.level.to_be_bytes());
    }

    s1[12] = year_of_century;
    s1[13] = spec.month;
    s1[14] = spec.day;
    s1[15] = spec.hour;
    s1[16] = spec.minute;
    s1[17] = spec.unit_of_time_range;
    s1[18] = spec.p1;
    s1[19] = spec.p2;
    s1[20] = spec.time_range_indicator;
    s1[21..23].copy_from_slice(&spec.number_included_in_average.to_be_bytes());
    s1[23] = spec.number_missing_from_averages;
    s1[24] = century;
    s1[25] = spec.sub_centre;
    s1[26..28].copy_from_slice(&encode_signed2(dec_scale as i64)?);
    Ok(s1)
}

#[inline]
fn lat_milli(deg: f64) -> Result<[u8; 3], EncodeError> {
    if !deg.is_finite() || !(-90.0..=90.0).contains(&deg) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("latitude {deg} out of [-90, 90] degrees"),
        });
    }
    encode_signed3((deg * 1000.0).round() as i64)
}

#[inline]
fn lon_milli(deg: f64) -> Result<[u8; 3], EncodeError> {
    if !deg.is_finite() || !(-360.0..=360.0).contains(&deg) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("longitude {deg} out of [-360, 360] degrees"),
        });
    }
    encode_signed3((deg * 1000.0).round() as i64)
}

#[inline]
fn u16_grid_dim(val: u32, label: &str) -> Result<u16, EncodeError> {
    if val == 0 || val >= u16::MAX as u32 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("GRIB1 {label}={val} must be in 1..65535"),
        });
    }
    Ok(val as u16)
}

#[inline]
fn u16_increment_milli(deg: f64, label: &str) -> Result<u16, EncodeError> {
    if !deg.is_finite() || deg < 0.0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("GRIB1 {label}={deg} must be finite and non-negative"),
        });
    }
    let milli = (deg * 1000.0).round();
    if milli >= u16::MAX as f64 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("GRIB1 {label}={deg} deg overflows 16-bit millidegrees"),
        });
    }
    Ok(milli as u16)
}

#[inline]
fn u24_metres(m: f64, label: &str) -> Result<[u8; 3], EncodeError> {
    if !m.is_finite() || m < 0.0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("GRIB1 {label}={m} must be finite and non-negative"),
        });
    }
    let rounded = m.round();
    if rounded > 0xff_ffff as f64 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("GRIB1 {label}={m} m overflows 24-bit integer metres"),
        });
    }
    let v = rounded as u32;
    let b = v.to_be_bytes();
    Ok([b[1], b[2], b[3]])
}

#[inline]
fn pack_grib1_scan(
    i_neg: bool,
    j_pos: bool,
    j_consec: bool,
    alt_row: bool,
) -> Result<u8, EncodeError> {
    if alt_row {
        return Err(EncodeError::InvalidParameter {
            msg: "GRIB1 does not support alternative_row_scanning".to_string(),
        });
    }
    Ok((u8::from(i_neg) << 7) | (u8::from(j_pos) << 6) | (u8::from(j_consec) << 5))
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
fn write_grib1_latlon_body(
    s2: &mut [u8],
    drt: u8,
    ni: u16,
    nj: u16,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    uv_rel: bool,
    di_raw: u16,
    dj_or_n_raw: u16,
    scan: u8,
) -> Result<(), EncodeError> {
    s2[5] = drt;
    s2[6..8].copy_from_slice(&ni.to_be_bytes());
    s2[8..10].copy_from_slice(&nj.to_be_bytes());
    s2[10..13].copy_from_slice(&lat_milli(lat1)?);
    s2[13..16].copy_from_slice(&lon_milli(lon1)?);
    s2[16] = 0x80 | (u8::from(uv_rel) << 3);
    s2[17..20].copy_from_slice(&lat_milli(lat2)?);
    s2[20..23].copy_from_slice(&lon_milli(lon2)?);
    s2[23..25].copy_from_slice(&di_raw.to_be_bytes());
    s2[25..27].copy_from_slice(&dj_or_n_raw.to_be_bytes());
    s2[27] = scan;
    Ok(())
}

fn build_grib1_section2(spec: &Grib1EncodeSpec) -> Result<Vec<u8>, EncodeError> {
    let nv = u8::try_from(spec.pv.len()).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("GRIB1 pv length {} exceeds u8::MAX", spec.pv.len()),
    })?;

    let base_len: usize = match &spec.grid {
        GridSpec::RegularLl { .. }
        | GridSpec::RegularGg { .. }
        | GridSpec::PolarStereographic { .. } => 32,
        GridSpec::RotatedLl { .. } | GridSpec::Mercator { .. } | GridSpec::Lambert { .. } => 42,
        GridSpec::ReducedGg { .. } => {
            return Err(EncodeError::UnsupportedGrid {
                grid_type: "reduced_gg".to_string(),
            });
        }
        GridSpec::SphericalHarmonics { .. } => {
            return Err(EncodeError::UnsupportedGrid {
                grid_type: "sh".to_string(),
            });
        }
        GridSpec::Healpix { .. } => {
            return Err(EncodeError::UnsupportedGrid {
                grid_type: "healpix".to_string(),
            });
        }
        GridSpec::Projection(proj) => {
            let name = match proj.as_ref() {
                crate::projections::ProjectionGrid::Laea(_) => "lambert_azimuthal_equal_area",
                crate::projections::ProjectionGrid::Albers(_) => "albers",
                crate::projections::ProjectionGrid::SpaceView(_) => "space_view",
                crate::projections::ProjectionGrid::TransverseMercator(_) => "transverse_mercator",
                crate::projections::ProjectionGrid::Unstructured(_) => "unstructured_grid",
                crate::projections::ProjectionGrid::StretchedRotated(sr) => match sr.kind {
                    crate::projections::StretchedRotatedKind::StretchedLl => "stretched_ll",
                    crate::projections::StretchedRotatedKind::StretchedRotatedLl => {
                        "stretched_rotated_ll"
                    }
                    crate::projections::StretchedRotatedKind::RotatedGg => "rotated_gg",
                    crate::projections::StretchedRotatedKind::StretchedGg => "stretched_gg",
                    crate::projections::StretchedRotatedKind::StretchedRotatedGg => {
                        "stretched_rotated_gg"
                    }
                },
            };
            return Err(EncodeError::UnsupportedGrid {
                grid_type: name.to_string(),
            });
        }
    };

    let total_len = base_len + 4 * (nv as usize);
    let mut s2 = vec![0u8; total_len];
    write_u24_be(&mut s2[0..3], total_len);
    s2[3] = nv;
    s2[4] = if nv > 0 { (base_len + 1) as u8 } else { 255 };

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
            let ni16 = u16_grid_dim(*ni, "ni")?;
            let nj16 = u16_grid_dim(*nj, "nj")?;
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
            let scan = pack_grib1_scan(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            )?;
            write_grib1_latlon_body(
                &mut s2,
                0,
                ni16,
                nj16,
                *lat_first,
                *lon_first,
                *lat_last,
                *lon_last,
                *uv_relative_to_grid,
                u16_increment_milli(di_v, "di")?,
                u16_increment_milli(dj_v, "dj")?,
                scan,
            )?;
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
            let ni16 = u16_grid_dim(*ni, "ni")?;
            let nj16 = u16_grid_dim(*nj, "nj")?;
            let n16 = u16_grid_dim(*n, "n")?;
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
            let lon2 = lon_last.unwrap_or(360.0 - 360.0 / (*ni as f64));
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
            let scan = pack_grib1_scan(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            )?;
            write_grib1_latlon_body(
                &mut s2,
                4,
                ni16,
                nj16,
                lat1,
                *lon_first,
                lat2,
                lon2,
                *uv_relative_to_grid,
                u16_increment_milli(di_v, "di")?,
                n16,
                scan,
            )?;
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
            let ni16 = u16_grid_dim(*ni, "ni")?;
            let nj16 = u16_grid_dim(*nj, "nj")?;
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
            let scan = pack_grib1_scan(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            )?;
            write_grib1_latlon_body(
                &mut s2,
                10,
                ni16,
                nj16,
                *lat_first,
                *lon_first,
                *lat_last,
                *lon_last,
                *uv_relative_to_grid,
                u16_increment_milli(di_v, "di")?,
                u16_increment_milli(dj_v, "dj")?,
                scan,
            )?;
            s2[32..35].copy_from_slice(&lat_milli(*lat_south_pole)?);
            s2[35..38].copy_from_slice(&lon_milli(*lon_south_pole)?);
            s2[38..42].copy_from_slice(&encode_ibm_f32(*angle_of_rotation));
        }
        GridSpec::Mercator {
            ni,
            nj,
            lat_first,
            lon_first,
            lat_last,
            lon_last,
            lad,
            orientation_of_grid: _,
            dx_metres,
            dy_metres,
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            let ni16 = u16_grid_dim(*ni, "ni")?;
            let nj16 = u16_grid_dim(*nj, "nj")?;
            let scan = pack_grib1_scan(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            )?;
            s2[5] = 1;
            s2[6..8].copy_from_slice(&ni16.to_be_bytes());
            s2[8..10].copy_from_slice(&nj16.to_be_bytes());
            s2[10..13].copy_from_slice(&lat_milli(*lat_first)?);
            s2[13..16].copy_from_slice(&lon_milli(*lon_first)?);
            s2[16] = 0x80 | (u8::from(*uv_relative_to_grid) << 3);
            s2[17..20].copy_from_slice(&lat_milli(*lat_last)?);
            s2[20..23].copy_from_slice(&lon_milli(*lon_last)?);
            s2[23..26].copy_from_slice(&lat_milli(*lad)?);
            s2[26] = 0;
            s2[27] = scan;
            let dx_i = dx_metres.round() as i64;
            let dy_i = dy_metres.round() as i64;
            if !dx_metres.is_finite() || dx_i < 0 || !dy_metres.is_finite() || dy_i < 0 {
                return Err(EncodeError::InvalidParameter {
                    msg: format!("GRIB1 Mercator dx/dy ({dx_metres}, {dy_metres}) must be finite and non-negative"),
                });
            }
            s2[28..31].copy_from_slice(&encode_signed3(dx_i)?);
            s2[31..34].copy_from_slice(&encode_signed3(dy_i)?);
        }
        GridSpec::PolarStereographic {
            nx,
            ny,
            lat_first,
            lon_first,
            lad: _,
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
            let nx16 = u16_grid_dim(*nx, "nx")?;
            let ny16 = u16_grid_dim(*ny, "ny")?;
            let scan = pack_grib1_scan(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            )?;
            s2[5] = 5;
            s2[6..8].copy_from_slice(&nx16.to_be_bytes());
            s2[8..10].copy_from_slice(&ny16.to_be_bytes());
            s2[10..13].copy_from_slice(&lat_milli(*lat_first)?);
            s2[13..16].copy_from_slice(&lon_milli(*lon_first)?);
            s2[16] = 0x80 | (u8::from(*uv_relative_to_grid) << 3);
            s2[17..20].copy_from_slice(&lon_milli(*lov)?);
            s2[20..23].copy_from_slice(&u24_metres(*dx_metres, "dx_metres")?);
            s2[23..26].copy_from_slice(&u24_metres(*dy_metres, "dy_metres")?);
            s2[26] = if *south_pole_on_plane { 0x80 } else { 0 };
            s2[27] = scan;
        }
        GridSpec::Lambert {
            nx,
            ny,
            lat_first,
            lon_first,
            lad: _,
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
            let nx16 = u16_grid_dim(*nx, "nx")?;
            let ny16 = u16_grid_dim(*ny, "ny")?;
            let scan = pack_grib1_scan(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            )?;
            s2[5] = 3;
            s2[6..8].copy_from_slice(&nx16.to_be_bytes());
            s2[8..10].copy_from_slice(&ny16.to_be_bytes());
            s2[10..13].copy_from_slice(&lat_milli(*lat_first)?);
            s2[13..16].copy_from_slice(&lon_milli(*lon_first)?);
            s2[16] = 0x80 | (u8::from(*uv_relative_to_grid) << 3);
            s2[17..20].copy_from_slice(&lon_milli(*lov)?);
            s2[20..23].copy_from_slice(&u24_metres(*dx_metres, "dx_metres")?);
            s2[23..26].copy_from_slice(&u24_metres(*dy_metres, "dy_metres")?);
            s2[26] = if *south_pole_on_plane { 0x80 } else { 0 };
            s2[27] = scan;
            s2[28..31].copy_from_slice(&lat_milli(*latin1)?);
            s2[31..34].copy_from_slice(&lat_milli(*latin2)?);
            s2[34..37].copy_from_slice(&lat_milli(*lat_south_pole)?);
            s2[37..40].copy_from_slice(&lon_milli(*lon_south_pole)?);
        }
        GridSpec::ReducedGg { .. }
        | GridSpec::SphericalHarmonics { .. }
        | GridSpec::Healpix { .. }
        | GridSpec::Projection(_) => unreachable!(),
    }

    for (idx, &pv_val) in spec.pv.iter().enumerate() {
        let off = base_len + idx * 4;
        s2[off..off + 4].copy_from_slice(&encode_ibm_f32(pv_val));
    }

    Ok(s2)
}

struct ValueScan {
    n_coded: usize,
    has_nan: bool,
    min_raw: f64,
    max_raw: f64,
}

fn scan_values(values: InputValues<'_>) -> Result<ValueScan, EncodeError> {
    let mut n_coded = 0usize;
    let mut has_nan = false;
    let mut min_raw = f64::INFINITY;
    let mut max_raw = f64::NEG_INFINITY;

    let mut visit = |vf: f64| -> Result<(), EncodeError> {
        if vf.is_nan() {
            has_nan = true;
            return Ok(());
        }
        if !vf.is_finite() {
            return Err(EncodeError::InvalidParameter {
                msg: format!("non-finite non-NaN value {vf} cannot be packed in GRIB1"),
            });
        }
        n_coded += 1;
        if vf < min_raw {
            min_raw = vf;
        }
        if vf > max_raw {
            max_raw = vf;
        }
        Ok(())
    };

    match values {
        InputValues::F32(s) => {
            for &v in s {
                visit(v as f64)?;
            }
        }
        InputValues::F64(s) => {
            for &v in s {
                visit(v)?;
            }
        }
    }

    Ok(ValueScan {
        n_coded,
        has_nan,
        min_raw,
        max_raw,
    })
}

struct Grib1ScaleParams {
    ref_bytes: [u8; 4],
    ref_f64: f64,
    bin_scale: i16,
    dec_scale: i16,
    bpv: u8,
    is_constant: bool,
}

fn compute_grib1_scale(
    scan: &ValueScan,
    requested_bpv: u8,
    requested_dec_scale: i16,
) -> Result<Grib1ScaleParams, EncodeError> {
    if requested_bpv > 24 {
        return Err(EncodeError::UnsupportedPacking {
            msg: format!("GRIB1 simple packing bits_per_value={requested_bpv} exceeds 24"),
        });
    }

    if scan.n_coded == 0 {
        return Ok(Grib1ScaleParams {
            ref_bytes: [0; 4],
            ref_f64: 0.0,
            bin_scale: 0,
            dec_scale: 0,
            bpv: 0,
            is_constant: true,
        });
    }

    if requested_bpv == 0 || scan.min_raw == scan.max_raw {
        if !scan.min_raw.is_finite() || scan.min_raw.abs() > IBM_MAX_F64 {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "constant value {} overflows IBM f32 referenceValue",
                    scan.min_raw
                ),
            });
        }
        let ref_bytes = encode_ibm_f32(scan.min_raw);
        let ref_f64 = ibm_to_f64(u32::from_be_bytes(ref_bytes));
        return Ok(Grib1ScaleParams {
            ref_bytes,
            ref_f64,
            bin_scale: 0,
            dec_scale: 0,
            bpv: 0,
            is_constant: true,
        });
    }

    let d_factor = 10.0_f64.powi(requested_dec_scale as i32);
    let min_scaled = scan.min_raw * d_factor;
    let max_scaled = scan.max_raw * d_factor;
    if !min_scaled.is_finite() || !max_scaled.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "scaled value range [{min_scaled}, {max_scaled}] overflows with decimal_scale_factor={requested_dec_scale}"
            ),
        });
    }

    let ref_bytes = encode_ibm_f32_floor(min_scaled)?;
    let ref_f64 = ibm_to_f64(u32::from_be_bytes(ref_bytes));
    let range = max_scaled - ref_f64;
    if range <= 0.0 {
        let const_bytes = encode_ibm_f32(scan.min_raw);
        return Ok(Grib1ScaleParams {
            ref_bytes: const_bytes,
            ref_f64: ibm_to_f64(u32::from_be_bytes(const_bytes)),
            bin_scale: 0,
            dec_scale: 0,
            bpv: 0,
            is_constant: true,
        });
    }

    let max_int = ((1u64 << requested_bpv) - 1) as f64;
    let ratio = range / max_int;
    let mut e = ratio.log2().ceil() as i32;
    while e > -32767 && (range * 2.0_f64.powi(-(e - 1))).round() <= max_int {
        e -= 1;
    }
    while e < 32767 && (range * 2.0_f64.powi(-e)).round() > max_int {
        e += 1;
    }
    if !(-32767..=32767).contains(&e) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("computed binary scale factor {e} out of WMO signed2 range"),
        });
    }

    Ok(Grib1ScaleParams {
        ref_bytes,
        ref_f64,
        bin_scale: e as i16,
        dec_scale: requested_dec_scale,
        bpv: requested_bpv,
        is_constant: false,
    })
}

fn grib1_section3_len(n_points: usize) -> Result<(usize, u8), EncodeError> {
    let raw_bmp_bytes = n_points.div_ceil(8);
    let padded_bmp_bytes = if (6 + raw_bmp_bytes) % 2 == 1 {
        raw_bmp_bytes + 1
    } else {
        raw_bmp_bytes
    };
    let sec_len = 6 + padded_bmp_bytes;
    if sec_len > 0xff_ffff {
        return Err(EncodeError::InvalidParameter {
            msg: format!("GRIB1 Section 3 length {sec_len} exceeds 24-bit limit"),
        });
    }
    let unused_bits = (padded_bmp_bytes * 8 - n_points) as u8;
    Ok((sec_len, unused_bits))
}

fn append_grib1_section3(
    out: &mut Vec<u8>,
    values: InputValues<'_>,
    sec_len: usize,
    unused_bits: u8,
) {
    let start = out.len();
    out.resize(start + sec_len, 0);
    let s3 = &mut out[start..start + sec_len];
    write_u24_be(&mut s3[0..3], sec_len);
    s3[3] = unused_bits;

    match values {
        InputValues::F32(sl) => {
            for (i, &v) in sl.iter().enumerate() {
                if !v.is_nan() {
                    s3[6 + (i >> 3)] |= 1u8 << (7 - (i & 7));
                }
            }
        }
        InputValues::F64(sl) => {
            for (i, &v) in sl.iter().enumerate() {
                if !v.is_nan() {
                    s3[6 + (i >> 3)] |= 1u8 << (7 - (i & 7));
                }
            }
        }
    }
}

#[inline(always)]
fn quantize_nonneg(c: f64, max_int_f: f64, max_int: u64) -> u64 {
    if c <= 0.0 {
        0
    } else if c >= max_int_f {
        max_int
    } else {
        (c + 0.5) as u64
    }
}

trait Grib1InputFloat: Copy {
    fn is_nan_val(self) -> bool;
    fn as_f64(self) -> f64;
}

impl Grib1InputFloat for f32 {
    #[inline(always)]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn as_f64(self) -> f64 {
        self as f64
    }
}

impl Grib1InputFloat for f64 {
    #[inline(always)]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn as_f64(self) -> f64 {
        self
    }
}

macro_rules! grib1_pack_dense {
    ($sl:expr, $dst:expr, $chunk:expr, $dec_scale:expr, $d_factor:expr, $ref_f64:expr, $inv_bin:expr, $max_int_f:expr, $max_int:expr, $encode_fn:expr) => {{
        if $dec_scale == 0 {
            for (&v, slot) in $sl.iter().zip($dst.chunks_exact_mut($chunk)) {
                let q = quantize_nonneg((v.as_f64() - $ref_f64) * $inv_bin, $max_int_f, $max_int);
                $encode_fn(q, slot);
            }
        } else {
            for (&v, slot) in $sl.iter().zip($dst.chunks_exact_mut($chunk)) {
                let q = quantize_nonneg(
                    (v.as_f64() * $d_factor - $ref_f64) * $inv_bin,
                    $max_int_f,
                    $max_int,
                );
                $encode_fn(q, slot);
            }
        }
    }};
}

fn append_grib1_payload_slice<T: Grib1InputFloat>(
    out: &mut Vec<u8>,
    sl: &[T],
    has_nan: bool,
    n_coded: usize,
    raw_payload_bytes: usize,
    sp: &Grib1ScaleParams,
) {
    let d_factor = if sp.dec_scale == 0 {
        1.0
    } else {
        10.0_f64.powi(sp.dec_scale as i32)
    };
    let inv_bin = 2.0_f64.powi(-(sp.bin_scale as i32));
    let max_int = (1u64 << sp.bpv) - 1;
    let max_int_f = max_int as f64;
    let ref_f64 = sp.ref_f64;

    if !has_nan {
        match sp.bpv {
            8 => {
                let start = out.len();
                out.resize(start + n_coded, 0);
                let dst = &mut out[start..start + n_coded];
                grib1_pack_dense!(
                    sl,
                    dst,
                    1,
                    sp.dec_scale,
                    d_factor,
                    ref_f64,
                    inv_bin,
                    max_int_f,
                    max_int,
                    |q: u64, slot: &mut [u8]| slot[0] = q as u8
                );
                return;
            }
            16 => {
                let start = out.len();
                out.resize(start + raw_payload_bytes, 0);
                let dst = &mut out[start..start + raw_payload_bytes];
                grib1_pack_dense!(
                    sl,
                    dst,
                    2,
                    sp.dec_scale,
                    d_factor,
                    ref_f64,
                    inv_bin,
                    max_int_f,
                    max_int,
                    |q: u64, slot: &mut [u8]| slot.copy_from_slice(&(q as u16).to_be_bytes())
                );
                return;
            }
            24 => {
                let start = out.len();
                out.resize(start + raw_payload_bytes, 0);
                let dst = &mut out[start..start + raw_payload_bytes];
                grib1_pack_dense!(
                    sl,
                    dst,
                    3,
                    sp.dec_scale,
                    d_factor,
                    ref_f64,
                    inv_bin,
                    max_int_f,
                    max_int,
                    |q: u64, slot: &mut [u8]| {
                        let q32 = q as u32;
                        slot[0] = ((q32 >> 16) & 0xff) as u8;
                        slot[1] = ((q32 >> 8) & 0xff) as u8;
                        slot[2] = (q32 & 0xff) as u8;
                    }
                );
                return;
            }
            bpv => {
                let mut bw = DirectBitWriter::new(out);
                if sp.dec_scale == 0 {
                    for &v in sl {
                        let q =
                            quantize_nonneg((v.as_f64() - ref_f64) * inv_bin, max_int_f, max_int);
                        bw.write_bits(q, bpv);
                    }
                } else {
                    for &v in sl {
                        let q = quantize_nonneg(
                            (v.as_f64() * d_factor - ref_f64) * inv_bin,
                            max_int_f,
                            max_int,
                        );
                        bw.write_bits(q, bpv);
                    }
                }
                bw.align_to_byte();
                return;
            }
        }
    }

    match sp.bpv {
        8 => {
            if sp.dec_scale == 0 {
                for &v in sl {
                    if !v.is_nan_val() {
                        out.push(quantize_nonneg(
                            (v.as_f64() - ref_f64) * inv_bin,
                            max_int_f,
                            max_int,
                        ) as u8);
                    }
                }
            } else {
                for &v in sl {
                    if !v.is_nan_val() {
                        out.push(quantize_nonneg(
                            (v.as_f64() * d_factor - ref_f64) * inv_bin,
                            max_int_f,
                            max_int,
                        ) as u8);
                    }
                }
            }
        }
        16 => {
            if sp.dec_scale == 0 {
                for &v in sl {
                    if !v.is_nan_val() {
                        let q =
                            quantize_nonneg((v.as_f64() - ref_f64) * inv_bin, max_int_f, max_int)
                                as u16;
                        out.extend_from_slice(&q.to_be_bytes());
                    }
                }
            } else {
                for &v in sl {
                    if !v.is_nan_val() {
                        let q = quantize_nonneg(
                            (v.as_f64() * d_factor - ref_f64) * inv_bin,
                            max_int_f,
                            max_int,
                        ) as u16;
                        out.extend_from_slice(&q.to_be_bytes());
                    }
                }
            }
        }
        24 => {
            if sp.dec_scale == 0 {
                for &v in sl {
                    if !v.is_nan_val() {
                        let q =
                            quantize_nonneg((v.as_f64() - ref_f64) * inv_bin, max_int_f, max_int)
                                as u32;
                        out.push(((q >> 16) & 0xff) as u8);
                        out.push(((q >> 8) & 0xff) as u8);
                        out.push((q & 0xff) as u8);
                    }
                }
            } else {
                for &v in sl {
                    if !v.is_nan_val() {
                        let q = quantize_nonneg(
                            (v.as_f64() * d_factor - ref_f64) * inv_bin,
                            max_int_f,
                            max_int,
                        ) as u32;
                        out.push(((q >> 16) & 0xff) as u8);
                        out.push(((q >> 8) & 0xff) as u8);
                        out.push((q & 0xff) as u8);
                    }
                }
            }
        }
        bpv => {
            let mut bw = DirectBitWriter::new(out);
            if sp.dec_scale == 0 {
                for &v in sl {
                    if !v.is_nan_val() {
                        let q =
                            quantize_nonneg((v.as_f64() - ref_f64) * inv_bin, max_int_f, max_int);
                        bw.write_bits(q, bpv);
                    }
                }
            } else {
                for &v in sl {
                    if !v.is_nan_val() {
                        let q = quantize_nonneg(
                            (v.as_f64() * d_factor - ref_f64) * inv_bin,
                            max_int_f,
                            max_int,
                        );
                        bw.write_bits(q, bpv);
                    }
                }
            }
            bw.align_to_byte();
        }
    }
}

fn append_grib1_section4(
    out: &mut Vec<u8>,
    values: InputValues<'_>,
    has_nan: bool,
    n_coded: usize,
    raw_payload_bytes: usize,
    padded_payload_bytes: usize,
    unused_bits: u8,
    coded_sec4_len: usize,
    sp: &Grib1ScaleParams,
) -> Result<(), EncodeError> {
    let start = out.len();
    out.resize(start + 11, 0);
    let hdr = &mut out[start..start + 11];
    write_u24_be(&mut hdr[0..3], coded_sec4_len);
    hdr[3] = unused_bits & 0x0f; // grid point data, simple packing, floating-point values
    hdr[4..6].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
    hdr[6..10].copy_from_slice(&sp.ref_bytes);
    hdr[10] = sp.bpv;

    if !sp.is_constant && sp.bpv > 0 && n_coded > 0 {
        match values {
            InputValues::F32(sl) => {
                append_grib1_payload_slice(out, sl, has_nan, n_coded, raw_payload_bytes, sp);
            }
            InputValues::F64(sl) => {
                append_grib1_payload_slice(out, sl, has_nan, n_coded, raw_payload_bytes, sp);
            }
        }
    }

    if padded_payload_bytes > raw_payload_bytes {
        out.resize(out.len() + (padded_payload_bytes - raw_payload_bytes), 0);
    }
    Ok(())
}

/// Encode a single GRIB Edition 1 message (`grid_simple`, optional BMS, GRIBEX >= 8 MiB length).
pub fn encode_grib1_message(
    values: InputValues<'_>,
    spec: &Grib1EncodeSpec,
    bits_per_value: u8,
    decimal_scale_factor: i16,
) -> Result<Vec<u8>, EncodeError> {
    let (expected_points, _, _) = spec.grid.expected_points()?;
    if values.len() != expected_points {
        return Err(EncodeError::GridSizeMismatch {
            expected: expected_points,
            actual: values.len(),
        });
    }

    let scan = scan_values(values)?;
    let sp = compute_grib1_scale(&scan, bits_per_value, decimal_scale_factor)?;

    let s1 = build_grib1_section1(spec, scan.has_nan, sp.dec_scale)?;
    let s2 = build_grib1_section2(spec)?;
    let s3_info = if scan.has_nan {
        Some(grib1_section3_len(values.len())?)
    } else {
        None
    };

    let total_bits =
        scan.n_coded
            .checked_mul(sp.bpv as usize)
            .ok_or_else(|| EncodeError::InvalidParameter {
                msg: "GRIB1 packed bit count overflows usize".to_string(),
            })?;
    let raw_payload_bytes = total_bits.div_ceil(8);
    let padded_payload_bytes = if (11 + raw_payload_bytes) % 2 == 1 {
        raw_payload_bytes + 1
    } else {
        raw_payload_bytes
    };
    let actual_sec4_len = 11 + padded_payload_bytes;
    let unused_bits = (padded_payload_bytes * 8 - total_bits) as u8;

    let s3_len = s3_info.map_or(0, |(len, _)| len);
    let total_len = 8 + s1.len() + s2.len() + s3_len + actual_sec4_len + 4;

    let mut s0 = [0u8; 8];
    s0[0..4].copy_from_slice(b"GRIB");
    s0[7] = 1;

    let coded_sec4_len = if total_len < 0x80_0000 {
        write_u24_be(&mut s0[4..7], total_len);
        actual_sec4_len
    } else {
        // GRIBEX 120-byte block length trick with bit-23 flag (`0x80_0000`)
        let body_len = total_len - 4;
        let rem = body_len % 120;
        let coded_s4 = if rem == 0 { 0 } else { 120 - rem };
        let k_blocks = (body_len + coded_s4) / 120;
        if k_blocks > 0x7f_ffff {
            return Err(EncodeError::InvalidParameter {
                msg: format!("GRIB1 total length {total_len} exceeds ~1 GiB GRIBEX limit"),
            });
        }
        let raw_tlen = k_blocks | 0x80_0000;
        write_u24_be(&mut s0[4..7], raw_tlen);
        coded_s4
    };

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&s0);
    out.extend_from_slice(&s1);
    out.extend_from_slice(&s2);
    if let Some((len, u_bits)) = s3_info {
        append_grib1_section3(&mut out, values, len, u_bits);
    }
    append_grib1_section4(
        &mut out,
        values,
        scan.has_nan,
        scan.n_coded,
        raw_payload_bytes,
        padded_payload_bytes,
        unused_bits,
        coded_sec4_len,
        &sp,
    )?;
    out.extend_from_slice(b"7777");
    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

struct ParsedGrib2Field<'a> {
    discipline: u8,
    sec1: &'a [u8],
    sec2: Option<&'a [u8]>,
    sec3: &'a [u8],
    sec4: &'a [u8],
    sec5: &'a [u8],
    sec6: &'a [u8],
    sec7: &'a [u8],
}

fn parse_grib2_fields<'a>(msg: &'a [u8]) -> Result<Vec<ParsedGrib2Field<'a>>, EncodeError> {
    if msg.len() < 20 || &msg[0..4] != b"GRIB" || &msg[msg.len() - 4..] != b"7777" {
        return Err(EncodeError::InvalidTemplate {
            msg: "GRIB2 message missing valid GRIB/7777 framing".to_string(),
        });
    }
    if msg[7] != 2 {
        return Err(EncodeError::InvalidTemplate {
            msg: format!("expected GRIB edition 2, got {}", msg[7]),
        });
    }
    let total_len = u64_be(&msg[8..16]) as usize;
    if total_len != msg.len() {
        return Err(EncodeError::InvalidTemplate {
            msg: format!(
                "GRIB2 totalLength {} does not match buffer length {}",
                total_len,
                msg.len()
            ),
        });
    }

    let discipline = msg[6];
    let body_end = msg.len() - 4;
    let mut pos = 16usize;

    let mut sec1: Option<&'a [u8]> = None;
    let mut sec2: Option<&'a [u8]> = None;
    let mut sec3: Option<&'a [u8]> = None;
    let mut sec4: Option<&'a [u8]> = None;
    let mut sec5: Option<&'a [u8]> = None;
    let mut sec6: Option<&'a [u8]> = None;
    let mut prev_sec6: Option<&'a [u8]> = None;
    let mut fields = Vec::new();

    while pos < body_end {
        if pos + 5 > body_end {
            return Err(EncodeError::InvalidTemplate {
                msg: format!("truncated GRIB2 section header at byte {pos}"),
            });
        }
        let sec_len = u32_be(&msg[pos..pos + 4]) as usize;
        let sec_num = msg[pos + 4];
        if sec_len < 5 || pos + sec_len > body_end {
            return Err(EncodeError::InvalidTemplate {
                msg: format!("invalid GRIB2 section {sec_num} length {sec_len} at byte {pos}"),
            });
        }
        let sec = &msg[pos..pos + sec_len];
        pos += sec_len;

        match sec_num {
            1 => {
                sec1 = Some(sec);
                sec2 = None;
                sec3 = None;
                sec4 = None;
                sec5 = None;
                sec6 = None;
            }
            2 => {
                sec2 = Some(sec);
                sec4 = None;
                sec5 = None;
                sec6 = None;
            }
            3 => {
                sec3 = Some(sec);
                sec4 = None;
                sec5 = None;
                sec6 = None;
            }
            4 => {
                sec4 = Some(sec);
                sec5 = None;
                sec6 = None;
            }
            5 => {
                sec5 = Some(sec);
            }
            6 => {
                if sec.len() < 6 {
                    return Err(EncodeError::InvalidTemplate {
                        msg: "GRIB2 Section 6 shorter than 6 bytes".to_string(),
                    });
                }
                if sec[5] == 254 {
                    sec6 = Some(prev_sec6.ok_or_else(|| EncodeError::InvalidTemplate {
                        msg: "GRIB2 Section 6 indicator 254 without prior bitmap".to_string(),
                    })?);
                } else {
                    sec6 = Some(sec);
                    if sec[5] == 0 {
                        prev_sec6 = Some(sec);
                    }
                }
            }
            7 => {
                let f = ParsedGrib2Field {
                    discipline,
                    sec1: sec1.ok_or_else(|| EncodeError::InvalidTemplate {
                        msg: "GRIB2 field missing Section 1".to_string(),
                    })?,
                    sec2,
                    sec3: sec3.ok_or_else(|| EncodeError::InvalidTemplate {
                        msg: "GRIB2 field missing Section 3".to_string(),
                    })?,
                    sec4: sec4.ok_or_else(|| EncodeError::InvalidTemplate {
                        msg: "GRIB2 field missing Section 4".to_string(),
                    })?,
                    sec5: sec5.ok_or_else(|| EncodeError::InvalidTemplate {
                        msg: "GRIB2 field missing Section 5".to_string(),
                    })?,
                    sec6: sec6.ok_or_else(|| EncodeError::InvalidTemplate {
                        msg: "GRIB2 field missing Section 6".to_string(),
                    })?,
                    sec7: sec,
                };
                fields.push(f);
            }
            _ => {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("unexpected GRIB2 section number {sec_num}"),
                });
            }
        }
    }

    if fields.is_empty() {
        return Err(EncodeError::InvalidTemplate {
            msg: "GRIB2 message contains no Section 7 data fields".to_string(),
        });
    }
    Ok(fields)
}

/// Bundle consecutive compatible single-field GRIB2 messages into multi-submessage GRIB2 messages.
///
/// Consecutive fields sharing identical `discipline`, Section 1 (Identification), and optional
/// Section 2 (Local Use) are merged under one Section 0 + Section 1 (+ Section 2) and one
/// trailing `b"7777"`. Within each bundle, Section 3 (Grid Definition) is emitted only for the
/// first field or when it differs from the preceding field's Section 3.
pub fn bundle_grib2_messages(messages: &[Vec<u8>]) -> Result<Vec<u8>, EncodeError> {
    if messages.is_empty() {
        return Ok(Vec::new());
    }
    let slices: Vec<&[u8]> = messages.iter().map(Vec::as_slice).collect();
    bundle_grib2_messages_slices(&slices)
}

/// Zero-copy slice variant of [`bundle_grib2_messages`].
pub fn bundle_grib2_messages_slices(messages: &[&[u8]]) -> Result<Vec<u8>, EncodeError> {
    if messages.is_empty() {
        return Ok(Vec::new());
    }

    let mut all_fields = Vec::with_capacity(messages.len());
    let mut total_input_bytes = 0usize;
    for &slice in messages {
        total_input_bytes += slice.len();
        all_fields.extend(parse_grib2_fields(slice)?);
    }

    let mut out = Vec::with_capacity(total_input_bytes);
    let mut idx = 0usize;
    while idx < all_fields.len() {
        let first = &all_fields[idx];
        let disc = first.discipline;
        let s1 = first.sec1;
        let s2 = first.sec2;

        let msg_start = out.len();
        out.resize(msg_start + 16, 0);
        out.extend_from_slice(s1);
        if let Some(sec2) = s2 {
            out.extend_from_slice(sec2);
        }

        let mut prev_sec3: Option<&[u8]> = None;
        while idx < all_fields.len() {
            let f = &all_fields[idx];
            if f.discipline != disc || f.sec1 != s1 || f.sec2 != s2 {
                break;
            }
            if prev_sec3 != Some(f.sec3) {
                out.extend_from_slice(f.sec3);
                prev_sec3 = Some(f.sec3);
            }
            out.extend_from_slice(f.sec4);
            out.extend_from_slice(f.sec5);
            out.extend_from_slice(f.sec6);
            out.extend_from_slice(f.sec7);
            idx += 1;
        }

        out.extend_from_slice(b"7777");
        let bundled_len = (out.len() - msg_start) as u64;
        out[msg_start..msg_start + 16].copy_from_slice(&build_section0(disc, bundled_len));
    }

    Ok(out)
}

/// Stream-bundle consecutive compatible GRIB2 messages directly into a `Write` sink without
/// allocating a monolithic output `Vec<u8>`.
pub fn bundle_grib2_messages_to_writer<T: AsRef<[u8]>, W: std::io::Write>(
    messages: &[T],
    writer: &mut W,
    path_for_err: &str,
) -> Result<usize, EncodeError> {
    if messages.is_empty() {
        return Ok(0);
    }

    let mut all_fields = Vec::with_capacity(messages.len());
    for msg in messages {
        all_fields.extend(parse_grib2_fields(msg.as_ref())?);
    }

    let mut written = 0usize;
    let mut idx = 0usize;
    while idx < all_fields.len() {
        let first = &all_fields[idx];
        let disc = first.discipline;
        let s1 = first.sec1;
        let s2 = first.sec2;

        let mut group_len = 16usize + s1.len() + s2.map_or(0, |v| v.len()) + 4;
        let mut end = idx;
        let mut prev_sec3: Option<&[u8]> = None;
        while end < all_fields.len() {
            let f = &all_fields[end];
            if f.discipline != disc || f.sec1 != s1 || f.sec2 != s2 {
                break;
            }
            if prev_sec3 != Some(f.sec3) {
                group_len += f.sec3.len();
                prev_sec3 = Some(f.sec3);
            }
            group_len += f.sec4.len() + f.sec5.len() + f.sec6.len() + f.sec7.len();
            end += 1;
        }

        let map_io = |source: std::io::Error| EncodeError::Io {
            path: path_for_err.to_string(),
            source,
        };
        let sec0 = build_section0(disc, group_len as u64);
        writer.write_all(&sec0).map_err(map_io)?;
        writer.write_all(s1).map_err(map_io)?;
        if let Some(sec2) = s2 {
            writer.write_all(sec2).map_err(map_io)?;
        }

        let mut emit_prev_sec3: Option<&[u8]> = None;
        for f in &all_fields[idx..end] {
            if emit_prev_sec3 != Some(f.sec3) {
                writer.write_all(f.sec3).map_err(map_io)?;
                emit_prev_sec3 = Some(f.sec3);
            }
            writer.write_all(f.sec4).map_err(map_io)?;
            writer.write_all(f.sec5).map_err(map_io)?;
            writer.write_all(f.sec6).map_err(map_io)?;
            writer.write_all(f.sec7).map_err(map_io)?;
        }
        writer.write_all(b"7777").map_err(map_io)?;
        written += group_len;
        idx = end;
    }

    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::OutputSlice;
    use crate::decode::{decode_submessage, DecodeOptions};
    use crate::encode::{encode_grib2_message, Grib2EncodeSpec, PackingSpec};
    use crate::grid::{build_grid_coordinates, read_grib1_pv};
    use crate::header::{extract_submessage_meta, GribFile};
    use gribx_registry::Registry;

    #[test]
    fn ibm_f32_exact_inverse_and_known_vectors() {
        assert_eq!(encode_ibm_f32(0.0), [0, 0, 0, 0]);
        assert_eq!(encode_ibm_f32(-0.0), [0, 0, 0, 0]);
        assert_eq!(encode_ibm_f32(1.0), 0x4110_0000u32.to_be_bytes());
        assert_eq!(encode_ibm_f32(-24.0), 0xc218_0000u32.to_be_bytes());
        assert_eq!(encode_ibm_f32(100.0), 0x4264_0000u32.to_be_bytes());
        assert_eq!(encode_ibm_f32(0.5), 0x4080_0000u32.to_be_bytes());
        assert_eq!(
            encode_ibm_f32(5.397605346934028e-79),
            0x0010_0000u32.to_be_bytes()
        );
        assert_eq!(
            encode_ibm_f32(7.2370051459731155e75),
            0x7fff_ffffu32.to_be_bytes()
        );
        assert_eq!(encode_ibm_f32(f64::NAN), [0, 0, 0, 0]);
        assert_eq!(encode_ibm_f32(f64::INFINITY), 0x7fff_ffffu32.to_be_bytes());
        assert_eq!(
            encode_ibm_f32(f64::NEG_INFINITY),
            0xffff_ffffu32.to_be_bytes()
        );

        // Exact inverse across all normalized IBM exponents & representative mantissas
        for c in 0u32..=127 {
            for &m in &[0x10_0000u32, 0x12_3456, 0x80_0001, 0xff_fffe, 0xff_ffff] {
                for &sign in &[0u32, 0x8000_0000] {
                    let raw = sign | (c << 24) | m;
                    let val = ibm_to_f64(raw);
                    assert_eq!(
                        encode_ibm_f32(val),
                        raw.to_be_bytes(),
                        "inverse mismatch for raw={raw:#010x} val={val}"
                    );
                }
            }
        }

        // Floor helper must always satisfy ibm_to_f64(raw) <= val
        for &v in &[
            0.0,
            -0.0,
            0.1,
            -0.1,
            273.15,
            -273.15,
            1e-10,
            -1e-10,
            1e10,
            -1e10,
            1.0 + 1e-12,
            1.0 - 1e-12,
            -1.0 + 1e-12,
            -1.0 - 1e-12,
        ] {
            let b = encode_ibm_f32_floor(v).unwrap();
            let decoded = ibm_to_f64(u32::from_be_bytes(b));
            assert!(decoded <= v, "floor failed for {v}: decoded={decoded}");
        }
        assert_eq!(
            encode_ibm_f32_floor(0.1).unwrap(),
            0x4019_9999u32.to_be_bytes()
        );
        assert_eq!(
            encode_ibm_f32_floor(-0.1).unwrap(),
            0xc019_999au32.to_be_bytes()
        );
    }

    #[test]
    fn grib1_simple_roundtrip_widths_and_scales() {
        let vals_f64: Vec<f64> = (0..12).map(|i| -12.34 + (i as f64) * 3.21).collect();
        let vals_f32: Vec<f32> = vals_f64.iter().map(|&v| v as f32).collect();

        for &bpv in &[0u8, 1, 3, 7, 8, 12, 16, 20, 24] {
            for &dec in &[-1i16, 0, 2] {
                let mut spec = Grib1EncodeSpec::default();
                spec.grid = GridSpec::RegularLl {
                    ni: 4,
                    nj: 3,
                    lat_first: 30.0,
                    lat_last: 10.0,
                    lon_first: 100.0,
                    lon_last: 130.0,
                    di: None,
                    dj: None,
                    i_scans_negatively: false,
                    j_scans_positively: false,
                    j_points_are_consecutive: false,
                    alternative_row_scanning: false,
                    uv_relative_to_grid: false,
                };
                for (is_f32, input) in [
                    (false, InputValues::F64(&vals_f64)),
                    (true, InputValues::F32(&vals_f32)),
                ] {
                    let msg = encode_grib1_message(input, &spec, bpv, dec).unwrap();
                    assert_eq!(&msg[0..4], b"GRIB");
                    assert_eq!(msg[7], 1);
                    assert_eq!(&msg[msg.len() - 4..], b"7777");

                    let gf = GribFile::from_bytes(msg);
                    assert_eq!(gf.submessages().len(), 1);
                    let sub = &gf.submessages()[0];
                    let meta = extract_submessage_meta(
                        gf.as_bytes(),
                        sub,
                        Registry::global(),
                        false,
                        true,
                    );
                    assert_eq!(meta.packing_type, "grid_simple");
                    assert_eq!(meta.bits_per_value, bpv);
                    assert_eq!(meta.grid.number_of_points, 12);

                    let mut decoded = vec![0.0_f64; 12];
                    let mut os = OutputSlice::F64(&mut decoded);
                    decode_submessage(
                        gf.as_bytes(),
                        sub,
                        &meta.grid,
                        DecodeOptions::default(),
                        &mut os,
                    )
                    .unwrap();

                    if bpv == 0 {
                        for &d in &decoded {
                            assert!((d - vals_f64[0]).abs() < 1e-4);
                        }
                    } else {
                        let span = vals_f64[11] - vals_f64[0];
                        let tol = span / (((1u64 << bpv) - 1) as f64) * 1.1 + 1e-4;
                        for (i, (&orig, &dec_v)) in vals_f64.iter().zip(decoded.iter()).enumerate()
                        {
                            assert!(
                                (orig - dec_v).abs() <= tol,
                                "bpv={bpv} dec={dec} is_f32={is_f32} idx={i}: orig={orig} dec={dec_v} tol={tol}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn grib1_bitmap_nan_and_all_nan_roundtrip() {
        for &n in &[5usize, 6, 9, 12, 17] {
            let mut vals: Vec<f64> = (0..n).map(|i| 250.0 + (i as f64) * 2.5).collect();
            vals[0] = f64::NAN;
            vals[n / 2] = f64::NAN;
            vals[n - 1] = f64::NAN;

            let mut spec = Grib1EncodeSpec::default();
            spec.grid = GridSpec::RegularLl {
                ni: n as u32,
                nj: 1,
                lat_first: 10.0,
                lat_last: 10.0,
                lon_first: 0.0,
                lon_last: (n - 1) as f64,
                di: Some(1.0),
                dj: Some(0.0),
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            };

            let msg = encode_grib1_message(InputValues::F64(&vals), &spec, 12, 0).unwrap();
            let gf = GribFile::from_bytes(msg);
            assert_eq!(gf.submessages().len(), 1);
            let sub = &gf.submessages()[0];
            assert!(sub.sections[3].is_some());
            assert_eq!(sub.sections[3].unwrap().len % 2, 0);
            assert_eq!(sub.sections[4].unwrap().len % 2, 0);

            let meta = extract_submessage_meta(gf.as_bytes(), sub, Registry::global(), false, true);
            let mut out = vec![0.0_f64; n];
            let mut os = OutputSlice::F64(&mut out);
            decode_submessage(
                gf.as_bytes(),
                sub,
                &meta.grid,
                DecodeOptions {
                    missing_value: -9999.0,
                    ..Default::default()
                },
                &mut os,
            )
            .unwrap();
            for (i, (&orig, &dec_v)) in vals.iter().zip(out.iter()).enumerate() {
                if orig.is_nan() {
                    assert_eq!(dec_v, -9999.0, "n={n} idx={i} expected missing");
                } else {
                    assert!(
                        (orig - dec_v).abs() < 0.05,
                        "n={n} idx={i}: {orig} vs {dec_v}"
                    );
                }
            }
        }

        // All-NaN field
        let all_nan = vec![f64::NAN; 6];
        let mut spec = Grib1EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 3,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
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
        let msg = encode_grib1_message(InputValues::F64(&all_nan), &spec, 16, 0).unwrap();
        let gf = GribFile::from_bytes(msg);
        let sub = &gf.submessages()[0];
        let meta = extract_submessage_meta(gf.as_bytes(), sub, Registry::global(), false, true);
        let mut out = vec![0.0_f64; 6];
        let mut os = OutputSlice::F64(&mut out);
        decode_submessage(
            gf.as_bytes(),
            sub,
            &meta.grid,
            DecodeOptions {
                missing_value: -9999.0,
                ..Default::default()
            },
            &mut os,
        )
        .unwrap();
        assert!(out.iter().all(|&v| v == -9999.0));
    }

    #[test]
    fn grib1_all_six_grid_types_and_pds_metadata_roundtrip() {
        let grids = [
            (
                "regular_ll",
                GridSpec::RegularLl {
                    ni: 4,
                    nj: 3,
                    lat_first: 60.0,
                    lat_last: 40.0,
                    lon_first: -10.0,
                    lon_last: 20.0,
                    di: Some(10.0),
                    dj: Some(10.0),
                    i_scans_negatively: false,
                    j_scans_positively: false,
                    j_points_are_consecutive: false,
                    alternative_row_scanning: false,
                    uv_relative_to_grid: true,
                },
                32usize,
            ),
            (
                "regular_gg",
                GridSpec::RegularGg {
                    ni: 8,
                    nj: 4,
                    n: 2,
                    lat_first: None,
                    lat_last: None,
                    lon_first: 0.0,
                    lon_last: None,
                    di: None,
                    i_scans_negatively: false,
                    j_scans_positively: false,
                    j_points_are_consecutive: false,
                    alternative_row_scanning: false,
                    uv_relative_to_grid: false,
                },
                32usize,
            ),
            (
                "rotated_ll",
                GridSpec::RotatedLl {
                    ni: 4,
                    nj: 3,
                    lat_first: 10.0,
                    lat_last: -10.0,
                    lon_first: -20.0,
                    lon_last: 10.0,
                    di: Some(10.0),
                    dj: Some(10.0),
                    lat_south_pole: -35.0,
                    lon_south_pole: 15.0,
                    angle_of_rotation: 12.5,
                    i_scans_negatively: false,
                    j_scans_positively: false,
                    j_points_are_consecutive: false,
                    alternative_row_scanning: false,
                    uv_relative_to_grid: false,
                },
                42usize,
            ),
            (
                "mercator",
                GridSpec::Mercator {
                    ni: 4,
                    nj: 3,
                    lat_first: 10.0,
                    lon_first: 20.0,
                    lat_last: 30.0,
                    lon_last: 50.0,
                    lad: 20.0,
                    orientation_of_grid: 0.0,
                    dx_metres: 25_000.0,
                    dy_metres: 25_000.0,
                    i_scans_negatively: false,
                    j_scans_positively: true,
                    j_points_are_consecutive: false,
                    alternative_row_scanning: false,
                    uv_relative_to_grid: false,
                },
                42usize,
            ),
            (
                "polar_stereographic",
                GridSpec::PolarStereographic {
                    nx: 4,
                    ny: 3,
                    lat_first: 50.0,
                    lon_first: -100.0,
                    lad: 60.0,
                    lov: -90.0,
                    dx_metres: 50_000.0,
                    dy_metres: 50_000.0,
                    south_pole_on_plane: false,
                    i_scans_negatively: false,
                    j_scans_positively: true,
                    j_points_are_consecutive: false,
                    alternative_row_scanning: false,
                    uv_relative_to_grid: true,
                },
                32usize,
            ),
            (
                "lambert",
                GridSpec::Lambert {
                    nx: 4,
                    ny: 3,
                    lat_first: 30.0,
                    lon_first: -100.0,
                    lad: 33.0,
                    lov: -95.0,
                    dx_metres: 10_000.0,
                    dy_metres: 10_000.0,
                    latin1: 33.0,
                    latin2: 45.0,
                    lat_south_pole: -90.0,
                    lon_south_pole: 0.0,
                    south_pole_on_plane: false,
                    i_scans_negatively: false,
                    j_scans_positively: true,
                    j_points_are_consecutive: false,
                    alternative_row_scanning: false,
                    uv_relative_to_grid: false,
                },
                42usize,
            ),
        ];

        for (expected_type, grid, expected_base_s2_len) in grids {
            let n = grid.expected_points().unwrap().0;
            let vals: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.5).collect();
            let mut spec = Grib1EncodeSpec::default();
            spec.year = 2000;
            spec.month = 12;
            spec.day = 31;
            spec.hour = 18;
            spec.minute = 30;
            spec.indicator_of_type_of_level = 112;
            spec.level = 10;
            spec.level2 = Some(40);
            spec.pv = vec![1.0, 0.5, 0.0];
            spec.grid = grid;

            let msg = encode_grib1_message(InputValues::F64(&vals), &spec, 16, 0).unwrap();
            let gf = GribFile::from_bytes(msg);
            assert_eq!(gf.submessages().len(), 1);
            let sub = &gf.submessages()[0];
            let s2 = sub.sections[2].unwrap().slice(gf.as_bytes());
            assert_eq!(s2.len(), expected_base_s2_len + 12);

            let s1 = sub.sections[1].unwrap().slice(gf.as_bytes());
            assert_eq!(s1[10], 10);
            assert_eq!(s1[11], 40);
            let meta = extract_submessage_meta(gf.as_bytes(), sub, Registry::global(), false, true);
            assert_eq!(meta.grid.grid_type, expected_type);
            assert_eq!(meta.grid.number_of_points, n);
            assert_eq!(meta.resolved.data_date, 20001231);
            assert_eq!(meta.resolved.data_time, 1830);
            assert_eq!(meta.resolved.level, 10.0);
            assert_eq!(read_grib1_pv(s2), vec![1.0, 0.5, 0.0]);
            let coords = build_grid_coordinates(&meta.grid).unwrap();
            match coords {
                crate::grid::GridCoordinates::Regular1D {
                    latitudes,
                    longitudes,
                } => assert_eq!(latitudes.len() * longitudes.len(), n),
                crate::grid::GridCoordinates::Regular2D { ny, nx, .. } => {
                    assert_eq!(ny * nx, n);
                }
                crate::grid::GridCoordinates::UnsupportedProjection { .. } => {
                    assert_eq!(meta.grid.ni, Some(4));
                    assert_eq!(meta.grid.nj, Some(3));
                }
                _ => unreachable!(),
            }
        }

        // Unsupported GRIB1 grids & flags
        let mut bad = Grib1EncodeSpec::default();
        bad.grid = GridSpec::SphericalHarmonics {
            j: 10,
            k: 10,
            m: 10,
        };
        let sh_vals = vec![0.0_f64; bad.grid.expected_points().unwrap().0];
        assert!(encode_grib1_message(InputValues::F64(&sh_vals), &bad, 16, 0).is_err());
        assert!(
            encode_grib1_message(InputValues::F64(&[1.0]), &Grib1EncodeSpec::default(), 25, 0)
                .is_err()
        );
    }

    #[test]
    fn grib1_over_8mib_gribex_length_roundtrip() {
        // Test 8..16 MiB AND >16 MiB, including exact body_len % 120 == 0 case
        for (ni, nj) in [(2000u32, 4250u32), (1397u32, 6013u32), (4000u32, 4250u32)] {
            let n = (ni as usize) * (nj as usize);
            let mut vals = vec![42.0_f32; n];
            vals[0] = 0.0;
            vals[n - 1] = 255.0;

            let mut spec = Grib1EncodeSpec::default();
            spec.grid = GridSpec::RegularLl {
                ni,
                nj,
                lat_first: 90.0,
                lat_last: -90.0,
                lon_first: 0.0,
                lon_last: 359.0,
                di: Some(0.1),
                dj: Some(0.1),
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            };

            let msg = encode_grib1_message(InputValues::F32(&vals), &spec, 8, 0).unwrap();
            let actual_len = msg.len();
            assert!(actual_len >= 0x80_0000);
            assert_ne!(msg[4] & 0x80, 0);

            let gf = GribFile::from_bytes(msg);
            assert_eq!(gf.submessages().len(), 1);
            let sub = &gf.submessages()[0];
            assert_eq!(sub.msg_len, actual_len);

            let meta =
                extract_submessage_meta(gf.as_bytes(), sub, Registry::global(), false, false);
            assert_eq!(meta.grid.number_of_points, n);

            let mut out = vec![0.0_f32; n];
            let mut os = OutputSlice::F32(&mut out);
            decode_submessage(
                gf.as_bytes(),
                sub,
                &meta.grid,
                DecodeOptions::default(),
                &mut os,
            )
            .unwrap();
            assert!((out[0] - 0.0).abs() < 1e-4);
            assert!((out[1] - 42.0).abs() < 1e-4);
            assert!((out[n - 1] - 255.0).abs() < 1e-4);
        }
    }

    #[test]
    fn bundle_grib2_messages_roundtrip_and_grouping() {
        assert!(bundle_grib2_messages(&[]).unwrap().is_empty());

        let make_msg = |disc: u8, hour: u8, ni: u32, nj: u32, param: u8, vals: &[f64]| {
            let mut spec = Grib2EncodeSpec::default();
            spec.discipline = disc;
            spec.hour = hour;
            spec.parameter_number = param;
            spec.grid = GridSpec::RegularLl {
                ni,
                nj,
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
            encode_grib2_message(
                InputValues::F64(vals),
                &spec,
                PackingSpec::Simple {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                },
            )
            .unwrap()
        };

        let v1 = vec![1.0, 2.0, 3.0, 4.0, f64::NAN, 6.0];
        let v2 = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let v3 = vec![100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0];
        let v4 = vec![-5.0, -4.0, -3.0, -2.0, -1.0, 0.0];

        // Msg 0 & 1 share (disc=0, hour=0, 3x2 grid) -> bundled with ONE Sec 3
        // Msg 2 shares (disc=0, hour=0) with 4x2 grid -> same GRIB2 message, updated Sec 3
        // Msg 3 has hour=6 -> new GRIB2 message
        let m0 = make_msg(0, 0, 3, 2, 0, &v1);
        let m1 = make_msg(0, 0, 3, 2, 1, &v2);
        let m2 = make_msg(0, 0, 4, 2, 2, &v3);
        let m3 = make_msg(0, 6, 3, 2, 0, &v4);

        let bundled = bundle_grib2_messages(&[m0, m1, m2, m3]).unwrap();
        let grib_headers = bundled.windows(4).filter(|w| w == b"GRIB").count();
        let end_markers = bundled.windows(4).filter(|w| w == b"7777").count();
        assert_eq!(grib_headers, 2);
        assert_eq!(end_markers, 2);

        let gf = GribFile::from_bytes(bundled);
        assert_eq!(gf.submessages().len(), 4);
        assert_eq!(gf.submessages()[0].sub_index, 0);
        assert_eq!(gf.submessages()[1].sub_index, 1);
        assert_eq!(gf.submessages()[2].sub_index, 2);
        assert_eq!(gf.submessages()[3].sub_index, 0);

        let expected_all: [&[f64]; 4] = [&v1, &v2, &v3, &v4];
        for (i, sub) in gf.submessages().iter().enumerate() {
            let meta = extract_submessage_meta(gf.as_bytes(), sub, Registry::global(), false, true);
            let mut out = vec![0.0_f64; meta.grid.number_of_points];
            let mut os = OutputSlice::F64(&mut out);
            decode_submessage(
                gf.as_bytes(),
                sub,
                &meta.grid,
                DecodeOptions {
                    missing_value: -9999.0,
                    ..Default::default()
                },
                &mut os,
            )
            .unwrap();
            for (&orig, &dec) in expected_all[i].iter().zip(out.iter()) {
                if orig.is_nan() {
                    assert_eq!(dec, -9999.0);
                } else {
                    assert!((orig - dec).abs() < 0.05, "sub {i}: {orig} vs {dec}");
                }
            }
        }

        // Test Section 2 Local Use grouping: identical Sec 2 bundles, differing Sec 2 splits
        let mut m_base = make_msg(0, 0, 3, 2, 0, &v2);
        let mut m_base2 = make_msg(0, 0, 3, 2, 1, &v2);
        let inject_sec2 = |msg: &mut Vec<u8>, tag: u8| {
            let s1_len = u32_be(&msg[16..20]) as usize;
            let insert_at = 16 + s1_len;
            let sec2 = [0, 0, 0, 7, 2, 0xaa, tag];
            msg.splice(insert_at..insert_at, sec2);
            let new_len = msg.len() as u64;
            msg[8..16].copy_from_slice(&new_len.to_be_bytes());
        };
        inject_sec2(&mut m_base, 1);
        inject_sec2(&mut m_base2, 1);
        let mut m_diff_s2 = make_msg(0, 0, 3, 2, 2, &v2);
        inject_sec2(&mut m_diff_s2, 2);

        let bundled_s2 = bundle_grib2_messages(&[m_base, m_base2, m_diff_s2]).unwrap();
        assert_eq!(bundled_s2.windows(4).filter(|w| w == b"GRIB").count(), 2);
        let gf_s2 = GribFile::from_bytes(bundled_s2);
        assert_eq!(gf_s2.submessages().len(), 3);
        assert!(gf_s2.submessages()[0].sections[2].is_some());
        assert_eq!(
            gf_s2.submessages()[0].sections[2],
            gf_s2.submessages()[1].sections[2]
        );
        assert_ne!(
            gf_s2.submessages()[1].sections[2]
                .unwrap()
                .slice(gf_s2.as_bytes()),
            gf_s2.submessages()[2].sections[2]
                .unwrap()
                .slice(gf_s2.as_bytes())
        );
    }
}
