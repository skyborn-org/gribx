//! Pure-Rust GRIB Edition 1 writer and multi-submessage GRIB2 message bundler.

use crate::bitstream::{ibm_to_f64, signed2, u24_be, u32_be, u64_be};
use crate::encode::packing::{encode_signed2, DirectBitWriter, InputValues};
use crate::encode::second_order::{
    apply_spatial_differencing_ext, bits_needed_u64, build_bitmap_in_coding_order,
    quantize_and_build_bitmap_with_params, resolve_row_layout, split_groups_dynamic,
    write_second_order_payload,
};
use crate::encode::sections::{build_section0, GridSpec};
use crate::error::EncodeError;
use crate::grid::{gaussian_latitudes, parse_grib1_grid_with_centre};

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
fn write_grib1_latlon_body_with_flags(
    s2: &mut [u8],
    drt: u8,
    ni: u16,
    nj: u16,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    res_flags: u8,
    di_raw: u16,
    dj_or_n_raw: u16,
    scan: u8,
) -> Result<(), EncodeError> {
    s2[5] = drt;
    s2[6..8].copy_from_slice(&ni.to_be_bytes());
    s2[8..10].copy_from_slice(&nj.to_be_bytes());
    s2[10..13].copy_from_slice(&lat_milli(lat1)?);
    s2[13..16].copy_from_slice(&lon_milli(lon1)?);
    s2[16] = res_flags;
    s2[17..20].copy_from_slice(&lat_milli(lat2)?);
    s2[20..23].copy_from_slice(&lon_milli(lon2)?);
    s2[23..25].copy_from_slice(&di_raw.to_be_bytes());
    s2[25..27].copy_from_slice(&dj_or_n_raw.to_be_bytes());
    s2[27] = scan;
    Ok(())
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
    write_grib1_latlon_body_with_flags(
        s2,
        drt,
        ni,
        nj,
        lat1,
        lon1,
        lat2,
        lon2,
        0x80 | (u8::from(uv_rel) << 3),
        di_raw,
        dj_or_n_raw,
        scan,
    )
}

fn build_grib1_section2(spec: &Grib1EncodeSpec) -> Result<Vec<u8>, EncodeError> {
    let nv = u8::try_from(spec.pv.len()).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("GRIB1 pv length {} exceeds u8::MAX", spec.pv.len()),
    })?;

    let (base_len, extra_len): (usize, usize) = match &spec.grid {
        GridSpec::RegularLl { .. }
        | GridSpec::RegularGg { .. }
        | GridSpec::PolarStereographic { .. }
        | GridSpec::SphericalHarmonics { .. } => (32, 0),
        GridSpec::RotatedLl { .. } | GridSpec::Mercator { .. } | GridSpec::Lambert { .. } => {
            (42, 0)
        }
        GridSpec::ReducedGg { n, pl, .. } => {
            if pl.is_empty() {
                return Err(EncodeError::InvalidParameter {
                    msg: "GRIB1 reduced_gg requires non-empty pl array".to_string(),
                });
            }
            let _ = u16_grid_dim(pl.len() as u32, "nj")?;
            let _ = u16_grid_dim(*n, "n")?;
            (32, pl.len() * 2)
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

    let total_len = base_len + 4 * (nv as usize) + extra_len;
    if total_len > 0xff_ffff {
        return Err(EncodeError::InvalidParameter {
            msg: format!("GRIB1 Section 2 length {total_len} exceeds 24-bit limit"),
        });
    }
    let mut s2 = vec![0u8; total_len];
    write_u24_be(&mut s2[0..3], total_len);
    s2[3] = nv;
    s2[4] = if nv > 0 || matches!(&spec.grid, GridSpec::ReducedGg { .. }) {
        (base_len + 1) as u8
    } else {
        255
    };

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
            let nj16 = u16_grid_dim(pl.len() as u32, "nj")?;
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
            let max_pl = (*pl.iter().max().unwrap_or(&1)).max(1);
            let lon2 = lon_last.unwrap_or_else(|| 360.0 - 360.0 / (max_pl as f64));
            let scan = pack_grib1_scan(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            )?;
            write_grib1_latlon_body_with_flags(
                &mut s2,
                4,
                0xffff,
                nj16,
                lat1,
                *lon_first,
                lat2,
                lon2,
                u8::from(*uv_relative_to_grid) << 3,
                0xffff,
                n16,
                scan,
            )?;
            let pl_off = base_len + 4 * (nv as usize);
            for (idx, &count) in pl.iter().enumerate() {
                let off = pl_off + idx * 2;
                s2[off..off + 2].copy_from_slice(&count.to_be_bytes());
            }
        }
        GridSpec::SphericalHarmonics { j, k, m } => {
            let j16 = u16::try_from(*j).map_err(|_| EncodeError::InvalidParameter {
                msg: format!("GRIB1 spherical harmonics J={j} exceeds u16::MAX"),
            })?;
            let k16 = u16::try_from(*k).map_err(|_| EncodeError::InvalidParameter {
                msg: format!("GRIB1 spherical harmonics K={k} exceeds u16::MAX"),
            })?;
            let m16 = u16::try_from(*m).map_err(|_| EncodeError::InvalidParameter {
                msg: format!("GRIB1 spherical harmonics M={m} exceeds u16::MAX"),
            })?;
            s2[5] = 50;
            s2[6..8].copy_from_slice(&j16.to_be_bytes());
            s2[8..10].copy_from_slice(&k16.to_be_bytes());
            s2[10..12].copy_from_slice(&m16.to_be_bytes());
            s2[12] = 1;
            s2[13] = 1;
        }
        GridSpec::Healpix { .. } | GridSpec::Projection(_) => unreachable!(),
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

/// Supported GRIB Edition 1 binary data packing algorithms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Grib1Packing {
    Simple,
    Ieee {
        precision: u8,
    },
    SecondOrder {
        spatial_diff_order: u8,
        boustrophedonic: bool,
    },
    SpectralSimple,
    SpectralComplex {
        sub_trunc: Option<u8>,
        laplacian: Option<f64>,
    },
}

/// Optional Section 1 overrides applied when cloning a GRIB Edition 1 template.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Grib1TemplateOverrides {
    pub centre: Option<u8>,
    pub sub_centre: Option<u8>,
    pub table2_version: Option<u8>,
    pub generating_process_identifier: Option<u8>,
    pub indicator_of_parameter: Option<u8>,
    pub indicator_of_type_of_level: Option<u8>,
    pub level: Option<u16>,
    pub level2: Option<u8>,
    pub data_date: Option<u32>,
    pub data_time: Option<u32>,
    pub unit_of_time_range: Option<u8>,
    pub p1: Option<u8>,
    pub p2: Option<u8>,
    pub time_range_indicator: Option<u8>,
}

/// Packing selection when encoding from a GRIB Edition 1 template.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Grib1TemplatePacking {
    Inherit {
        bits_per_value: Option<u8>,
        decimal_scale_factor: Option<i16>,
    },
    Explicit {
        packing: Grib1Packing,
        bits_per_value: u8,
        decimal_scale_factor: i16,
    },
}

impl Default for Grib1TemplatePacking {
    fn default() -> Self {
        Self::Inherit {
            bits_per_value: None,
            decimal_scale_factor: None,
        }
    }
}

fn values_are_constant(values: InputValues<'_>) -> bool {
    match values {
        InputValues::F32(slice) => {
            let mut first: Option<f32> = None;
            for &v in slice {
                if v.is_nan() {
                    continue;
                }
                match first {
                    None => first = Some(v),
                    Some(f) if v != f => return false,
                    _ => {}
                }
            }
            true
        }
        InputValues::F64(slice) => {
            let mut first: Option<f64> = None;
            for &v in slice {
                if v.is_nan() {
                    continue;
                }
                match first {
                    None => first = Some(v),
                    Some(f) if v != f => return false,
                    _ => {}
                }
            }
            true
        }
    }
}

fn check_no_nan_nonfinite(values: InputValues<'_>, context: &str) -> Result<Vec<f64>, EncodeError> {
    let mut out = Vec::with_capacity(values.len());
    match values {
        InputValues::F32(sl) => {
            for &v in sl {
                if !v.is_finite() {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!("{context} does not permit non-finite or NaN value {v}"),
                    });
                }
                out.push(v as f64);
            }
        }
        InputValues::F64(sl) => {
            for &v in sl {
                if !v.is_finite() {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!("{context} does not permit non-finite or NaN value {v}"),
                    });
                }
                out.push(v);
            }
        }
    }
    Ok(out)
}

fn estimate_grib1_laplacian_operator(vals: &[f64], pen_j: usize, sub_k: usize) -> f64 {
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut sum_xx = 0.0_f64;
    let mut sum_xy = 0.0_f64;
    let mut count = 0usize;

    let mut maxv = pen_j + 1;
    let mut mmax = 0usize;
    let mut sub_k_rem = sub_k as isize;
    let mut idx = 0usize;

    while maxv > 0 {
        let mut hcount = 0usize;
        if sub_k_rem >= 0 {
            let hc = (sub_k_rem as usize) + 1;
            idx += 2 * hc;
            hcount = hc;
            sub_k_rem -= 1;
        }
        for n in (mmax + hcount)..=pen_j {
            let re = vals[idx];
            let im = if mmax == 0 { 0.0 } else { vals[idx + 1] };
            idx += 2;
            let amp = re.abs().max(im.abs());
            if amp > 0.0 && n > 0 {
                let x = ((n * (n + 1)) as f64).ln();
                let y = amp.ln();
                sum_x += x;
                sum_y += y;
                sum_xx += x * x;
                sum_xy += x * y;
                count += 1;
            }
        }
        maxv -= 1;
        mmax += 1;
    }

    if count < 2 {
        return 0.0;
    }
    let nf = count as f64;
    let denom = nf * sum_xx - sum_x * sum_x;
    if denom.abs() < 1e-12 {
        return 0.0;
    }
    let slope = (nf * sum_xy - sum_x * sum_y) / denom;
    (-slope).clamp(-5.0, 5.0)
}

fn build_grib1_section0(total_len: usize) -> Result<([u8; 8], Option<usize>), EncodeError> {
    let mut s0 = [0u8; 8];
    s0[0..4].copy_from_slice(b"GRIB");
    s0[7] = 1;
    if total_len < 0x80_0000 {
        write_u24_be(&mut s0[4..7], total_len);
        Ok((s0, None))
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
        Ok((s0, Some(coded_s4)))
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

fn append_grib1_section3_from_bitmap_bytes(
    out: &mut Vec<u8>,
    bmp: &[u8],
    sec_len: usize,
    unused_bits: u8,
) {
    let start = out.len();
    out.resize(start + sec_len, 0);
    let s3 = &mut out[start..start + sec_len];
    write_u24_be(&mut s3[0..3], sec_len);
    s3[3] = unused_bits;
    let copy_len = bmp.len().min(sec_len - 6);
    s3[6..6 + copy_len].copy_from_slice(&bmp[..copy_len]);
}

#[allow(clippy::too_many_arguments)]
fn assemble_grib1_ieee(
    s1: &mut [u8],
    s2: Option<&[u8]>,
    values: InputValues<'_>,
    precision: u8,
) -> Result<Vec<u8>, EncodeError> {
    if precision != 1 && precision != 2 {
        return Err(EncodeError::UnsupportedPacking {
            msg: format!("GRIB1 grid_ieee precision={precision} must be 1 (32-bit) or 2 (64-bit)"),
        });
    }
    let scan = scan_values(values)?;
    s1[7] = (s1[7] & !0x40) | if scan.has_nan { 0x40 } else { 0 };
    s1[26..28].copy_from_slice(&[0, 0]);

    let s2_len = s2.map_or(0, |v| v.len());
    let s3_info = if scan.has_nan {
        Some(grib1_section3_len(values.len())?)
    } else {
        None
    };
    let s3_len = s3_info.map_or(0, |(len, _)| len);
    let elem_bytes = if precision == 1 { 4 } else { 8 };
    let actual_sec4_len = 12 + scan.n_coded * elem_bytes;
    let total_len = 8 + s1.len() + s2_len + s3_len + actual_sec4_len + 4;
    let (s0, gribex_s4) = build_grib1_section0(total_len)?;
    let coded_sec4_len = gribex_s4.unwrap_or(actual_sec4_len);

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&s0);
    out.extend_from_slice(s1);
    if let Some(sec2) = s2 {
        out.extend_from_slice(sec2);
    }
    if let Some((len, u_bits)) = s3_info {
        append_grib1_section3(&mut out, values, len, u_bits);
    }

    let s4_start = out.len();
    out.resize(s4_start + 12, 0);
    let hdr = &mut out[s4_start..s4_start + 12];
    write_u24_be(&mut hdr[0..3], coded_sec4_len);
    hdr[3] = 0x30; // integerPointValues (0x20) + additionalFlagPresent (0x10)
    hdr[10] = 0;
    hdr[11] = precision;

    match (values, precision) {
        (InputValues::F32(sl), 1) => {
            for &v in sl {
                if !v.is_nan() {
                    out.extend_from_slice(&v.to_be_bytes());
                }
            }
        }
        (InputValues::F32(sl), _) => {
            for &v in sl {
                if !v.is_nan() {
                    out.extend_from_slice(&(v as f64).to_be_bytes());
                }
            }
        }
        (InputValues::F64(sl), 1) => {
            for &v in sl {
                if !v.is_nan() {
                    out.extend_from_slice(&(v as f32).to_be_bytes());
                }
            }
        }
        (InputValues::F64(sl), _) => {
            for &v in sl {
                if !v.is_nan() {
                    out.extend_from_slice(&v.to_be_bytes());
                }
            }
        }
    }
    out.extend_from_slice(b"7777");
    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn assemble_grib1_second_order(
    s1: &mut [u8],
    s2: Option<&[u8]>,
    values: InputValues<'_>,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    spatial_diff_order: u8,
    boustrophedonic: bool,
) -> Result<Vec<u8>, EncodeError> {
    if spatial_diff_order > 3 {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "unsupported GRIB1 second-order spatial_diff_order={spatial_diff_order}; expected 0..=3"
            ),
        });
    }

    let (ni, nj, pl, j_consec) = if boustrophedonic {
        if let Some(sec2) = s2 {
            let g = parse_grib1_grid_with_centre(sec2, Some(s1[4] as u16));
            (g.ni, g.nj, g.pl, g.j_points_are_consecutive)
        } else {
            (None, None, None, false)
        }
    } else {
        (None, None, None, false)
    };
    let layout = resolve_row_layout(
        values.len(),
        boustrophedonic,
        ni,
        nj,
        pl.as_deref(),
        j_consec,
    )?;

    let scan = scan_values(values)?;
    let sp = compute_grib1_scale(&scan, bits_per_value, decimal_scale_factor)?;
    s1[7] = (s1[7] & !0x40) | if scan.has_nan { 0x40 } else { 0 };
    s1[26..28].copy_from_slice(&encode_signed2(sp.dec_scale as i64)?);

    let s2_len = s2.map_or(0, |v| v.len());
    let s3_info = if scan.has_nan {
        Some(grib1_section3_len(values.len())?)
    } else {
        None
    };
    let s3_len = s3_info.map_or(0, |(len, _)| len);

    if scan.n_coded == 0 || sp.is_constant {
        let bmp = if scan.has_nan {
            if scan.n_coded == 0 {
                vec![0u8; values.len().div_ceil(8)]
            } else {
                build_bitmap_in_coding_order(values, &layout)
            }
        } else {
            Vec::new()
        };
        let (ngroups, num_second_order, width_of_lengths, gl_bytes) = if scan.n_coded == 0 {
            (0usize, 0usize, 0u8, 0usize)
        } else {
            let wl = bits_needed_u64(scan.n_coded as u64).max(1);
            (1usize, scan.n_coded, wl, (wl as usize).div_ceil(8))
        };
        let nl = 26u16;
        let n1 = (26 + gl_bytes).min(u16::MAX as usize) as u16;
        let n2 = n1;
        let actual_sec4_len = 25 + gl_bytes;
        let total_len = 8 + s1.len() + s2_len + s3_len + actual_sec4_len + 4;
        let (s0, gribex_s4) = build_grib1_section0(total_len)?;
        let coded_sec4_len = gribex_s4.unwrap_or(actual_sec4_len);

        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&s0);
        out.extend_from_slice(s1);
        if let Some(sec2) = s2 {
            out.extend_from_slice(sec2);
        }
        if let Some((len, u_bits)) = s3_info {
            append_grib1_section3_from_bitmap_bytes(&mut out, &bmp, len, u_bits);
        }

        let s4_start = out.len();
        out.resize(s4_start + 25, 0);
        let hdr = &mut out[s4_start..s4_start + 25];
        write_u24_be(&mut hdr[0..3], coded_sec4_len);
        hdr[3] = 0x40; // complexPacking = 1, halfByte = 0
        hdr[4..6].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
        hdr[6..10].copy_from_slice(&sp.ref_bytes);
        hdr[10] = 0; // widthOfFirstOrderValues
        hdr[11..13].copy_from_slice(&n1.to_be_bytes());
        hdr[13] = 0x18 | if boustrophedonic { 0x04 } else { 0 };
        hdr[14..16].copy_from_slice(&n2.to_be_bytes());
        hdr[16..18].copy_from_slice(&(ngroups as u16).to_be_bytes());
        hdr[18..20].copy_from_slice(&(num_second_order as u16).to_be_bytes());
        hdr[20] = 0;
        hdr[21] = 0;
        hdr[22] = width_of_lengths;
        hdr[23..25].copy_from_slice(&nl.to_be_bytes());
        if ngroups == 1 {
            let mut bw = DirectBitWriter::new(&mut out);
            bw.write_bits(scan.n_coded as u64, width_of_lengths);
            bw.align_to_byte();
        }
        out.extend_from_slice(b"7777");
        debug_assert_eq!(out.len(), total_len);
        return Ok(out);
    }

    let effective_order = if spatial_diff_order == 0 || scan.n_coded <= spatial_diff_order as usize
    {
        0u8
    } else {
        spatial_diff_order
    };

    let (mut sec_val, bmp) = quantize_and_build_bitmap_with_params(
        values,
        scan.n_coded,
        scan.has_nan,
        sp.bpv,
        sp.ref_f64,
        sp.bin_scale,
        sp.dec_scale,
        &layout,
    );

    let (extras, bias, width_of_spd) =
        apply_spatial_differencing_ext(&mut sec_val, effective_order);
    let residuals = &sec_val[effective_order as usize..];
    let num_second_order = residuals.len();
    let groups = split_groups_dynamic(residuals);
    let ngroups = groups.len();

    let max_fov = groups.iter().map(|g| g.min_val as u64).max().unwrap_or(0);
    let width_of_fov = bits_needed_u64(max_fov);

    let mut max_gw = 0u8;
    let mut max_gl = 0u32;
    let mut total_val_bits = 0usize;
    for g in &groups {
        let w = g.width();
        if w > max_gw {
            max_gw = w;
        }
        if g.len > max_gl {
            max_gl = g.len;
        }
        total_val_bits += g.len() * (w as usize);
    }
    let width_of_widths = bits_needed_u64(max_gw as u64);
    let width_of_lengths = bits_needed_u64(max_gl as u64);

    if width_of_fov > 64
        || max_gw > 64
        || width_of_widths > 64
        || width_of_lengths > 64
        || width_of_spd > 64
    {
        return Err(EncodeError::InvalidParameter {
            msg: "GRIB1 second-order descriptor bit width exceeds 64".to_string(),
        });
    }

    let extra_values = u8::try_from(ngroups >> 16).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("GRIB1 second-order numberOfGroups {ngroups} exceeds 24-bit limit"),
    })?;
    let coded_num_groups = (ngroups & 0xffff) as u16;

    let spd_bytes = if effective_order > 0 {
        1 + ((width_of_spd as usize) * (effective_order as usize + 1)).div_ceil(8)
    } else {
        0
    };
    let gw_bytes = (ngroups * (width_of_widths as usize)).div_ceil(8);
    let gl_bytes = (ngroups * (width_of_lengths as usize)).div_ceil(8);
    let fov_bytes = (ngroups * (width_of_fov as usize)).div_ceil(8);
    let val_bytes = total_val_bits.div_ceil(8);

    let header_end = 25 + spd_bytes;
    let nl = (1 + header_end + gw_bytes).min(u16::MAX as usize) as u16;
    let n1 = (1 + header_end + gw_bytes + gl_bytes).min(u16::MAX as usize) as u16;
    let n2 = (1 + header_end + gw_bytes + gl_bytes + fov_bytes).min(u16::MAX as usize) as u16;
    let actual_sec4_len = header_end + gw_bytes + gl_bytes + fov_bytes + val_bytes;
    let total_len = 8 + s1.len() + s2_len + s3_len + actual_sec4_len + 4;
    let (s0, gribex_s4) = build_grib1_section0(total_len)?;
    let coded_sec4_len = gribex_s4.unwrap_or(actual_sec4_len);

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&s0);
    out.extend_from_slice(s1);
    if let Some(sec2) = s2 {
        out.extend_from_slice(sec2);
    }
    if let Some((len, u_bits)) = s3_info {
        append_grib1_section3_from_bitmap_bytes(&mut out, &bmp, len, u_bits);
    }

    let s4_start = out.len();
    out.resize(s4_start + 25, 0);
    {
        let hdr = &mut out[s4_start..s4_start + 25];
        write_u24_be(&mut hdr[0..3], coded_sec4_len);
        hdr[3] = 0x40;
        hdr[4..6].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
        hdr[6..10].copy_from_slice(&sp.ref_bytes);
        hdr[10] = width_of_fov;
        hdr[11..13].copy_from_slice(&n1.to_be_bytes());
        hdr[13] = 0x18 | (if boustrophedonic { 0x04 } else { 0 }) | (effective_order & 0x03);
        hdr[14..16].copy_from_slice(&n2.to_be_bytes());
        hdr[16..18].copy_from_slice(&coded_num_groups.to_be_bytes());
        hdr[18..20].copy_from_slice(&(num_second_order as u16).to_be_bytes());
        hdr[20] = extra_values;
        hdr[21] = width_of_widths;
        hdr[22] = width_of_lengths;
        hdr[23..25].copy_from_slice(&nl.to_be_bytes());
    }

    if effective_order > 0 {
        out.push(width_of_spd);
        let mut bw = DirectBitWriter::new(&mut out);
        for &ex in extras[..effective_order as usize].iter() {
            bw.write_bits(ex as u64, width_of_spd);
        }
        let sign_bit = if bias < 0 {
            1u64 << (width_of_spd - 1)
        } else {
            0
        };
        bw.write_bits(sign_bit | bias.unsigned_abs(), width_of_spd);
        bw.align_to_byte();
    }

    let unused_bits = write_second_order_payload(
        &mut out,
        &groups,
        residuals,
        width_of_widths,
        width_of_lengths,
        width_of_fov,
    );
    out[s4_start + 3] = 0x40 | (unused_bits & 0x0f);
    out.extend_from_slice(b"7777");
    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn assemble_grib1_message(
    s1: &mut [u8],
    s2: Option<&[u8]>,
    values: InputValues<'_>,
    sh_jkm: Option<(u32, u32, u32)>,
    packing: Grib1Packing,
    bits_per_value: u8,
    decimal_scale_factor: i16,
) -> Result<Vec<u8>, EncodeError> {
    let s2_len = s2.map_or(0, |v| v.len());
    match packing {
        Grib1Packing::Simple => {
            if sh_jkm.is_some() {
                return Err(EncodeError::UnsupportedPacking {
                    msg: "GRIB1 grid_simple packing cannot be used with spherical harmonics grid"
                        .to_string(),
                });
            }
            let scan = scan_values(values)?;
            let sp = compute_grib1_scale(&scan, bits_per_value, decimal_scale_factor)?;
            s1[7] = (s1[7] & !0x40) | if scan.has_nan { 0x40 } else { 0 };
            s1[26..28].copy_from_slice(&encode_signed2(sp.dec_scale as i64)?);

            let s3_info = if scan.has_nan {
                Some(grib1_section3_len(values.len())?)
            } else {
                None
            };
            let total_bits = scan.n_coded.checked_mul(sp.bpv as usize).ok_or_else(|| {
                EncodeError::InvalidParameter {
                    msg: "GRIB1 packed bit count overflows usize".to_string(),
                }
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
            let total_len = 8 + s1.len() + s2_len + s3_len + actual_sec4_len + 4;
            let (s0, gribex_s4) = build_grib1_section0(total_len)?;
            let coded_sec4_len = gribex_s4.unwrap_or(actual_sec4_len);

            let mut out = Vec::with_capacity(total_len);
            out.extend_from_slice(&s0);
            out.extend_from_slice(s1);
            if let Some(sec2) = s2 {
                out.extend_from_slice(sec2);
            }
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
        Grib1Packing::Ieee { precision } => {
            if sh_jkm.is_some() {
                return Err(EncodeError::UnsupportedPacking {
                    msg: "GRIB1 grid_ieee packing cannot be used with spherical harmonics grid"
                        .to_string(),
                });
            }
            assemble_grib1_ieee(s1, s2, values, precision)
        }
        Grib1Packing::SecondOrder {
            spatial_diff_order,
            boustrophedonic,
        } => {
            if sh_jkm.is_some() {
                return Err(EncodeError::UnsupportedPacking {
                    msg: "GRIB1 grid_second_order packing cannot be used with spherical harmonics grid"
                        .to_string(),
                });
            }
            assemble_grib1_second_order(
                s1,
                s2,
                values,
                bits_per_value,
                decimal_scale_factor,
                spatial_diff_order,
                boustrophedonic,
            )
        }
        Grib1Packing::SpectralSimple => {
            if sh_jkm.is_none() {
                return Err(EncodeError::UnsupportedPacking {
                    msg: "GRIB1 spectral_simple packing requires spherical harmonics grid"
                        .to_string(),
                });
            }
            let vals = check_no_nan_nonfinite(values, "GRIB1 spectral_simple")?;
            if vals.is_empty() {
                return Err(EncodeError::InvalidParameter {
                    msg: "GRIB1 spectral_simple requires at least 1 coefficient".to_string(),
                });
            }
            if vals[0].abs() > IBM_MAX_F64 {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "GRIB1 spectral_simple realPartOf00 {} overflows IBM f32",
                        vals[0]
                    ),
                });
            }
            let real_00_bytes = encode_ibm_f32(vals[0]);
            let tail = &vals[1..];
            let tail_scan = scan_values(InputValues::F64(tail))?;
            let sp = compute_grib1_scale(&tail_scan, bits_per_value, decimal_scale_factor)?;

            s1[7] &= !0x40;
            s1[26..28].copy_from_slice(&encode_signed2(sp.dec_scale as i64)?);

            let total_bits = if sp.is_constant || sp.bpv == 0 || tail.is_empty() {
                0
            } else {
                tail.len().checked_mul(sp.bpv as usize).ok_or_else(|| {
                    EncodeError::InvalidParameter {
                        msg: "GRIB1 spectral_simple packed bit count overflows usize".to_string(),
                    }
                })?
            };
            let raw_payload_bytes = total_bits.div_ceil(8);
            let padded_payload_bytes = if (15 + raw_payload_bytes) % 2 == 1 {
                raw_payload_bytes + 1
            } else {
                raw_payload_bytes
            };
            let actual_sec4_len = 15 + padded_payload_bytes;
            let unused_bits = (padded_payload_bytes * 8 - total_bits) as u8;
            let total_len = 8 + s1.len() + s2_len + actual_sec4_len + 4;
            let (s0, gribex_s4) = build_grib1_section0(total_len)?;
            let coded_sec4_len = gribex_s4.unwrap_or(actual_sec4_len);

            let mut out = Vec::with_capacity(total_len);
            out.extend_from_slice(&s0);
            out.extend_from_slice(s1);
            if let Some(sec2) = s2 {
                out.extend_from_slice(sec2);
            }
            let s4_start = out.len();
            out.resize(s4_start + 15, 0);
            let hdr = &mut out[s4_start..s4_start + 15];
            write_u24_be(&mut hdr[0..3], coded_sec4_len);
            hdr[3] = 0x80 | (unused_bits & 0x0f);
            hdr[4..6].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
            hdr[6..10].copy_from_slice(&sp.ref_bytes);
            hdr[10] = sp.bpv;
            hdr[11..15].copy_from_slice(&real_00_bytes);

            if !sp.is_constant && sp.bpv > 0 && !tail.is_empty() {
                append_grib1_payload_slice(
                    &mut out,
                    tail,
                    false,
                    tail.len(),
                    raw_payload_bytes,
                    &sp,
                );
            }
            if padded_payload_bytes > raw_payload_bytes {
                out.resize(out.len() + (padded_payload_bytes - raw_payload_bytes), 0);
            }
            out.extend_from_slice(b"7777");
            debug_assert_eq!(out.len(), total_len);
            Ok(out)
        }
        Grib1Packing::SpectralComplex {
            sub_trunc,
            laplacian,
        } => {
            let Some((j, k, m)) = sh_jkm else {
                return Err(EncodeError::UnsupportedPacking {
                    msg: "GRIB1 spectral_complex packing requires spherical harmonics grid"
                        .to_string(),
                });
            };
            if j != k || j != m {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "GRIB1 spectral_complex requires triangular truncation J=K=M ({j},{k},{m})"
                    ),
                });
            }
            if bits_per_value > 24 {
                return Err(EncodeError::UnsupportedPacking {
                    msg: format!(
                        "GRIB1 spectral_complex bits_per_value={bits_per_value} exceeds 24"
                    ),
                });
            }
            let pen_j = j as usize;
            let n_vals = (pen_j + 1) * (pen_j + 2);
            let vals = check_no_nan_nonfinite(values, "GRIB1 spectral_complex")?;
            if vals.len() != n_vals {
                return Err(EncodeError::GridSizeMismatch {
                    expected: n_vals,
                    actual: vals.len(),
                });
            }

            let sub_k = match sub_trunc {
                Some(s) => {
                    let su = s as usize;
                    if su > pen_j {
                        return Err(EncodeError::InvalidParameter {
                            msg: format!(
                                "GRIB1 spectral_complex sub_trunc ({su}) exceeds J ({pen_j})"
                            ),
                        });
                    }
                    su
                }
                None => {
                    if pen_j == 0 {
                        0
                    } else {
                        (pen_j / 2).min(20).max(1)
                    }
                }
            };
            let sub_u8 = u8::try_from(sub_k).map_err(|_| EncodeError::InvalidParameter {
                msg: format!("GRIB1 spectral_complex sub_trunc ({sub_k}) exceeds u8::MAX"),
            })?;

            let p_raw = match laplacian {
                Some(p) => {
                    if !p.is_finite() {
                        return Err(EncodeError::InvalidParameter {
                            msg: format!(
                                "GRIB1 spectral_complex non-finite laplacian_operator {p}"
                            ),
                        });
                    }
                    p
                }
                None => estimate_grib1_laplacian_operator(&vals, pen_j, sub_k),
            };
            let p_scaled = (p_raw * 1000.0).round() as i64;
            let p_bytes = encode_signed2(p_scaled)?;
            let p_eff = (p_scaled as f64) / 1000.0;

            let unpacked_count = (sub_k + 1) * (sub_k + 2);
            let unpacked_bytes = 4 * unpacked_count;
            let s4_off = 8 + s1.len() + s2_len;
            let n_octet = (s4_off + 18 + unpacked_bytes).min(u16::MAX as usize) as u16;

            if sub_k == pen_j {
                let d_factor = if decimal_scale_factor == 0 {
                    1.0
                } else {
                    10.0_f64.powi(decimal_scale_factor as i32)
                };
                s1[7] &= !0x40;
                s1[26..28].copy_from_slice(&encode_signed2(decimal_scale_factor as i64)?);

                let actual_sec4_len = 18 + unpacked_bytes;
                let total_len = 8 + s1.len() + s2_len + actual_sec4_len + 4;
                let (s0, gribex_s4) = build_grib1_section0(total_len)?;
                let coded_sec4_len = gribex_s4.unwrap_or(actual_sec4_len);

                let mut out = Vec::with_capacity(total_len);
                out.extend_from_slice(&s0);
                out.extend_from_slice(s1);
                if let Some(sec2) = s2 {
                    out.extend_from_slice(sec2);
                }
                let s4_start = out.len();
                out.resize(s4_start + 18, 0);
                let hdr = &mut out[s4_start..s4_start + 18];
                write_u24_be(&mut hdr[0..3], coded_sec4_len);
                hdr[3] = 0xC0;
                hdr[11..13].copy_from_slice(&n_octet.to_be_bytes());
                hdr[13..15].copy_from_slice(&p_bytes);
                hdr[15] = sub_u8;
                hdr[16] = sub_u8;
                hdr[17] = sub_u8;

                for &v in &vals {
                    let scaled = v * d_factor;
                    if !scaled.is_finite() || scaled.abs() > IBM_MAX_F64 {
                        return Err(EncodeError::InvalidParameter {
                            msg: format!(
                                "GRIB1 spectral_complex unpacked value {scaled} overflows IBM f32"
                            ),
                        });
                    }
                    out.extend_from_slice(&encode_ibm_f32(scaled));
                }
                out.extend_from_slice(b"7777");
                debug_assert_eq!(out.len(), total_len);
                return Ok(out);
            }

            let mut op_factors = vec![1.0_f64; pen_j + 1];
            for (n, slot) in op_factors.iter_mut().enumerate().skip(1) {
                *slot = ((n * (n + 1)) as f64).powf(p_eff);
            }

            let h_pairs = unpacked_count / 2;
            let total_pairs = n_vals / 2;
            let packed_pairs = total_pairs - h_pairs;

            let mut unpacked_prefix = Vec::with_capacity(unpacked_bytes);
            let mut packed_vals = Vec::with_capacity(packed_pairs * 2);
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;

            let mut maxv = pen_j + 1;
            let mut mmax = 0usize;
            let mut sub_k_rem = sub_k as isize;
            let mut idx = 0usize;

            while maxv > 0 {
                let mut hcount = 0usize;
                if sub_k_rem >= 0 {
                    let hc_max = sub_k_rem as usize;
                    let hc = hc_max + 1;
                    for i_hc in 0..hc {
                        let n = mmax + i_hc;
                        // Match GRIB1 GRIBEX/ecCodes `gribex_sh_bug_present`: boundary `n == sub_k`
                        // in the unpacked subset is multiplied by `(n*(n+1))^p` on encode and
                        // divided by the same factor on decode.
                        let scale_bug = if i_hc == hc_max && n > 0 {
                            op_factors[n]
                        } else {
                            1.0
                        };
                        let re = vals[idx] * scale_bug;
                        let im = vals[idx + 1] * scale_bug;
                        if !re.is_finite()
                            || re.abs() > IBM_MAX_F64
                            || !im.is_finite()
                            || im.abs() > IBM_MAX_F64
                        {
                            return Err(EncodeError::InvalidParameter {
                                msg: format!(
                                    "GRIB1 spectral_complex unpacked coefficient ({re}, {im}) overflows IBM f32"
                                ),
                            });
                        }
                        unpacked_prefix.extend_from_slice(&encode_ibm_f32(re));
                        unpacked_prefix.extend_from_slice(&encode_ibm_f32(im));
                        idx += 2;
                    }
                    hcount = hc;
                    sub_k_rem -= 1;
                }

                for n in (mmax + hcount)..=pen_j {
                    let operat = op_factors[n];
                    let re_s = vals[idx] * operat;
                    if !re_s.is_finite() {
                        return Err(EncodeError::InvalidParameter {
                            msg: format!(
                                "GRIB1 Laplacian-scaled spectral coefficient overflowed at n={n}"
                            ),
                        });
                    }
                    if re_s < min_v {
                        min_v = re_s;
                    }
                    if re_s > max_v {
                        max_v = re_s;
                    }
                    packed_vals.push(re_s);

                    if mmax == 0 {
                        packed_vals.push(f64::NAN);
                    } else {
                        let im_s = vals[idx + 1] * operat;
                        if !im_s.is_finite() {
                            return Err(EncodeError::InvalidParameter {
                                msg: format!(
                                    "GRIB1 Laplacian-scaled spectral coefficient overflowed at n={n}"
                                ),
                            });
                        }
                        if im_s < min_v {
                            min_v = im_s;
                        }
                        if im_s > max_v {
                            max_v = im_s;
                        }
                        packed_vals.push(im_s);
                    }
                    idx += 2;
                }

                maxv -= 1;
                mmax += 1;
            }

            let n_coded_packed = packed_vals.len();
            let packed_scan = ValueScan {
                n_coded: n_coded_packed,
                has_nan: false,
                min_raw: min_v,
                max_raw: max_v,
            };
            let sp = compute_grib1_scale(&packed_scan, bits_per_value, decimal_scale_factor)?;

            s1[7] &= !0x40;
            s1[26..28].copy_from_slice(&encode_signed2(sp.dec_scale as i64)?);

            let total_bits = if sp.is_constant || sp.bpv == 0 {
                0
            } else {
                n_coded_packed.checked_mul(sp.bpv as usize).ok_or_else(|| {
                    EncodeError::InvalidParameter {
                        msg: "GRIB1 spectral_complex bit count overflows usize".to_string(),
                    }
                })?
            };
            let raw_packed_bytes = total_bits.div_ceil(8);
            let padded_packed_bytes = if (18 + unpacked_bytes + raw_packed_bytes) % 2 == 1 {
                raw_packed_bytes + 1
            } else {
                raw_packed_bytes
            };
            let actual_sec4_len = 18 + unpacked_bytes + padded_packed_bytes;
            let unused_bits = (padded_packed_bytes * 8 - total_bits) as u8;
            let total_len = 8 + s1.len() + s2_len + actual_sec4_len + 4;
            let (s0, gribex_s4) = build_grib1_section0(total_len)?;
            let coded_sec4_len = gribex_s4.unwrap_or(actual_sec4_len);

            let mut out = Vec::with_capacity(total_len);
            out.extend_from_slice(&s0);
            out.extend_from_slice(s1);
            if let Some(sec2) = s2 {
                out.extend_from_slice(sec2);
            }
            let s4_start = out.len();
            out.resize(s4_start + 18, 0);
            let hdr = &mut out[s4_start..s4_start + 18];
            write_u24_be(&mut hdr[0..3], coded_sec4_len);
            hdr[3] = 0xC0 | (unused_bits & 0x0f);
            hdr[4..6].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
            hdr[6..10].copy_from_slice(&sp.ref_bytes);
            hdr[10] = sp.bpv;
            hdr[11..13].copy_from_slice(&n_octet.to_be_bytes());
            hdr[13..15].copy_from_slice(&p_bytes);
            hdr[15] = sub_u8;
            hdr[16] = sub_u8;
            hdr[17] = sub_u8;
            out.extend_from_slice(&unpacked_prefix);

            if !sp.is_constant && sp.bpv > 0 {
                let d_factor = if sp.dec_scale == 0 {
                    1.0
                } else {
                    10.0_f64.powi(sp.dec_scale as i32)
                };
                let ref_f64 = sp.ref_f64;
                let inv_bin = 2.0_f64.powi(-(sp.bin_scale as i32));
                let max_int = (1u64 << sp.bpv) - 1;
                let max_int_f = max_int as f64;

                let mut bw = DirectBitWriter::new(&mut out);
                for &v in &packed_vals {
                    if v.is_nan() {
                        bw.write_bits(0, sp.bpv);
                    } else {
                        let scaled = if sp.dec_scale == 0 { v } else { v * d_factor };
                        let q = quantize_nonneg((scaled - ref_f64) * inv_bin, max_int_f, max_int);
                        bw.write_bits(q, sp.bpv);
                    }
                }
                bw.align_to_byte();
            }
            if padded_packed_bytes > raw_packed_bytes {
                out.resize(out.len() + (padded_packed_bytes - raw_packed_bytes), 0);
            }
            out.extend_from_slice(b"7777");
            debug_assert_eq!(out.len(), total_len);
            Ok(out)
        }
    }
}

/// Encode a single GRIB Edition 1 message with explicit [`Grib1Packing`] (`Simple`,
/// `SpectralSimple`, or `SpectralComplex`).
pub fn encode_grib1_message_with_packing<'a>(
    values: impl Into<InputValues<'a>>,
    spec: &Grib1EncodeSpec,
    packing: Grib1Packing,
    bits_per_value: u8,
    decimal_scale_factor: i16,
) -> Result<Vec<u8>, EncodeError> {
    let values = values.into();
    let (expected_points, _, _) = spec.grid.expected_points()?;
    if values.len() != expected_points {
        return Err(EncodeError::GridSizeMismatch {
            expected: expected_points,
            actual: values.len(),
        });
    }

    let sh_jkm = match spec.grid {
        GridSpec::SphericalHarmonics { j, k, m } => Some((j, k, m)),
        _ => None,
    };
    let mut s1 = build_grib1_section1(spec, false, decimal_scale_factor)?;
    let s2 = build_grib1_section2(spec)?;
    assemble_grib1_message(
        &mut s1,
        Some(&s2),
        values,
        sh_jkm,
        packing,
        bits_per_value,
        decimal_scale_factor,
    )
}

/// Encode a single GRIB Edition 1 message (`grid_simple` for grid-point data, `spectral_simple`
/// for spherical harmonics, optional BMS, GRIBEX >= 8 MiB length).
pub fn encode_grib1_message(
    values: InputValues<'_>,
    spec: &Grib1EncodeSpec,
    bits_per_value: u8,
    decimal_scale_factor: i16,
) -> Result<Vec<u8>, EncodeError> {
    let packing = match &spec.grid {
        GridSpec::SphericalHarmonics { .. } => Grib1Packing::SpectralSimple,
        _ => Grib1Packing::Simple,
    };
    encode_grib1_message_with_packing(values, spec, packing, bits_per_value, decimal_scale_factor)
}

struct ParsedGrib1Template<'a> {
    sec1: &'a [u8],
    sec2: Option<&'a [u8]>,
    sec4: &'a [u8],
}

fn parse_grib1_template(template: &[u8]) -> Result<ParsedGrib1Template<'_>, EncodeError> {
    if template.len() < 40 || &template[0..4] != b"GRIB" {
        return Err(EncodeError::InvalidTemplate {
            msg: "GRIB1 template must start with GRIB magic and be >= 40 bytes".to_string(),
        });
    }
    if template[7] != 1 {
        return Err(EncodeError::InvalidTemplate {
            msg: format!("expected GRIB edition 1, got {}", template[7]),
        });
    }

    let raw_tlen = u24_be(&template[4..7]);
    let mut cursor = 8usize;

    if cursor + 3 > template.len() {
        return Err(EncodeError::InvalidTemplate {
            msg: "truncated GRIB1 template Section 1 header".to_string(),
        });
    }
    let sec1_len = u24_be(&template[cursor..cursor + 3]);
    if sec1_len < 28 || cursor + sec1_len > template.len() {
        return Err(EncodeError::InvalidTemplate {
            msg: format!("invalid GRIB1 template Section 1 length {sec1_len}"),
        });
    }
    let sec1 = &template[cursor..cursor + sec1_len];
    let flags = sec1[7];
    let has_sec2 = (flags & 0x80) != 0;
    let has_sec3 = (flags & 0x40) != 0;
    cursor += sec1_len;

    let sec2 = if has_sec2 {
        if cursor + 3 > template.len() {
            return Err(EncodeError::InvalidTemplate {
                msg: "truncated GRIB1 template Section 2 header".to_string(),
            });
        }
        let sec2_len = u24_be(&template[cursor..cursor + 3]);
        if sec2_len < 6 || cursor + sec2_len > template.len() {
            return Err(EncodeError::InvalidTemplate {
                msg: format!("invalid GRIB1 template Section 2 length {sec2_len}"),
            });
        }
        let s2 = &template[cursor..cursor + sec2_len];
        cursor += sec2_len;
        Some(s2)
    } else {
        None
    };

    if has_sec3 {
        if cursor + 3 > template.len() {
            return Err(EncodeError::InvalidTemplate {
                msg: "truncated GRIB1 template Section 3 header".to_string(),
            });
        }
        let sec3_len = u24_be(&template[cursor..cursor + 3]);
        if sec3_len < 6 || cursor + sec3_len > template.len() {
            return Err(EncodeError::InvalidTemplate {
                msg: format!("invalid GRIB1 template Section 3 length {sec3_len}"),
            });
        }
        cursor += sec3_len;
    }

    if cursor + 3 > template.len() {
        return Err(EncodeError::InvalidTemplate {
            msg: "truncated GRIB1 template Section 4 header".to_string(),
        });
    }
    let coded_sec4_len = u24_be(&template[cursor..cursor + 3]);
    let actual_total = if (raw_tlen & 0x80_0000) != 0 && coded_sec4_len < 120 {
        (raw_tlen & 0x7f_ffff) * 120 - coded_sec4_len + 4
    } else {
        raw_tlen
    };
    if actual_total < 40 || actual_total > template.len() {
        return Err(EncodeError::InvalidTemplate {
            msg: format!(
                "invalid GRIB1 template totalLength {actual_total} for buffer length {}",
                template.len()
            ),
        });
    }
    if &template[actual_total - 4..actual_total] != b"7777" {
        return Err(EncodeError::InvalidTemplate {
            msg: "GRIB1 template missing 7777 end marker".to_string(),
        });
    }
    let actual_sec4_len = (actual_total - 4)
        .checked_sub(cursor)
        .filter(|&len| len >= 11)
        .ok_or_else(|| EncodeError::InvalidTemplate {
            msg: "GRIB1 template Section 4 shorter than 11 bytes".to_string(),
        })?;

    Ok(ParsedGrib1Template {
        sec1,
        sec2,
        sec4: &template[cursor..cursor + actual_sec4_len],
    })
}

fn resolve_grib1_template_packing(
    sec1: &[u8],
    sec4: &[u8],
    bpv_override: Option<u8>,
    dec_override: Option<i16>,
    values: InputValues<'_>,
) -> Result<(Grib1Packing, u8, i16), EncodeError> {
    let data_flag = sec4[3];
    let sh = (data_flag & 0x80) != 0;
    let complex = (data_flag & 0x40) != 0;
    let int_pts = (data_flag & 0x20) != 0;
    let add_flag = (data_flag & 0x10) != 0;
    let tpl_bpv = sec4[10];
    let tpl_dec = signed2(&sec1[26..28]) as i16;

    let eff_bpv = match bpv_override {
        Some(explicit) => explicit,
        None if tpl_bpv == 0 && !values_are_constant(values) => 16,
        None => tpl_bpv,
    };
    let eff_dec = dec_override.unwrap_or(tpl_dec);

    if !sh && !complex {
        if int_pts && add_flag {
            if sec4.len() < 12 {
                return Err(EncodeError::InvalidTemplate {
                    msg: "GRIB1 template grid_ieee Section 4 shorter than 12 bytes".to_string(),
                });
            }
            let tpl_prec = sec4[11];
            if !matches!(tpl_prec, 1 | 2) {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!(
                        "GRIB1 template grid_ieee has invalid IEEE precision {tpl_prec}"
                    ),
                });
            }
            let precision = match bpv_override {
                Some(32) => 1,
                Some(64) => 2,
                Some(other) => {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!(
                            "GRIB1 grid_ieee packing requires bits_per_value 32 or 64, got {other}"
                        ),
                    });
                }
                None => tpl_prec,
            };
            return Ok((Grib1Packing::Ieee { precision }, 0, 0));
        }
        if add_flag {
            return Err(EncodeError::UnsupportedPacking {
                msg: "GRIB1 template uses decode-only packing 'grid_simple_matrix'; pass an explicit packing override".to_string(),
            });
        }
        return Ok((Grib1Packing::Simple, eff_bpv, eff_dec));
    }
    if sh && !complex && !add_flag {
        return Ok((Grib1Packing::SpectralSimple, eff_bpv, eff_dec));
    }
    if sh && complex && !add_flag {
        if sec4.len() < 18 {
            return Err(EncodeError::InvalidTemplate {
                msg: "GRIB1 template spectral_complex Section 4 shorter than 18 bytes".to_string(),
            });
        }
        let p_scaled = signed2(&sec4[13..15]);
        let laplacian = (p_scaled as f64) / 1000.0;
        let sub_j = sec4[15];
        let sub_k = sec4[16];
        let sub_m = sec4[17];
        if sub_j != sub_k || sub_j != sub_m {
            return Err(EncodeError::InvalidTemplate {
                msg: format!(
                    "GRIB1 template spectral_complex has non-triangular sub-truncation ({sub_j},{sub_k},{sub_m})"
                ),
            });
        }
        return Ok((
            Grib1Packing::SpectralComplex {
                sub_trunc: Some(sub_k),
                laplacian: Some(laplacian),
            },
            eff_bpv,
            eff_dec,
        ));
    }
    if !sh && complex {
        if sec4.len() >= 25 && (sec4[13] & 0x08) != 0 {
            let ext = sec4[13];
            let boustrophedonic = (ext & 0x04) != 0;
            let spatial_diff_order = (ext & 0x01) + 2 * ((ext >> 1) & 0x01);
            let so_bpv = match bpv_override {
                Some(explicit) => explicit,
                None if values_are_constant(values) => 0,
                // Note: GRIB1 sec4[10] is widthOfFirstOrderValues, not bitsPerValue.
                None => tpl_bpv.clamp(16, 24),
            };
            return Ok((
                Grib1Packing::SecondOrder {
                    spatial_diff_order,
                    boustrophedonic,
                },
                so_bpv,
                eff_dec,
            ));
        }
        return Err(EncodeError::UnsupportedPacking {
            msg: "GRIB1 template uses decode-only packing 'grid_second_order'; pass an explicit packing override".to_string(),
        });
    }
    Err(EncodeError::UnsupportedPacking {
        msg: "GRIB1 template uses unsupported packing; pass an explicit packing override"
            .to_string(),
    })
}

fn patch_grib1_section1(
    s1: &mut [u8],
    overrides: &Grib1TemplateOverrides,
) -> Result<(), EncodeError> {
    if let Some(v) = overrides.table2_version {
        s1[3] = v;
    }
    if let Some(v) = overrides.centre {
        s1[4] = v;
    }
    if let Some(v) = overrides.generating_process_identifier {
        s1[5] = v;
    }
    if let Some(v) = overrides.indicator_of_parameter {
        s1[8] = v;
    }
    let orig_level_type = s1[9];
    if let Some(v) = overrides.indicator_of_type_of_level {
        s1[9] = v;
    }
    let eff_level_type = s1[9];
    if let Some(l2) = overrides.level2 {
        if !is_split_level_type(eff_level_type) {
            return Err(EncodeError::InvalidParameter {
                msg: format!("level2 specified for non-split GRIB1 level type {eff_level_type}"),
            });
        }
        if let Some(lvl) = overrides.level {
            let l1 = u8::try_from(lvl).map_err(|_| EncodeError::InvalidParameter {
                msg: format!("split level1 {lvl} exceeds u8::MAX"),
            })?;
            s1[10] = l1;
        }
        s1[11] = l2;
    } else if let Some(lvl) = overrides.level {
        if is_split_level_type(eff_level_type) {
            let l1 = u8::try_from(lvl).map_err(|_| EncodeError::InvalidParameter {
                msg: format!("split level1 {lvl} exceeds u8::MAX"),
            })?;
            s1[10] = l1;
            if !is_split_level_type(orig_level_type) {
                s1[11] = 0;
            }
        } else {
            s1[10..12].copy_from_slice(&lvl.to_be_bytes());
        }
    }

    if let Some(dd) = overrides.data_date {
        let year = dd / 10_000;
        let month = (dd / 100) % 100;
        let day = dd % 100;
        if year == 0 || year > 25500 {
            return Err(EncodeError::InvalidParameter {
                msg: format!("GRIB1 dataDate {dd} year {year} out of 1..=25500"),
            });
        }
        if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
            return Err(EncodeError::InvalidParameter {
                msg: format!("invalid GRIB1 dataDate {dd}"),
            });
        }
        s1[12] = ((year - 1) % 100 + 1) as u8;
        s1[13] = month as u8;
        s1[14] = day as u8;
        s1[24] = ((year - 1) / 100 + 1) as u8;
    }

    if let Some(dt) = overrides.data_time {
        let (hh, mm, ss) = if dt <= 2359 {
            (dt / 100, dt % 100, 0)
        } else if (10_000..=235_959).contains(&dt) {
            (dt / 10_000, (dt / 100) % 100, dt % 100)
        } else {
            return Err(EncodeError::InvalidParameter {
                msg: format!("invalid GRIB1 dataTime {dt} (expected HHMM or HHMMSS)"),
            });
        };
        if hh > 23 || mm > 59 || ss > 59 {
            return Err(EncodeError::InvalidParameter {
                msg: format!("invalid GRIB1 dataTime {dt}"),
            });
        }
        s1[15] = hh as u8;
        s1[16] = mm as u8;
    }

    if let Some(v) = overrides.unit_of_time_range {
        s1[17] = v;
    }
    if let Some(v) = overrides.p1 {
        s1[18] = v;
    }
    if let Some(v) = overrides.p2 {
        s1[19] = v;
    }
    if let Some(v) = overrides.time_range_indicator {
        s1[20] = v;
    }
    if let Some(v) = overrides.sub_centre {
        s1[25] = v;
    }
    Ok(())
}

/// Clone a GRIB Edition 1 template message, preserving Section 1 local bytes (`sec1[28..]`)
/// and Section 2 GDS bytes verbatim, applying optional PDS overrides and re-encoding Section 3/4.
pub fn encode_grib1_from_template<'a>(
    template: &[u8],
    values: impl Into<InputValues<'a>>,
    overrides: &Grib1TemplateOverrides,
    packing: Grib1TemplatePacking,
) -> Result<Vec<u8>, EncodeError> {
    let values = values.into();
    let tpl = parse_grib1_template(template)?;
    let sec2 = tpl.sec2.ok_or_else(|| EncodeError::InvalidTemplate {
        msg: "GRIB1 template missing Section 2 (GDS)".to_string(),
    })?;
    let grid = parse_grib1_grid_with_centre(sec2, Some(tpl.sec1[4] as u16));
    if grid.number_of_points == 0 && grid.grid_type == "unknown" {
        return Err(EncodeError::InvalidTemplate {
            msg: "GRIB1 template has unsupported or invalid Section 2 grid definition".to_string(),
        });
    }
    if values.len() != grid.number_of_points {
        return Err(EncodeError::GridSizeMismatch {
            expected: grid.number_of_points,
            actual: values.len(),
        });
    }

    let (eff_packing, eff_bpv, eff_dec) = match packing {
        Grib1TemplatePacking::Inherit {
            bits_per_value,
            decimal_scale_factor,
        } => resolve_grib1_template_packing(
            tpl.sec1,
            tpl.sec4,
            bits_per_value,
            decimal_scale_factor,
            values,
        )?,
        Grib1TemplatePacking::Explicit {
            packing,
            bits_per_value,
            decimal_scale_factor,
        } => (packing, bits_per_value, decimal_scale_factor),
    };

    let sh_jkm = match (grid.j_param, grid.k_param, grid.m_param) {
        (Some(j), Some(k), Some(m)) => Some((j, k, m)),
        _ => None,
    };

    let mut s1 = tpl.sec1.to_vec();
    patch_grib1_section1(&mut s1, overrides)?;
    assemble_grib1_message(
        &mut s1,
        Some(sec2),
        values,
        sh_jkm,
        eff_packing,
        eff_bpv,
        eff_dec,
    )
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
    use crate::bitstream::{u16_be, OutputSlice};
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
        bad.grid = GridSpec::Healpix {
            nside: 2,
            ordering_convention: 0,
            lon_first: 0.0,
            grid_point_position: 4,
            scanning_mode: 0x40,
            uv_relative_to_grid: false,
        };
        let hp_vals = vec![0.0_f64; bad.grid.expected_points().unwrap().0];
        assert!(encode_grib1_message(InputValues::F64(&hp_vals), &bad, 16, 0).is_err());
        assert!(
            encode_grib1_message(InputValues::F64(&[1.0]), &Grib1EncodeSpec::default(), 25, 0)
                .is_err()
        );
    }

    #[test]
    fn grib1_reduced_gg_with_pv_and_bitmap_roundtrip() {
        let pl = vec![4u16, 8, 8, 4];
        let total: usize = pl.iter().map(|&v| v as usize).sum();
        let mut vals: Vec<f64> = (0..total).map(|i| 250.0 + (i as f64) * 1.25).collect();
        vals[3] = f64::NAN;
        vals[15] = f64::NAN;

        let mut spec = Grib1EncodeSpec::default();
        spec.pv = vec![0.0, 1000.0, 0.5, 0.25];
        spec.grid = GridSpec::ReducedGg {
            n: 2,
            pl: pl.clone(),
            lat_first: None,
            lat_last: None,
            lon_first: 0.0,
            lon_last: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };

        let msg = encode_grib1_message(InputValues::F64(&vals), &spec, 16, 0).unwrap();
        let gf = GribFile::from_bytes(msg);
        assert_eq!(gf.submessages().len(), 1);
        let sub = &gf.submessages()[0];
        let s2 = sub.sections[2].unwrap().slice(gf.as_bytes());
        assert_eq!(s2.len(), 32 + 4 * 4 + 2 * 4);
        assert_eq!(s2[3], 4);
        assert_eq!(s2[4], 33);
        assert_eq!(s2[5], 4);
        assert_eq!(u16_be(&s2[6..8]), 0xffff);
        assert_eq!(u16_be(&s2[8..10]), 4);
        assert_eq!(s2[16], 0x00);
        assert_eq!(u16_be(&s2[23..25]), 0xffff);
        assert_eq!(u16_be(&s2[25..27]), 2);
        assert_eq!(read_grib1_pv(s2), spec.pv);

        let meta = extract_submessage_meta(gf.as_bytes(), sub, Registry::global(), false, true);
        assert_eq!(meta.grid.grid_type, "reduced_gg");
        assert_eq!(meta.grid.number_of_points, total);
        assert_eq!(meta.grid.pl.as_deref(), Some(&[4u32, 8, 8, 4][..]));
        assert!(meta.bitmap_present);
        assert_eq!(meta.number_of_missing, 2);

        let coords = build_grid_coordinates(&meta.grid).unwrap();
        match coords {
            crate::grid::GridCoordinates::Reduced1D {
                latitudes,
                longitudes,
            } => {
                assert_eq!(latitudes.len(), total);
                assert_eq!(longitudes.len(), total);
            }
            other => panic!("expected Reduced coordinates, got {other:?}"),
        }

        let mut out = vec![0.0_f64; total];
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
        for (i, (&orig, &dec)) in vals.iter().zip(out.iter()).enumerate() {
            if orig.is_nan() {
                assert_eq!(dec, -9999.0, "idx={i}");
            } else {
                assert!((orig - dec).abs() < 0.01, "idx={i}: {orig} vs {dec}");
            }
        }

        // Also verify nv == 0 still sets pv_loc = 33 (never 255)
        let mut spec_no_pv = spec;
        spec_no_pv.pv.clear();
        let msg_no_pv =
            encode_grib1_message(InputValues::F64(&vec![1.0_f64; total]), &spec_no_pv, 8, 0)
                .unwrap();
        let gf_no_pv = GribFile::from_bytes(msg_no_pv);
        let sub_no_pv = &gf_no_pv.submessages()[0];
        let s2_no_pv = sub_no_pv.sections[2].unwrap().slice(gf_no_pv.as_bytes());
        assert_eq!(s2_no_pv[3], 0);
        assert_eq!(s2_no_pv[4], 33);
        let meta_no_pv = extract_submessage_meta(
            gf_no_pv.as_bytes(),
            sub_no_pv,
            Registry::global(),
            false,
            true,
        );
        assert_eq!(meta_no_pv.grid.grid_type, "reduced_gg");
        assert_eq!(meta_no_pv.grid.number_of_points, total);
    }

    #[test]
    fn grib1_spherical_harmonics_simple_and_complex_roundtrip() {
        let j = 6u32;
        let n_vals = ((j + 1) * (j + 2)) as usize;
        let mut vals = Vec::with_capacity(n_vals);
        let mut idx = 0usize;
        for m in 0..=j {
            for n in m..=j {
                let amp = 10.0 / (((n + 1) * (n + 1)) as f64);
                let re = amp * ((idx as f64) * 0.37).sin();
                let im = if m == 0 {
                    0.0
                } else {
                    amp * ((idx as f64) * 0.53).cos()
                };
                vals.push(re);
                vals.push(im);
                idx += 1;
            }
        }

        let mut spec = Grib1EncodeSpec::default();
        spec.grid = GridSpec::SphericalHarmonics { j, k: j, m: j };

        // 1. Default encode_grib1_message uses spectral_simple
        let msg_simple = encode_grib1_message(InputValues::F64(&vals), &spec, 16, 0).unwrap();
        let gf_simple = GribFile::from_bytes(msg_simple);
        let sub_simple = &gf_simple.submessages()[0];
        let meta_simple = extract_submessage_meta(
            gf_simple.as_bytes(),
            sub_simple,
            Registry::global(),
            false,
            true,
        );
        assert_eq!(meta_simple.grid.grid_type, "sh");
        assert_eq!(meta_simple.packing_type, "spectral_simple");
        assert_eq!(meta_simple.bits_per_value, 16);
        let mut out_simple = vec![0.0_f64; n_vals];
        let mut os_simple = OutputSlice::F64(&mut out_simple);
        decode_submessage(
            gf_simple.as_bytes(),
            sub_simple,
            &meta_simple.grid,
            DecodeOptions::default(),
            &mut os_simple,
        )
        .unwrap();
        for (i, (&orig, &dec)) in vals.iter().zip(out_simple.iter()).enumerate() {
            assert!((orig - dec).abs() < 1e-3, "simple idx={i}: {orig} vs {dec}");
        }

        // 2. spectral_complex with explicit and auto sub_trunc/laplacian, plus sub_k == pen_j
        for packing in [
            Grib1Packing::SpectralComplex {
                sub_trunc: Some(2),
                laplacian: Some(0.5),
            },
            Grib1Packing::SpectralComplex {
                sub_trunc: None,
                laplacian: None,
            },
            Grib1Packing::SpectralComplex {
                sub_trunc: Some(j as u8),
                laplacian: Some(0.0),
            },
        ] {
            let msg_cx =
                encode_grib1_message_with_packing(InputValues::F64(&vals), &spec, packing, 16, 0)
                    .unwrap();
            let gf_cx = GribFile::from_bytes(msg_cx);
            let sub_cx = &gf_cx.submessages()[0];
            let meta_cx =
                extract_submessage_meta(gf_cx.as_bytes(), sub_cx, Registry::global(), false, true);
            assert_eq!(meta_cx.grid.grid_type, "sh");
            assert_eq!(meta_cx.packing_type, "spectral_complex");

            let mut out_cx = vec![0.0_f64; n_vals];
            let mut os_cx = OutputSlice::F64(&mut out_cx);
            decode_submessage(
                gf_cx.as_bytes(),
                sub_cx,
                &meta_cx.grid,
                DecodeOptions::default(),
                &mut os_cx,
            )
            .unwrap();
            for (i, (&orig, &dec)) in vals.iter().zip(out_cx.iter()).enumerate() {
                assert!(
                    (orig - dec).abs() < 1e-3,
                    "complex {packing:?} idx={i}: {orig} vs {dec}"
                );
            }
        }

        // 3. Reject NaN cleanly on spherical harmonics
        let mut vals_nan = vals;
        vals_nan[4] = f64::NAN;
        assert!(encode_grib1_message(InputValues::F64(&vals_nan), &spec, 16, 0).is_err());
        assert!(encode_grib1_message_with_packing(
            InputValues::F64(&vals_nan),
            &spec,
            Grib1Packing::SpectralComplex {
                sub_trunc: Some(2),
                laplacian: Some(0.5),
            },
            16,
            0
        )
        .is_err());
    }

    #[test]
    fn grib1_from_template_preserves_local_bytes_inherits_packing_and_upgrades_bpv0() {
        // Build a base GRIB1 message on a reduced_gg grid, then append ECMWF local bytes sec1[28..52]
        let pl = vec![4u16, 6, 6, 4];
        let n_pts: usize = pl.iter().map(|&v| v as usize).sum();
        let mut spec = Grib1EncodeSpec::default();
        spec.centre = 98;
        spec.indicator_of_parameter = 130;
        spec.indicator_of_type_of_level = 100;
        spec.level = 500;
        spec.pv = vec![1.0, 2.0];
        spec.grid = GridSpec::ReducedGg {
            n: 2,
            pl,
            lat_first: None,
            lat_last: None,
            lon_first: 0.0,
            lon_last: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };

        // Constant template (bpv == 0) with custom ECMWF local definition bytes in sec1[28..52]
        let const_vals = vec![273.15_f64; n_pts];
        let raw_tpl = encode_grib1_message(InputValues::F64(&const_vals), &spec, 0, 0).unwrap();
        let s1_len_orig = u24_be(&raw_tpl[8..11]);
        assert_eq!(s1_len_orig, 28);
        let local_ext: Vec<u8> = (0..24).map(|i| 0xa0 + i as u8).collect();
        let mut tpl_with_local = Vec::with_capacity(raw_tpl.len() + local_ext.len());
        tpl_with_local.extend_from_slice(&raw_tpl[..8 + 28]);
        tpl_with_local.extend_from_slice(&local_ext);
        tpl_with_local.extend_from_slice(&raw_tpl[8 + 28..]);
        write_u24_be(&mut tpl_with_local[8..11], 28 + local_ext.len());
        let new_tot = tpl_with_local.len();
        write_u24_be(&mut tpl_with_local[4..7], new_tot);

        // Clone with varying values & metadata overrides; bpv=0 must auto-upgrade to bpv=16
        let mut new_vals: Vec<f64> = (0..n_pts).map(|i| 260.0 + (i as f64) * 0.75).collect();
        new_vals[5] = f64::NAN;
        let overrides = Grib1TemplateOverrides {
            sub_centre: Some(12),
            indicator_of_parameter: Some(157),
            indicator_of_type_of_level: Some(100),
            level: Some(850),
            data_date: Some(20250315),
            data_time: Some(1830),
            p1: Some(6),
            ..Default::default()
        };
        let cloned = encode_grib1_from_template(
            &tpl_with_local,
            InputValues::F64(&new_vals),
            &overrides,
            Grib1TemplatePacking::default(),
        )
        .unwrap();

        let gf = GribFile::from_bytes(cloned);
        let sub = &gf.submessages()[0];
        let s1 = sub.sections[1].unwrap().slice(gf.as_bytes());
        assert_eq!(s1.len(), 52);
        assert_eq!(&s1[28..52], &local_ext[..]);
        assert_eq!(s1[25], 12);
        assert_eq!(s1[8], 157);
        assert_eq!(s1[18], 6);

        let meta = extract_submessage_meta(gf.as_bytes(), sub, Registry::global(), false, true);
        assert_eq!(meta.grid.grid_type, "reduced_gg");
        assert_eq!(meta.bits_per_value, 16);
        assert_eq!(meta.resolved.data_date, 20250315);
        assert_eq!(meta.resolved.data_time, 1830);
        assert_eq!(meta.resolved.level, 850.0);
        assert!(meta.bitmap_present);
        assert_eq!(meta.number_of_missing, 1);

        let mut decoded = vec![0.0_f64; n_pts];
        let mut os = OutputSlice::F64(&mut decoded);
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
        for (i, (&orig, &dec)) in new_vals.iter().zip(decoded.iter()).enumerate() {
            if orig.is_nan() {
                assert_eq!(dec, -9999.0, "idx={i}");
            } else {
                assert!((orig - dec).abs() < 0.01, "idx={i}: {orig} vs {dec}");
            }
        }

        // Inherit spectral_complex packing from SH template
        let mut sh_spec = Grib1EncodeSpec::default();
        sh_spec.grid = GridSpec::SphericalHarmonics { j: 5, k: 5, m: 5 };
        let n_sh = sh_spec.grid.expected_points().unwrap().0;
        let mut sh_vals = Vec::with_capacity(n_sh);
        for m in 0..=5u32 {
            for n in m..=5u32 {
                sh_vals.push(((n + m + 1) as f64) * 0.25);
                sh_vals.push(if m == 0 {
                    0.0
                } else {
                    -((n + 1) as f64) * 0.125
                });
            }
        }
        let sh_tpl = encode_grib1_message_with_packing(
            InputValues::F64(&sh_vals),
            &sh_spec,
            Grib1Packing::SpectralComplex {
                sub_trunc: Some(2),
                laplacian: Some(0.5),
            },
            16,
            0,
        )
        .unwrap();
        let sh_vals2: Vec<f64> = sh_vals.iter().map(|&v| v * 1.5).collect();
        let sh_cloned = encode_grib1_from_template(
            &sh_tpl,
            InputValues::F64(&sh_vals2),
            &Grib1TemplateOverrides::default(),
            Grib1TemplatePacking::default(),
        )
        .unwrap();
        let gf_sh = GribFile::from_bytes(sh_cloned);
        let sub_sh = &gf_sh.submessages()[0];
        let meta_sh =
            extract_submessage_meta(gf_sh.as_bytes(), sub_sh, Registry::global(), false, true);
        assert_eq!(meta_sh.packing_type, "spectral_complex");
        let s4_sh = sub_sh.sections[4].unwrap().slice(gf_sh.as_bytes());
        assert_eq!(s4_sh[15..18], [2, 2, 2]);
        let mut dec_sh = vec![0.0_f64; n_sh];
        let mut os_sh = OutputSlice::F64(&mut dec_sh);
        decode_submessage(
            gf_sh.as_bytes(),
            sub_sh,
            &meta_sh.grid,
            DecodeOptions::default(),
            &mut os_sh,
        )
        .unwrap();
        for (i, (&orig, &dec)) in sh_vals2.iter().zip(dec_sh.iter()).enumerate() {
            assert!(
                (orig - dec).abs() < 1e-3,
                "sh clone idx={i}: {orig} vs {dec}"
            );
        }

        // Decode-only packing in sec4 returns UnsupportedPacking for Inherit, succeeds for Explicit
        let mut second_order_tpl = raw_tpl.clone();
        let s4_off = 8 + 28 + sub.sections[2].unwrap().len;
        second_order_tpl[s4_off + 3] = 0x40; // complex grid_second_order
        let err = encode_grib1_from_template(
            &second_order_tpl,
            InputValues::F64(&const_vals),
            &Grib1TemplateOverrides::default(),
            Grib1TemplatePacking::default(),
        )
        .unwrap_err();
        assert!(matches!(err, EncodeError::UnsupportedPacking { .. }));
        let ok_explicit = encode_grib1_from_template(
            &second_order_tpl,
            InputValues::F64(&const_vals),
            &Grib1TemplateOverrides::default(),
            Grib1TemplatePacking::Explicit {
                packing: Grib1Packing::Simple,
                bits_per_value: 12,
                decimal_scale_factor: 0,
            },
        );
        assert!(ok_explicit.is_ok());
    }

    #[test]
    fn grib1_eccodes_250_live_crosscheck() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let run_py = |script: &str, stdin_bytes: &[u8]| -> Option<String> {
            let mut child = Command::new("python3")
                .arg("-B")
                .arg("-c")
                .arg(script)
                .env("PYTHONDONTWRITEBYTECODE", "1")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .ok()?;
            if let Some(mut stdin) = child.stdin.take() {
                stdin.write_all(stdin_bytes).ok()?;
            }
            let output = child.wait_with_output().ok()?;
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                if stderr.contains("No module named 'eccodes'")
                    || stderr.contains("ModuleNotFoundError")
                    || stderr.contains("Unable to load ecCodes")
                    || stderr.contains("Cannot find the ecCodes library")
                {
                    return None;
                }
                panic!("ecCodes cross-check failed:\nstderr: {stderr}");
            }
            Some(String::from_utf8(output.stdout).unwrap())
        };

        // 1. Cross-check reduced_gg (with & without pv, and with NaN bitmap)
        let pl = vec![4u16, 8, 8, 4];
        let total: usize = pl.iter().map(|&v| v as usize).sum();
        let mut rgg_vals: Vec<f64> = (0..total).map(|i| 240.0 + (i as f64) * 1.5).collect();
        rgg_vals[2] = f64::NAN;
        let mut rgg_spec = Grib1EncodeSpec::default();
        rgg_spec.pv = vec![0.0, 1000.0, 0.5, 0.25];
        rgg_spec.grid = GridSpec::ReducedGg {
            n: 2,
            pl,
            lat_first: None,
            lat_last: None,
            lon_first: 0.0,
            lon_last: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let rgg_msg = encode_grib1_message(InputValues::F64(&rgg_vals), &rgg_spec, 16, 0).unwrap();
        let py_rgg = r#"
import sys, math, eccodes as ec
gid = ec.codes_new_from_message(sys.stdin.buffer.read())
assert ec.codes_get(gid, 'edition') == 1
assert ec.codes_get(gid, 'gridType') == 'reduced_gg'
assert ec.codes_get(gid, 'N') == 2
assert list(ec.codes_get_array(gid, 'pl')) == [4, 8, 8, 4]
assert list(ec.codes_get_array(gid, 'pv')) == [0.0, 1000.0, 0.5, 0.25]
assert ec.codes_get(gid, 'bitmapPresent') == 1
vals = ec.codes_get_values(gid)
miss = ec.codes_get(gid, 'missingValue')
ec.codes_release(gid)
for v in vals:
    print('nan' if v == miss else repr(float(v)))
"#;
        if let Some(stdout) = run_py(py_rgg, &rgg_msg) {
            let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
            assert_eq!(lines.len(), total);
            for (i, (line, &orig)) in lines.iter().zip(rgg_vals.iter()).enumerate() {
                if orig.is_nan() {
                    assert_eq!(*line, "nan", "rgg idx={i}");
                } else {
                    let v: f64 = line.parse().unwrap();
                    assert!((v - orig).abs() < 0.01, "rgg idx={i}: {v} vs {orig}");
                }
            }
        }

        // 2. Cross-check sh spectral_simple & spectral_complex
        let j = 6u32;
        let n_sh = ((j + 1) * (j + 2)) as usize;
        let mut sh_vals = Vec::with_capacity(n_sh);
        let mut idx = 0usize;
        for m in 0..=j {
            for n in m..=j {
                let amp = 10.0 / (((n + 1) * (n + 1)) as f64);
                sh_vals.push(amp * ((idx as f64) * 0.37).sin());
                sh_vals.push(if m == 0 {
                    0.0
                } else {
                    amp * ((idx as f64) * 0.53).cos()
                });
                idx += 1;
            }
        }
        let mut sh_spec = Grib1EncodeSpec::default();
        sh_spec.grid = GridSpec::SphericalHarmonics { j, k: j, m: j };
        for (expected_pt, packing) in [
            ("spectral_simple", Grib1Packing::SpectralSimple),
            (
                "spectral_complex",
                Grib1Packing::SpectralComplex {
                    sub_trunc: Some(2),
                    laplacian: Some(0.5),
                },
            ),
        ] {
            let sh_msg = encode_grib1_message_with_packing(
                InputValues::F64(&sh_vals),
                &sh_spec,
                packing,
                16,
                0,
            )
            .unwrap();
            let py_sh = format!(
                r#"
import sys, eccodes as ec
gid = ec.codes_new_from_message(sys.stdin.buffer.read())
assert ec.codes_get(gid, 'edition') == 1
assert ec.codes_get(gid, 'gridType') == 'sh'
assert ec.codes_get(gid, 'packingType') == '{expected_pt}'
vals = ec.codes_get_values(gid)
ec.codes_release(gid)
for v in vals:
    print(repr(float(v)))
"#
            );
            if let Some(stdout) = run_py(&py_sh, &sh_msg) {
                let ec_vals: Vec<f64> = stdout
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(|l| l.trim().parse().unwrap())
                    .collect();
                assert_eq!(ec_vals.len(), n_sh);
                for (i, (&orig, &ev)) in sh_vals.iter().zip(ec_vals.iter()).enumerate() {
                    assert!(
                        (orig - ev).abs() < 1e-3,
                        "{expected_pt} ecCodes idx={i}: orig={orig} ec={ev}"
                    );
                }
            }
        }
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

    #[test]
    fn grib1_ieee_and_second_order_roundtrip_and_template_cloning() {
        let mut spec = Grib1EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 6,
            nj: 4,
            lat_first: 30.0,
            lat_last: 15.0,
            lon_first: 100.0,
            lon_last: 125.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let mut vals: Vec<f64> = (0..24)
            .map(|i| 270.0 + (i as f64) * 1.1234567890123)
            .collect();
        vals[6] = f64::NAN;
        vals[19] = f64::NAN;

        for prec in [1u8, 2] {
            let raw = encode_grib1_message_with_packing(
                InputValues::F64(&vals),
                &spec,
                Grib1Packing::Ieee { precision: prec },
                0,
                0,
            )
            .unwrap();
            let gf = GribFile::from_bytes(raw.clone());
            let sub = &gf.submessages()[0];
            let meta =
                extract_submessage_meta(gf.as_bytes(), sub, Registry::global(), false, true);
            assert_eq!(meta.packing_type, "grid_ieee");
            let mut dec = vec![0.0_f64; 24];
            decode_submessage(
                gf.as_bytes(),
                sub,
                &meta.grid,
                DecodeOptions {
                    missing_value: f64::NAN,
                    ..Default::default()
                },
                &mut OutputSlice::F64(&mut dec),
            )
            .unwrap();
            for (&orig, &got) in vals.iter().zip(dec.iter()) {
                if orig.is_nan() {
                    assert!(got.is_nan());
                } else if prec == 1 {
                    assert_eq!(got, (orig as f32) as f64);
                } else {
                    assert_eq!(got, orig);
                }
            }

            let cloned = encode_grib1_from_template(
                &raw,
                InputValues::F64(&vals),
                &Grib1TemplateOverrides::default(),
                Grib1TemplatePacking::default(),
            )
            .unwrap();
            assert_eq!(cloned, raw);
        }

        for spd in 0u8..=3 {
            for boustro in [false, true] {
                let raw = encode_grib1_message_with_packing(
                    InputValues::F64(&vals),
                    &spec,
                    Grib1Packing::SecondOrder {
                        spatial_diff_order: spd,
                        boustrophedonic: boustro,
                    },
                    16,
                    0,
                )
                .unwrap();
                let gf = GribFile::from_bytes(raw.clone());
                let sub = &gf.submessages()[0];
                let meta =
                    extract_submessage_meta(gf.as_bytes(), sub, Registry::global(), false, true);
                assert_eq!(
                    meta.packing_type,
                    if spd == 0 {
                        "grid_second_order_no_SPD"
                    } else {
                        "grid_second_order"
                    }
                );
                let mut dec = vec![0.0_f64; 24];
                decode_submessage(
                    gf.as_bytes(),
                    sub,
                    &meta.grid,
                    DecodeOptions {
                        missing_value: f64::NAN,
                        ..Default::default()
                    },
                    &mut OutputSlice::F64(&mut dec),
                )
                .unwrap();
                for (&orig, &got) in vals.iter().zip(dec.iter()) {
                    if orig.is_nan() {
                        assert!(got.is_nan());
                    } else {
                        assert!((orig - got).abs() < 1e-3);
                    }
                }
            }
        }
    }
}
