//! GRIB2 Section 3 grid projection parsers, coordinate generators, and builders.
//!
//! Pure-Rust support for WMO GRIB2 Grid Definition Templates (Issue #8):
//! - `3.140`: Lambert Azimuthal Equal Area (`lambert_azimuthal_equal_area`)
//! - `3.31`: Albers Equal Area Conic (`albers`)
//! - `3.90`: Space View Perspective / Geostationary (`space_view`)
//! - `3.12`: Transverse Mercator (`transverse_mercator`)
//! - `3.101`: Unstructured Grid / ICON (`unstructured_grid`)
//! - `3.2`, `3.3`, `3.41`, `3.42`, `3.43`: Stretched and/or Rotated Lat-Lon & Gaussian

use std::f64::consts::{FRAC_PI_2, PI};

use crate::bitstream::{f32_be, signed4, u16_be, u24_be, u32_be, u32_opt};
use crate::error::{DecodeError, EncodeError};
use crate::grid::{gaussian_latitudes, is_gaussian_global, reduced_gg_row_lon_spec};

const DEG2RAD: f64 = PI / 180.0;
const RAD2DEG: f64 = 180.0 / PI;
const EPS: f64 = 1.0e-10;

/// Earth figure parsed from GRIB2 `template.3.shape_of_the_earth.def` (`sec3[14..30]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EarthShape {
    Sphere {
        shape_code: u8,
        radius_m: f64,
    },
    Oblate {
        shape_code: u8,
        major_m: f64,
        minor_m: f64,
    },
}

impl Default for EarthShape {
    fn default() -> Self {
        Self::Sphere {
            shape_code: 0,
            radius_m: 6_367_470.0,
        }
    }
}

impl EarthShape {
    /// Return `(major_axis_m, minor_axis_m, is_oblate)`.
    #[inline]
    pub fn radii(&self) -> (f64, f64, bool) {
        match *self {
            Self::Sphere { radius_m, .. } => (radius_m, radius_m, false),
            Self::Oblate {
                major_m, minor_m, ..
            } => (major_m, minor_m, true),
        }
    }

    /// Return the WMO Code Table 3.2 shape code.
    #[inline]
    pub fn shape_code(&self) -> u8 {
        match *self {
            Self::Sphere { shape_code, .. } | Self::Oblate { shape_code, .. } => shape_code,
        }
    }

    /// Resolve fixed WMO Code Table 3.2 spherical/oblate parameters (`0`, `2`, `4`, `5`, `6`, `8`, `9`, `10`, `11`).
    #[inline]
    pub const fn from_fixed_code(shape_code: u8) -> Option<Self> {
        match shape_code {
            0 => Some(Self::Sphere {
                shape_code: 0,
                radius_m: 6_367_470.0,
            }),
            2 => Some(Self::Oblate {
                shape_code: 2,
                major_m: 6_378_160.0,
                minor_m: 6_356_775.0,
            }),
            4 | 5 | 10 => Some(Self::Oblate {
                shape_code,
                major_m: 6_378_137.0,
                minor_m: 6_356_752.314,
            }),
            6 => Some(Self::Sphere {
                shape_code: 6,
                radius_m: 6_371_229.0,
            }),
            8 => Some(Self::Sphere {
                shape_code: 8,
                radius_m: 6_371_200.0,
            }),
            9 => Some(Self::Oblate {
                shape_code: 9,
                major_m: 6_377_563.396,
                minor_m: 6_356_256.909,
            }),
            11 => Some(Self::Sphere {
                shape_code: 11,
                radius_m: 695_990_000.0,
            }),
            _ => None,
        }
    }

    /// Construct and validate an [`EarthShape`] from WMO `shapeOfTheEarth` code and optional dimensions.
    pub fn from_parts(
        shape_of_earth: u8,
        radius_m: Option<f64>,
        major_axis_m: Option<f64>,
        minor_axis_m: Option<f64>,
    ) -> Result<Self, EncodeError> {
        match shape_of_earth {
            0 => Ok(Self::Sphere {
                shape_code: 0,
                radius_m: radius_m.unwrap_or(6_367_470.0),
            }),
            1 => Ok(Self::Sphere {
                shape_code: 1,
                radius_m: radius_m.unwrap_or(6_367_470.0),
            }),
            3 | 7 => {
                let major_m = major_axis_m.ok_or_else(|| EncodeError::InvalidParameter {
                    msg: format!(
                        "shapeOfTheEarth={shape_of_earth} requires 'earthMajorAxisInMetres' (or 'majorAxisInMetres' / 'earthMajorAxisInKm')"
                    ),
                })?;
                let minor_m = minor_axis_m.ok_or_else(|| EncodeError::InvalidParameter {
                    msg: format!(
                        "shapeOfTheEarth={shape_of_earth} requires 'earthMinorAxisInMetres' (or 'minorAxisInMetres' / 'earthMinorAxisInKm')"
                    ),
                })?;
                if !major_m.is_finite() || major_m <= 0.0 || !minor_m.is_finite() || minor_m <= 0.0
                {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!(
                            "shapeOfTheEarth={shape_of_earth} requires positive finite major/minor axes, got major={major_m}, minor={minor_m}"
                        ),
                    });
                }
                Ok(Self::Oblate {
                    shape_code: shape_of_earth,
                    major_m,
                    minor_m,
                })
            }
            other => Self::from_fixed_code(other).ok_or_else(|| EncodeError::InvalidParameter {
                msg: format!("unsupported shapeOfTheEarth code {other}"),
            }),
        }
    }
}

/// GRIB2 resolution/component and scanning mode flags.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScanningMode {
    pub i_scans_negatively: bool,
    pub j_scans_positively: bool,
    pub j_points_are_consecutive: bool,
    pub alternative_row_scanning: bool,
    pub uv_relative_to_grid: bool,
}

impl ScanningMode {
    #[inline]
    pub fn from_bytes(res_flags: u8, scan: u8) -> Self {
        Self {
            i_scans_negatively: (scan & 0x80) != 0,
            j_scans_positively: (scan & 0x40) != 0,
            j_points_are_consecutive: (scan & 0x20) != 0,
            alternative_row_scanning: (scan & 0x10) != 0,
            uv_relative_to_grid: (res_flags & 0x08) != 0,
        }
    }

    #[inline]
    pub fn to_scan_byte(&self) -> u8 {
        (u8::from(self.i_scans_negatively) << 7)
            | (u8::from(self.j_scans_positively) << 6)
            | (u8::from(self.j_points_are_consecutive) << 5)
            | (u8::from(self.alternative_row_scanning) << 4)
    }

    #[inline]
    pub fn to_res_byte(&self, base_bits: u8) -> u8 {
        (base_bits & !0x08) | (u8::from(self.uv_relative_to_grid) << 3)
    }
}

#[inline]
pub(crate) fn normalise_lon_deg(mut lon: f64) -> f64 {
    while lon < 0.0 {
        lon += 360.0;
    }
    while lon >= 360.0 {
        lon -= 360.0;
    }
    if lon == -0.0 {
        0.0
    } else {
        lon
    }
}

#[inline]
fn wrap_lon_diff_rad(mut dlon: f64) -> f64 {
    while dlon > PI {
        dlon -= 2.0 * PI;
    }
    while dlon < -PI {
        dlon += 2.0 * PI;
    }
    dlon
}

#[inline]
fn encode_signed1_wmo(val: i64) -> Result<u8, EncodeError> {
    if !(-126..=127).contains(&val) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("value {val} out of WMO 1-byte sign-magnitude range (-126..=127)"),
        });
    }
    let mag = val.unsigned_abs() as u8;
    Ok(if val < 0 { 0x80 | mag } else { mag })
}

#[inline]
fn encode_signed4_wmo(val: i64) -> Result<[u8; 4], EncodeError> {
    let limit = i32::MAX as i64;
    if val.abs() > limit {
        return Err(EncodeError::InvalidParameter {
            msg: format!("value {val} overflows WMO 4-byte sign-magnitude integer"),
        });
    }
    let mag = val.unsigned_abs() as u32;
    let raw = if val < 0 { 0x8000_0000 | mag } else { mag };
    Ok(raw.to_be_bytes())
}

#[inline]
pub(crate) fn deg_micro_i64(deg: f64, name: &str) -> Result<i64, EncodeError> {
    if !deg.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!("non-finite {name}: {deg}"),
        });
    }
    Ok((deg * 1_000_000.0).round() as i64)
}

#[inline]
pub(crate) fn lon_micro_u32(deg: f64, name: &str) -> Result<u32, EncodeError> {
    if !deg.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!("non-finite {name}: {deg}"),
        });
    }
    let norm = deg.rem_euclid(360.0);
    let raw = (norm * 1_000_000.0).round() as u32;
    Ok(if raw >= 360_000_000 { 0 } else { raw })
}

#[inline]
fn scaled_u32(val: f64, scale: f64, name: &str) -> Result<u32, EncodeError> {
    if !val.is_finite() || val < 0.0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("{name} must be finite and non-negative, got {val}"),
        });
    }
    let s = (val * scale).round();
    if s > u32::MAX as f64 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("{name} ({val}) overflows u32"),
        });
    }
    Ok(s as u32)
}

#[inline]
fn scaled_signed4(val: f64, scale: f64, name: &str) -> Result<[u8; 4], EncodeError> {
    if !val.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!("non-finite {name}: {val}"),
        });
    }
    encode_signed4_wmo((val * scale).round() as i64)
}

#[inline]
fn encode_scaled_value(val: f64, name: &str) -> Result<(u8, u32), EncodeError> {
    if !val.is_finite() || val < 0.0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("{name} must be finite and non-negative, got {val}"),
        });
    }
    let mut best_sf = 0i64;
    for sf in 0..=6i64 {
        let scaled = val * 10.0_f64.powi(sf as i32);
        if scaled > u32::MAX as f64 {
            break;
        }
        best_sf = sf;
        if (scaled - scaled.round()).abs() <= 1e-6 * scaled.max(1.0) {
            break;
        }
    }
    let scaled_val = (val * 10.0_f64.powi(best_sf as i32)).round();
    if scaled_val > u32::MAX as f64 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("{name} ({val}) overflows GRIB2 u32 scaledValue"),
        });
    }
    Ok((encode_signed1_wmo(best_sf)?, scaled_val as u32))
}

#[inline]
pub(crate) fn decode_scaled_value(scale_factor: u8, scaled_value: u32) -> Option<f64> {
    if scaled_value == 0xffff_ffff {
        return None;
    }
    let mut val = scaled_value as f64;
    let mut sf = if scale_factor == 0xff {
        0i32
    } else if (scale_factor & 0x80) != 0 {
        -((scale_factor & 0x7f) as i32)
    } else {
        scale_factor as i32
    };
    while sf > 0 {
        val /= 10.0;
        sf -= 1;
    }
    while sf < 0 {
        val *= 10.0;
        sf += 1;
    }
    Some(val)
}

/// Parse GRIB2 `shapeOfTheEarth` block from a 16-byte slice (`sec3[14..30]`, or `sec3[72..88]` in `3.61`–`3.63`).
pub fn parse_earth_shape_slice(block: &[u8]) -> Result<EarthShape, DecodeError> {
    if block.len() < 16 {
        return Err(DecodeError::Truncated {
            offset: block.len(),
            msg: "GRIB2 earth shape block shorter than 16 bytes",
        });
    }
    let shape_code = block[0];
    let earth = if let Some(fixed) = EarthShape::from_fixed_code(shape_code) {
        fixed
    } else {
        match shape_code {
            1 => EarthShape::Sphere {
                shape_code,
                radius_m: decode_scaled_value(block[1], u32_be(&block[2..6]))
                    .unwrap_or(6_367_470.0),
            },
            3 => EarthShape::Oblate {
                shape_code,
                major_m: decode_scaled_value(block[6], u32_be(&block[7..11]))
                    .map(|v| v * 1000.0)
                    .unwrap_or(6_378_137.0),
                minor_m: decode_scaled_value(block[11], u32_be(&block[12..16]))
                    .map(|v| v * 1000.0)
                    .unwrap_or(6_356_752.314),
            },
            7 => EarthShape::Oblate {
                shape_code,
                major_m: decode_scaled_value(block[6], u32_be(&block[7..11]))
                    .unwrap_or(6_378_137.0),
                minor_m: decode_scaled_value(block[11], u32_be(&block[12..16]))
                    .unwrap_or(6_356_752.314),
            },
            _ => EarthShape::Sphere {
                shape_code,
                radius_m: 6_367_470.0,
            },
        }
    };
    Ok(earth)
}

/// Parse GRIB2 `shapeOfTheEarth` block (`sec3[14..30]`).
pub fn parse_earth_shape(sec3: &[u8]) -> Result<EarthShape, DecodeError> {
    if sec3.len() < 30 {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 Section 3 truncated before earth shape",
        });
    }
    parse_earth_shape_slice(&sec3[14..30])
}

/// Write GRIB2 `shapeOfTheEarth` block into a 16-byte slice.
pub fn write_earth_shape_slice(block: &mut [u8], earth: &EarthShape) -> Result<(), EncodeError> {
    if block.len() < 16 {
        return Err(EncodeError::InvalidParameter {
            msg: "earth shape slice smaller than 16 bytes".to_string(),
        });
    }
    block[1..16].fill(0xff);
    match *earth {
        EarthShape::Sphere {
            shape_code,
            radius_m,
        } => {
            block[0] = shape_code;
            if shape_code == 1 {
                let (sf, sv) = encode_scaled_value(radius_m, "earth radius")?;
                block[1] = sf;
                block[2..6].copy_from_slice(&sv.to_be_bytes());
            }
        }
        EarthShape::Oblate {
            shape_code,
            major_m,
            minor_m,
        } => {
            block[0] = shape_code;
            if shape_code == 3 || shape_code == 7 {
                let scale = if shape_code == 3 { 0.001 } else { 1.0 };
                let (sf_maj, sv_maj) = encode_scaled_value(major_m * scale, "earth major axis")?;
                let (sf_min, sv_min) = encode_scaled_value(minor_m * scale, "earth minor axis")?;
                block[6] = sf_maj;
                block[7..11].copy_from_slice(&sv_maj.to_be_bytes());
                block[11] = sf_min;
                block[12..16].copy_from_slice(&sv_min.to_be_bytes());
            }
        }
    }
    Ok(())
}

/// Write GRIB2 `shapeOfTheEarth` block into `sec3[14..30]`.
pub fn write_earth_shape(sec3: &mut [u8], earth: &EarthShape) -> Result<(), EncodeError> {
    if sec3.len() < 30 {
        return Err(EncodeError::InvalidParameter {
            msg: "Section 3 buffer smaller than 30 bytes".to_string(),
        });
    }
    write_earth_shape_slice(&mut sec3[14..30], earth)
}

#[inline]
pub(crate) fn metres_to_mm_u32(m: f64, name: &str) -> Result<u32, EncodeError> {
    if !m.is_finite() || m < 0.0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("{name} ({m}) must be finite and non-negative"),
        });
    }
    let mm = (m * 1000.0).round();
    if mm > u32::MAX as f64 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("{name} ({m} m) overflows u32 millimetres"),
        });
    }
    Ok(mm as u32)
}

fn validate_sec3_header(
    sec3: &[u8],
    min_len: usize,
    expected_gdt: u16,
    name: &str,
) -> Result<(), DecodeError> {
    if sec3.len() < min_len {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 Section 3 shorter than expected template length",
        });
    }
    if sec3[4] != 3 {
        return Err(DecodeError::InvalidData {
            msg: format!("{name}: expected section 3, got section {}", sec3[4]),
        });
    }
    let gdt = u16_be(&sec3[12..14]);
    if gdt != expected_gdt {
        return Err(DecodeError::InvalidData {
            msg: format!("{name}: expected GDT 3.{expected_gdt}, got 3.{gdt}"),
        });
    }
    Ok(())
}

fn init_sec3_header(
    len: usize,
    num_points: u32,
    gdt: u16,
    earth: &EarthShape,
) -> Result<Vec<u8>, EncodeError> {
    let mut sec3 = vec![0u8; len];
    sec3[0..4].copy_from_slice(&(len as u32).to_be_bytes());
    sec3[4] = 3;
    sec3[6..10].copy_from_slice(&num_points.to_be_bytes());
    sec3[12..14].copy_from_slice(&gdt.to_be_bytes());
    write_earth_shape(&mut sec3, earth)?;
    Ok(sec3)
}

fn checked_grid_points(nx: u32, ny: u32, name: &str) -> Result<usize, DecodeError> {
    (nx as usize)
        .checked_mul(ny as usize)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: format!("{name}: grid dimensions {nx}x{ny} overflow usize"),
        })
}

fn checked_grid_points_u32(nx: u32, ny: u32, name: &str) -> Result<u32, EncodeError> {
    nx.checked_mul(ny)
        .ok_or_else(|| EncodeError::InvalidParameter {
            msg: format!("{name}: grid dimensions {nx}x{ny} overflow u32"),
        })
}

#[inline]
fn emit_2d_grid<F>(
    nx: usize,
    ny: usize,
    j_consecutive: bool,
    mut point_fn: F,
) -> Result<(Vec<f64>, Vec<f64>), DecodeError>
where
    F: FnMut(usize, usize) -> Result<(f64, f64), DecodeError>,
{
    let total = nx * ny;
    let mut lats = Vec::with_capacity(total);
    let mut lons = Vec::with_capacity(total);
    if j_consecutive {
        for i in 0..nx {
            for j in 0..ny {
                let (lat, lon) = point_fn(i, j)?;
                lats.push(lat);
                lons.push(lon);
            }
        }
    } else {
        for j in 0..ny {
            for i in 0..nx {
                let (lat, lon) = point_fn(i, j)?;
                lats.push(lat);
                lons.push(lon);
            }
        }
    }
    Ok((lats, lons))
}

/// Authalic helper `q(phi)` (Snyder eq. 3-12).
#[inline]
fn authalic_q(e: f64, e2: f64, sin_phi: f64) -> f64 {
    if e < EPS {
        2.0 * sin_phi
    } else {
        let con = e * sin_phi;
        (1.0 - e2) * (sin_phi / (1.0 - con * con) - (0.5 / e) * ((1.0 - con) / (1.0 + con)).ln())
    }
}

/// Iterative inverse authalic latitude `q -> phi` (Snyder eq. 3-16) with hoisted constants.
#[inline]
fn inverse_authalic_phi_fast(
    e: f64,
    inv_one_m_e2: f64,
    half_inv_e: f64,
    q: f64,
    qp: f64,
) -> Result<f64, DecodeError> {
    if e < EPS {
        return Ok((0.5 * q).clamp(-1.0, 1.0).asin());
    }
    if q.abs() >= qp {
        return Ok(FRAC_PI_2.copysign(q));
    }
    let q_scaled = q * inv_one_m_e2;
    let mut phi = (q / qp).clamp(-1.0, 1.0).asin();
    for _ in 0..20 {
        let sp = phi.sin();
        let cp = phi.cos();
        if cp.abs() < 1e-15 {
            return Ok(FRAC_PI_2.copysign(q));
        }
        let con = e * sp;
        let one_m_con2 = 1.0 - con * con;
        let dphi = ((one_m_con2 * one_m_con2) / (2.0 * cp))
            * (q_scaled - sp / one_m_con2 + half_inv_e * ((1.0 - con) / (1.0 + con)).ln());
        phi += dphi;
        if dphi.abs() <= 1.0e-14 {
            return Ok(phi);
        }
    }
    Err(DecodeError::InvalidData {
        msg: "authalic inverse latitude failed to converge".to_string(),
    })
}

// ============================================================================
// 1. GDT 3.140: Lambert Azimuthal Equal Area (LAEA)
// ============================================================================

/// GRIB2 GDT 3.140 (`lambert_azimuthal_equal_area`) grid definition.
#[derive(Debug, Clone, PartialEq)]
pub struct LambertAzimuthalEqualAreaGrid {
    pub nx: u32,
    pub ny: u32,
    pub lat_first: f64,
    pub lon_first: f64,
    pub standard_parallel: f64,
    pub central_longitude: f64,
    pub dx_metres: f64,
    pub dy_metres: f64,
    pub earth: EarthShape,
    pub scanning: ScanningMode,
    pub res_flags: u8,
}

/// Parse GRIB2 Section 3 for GDT 3.140 (`lambert_azimuthal_equal_area`).
///
/// Accepts standard 64-byte WMO/ecCodes Section 3 (as well as padded >=64-byte buffers).
pub fn parse_laea(sec3: &[u8]) -> Result<LambertAzimuthalEqualAreaGrid, DecodeError> {
    validate_sec3_header(sec3, 64, 140, "lambert_azimuthal_equal_area")?;
    let earth = parse_earth_shape(sec3)?;
    let nx = u32_be(&sec3[30..34]);
    let ny = u32_be(&sec3[34..38]);
    let lat_first = signed4(&sec3[38..42]) as f64 * 1.0e-6;
    let lon_first = signed4(&sec3[42..46]) as f64 * 1.0e-6;
    let standard_parallel = signed4(&sec3[46..50]) as f64 * 1.0e-6;
    let central_longitude = signed4(&sec3[50..54]) as f64 * 1.0e-6;
    let res_flags = sec3[54];
    let dx_metres = u32_be(&sec3[55..59]) as f64 * 1.0e-3;
    let dy_metres = u32_be(&sec3[59..63]) as f64 * 1.0e-3;
    let scanning = ScanningMode::from_bytes(res_flags, sec3[63]);

    Ok(LambertAzimuthalEqualAreaGrid {
        nx,
        ny,
        lat_first,
        lon_first,
        standard_parallel,
        central_longitude,
        dx_metres,
        dy_metres,
        earth,
        scanning,
        res_flags,
    })
}

/// Build a 64-byte GRIB2 Section 3 for GDT 3.140 (`lambert_azimuthal_equal_area`).
pub fn build_laea_section3(spec: &LambertAzimuthalEqualAreaGrid) -> Result<Vec<u8>, EncodeError> {
    let n_pts = checked_grid_points_u32(spec.nx, spec.ny, "lambert_azimuthal_equal_area")?;
    let mut s3 = init_sec3_header(64, n_pts, 140, &spec.earth)?;
    s3[30..34].copy_from_slice(&spec.nx.to_be_bytes());
    s3[34..38].copy_from_slice(&spec.ny.to_be_bytes());
    s3[38..42].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(
        spec.lat_first,
        "lat_first",
    )?)?);
    s3[42..46].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(
        spec.lon_first,
        "lon_first",
    )?)?);
    s3[46..50].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(
        spec.standard_parallel,
        "standard_parallel",
    )?)?);
    s3[50..54].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(
        spec.central_longitude,
        "central_longitude",
    )?)?);
    s3[54] = spec.scanning.to_res_byte(if spec.res_flags == 0 {
        0x30
    } else {
        spec.res_flags
    });
    s3[55..59].copy_from_slice(&scaled_u32(spec.dx_metres, 1000.0, "dx_metres")?.to_be_bytes());
    s3[59..63].copy_from_slice(&scaled_u32(spec.dy_metres, 1000.0, "dy_metres")?.to_be_bytes());
    s3[63] = spec.scanning.to_scan_byte();
    Ok(s3)
}

impl LambertAzimuthalEqualAreaGrid {
    /// Compute `(latitudes, longitudes)` in degrees for every grid point.
    pub fn latlons(&self) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
        let nx = self.nx as usize;
        let ny = self.ny as usize;
        let _ = checked_grid_points(self.nx, self.ny, "lambert_azimuthal_equal_area")?;
        let (major, minor, is_oblate) = self.earth.radii();

        let lat0 = self.standard_parallel * DEG2RAD;
        let lon0 = self.central_longitude * DEG2RAD;
        let lat1 = self.lat_first * DEG2RAD;
        let lon1 = self.lon_first * DEG2RAD;
        let dx_s = if self.scanning.i_scans_negatively {
            -self.dx_metres
        } else {
            self.dx_metres
        };
        let dy_s = if self.scanning.j_scans_positively {
            self.dy_metres
        } else {
            -self.dy_metres
        };

        if !is_oblate {
            let r = major;
            let sin_lat0 = lat0.sin();
            let cos_lat0 = lat0.cos();
            let sin_lat1 = lat1.sin();
            let cos_lat1 = lat1.cos();
            let dlon1 = lon1 - lon0;
            let denom1 = 1.0 + sin_lat0 * sin_lat1 + cos_lat0 * cos_lat1 * dlon1.cos();
            if denom1 <= 0.0 {
                return Err(DecodeError::InvalidData {
                    msg: "LAEA first grid point is antipodal to projection center".to_string(),
                });
            }
            let k1 = (2.0 / denom1).sqrt();
            let x0 = r * k1 * cos_lat1 * dlon1.sin();
            let y0 = r * k1 * (cos_lat0 * sin_lat1 - sin_lat0 * cos_lat1 * dlon1.cos());
            let is_north_pole = (self.standard_parallel - 90.0).abs() < EPS;
            let is_south_pole = (self.standard_parallel + 90.0).abs() < EPS;

            let inv_2r = 1.0 / (2.0 * r);
            let std_lat = self.standard_parallel;
            let std_lon_norm = normalise_lon_deg(self.central_longitude);

            return emit_2d_grid(nx, ny, self.scanning.j_points_are_consecutive, |i, j| {
                let x = x0 + (i as f64) * dx_s;
                let y = y0 + (j as f64) * dy_s;
                let rho_sq = x * x + y * y;
                if rho_sq == 0.0 {
                    return Ok((std_lat, std_lon_norm));
                }
                let rho = rho_sq.sqrt();
                let s = (rho * inv_2r).min(1.0);
                let sin_c = 2.0 * s * (1.0 - s * s).sqrt();
                let cos_c = 1.0 - 2.0 * s * s;
                let phi = (cos_c * sin_lat0 + (y * sin_c * cos_lat0) / rho)
                    .clamp(-1.0, 1.0)
                    .asin();
                let lam = if is_north_pole {
                    lon0 + x.atan2(-y)
                } else if is_south_pole {
                    lon0 + x.atan2(y)
                } else {
                    lon0 + (x * sin_c).atan2(rho * cos_lat0 * cos_c - y * sin_lat0 * sin_c)
                };
                Ok((phi * RAD2DEG, normalise_lon_deg(lam * RAD2DEG)))
            });
        }

        // Oblate LAEA (Snyder / PROJ equations)
        let ratio = minor / major;
        let e2 = 1.0 - ratio * ratio;
        let e = e2.sqrt();
        let qp = authalic_q(e, e2, 1.0);
        let rq = major * (0.5 * qp).sqrt();
        let is_north_pole = (self.standard_parallel - 90.0).abs() < EPS;
        let is_south_pole = (self.standard_parallel + 90.0).abs() < EPS;

        let q0 = authalic_q(e, e2, lat0.sin());
        let beta0 = (q0 / qp).clamp(-1.0, 1.0).asin();
        let sin_b0 = beta0.sin();
        let cos_b0 = beta0.cos();
        let sin_p0 = lat0.sin();
        let m0 = lat0.cos() / (1.0 - e2 * sin_p0 * sin_p0).sqrt();
        let dd = if cos_b0.abs() > 1e-12 {
            (major * m0) / (rq * cos_b0)
        } else {
            1.0
        };

        let q1 = authalic_q(e, e2, lat1.sin());
        let beta1 = (q1 / qp).clamp(-1.0, 1.0).asin();
        let dl1 = lon1 - lon0;
        let (x0, y0) = if is_north_pole {
            let rho1 = major * (qp - q1).max(0.0).sqrt();
            (rho1 * dl1.sin(), -rho1 * dl1.cos())
        } else if is_south_pole {
            let rho1 = major * (qp + q1).max(0.0).sqrt();
            (rho1 * dl1.sin(), rho1 * dl1.cos())
        } else {
            let sin_b1 = beta1.sin();
            let cos_b1 = beta1.cos();
            let denom = 1.0 + sin_b0 * sin_b1 + cos_b0 * cos_b1 * dl1.cos();
            if denom <= 0.0 {
                return Err(DecodeError::InvalidData {
                    msg: "oblate LAEA first grid point is antipodal to projection center"
                        .to_string(),
                });
            }
            let bb = rq * (2.0 / denom).sqrt();
            (
                bb * dd * cos_b1 * dl1.sin(),
                (bb / dd) * (cos_b0 * sin_b1 - sin_b0 * cos_b1 * dl1.cos()),
            )
        };

        let inv_dd = 1.0 / dd;
        let inv_2rq = 0.5 / rq;
        let inv_major_sq = 1.0 / (major * major);
        let inv_one_m_e2 = 1.0 / (1.0 - e2);
        let half_inv_e = if e >= EPS { 0.5 / e } else { 0.0 };
        let std_lat = self.standard_parallel;
        let std_lon_norm = normalise_lon_deg(self.central_longitude);

        emit_2d_grid(nx, ny, self.scanning.j_points_are_consecutive, |i, j| {
            let x = x0 + (i as f64) * dx_s;
            let y = y0 + (j as f64) * dy_s;
            let (q, lam) = if is_north_pole || is_south_pole {
                let rho_sq = x * x + y * y;
                if rho_sq == 0.0 {
                    return Ok((std_lat, std_lon_norm));
                }
                let ratio_sq = rho_sq * inv_major_sq;
                if is_north_pole {
                    (qp - ratio_sq, lon0 + x.atan2(-y))
                } else {
                    (-(qp - ratio_sq), lon0 + x.atan2(y))
                }
            } else {
                let x_dd = x * inv_dd;
                let y_dd = y * dd;
                let rho_sq = x_dd * x_dd + y_dd * y_dd;
                if rho_sq == 0.0 {
                    return Ok((std_lat, std_lon_norm));
                }
                let rho = rho_sq.sqrt();
                let s = (rho * inv_2rq).min(1.0);
                let sin_ce = 2.0 * s * (1.0 - s * s).sqrt();
                let cos_ce = 1.0 - 2.0 * s * s;
                let sin_beta = (cos_ce * sin_b0 + (y_dd * sin_ce * cos_b0) / rho).clamp(-1.0, 1.0);
                let lam =
                    lon0 + (x_dd * sin_ce).atan2(rho * cos_b0 * cos_ce - y_dd * sin_b0 * sin_ce);
                (qp * sin_beta, lam)
            };
            let phi = inverse_authalic_phi_fast(e, inv_one_m_e2, half_inv_e, q, qp)?;
            Ok((phi * RAD2DEG, normalise_lon_deg(lam * RAD2DEG)))
        })
    }
}

// ============================================================================
// 2. GDT 3.31: Albers Equal Area Conic
// ============================================================================

/// GRIB2 GDT 3.31 (`albers`) grid definition.
#[derive(Debug, Clone, PartialEq)]
pub struct AlbersGrid {
    pub nx: u32,
    pub ny: u32,
    pub lat_first: f64,
    pub lon_first: f64,
    pub lad: f64,
    pub lov: f64,
    pub dx_metres: f64,
    pub dy_metres: f64,
    pub projection_centre_flag: u8,
    pub latin1: f64,
    pub latin2: f64,
    pub lat_south_pole: f64,
    pub lon_south_pole: f64,
    pub earth: EarthShape,
    pub scanning: ScanningMode,
    pub res_flags: u8,
}

/// Parse GRIB2 Section 3 for GDT 3.31 (`albers`).
pub fn parse_albers(sec3: &[u8]) -> Result<AlbersGrid, DecodeError> {
    validate_sec3_header(sec3, 81, 31, "albers")?;
    let earth = parse_earth_shape(sec3)?;
    let nx = u32_be(&sec3[30..34]);
    let ny = u32_be(&sec3[34..38]);
    let lat_first = signed4(&sec3[38..42]) as f64 * 1.0e-6;
    let lon_first = u32_be(&sec3[42..46]) as f64 * 1.0e-6;
    let res_flags = sec3[46];
    let lad = signed4(&sec3[47..51]) as f64 * 1.0e-6;
    let lov = u32_be(&sec3[51..55]) as f64 * 1.0e-6;
    let dx_metres = u32_be(&sec3[55..59]) as f64 * 1.0e-3;
    let dy_metres = u32_be(&sec3[59..63]) as f64 * 1.0e-3;
    let projection_centre_flag = sec3[63];
    let scanning = ScanningMode::from_bytes(res_flags, sec3[64]);
    let latin1 = signed4(&sec3[65..69]) as f64 * 1.0e-6;
    let latin2 = signed4(&sec3[69..73]) as f64 * 1.0e-6;
    let lat_south_pole = signed4(&sec3[73..77]) as f64 * 1.0e-6;
    let lon_south_pole = u32_be(&sec3[77..81]) as f64 * 1.0e-6;

    Ok(AlbersGrid {
        nx,
        ny,
        lat_first,
        lon_first,
        lad,
        lov,
        dx_metres,
        dy_metres,
        projection_centre_flag,
        latin1,
        latin2,
        lat_south_pole,
        lon_south_pole,
        earth,
        scanning,
        res_flags,
    })
}

/// Build an 81-byte GRIB2 Section 3 for GDT 3.31 (`albers`).
pub fn build_albers_section3(spec: &AlbersGrid) -> Result<Vec<u8>, EncodeError> {
    let n_pts = checked_grid_points_u32(spec.nx, spec.ny, "albers")?;
    let mut s3 = init_sec3_header(81, n_pts, 31, &spec.earth)?;
    s3[30..34].copy_from_slice(&spec.nx.to_be_bytes());
    s3[34..38].copy_from_slice(&spec.ny.to_be_bytes());
    s3[38..42].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(
        spec.lat_first,
        "lat_first",
    )?)?);
    s3[42..46].copy_from_slice(&lon_micro_u32(spec.lon_first, "lon_first")?.to_be_bytes());
    s3[46] = spec.scanning.to_res_byte(if spec.res_flags == 0 {
        0x30
    } else {
        spec.res_flags
    });
    s3[47..51].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(spec.lad, "lad")?)?);
    s3[51..55].copy_from_slice(&lon_micro_u32(spec.lov, "lov")?.to_be_bytes());
    s3[55..59].copy_from_slice(&scaled_u32(spec.dx_metres, 1000.0, "dx_metres")?.to_be_bytes());
    s3[59..63].copy_from_slice(&scaled_u32(spec.dy_metres, 1000.0, "dy_metres")?.to_be_bytes());
    s3[63] = spec.projection_centre_flag;
    s3[64] = spec.scanning.to_scan_byte();
    s3[65..69].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(spec.latin1, "latin1")?)?);
    s3[69..73].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(spec.latin2, "latin2")?)?);
    s3[73..77].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(
        spec.lat_south_pole,
        "lat_south_pole",
    )?)?);
    s3[77..81]
        .copy_from_slice(&lon_micro_u32(spec.lon_south_pole, "lon_south_pole")?.to_be_bytes());
    Ok(s3)
}

impl AlbersGrid {
    /// Compute `(latitudes, longitudes)` in degrees for every grid point.
    pub fn latlons(&self) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
        let nx = self.nx as usize;
        let ny = self.ny as usize;
        let _ = checked_grid_points(self.nx, self.ny, "albers")?;
        if (self.latin1 + self.latin2).abs() < EPS {
            return Err(DecodeError::InvalidData {
                msg: "albers standard parallels cannot be equal and opposite across the equator"
                    .to_string(),
            });
        }

        let (major, minor, is_oblate) = self.earth.radii();
        let e2 = if is_oblate {
            let r = minor / major;
            1.0 - r * r
        } else {
            0.0
        };
        let e = e2.sqrt();
        let qp = authalic_q(e, e2, 1.0);

        let phi1 = self.latin1 * DEG2RAD;
        let phi2 = self.latin2 * DEG2RAD;
        let lat0 = self.lad * DEG2RAD;
        let lon0 = self.lov * DEG2RAD;
        let lat1 = self.lat_first * DEG2RAD;
        let lon1 = self.lon_first * DEG2RAD;

        let sin_p1 = phi1.sin();
        let sin_p2 = phi2.sin();
        let m_fn = |sp: f64, cp: f64| -> f64 {
            if e < EPS {
                cp
            } else {
                let con = e * sp;
                cp / (1.0 - con * con).sqrt()
            }
        };
        let m1 = m_fn(sin_p1, phi1.cos());
        let m2 = m_fn(sin_p2, phi2.cos());
        let q0 = authalic_q(e, e2, lat0.sin());
        let q1 = authalic_q(e, e2, sin_p1);
        let q2 = authalic_q(e, e2, sin_p2);

        let n = if (phi1 - phi2).abs() > EPS {
            (m1 * m1 - m2 * m2) / (q2 - q1)
        } else {
            sin_p1
        };
        if n.abs() < 1e-12 {
            return Err(DecodeError::InvalidData {
                msg: "albers cone constant n cannot be zero".to_string(),
            });
        }
        let c = m1 * m1 + n * q1;
        let rho0 = major * (c - n * q0).max(0.0).sqrt() / n;

        let q_first = authalic_q(e, e2, lat1.sin());
        let rho_first = major * (c - n * q_first).max(0.0).sqrt() / n;
        let theta_first = n * wrap_lon_diff_rad(lon1 - lon0);
        let x0 = rho_first * theta_first.sin();
        let y0 = rho0 - rho_first * theta_first.cos();

        let dx_s = if self.scanning.i_scans_negatively {
            -self.dx_metres
        } else {
            self.dx_metres
        };
        let dy_s = if self.scanning.j_scans_positively {
            self.dy_metres
        } else {
            -self.dy_metres
        };

        let c_over_n = c / n;
        let n_over_major_sq = n / (major * major);
        let inv_n = 1.0 / n;
        let inv_one_m_e2 = 1.0 / (1.0 - e2);
        let half_inv_e = if e >= EPS { 0.5 / e } else { 0.0 };

        emit_2d_grid(nx, ny, self.scanning.j_points_are_consecutive, |i, j| {
            let x = x0 + (i as f64) * dx_s;
            let y = y0 + (j as f64) * dy_s;
            let (px, py) = if n < 0.0 {
                (-x, -(rho0 - y))
            } else {
                (x, rho0 - y)
            };
            let rho_sq = px * px + py * py;
            let theta = if rho_sq == 0.0 { 0.0 } else { px.atan2(py) };
            let q = c_over_n - rho_sq * n_over_major_sq;
            let phi = inverse_authalic_phi_fast(e, inv_one_m_e2, half_inv_e, q, qp)?;
            let lam = lon0 + theta * inv_n;
            Ok((phi * RAD2DEG, normalise_lon_deg(lam * RAD2DEG)))
        })
    }
}

// ============================================================================
// 3. GDT 3.90: Space View Perspective (Geostationary)
// ============================================================================

/// GRIB2 GDT 3.90 (`space_view`) grid definition.
#[derive(Debug, Clone, PartialEq)]
pub struct SpaceViewGrid {
    pub nx: u32,
    pub ny: u32,
    pub lap: f64,
    pub lop: f64,
    pub dx: u32,
    pub dy: u32,
    pub xp: f64,
    pub yp: f64,
    pub orientation: f64,
    pub nr: f64,
    pub xo: u32,
    pub yo: u32,
    pub earth: EarthShape,
    pub scanning: ScanningMode,
    pub res_flags: u8,
}

/// Parse GRIB2 Section 3 for GDT 3.90 (`space_view`).
///
/// Supports full 80-byte WMO Section 3 as well as >=72-byte truncated variants (`xo = yo = 0`).
pub fn parse_space_view(sec3: &[u8]) -> Result<SpaceViewGrid, DecodeError> {
    validate_sec3_header(sec3, 72, 90, "space_view")?;
    let earth = parse_earth_shape(sec3)?;
    let nx = u32_be(&sec3[30..34]);
    let ny = u32_be(&sec3[34..38]);
    let lap = signed4(&sec3[38..42]) as f64 * 1.0e-6;
    let lop = signed4(&sec3[42..46]) as f64 * 1.0e-6;
    let res_flags = sec3[46];
    let dx = u32_be(&sec3[47..51]);
    let dy = u32_be(&sec3[51..55]);
    let xp = u32_be(&sec3[55..59]) as f64 * 1.0e-3;
    let yp = u32_be(&sec3[59..63]) as f64 * 1.0e-3;
    let scanning = ScanningMode::from_bytes(res_flags, sec3[63]);
    let orientation = signed4(&sec3[64..68]) as f64 * 1.0e-6;
    let nr = match u32_opt(&sec3[68..72]) {
        Some(v) => v as f64 * 1.0e-6,
        None => f64::INFINITY,
    };
    let xo = if sec3.len() >= 76 {
        u32_be(&sec3[72..76])
    } else {
        0
    };
    let yo = if sec3.len() >= 80 {
        u32_be(&sec3[76..80])
    } else {
        0
    };

    Ok(SpaceViewGrid {
        nx,
        ny,
        lap,
        lop,
        dx,
        dy,
        xp,
        yp,
        orientation,
        nr,
        xo,
        yo,
        earth,
        scanning,
        res_flags,
    })
}

/// Build an 80-byte GRIB2 Section 3 for GDT 3.90 (`space_view`).
pub fn build_space_view_section3(spec: &SpaceViewGrid) -> Result<Vec<u8>, EncodeError> {
    let n_pts = checked_grid_points_u32(spec.nx, spec.ny, "space_view")?;
    let mut s3 = init_sec3_header(80, n_pts, 90, &spec.earth)?;
    s3[30..34].copy_from_slice(&spec.nx.to_be_bytes());
    s3[34..38].copy_from_slice(&spec.ny.to_be_bytes());
    s3[38..42].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(spec.lap, "lap")?)?);
    s3[42..46].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(spec.lop, "lop")?)?);
    s3[46] = spec.scanning.to_res_byte(if spec.res_flags == 0 {
        0x30
    } else {
        spec.res_flags
    });
    s3[47..51].copy_from_slice(&spec.dx.to_be_bytes());
    s3[51..55].copy_from_slice(&spec.dy.to_be_bytes());
    s3[55..59].copy_from_slice(&scaled_u32(spec.xp, 1000.0, "xp")?.to_be_bytes());
    s3[59..63].copy_from_slice(&scaled_u32(spec.yp, 1000.0, "yp")?.to_be_bytes());
    s3[63] = spec.scanning.to_scan_byte();
    s3[64..68].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(
        spec.orientation,
        "orientation",
    )?)?);
    let nr_raw = if spec.nr.is_infinite() {
        0xffff_ffffu32
    } else {
        scaled_u32(spec.nr, 1_000_000.0, "nr")?
    };
    s3[68..72].copy_from_slice(&nr_raw.to_be_bytes());
    s3[72..76].copy_from_slice(&spec.xo.to_be_bytes());
    s3[76..80].copy_from_slice(&spec.yo.to_be_bytes());
    Ok(s3)
}

impl SpaceViewGrid {
    #[inline]
    fn axis_x(&self, i: usize, nx: usize, xo_f: f64, rx: f64) -> f64 {
        if self.scanning.i_scans_negatively {
            (self.xp - xo_f - ((nx - 1 - i) as f64)) * rx
        } else {
            ((i as f64) + xo_f - self.xp) * rx
        }
    }

    #[inline]
    fn axis_y(&self, j: usize, ny: usize, yo_f: f64, ry: f64) -> f64 {
        if self.scanning.j_scans_positively {
            (((ny - 1 - j) as f64) + yo_f - self.yp) * ry
        } else {
            (self.yp - ((j as f64) + yo_f)) * ry
        }
    }

    /// Compute `(latitudes, longitudes)` in degrees for every grid point.
    ///
    /// Pixels falling outside the Earth disk yield `(f64::NAN, f64::NAN)`.
    pub fn latlons(&self) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
        let nx = self.nx as usize;
        let ny = self.ny as usize;
        let _ = checked_grid_points(self.nx, self.ny, "space_view")?;
        if self.dx == 0 || self.dy == 0 {
            return Err(DecodeError::InvalidData {
                msg: "space_view dx and dy must be greater than zero".to_string(),
            });
        }
        if !self.nr.is_finite() && !self.nr.is_infinite() {
            return Err(DecodeError::InvalidData {
                msg: "space_view nr must be > 1.0 or infinity".to_string(),
            });
        }
        if self.nr.is_finite() && self.nr <= 1.0 {
            return Err(DecodeError::InvalidData {
                msg: format!("space_view nr={} must be > 1.0", self.nr),
            });
        }

        let (major, minor, _) = self.earth.radii();
        let aspect = minor / major;
        let a2_b2 = (major / minor) * (major / minor);
        let lop = self.lop * DEG2RAD;
        let lap = self.lap * DEG2RAD;
        let sin_lap = lap.sin();
        let cos_lap = lap.cos();
        let gamma = self.orientation * DEG2RAD;
        let cos_g = gamma.cos();
        let sin_g = gamma.sin();

        let dx_f = self.dx as f64;
        let dy_f = self.dy as f64;
        let xo_f = self.xo as f64;
        let yo_f = self.yo as f64;
        let is_ortho = self.nr.is_infinite();
        let (rx, ry) = if is_ortho {
            (2.0 / dx_f, 2.0 * aspect / dy_f)
        } else {
            let half_angle = (1.0 / self.nr).asin();
            (2.0 * half_angle / dx_f, 2.0 * half_angle * aspect / dy_f)
        };

        let nr = self.nr;
        let nr_sq_minus_1 = nr * nr - 1.0;
        let lap_zero = self.lap == 0.0;

        if self.orientation == 0.0 && !is_ortho {
            let mut cos_x_arr = Vec::with_capacity(nx);
            let mut sin_x_arr = Vec::with_capacity(nx);
            for i in 0..nx {
                let x = self.axis_x(i, nx, xo_f, rx);
                let (sx, cx) = x.sin_cos();
                sin_x_arr.push(sx);
                cos_x_arr.push(cx);
            }

            let mut cos_y_arr = Vec::with_capacity(ny);
            let mut sin_y_arr = Vec::with_capacity(ny);
            let mut a_q_arr = Vec::with_capacity(ny);
            for j in 0..ny {
                let y = self.axis_y(j, ny, yo_f, ry);
                let (sy, cy) = y.sin_cos();
                sin_y_arr.push(sy);
                cos_y_arr.push(cy);
                a_q_arr.push(cy * cy + a2_b2 * sy * sy);
            }

            // ecCodes SpaceView iterates row-major `[j * nx + i]` regardless of
            // `jPointsAreConsecutive`, aligning with raw section-7 value order.
            return emit_2d_grid(nx, ny, false, |i, j| {
                let cos_x = cos_x_arr[i];
                let sin_x = sin_x_arr[i];
                let cos_y = cos_y_arr[j];
                let sin_y = sin_y_arr[j];
                let a_q = a_q_arr[j];
                let cos_xy = cos_x * cos_y;
                let b_term = nr * cos_xy;
                let d2 = b_term * b_term - a_q * nr_sq_minus_1;
                if d2 < 0.0 {
                    return Ok((f64::NAN, f64::NAN));
                }
                let sn = (b_term - d2.sqrt()) / a_q;
                let s1 = nr - sn * cos_xy;
                let s2 = sn * sin_x * cos_y;
                let s3 = sn * sin_y;

                let (p1, p2, p3) = if lap_zero {
                    (s1, s2, s3)
                } else {
                    (s1 * cos_lap - s3 * sin_lap, s2, s1 * sin_lap + s3 * cos_lap)
                };

                let lat = (a2_b2 * p3).atan2((p1 * p1 + p2 * p2).sqrt()) * RAD2DEG;
                let lon = normalise_lon_deg((lop + p2.atan2(p1)) * RAD2DEG);
                Ok((lat, lon))
            });
        }

        emit_2d_grid(nx, ny, false, |i, j| {
            let x_raw = self.axis_x(i, nx, xo_f, rx);
            let y_raw = self.axis_y(j, ny, yo_f, ry);
            let (x, y) = if self.orientation == 0.0 {
                (x_raw, y_raw)
            } else {
                (
                    x_raw * cos_g + y_raw * sin_g,
                    -x_raw * sin_g + y_raw * cos_g,
                )
            };

            let (s1, s2, s3) = if is_ortho {
                let r2 = x * x + a2_b2 * y * y;
                if r2 > 1.0 + 1.0e-12 {
                    return Ok((f64::NAN, f64::NAN));
                }
                ((1.0 - r2).max(0.0).sqrt(), x, y)
            } else {
                let (sin_x, cos_x) = x.sin_cos();
                let (sin_y, cos_y) = y.sin_cos();
                let a_q = cos_y * cos_y + a2_b2 * sin_y * sin_y;
                let cos_xy = cos_x * cos_y;
                let b_term = nr * cos_xy;
                let d2 = b_term * b_term - a_q * nr_sq_minus_1;
                if d2 < 0.0 {
                    return Ok((f64::NAN, f64::NAN));
                }
                let sn = (b_term - d2.sqrt()) / a_q;
                (nr - sn * cos_xy, sn * sin_x * cos_y, sn * sin_y)
            };

            let (p1, p2, p3) = if lap_zero {
                (s1, s2, s3)
            } else {
                (s1 * cos_lap - s3 * sin_lap, s2, s1 * sin_lap + s3 * cos_lap)
            };

            let lat = (a2_b2 * p3).atan2((p1 * p1 + p2 * p2).sqrt()) * RAD2DEG;
            let lon = normalise_lon_deg((lop + p2.atan2(p1)) * RAD2DEG);
            Ok((lat, lon))
        })
    }
}

// ============================================================================
// 4. GDT 3.12: Transverse Mercator
// ============================================================================

/// GRIB2 GDT 3.12 (`transverse_mercator`) grid definition.
#[derive(Debug, Clone, PartialEq)]
pub struct TransverseMercatorGrid {
    pub ni: u32,
    pub nj: u32,
    pub lat0: f64,
    pub lon0: f64,
    pub scale_factor: f64,
    pub false_easting: f64,
    pub false_northing: f64,
    pub di_metres: f64,
    pub dj_metres: f64,
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub earth: EarthShape,
    pub scanning: ScanningMode,
    pub res_flags: u8,
}

/// Parse GRIB2 Section 3 for GDT 3.12 (`transverse_mercator`).
pub fn parse_transverse_mercator(sec3: &[u8]) -> Result<TransverseMercatorGrid, DecodeError> {
    validate_sec3_header(sec3, 84, 12, "transverse_mercator")?;
    let earth = parse_earth_shape(sec3)?;
    let ni = u32_be(&sec3[30..34]);
    let nj = u32_be(&sec3[34..38]);
    let lat0 = signed4(&sec3[38..42]) as f64 * 1.0e-6;
    let lon0 = signed4(&sec3[42..46]) as f64 * 1.0e-6;
    let res_flags = sec3[46];
    let scale_factor = f32_be(&sec3[47..51]) as f64;
    let false_easting = signed4(&sec3[51..55]) as f64 * 1.0e-2;
    let false_northing = signed4(&sec3[55..59]) as f64 * 1.0e-2;
    let scanning = ScanningMode::from_bytes(res_flags, sec3[59]);
    let i_given = (res_flags & 0x20) != 0;
    let j_given = (res_flags & 0x10) != 0;
    let di_metres = if i_given {
        u32_opt(&sec3[60..64]).map_or(0.0, |v| v as f64 * 1.0e-2)
    } else {
        0.0
    };
    let dj_metres = if j_given {
        u32_opt(&sec3[64..68]).map_or(0.0, |v| v as f64 * 1.0e-2)
    } else {
        0.0
    };
    let x1 = signed4(&sec3[68..72]) as f64 * 1.0e-2;
    let y1 = signed4(&sec3[72..76]) as f64 * 1.0e-2;
    let x2 = signed4(&sec3[76..80]) as f64 * 1.0e-2;
    let y2 = signed4(&sec3[80..84]) as f64 * 1.0e-2;

    Ok(TransverseMercatorGrid {
        ni,
        nj,
        lat0,
        lon0,
        scale_factor,
        false_easting,
        false_northing,
        di_metres,
        dj_metres,
        x1,
        y1,
        x2,
        y2,
        earth,
        scanning,
        res_flags,
    })
}

/// Build an 84-byte GRIB2 Section 3 for GDT 3.12 (`transverse_mercator`).
pub fn build_transverse_mercator_section3(
    spec: &TransverseMercatorGrid,
) -> Result<Vec<u8>, EncodeError> {
    let n_pts = checked_grid_points_u32(spec.ni, spec.nj, "transverse_mercator")?;
    if !spec.scale_factor.is_finite() || spec.scale_factor <= 0.0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "transverse_mercator scale_factor must be finite and > 0, got {}",
                spec.scale_factor
            ),
        });
    }
    let mut s3 = init_sec3_header(84, n_pts, 12, &spec.earth)?;
    s3[30..34].copy_from_slice(&spec.ni.to_be_bytes());
    s3[34..38].copy_from_slice(&spec.nj.to_be_bytes());
    s3[38..42].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(spec.lat0, "lat0")?)?);
    s3[42..46].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(spec.lon0, "lon0")?)?);
    s3[46] = spec.scanning.to_res_byte(if spec.res_flags == 0 {
        0x30
    } else {
        spec.res_flags
    });
    s3[47..51].copy_from_slice(&(spec.scale_factor as f32).to_be_bytes());
    s3[51..55].copy_from_slice(&scaled_signed4(spec.false_easting, 100.0, "false_easting")?);
    s3[55..59].copy_from_slice(&scaled_signed4(
        spec.false_northing,
        100.0,
        "false_northing",
    )?);
    s3[59] = spec.scanning.to_scan_byte();
    s3[60..64].copy_from_slice(&scaled_u32(spec.di_metres, 100.0, "di_metres")?.to_be_bytes());
    s3[64..68].copy_from_slice(&scaled_u32(spec.dj_metres, 100.0, "dj_metres")?.to_be_bytes());
    s3[68..72].copy_from_slice(&scaled_signed4(spec.x1, 100.0, "x1")?);
    s3[72..76].copy_from_slice(&scaled_signed4(spec.y1, 100.0, "y1")?);
    s3[76..80].copy_from_slice(&scaled_signed4(spec.x2, 100.0, "x2")?);
    s3[80..84].copy_from_slice(&scaled_signed4(spec.y2, 100.0, "y2")?);
    Ok(s3)
}

impl TransverseMercatorGrid {
    /// Compute `(latitudes, longitudes)` in degrees using spherical or 4th-order Krüger equations.
    pub fn latlons(&self) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
        let nx = self.ni as usize;
        let ny = self.nj as usize;
        let _ = checked_grid_points(self.ni, self.nj, "transverse_mercator")?;
        if !self.scale_factor.is_finite() || self.scale_factor <= 0.0 {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "transverse_mercator scale_factor must be > 0, got {}",
                    self.scale_factor
                ),
            });
        }

        let di = if self.di_metres == 0.0 && nx > 1 && (self.x2 - self.x1).abs() > 0.0 {
            (self.x2 - self.x1).abs() / ((nx - 1) as f64)
        } else {
            self.di_metres
        };
        let dj = if self.dj_metres == 0.0 && ny > 1 && (self.y2 - self.y1).abs() > 0.0 {
            (self.y2 - self.y1).abs() / ((ny - 1) as f64)
        } else {
            self.dj_metres
        };
        let dx_s = if self.scanning.i_scans_negatively {
            -di
        } else {
            di
        };
        let dy_s = if self.scanning.j_scans_positively {
            dj
        } else {
            -dj
        };

        let (major, minor, is_oblate) = self.earth.radii();
        let lat0 = self.lat0 * DEG2RAD;
        let lon0 = self.lon0 * DEG2RAD;
        let k0 = self.scale_factor;

        if !is_oblate {
            let denom = major * k0;
            return emit_2d_grid(nx, ny, self.scanning.j_points_are_consecutive, |i, j| {
                let x = self.x1 + (i as f64) * dx_s - self.false_easting;
                let y = self.y1 + (j as f64) * dy_s - self.false_northing;
                let phi_p = lat0 + y / denom;
                let d = x / denom;
                let phi = (phi_p.sin() / d.cosh()).clamp(-1.0, 1.0).asin();
                let lam = lon0 + d.sinh().atan2(phi_p.cos());
                Ok((phi * RAD2DEG, normalise_lon_deg(lam * RAD2DEG)))
            });
        }

        // Ellipsoidal 4th-order Krüger series (matches PROJ `+proj=tmerc` to < 1e-11 deg).
        let f = (major - minor) / major;
        let n = f / (2.0 - f);
        let n2 = n * n;
        let n3 = n2 * n;
        let n4 = n2 * n2;
        let cap_a = (major / (1.0 + n)) * (1.0 + n2 / 4.0 + n4 / 64.0);

        let a1 = 0.5 * n - (2.0 / 3.0) * n2 + (5.0 / 16.0) * n3 + (41.0 / 180.0) * n4;
        let a2 = (13.0 / 48.0) * n2 - (3.0 / 5.0) * n3 + (557.0 / 1440.0) * n4;
        let a3 = (61.0 / 240.0) * n3 - (103.0 / 140.0) * n4;
        let a4 = (49561.0 / 161280.0) * n4;

        let b1 = 0.5 * n - (2.0 / 3.0) * n2 + (37.0 / 96.0) * n3 - (1.0 / 360.0) * n4;
        let b2 = (1.0 / 48.0) * n2 + (1.0 / 15.0) * n3 - (437.0 / 1440.0) * n4;
        let b3 = (17.0 / 480.0) * n3 - (37.0 / 840.0) * n4;
        let b4 = (4397.0 / 161280.0) * n4;

        let d1 = 2.0 * n - (2.0 / 3.0) * n2 - 2.0 * n3 + (116.0 / 45.0) * n4;
        let d2 = (7.0 / 3.0) * n2 - (8.0 / 5.0) * n3 - (227.0 / 45.0) * n4;
        let d3 = (56.0 / 15.0) * n3 - (136.0 / 35.0) * n4;
        let d4 = (4279.0 / 630.0) * n4;

        let e = (1.0 - (minor / major) * (minor / major)).sqrt();
        let m0 = if lat0.abs() < 1e-14 {
            0.0
        } else {
            let conformal = lat0.tan().asinh() - e * (e * lat0.sin()).atanh();
            let xi0 = conformal.sinh().atan();
            cap_a
                * (xi0
                    + a1 * (2.0 * xi0).sin()
                    + a2 * (4.0 * xi0).sin()
                    + a3 * (6.0 * xi0).sin()
                    + a4 * (8.0 * xi0).sin())
        };

        let ka = k0 * cap_a;
        emit_2d_grid(nx, ny, self.scanning.j_points_are_consecutive, |i, j| {
            let x = self.x1 + (i as f64) * dx_s - self.false_easting;
            let y = self.y1 + (j as f64) * dy_s - self.false_northing + k0 * m0;
            let xi_p = y / ka;
            let eta_p = x / ka;
            let xi = xi_p
                - (b1 * (2.0 * xi_p).sin() * (2.0 * eta_p).cosh()
                    + b2 * (4.0 * xi_p).sin() * (4.0 * eta_p).cosh()
                    + b3 * (6.0 * xi_p).sin() * (6.0 * eta_p).cosh()
                    + b4 * (8.0 * xi_p).sin() * (8.0 * eta_p).cosh());
            let eta = eta_p
                - (b1 * (2.0 * xi_p).cos() * (2.0 * eta_p).sinh()
                    + b2 * (4.0 * xi_p).cos() * (4.0 * eta_p).sinh()
                    + b3 * (6.0 * xi_p).cos() * (6.0 * eta_p).sinh()
                    + b4 * (8.0 * xi_p).cos() * (8.0 * eta_p).sinh());
            let chi = (xi.sin() / eta.cosh()).clamp(-1.0, 1.0).asin();
            let phi = chi
                + d1 * (2.0 * chi).sin()
                + d2 * (4.0 * chi).sin()
                + d3 * (6.0 * chi).sin()
                + d4 * (8.0 * chi).sin();
            let lam = lon0 + eta.sinh().atan2(xi.cos());
            Ok((phi * RAD2DEG, normalise_lon_deg(lam * RAD2DEG)))
        })
    }
}

// ============================================================================
// 5. GDT 3.101: Unstructured Grid (ICON / DWD)
// ============================================================================

/// GRIB2 GDT 3.101 (`unstructured_grid`) grid definition (35-byte Section 3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnstructuredGrid {
    pub number_of_points: u32,
    pub shape_of_the_earth: u8,
    pub number_of_grid_used: u32,
    pub number_of_grid_in_reference: u8,
    pub uuid: [u8; 16],
}

/// Format a 16-byte UUID as 32 lowercase hexadecimal characters.
pub fn format_uuid_hex(bytes: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

impl UnstructuredGrid {
    /// Format `uuid` as 32 lowercase hexadecimal characters.
    pub fn uuid_hex(&self) -> String {
        format_uuid_hex(&self.uuid)
    }

    /// Format `uuid` in canonical `8-4-4-4-12` hyphenated lowercase UUID form.
    pub fn uuid_hyphenated(&self) -> String {
        let h = self.uuid_hex();
        format!(
            "{}-{}-{}-{}-{}",
            &h[0..8],
            &h[8..12],
            &h[12..16],
            &h[16..20],
            &h[20..32]
        )
    }
}

/// Compare two UUID strings (32-char hex or 36-char hyphenated) by decoded 16-byte value.
/// Returns `None` when either input is not a valid 16-byte UUID hex string.
#[inline]
pub fn uuid_hex_eq(a: &str, b: &str) -> Option<bool> {
    let ua = parse_uuid_hex(a).ok()?;
    let ub = parse_uuid_hex(b).ok()?;
    Some(ua == ub)
}

/// Parse a 32-char hex string or hyphenated UUID (`8-4-4-4-12`) into `[u8; 16]`.
pub fn parse_uuid_hex(s: &str) -> Result<[u8; 16], EncodeError> {
    let cleaned: String = s.chars().filter(|&c| c != '-').collect();
    if cleaned.len() != 32 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("UUID hex must contain 32 hex digits, got '{}'", s),
        });
    }
    let mut out = [0u8; 16];
    for (idx, chunk) in cleaned.as_bytes().chunks_exact(2).enumerate() {
        let hex_pair = std::str::from_utf8(chunk).map_err(|_| EncodeError::InvalidParameter {
            msg: format!("invalid UTF-8 in UUID '{}'", s),
        })?;
        out[idx] = u8::from_str_radix(hex_pair, 16).map_err(|_| EncodeError::InvalidParameter {
            msg: format!("invalid hex byte '{}' in UUID '{}'", hex_pair, s),
        })?;
    }
    Ok(out)
}

/// Parse GRIB2 Section 3 for GDT 3.101 (`unstructured_grid`, 35 bytes).
pub fn parse_unstructured_grid(sec3: &[u8]) -> Result<UnstructuredGrid, DecodeError> {
    validate_sec3_header(sec3, 35, 101, "unstructured_grid")?;
    let number_of_points = u32_be(&sec3[6..10]);
    let shape_of_the_earth = sec3[14];
    let number_of_grid_used = u24_be(&sec3[15..18]) as u32;
    let number_of_grid_in_reference = sec3[18];
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&sec3[19..35]);
    Ok(UnstructuredGrid {
        number_of_points,
        shape_of_the_earth,
        number_of_grid_used,
        number_of_grid_in_reference,
        uuid,
    })
}

/// Build a 35-byte GRIB2 Section 3 for GDT 3.101 (`unstructured_grid`).
pub fn build_unstructured_grid_section3(spec: &UnstructuredGrid) -> Result<Vec<u8>, EncodeError> {
    if spec.number_of_grid_used > 0x00FF_FFFF {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "unstructured_grid numberOfGridUsed={} out of 24-bit unsigned range (0..=16777215)",
                spec.number_of_grid_used
            ),
        });
    }
    let mut s3 = vec![0u8; 35];
    s3[0..4].copy_from_slice(&35u32.to_be_bytes());
    s3[4] = 3;
    s3[6..10].copy_from_slice(&spec.number_of_points.to_be_bytes());
    s3[12..14].copy_from_slice(&101u16.to_be_bytes());
    s3[14] = spec.shape_of_the_earth;
    s3[15..18].copy_from_slice(&spec.number_of_grid_used.to_be_bytes()[1..4]);
    s3[18] = spec.number_of_grid_in_reference;
    s3[19..35].copy_from_slice(&spec.uuid);
    Ok(s3)
}

// ============================================================================
// 6. GDT 3.2, 3.3, 3.41, 3.42, 3.43: Rotated / Stretched Lat-Lon & Gaussian
// ============================================================================

/// Kind of stretched/rotated Lat-Lon or Gaussian GRIB2 template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StretchedRotatedKind {
    /// GDT 3.2 (`stretched_ll`)
    StretchedLl,
    /// GDT 3.3 (`stretched_rotated_ll`)
    StretchedRotatedLl,
    /// GDT 3.41 (`rotated_gg`)
    RotatedGg,
    /// GDT 3.42 (`stretched_gg`)
    StretchedGg,
    /// GDT 3.43 (`stretched_rotated_gg`)
    StretchedRotatedGg,
}

impl StretchedRotatedKind {
    #[inline]
    pub fn gdt_number(self) -> u16 {
        match self {
            Self::StretchedLl => 2,
            Self::StretchedRotatedLl => 3,
            Self::RotatedGg => 41,
            Self::StretchedGg => 42,
            Self::StretchedRotatedGg => 43,
        }
    }

    #[inline]
    pub fn is_gaussian(self) -> bool {
        matches!(
            self,
            Self::RotatedGg | Self::StretchedGg | Self::StretchedRotatedGg
        )
    }

    #[inline]
    pub fn has_rotation(self) -> bool {
        matches!(
            self,
            Self::StretchedRotatedLl | Self::RotatedGg | Self::StretchedRotatedGg
        )
    }

    #[inline]
    pub fn has_stretching(self) -> bool {
        matches!(
            self,
            Self::StretchedLl
                | Self::StretchedRotatedLl
                | Self::StretchedGg
                | Self::StretchedRotatedGg
        )
    }
}

/// GRIB2 GDT 3.2 / 3.3 / 3.41 / 3.42 / 3.43 grid definition.
#[derive(Debug, Clone, PartialEq)]
pub struct StretchedRotatedGrid {
    pub kind: StretchedRotatedKind,
    pub ni: Option<u32>,
    pub nj: u32,
    pub n: Option<u32>,
    pub pl: Option<Vec<u32>>,
    pub lat_first: f64,
    pub lon_first: f64,
    pub lat_last: f64,
    pub lon_last: f64,
    pub di: Option<f64>,
    pub dj: Option<f64>,
    pub lat_south_pole: f64,
    pub lon_south_pole: f64,
    pub angle_of_rotation: f64,
    pub lat_stretching_pole: f64,
    pub lon_stretching_pole: f64,
    pub stretching_factor: f64,
    pub earth: EarthShape,
    pub scanning: ScanningMode,
    pub res_flags: u8,
}

/// Apply exact Schmidt (1977) / Courtier–Geleyn (1988) stretching transform to a latitude in degrees.
///
/// Maps computational latitude `phi` to stretched physical latitude `phi_s` relative to the North Pole:
/// `sin(phi_s) = ((c^2 - 1) + (c^2 + 1) * sin(phi)) / ((c^2 + 1) + (c^2 - 1) * sin(phi))`
/// so that `c > 1` concentrates computational nodes near the stretching pole (and `c < 1` dilates).
/// When `stretching_factor <= 0` or `== 1`, returns `lat_deg` unchanged.
#[inline]
pub fn schmidt_stretch_lat(lat_deg: f64, stretching_factor: f64) -> f64 {
    if !stretching_factor.is_finite()
        || stretching_factor <= 0.0
        || (stretching_factor - 1.0).abs() < 1.0e-12
    {
        return lat_deg;
    }
    let c2 = stretching_factor * stretching_factor;
    let a = c2 - 1.0;
    let b = c2 + 1.0;
    let sin_phi = (lat_deg * DEG2RAD).sin();
    let sin_phi_s = ((a + b * sin_phi) / (b + a * sin_phi)).clamp(-1.0, 1.0);
    sin_phi_s.asin() * RAD2DEG
}

#[derive(Clone, Copy)]
struct RotMatrix {
    m00: f64,
    m01: f64,
    m02: f64,
    m10: f64,
    m11: f64,
    m12: f64,
    m20: f64,
    m22: f64,
    angle_of_rot: f64,
}

impl RotMatrix {
    #[inline]
    fn from_south_pole(south_pole_lat: f64, south_pole_lon: f64, angle_of_rot: f64) -> Self {
        let t = -(90.0 + south_pole_lat) * DEG2RAD;
        let o = -south_pole_lon * DEG2RAD;
        let (sin_t, cos_t) = t.sin_cos();
        let (sin_o, cos_o) = o.sin_cos();
        Self {
            m00: cos_t * cos_o,
            m01: sin_o,
            m02: sin_t * cos_o,
            m10: -cos_t * sin_o,
            m11: cos_o,
            m12: -sin_t * sin_o,
            m20: -sin_t,
            m22: cos_t,
            angle_of_rot,
        }
    }

    #[inline(always)]
    fn apply_sincos_rounded(
        &self,
        sin_lat: f64,
        cos_lat: f64,
        sin_lon: f64,
        cos_lon: f64,
    ) -> (f64, f64) {
        let xd = cos_lon * cos_lat;
        let yd = sin_lon * cos_lat;
        let zd = sin_lat;

        let x = self.m00 * xd + self.m01 * yd + self.m02 * zd;
        let y = self.m10 * xd + self.m11 * yd + self.m12 * zd;
        let z = (self.m20 * xd + self.m22 * zd).clamp(-1.0, 1.0);

        let lat = z.asin() * RAD2DEG;
        let lon_raw = y.atan2(x) * RAD2DEG;
        let rounded_lat = ((lat * 1_000_000.0) as f32).round() as f64 / 1_000_000.0;
        let rounded_lon =
            ((lon_raw * 1_000_000.0) as f32).round() as f64 / 1_000_000.0 - self.angle_of_rot;
        (rounded_lat, rounded_lon)
    }
}

/// Port of `ecCodes` `unrotate` matching `grib_geography.cc:325` microdegree `f32` rounding.
#[inline]
pub fn unrotate_point(
    inlat: f64,
    inlon: f64,
    angle_of_rot: f64,
    south_pole_lat: f64,
    south_pole_lon: f64,
) -> (f64, f64) {
    let (sin_lat, cos_lat) = (inlat * DEG2RAD).sin_cos();
    let (sin_lon, cos_lon) = (inlon * DEG2RAD).sin_cos();
    RotMatrix::from_south_pole(south_pole_lat, south_pole_lon, angle_of_rot)
        .apply_sincos_rounded(sin_lat, cos_lat, sin_lon, cos_lon)
}

/// Precomputed Schmidt (1977) / Courtier–Geleyn (1988) conjugation `R o S_c o R^-1`.
#[derive(Clone, Copy)]
struct SchmidtTransform {
    c: f64,
    a: f64,
    b: f64,
    is_identity: bool,
    is_polar: bool,
    rot: RotMatrix,
}

impl SchmidtTransform {
    #[inline]
    fn new(stretching_factor: f64, lat_pole_deg: f64, lon_pole_deg: f64) -> Self {
        let is_identity = !stretching_factor.is_finite()
            || stretching_factor <= 0.0
            || (stretching_factor - 1.0).abs() < 1.0e-12;
        let is_polar = (lat_pole_deg - 90.0).abs() < EPS && lon_pole_deg.abs() < EPS;
        let c2 = stretching_factor * stretching_factor;
        Self {
            c: stretching_factor,
            a: c2 - 1.0,
            b: c2 + 1.0,
            is_identity,
            is_polar,
            // Maps computational North Pole (+90) to (lat_pole_deg, lon_pole_deg).
            rot: RotMatrix::from_south_pole(-lat_pole_deg, lon_pole_deg + 180.0, 0.0),
        }
    }

    #[inline(always)]
    fn apply(&self, lat_deg: f64, lon_deg: f64) -> (f64, f64) {
        if self.is_identity {
            return (lat_deg, lon_deg);
        }
        if self.is_polar {
            return (schmidt_stretch_lat(lat_deg, self.c), lon_deg);
        }
        let (sin_lat, cos_lat) = (lat_deg * DEG2RAD).sin_cos();
        let (sin_lon, cos_lon) = (lon_deg * DEG2RAD).sin_cos();
        let xd = cos_lon * cos_lat;
        let yd = sin_lon * cos_lat;
        let zd = sin_lat;

        // R^-1 = M^T rotates (lat_pole_deg, lon_pole_deg) to +z (m21 == 0).
        let xp = self.rot.m00 * xd + self.rot.m10 * yd + self.rot.m20 * zd;
        let yp = self.rot.m01 * xd + self.rot.m11 * yd;
        let zp = self.rot.m02 * xd + self.rot.m12 * yd + self.rot.m22 * zd;

        // Stretch around computational North Pole +z while preserving azimuth.
        let zs = ((self.a + self.b * zp) / (self.b + self.a * zp)).clamp(-1.0, 1.0);
        let r_xy_s = (1.0 - zs * zs).max(0.0).sqrt();
        let r_xy_p = (xp * xp + yp * yp).sqrt();
        let (xs, ys) = if r_xy_p > 1.0e-15 {
            let scale = r_xy_s / r_xy_p;
            (xp * scale, yp * scale)
        } else {
            (0.0, 0.0)
        };

        // R = M rotates stretched sphere back to geographic coordinates.
        let xo = self.rot.m00 * xs + self.rot.m01 * ys + self.rot.m02 * zs;
        let yo = self.rot.m10 * xs + self.rot.m11 * ys + self.rot.m12 * zs;
        let zo = (self.rot.m20 * xs + self.rot.m22 * zs).clamp(-1.0, 1.0);
        (zo.asin() * RAD2DEG, yo.atan2(xo) * RAD2DEG)
    }
}

/// Apply Schmidt stretching around `(lat_pole_deg, lon_pole_deg)` to `(lat_deg, lon_deg)`.
#[inline]
pub fn schmidt_stretch_point(
    lat_deg: f64,
    lon_deg: f64,
    stretching_factor: f64,
    lat_pole_deg: f64,
    lon_pole_deg: f64,
) -> (f64, f64) {
    SchmidtTransform::new(stretching_factor, lat_pole_deg, lon_pole_deg).apply(lat_deg, lon_deg)
}

/// Parse GRIB2 Section 3 for GDT `3.2`, `3.3`, `3.41`, `3.42`, or `3.43`.
pub fn parse_stretched_rotated(sec3: &[u8]) -> Result<StretchedRotatedGrid, DecodeError> {
    if sec3.len() < 72 {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 Section 3 truncated before template 3.2/3.3/3.41/3.42/3.43",
        });
    }
    if sec3[4] != 3 {
        return Err(DecodeError::InvalidData {
            msg: format!("expected section 3, got section {}", sec3[4]),
        });
    }
    let gdt = u16_be(&sec3[12..14]);
    let kind = match gdt {
        2 => StretchedRotatedKind::StretchedLl,
        3 => StretchedRotatedKind::StretchedRotatedLl,
        41 => StretchedRotatedKind::RotatedGg,
        42 => StretchedRotatedKind::StretchedGg,
        43 => StretchedRotatedKind::StretchedRotatedGg,
        _ => {
            return Err(DecodeError::InvalidData {
                msg: format!("expected GDT 2/3/41/42/43, got 3.{gdt}"),
            });
        }
    };
    let min_len = if matches!(
        kind,
        StretchedRotatedKind::StretchedRotatedLl | StretchedRotatedKind::StretchedRotatedGg
    ) {
        96
    } else {
        84
    };
    if sec3.len() < min_len {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 Section 3 shorter than stretched/rotated template length",
        });
    }

    let earth = parse_earth_shape(sec3)?;
    let pl_octets = sec3[10] as usize;
    let ni = u32_opt(&sec3[30..34]).map(|v| v as u32);
    let nj = u32_be(&sec3[34..38]);

    let basic_angle = u32_be(&sec3[38..42]);
    let subdiv = u32_be(&sec3[42..46]);
    let mul = if basic_angle == 0 || basic_angle == 0xffff_ffff {
        1.0
    } else {
        basic_angle as f64
    };
    let div = if subdiv == 0 || subdiv == 0xffff_ffff {
        1_000_000.0
    } else {
        subdiv as f64
    };
    let scale = mul / div;

    let lat_first = signed4(&sec3[46..50]) as f64 * scale;
    let lon_first = signed4(&sec3[50..54]) as f64 * scale;
    let res_flags = sec3[54];
    let i_given = (res_flags & 0x20) != 0;
    let j_given = (res_flags & 0x10) != 0;
    let lat_last = signed4(&sec3[55..59]) as f64 * scale;
    let lon_last = signed4(&sec3[59..63]) as f64 * scale;
    let raw_di = u32_opt(&sec3[63..67]).map(|v| v as f64 * scale);

    let (n, di, dj) = if kind.is_gaussian() {
        let n_val = u32_opt(&sec3[67..71]).map(|v| v as u32);
        (n_val, if i_given { raw_di } else { None }, None)
    } else {
        let raw_dj = u32_opt(&sec3[67..71]).map(|v| v as f64 * scale);
        (
            None,
            if i_given { raw_di } else { None },
            if j_given { raw_dj } else { None },
        )
    };
    let scanning = ScanningMode::from_bytes(res_flags, sec3[71]);

    let (lat_south_pole, lon_south_pole, angle_of_rotation, stretch_off) = if kind.has_rotation() {
        (
            signed4(&sec3[72..76]) as f64 * 1.0e-6,
            u32_be(&sec3[76..80]) as f64 * 1.0e-6,
            f32_be(&sec3[80..84]) as f64,
            84usize,
        )
    } else {
        (-90.0, 0.0, 0.0, 72usize)
    };

    let (lat_stretching_pole, lon_stretching_pole, stretching_factor) = if kind.has_stretching() {
        (
            signed4(&sec3[stretch_off..stretch_off + 4]) as f64 * 1.0e-6,
            signed4(&sec3[stretch_off + 4..stretch_off + 8]) as f64 * 1.0e-6,
            u32_be(&sec3[stretch_off + 8..stretch_off + 12]) as f64 * 1.0e-6,
        )
    } else {
        (90.0, 0.0, 1.0)
    };

    let pl = if pl_octets > 0 && nj > 0 {
        let nj_u = nj as usize;
        let need = min_len + pl_octets * nj_u;
        if sec3.len() < need {
            return Err(DecodeError::Truncated {
                offset: sec3.len(),
                msg: "GRIB2 Section 3 truncated inside reduced pl array",
            });
        }
        let mut counts = Vec::with_capacity(nj_u);
        for r in 0..nj_u {
            let off = min_len + r * pl_octets;
            let val = match pl_octets {
                1 => sec3[off] as u32,
                2 => u16_be(&sec3[off..off + 2]) as u32,
                3 => u24_be(&sec3[off..off + 3]) as u32,
                4 => u32_be(&sec3[off..off + 4]),
                _ => {
                    return Err(DecodeError::InvalidData {
                        msg: format!("unsupported pl_octets={pl_octets}"),
                    });
                }
            };
            counts.push(val);
        }
        Some(counts)
    } else {
        None
    };

    Ok(StretchedRotatedGrid {
        kind,
        ni,
        nj,
        n,
        pl,
        lat_first,
        lon_first,
        lat_last,
        lon_last,
        di,
        dj,
        lat_south_pole,
        lon_south_pole,
        angle_of_rotation,
        lat_stretching_pole,
        lon_stretching_pole,
        stretching_factor,
        earth,
        scanning,
        res_flags,
    })
}

/// Build GRIB2 Section 3 for GDT `3.2`, `3.3`, `3.41`, `3.42`, or `3.43`.
pub fn build_stretched_rotated_section3(
    spec: &StretchedRotatedGrid,
) -> Result<Vec<u8>, EncodeError> {
    let base_len = if matches!(
        spec.kind,
        StretchedRotatedKind::StretchedRotatedLl | StretchedRotatedKind::StretchedRotatedGg
    ) {
        96usize
    } else {
        84usize
    };

    let (num_points, pl_octets, nj_val) = if let Some(ref pl) = spec.pl {
        if pl.is_empty() {
            return Err(EncodeError::InvalidParameter {
                msg: "pl array cannot be empty when Some".to_string(),
            });
        }
        let sum: usize = pl.iter().map(|&v| v as usize).sum();
        let n_pts = u32::try_from(sum).map_err(|_| EncodeError::InvalidParameter {
            msg: format!("pl sum {sum} overflows u32"),
        })?;
        let max_v = pl.iter().copied().max().unwrap_or(0);
        let oct = if u16::try_from(max_v).is_ok() {
            2usize
        } else {
            4usize
        };
        (n_pts, oct, pl.len() as u32)
    } else {
        let ni = spec.ni.ok_or_else(|| EncodeError::InvalidParameter {
            msg: "regular stretched/rotated grid requires ni".to_string(),
        })?;
        let n_pts = checked_grid_points_u32(ni, spec.nj, "stretched_rotated")?;
        (n_pts, 0usize, spec.nj)
    };

    let total_len = base_len + pl_octets * (nj_val as usize);
    let mut s3 = init_sec3_header(total_len, num_points, spec.kind.gdt_number(), &spec.earth)?;
    if pl_octets > 0 {
        s3[10] = pl_octets as u8;
        s3[11] = 1;
    }

    let ni_raw = spec.ni.unwrap_or(0xffff_ffff);
    s3[30..34].copy_from_slice(&ni_raw.to_be_bytes());
    s3[34..38].copy_from_slice(&nj_val.to_be_bytes());
    s3[38..42].copy_from_slice(&0u32.to_be_bytes());
    s3[42..46].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
    s3[46..50].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(
        spec.lat_first,
        "lat_first",
    )?)?);
    s3[50..54].copy_from_slice(&lon_micro_u32(spec.lon_first, "lon_first")?.to_be_bytes());

    let default_res = if spec.pl.is_some() {
        0x00
    } else if spec.kind.is_gaussian() {
        0x20
    } else {
        0x30
    };
    s3[54] = spec.scanning.to_res_byte(if spec.res_flags == 0 {
        default_res
    } else {
        spec.res_flags
    });
    s3[55..59].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(
        spec.lat_last,
        "lat_last",
    )?)?);
    s3[59..63].copy_from_slice(&lon_micro_u32(spec.lon_last, "lon_last")?.to_be_bytes());

    let di_raw = if spec.pl.is_some() {
        0xffff_ffffu32
    } else if let Some(di) = spec.di {
        scaled_u32(di.abs(), 1_000_000.0, "di")?
    } else if let Some(ni) = spec.ni {
        if ni > 1 {
            let l1 = spec.lon_first.rem_euclid(360.0);
            let l2 = spec.lon_last.rem_euclid(360.0);
            let span = if spec.scanning.i_scans_negatively {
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
            scaled_u32(span / ((ni - 1) as f64), 1_000_000.0, "di")?
        } else {
            0
        }
    } else {
        0
    };
    s3[63..67].copy_from_slice(&di_raw.to_be_bytes());

    let dj_or_n = if spec.kind.is_gaussian() {
        spec.n.ok_or_else(|| EncodeError::InvalidParameter {
            msg: "Gaussian stretched/rotated grid requires N".to_string(),
        })?
    } else if let Some(dj) = spec.dj {
        scaled_u32(dj.abs(), 1_000_000.0, "dj")?
    } else if spec.nj > 1 {
        scaled_u32(
            (spec.lat_last - spec.lat_first).abs() / ((spec.nj - 1) as f64),
            1_000_000.0,
            "dj",
        )?
    } else {
        0
    };
    s3[67..71].copy_from_slice(&dj_or_n.to_be_bytes());
    s3[71] = spec.scanning.to_scan_byte();

    let stretch_off = if spec.kind.has_rotation() {
        s3[72..76].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(
            spec.lat_south_pole,
            "lat_south_pole",
        )?)?);
        s3[76..80]
            .copy_from_slice(&lon_micro_u32(spec.lon_south_pole, "lon_south_pole")?.to_be_bytes());
        s3[80..84].copy_from_slice(&(spec.angle_of_rotation as f32).to_be_bytes());
        84usize
    } else {
        72usize
    };

    if spec.kind.has_stretching() {
        s3[stretch_off..stretch_off + 4].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(
            spec.lat_stretching_pole,
            "lat_stretching_pole",
        )?)?);
        s3[stretch_off + 4..stretch_off + 8].copy_from_slice(&encode_signed4_wmo(deg_micro_i64(
            spec.lon_stretching_pole,
            "lon_stretching_pole",
        )?)?);
        s3[stretch_off + 8..stretch_off + 12].copy_from_slice(
            &scaled_u32(spec.stretching_factor, 1_000_000.0, "stretching_factor")?.to_be_bytes(),
        );
    }

    if let Some(ref pl) = spec.pl {
        for (idx, &v) in pl.iter().enumerate() {
            let off = base_len + idx * pl_octets;
            if pl_octets == 2 {
                s3[off..off + 2].copy_from_slice(&(v as u16).to_be_bytes());
            } else {
                s3[off..off + 4].copy_from_slice(&v.to_be_bytes());
            }
        }
    }

    Ok(s3)
}

fn build_regular_lons(lon1: f64, lon2: f64, ni: usize, di: Option<f64>, i_neg: bool) -> Vec<f64> {
    let mut lons = vec![0.0_f64; ni];
    if ni == 0 {
        return lons;
    }
    let mut idir = if let Some(d) = di {
        d.abs()
    } else if ni > 1 {
        if i_neg {
            if lon1 > lon2 {
                (lon1 - lon2) / ((ni - 1) as f64)
            } else {
                (lon1 + 360.0 - lon2) / ((ni - 1) as f64)
            }
        } else if lon2 > lon1 {
            (lon2 - lon1) / ((ni - 1) as f64)
        } else {
            (lon2 + 360.0 - lon1) / ((ni - 1) as f64)
        }
    } else {
        0.0
    };
    let mut cur = lon1;
    if i_neg {
        idir = -idir;
    } else if ni > 1 && cur + ((ni - 2) as f64) * idir > 360.0 {
        cur -= 360.0;
    }
    for slot in &mut lons {
        *slot = cur;
        cur += idir;
    }
    lons[ni - 1] = if lon2 > 0.0 {
        normalise_lon_deg(lon2)
    } else {
        lon2
    };
    lons
}

fn find_gaussian_start(full_lats: &[f64], target: f64) -> Option<usize> {
    let mut low = 0isize;
    let mut high = full_lats.len() as isize - 1;
    while low <= high {
        let mid = ((low + high) / 2) as usize;
        if (target - full_lats[mid]).abs() < 1.0e-3 {
            return Some(mid);
        }
        if target < full_lats[mid] {
            low = mid as isize + 1;
        } else {
            high = mid as isize - 1;
        }
    }
    None
}

impl StretchedRotatedGrid {
    /// Compute `(latitudes, longitudes)` in degrees for every grid point.
    pub fn latlons(&self) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
        let ny = self.nj as usize;
        let lats_1d = if self.kind.is_gaussian() {
            let trunc = self.n.ok_or_else(|| DecodeError::InvalidData {
                msg: "Gaussian stretched/rotated grid missing N".to_string(),
            })? as usize;
            let full_lats = gaussian_latitudes(trunc)?;
            let size = full_lats.len();
            let mut istart = find_gaussian_start(&full_lats, self.lat_first).ok_or_else(|| {
                DecodeError::InvalidData {
                    msg: format!(
                        "failed to locate Gaussian start latitude {}",
                        self.lat_first
                    ),
                }
            })?;
            let mut out = Vec::with_capacity(ny);
            if self.scanning.j_scans_positively {
                for _ in 0..ny {
                    out.push(full_lats[istart]);
                    istart = if istart == 0 { size - 1 } else { istart - 1 };
                }
            } else {
                for _ in 0..ny {
                    out.push(full_lats[istart]);
                    istart += 1;
                    if istart >= size {
                        istart = 0;
                    }
                }
            }
            out
        } else {
            let mut jdir = if let Some(dj) = self.dj {
                dj.abs()
            } else if ny > 1 {
                (self.lat_first - self.lat_last).abs() / ((ny - 1) as f64)
            } else {
                0.0
            };
            if self.scanning.j_scans_positively {
                jdir = -jdir;
            }
            let mut out = Vec::with_capacity(ny);
            let mut cur = self.lat_first;
            for _ in 0..ny {
                out.push(cur);
                cur -= jdir;
            }
            if ny > 0 {
                out[ny - 1] = self.lat_last;
            }
            out
        };

        let stretch = if self.kind.has_stretching()
            && self.stretching_factor.is_finite()
            && self.stretching_factor > 0.0
            && (self.stretching_factor - 1.0).abs() >= 1.0e-12
        {
            Some(SchmidtTransform::new(
                self.stretching_factor,
                self.lat_stretching_pole,
                self.lon_stretching_pole,
            ))
        } else {
            None
        };
        let rot_mat = if self.kind.has_rotation()
            && ((self.lat_south_pole + 90.0).abs() > EPS
                || self.lon_south_pole.abs() > EPS
                || self.angle_of_rotation.abs() > EPS)
        {
            Some(RotMatrix::from_south_pole(
                self.lat_south_pole,
                self.lon_south_pole,
                self.angle_of_rotation,
            ))
        } else {
            None
        };

        // Note: ecCodes leaves GDT 3.2/3.42 unstretched; gribx first unrotates any rotated grid
        // (3.3/3.41/3.43) to intermediate geographic coordinates (matching ecCodes when c == 1),
        // then applies the conjugated Schmidt dilation R o S_c o R^-1 around the stretching pole.
        // When south_pole is antipodal to stretching_pole (ARPEGE / Courtier-Geleyn 1988),
        // (R_p o S_c o R_p^-1) o R_p automatically collapses to R_p o S_c without double rotation.
        if let Some(ref pl) = self.pl {
            let i_neg = self.scanning.i_scans_negatively;
            let lon_f = normalise_lon_deg(self.lon_first);
            let lon_l = normalise_lon_deg(self.lon_last);
            let is_global = if let Some(trunc) = self.n.filter(|_| self.kind.is_gaussian()) {
                let full_lats = gaussian_latitudes(trunc as usize)?;
                let (lat_n, lat_s) = if self.scanning.j_scans_positively {
                    (self.lat_last, self.lat_first)
                } else {
                    (self.lat_first, self.lat_last)
                };
                let max_pl = pl.iter().copied().max().unwrap_or(0);
                let ang_prec = 1.0 / 1_000_000.0;
                (is_gaussian_global(lat_n, lat_s, lon_f, lon_l, max_pl, &full_lats, ang_prec)
                    || (i_neg
                        && is_gaussian_global(
                            lat_n, lat_s, lon_l, lon_f, max_pl, &full_lats, ang_prec,
                        )))
                    && pl.len() <= full_lats.len()
            } else {
                true
            };
            let total: usize = pl.iter().map(|&v| v as usize).sum();
            let mut lats = Vec::with_capacity(total);
            let mut lons = Vec::with_capacity(total);
            for (j, &row_len) in pl.iter().enumerate() {
                if row_len == 0 {
                    continue;
                }
                let lat_j = lats_1d.get(j).copied().unwrap_or(0.0);
                let (sin_lj, cos_lj) = (lat_j * DEG2RAD).sin_cos();
                let (rc, olon_first, dlon) =
                    reduced_gg_row_lon_spec(row_len, is_global, lon_f, lon_l, i_neg);
                for i_scan in 0..rc {
                    let i_logical = if i_neg { rc - 1 - i_scan } else { i_scan };
                    let lon_i = normalise_lon_deg(olon_first + (i_logical as f64) * dlon);
                    let (rlat, rlon) = match rot_mat {
                        Some(rm) => {
                            let (s_lon, c_lon) = (lon_i * DEG2RAD).sin_cos();
                            rm.apply_sincos_rounded(sin_lj, cos_lj, s_lon, c_lon)
                        }
                        None => (lat_j, lon_i),
                    };
                    let (tlat, tlon) = match stretch {
                        Some(ref st) => st.apply(rlat, rlon),
                        None => (rlat, rlon),
                    };
                    lats.push(tlat);
                    lons.push(tlon);
                }
            }
            return Ok((lats, lons));
        }

        let nx = self.ni.ok_or_else(|| DecodeError::InvalidData {
            msg: "regular stretched/rotated grid missing Ni".to_string(),
        })? as usize;
        let lons_1d = build_regular_lons(
            self.lon_first,
            self.lon_last,
            nx,
            self.di,
            self.scanning.i_scans_negatively,
        );

        match rot_mat {
            None => emit_2d_grid(nx, ny, self.scanning.j_points_are_consecutive, |i, j| {
                let pt = (lats_1d[j], lons_1d[i]);
                Ok(match stretch {
                    Some(ref st) => st.apply(pt.0, pt.1),
                    None => pt,
                })
            }),
            Some(rm) => {
                let lat_sc: Vec<(f64, f64)> = lats_1d
                    .iter()
                    .map(|&lat| (lat * DEG2RAD).sin_cos())
                    .collect();
                let lon_sc: Vec<(f64, f64)> = lons_1d
                    .iter()
                    .map(|&lon| (lon * DEG2RAD).sin_cos())
                    .collect();
                emit_2d_grid(nx, ny, self.scanning.j_points_are_consecutive, |i, j| {
                    let (s_lat, c_lat) = lat_sc[j];
                    let (s_lon, c_lon) = lon_sc[i];
                    let (rlat, rlon) = rm.apply_sincos_rounded(s_lat, c_lat, s_lon, c_lon);
                    Ok(match stretch {
                        Some(ref st) => st.apply(rlat, rlon),
                        None => (rlat, rlon),
                    })
                })
            }
        }
    }
}

// ============================================================================
// Unified Dispatch
// ============================================================================

/// Unified GRIB2 Section 3 projection enum covering Issue #8 templates.
#[derive(Debug, Clone, PartialEq)]
pub enum ProjectionGrid {
    Laea(LambertAzimuthalEqualAreaGrid),
    Albers(AlbersGrid),
    SpaceView(SpaceViewGrid),
    TransverseMercator(TransverseMercatorGrid),
    Unstructured(UnstructuredGrid),
    StretchedRotated(StretchedRotatedGrid),
}

/// Parse any Issue #8 GRIB2 Section 3 projection template (`12, 31, 90, 101, 140, 2, 3, 41, 42, 43`).
pub fn parse_projection_section3(sec3: &[u8]) -> Result<ProjectionGrid, DecodeError> {
    if sec3.len() < 14 {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 Section 3 shorter than 14 bytes",
        });
    }
    let gdt = u16_be(&sec3[12..14]);
    match gdt {
        140 => Ok(ProjectionGrid::Laea(parse_laea(sec3)?)),
        31 => Ok(ProjectionGrid::Albers(parse_albers(sec3)?)),
        90 => Ok(ProjectionGrid::SpaceView(parse_space_view(sec3)?)),
        12 => Ok(ProjectionGrid::TransverseMercator(
            parse_transverse_mercator(sec3)?,
        )),
        101 => Ok(ProjectionGrid::Unstructured(parse_unstructured_grid(sec3)?)),
        2 | 3 | 41 | 42 | 43 => Ok(ProjectionGrid::StretchedRotated(parse_stretched_rotated(
            sec3,
        )?)),
        _ => Err(DecodeError::InvalidData {
            msg: format!("unsupported projection GDT 3.{gdt}"),
        }),
    }
}

/// Build GRIB2 Section 3 bytes for any [`ProjectionGrid`].
pub fn build_projection_section3(grid: &ProjectionGrid) -> Result<Vec<u8>, EncodeError> {
    match grid {
        ProjectionGrid::Laea(g) => build_laea_section3(g),
        ProjectionGrid::Albers(g) => build_albers_section3(g),
        ProjectionGrid::SpaceView(g) => build_space_view_section3(g),
        ProjectionGrid::TransverseMercator(g) => build_transverse_mercator_section3(g),
        ProjectionGrid::Unstructured(g) => build_unstructured_grid_section3(g),
        ProjectionGrid::StretchedRotated(g) => build_stretched_rotated_section3(g),
    }
}

/// Compute `(latitudes, longitudes)` in degrees for any [`ProjectionGrid`].
pub fn projection_latlons(grid: &ProjectionGrid) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
    match grid {
        ProjectionGrid::Laea(g) => g.latlons(),
        ProjectionGrid::Albers(g) => g.latlons(),
        ProjectionGrid::SpaceView(g) => g.latlons(),
        ProjectionGrid::TransverseMercator(g) => g.latlons(),
        ProjectionGrid::Unstructured(g) => Err(DecodeError::InvalidData {
            msg: format!(
                "unstructured_grid (uuid={}) coordinates are defined externally",
                g.uuid_hyphenated()
            ),
        }),
        ProjectionGrid::StretchedRotated(g) => g.latlons(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_bytes(hex: &str) -> Vec<u8> {
        assert_eq!(hex.len() % 2, 0);
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    }

    fn assert_close_slice(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        let mut max_abs = 0.0_f64;
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (a - e).abs();
            max_abs = max_abs.max(diff);
            assert!(
                diff <= tol,
                "{label}[{idx}]: actual={a}, expected={e}, diff={diff} > {tol}"
            );
        }
        assert!(max_abs <= tol);
    }

    fn assert_close_lons(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let mut diff = (a - e).rem_euclid(360.0);
            if diff > 180.0 {
                diff = 360.0 - diff;
            }
            assert!(
                diff <= tol,
                "{label}[{idx}]: actual={a}, expected={e}, wrap_diff={diff} > {tol}"
            );
        }
    }

    #[test]
    fn laea_spherical_matches_eccodes_bytes_and_latlons() {
        let ec_s3 = hex_to_bytes(
            "000000400300000000090000008c06ffffffffffffffffffffffffffffff\
             000000030000000302dc6c00004c4b40031975000098968030017d7840017d784000",
        );
        let parsed = parse_laea(&ec_s3).unwrap();
        assert_eq!(parsed.nx, 3);
        assert_eq!(parsed.ny, 3);
        assert!((parsed.lat_first - 48.0).abs() < 1e-12);
        assert!((parsed.lon_first - 5.0).abs() < 1e-12);
        assert!((parsed.standard_parallel - 52.0).abs() < 1e-12);
        assert!((parsed.central_longitude - 10.0).abs() < 1e-12);
        assert!((parsed.dx_metres - 25_000.0).abs() < 1e-9);
        assert!((parsed.dy_metres - 25_000.0).abs() < 1e-9);

        let rebuilt = build_laea_section3(&parsed).unwrap();
        assert_eq!(rebuilt, ec_s3);

        let (lats, lons) = parsed.latlons().unwrap();
        let ec_lats = [
            48.0,
            48.01474080122778,
            48.02846011766854,
            47.77562126947529,
            47.790286895648606,
            47.80393619836116,
            47.55122001039347,
            47.565811323258366,
            47.579391415524306,
        ];
        let ec_lons = [
            5.000000000000002,
            5.33525755430059,
            5.670686480334098,
            5.022011386508916,
            5.355803439800071,
            5.689763954201594,
            5.043778016427521,
            5.376120720807612,
            5.708629037679108,
        ];
        assert_close_slice(&lats, &ec_lats, 1e-12, "laea_sph_lats");
        assert_close_lons(&lons, &ec_lons, 1e-12, "laea_sph_lons");
    }

    #[test]
    fn laea_oblate_matches_pyproj_and_polar_modes() {
        let g = LambertAzimuthalEqualAreaGrid {
            nx: 3,
            ny: 3,
            lat_first: 48.0,
            lon_first: 5.0,
            standard_parallel: 52.0,
            central_longitude: 10.0,
            dx_metres: 25_000.0,
            dy_metres: 25_000.0,
            earth: EarthShape::Oblate {
                shape_code: 4,
                major_m: 6_378_137.0,
                minor_m: 6_356_752.314,
            },
            scanning: ScanningMode::default(),
            res_flags: 0x30,
        };
        let (lats, lons) = g.latlons().unwrap();
        let ref_lats = [
            48.00000000000001,
            48.014703661483324,
            48.028391382117206,
            47.77561565666611,
            47.79024503989039,
            47.80386356704331,
            47.55120095722622,
            47.565756913037355,
            47.5793070399984,
        ];
        let ref_lons = [
            4.999999999999999,
            5.334303004730163,
            5.668775662752836,
            5.021925258553623,
            5.354772640748268,
            5.687786799460664,
            5.0436071924194925,
            5.375014964529327,
            5.706586697514542,
        ];
        assert_close_slice(&lats, &ref_lats, 1e-11, "laea_oblate_lats");
        assert_close_lons(&lons, &ref_lons, 1e-11, "laea_oblate_lons");

        // Polar oblate + j_points_are_consecutive transposition check
        let mut polar = g;
        polar.standard_parallel = 90.0;
        polar.lat_first = 85.0;
        polar.lon_first = 0.0;
        polar.scanning.j_points_are_consecutive = true;
        let (plats, _) = polar.latlons().unwrap();
        assert_eq!(plats.len(), 9);
        assert!((plats[0] - 85.0).abs() < 1e-11);
    }

    #[test]
    fn albers_matches_eccodes_bytes_and_pyproj_latlons() {
        let ec_s3 = hex_to_bytes(
            "000000510300000000090000001f04ffffffffffffffffffffffffffffff\
             000000030000000301c9c3800f7f490030023c34600fbc5200017d7840017d7840\
             000001c2226002b646600000000000000000",
        );
        let parsed = parse_albers(&ec_s3).unwrap();
        assert_eq!(parsed.nx, 3);
        assert_eq!(parsed.ny, 3);
        assert!((parsed.lat_first - 30.0).abs() < 1e-12);
        assert!((parsed.lon_first - 260.0).abs() < 1e-12);
        assert!((parsed.lad - 37.5).abs() < 1e-12);
        assert!((parsed.lov - 264.0).abs() < 1e-12);
        assert!((parsed.latin1 - 29.5).abs() < 1e-12);
        assert!((parsed.latin2 - 45.5).abs() < 1e-12);

        let rebuilt = build_albers_section3(&parsed).unwrap();
        assert_eq!(rebuilt, ec_s3);

        let (lats, lons) = parsed.latlons().unwrap();
        let ref_lats = [
            30.00000000000001,
            30.009172462245843,
            30.01773076113947,
            29.774858690403313,
            29.784010873007805,
            29.792550241653256,
            29.549600031641038,
            29.558732154328368,
            29.567252797850823,
        ];
        let ref_lons = [
            260.0,
            260.2591818775058,
            260.5184194443119,
            260.0108846467858,
            260.2693627506703,
            260.52789609087324,
            260.02171025107566,
            260.2794883867002,
            260.53732131055824,
        ];
        assert_close_slice(&lats, &ref_lats, 1e-11, "albers_lats");
        assert_close_lons(&lons, &ref_lons, 1e-11, "albers_lons");
    }

    #[test]
    fn space_view_matches_eccodes_bytes_and_latlons_with_nan_mask() {
        let ec_s3 = hex_to_bytes(
            "000000500300000000190000005a00ffffffffffffffffffffffffffffff\
             0000000500000005000000000090f560300000000300000003000007d0000007d0\
             00000000000064df0c0000000000000000",
        );
        let parsed = parse_space_view(&ec_s3).unwrap();
        assert_eq!(parsed.nx, 5);
        assert_eq!(parsed.ny, 5);
        assert!((parsed.lap - 0.0).abs() < 1e-12);
        assert!((parsed.lop - 9.5).abs() < 1e-12);
        assert_eq!(parsed.dx, 3);
        assert_eq!(parsed.dy, 3);
        assert!((parsed.xp - 2.0).abs() < 1e-12);
        assert!((parsed.yp - 2.0).abs() < 1e-12);
        assert!((parsed.nr - 6.6107).abs() < 1e-12);

        let rebuilt = build_space_view_section3(&parsed).unwrap();
        assert_eq!(rebuilt, ec_s3);

        let (lats, lons) = parsed.latlons().unwrap();
        let ec_lats = [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            38.863596687050425,
            36.11971477828852,
            38.863596687050425,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -38.863596687050425,
            -36.11971477828852,
            -38.863596687050425,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let ec_lons = [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            316.2049597375942,
            9.5,
            62.795040262405784,
            0.0,
            0.0,
            333.3802852217114,
            9.5,
            45.619714778288575,
            0.0,
            0.0,
            316.2049597375942,
            9.5,
            62.795040262405784,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        // On-disk indices: 6,7,8, 11,12,13, 16,17,18; all others are space pixels -> NaN
        let on_disk = [6usize, 7, 8, 11, 12, 13, 16, 17, 18];
        for idx in 0..25 {
            if on_disk.contains(&idx) {
                assert!(
                    (lats[idx] - ec_lats[idx]).abs() < 1e-11,
                    "sv lat[{idx}]: {} vs {}",
                    lats[idx],
                    ec_lats[idx]
                );
                assert!(
                    (lons[idx] - ec_lons[idx]).abs() < 1e-11,
                    "sv lon[{idx}]: {} vs {}",
                    lons[idx],
                    ec_lons[idx]
                );
            } else {
                assert!(lats[idx].is_nan(), "expected NaN lat at space pixel {idx}");
                assert!(lons[idx].is_nan(), "expected NaN lon at space pixel {idx}");
            }
        }
    }

    #[test]
    fn space_view_oblate_and_orthographic() {
        let g = SpaceViewGrid {
            nx: 3,
            ny: 3,
            lap: 0.0,
            lop: 0.0,
            dx: 100,
            dy: 100,
            xp: 1.0,
            yp: 1.0,
            orientation: 0.0,
            nr: f64::INFINITY,
            xo: 0,
            yo: 0,
            earth: EarthShape::Oblate {
                shape_code: 4,
                major_m: 6_378_137.0,
                minor_m: 6_356_752.314,
            },
            scanning: ScanningMode::default(),
            res_flags: 0x30,
        };
        let sec3 = build_space_view_section3(&g).unwrap();
        let parsed = parse_space_view(&sec3).unwrap();
        assert!(parsed.nr.is_infinite());
        let (lats, lons) = parsed.latlons().unwrap();
        // Center pixel (1,1) is index 4 -> sub-satellite point (0, 0)
        assert!(lats[4].abs() < 1e-12);
        assert!(lons[4].abs() < 1e-12);
    }

    #[test]
    fn space_view_oblate_aspect_ratio_and_orthographic_poles() {
        // Finite-nr oblate geostationary (shapeOfTheEarth=4, Nx=Ny=5, dx=dy=3, Xp=Yp=2)
        let oblate = EarthShape::Oblate {
            shape_code: 4,
            major_m: 6_378_137.0,
            minor_m: 6_356_752.314,
        };
        let g = SpaceViewGrid {
            nx: 5,
            ny: 5,
            lap: 0.0,
            lop: 9.5,
            dx: 3,
            dy: 3,
            xp: 2.0,
            yp: 2.0,
            orientation: 0.0,
            nr: 6.6107,
            xo: 0,
            yo: 0,
            earth: oblate,
            scanning: ScanningMode::default(),
            res_flags: 0x30,
        };
        let (lats, lons) = g.latlons().unwrap();
        // Pixel (i=2, j=1) -> flat index 7: matches oblate SpaceView with ry *= minor/major
        assert!(
            (lats[7] - 36.210349656731).abs() < 1e-11,
            "got lat[7] = {}",
            lats[7]
        );
        assert!((lons[7] - 9.5).abs() < 1e-11, "got lon[7] = {}", lons[7]);
        // Pixel (i=1, j=1) -> flat index 6
        assert!(
            (lats[6] - 38.956381).abs() < 1e-5,
            "got lat[6] = {}",
            lats[6]
        );
        assert!(
            (lons[6] - 316.206659).abs() < 1e-5,
            "got lon[6] = {}",
            lons[6]
        );

        // Oblate orthographic polar limb pixels (xp, yp +/- dy/2) -> finite +/-90 deg
        let ortho = SpaceViewGrid {
            nx: 5,
            ny: 5,
            lap: 0.0,
            lop: 9.5,
            dx: 4,
            dy: 4,
            xp: 2.0,
            yp: 2.0,
            orientation: 0.0,
            nr: f64::INFINITY,
            xo: 0,
            yo: 0,
            earth: oblate,
            scanning: ScanningMode::default(),
            res_flags: 0x30,
        };
        let (o_lats, o_lons) = ortho.latlons().unwrap();
        assert!(
            (o_lats[2] - 90.0).abs() < 1e-11,
            "north pole limb lat = {}",
            o_lats[2]
        );
        assert!(o_lons[2].is_finite());
        assert!(
            (o_lats[22] - (-90.0)).abs() < 1e-11,
            "south pole limb lat = {}",
            o_lats[22]
        );
        assert!(o_lons[22].is_finite());
    }

    #[test]
    fn space_view_scan_order_matches_raw_grid_indices() {
        let base = SpaceViewGrid {
            nx: 5,
            ny: 3,
            lap: 0.0,
            lop: 9.5,
            dx: 4,
            dy: 4,
            xp: 1.0,
            yp: 0.5,
            orientation: 0.0,
            nr: 6.6107,
            xo: 0,
            yo: 0,
            earth: EarthShape::Oblate {
                shape_code: 4,
                major_m: 6_378_137.0,
                minor_m: 6_356_752.314,
            },
            scanning: ScanningMode::default(),
            res_flags: 0x30,
        };
        for i_neg in [false, true] {
            for j_pos in [false, true] {
                let mut ref_pair: Option<(Vec<f64>, Vec<f64>)> = None;
                for j_consec in [false, true] {
                    let mut g = base.clone();
                    g.scanning.i_scans_negatively = i_neg;
                    g.scanning.j_scans_positively = j_pos;
                    g.scanning.j_points_are_consecutive = j_consec;
                    let (lats, lons) = g.latlons().unwrap();
                    assert_eq!(lats.len(), 15);
                    if let Some((ref r_lats, ref r_lons)) = ref_pair {
                        for (a, b) in lats.iter().zip(r_lats.iter()) {
                            assert_eq!(a.to_bits(), b.to_bits());
                        }
                        for (a, b) in lons.iter().zip(r_lons.iter()) {
                            assert_eq!(a.to_bits(), b.to_bits());
                        }
                    } else {
                        ref_pair = Some((lats.clone(), lons.clone()));
                    }
                    // Row-major [j * nx + i] layout regardless of jPointsAreConsecutive,
                    // with (nx - 1 - i) and (ny - 1 - j) indexing when i_scans_negatively /
                    // j_scans_positively are enabled (matching ecCodes space_view).
                    let i_sub = if i_neg { 5 - 1 - 1 } else { 1 };
                    let j_zero_y = if j_pos { 3 - 1 } else { 0 };
                    let k_sub = j_zero_y * 5 + i_sub;
                    assert!(
                        (lons[k_sub] - 9.5).abs() < 1e-11,
                        "scan ({i_neg},{j_pos},{j_consec}) k={k_sub} lon={}",
                        lons[k_sub]
                    );
                    if j_pos {
                        assert!(lats[i_sub] > lats[2 * 5 + i_sub]);
                        assert!(lats[2 * 5 + i_sub] < 0.0);
                    } else {
                        assert!(lats[i_sub] > 0.0);
                        assert!(lats[2 * 5 + i_sub] < 0.0);
                    }
                    let (i_west, i_east) = if i_neg { (2, 4) } else { (0, 2) };
                    assert!(lons[j_zero_y * 5 + i_west] > 300.0);
                    assert!(
                        lons[j_zero_y * 5 + i_east] > 9.5 && lons[j_zero_y * 5 + i_east] < 90.0
                    );
                }
            }
        }
    }

    #[test]
    fn transverse_mercator_matches_eccodes_bytes_and_pyproj_latlons() {
        let ec_s3 = hex_to_bytes(
            "000000540300000000090000000c09ffffffffffffffffffffffffffffff\
             000000030000000302ebae40801e8480303f7fe5de02625a008098968000\
             0007a1200007a12001f501f90011c4a10204443900028261",
        );
        let parsed = parse_transverse_mercator(&ec_s3).unwrap();
        assert_eq!(parsed.ni, 3);
        assert_eq!(parsed.nj, 3);
        assert!((parsed.lat0 - 49.0).abs() < 1e-12);
        assert!((parsed.lon0 - (-2.0)).abs() < 1e-12);
        assert!((parsed.false_easting - 400_000.0).abs() < 1e-6);
        assert!((parsed.false_northing - (-100_000.0)).abs() < 1e-6);
        assert!((parsed.di_metres - 5000.0).abs() < 1e-6);
        assert!((parsed.dj_metres - 5000.0).abs() < 1e-6);

        let rebuilt = build_transverse_mercator_section3(&parsed).unwrap();
        assert_eq!(rebuilt, ec_s3);

        let (lats, lons) = parsed.latlons().unwrap();
        let ref_lats = [
            50.00000000923906,
            50.00058031361023,
            50.001118677502895,
            49.95503256131549,
            49.95561194760591,
            49.95614945975082,
            49.91006475144951,
            49.91064322135872,
            49.911179883332686,
        ];
        let ref_lons = [
            356.999999976643,
            357.06976420952,
            357.1395306327307,
            357.00093162802676,
            357.0706308886304,
            357.1403323323951,
            357.00186093264966,
            357.0714953845743,
            357.14113201251973,
        ];
        assert_close_slice(&lats, &ref_lats, 1e-10, "tmerc_lats");
        assert_close_lons(&lons, &ref_lons, 1e-10, "tmerc_lons");
    }

    #[test]
    fn unstructured_grid_roundtrip_and_uuid_hex() {
        let ec_s3 =
            hex_to_bytes("000000230300002d000000000065060000180100000000000000000000000000000000");
        let parsed = parse_unstructured_grid(&ec_s3).unwrap();
        assert_eq!(parsed.number_of_points, 2_949_120);
        assert_eq!(parsed.shape_of_the_earth, 6);
        assert_eq!(parsed.number_of_grid_used, 24);
        assert_eq!(parsed.number_of_grid_in_reference, 1);
        assert_eq!(build_unstructured_grid_section3(&parsed).unwrap(), ec_s3);

        let uuid = parse_uuid_hex("00112233-4455-6677-8899-aabbccddeeff").unwrap();
        let grid = UnstructuredGrid {
            number_of_points: 1024,
            shape_of_the_earth: 6,
            number_of_grid_used: 26,
            number_of_grid_in_reference: 1,
            uuid,
        };
        assert_eq!(grid.uuid_hex(), "00112233445566778899aabbccddeeff");
        assert_eq!(
            grid.uuid_hyphenated(),
            "00112233-4455-6677-8899-aabbccddeeff"
        );
        let built = build_unstructured_grid_section3(&grid).unwrap();
        assert_eq!(built.len(), 35);
        assert_eq!(parse_unstructured_grid(&built).unwrap(), grid);

        for val in [0u32, 65_535, 70_000, 16_777_215] {
            let g24 = UnstructuredGrid {
                number_of_points: 1024,
                shape_of_the_earth: 6,
                number_of_grid_used: val,
                number_of_grid_in_reference: 1,
                uuid,
            };
            let s3_24 = build_unstructured_grid_section3(&g24).unwrap();
            assert_eq!(s3_24[15..18], val.to_be_bytes()[1..4]);
            assert_eq!(parse_unstructured_grid(&s3_24).unwrap(), g24);
        }

        let err = build_unstructured_grid_section3(&UnstructuredGrid {
            number_of_points: 1024,
            shape_of_the_earth: 6,
            number_of_grid_used: 16_777_216,
            number_of_grid_in_reference: 1,
            uuid,
        })
        .unwrap_err();
        assert!(matches!(err, EncodeError::InvalidParameter { .. }));
    }

    #[test]
    fn rotated_gg_and_stretched_gg_match_eccodes_2_50() {
        let rot_s3 = hex_to_bytes(
            "000000540300000000100000002900ffffffffffffffffffffffffffffff\
             000000040000000400000000ffffffff038b0cb80000000030838b0cb81017df80\
             055d4a800000000200855d4a800000000000000000",
        );
        let rot_parsed = parse_stretched_rotated(&rot_s3).unwrap();
        assert_eq!(rot_parsed.kind, StretchedRotatedKind::RotatedGg);
        assert_eq!(
            build_stretched_rotated_section3(&rot_parsed).unwrap(),
            rot_s3
        );
        let (rlats, rlons) = rot_parsed.latlons().unwrap();

        let ec_lats = [
            59.44440828916676,
            59.44440828916676,
            59.44440828916676,
            59.44440828916676,
            19.875719147440904,
            19.875719147440904,
            19.875719147440904,
            19.875719147440904,
            -19.875719147440904,
            -19.875719147440904,
            -19.875719147440904,
            -19.875719147440904,
            -59.44440828916676,
            -59.44440828916676,
            -59.44440828916676,
            -59.44440828916676,
        ];
        let ec_lons = [
            0.0, 90.0, 180.0, 270.0, 0.0, 90.0, 180.0, 270.0, 0.0, 90.0, 180.0, 270.0, 0.0, 90.0,
            180.0, 270.0,
        ];
        assert_close_slice(&rlats, &ec_lats, 1e-12, "rotated_gg_lats");
        assert_close_lons(&rlons, &ec_lons, 1e-12, "rotated_gg_lons");

        let str_s3 = hex_to_bytes(
            "000000540300000000100000002a00ffffffffffffffffffffffffffffff\
             000000040000000400000000ffffffff038b0cb80000000030838b0cb81017df80\
             055d4a800000000200055d4a8000000000000f4240",
        );
        let str_parsed = parse_stretched_rotated(&str_s3).unwrap();
        assert_eq!(str_parsed.kind, StretchedRotatedKind::StretchedGg);
        assert_eq!(
            build_stretched_rotated_section3(&str_parsed).unwrap(),
            str_s3
        );
        let (slats, slons) = str_parsed.latlons().unwrap();
        assert_close_slice(&slats, &ec_lats, 1e-12, "stretched_gg_lats");
        assert_close_lons(&slons, &ec_lons, 1e-12, "stretched_gg_lons");
    }

    #[test]
    fn stretched_rotated_ll_matches_eccodes_and_schmidt_properties() {
        let s3 = hex_to_bytes(
            "000000600300000000100000000300ffffffffffffffffffffffffffffff\
             000000040000000400000000ffffffff0393870000000000300000000001c9c380\
             0098968001312d000082160ec000e4e1c041480000055d4a8000000000000f4240",
        );
        let parsed = parse_stretched_rotated(&s3).unwrap();
        assert_eq!(parsed.kind, StretchedRotatedKind::StretchedRotatedLl);
        assert_eq!(build_stretched_rotated_section3(&parsed).unwrap(), s3);

        let (lats, lons) = parsed.latlons().unwrap();
        let ec_lats = [
            65.0, 64.169296, 61.836868, 58.368092, 85.0, 80.631376, 73.405784, 65.800644, 75.0,
            72.59832, 66.8537, 59.632292, 55.0, 53.77546, 50.331544, 45.186644,
        ];
        let ec_lons = [
            -177.5,
            -188.994208,
            161.257136,
            154.031168,
            -177.5,
            127.69832,
            115.95068,
            113.368688,
            2.5,
            35.566592,
            57.348136,
            70.838528,
            2.5,
            19.588302,
            34.897688,
            47.687868,
        ];
        assert_close_slice(&lats, &ec_lats, 1e-10, "sr_ll_lats");
        assert_close_lons(&lons, &ec_lons, 1e-10, "sr_ll_lons");

        // Verify Schmidt stretching with c=2.4 concentrates points toward stretching pole
        assert!((schmidt_stretch_lat(90.0, 2.4) - 90.0).abs() < 1e-12);
        assert!((schmidt_stretch_lat(-90.0, 2.4) + 90.0).abs() < 1e-12);
        let eq_shifted = schmidt_stretch_lat(0.0, 2.4);
        assert!(eq_shifted > 40.0 && eq_shifted < 50.0);
        // Round-trip inverse: stretch(lat, c) followed by stretch(lat_s, 1/c) == lat
        let back = schmidt_stretch_lat(eq_shifted, 1.0 / 2.4);
        assert!(back.abs() < 1e-12);

        // Verify reduced stretched_rotated_gg (3.43) with pl round-trip
        let mut rgg = StretchedRotatedGrid {
            kind: StretchedRotatedKind::StretchedRotatedGg,
            ni: None,
            nj: 4,
            n: Some(2),
            pl: Some(vec![4, 8, 8, 4]),
            lat_first: 59.444408,
            lon_first: 0.0,
            lat_last: -59.444408,
            lon_last: 315.0,
            di: None,
            dj: None,
            lat_south_pole: -35.0,
            lon_south_pole: 15.0,
            angle_of_rotation: 5.0,
            lat_stretching_pole: 46.5,
            lon_stretching_pole: 2.6,
            stretching_factor: 2.4,
            earth: EarthShape::default(),
            scanning: ScanningMode::default(),
            res_flags: 0x00,
        };
        let rgg_s3 = build_stretched_rotated_section3(&rgg).unwrap();
        let rgg_parsed = parse_stretched_rotated(&rgg_s3).unwrap();
        assert_eq!(rgg_parsed.pl.as_deref(), Some(&[4, 8, 8, 4][..]));
        let (rlats, rlons) = rgg_parsed.latlons().unwrap();
        assert_eq!(rlats.len(), 24);
        assert_eq!(rlons.len(), 24);

        // Verify StretchedRotatedGrid with pl respects j_scans_positively + i_scans_negatively
        let mut rgg_sn_ew = rgg.clone();
        rgg_sn_ew.kind = StretchedRotatedKind::RotatedGg;
        rgg_sn_ew.stretching_factor = 1.0;
        rgg_sn_ew.lat_south_pole = -90.0;
        rgg_sn_ew.lon_south_pole = 0.0;
        rgg_sn_ew.angle_of_rotation = 0.0;
        rgg_sn_ew.lat_first = -59.444408;
        rgg_sn_ew.lat_last = 59.444408;
        rgg_sn_ew.lon_first = 315.0;
        rgg_sn_ew.lon_last = 0.0;
        rgg_sn_ew.scanning = ScanningMode {
            i_scans_negatively: true,
            j_scans_positively: true,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let (sn_lats, sn_lons) = rgg_sn_ew.latlons().unwrap();
        assert_eq!(sn_lats.len(), 24);
        assert!((sn_lats[0] - (-59.444408)).abs() < 1e-4);
        assert!((sn_lats[23] - 59.444408).abs() < 1e-4);
        assert!((sn_lons[0] - 270.0).abs() < 1e-9);
        assert!((sn_lons[3] - 0.0).abs() < 1e-9);
        // Also check kind=StretchedLl (3.2) unified dispatch
        rgg.kind = StretchedRotatedKind::StretchedLl;
        rgg.ni = Some(4);
        rgg.pl = None;
        rgg.n = None;
        rgg.lat_first = 60.0;
        rgg.lat_last = 0.0;
        rgg.lon_last = 30.0;
        let s3_2 = build_projection_section3(&ProjectionGrid::StretchedRotated(rgg)).unwrap();
        assert!(matches!(
            parse_projection_section3(&s3_2).unwrap(),
            ProjectionGrid::StretchedRotated(_)
        ));
    }

    #[test]
    fn unified_dispatch_roundtrips_all_templates() {
        let laea_s3 = hex_to_bytes(
            "000000400300000000090000008c06ffffffffffffffffffffffffffffff\
             000000030000000302dc6c00004c4b40031975000098968030017d7840017d784000",
        );
        let g = parse_projection_section3(&laea_s3).unwrap();
        assert_eq!(build_projection_section3(&g).unwrap(), laea_s3);
        let (lats, lons) = projection_latlons(&g).unwrap();
        assert_eq!(lats.len(), 9);
        assert_eq!(lons.len(), 9);

        let unstr_s3 =
            hex_to_bytes("000000230300002d000000000065060000180100000000000000000000000000000000");
        let gu = parse_projection_section3(&unstr_s3).unwrap();
        assert_eq!(build_projection_section3(&gu).unwrap(), unstr_s3);
        assert!(projection_latlons(&gu).is_err());
    }

    #[test]
    fn stretched_rotated_negative_lon_south_pole_uses_unsigned_wmo_encoding() {
        for (kind, gdt_expected) in [
            (StretchedRotatedKind::StretchedRotatedLl, 3u16),
            (StretchedRotatedKind::RotatedGg, 41u16),
            (StretchedRotatedKind::StretchedRotatedGg, 43u16),
        ] {
            for (neg_lon, expected_deg) in [(-10.0_f64, 350.0_f64), (-175.25_f64, 184.75_f64)] {
                let grid = StretchedRotatedGrid {
                    kind,
                    ni: Some(4),
                    nj: 4,
                    n: kind.is_gaussian().then_some(2),
                    pl: None,
                    lat_first: if kind.is_gaussian() { 59.444408 } else { 30.0 },
                    lon_first: 0.0,
                    lat_last: if kind.is_gaussian() { -59.444408 } else { 0.0 },
                    lon_last: if kind.is_gaussian() { 270.0 } else { 30.0 },
                    di: Some(if kind.is_gaussian() { 90.0 } else { 10.0 }),
                    dj: (!kind.is_gaussian()).then_some(10.0),
                    lat_south_pole: -35.0,
                    lon_south_pole: neg_lon,
                    angle_of_rotation: 0.0,
                    lat_stretching_pole: 90.0,
                    lon_stretching_pole: 0.0,
                    stretching_factor: 1.0,
                    earth: EarthShape::default(),
                    scanning: ScanningMode::default(),
                    res_flags: 0x30,
                };
                let s3 = build_stretched_rotated_section3(&grid).unwrap();
                assert_eq!(u16_be(&s3[12..14]), gdt_expected);
                assert_eq!(
                    u32_be(&s3[76..80]),
                    (expected_deg * 1_000_000.0).round() as u32
                );
                let parsed = parse_stretched_rotated(&s3).unwrap();
                assert!((parsed.lon_south_pole - expected_deg).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn schmidt_stretch_non_polar_continuity_fixed_point_and_inversion() {
        let lat_p = 45.0;
        let lon_p = 10.0;

        // 1. Fixed point and continuity at c -> 1+
        let (fp_lat, fp_lon) = schmidt_stretch_point(lat_p, lon_p, 2.4, lat_p, lon_p);
        assert!((fp_lat - lat_p).abs() < 1e-12);
        assert!((fp_lon - lon_p).abs() < 1e-12);

        let (c1_lat, c1_lon) = schmidt_stretch_point(0.0, 0.0, 1.0 + 1.0e-6, lat_p, lon_p);
        assert!(c1_lat.abs() < 1e-4, "discontinuity at c->1+: {c1_lat}");
        assert!(c1_lon.abs() < 1e-4, "discontinuity at c->1+: {c1_lon}");

        // 2. Exact round-trip inversion T_{1/c}(T_c(x)) == x
        for (lat, lon) in [(0.0, 0.0), (-25.0, 120.0), (65.0, -70.0), (lat_p, lon_p)] {
            let (slat, slon) = schmidt_stretch_point(lat, lon, 2.4, lat_p, lon_p);
            let (blat, blon) = schmidt_stretch_point(slat, slon, 1.0 / 2.4, lat_p, lon_p);
            assert!((blat - lat).abs() < 1e-12);
            let dlon = ((blon - lon + 540.0) % 360.0) - 180.0;
            assert!(dlon.abs() < 1e-12);
        }

        // 3. Continuity, fixed-point / non-double-rotation, and inversion on 3.2, 3.3, 3.42, 3.43
        for kind in [
            StretchedRotatedKind::StretchedLl,
            StretchedRotatedKind::StretchedRotatedLl,
            StretchedRotatedKind::StretchedGg,
            StretchedRotatedKind::StretchedRotatedGg,
        ] {
            let make_grid = |c: f64| StretchedRotatedGrid {
                kind,
                ni: Some(4),
                nj: 4,
                n: kind.is_gaussian().then_some(2),
                pl: None,
                lat_first: if kind.is_gaussian() { 59.444408 } else { 30.0 },
                lon_first: 0.0,
                lat_last: if kind.is_gaussian() {
                    -59.444408
                } else {
                    -30.0
                },
                lon_last: if kind.is_gaussian() { 270.0 } else { 60.0 },
                di: Some(if kind.is_gaussian() { 90.0 } else { 20.0 }),
                dj: (!kind.is_gaussian()).then_some(20.0),
                lat_south_pole: -35.0,
                lon_south_pole: 15.0,
                angle_of_rotation: 5.0,
                lat_stretching_pole: 45.0,
                lon_stretching_pole: 10.0,
                stretching_factor: c,
                earth: EarthShape::default(),
                scanning: ScanningMode::default(),
                res_flags: 0x30,
            };
            let (lats_1, lons_1) = make_grid(1.0).latlons().unwrap();
            let (lats_eps, lons_eps) = make_grid(1.0 + 1.0e-6).latlons().unwrap();
            for ((&la1, &lo1), (&lae, &loe)) in lats_1
                .iter()
                .zip(lons_1.iter())
                .zip(lats_eps.iter().zip(lons_eps.iter()))
            {
                assert!((lae - la1).abs() < 1e-4);
                let dlon = (loe - lo1).rem_euclid(360.0);
                let dlon = if dlon > 180.0 { dlon - 360.0 } else { dlon };
                let cos_lat = (la1 * DEG2RAD).cos();
                assert!(
                    (dlon * cos_lat).abs() < 1e-4,
                    "discontinuity at lat={la1}, lon={lo1}: ({lae}, {loe}), dlon={dlon}"
                );
            }

            let c = 2.4;
            let (lats_c, lons_c) = make_grid(c).latlons().unwrap();
            for (k, (&lac, &loc)) in lats_c.iter().zip(lons_c.iter()).enumerate() {
                let (blat, blon) = schmidt_stretch_point(lac, loc, 1.0 / c, 45.0, 10.0);
                assert!((blat - lats_1[k]).abs() < 1e-12);
                let dlon = ((blon - lons_1[k] + 540.0) % 360.0) - 180.0;
                assert!(dlon.abs() < 1e-12);
            }
        }
    }

    #[test]
    fn transverse_mercator_missing_di_dj_uses_endpoint_fallback() {
        let mut s3 = hex_to_bytes(
            "000000540300000000090000000c09ffffffffffffffffffffffffffffff\
             000000030000000302ebae40801e8480303f7fe5de02625a008098968000\
             0007a1200007a12001f501f90011c4a10204443900028261",
        );
        let ref_grid = parse_transverse_mercator(&s3).unwrap();
        let (ref_lats, ref_lons) = ref_grid.latlons().unwrap();
        // Clear res_flags increment-given bits (0x30) and set Di/Dj to 0xffff_ffff
        s3[46] &= !0x30;
        s3[60..68].copy_from_slice(&[0xff; 8]);
        let parsed = parse_transverse_mercator(&s3).unwrap();
        assert_eq!(parsed.di_metres, 0.0);
        assert_eq!(parsed.dj_metres, 0.0);
        let (lats, lons) = parsed.latlons().unwrap();
        assert_close_slice(&lats, &ref_lats, 1e-6, "tm_missing_di_dj_lats");
        assert_close_lons(&lons, &ref_lons, 1e-6, "tm_missing_di_dj_lons");
    }

    #[test]
    fn space_view_latlons_keeps_row_major_with_j_consecutive() {
        for orientation in [0.0_f64, 15.0_f64] {
            let mut grid = SpaceViewGrid {
                nx: 4,
                ny: 3,
                lap: 0.0,
                lop: 0.0,
                dx: 4,
                dy: 4,
                xp: 1.5,
                yp: 1.0,
                orientation,
                nr: 6.6107,
                xo: 0,
                yo: 0,
                earth: EarthShape::default(),
                scanning: ScanningMode::from_bytes(0, 0x00),
                res_flags: 0x30,
            };
            let (rm_lats, rm_lons) = grid.latlons().unwrap();
            grid.scanning.j_points_are_consecutive = true;
            let (jc_lats, jc_lons) = grid.latlons().unwrap();
            assert_eq!(jc_lats.len(), rm_lats.len());
            for k in 0..rm_lats.len() {
                assert_eq!(jc_lats[k].to_bits(), rm_lats[k].to_bits());
                assert_eq!(jc_lons[k].to_bits(), rm_lons[k].to_bits());
            }
        }
    }

    #[test]
    fn non_space_view_projections_respect_j_points_are_consecutive() {
        fn assert_transposed(
            nx: usize,
            ny: usize,
            rm: &(Vec<f64>, Vec<f64>),
            cm: &(Vec<f64>, Vec<f64>),
            tag: &str,
        ) {
            assert_eq!(rm.0.len(), nx * ny, "{tag} rm len");
            assert_eq!(cm.0.len(), nx * ny, "{tag} cm len");
            for j in 0..ny {
                for i in 0..nx {
                    let rm_idx = j * nx + i;
                    let cm_idx = i * ny + j;
                    assert_eq!(
                        cm.0[cm_idx].to_bits(),
                        rm.0[rm_idx].to_bits(),
                        "{tag} lat ({i},{j})"
                    );
                    assert_eq!(
                        cm.1[cm_idx].to_bits(),
                        rm.1[rm_idx].to_bits(),
                        "{tag} lon ({i},{j})"
                    );
                }
            }
        }

        // 1. LAEA spherical & oblate
        for earth in [
            EarthShape::Sphere {
                shape_code: 6,
                radius_m: 6_371_229.0,
            },
            EarthShape::Oblate {
                shape_code: 4,
                major_m: 6_378_137.0,
                minor_m: 6_356_752.314,
            },
        ] {
            let mut g = LambertAzimuthalEqualAreaGrid {
                nx: 4,
                ny: 3,
                lat_first: 45.0,
                lon_first: 5.0,
                standard_parallel: 52.0,
                central_longitude: 10.0,
                dx_metres: 50_000.0,
                dy_metres: 50_000.0,
                earth,
                scanning: ScanningMode::from_bytes(0, 0x00),
                res_flags: 0x30,
            };
            let rm = g.latlons().unwrap();
            g.scanning.j_points_are_consecutive = true;
            let cm = g.latlons().unwrap();
            assert_transposed(4, 3, &rm, &cm, "laea");
        }

        // 2. Albers
        {
            let mut g = AlbersGrid {
                nx: 4,
                ny: 3,
                lat_first: 35.0,
                lon_first: 250.0,
                lad: 40.0,
                lov: 260.0,
                latin1: 30.0,
                latin2: 60.0,
                dx_metres: 50_000.0,
                dy_metres: 50_000.0,
                projection_centre_flag: 0,
                lat_south_pole: 0.0,
                lon_south_pole: 0.0,
                earth: EarthShape::Oblate {
                    shape_code: 4,
                    major_m: 6_378_137.0,
                    minor_m: 6_356_752.314,
                },
                scanning: ScanningMode::from_bytes(0, 0x00),
                res_flags: 0x30,
            };
            let rm = g.latlons().unwrap();
            g.scanning.j_points_are_consecutive = true;
            let cm = g.latlons().unwrap();
            assert_transposed(4, 3, &rm, &cm, "albers");
        }

        // 3. Transverse Mercator spherical & oblate
        for earth in [
            EarthShape::Sphere {
                shape_code: 6,
                radius_m: 6_371_229.0,
            },
            EarthShape::Oblate {
                shape_code: 4,
                major_m: 6_378_137.0,
                minor_m: 6_356_752.314,
            },
        ] {
            let mut g = TransverseMercatorGrid {
                ni: 4,
                nj: 3,
                lat0: 49.0,
                lon0: -2.0,
                scale_factor: 0.9996012717,
                false_easting: 400_000.0,
                false_northing: -100_000.0,
                di_metres: 5000.0,
                dj_metres: 5000.0,
                x1: 200_000.0,
                y1: 10_000.0,
                x2: 215_000.0,
                y2: 20_000.0,
                earth,
                scanning: ScanningMode::from_bytes(0, 0x00),
                res_flags: 0x30,
            };
            let rm = g.latlons().unwrap();
            g.scanning.j_points_are_consecutive = true;
            let cm = g.latlons().unwrap();
            assert_transposed(4, 3, &rm, &cm, "tmerc");
        }

        // 4. StretchedRotated (both rotated and unrotated branches)
        for (kind, lat_sp, lon_sp, angle) in [
            (StretchedRotatedKind::StretchedLl, -90.0, 0.0, 0.0),
            (StretchedRotatedKind::StretchedRotatedLl, -35.0, 10.0, 15.0),
        ] {
            let mut g = StretchedRotatedGrid {
                kind,
                ni: Some(4),
                nj: 3,
                n: None,
                pl: None,
                lat_first: -10.0,
                lon_first: 0.0,
                lat_last: 10.0,
                lon_last: 30.0,
                di: Some(10.0),
                dj: Some(10.0),
                lat_south_pole: lat_sp,
                lon_south_pole: lon_sp,
                angle_of_rotation: angle,
                lat_stretching_pole: 90.0,
                lon_stretching_pole: 0.0,
                stretching_factor: 1.5,
                earth: EarthShape::default(),
                scanning: ScanningMode::from_bytes(0, 0x00),
                res_flags: 0x30,
            };
            let rm = g.latlons().unwrap();
            g.scanning.j_points_are_consecutive = true;
            let cm = g.latlons().unwrap();
            assert_transposed(4, 3, &rm, &cm, "stretched_rotated");
        }
    }

    #[test]
    fn earth_shape_codes_10_and_11_roundtrip() {
        let wgs_geomag = EarthShape::from_parts(10, None, None, None).unwrap();
        assert_eq!(
            wgs_geomag,
            EarthShape::Oblate {
                shape_code: 10,
                major_m: 6_378_137.0,
                minor_m: 6_356_752.314,
            }
        );

        let solar = EarthShape::from_parts(11, None, None, None).unwrap();
        assert_eq!(
            solar,
            EarthShape::Sphere {
                shape_code: 11,
                radius_m: 695_990_000.0,
            }
        );

        for expected in [wgs_geomag, solar] {
            let mut block = [0u8; 16];
            write_earth_shape_slice(&mut block, &expected).unwrap();
            assert_eq!(block[0], expected.shape_code());
            assert!(block[1..16].iter().all(|&b| b == 0xff));
            let decoded = parse_earth_shape_slice(&block).unwrap();
            assert_eq!(decoded, expected);
        }
    }
}
