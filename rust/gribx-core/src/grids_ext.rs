//! Extended GRIB2 Section 3 & GRIB1 Section 2 grid parsers, coordinate generators,
//! structured descriptor enrichment, and Section 3 encoders (Issues #22 & #25).
//!
//! Covers:
//! - Issue #22: `3.120` (`azimuth_range`), `3.100` (`triangular_grid`),
//!   `3.1000` (`cross_section`), `3.1100` (`Hovmoller`)
//! - Issue #25: `3.4`/`3.5` (`varres_ll`/`varres_rotated_ll`),
//!   `3.13`/`3.23`/`3.33` (LAM subdomains), `3.53` (`stretched_rotated_sh`),
//!   `3.61`–`3.63` (Bi-Fourier spectral LAM), `3.110` (`equatorial_azimuthal_equidistant`),
//!   `3.130` (`irregular_latlon`), `3.1200` (`time_section`), and GRIB1 legacy/local
//!   grids (`13`, `80`, `192.78`, `192.98`, `193.98`, `6` UTM, `7` simple_polyconic, `9` miller).

use std::f64::consts::PI;

use crate::bitstream::{
    f32_be, ibm_to_f64, signed2, signed3, signed4, u16_be, u24_be, u32_be, u64_be,
};
use crate::encode::packing::{encode_signed2, encode_signed4};
use crate::encode::sections::Grib2EncodeSpec;
use crate::error::{DecodeError, EncodeError};
use crate::grid::{gaussian_latitudes, GridInfo};
use crate::projections::{
    parse_earth_shape, parse_earth_shape_slice, write_earth_shape, write_earth_shape_slice,
    EarthShape, ScanningMode,
};

const DEG2RAD: f64 = PI / 180.0;
const RAD2DEG: f64 = 180.0 / PI;
const EPS: f64 = 1.0e-10;

// ============================================================================
// Shared Geometry & Encoding Helpers
// ============================================================================

#[inline]
fn normalise_lon_deg(mut lon: f64) -> f64 {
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
fn angle_scale(basic_angle: u32, subdiv: u32) -> (f64, f64) {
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
    (mul / div, div / mul)
}

#[inline]
fn deg_micro_i64(deg: f64, name: &str) -> Result<i64, EncodeError> {
    if !deg.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!("non-finite {name}: {deg}"),
        });
    }
    Ok((deg * 1_000_000.0).round() as i64)
}

#[inline]
fn lon_micro_u32(deg: f64, name: &str) -> Result<u32, EncodeError> {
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
fn metres_to_mm_u32(m: f64, name: &str) -> Result<u32, EncodeError> {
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

#[inline]
fn metres_to_u32(m: f64, name: &str) -> Result<u32, EncodeError> {
    if !m.is_finite() || m < 0.0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("{name} ({m}) must be finite and non-negative"),
        });
    }
    let rounded = m.round();
    if rounded > u32::MAX as f64 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("{name} ({m} m) overflows u32"),
        });
    }
    Ok(rounded as u32)
}

#[inline]
fn checked_mul_u32(a: u32, b: u32, label: &str) -> Result<usize, DecodeError> {
    (a as usize)
        .checked_mul(b as usize)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: format!("{label}: dimensions {a}x{b} overflow usize"),
        })
}

#[inline]
fn checked_mul_encode(a: u32, b: u32, label: &str) -> Result<usize, EncodeError> {
    (a as usize)
        .checked_mul(b as usize)
        .ok_or_else(|| EncodeError::InvalidParameter {
            msg: format!("{label}: dimensions {a}x{b} overflow usize"),
        })
}

#[inline]
fn init_sec3(len: usize, num_points: u32, gdt: u16) -> Vec<u8> {
    let mut s3 = vec![0u8; len];
    s3[0..4].copy_from_slice(&(len as u32).to_be_bytes());
    s3[4] = 3;
    s3[6..10].copy_from_slice(&num_points.to_be_bytes());
    s3[12..14].copy_from_slice(&gdt.to_be_bytes());
    s3
}

// ============================================================================
// Port of ecCodes `unrotate` (`grib_geography.cc:279-330`) for rotated lat/lon.
#[inline]
pub(crate) fn unrotate_latlon_point(
    inlat: f64,
    inlon: f64,
    angle_of_rot: f64,
    south_pole_lat: f64,
    south_pole_lon: f64,
) -> (f64, f64) {
    let latr = inlat * DEG2RAD;
    let lonr = inlon * DEG2RAD;
    let xd = lonr.cos() * latr.cos();
    let yd = lonr.sin() * latr.cos();
    let zd = latr.sin();

    let t = -(90.0 + south_pole_lat);
    let o = -south_pole_lon;

    let (sin_t, cos_t) = (DEG2RAD * t).sin_cos();
    let (sin_o, cos_o) = (DEG2RAD * o).sin_cos();

    let x = cos_t * cos_o * xd + sin_o * yd + sin_t * cos_o * zd;
    let y = -cos_t * sin_o * xd + cos_o * yd - sin_t * sin_o * zd;
    let z = (-sin_t * xd + cos_t * zd).clamp(-1.0, 1.0);

    let ret_lat = z.asin() * RAD2DEG;
    let ret_lon = y.atan2(x) * RAD2DEG;

    let rounded_lat = ((ret_lat * 1_000_000.0) as f32).round() as f64 / 1_000_000.0;
    let rounded_lon = ((ret_lon * 1_000_000.0) as f32).round() as f64 / 1_000_000.0 - angle_of_rot;
    (rounded_lat, rounded_lon)
}

/// Interpolate `n` geographic points along a rhumb or great-circle line from
/// `(lat1, lon1)` to `(lat2, lon2)` (degrees).
fn interpolate_horizontal_line(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    n: usize,
    line_type: u8,
) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if n == 1 {
        return Ok((vec![lat1], vec![normalise_lon_deg(lon1)]));
    }
    let mut lats = Vec::with_capacity(n);
    let mut lons = Vec::with_capacity(n);

    if line_type == 1 {
        // Great-circle spherical linear interpolation (slerp)
        let p1 = lat1 * DEG2RAD;
        let l1 = lon1 * DEG2RAD;
        let p2 = lat2 * DEG2RAD;
        let l2 = lon2 * DEG2RAD;
        let (sp1, cp1) = p1.sin_cos();
        let (sl1, cl1) = l1.sin_cos();
        let (sp2, cp2) = p2.sin_cos();
        let (sl2, cl2) = l2.sin_cos();
        let v1 = [cp1 * cl1, cp1 * sl1, sp1];
        let v2 = [cp2 * cl2, cp2 * sl2, sp2];
        let dot = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]).clamp(-1.0, 1.0);
        let omega = dot.acos();
        let sin_omega = omega.sin();
        let is_antipodal = dot <= -1.0 + 1e-12;
        let perp_u = if is_antipodal {
            let trial = if v1[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let proj = trial[0] * v1[0] + trial[1] * v1[1] + trial[2] * v1[2];
            let raw_u = [
                trial[0] - proj * v1[0],
                trial[1] - proj * v1[1],
                trial[2] - proj * v1[2],
            ];
            let unorm = (raw_u[0] * raw_u[0] + raw_u[1] * raw_u[1] + raw_u[2] * raw_u[2]).sqrt();
            [raw_u[0] / unorm, raw_u[1] / unorm, raw_u[2] / unorm]
        } else {
            [0.0, 0.0, 0.0]
        };

        for idx in 0..n {
            let f = (idx as f64) / ((n - 1) as f64);
            let v = if is_antipodal {
                let (sa, ca) = (f * std::f64::consts::PI).sin_cos();
                [
                    v1[0] * ca + perp_u[0] * sa,
                    v1[1] * ca + perp_u[1] * sa,
                    v1[2] * ca + perp_u[2] * sa,
                ]
            } else if sin_omega.abs() < 1e-12 {
                let raw = [
                    v1[0] * (1.0 - f) + v2[0] * f,
                    v1[1] * (1.0 - f) + v2[1] * f,
                    v1[2] * (1.0 - f) + v2[2] * f,
                ];
                let norm = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
                [raw[0] / norm, raw[1] / norm, raw[2] / norm]
            } else {
                let w1 = ((1.0 - f) * omega).sin() / sin_omega;
                let w2 = (f * omega).sin() / sin_omega;
                [
                    v1[0] * w1 + v2[0] * w2,
                    v1[1] * w1 + v2[1] * w2,
                    v1[2] * w1 + v2[2] * w2,
                ]
            };
            lats.push(v[2].clamp(-1.0, 1.0).asin() * RAD2DEG);
            lons.push(normalise_lon_deg(v[1].atan2(v[0]) * RAD2DEG));
        }
    } else {
        // Rhumb / loxodrome interpolation in Mercator isometric latitude, shortest longitudinal span
        let mut dlon = lon2 - lon1;
        while dlon > 180.0 {
            dlon -= 360.0;
        }
        while dlon < -180.0 {
            dlon += 360.0;
        }
        let dlat = lat2 - lat1;
        let use_mercator_loxodrome =
            dlat.abs() > 1e-12 && lat1.abs() < 90.0 - 1e-12 && lat2.abs() < 90.0 - 1e-12;
        if use_mercator_loxodrome {
            let iso_lat = |lat_deg: f64| -> f64 {
                (std::f64::consts::FRAC_PI_4 + 0.5 * lat_deg * DEG2RAD)
                    .tan()
                    .ln()
            };
            let psi1 = iso_lat(lat1);
            let dpsi = iso_lat(lat2) - psi1;
            for idx in 0..n {
                let f = (idx as f64) / ((n - 1) as f64);
                let lat = lat1 + f * dlat;
                let lon = if idx == 0 {
                    lon1
                } else if idx == n - 1 {
                    lon1 + dlon
                } else {
                    let psi = iso_lat(lat);
                    lon1 + dlon * ((psi - psi1) / dpsi)
                };
                lats.push(lat);
                lons.push(normalise_lon_deg(lon));
            }
        } else {
            for idx in 0..n {
                let f = (idx as f64) / ((n - 1) as f64);
                lats.push(lat1 + f * dlat);
                lons.push(normalise_lon_deg(lon1 + f * dlon));
            }
        }
    }
    Ok((lats, lons))
}

/// Evaluate vertical coordinate values from WMO Code Table 3.21 (`0` explicit, `1` linear, `11` geometric).
fn expand_vertical_coords(nv: u16, mode: u8, coeffs: &[f32]) -> Vec<f64> {
    let n = nv as usize;
    if n == 0 {
        return Vec::new();
    }
    match mode {
        0 => coeffs.iter().take(n).map(|&v| v as f64).collect(),
        1 if coeffs.len() >= 2 => {
            let c1 = coeffs[0] as f64;
            let c2 = coeffs[1] as f64;
            (0..n).map(|i| c1 + (i as f64) * c2).collect()
        }
        11 if coeffs.len() >= 2 => {
            let c1 = coeffs[0] as f64;
            let c2 = coeffs[1] as f64;
            let mut out = Vec::with_capacity(n);
            let mut cur = c1;
            for _ in 0..n {
                out.push(cur);
                cur *= c2;
            }
            out
        }
        _ => coeffs.iter().take(n).map(|&v| v as f64).collect(),
    }
}

// ============================================================================
// 1. GDT 3.120: Azimuth-Range Radar Polar Scan
// ============================================================================

/// One radial entry in GRIB2 GDT `3.120` (`azimuth_range`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadarRadial {
    /// Starting azimuth in tenths of degree (`signed[2]`, clockwise from North).
    pub starting_azimuth_raw: i16,
    /// Azimuthal width in hundredths of degree (`signed[2]`, + clockwise, - counterclockwise).
    pub azimuthal_width_raw: i16,
    pub starting_azimuth_deg: f64,
    pub azimuthal_width_deg: f64,
    pub center_azimuth_deg: f64,
}

impl RadarRadial {
    /// Construct a radial from starting azimuth and azimuthal width in degrees.
    pub fn from_degrees(starting_azimuth_deg: f64, azimuthal_width_deg: f64) -> Self {
        let starting_azimuth_raw = (starting_azimuth_deg * 10.0).round() as i16;
        let azimuthal_width_raw = (azimuthal_width_deg * 100.0).round() as i16;
        let start_d = (starting_azimuth_raw as f64) * 0.1;
        let width_d = (azimuthal_width_raw as f64) * 0.01;
        Self {
            starting_azimuth_raw,
            azimuthal_width_raw,
            starting_azimuth_deg: start_d,
            azimuthal_width_deg: width_d,
            center_azimuth_deg: normalise_lon_deg(start_d + 0.5 * width_d),
        }
    }
}

/// GRIB2 GDT `3.120` (`azimuth_range`) radar polar scan definition.
#[derive(Debug, Clone, PartialEq)]
pub struct AzimuthRangeGrid {
    pub nb: u32,
    pub nr: u32,
    pub lat_centre: f64,
    pub lon_centre: f64,
    /// Bin spacing along radials in metres.
    pub dx_metres: f64,
    /// Offset from radar origin to inner bound of first bin in metres.
    pub dstart_metres: f64,
    pub scanning: ScanningMode,
    pub radials: Vec<RadarRadial>,
}

impl AzimuthRangeGrid {
    /// Range from radar centre to each bin midpoint in metres (length `Nb`).
    pub fn range_bins_m(&self) -> Vec<f64> {
        let nb = self.nb as usize;
        let mut ranges = Vec::with_capacity(nb);
        if self.scanning.i_scans_negatively {
            for b in (0..nb).rev() {
                ranges.push(self.dstart_metres + ((b as f64) + 0.5) * self.dx_metres);
            }
        } else {
            for b in 0..nb {
                ranges.push(self.dstart_metres + ((b as f64) + 0.5) * self.dx_metres);
            }
        }
        ranges
    }

    /// Center azimuth of each radial in degrees clockwise from true North (length `Nr`).
    pub fn azimuths_deg(&self) -> Vec<f64> {
        self.radials.iter().map(|r| r.center_azimuth_deg).collect()
    }

    /// Starting azimuth of each radial in degrees (length `Nr`).
    pub fn starting_azimuths_deg(&self) -> Vec<f64> {
        self.radials
            .iter()
            .map(|r| r.starting_azimuth_deg)
            .collect()
    }

    /// Azimuthal width of each radial in degrees (length `Nr`).
    pub fn azimuthal_widths_deg(&self) -> Vec<f64> {
        self.radials.iter().map(|r| r.azimuthal_width_deg).collect()
    }

    /// Compute 2D spherical `(latitudes, longitudes)` in degrees for all `Nr * Nb` bins.
    pub fn latlons(&self, earth_radius_m: f64) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
        let nb = self.nb as usize;
        let nr = self.nr as usize;
        let total = checked_mul_u32(self.nr, self.nb, "azimuth_range")?;
        if self.radials.len() != nr {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "azimuth_range radial count mismatch: expected {nr}, got {}",
                    self.radials.len()
                ),
            });
        }
        let r_earth = if earth_radius_m > 0.0 {
            earth_radius_m
        } else {
            6_367_470.0
        };
        let lat1 = self.lat_centre * DEG2RAD;
        let lon1 = self.lon_centre * DEG2RAD;
        let (sin_lat1, cos_lat1) = lat1.sin_cos();

        let ranges = self.range_bins_m();
        let deltas: Vec<(f64, f64)> = ranges.iter().map(|&r| (r / r_earth).sin_cos()).collect();
        let az_sc: Vec<(f64, f64)> = self
            .radials
            .iter()
            .map(|rad| (rad.center_azimuth_deg * DEG2RAD).sin_cos())
            .collect();

        let mut lats = Vec::with_capacity(total);
        let mut lons = Vec::with_capacity(total);

        let push_point = |lats: &mut Vec<f64>, lons: &mut Vec<f64>, r_idx: usize, b_idx: usize| {
            let (sin_d, cos_d) = deltas[b_idx];
            let (sin_az, cos_az) = az_sc[r_idx];
            let sin_lat2 = (sin_lat1 * cos_d + cos_lat1 * sin_d * cos_az).clamp(-1.0, 1.0);
            let lat2 = sin_lat2.asin();
            let lon2 = lon1 + (sin_az * sin_d * cos_lat1).atan2(cos_d - sin_lat1 * sin_lat2);
            lats.push(lat2 * RAD2DEG);
            lons.push(normalise_lon_deg(lon2 * RAD2DEG));
        };

        if self.scanning.j_points_are_consecutive {
            for b_idx in 0..nb {
                for r_idx in 0..nr {
                    push_point(&mut lats, &mut lons, r_idx, b_idx);
                }
            }
        } else {
            for r_idx in 0..nr {
                for b_idx in 0..nb {
                    push_point(&mut lats, &mut lons, r_idx, b_idx);
                }
            }
        }
        Ok((lats, lons))
    }
}

/// Parse GRIB2 Section 3 for GDT `3.120` (`azimuth_range`).
pub fn parse_azimuth_range(sec3: &[u8]) -> Result<AzimuthRangeGrid, DecodeError> {
    if sec3.len() < 39 {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.120 shorter than 39 bytes",
        });
    }
    let nb = u32_be(&sec3[14..18]);
    let nr = u32_be(&sec3[18..22]);
    let lat_centre = signed4(&sec3[22..26]) as f64 * 1.0e-6;
    let lon_centre = u32_be(&sec3[26..30]) as f64 * 1.0e-6;
    let dx_metres = u32_be(&sec3[30..34]) as f64;
    let dstart_metres = u32_be(&sec3[34..38]) as f64;
    let scanning = ScanningMode::from_bytes(0, sec3[38]);
    let nr_usize = nr as usize;
    let need = 39usize
        .checked_add(nr_usize.checked_mul(4).ok_or(DecodeError::InvalidData {
            msg: "GDT 3.120 numberOfRadials overflows".to_string(),
        })?)
        .ok_or(DecodeError::InvalidData {
            msg: "GDT 3.120 section length overflows".to_string(),
        })?;
    if sec3.len() < need {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.120 truncated inside radials table",
        });
    }

    let mut radials = Vec::with_capacity(nr_usize);
    for idx in 0..nr_usize {
        let off = 39 + idx * 4;
        let start_raw = signed2(&sec3[off..off + 2]) as i16;
        let width_raw = signed2(&sec3[off + 2..off + 4]) as i16;
        let start_deg = (start_raw as f64) * 0.1;
        let width_deg = (width_raw as f64) * 0.01;
        radials.push(RadarRadial {
            starting_azimuth_raw: start_raw,
            azimuthal_width_raw: width_raw,
            starting_azimuth_deg: start_deg,
            azimuthal_width_deg: width_deg,
            center_azimuth_deg: normalise_lon_deg(start_deg + 0.5 * width_deg),
        });
    }

    Ok(AzimuthRangeGrid {
        nb,
        nr,
        lat_centre,
        lon_centre,
        dx_metres,
        dstart_metres,
        scanning,
        radials,
    })
}

/// Build GRIB2 Section 3 bytes for GDT `3.120` (`azimuth_range`).
pub fn build_azimuth_range_section3(grid: &AzimuthRangeGrid) -> Result<Vec<u8>, EncodeError> {
    let nr = grid.nr as usize;
    if grid.radials.len() != nr {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "GDT 3.120 radials length ({}) != Nr ({})",
                grid.radials.len(),
                grid.nr
            ),
        });
    }
    let n_pts = checked_mul_encode(grid.nb, grid.nr, "azimuth_range")?;
    let n_pts_u32 = u32::try_from(n_pts).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("azimuth_range points {n_pts} overflows u32"),
    })?;
    let sec_len = 39 + nr * 4;
    let mut s3 = init_sec3(sec_len, n_pts_u32, 120);
    s3[14..18].copy_from_slice(&grid.nb.to_be_bytes());
    s3[18..22].copy_from_slice(&grid.nr.to_be_bytes());
    s3[22..26].copy_from_slice(&encode_signed4(deg_micro_i64(
        grid.lat_centre,
        "lat_centre",
    )?)?);
    s3[26..30].copy_from_slice(&lon_micro_u32(grid.lon_centre, "lon_centre")?.to_be_bytes());
    s3[30..34].copy_from_slice(&metres_to_u32(grid.dx_metres, "dx_metres")?.to_be_bytes());
    s3[34..38].copy_from_slice(&metres_to_u32(grid.dstart_metres, "dstart_metres")?.to_be_bytes());
    s3[38] = grid.scanning.to_scan_byte();
    for (idx, r) in grid.radials.iter().enumerate() {
        let off = 39 + idx * 4;
        s3[off..off + 2].copy_from_slice(&encode_signed2(r.starting_azimuth_raw as i64)?);
        s3[off + 2..off + 4].copy_from_slice(&encode_signed2(r.azimuthal_width_raw as i64)?);
    }
    Ok(s3)
}

// ============================================================================
// 2. GDT 3.100 & GRIB1 192.78: Triangular Icosahedral Grid
// ============================================================================

/// GRIB2 GDT `3.100` / GRIB1 `192.78` (`triangular_grid`) icosahedron definition.
#[derive(Debug, Clone, PartialEq)]
pub struct TriangularGrid {
    pub n2: u16,
    pub n3: u16,
    pub ni: u32,
    pub nd: u32,
    pub lat_pole: f64,
    pub lon_pole: f64,
    pub lon_first_diamond: f64,
    pub grid_point_position: u8,
    pub numbering_order_of_diamonds: u8,
    pub scanning_mode_for_one_diamond: u8,
    pub nt: u32,
}

impl TriangularGrid {
    /// Checked point count (`nd * (Ni + 1)^2` for vertices, `2 * nd * Ni^2` for centres).
    pub fn checked_expected_points(&self) -> Result<usize, DecodeError> {
        let ni = self.ni as usize;
        let nd = self.nd as usize;
        if ni == 0 || nd == 0 {
            return Err(DecodeError::InvalidData {
                msg: "triangular_grid requires Ni > 0 and nd > 0".to_string(),
            });
        }
        match self.grid_point_position {
            0 => {
                let side = ni.checked_add(1).ok_or_else(|| DecodeError::InvalidData {
                    msg: "triangular_grid Ni overflows usize".to_string(),
                })?;
                nd.checked_mul(side)
                    .and_then(|v| v.checked_mul(side))
                    .ok_or_else(|| DecodeError::InvalidData {
                        msg: "triangular_grid vertex count overflows usize".to_string(),
                    })
            }
            1 => nd
                .checked_mul(2)
                .and_then(|v| v.checked_mul(ni))
                .and_then(|v| v.checked_mul(ni))
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "triangular_grid centre count overflows usize".to_string(),
                }),
            other => Err(DecodeError::InvalidData {
                msg: format!(
                    "triangular_grid gridPointPosition={other} coordinate generation unsupported"
                ),
            }),
        }
    }

    /// Expected number of grid points (`nd * (Ni + 1)^2` for vertex grids or `2 * nd * Ni^2` for cell centres when `nt == 0`).
    pub fn effective_point_count(&self) -> usize {
        if self.nt > 0 {
            self.nt as usize
        } else if self.grid_point_position == 1 {
            let ni = self.ni as usize;
            (self.nd as usize)
                .checked_mul(2)
                .and_then(|v| v.checked_mul(ni))
                .and_then(|v| v.checked_mul(ni))
                .unwrap_or(usize::MAX)
        } else {
            (self.ni as usize)
                .checked_add(1)
                .and_then(|side| {
                    (self.nd as usize)
                        .checked_mul(side)
                        .and_then(|v| v.checked_mul(side))
                })
                .unwrap_or(usize::MAX)
        }
    }

    /// Compute spherical `(latitudes, longitudes)` in degrees for icosahedral diamond vertices
    /// (`grid_point_position == 0`) or sub-triangle centres (`grid_point_position == 1`).
    pub fn latlons(&self) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
        let ni = self.ni as usize;
        let nd = self.nd as usize;
        let expected_total = self.checked_expected_points()?;
        let side = ni + 1;
        let target_total = if self.nt > 0 {
            self.nt as usize
        } else {
            expected_total
        };

        if self.grid_point_position == 0 && target_total != expected_total {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "triangular_grid vertex count mismatch (nt={target_total}, expected {expected_total})"
                ),
            });
        }
        if self.grid_point_position == 1 && target_total != expected_total {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "triangular_grid centre count mismatch (nt={target_total}, expected {expected_total})"
                ),
            });
        }

        // Standard unit icosahedron vertices (pole along +z, first diamond centre line at 36 deg)
        let lat_ring = 0.5_f64.atan();
        let (sin_r, cos_r) = lat_ring.sin_cos();
        let sph_vec = |lat: f64, lon: f64| -> [f64; 3] {
            let (sl, cl) = lat.sin_cos();
            let (so, co) = lon.sin_cos();
            [cl * co, cl * so, sl]
        };
        let north_pole = [0.0, 0.0, 1.0];
        let south_pole = [0.0, 0.0, -1.0];
        let mut n_ring = [[0.0_f64; 3]; 5];
        let mut s_ring = [[0.0_f64; 3]; 5];
        for k in 0..5 {
            let lon_n = (k as f64) * 72.0 * DEG2RAD;
            let lon_s = ((k as f64) + 0.5) * 72.0 * DEG2RAD;
            n_ring[k] = [cos_r * lon_n.cos(), cos_r * lon_n.sin(), sin_r];
            s_ring[k] = [cos_r * lon_s.cos(), cos_r * lon_s.sin(), -sin_r];
        }
        let _ = sph_vec;

        // Rotation bringing +z pole to (lat_pole, lon_pole) and first diamond centre line (36 deg)
        // to lon_first_diamond (subtracting lon_pole so step 3 does not double-rotate azimuth).
        let theta_pole = (90.0 - self.lat_pole) * DEG2RAD;
        let phi_pole = self.lon_pole * DEG2RAD;
        let d_az = (self.lon_first_diamond - self.lon_pole - 36.0) * DEG2RAD;
        let (st, ct) = theta_pole.sin_cos();
        let (sp, cp) = phi_pole.sin_cos();
        let (sa, ca) = d_az.sin_cos();

        let rotate_vec = |v: [f64; 3]| -> [f64; 3] {
            // 1) Spin around z by d_az
            let x1 = ca * v[0] - sa * v[1];
            let y1 = sa * v[0] + ca * v[1];
            let z1 = v[2];
            // 2) Tilt around y by theta_pole (moves +z toward +x)
            let x2 = ct * x1 + st * z1;
            let y2 = y1;
            let z2 = -st * x1 + ct * z1;
            // 3) Rotate around z by phi_pole
            [cp * x2 - sp * y2, sp * x2 + cp * y2, z2]
        };

        let slerp = |a: [f64; 3], b: [f64; 3], t: f64| -> [f64; 3] {
            let dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0);
            let omega = dot.acos();
            let s = omega.sin();
            if s.abs() < 1e-12 {
                let raw = [
                    a[0] * (1.0 - t) + b[0] * t,
                    a[1] * (1.0 - t) + b[1] * t,
                    a[2] * (1.0 - t) + b[2] * t,
                ];
                let norm = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
                [raw[0] / norm, raw[1] / norm, raw[2] / norm]
            } else {
                let w1 = ((1.0 - t) * omega).sin() / s;
                let w2 = (t * omega).sin() / s;
                [
                    a[0] * w1 + b[0] * w2,
                    a[1] * w1 + b[1] * w2,
                    a[2] * w1 + b[2] * w2,
                ]
            }
        };

        let anticlockwise = (self.numbering_order_of_diamonds & 0x80) != 0;
        let i_neg = (self.scanning_mode_for_one_diamond & 0x80) != 0;
        let j_neg = (self.scanning_mode_for_one_diamond & 0x40) != 0;
        let j_consec = (self.scanning_mode_for_one_diamond & 0x20) != 0;

        let mut lats = Vec::with_capacity(target_total);
        let mut lons = Vec::with_capacity(target_total);

        for d_idx in 0..nd {
            // WMO Code Table 3.9 bit 1 (0x80): 0 = Clockwise, 1 = Anti-clockwise.
            let sector = if anticlockwise {
                d_idx % 5
            } else {
                (5 - (d_idx % 5)) % 5
            };
            let next_sector = (sector + 1) % 5;
            // Diamond corners: (0,0)=top, (Ni,0)=left, (0,Ni)=right, (Ni,Ni)=bottom
            let (top, left, right, bottom) = if d_idx < 5 {
                (
                    north_pole,
                    n_ring[sector],
                    n_ring[next_sector],
                    s_ring[sector],
                )
            } else {
                (
                    n_ring[next_sector],
                    s_ring[sector],
                    s_ring[next_sector],
                    south_pole,
                )
            };

            let eval_diamond_uv = |u: f64, v: f64| -> (f64, f64) {
                let pt = if u + v <= 1.0 + 1e-12 {
                    // Upper triangle: (1 - u - v)*top + u*left + v*right
                    let s = u + v;
                    if s <= 1e-12 {
                        top
                    } else {
                        let base = slerp(left, right, v / s);
                        slerp(top, base, s.min(1.0))
                    }
                } else {
                    // Lower triangle: let a = 1 - u, b = 1 - v -> (1 - a - b)*bottom + a*right + b*left
                    let a = (1.0 - u).max(0.0);
                    let b = (1.0 - v).max(0.0);
                    let s = a + b;
                    if s <= 1e-12 {
                        bottom
                    } else {
                        let base = slerp(right, left, b / s);
                        slerp(bottom, base, s.min(1.0))
                    }
                };
                let r = rotate_vec(pt);
                let lat = r[2].clamp(-1.0, 1.0).asin() * RAD2DEG;
                let lon = normalise_lon_deg(r[1].atan2(r[0]) * RAD2DEG);
                (lat, lon)
            };

            if self.grid_point_position == 0 {
                let push_ij = |i: usize, j: usize, lats: &mut Vec<f64>, lons: &mut Vec<f64>| {
                    let ii = if i_neg { ni - i } else { i };
                    let jj = if j_neg { ni - j } else { j };
                    let (lat, lon) =
                        eval_diamond_uv((ii as f64) / (ni as f64), (jj as f64) / (ni as f64));
                    lats.push(lat);
                    lons.push(lon);
                };
                if j_consec {
                    for i in 0..side {
                        for j in 0..side {
                            push_ij(i, j, &mut lats, &mut lons);
                        }
                    }
                } else {
                    for j in 0..side {
                        for i in 0..side {
                            push_ij(i, j, &mut lats, &mut lons);
                        }
                    }
                }
            } else {
                // Cell centres: 2 * Ni * Ni triangles per diamond, honoring scanning flags
                let du = 1.0 / (ni as f64);
                let push_cell = |i: usize, j: usize, lats: &mut Vec<f64>, lons: &mut Vec<f64>| {
                    let ii = if i_neg { ni - 1 - i } else { i };
                    let jj = if j_neg { ni - 1 - j } else { j };
                    let u0 = (ii as f64) / (ni as f64);
                    let v0 = (jj as f64) / (ni as f64);
                    // Lower-left sub-triangle centroid & upper-right sub-triangle centroid
                    let (lat_a, lon_a) = eval_diamond_uv(u0 + du / 3.0, v0 + du / 3.0);
                    let (lat_b, lon_b) = eval_diamond_uv(u0 + 2.0 * du / 3.0, v0 + 2.0 * du / 3.0);
                    lats.push(lat_a);
                    lons.push(lon_a);
                    lats.push(lat_b);
                    lons.push(lon_b);
                };
                if j_consec {
                    for i in 0..ni {
                        for j in 0..ni {
                            push_cell(i, j, &mut lats, &mut lons);
                        }
                    }
                } else {
                    for j in 0..ni {
                        for i in 0..ni {
                            push_cell(i, j, &mut lats, &mut lons);
                        }
                    }
                }
            }
        }

        Ok((lats, lons))
    }
}

/// Parse GRIB2 Section 3 for GDT `3.100` (`triangular_grid`).
pub fn parse_triangular_grid(sec3: &[u8]) -> Result<TriangularGrid, DecodeError> {
    if sec3.len() < 38 {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.100 shorter than 38 bytes",
        });
    }
    Ok(TriangularGrid {
        n2: sec3[14] as u16,
        n3: sec3[15] as u16,
        ni: u16_be(&sec3[16..18]) as u32,
        nd: sec3[18] as u32,
        lat_pole: signed4(&sec3[19..23]) as f64 * 1.0e-6,
        lon_pole: u32_be(&sec3[23..27]) as f64 * 1.0e-6,
        lon_first_diamond: u32_be(&sec3[27..31]) as f64 * 1.0e-6,
        grid_point_position: sec3[31],
        numbering_order_of_diamonds: sec3[32],
        scanning_mode_for_one_diamond: sec3[33],
        nt: u32_be(&sec3[34..38]),
    })
}

/// Build 38-byte GRIB2 Section 3 for GDT `3.100` (`triangular_grid`).
pub fn build_triangular_grid_section3(grid: &TriangularGrid) -> Result<Vec<u8>, EncodeError> {
    let n2 = u8::try_from(grid.n2).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("GDT 3.100 n2={} overflows u8", grid.n2),
    })?;
    let n3 = u8::try_from(grid.n3).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("GDT 3.100 n3={} overflows u8", grid.n3),
    })?;
    let ni = u16::try_from(grid.ni).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("GDT 3.100 Ni={} overflows u16", grid.ni),
    })?;
    let nd = u8::try_from(grid.nd).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("GDT 3.100 nd={} overflows u8", grid.nd),
    })?;
    let nt = if grid.nt > 0 {
        grid.nt
    } else {
        let count = grid
            .checked_expected_points()
            .map_err(|e| EncodeError::InvalidParameter {
                msg: format!("GDT 3.100 invalid point count: {e}"),
            })?;
        u32::try_from(count).map_err(|_| EncodeError::InvalidParameter {
            msg: "GDT 3.100 total points overflow u32".to_string(),
        })?
    };

    let mut s3 = init_sec3(38, nt, 100);
    s3[14] = n2;
    s3[15] = n3;
    s3[16..18].copy_from_slice(&ni.to_be_bytes());
    s3[18] = nd;
    s3[19..23].copy_from_slice(&encode_signed4(deg_micro_i64(grid.lat_pole, "lat_pole")?)?);
    s3[23..27].copy_from_slice(&lon_micro_u32(grid.lon_pole, "lon_pole")?.to_be_bytes());
    s3[27..31].copy_from_slice(
        &lon_micro_u32(grid.lon_first_diamond, "lon_first_diamond")?.to_be_bytes(),
    );
    s3[31] = grid.grid_point_position;
    s3[32] = grid.numbering_order_of_diamonds;
    s3[33] = grid.scanning_mode_for_one_diamond;
    s3[34..38].copy_from_slice(&nt.to_be_bytes());
    Ok(s3)
}

/// Parse GRIB1 local DWD `192.78` triangular icosahedral grid (`grid_definition_192.78.def`).
pub fn parse_grib1_dwd_192_78(sec2: &[u8]) -> Result<TriangularGrid, DecodeError> {
    if sec2.len() < 31 {
        return Err(DecodeError::Truncated {
            offset: sec2.len(),
            msg: "GRIB1 192.78 Section 2 shorter than 31 bytes",
        });
    }
    let n2 = u16_be(&sec2[6..8]);
    let n3 = u16_be(&sec2[8..10]);
    let nd = u24_be(&sec2[10..13]) as u32;
    let ni = u24_be(&sec2[13..16]) as u32;
    let numbering_order = sec2[16];
    let lat_pole = signed4(&sec2[17..21]) as f64 * 1.0e-6;
    let lon_pole = u32_be(&sec2[21..25]) as f64 * 1.0e-6;
    let lon_first_diamond = u32_be(&sec2[25..29]) as f64 * 1.0e-6;
    let scanning_mode = sec2[30];
    let nt = ni
        .checked_add(1)
        .and_then(|s| nd.checked_mul(s)?.checked_mul(s))
        .unwrap_or(0);
    Ok(TriangularGrid {
        n2,
        n3,
        ni,
        nd,
        lat_pole,
        lon_pole,
        lon_first_diamond,
        grid_point_position: 0,
        numbering_order_of_diamonds: numbering_order,
        scanning_mode_for_one_diamond: scanning_mode,
        nt,
    })
}

// ============================================================================
// 3. GDT 3.1000 (Cross-Section), 3.1100 (Hovmoller), 3.1200 (Time Section)
// ============================================================================

/// GRIB2 GDT `3.1000` (`cross_section`).
#[derive(Debug, Clone, PartialEq)]
pub struct CrossSectionGrid {
    pub nh: u32,
    pub nv: u16,
    pub lat_first: f64,
    pub lon_first: f64,
    pub lat_last: f64,
    pub lon_last: f64,
    pub type_of_horizontal_line: u8,
    pub meaning_of_vertical_coordinate: u8,
    pub vertical_coordinate_mode: u8,
    pub coefficients: Vec<f32>,
    pub earth: EarthShape,
    pub scanning: ScanningMode,
}

impl CrossSectionGrid {
    pub fn horizontal_latlons(&self) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
        interpolate_horizontal_line(
            self.lat_first,
            self.lon_first,
            self.lat_last,
            self.lon_last,
            self.nh as usize,
            self.type_of_horizontal_line,
        )
    }

    pub fn vertical_coords(&self) -> Vec<f64> {
        expand_vertical_coords(self.nv, self.vertical_coordinate_mode, &self.coefficients)
    }

    pub fn latlons(&self) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
        let nh = self.nh as usize;
        let nv = self.nv as usize;
        let total = checked_mul_u32(self.nh, self.nv as u32, "cross_section")?;
        let (hlats, hlons) = self.horizontal_latlons()?;
        let mut lats = Vec::with_capacity(total);
        let mut lons = Vec::with_capacity(total);
        if self.scanning.j_points_are_consecutive {
            for i in 0..nh {
                for _ in 0..nv {
                    lats.push(hlats[i]);
                    lons.push(hlons[i]);
                }
            }
        } else {
            for _ in 0..nv {
                lats.extend_from_slice(&hlats);
                lons.extend_from_slice(&hlons);
            }
        }
        Ok((lats, lons))
    }
}

/// Parse GRIB2 Section 3 for GDT `3.1000` (`cross_section`).
pub fn parse_cross_section(sec3: &[u8]) -> Result<CrossSectionGrid, DecodeError> {
    if sec3.len() < 66 {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.1000 shorter than 66 bytes",
        });
    }
    let earth = parse_earth_shape(sec3)?;
    let nh = u32_be(&sec3[30..34]);
    let (scale, _) = angle_scale(u32_be(&sec3[34..38]), u32_be(&sec3[38..42]));
    let lat_first = signed4(&sec3[42..46]) as f64 * scale;
    let lon_first = u32_be(&sec3[46..50]) as f64 * scale;
    let scanning = ScanningMode::from_bytes(0, sec3[50]);
    let lat_last = signed4(&sec3[51..55]) as f64 * scale;
    let lon_last = u32_be(&sec3[55..59]) as f64 * scale;
    let type_of_horizontal_line = sec3[59];
    let nv = u16_be(&sec3[60..62]);
    let meaning_of_vertical_coordinate = sec3[62];
    let vertical_coordinate_mode = sec3[63];
    let nc = u16_be(&sec3[64..66]) as usize;
    let need = 66 + nc * 4;
    if sec3.len() < need {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.1000 truncated inside vertical coefficients",
        });
    }
    let coefficients = (0..nc)
        .map(|i| f32_be(&sec3[66 + i * 4..66 + i * 4 + 4]))
        .collect();
    Ok(CrossSectionGrid {
        nh,
        nv,
        lat_first,
        lon_first,
        lat_last,
        lon_last,
        type_of_horizontal_line,
        meaning_of_vertical_coordinate,
        vertical_coordinate_mode,
        coefficients,
        earth,
        scanning,
    })
}

/// Build GRIB2 Section 3 bytes for GDT `3.1000` (`cross_section`).
pub fn build_cross_section_section3(grid: &CrossSectionGrid) -> Result<Vec<u8>, EncodeError> {
    let nc = u16::try_from(grid.coefficients.len()).map_err(|_| EncodeError::InvalidParameter {
        msg: "GDT 3.1000 coefficients length overflows u16".to_string(),
    })?;
    let n_pts = checked_mul_encode(grid.nh, grid.nv as u32, "cross_section")?;
    let n_pts_u32 = u32::try_from(n_pts).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("cross_section points {n_pts} overflows u32"),
    })?;
    let sec_len = 66 + grid.coefficients.len() * 4;
    let mut s3 = init_sec3(sec_len, n_pts_u32, 1000);
    write_earth_shape(&mut s3, &grid.earth)?;
    s3[30..34].copy_from_slice(&grid.nh.to_be_bytes());
    s3[34..38].copy_from_slice(&0u32.to_be_bytes());
    s3[38..42].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
    s3[42..46].copy_from_slice(&encode_signed4(deg_micro_i64(
        grid.lat_first,
        "lat_first",
    )?)?);
    s3[46..50].copy_from_slice(&lon_micro_u32(grid.lon_first, "lon_first")?.to_be_bytes());
    s3[50] = grid.scanning.to_scan_byte();
    s3[51..55].copy_from_slice(&encode_signed4(deg_micro_i64(grid.lat_last, "lat_last")?)?);
    s3[55..59].copy_from_slice(&lon_micro_u32(grid.lon_last, "lon_last")?.to_be_bytes());
    s3[59] = grid.type_of_horizontal_line;
    s3[60..62].copy_from_slice(&grid.nv.to_be_bytes());
    s3[62] = grid.meaning_of_vertical_coordinate;
    s3[63] = grid.vertical_coordinate_mode;
    s3[64..66].copy_from_slice(&nc.to_be_bytes());
    for (idx, &v) in grid.coefficients.iter().enumerate() {
        let off = 66 + idx * 4;
        s3[off..off + 4].copy_from_slice(&v.to_be_bytes());
    }
    Ok(s3)
}

/// GRIB2 GDT `3.1100` (`Hovmoller`) diagram grid.
#[derive(Debug, Clone, PartialEq)]
pub struct HovmollerGrid {
    pub nh: u64,
    pub lat_first: f64,
    pub lon_first: f64,
    pub lat_last: f64,
    pub lon_last: f64,
    pub type_of_horizontal_line: u8,
    pub nt: u32,
    pub unit_of_offset_from_ref_time: u8,
    pub offset_from_ref_first_time: i32,
    pub type_of_time_increment: u8,
    pub unit_of_time_increment: u8,
    pub time_increment: i32,
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub earth: EarthShape,
    pub scanning: ScanningMode,
}

impl HovmollerGrid {
    pub fn horizontal_latlons(&self) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
        interpolate_horizontal_line(
            self.lat_first,
            self.lon_first,
            self.lat_last,
            self.lon_last,
            self.nh as usize,
            self.type_of_horizontal_line,
        )
    }

    pub fn latlons(&self) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
        let nh = usize::try_from(self.nh).map_err(|_| DecodeError::InvalidData {
            msg: format!("Hovmoller nh={} overflows usize", self.nh),
        })?;
        let nt = self.nt as usize;
        let total = nh.checked_mul(nt).ok_or_else(|| DecodeError::InvalidData {
            msg: format!("Hovmoller dimensions {nh}x{nt} overflow usize"),
        })?;
        let (hlats, hlons) = self.horizontal_latlons()?;
        let mut lats = Vec::with_capacity(total);
        let mut lons = Vec::with_capacity(total);
        if self.scanning.j_points_are_consecutive {
            for i in 0..nh {
                for _ in 0..nt {
                    lats.push(hlats[i]);
                    lons.push(hlons[i]);
                }
            }
        } else {
            for _ in 0..nt {
                lats.extend_from_slice(&hlats);
                lons.extend_from_slice(&hlons);
            }
        }
        Ok((lats, lons))
    }
}

#[inline]
fn u40_be(b: &[u8]) -> u64 {
    ((b[0] as u64) << 32)
        | ((b[1] as u64) << 24)
        | ((b[2] as u64) << 16)
        | ((b[3] as u64) << 8)
        | (b[4] as u64)
}

/// Parse GRIB2 Section 3 for GDT `3.1100` (`Hovmoller`).
pub fn parse_hovmoller(sec3: &[u8]) -> Result<HovmollerGrid, DecodeError> {
    if sec3.len() < 83 {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.1100 shorter than 83 bytes",
        });
    }
    let earth = parse_earth_shape(sec3)?;
    let nh = u40_be(&sec3[30..35]);
    let (scale, _) = angle_scale(u32_be(&sec3[35..39]), u32_be(&sec3[39..43]));
    let lat_first = signed4(&sec3[43..47]) as f64 * scale;
    let lon_first = u32_be(&sec3[47..51]) as f64 * scale;
    let scanning = ScanningMode::from_bytes(0, sec3[51]);
    let lat_last = signed4(&sec3[52..56]) as f64 * scale;
    let lon_last = u32_be(&sec3[56..60]) as f64 * scale;
    let type_of_horizontal_line = sec3[60];
    let nt = u32_be(&sec3[61..65]);
    let unit_of_offset_from_ref_time = sec3[65];
    let offset_from_ref_first_time = signed4(&sec3[66..70]) as i32;
    let type_of_time_increment = sec3[70];
    let unit_of_time_increment = sec3[71];
    let time_increment = signed4(&sec3[72..76]) as i32;
    let year = u16_be(&sec3[76..78]);
    let month = sec3[78];
    let day = sec3[79];
    let hour = sec3[80];
    let minute = sec3[81];
    let second = sec3[82];

    Ok(HovmollerGrid {
        nh,
        lat_first,
        lon_first,
        lat_last,
        lon_last,
        type_of_horizontal_line,
        nt,
        unit_of_offset_from_ref_time,
        offset_from_ref_first_time,
        type_of_time_increment,
        unit_of_time_increment,
        time_increment,
        year,
        month,
        day,
        hour,
        minute,
        second,
        earth,
        scanning,
    })
}

/// Build 83-byte GRIB2 Section 3 for GDT `3.1100` (`Hovmoller`).
pub fn build_hovmoller_section3(grid: &HovmollerGrid) -> Result<Vec<u8>, EncodeError> {
    if grid.nh >= (1u64 << 40) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("GDT 3.1100 Nh={} overflows 5-byte unsigned int", grid.nh),
        });
    }
    let total = grid
        .nh
        .checked_mul(grid.nt as u64)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| EncodeError::InvalidParameter {
            msg: "Hovmoller total points overflow u32".to_string(),
        })?;
    let mut s3 = init_sec3(83, total, 1100);
    write_earth_shape(&mut s3, &grid.earth)?;
    let nh_bytes = grid.nh.to_be_bytes();
    s3[30..35].copy_from_slice(&nh_bytes[3..8]);
    s3[35..39].copy_from_slice(&0u32.to_be_bytes());
    s3[39..43].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
    s3[43..47].copy_from_slice(&encode_signed4(deg_micro_i64(
        grid.lat_first,
        "lat_first",
    )?)?);
    s3[47..51].copy_from_slice(&lon_micro_u32(grid.lon_first, "lon_first")?.to_be_bytes());
    s3[51] = grid.scanning.to_scan_byte();
    s3[52..56].copy_from_slice(&encode_signed4(deg_micro_i64(grid.lat_last, "lat_last")?)?);
    s3[56..60].copy_from_slice(&lon_micro_u32(grid.lon_last, "lon_last")?.to_be_bytes());
    s3[60] = grid.type_of_horizontal_line;
    s3[61..65].copy_from_slice(&grid.nt.to_be_bytes());
    s3[65] = grid.unit_of_offset_from_ref_time;
    s3[66..70].copy_from_slice(&encode_signed4(grid.offset_from_ref_first_time as i64)?);
    s3[70] = grid.type_of_time_increment;
    s3[71] = grid.unit_of_time_increment;
    s3[72..76].copy_from_slice(&encode_signed4(grid.time_increment as i64)?);
    s3[76..78].copy_from_slice(&grid.year.to_be_bytes());
    s3[78] = grid.month;
    s3[79] = grid.day;
    s3[80] = grid.hour;
    s3[81] = grid.minute;
    s3[82] = grid.second;
    Ok(s3)
}

/// GRIB2 GDT `3.1200` (`time_section`).
#[derive(Debug, Clone, PartialEq)]
pub struct TimeSectionGrid {
    pub nt: u32,
    pub unit_of_offset_from_ref_time: u8,
    pub offset_from_ref_first_time: i32,
    pub type_of_time_increment: u8,
    pub unit_of_time_increment: u8,
    pub time_increment: i32,
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub nv: u16,
    pub physical_meaning_of_vertical_coordinate: u8,
    pub vertical_coordinate_mode: u8,
    pub coefficients: Vec<f32>,
}

impl TimeSectionGrid {
    pub fn vertical_coords(&self) -> Vec<f64> {
        expand_vertical_coords(self.nv, self.vertical_coordinate_mode, &self.coefficients)
    }
}

/// Parse GRIB2 Section 3 for GDT `3.1200` (`time_section`).
pub fn parse_time_section(sec3: &[u8]) -> Result<TimeSectionGrid, DecodeError> {
    if sec3.len() < 42 {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.1200 shorter than 42 bytes",
        });
    }
    let nt = u32_be(&sec3[14..18]);
    let unit_of_offset_from_ref_time = sec3[18];
    let offset_from_ref_first_time = signed4(&sec3[19..23]) as i32;
    let type_of_time_increment = sec3[23];
    let unit_of_time_increment = sec3[24];
    let time_increment = signed4(&sec3[25..29]) as i32;
    let year = u16_be(&sec3[29..31]);
    let month = sec3[31];
    let day = sec3[32];
    let hour = sec3[33];
    let minute = sec3[34];
    let second = sec3[35];
    let nv = u16_be(&sec3[36..38]);
    let physical_meaning_of_vertical_coordinate = sec3[38];
    let vertical_coordinate_mode = sec3[39];
    let nc = u16_be(&sec3[40..42]) as usize;
    let need = 42 + nc * 4;
    if sec3.len() < need {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.1200 truncated inside vertical coefficients",
        });
    }
    let coefficients = (0..nc)
        .map(|i| f32_be(&sec3[42 + i * 4..42 + i * 4 + 4]))
        .collect();
    Ok(TimeSectionGrid {
        nt,
        unit_of_offset_from_ref_time,
        offset_from_ref_first_time,
        type_of_time_increment,
        unit_of_time_increment,
        time_increment,
        year,
        month,
        day,
        hour,
        minute,
        second,
        nv,
        physical_meaning_of_vertical_coordinate,
        vertical_coordinate_mode,
        coefficients,
    })
}

/// Build GRIB2 Section 3 bytes for GDT `3.1200` (`time_section`).
pub fn build_time_section_section3(grid: &TimeSectionGrid) -> Result<Vec<u8>, EncodeError> {
    let nc = u16::try_from(grid.coefficients.len()).map_err(|_| EncodeError::InvalidParameter {
        msg: "GDT 3.1200 coefficients length overflows u16".to_string(),
    })?;
    let n_pts = checked_mul_encode(grid.nt, grid.nv as u32, "time_section")?;
    let n_pts_u32 = u32::try_from(n_pts).map_err(|_| EncodeError::InvalidParameter {
        msg: "time_section points overflow u32".to_string(),
    })?;
    let sec_len = 42 + grid.coefficients.len() * 4;
    let mut s3 = init_sec3(sec_len, n_pts_u32, 1200);
    s3[14..18].copy_from_slice(&grid.nt.to_be_bytes());
    s3[18] = grid.unit_of_offset_from_ref_time;
    s3[19..23].copy_from_slice(&encode_signed4(grid.offset_from_ref_first_time as i64)?);
    s3[23] = grid.type_of_time_increment;
    s3[24] = grid.unit_of_time_increment;
    s3[25..29].copy_from_slice(&encode_signed4(grid.time_increment as i64)?);
    s3[29..31].copy_from_slice(&grid.year.to_be_bytes());
    s3[31] = grid.month;
    s3[32] = grid.day;
    s3[33] = grid.hour;
    s3[34] = grid.minute;
    s3[35] = grid.second;
    s3[36..38].copy_from_slice(&grid.nv.to_be_bytes());
    s3[38] = grid.physical_meaning_of_vertical_coordinate;
    s3[39] = grid.vertical_coordinate_mode;
    s3[40..42].copy_from_slice(&nc.to_be_bytes());
    for (idx, &v) in grid.coefficients.iter().enumerate() {
        let off = 42 + idx * 4;
        s3[off..off + 4].copy_from_slice(&v.to_be_bytes());
    }
    Ok(s3)
}

// ============================================================================
// 4. GDT 3.4 / 3.5: Variable-Resolution Lat/Lon & Rotated Lat/Lon
// ============================================================================

/// GRIB2 GDT `3.4` (`varres_ll`) and `3.5` (`varres_rotated_ll`).
#[derive(Debug, Clone, PartialEq)]
pub struct VarResLatLonGrid {
    pub ni: u32,
    pub nj: u32,
    pub is_rotated: bool,
    pub longitudes: Vec<f64>,
    pub latitudes: Vec<f64>,
    pub lat_south_pole: Option<f64>,
    pub lon_south_pole: Option<f64>,
    pub angle_of_rotation: Option<f64>,
    pub res_flags: u8,
    pub scanning: ScanningMode,
    pub earth: EarthShape,
}

impl VarResLatLonGrid {
    /// Compute 2D unrotated `(latitudes, longitudes)` for `3.5` (`varres_rotated_ll`).
    pub fn rotated_2d_latlons(&self) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
        let nx = self.ni as usize;
        let ny = self.nj as usize;
        let total = checked_mul_u32(self.ni, self.nj, "varres_rotated_ll")?;
        if self.longitudes.len() != nx || self.latitudes.len() != ny {
            return Err(DecodeError::InvalidData {
                msg: "varres_rotated_ll axis list length mismatch".to_string(),
            });
        }
        let sp_lat = self.lat_south_pole.unwrap_or(0.0);
        let sp_lon = self.lon_south_pole.unwrap_or(0.0);
        let angle = self.angle_of_rotation.unwrap_or(0.0);
        let mut lats = Vec::with_capacity(total);
        let mut lons = Vec::with_capacity(total);
        if self.scanning.j_points_are_consecutive {
            for &rlon in &self.longitudes {
                for &rlat in &self.latitudes {
                    let (ulat, ulon) = unrotate_latlon_point(rlat, rlon, angle, sp_lat, sp_lon);
                    lats.push(ulat);
                    lons.push(ulon);
                }
            }
        } else {
            for &rlat in &self.latitudes {
                for &rlon in &self.longitudes {
                    let (ulat, ulon) = unrotate_latlon_point(rlat, rlon, angle, sp_lat, sp_lon);
                    lats.push(ulat);
                    lons.push(ulon);
                }
            }
        }
        Ok((lats, lons))
    }
}

/// Parse GRIB2 Section 3 for GDT `3.4` (`varres_ll`) or `3.5` (`varres_rotated_ll`).
pub fn parse_varres_latlon(sec3: &[u8]) -> Result<VarResLatLonGrid, DecodeError> {
    if sec3.len() < 48 {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.4/3.5 shorter than 48 bytes",
        });
    }
    let gdt = u16_be(&sec3[12..14]);
    let is_rotated = gdt == 5;
    let earth = parse_earth_shape(sec3)?;
    let ni = u32_be(&sec3[30..34]);
    let nj = u32_be(&sec3[34..38]);
    let (scale, _) = angle_scale(u32_be(&sec3[38..42]), u32_be(&sec3[42..46]));
    let res_flags = sec3[46];
    let scanning = ScanningMode::from_bytes(res_flags, sec3[47]);

    let ni_u = ni as usize;
    let nj_u = nj as usize;
    let rot_bytes = if is_rotated { 12usize } else { 0usize };
    let need = 48usize
        .checked_add(
            (ni_u + nj_u)
                .checked_mul(4)
                .ok_or(DecodeError::InvalidData {
                    msg: "GDT 3.4/3.5 coordinate list overflows".to_string(),
                })?,
        )
        .and_then(|v| v.checked_add(rot_bytes))
        .ok_or(DecodeError::InvalidData {
            msg: "GDT 3.4/3.5 section length overflows".to_string(),
        })?;
    if sec3.len() < need {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.4/3.5 truncated inside coordinate lists",
        });
    }

    let mut pos = 48usize;
    let mut longitudes = Vec::with_capacity(ni_u);
    for _ in 0..ni_u {
        longitudes.push(u32_be(&sec3[pos..pos + 4]) as f64 * scale);
        pos += 4;
    }
    let mut latitudes = Vec::with_capacity(nj_u);
    for _ in 0..nj_u {
        latitudes.push(signed4(&sec3[pos..pos + 4]) as f64 * scale);
        pos += 4;
    }

    let (lat_south_pole, lon_south_pole, angle_of_rotation) = if is_rotated {
        (
            Some(signed4(&sec3[pos..pos + 4]) as f64 * 1.0e-6),
            Some(u32_be(&sec3[pos + 4..pos + 8]) as f64 * 1.0e-6),
            Some(f32_be(&sec3[pos + 8..pos + 12]) as f64),
        )
    } else {
        (None, None, None)
    };

    Ok(VarResLatLonGrid {
        ni,
        nj,
        is_rotated,
        longitudes,
        latitudes,
        lat_south_pole,
        lon_south_pole,
        angle_of_rotation,
        res_flags,
        scanning,
        earth,
    })
}

/// Build GRIB2 Section 3 bytes for GDT `3.4` / `3.5`.
pub fn build_varres_latlon_section3(grid: &VarResLatLonGrid) -> Result<Vec<u8>, EncodeError> {
    let ni_u = grid.ni as usize;
    let nj_u = grid.nj as usize;
    if grid.longitudes.len() != ni_u || grid.latitudes.len() != nj_u {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "GDT 3.4/3.5 axis lengths ({}, {}) != (Ni={}, Nj={})",
                grid.longitudes.len(),
                grid.latitudes.len(),
                grid.ni,
                grid.nj
            ),
        });
    }
    let n_pts = checked_mul_encode(grid.ni, grid.nj, "varres_ll")?;
    let n_pts_u32 = u32::try_from(n_pts).map_err(|_| EncodeError::InvalidParameter {
        msg: "varres_ll points overflow u32".to_string(),
    })?;
    let gdt = if grid.is_rotated { 5 } else { 4 };
    let sec_len = 48 + (ni_u + nj_u) * 4 + if grid.is_rotated { 12 } else { 0 };
    let mut s3 = init_sec3(sec_len, n_pts_u32, gdt);
    write_earth_shape(&mut s3, &grid.earth)?;
    s3[30..34].copy_from_slice(&grid.ni.to_be_bytes());
    s3[34..38].copy_from_slice(&grid.nj.to_be_bytes());
    s3[38..42].copy_from_slice(&0u32.to_be_bytes());
    s3[42..46].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
    s3[46] = grid.scanning.to_res_byte(grid.res_flags);
    s3[47] = grid.scanning.to_scan_byte();
    let mut pos = 48usize;
    for &lon in &grid.longitudes {
        s3[pos..pos + 4].copy_from_slice(&lon_micro_u32(lon, "longitude")?.to_be_bytes());
        pos += 4;
    }
    for &lat in &grid.latitudes {
        s3[pos..pos + 4].copy_from_slice(&encode_signed4(deg_micro_i64(lat, "latitude")?)?);
        pos += 4;
    }
    if grid.is_rotated {
        s3[pos..pos + 4].copy_from_slice(&encode_signed4(deg_micro_i64(
            grid.lat_south_pole.unwrap_or(0.0),
            "lat_south_pole",
        )?)?);
        s3[pos + 4..pos + 8].copy_from_slice(
            &lon_micro_u32(grid.lon_south_pole.unwrap_or(0.0), "lon_south_pole")?.to_be_bytes(),
        );
        s3[pos + 8..pos + 12]
            .copy_from_slice(&(grid.angle_of_rotation.unwrap_or(0.0) as f32).to_be_bytes());
    }
    Ok(s3)
}

// ============================================================================
// 5. GDT 3.130: Irregular Latitude/Longitude Grid
// ============================================================================

/// GRIB2 GDT `3.130` (`irregular_latlon`).
#[derive(Debug, Clone, PartialEq)]
pub struct IrregularLatLonGrid {
    pub latitudes: Vec<f64>,
    pub longitudes: Vec<f64>,
    pub earth: EarthShape,
}

/// Parse GRIB2 Section 3 for GDT `3.130` (`irregular_latlon`).
pub fn parse_irregular_latlon(sec3: &[u8]) -> Result<IrregularLatLonGrid, DecodeError> {
    if sec3.len() < 30 {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.130 shorter than 30 bytes",
        });
    }
    let earth = parse_earth_shape(sec3)?;
    let n_pts = u32_be(&sec3[6..10]) as usize;
    let need = 30usize
        .checked_add(n_pts.checked_mul(8).ok_or(DecodeError::InvalidData {
            msg: "GDT 3.130 point list overflows".to_string(),
        })?)
        .ok_or(DecodeError::InvalidData {
            msg: "GDT 3.130 section length overflows".to_string(),
        })?;
    if sec3.len() < need {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.130 truncated inside points list",
        });
    }
    let mut latitudes = Vec::with_capacity(n_pts);
    let mut longitudes = Vec::with_capacity(n_pts);
    for idx in 0..n_pts {
        let off = 30 + idx * 8;
        latitudes.push(signed4(&sec3[off..off + 4]) as f64 * 1.0e-6);
        longitudes.push(signed4(&sec3[off + 4..off + 8]) as f64 * 1.0e-6);
    }
    Ok(IrregularLatLonGrid {
        latitudes,
        longitudes,
        earth,
    })
}

/// Build GRIB2 Section 3 bytes for GDT `3.130` (`irregular_latlon`).
pub fn build_irregular_latlon_section3(grid: &IrregularLatLonGrid) -> Result<Vec<u8>, EncodeError> {
    if grid.latitudes.len() != grid.longitudes.len() {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "GDT 3.130 latitudes ({}) != longitudes ({})",
                grid.latitudes.len(),
                grid.longitudes.len()
            ),
        });
    }
    let n_pts = u32::try_from(grid.latitudes.len()).map_err(|_| EncodeError::InvalidParameter {
        msg: "GDT 3.130 point count overflows u32".to_string(),
    })?;
    let sec_len = 30 + (n_pts as usize) * 8;
    let mut s3 = init_sec3(sec_len, n_pts, 130);
    write_earth_shape(&mut s3, &grid.earth)?;
    for (idx, (&lat, &lon)) in grid
        .latitudes
        .iter()
        .zip(grid.longitudes.iter())
        .enumerate()
    {
        let off = 30 + idx * 8;
        s3[off..off + 4].copy_from_slice(&encode_signed4(deg_micro_i64(lat, "latitude")?)?);
        s3[off + 4..off + 8].copy_from_slice(&encode_signed4(deg_micro_i64(lon, "longitude")?)?);
    }
    Ok(s3)
}

// ============================================================================
// 6. GDT 3.110: Equatorial Azimuthal Equidistant Projection
// ============================================================================

/// GRIB2 GDT `3.110` (`equatorial_azimuthal_equidistant`).
#[derive(Debug, Clone, PartialEq)]
pub struct EquatorialAzimuthalEquidistantGrid {
    pub nx: u32,
    pub ny: u32,
    pub lat_tangency: f64,
    pub lon_tangency: f64,
    pub res_flags: u8,
    pub dx_metres: f64,
    pub dy_metres: f64,
    pub projection_centre_flag: u8,
    pub scanning: ScanningMode,
    pub earth: EarthShape,
}

impl EquatorialAzimuthalEquidistantGrid {
    /// Compute spherical `(latitudes, longitudes)` centered at `(lat_tangency, lon_tangency)`.
    pub fn latlons(&self) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
        let nx = self.nx as usize;
        let ny = self.ny as usize;
        let total = checked_mul_u32(self.nx, self.ny, "equatorial_azimuthal_equidistant")?;
        let (major, _, _) = self.earth.radii();
        let r = if major > 0.0 { major } else { 6_367_470.0 };

        let phi1 = self.lat_tangency * DEG2RAD;
        let lam0 = self.lon_tangency * DEG2RAD;
        let (sin_p1, cos_p1) = phi1.sin_cos();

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

        let cx = 0.5 * ((nx.saturating_sub(1)) as f64);
        let cy = 0.5 * ((ny.saturating_sub(1)) as f64);

        let mut lats = Vec::with_capacity(total);
        let mut lons = Vec::with_capacity(total);

        let push_pt = |i: usize, j: usize, lats: &mut Vec<f64>, lons: &mut Vec<f64>| {
            let x = ((i as f64) - cx) * dx_s;
            let y = ((j as f64) - cy) * dy_s;
            let rho = x.hypot(y);
            if rho < 1e-12 {
                lats.push(self.lat_tangency);
                lons.push(normalise_lon_deg(self.lon_tangency));
                return;
            }
            let c = (rho / r).min(PI);
            let (sin_c, cos_c) = c.sin_cos();
            let sin_phi = (cos_c * sin_p1 + (y * sin_c * cos_p1) / rho).clamp(-1.0, 1.0);
            let phi = sin_phi.asin();
            let lam = lam0 + (x * sin_c).atan2(rho * cos_p1 * cos_c - y * sin_p1 * sin_c);
            lats.push(phi * RAD2DEG);
            lons.push(normalise_lon_deg(lam * RAD2DEG));
        };

        if self.scanning.j_points_are_consecutive {
            for i in 0..nx {
                for j in 0..ny {
                    push_pt(i, j, &mut lats, &mut lons);
                }
            }
        } else {
            for j in 0..ny {
                for i in 0..nx {
                    push_pt(i, j, &mut lats, &mut lons);
                }
            }
        }
        Ok((lats, lons))
    }
}

/// Parse GRIB2 Section 3 for GDT `3.110` (`equatorial_azimuthal_equidistant`).
pub fn parse_equatorial_azimuthal_equidistant(
    sec3: &[u8],
) -> Result<EquatorialAzimuthalEquidistantGrid, DecodeError> {
    if sec3.len() < 57 {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.110 shorter than 57 bytes",
        });
    }
    let earth = parse_earth_shape(sec3)?;
    let nx = u32_be(&sec3[30..34]);
    let ny = u32_be(&sec3[34..38]);
    let lat_tangency = signed4(&sec3[38..42]) as f64 * 1.0e-6;
    let lon_tangency = u32_be(&sec3[42..46]) as f64 * 1.0e-6;
    let res_flags = sec3[46];
    let dx_metres = u32_be(&sec3[47..51]) as f64 * 1.0e-3;
    let dy_metres = u32_be(&sec3[51..55]) as f64 * 1.0e-3;
    let projection_centre_flag = sec3[55];
    let scanning = ScanningMode::from_bytes(res_flags, sec3[56]);
    Ok(EquatorialAzimuthalEquidistantGrid {
        nx,
        ny,
        lat_tangency,
        lon_tangency,
        res_flags,
        dx_metres,
        dy_metres,
        projection_centre_flag,
        scanning,
        earth,
    })
}

/// Build 57-byte GRIB2 Section 3 for GDT `3.110`.
pub fn build_equatorial_azimuthal_equidistant_section3(
    grid: &EquatorialAzimuthalEquidistantGrid,
) -> Result<Vec<u8>, EncodeError> {
    let n_pts = checked_mul_encode(grid.nx, grid.ny, "equatorial_azimuthal_equidistant")?;
    let n_pts_u32 = u32::try_from(n_pts).map_err(|_| EncodeError::InvalidParameter {
        msg: "GDT 3.110 points overflow u32".to_string(),
    })?;
    let mut s3 = init_sec3(57, n_pts_u32, 110);
    write_earth_shape(&mut s3, &grid.earth)?;
    s3[30..34].copy_from_slice(&grid.nx.to_be_bytes());
    s3[34..38].copy_from_slice(&grid.ny.to_be_bytes());
    s3[38..42].copy_from_slice(&encode_signed4(deg_micro_i64(
        grid.lat_tangency,
        "lat_tangency",
    )?)?);
    s3[42..46].copy_from_slice(&lon_micro_u32(grid.lon_tangency, "lon_tangency")?.to_be_bytes());
    s3[46] = grid.scanning.to_res_byte(grid.res_flags);
    s3[47..51].copy_from_slice(&metres_to_mm_u32(grid.dx_metres, "dx_metres")?.to_be_bytes());
    s3[51..55].copy_from_slice(&metres_to_mm_u32(grid.dy_metres, "dy_metres")?.to_be_bytes());
    s3[55] = grid.projection_centre_flag;
    s3[56] = grid.scanning.to_scan_byte();
    Ok(s3)
}

// ============================================================================
// 7. GDT 3.13 / 3.23 / 3.33 (LAM Subdomains) & 3.61–3.63 (Bi-Fourier LAM)
// ============================================================================

/// Modelling subdomain counts appended by `template.3.lam.def` (`3.13`, `3.23`, `3.33`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LamSubdomainInfo {
    pub base_gdt: u16,
    pub nux: u32,
    pub ncx: u32,
    pub nuy: u32,
    pub ncy: u32,
}

/// Bi-Fourier spectral LAM Section 3 metadata (`3.61` `mercator_bf`, `3.62` `polar_stereographic_bf`, `3.63` `lambert_bf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiFourierGridInfo {
    pub base_gdt: u16,
    pub spectral_type: u8,
    pub n: u32,
    pub m: u32,
    /// WMO Code Table 3.25 (`77` Rectangular, `88` Elliptic, `99` Diamond).
    pub truncation_type: u8,
    pub lx_m: u64,
    pub lux_m: u64,
    pub lcx_m: u64,
    pub ly_m: u64,
    pub luy_m: u64,
    pub lcy_m: u64,
    pub earth: EarthShape,
}

impl BiFourierGridInfo {
    /// Human-readable name for WMO Code Table 3.25 truncation type.
    pub fn truncation_name(&self) -> &'static str {
        match self.truncation_type {
            77 => "rectangle",
            88 => "ellipse",
            99 => "diamond",
            _ => "unknown",
        }
    }
}

/// Parse `template.3.bf.def` prefix + earth shape for GDT `3.61`, `3.62`, `3.63`.
pub fn parse_bifourier_grid(sec3: &[u8]) -> Result<BiFourierGridInfo, DecodeError> {
    if sec3.len() < 88 {
        return Err(DecodeError::Truncated {
            offset: sec3.len(),
            msg: "GRIB2 GDT 3.61-3.63 shorter than 88 bytes",
        });
    }
    let gdt = u16_be(&sec3[12..14]);
    let spectral_type = sec3[14];
    let n = u32_be(&sec3[15..19]);
    let m = u32_be(&sec3[19..23]);
    let truncation_type = sec3[23];
    let lx_m = u64_be(&sec3[24..32]);
    let lux_m = u64_be(&sec3[32..40]);
    let lcx_m = u64_be(&sec3[40..48]);
    let ly_m = u64_be(&sec3[48..56]);
    let luy_m = u64_be(&sec3[56..64]);
    let lcy_m = u64_be(&sec3[64..72]);

    // `shapeOfTheEarth` in 3.61-3.63 sits at offset 72..88 (16 bytes)
    let earth = parse_earth_shape_slice(&sec3[72..88])?;

    Ok(BiFourierGridInfo {
        base_gdt: gdt,
        spectral_type,
        n,
        m,
        truncation_type,
        lx_m,
        lux_m,
        lcx_m,
        ly_m,
        luy_m,
        lcy_m,
        earth,
    })
}

fn write_bifourier_prefix(s3: &mut [u8], bf: &BiFourierGridInfo) -> Result<(), EncodeError> {
    s3[14] = bf.spectral_type;
    s3[15..19].copy_from_slice(&bf.n.to_be_bytes());
    s3[19..23].copy_from_slice(&bf.m.to_be_bytes());
    s3[23] = bf.truncation_type;
    s3[24..32].copy_from_slice(&bf.lx_m.to_be_bytes());
    s3[32..40].copy_from_slice(&bf.lux_m.to_be_bytes());
    s3[40..48].copy_from_slice(&bf.lcx_m.to_be_bytes());
    s3[48..56].copy_from_slice(&bf.ly_m.to_be_bytes());
    s3[56..64].copy_from_slice(&bf.luy_m.to_be_bytes());
    s3[64..72].copy_from_slice(&bf.lcy_m.to_be_bytes());

    write_earth_shape_slice(&mut s3[72..88], &bf.earth)?;
    Ok(())
}

// ============================================================================
// 8. GDT 3.51-3.53 & GRIB1 60/70/80: Stretched/Rotated Spherical Harmonics
// ============================================================================

/// Extra rotation/stretching metadata for spherical harmonics (`3.51`–`3.53` & GRIB1 `60`/`70`/`80`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StretchedRotatedShInfo {
    pub spectral_type: u8,
    pub spectral_mode: u8,
    pub lat_south_pole: Option<f64>,
    pub lon_south_pole: Option<f64>,
    pub angle_of_rotation: Option<f64>,
    pub lat_stretching_pole: Option<f64>,
    pub lon_stretching_pole: Option<f64>,
    pub stretching_factor: Option<f64>,
}

/// Parse rotation/stretching fields for GRIB2 GDT `3.50..=3.53`.
pub fn parse_grib2_sh_ext(sec3: &[u8]) -> Option<StretchedRotatedShInfo> {
    if sec3.len() < 28 {
        return None;
    }
    let gdt = u16_be(&sec3[12..14]);
    let spectral_type = sec3[26];
    let spectral_mode = sec3[27];
    let mut info = StretchedRotatedShInfo {
        spectral_type,
        spectral_mode,
        lat_south_pole: None,
        lon_south_pole: None,
        angle_of_rotation: None,
        lat_stretching_pole: None,
        lon_stretching_pole: None,
        stretching_factor: None,
    };
    if matches!(gdt, 51 | 53) && sec3.len() >= 40 {
        info.lat_south_pole = Some(signed4(&sec3[28..32]) as f64 * 1.0e-6);
        info.lon_south_pole = Some(u32_be(&sec3[32..36]) as f64 * 1.0e-6);
        info.angle_of_rotation = Some(f32_be(&sec3[36..40]) as f64);
    }
    if gdt == 52 && sec3.len() >= 40 {
        info.lat_stretching_pole = Some(signed4(&sec3[28..32]) as f64 * 1.0e-6);
        info.lon_stretching_pole = Some(signed4(&sec3[32..36]) as f64 * 1.0e-6);
        info.stretching_factor = Some(u32_be(&sec3[36..40]) as f64 * 1.0e-6);
    } else if gdt == 53 && sec3.len() >= 52 {
        info.lat_stretching_pole = Some(signed4(&sec3[40..44]) as f64 * 1.0e-6);
        info.lon_stretching_pole = Some(signed4(&sec3[44..48]) as f64 * 1.0e-6);
        info.stretching_factor = Some(u32_be(&sec3[48..52]) as f64 * 1.0e-6);
    }
    Some(info)
}

/// Parse rotation/stretching fields for GRIB1 DRT `50, 60, 70, 80`.
pub fn parse_grib1_sh_ext(sec2: &[u8]) -> Option<StretchedRotatedShInfo> {
    if sec2.len() < 14 {
        return None;
    }
    let drt = sec2[5];
    let mut info = StretchedRotatedShInfo {
        spectral_type: sec2[12],
        spectral_mode: sec2[13],
        lat_south_pole: None,
        lon_south_pole: None,
        angle_of_rotation: None,
        lat_stretching_pole: None,
        lon_stretching_pole: None,
        stretching_factor: None,
    };
    if matches!(drt, 60 | 80) && sec2.len() >= 42 {
        info.lat_south_pole = Some(signed3(&sec2[32..35]) as f64 / 1000.0);
        info.lon_south_pole = Some(signed3(&sec2[35..38]) as f64 / 1000.0);
        info.angle_of_rotation = Some(ibm_to_f64(u32_be(&sec2[38..42])));
    }
    if drt == 70 && sec2.len() >= 42 {
        info.lat_stretching_pole = Some(signed3(&sec2[32..35]) as f64 / 1000.0);
        info.lon_stretching_pole = Some(signed3(&sec2[35..38]) as f64 / 1000.0);
        info.stretching_factor = Some(ibm_to_f64(u32_be(&sec2[38..42])));
    } else if drt == 80 && sec2.len() >= 52 {
        info.lat_stretching_pole = Some(signed3(&sec2[42..45]) as f64 / 1000.0);
        info.lon_stretching_pole = Some(signed3(&sec2[45..48]) as f64 / 1000.0);
        info.stretching_factor = Some(ibm_to_f64(u32_be(&sec2[48..52])));
    }
    Some(info)
}

// ============================================================================
// 9. GRIB1 Local / Legacy Grids (192.98, 193.98, 6/7/9)
// ============================================================================

/// Extra metadata for GRIB1 local & historical grids.
#[derive(Debug, Clone, PartialEq)]
pub enum Grib1LocalGridInfo {
    /// GRIB1 `192.98` (ECMWF ocean grid).
    Ocean192_98 { ni: u32, nj: u32, lat_first: f64 },
    /// GRIB1 `193.98` (ECMWF quasi-regular lat/lon grid).
    QuasiRegular193_98 {
        nrj: Option<u32>,
        nj: u32,
        lar1: f64,
        lor1: f64,
        lar2: f64,
        lor2: f64,
    },
    /// Historical GRIB1 DRT `6` (`UTM`), `7` (`simple_polyconic`), `9` (`miller`).
    Historical { drt: u8, name: &'static str },
}

/// Metadata for NCEP local Grid Definition Template `3.32769`
/// (rotated latitude/longitude, Arakawa non-E staggered grid).
#[derive(Debug, Clone, PartialEq)]
pub struct Ncep32769Info {
    pub centre_latitude_deg: f64,
    pub centre_longitude_deg: f64,
    pub di: Option<u32>,
    pub dj: Option<u32>,
    pub latitude_of_grid_points: i32,
    pub longitude_of_grid_points: u32,
    pub scanning_mode: u8,
    pub last_point_latitude_deg: Option<f64>,
    pub last_point_longitude_deg: Option<f64>,
}

/// Unified container for extended Section 3 / Section 2 metadata attached to `GridInfo`.
#[derive(Debug, Clone, PartialEq)]
pub enum ExtendedGridInfo {
    AzimuthRange(AzimuthRangeGrid),
    Triangular(TriangularGrid),
    CrossSection(CrossSectionGrid),
    Hovmoller(HovmollerGrid),
    TimeSection(TimeSectionGrid),
    VarResLatLon(VarResLatLonGrid),
    IrregularLatLon(IrregularLatLonGrid),
    EquatorialAzimuthalEquidistant(EquatorialAzimuthalEquidistantGrid),
    LamSubdomain(LamSubdomainInfo),
    BiFourier(BiFourierGridInfo),
    StretchedRotatedSh(StretchedRotatedShInfo),
    Ncep32769(Ncep32769Info),
    Grib1Local(Grib1LocalGridInfo),
}

// ============================================================================
// 10. Extended Section 3 Encoding Spec (Standard WMO Templates)
// ============================================================================

/// Extended Section 3 encoder specification attached via `Grib2EncodeSpec::extended_grid`.
#[derive(Debug, Clone, PartialEq)]
pub enum ExtendedGridSpec {
    AzimuthRange(AzimuthRangeGrid),
    Triangular(TriangularGrid),
    CrossSection(CrossSectionGrid),
    Hovmoller(HovmollerGrid),
    TimeSection(TimeSectionGrid),
    VarResLatLon(VarResLatLonGrid),
    IrregularLatLon(IrregularLatLonGrid),
    EquatorialAzimuthalEquidistant(EquatorialAzimuthalEquidistantGrid),
    MercatorLam {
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
        scanning: ScanningMode,
        nux: u32,
        ncx: u32,
        nuy: u32,
        ncy: u32,
    },
    PolarStereographicLam {
        nx: u32,
        ny: u32,
        lat_first: f64,
        lon_first: f64,
        lad: f64,
        lov: f64,
        dx_metres: f64,
        dy_metres: f64,
        south_pole_on_plane: bool,
        scanning: ScanningMode,
        nux: u32,
        ncx: u32,
        nuy: u32,
        ncy: u32,
    },
    LambertLam {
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
        scanning: ScanningMode,
        nux: u32,
        ncx: u32,
        nuy: u32,
        ncy: u32,
    },
    StretchedRotatedSh {
        j: u32,
        k: u32,
        m: u32,
        spectral_type: u8,
        spectral_mode: u8,
        lat_south_pole: f64,
        lon_south_pole: f64,
        angle_of_rotation: f64,
        lat_stretching_pole: f64,
        lon_stretching_pole: f64,
        stretching_factor: f64,
    },
    MercatorBiFourier {
        bf: BiFourierGridInfo,
        number_of_points: u32,
        lat_first: f64,
        lon_first: f64,
        lad: f64,
        lat_last: f64,
        lon_last: f64,
        orientation_of_grid: f64,
    },
    PolarStereographicBiFourier {
        bf: BiFourierGridInfo,
        number_of_points: u32,
        lat_first: f64,
        lon_first: f64,
        res_flags: u8,
        lad: f64,
        lov: f64,
        projection_centre_flag: u8,
    },
    LambertBiFourier {
        bf: BiFourierGridInfo,
        number_of_points: u32,
        lat_first: f64,
        lon_first: f64,
        lad: f64,
        lov: f64,
        projection_centre_flag: u8,
        latin1: f64,
        latin2: f64,
        lat_south_pole: f64,
        lon_south_pole: f64,
    },
}

impl ExtendedGridSpec {
    /// Expected `(number_of_points, ni, nj)` for message encoding.
    pub fn expected_points(&self) -> Result<(usize, Option<u32>, Option<u32>), EncodeError> {
        match self {
            Self::AzimuthRange(g) => Ok((
                checked_mul_encode(g.nb, g.nr, "azimuth_range")?,
                Some(g.nb),
                Some(g.nr),
            )),
            Self::Triangular(g) => Ok((g.effective_point_count(), Some(g.ni), Some(g.nd))),
            Self::CrossSection(g) => Ok((
                checked_mul_encode(g.nh, g.nv as u32, "cross_section")?,
                Some(g.nh),
                Some(g.nv as u32),
            )),
            Self::Hovmoller(g) => {
                let total = usize::try_from(g.nh)
                    .ok()
                    .and_then(|h| h.checked_mul(g.nt as usize))
                    .ok_or_else(|| EncodeError::InvalidParameter {
                        msg: "Hovmoller dimensions overflow usize".to_string(),
                    })?;
                Ok((total, u32::try_from(g.nh).ok(), Some(g.nt)))
            }
            Self::TimeSection(g) => Ok((
                checked_mul_encode(g.nt, g.nv as u32, "time_section")?,
                Some(g.nt),
                Some(g.nv as u32),
            )),
            Self::VarResLatLon(g) => Ok((
                checked_mul_encode(g.ni, g.nj, "varres_ll")?,
                Some(g.ni),
                Some(g.nj),
            )),
            Self::IrregularLatLon(g) => Ok((g.latitudes.len(), None, None)),
            Self::EquatorialAzimuthalEquidistant(g) => Ok((
                checked_mul_encode(g.nx, g.ny, "equatorial_azimuthal_equidistant")?,
                Some(g.nx),
                Some(g.ny),
            )),
            Self::MercatorLam { ni, nj, .. } => Ok((
                checked_mul_encode(*ni, *nj, "mercator_lam")?,
                Some(*ni),
                Some(*nj),
            )),
            Self::PolarStereographicLam { nx, ny, .. } => Ok((
                checked_mul_encode(*nx, *ny, "polar_stereographic_lam")?,
                Some(*nx),
                Some(*ny),
            )),
            Self::LambertLam { nx, ny, .. } => Ok((
                checked_mul_encode(*nx, *ny, "lambert_lam")?,
                Some(*nx),
                Some(*ny),
            )),
            Self::StretchedRotatedSh { j, k, m, .. } => {
                let pairs = if j == k && j == m {
                    ((*j as usize) + 1) * ((*j as usize) + 2) / 2
                } else {
                    let mut p = 0usize;
                    for mm in 0..=(*m as usize) {
                        let n_max = (*k as usize).min((*j as usize) + mm);
                        if n_max >= mm {
                            p += n_max - mm + 1;
                        }
                    }
                    p
                };
                Ok((pairs * 2, None, None))
            }
            Self::MercatorBiFourier {
                number_of_points, ..
            }
            | Self::PolarStereographicBiFourier {
                number_of_points, ..
            }
            | Self::LambertBiFourier {
                number_of_points, ..
            } => Ok((*number_of_points as usize, None, None)),
        }
    }
}

/// Build GRIB2 Section 3 bytes for an [`ExtendedGridSpec`].
pub fn build_extended_section3(
    spec: &Grib2EncodeSpec,
    ext: &ExtendedGridSpec,
) -> Result<Vec<u8>, EncodeError> {
    let earth_default = EarthShape::from_parts(
        spec.shape_of_the_earth,
        spec.earth_radius_metres,
        spec.earth_major_axis_metres,
        spec.earth_minor_axis_metres,
    )?;
    match ext {
        ExtendedGridSpec::AzimuthRange(g) => build_azimuth_range_section3(g),
        ExtendedGridSpec::Triangular(g) => build_triangular_grid_section3(g),
        ExtendedGridSpec::CrossSection(g) => build_cross_section_section3(g),
        ExtendedGridSpec::Hovmoller(g) => build_hovmoller_section3(g),
        ExtendedGridSpec::TimeSection(g) => build_time_section_section3(g),
        ExtendedGridSpec::VarResLatLon(g) => build_varres_latlon_section3(g),
        ExtendedGridSpec::IrregularLatLon(g) => build_irregular_latlon_section3(g),
        ExtendedGridSpec::EquatorialAzimuthalEquidistant(g) => {
            build_equatorial_azimuthal_equidistant_section3(g)
        }
        ExtendedGridSpec::MercatorLam {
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
            scanning,
            nux,
            ncx,
            nuy,
            ncy,
        } => {
            let n_pts = checked_mul_encode(*ni, *nj, "mercator_lam")? as u32;
            let mut s3 = init_sec3(88, n_pts, 13);
            write_earth_shape(&mut s3, &earth_default)?;
            s3[30..34].copy_from_slice(&ni.to_be_bytes());
            s3[34..38].copy_from_slice(&nj.to_be_bytes());
            s3[38..42].copy_from_slice(&encode_signed4(deg_micro_i64(*lat_first, "lat_first")?)?);
            s3[42..46].copy_from_slice(&encode_signed4(deg_micro_i64(*lon_first, "lon_first")?)?);
            s3[46] = scanning.to_res_byte(0x30);
            s3[47..51].copy_from_slice(&encode_signed4(deg_micro_i64(*lad, "lad")?)?);
            s3[51..55].copy_from_slice(&encode_signed4(deg_micro_i64(*lat_last, "lat_last")?)?);
            s3[55..59].copy_from_slice(&encode_signed4(deg_micro_i64(*lon_last, "lon_last")?)?);
            s3[59] = scanning.to_scan_byte();
            s3[60..64].copy_from_slice(
                &lon_micro_u32(*orientation_of_grid, "orientation")?.to_be_bytes(),
            );
            s3[64..68].copy_from_slice(&metres_to_mm_u32(*dx_metres, "dx_metres")?.to_be_bytes());
            s3[68..72].copy_from_slice(&metres_to_mm_u32(*dy_metres, "dy_metres")?.to_be_bytes());
            s3[72..76].copy_from_slice(&nux.to_be_bytes());
            s3[76..80].copy_from_slice(&ncx.to_be_bytes());
            s3[80..84].copy_from_slice(&nuy.to_be_bytes());
            s3[84..88].copy_from_slice(&ncy.to_be_bytes());
            Ok(s3)
        }
        ExtendedGridSpec::PolarStereographicLam {
            nx,
            ny,
            lat_first,
            lon_first,
            lad,
            lov,
            dx_metres,
            dy_metres,
            south_pole_on_plane,
            scanning,
            nux,
            ncx,
            nuy,
            ncy,
        } => {
            let n_pts = checked_mul_encode(*nx, *ny, "polar_stereographic_lam")? as u32;
            let mut s3 = init_sec3(81, n_pts, 23);
            write_earth_shape(&mut s3, &earth_default)?;
            s3[30..34].copy_from_slice(&nx.to_be_bytes());
            s3[34..38].copy_from_slice(&ny.to_be_bytes());
            s3[38..42].copy_from_slice(&encode_signed4(deg_micro_i64(*lat_first, "lat_first")?)?);
            s3[42..46].copy_from_slice(&lon_micro_u32(*lon_first, "lon_first")?.to_be_bytes());
            s3[46] = scanning.to_res_byte(0x30);
            s3[47..51].copy_from_slice(&encode_signed4(deg_micro_i64(*lad, "lad")?)?);
            s3[51..55].copy_from_slice(&encode_signed4(deg_micro_i64(*lov, "lov")?)?);
            s3[55..59].copy_from_slice(&metres_to_mm_u32(*dx_metres, "dx_metres")?.to_be_bytes());
            s3[59..63].copy_from_slice(&metres_to_mm_u32(*dy_metres, "dy_metres")?.to_be_bytes());
            s3[63] = if *south_pole_on_plane { 0x80 } else { 0 };
            s3[64] = scanning.to_scan_byte();
            s3[65..69].copy_from_slice(&nux.to_be_bytes());
            s3[69..73].copy_from_slice(&ncx.to_be_bytes());
            s3[73..77].copy_from_slice(&nuy.to_be_bytes());
            s3[77..81].copy_from_slice(&ncy.to_be_bytes());
            Ok(s3)
        }
        ExtendedGridSpec::LambertLam {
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
            scanning,
            nux,
            ncx,
            nuy,
            ncy,
        } => {
            let n_pts = checked_mul_encode(*nx, *ny, "lambert_lam")? as u32;
            let mut s3 = init_sec3(97, n_pts, 33);
            write_earth_shape(&mut s3, &earth_default)?;
            s3[30..34].copy_from_slice(&nx.to_be_bytes());
            s3[34..38].copy_from_slice(&ny.to_be_bytes());
            s3[38..42].copy_from_slice(&encode_signed4(deg_micro_i64(*lat_first, "lat_first")?)?);
            s3[42..46].copy_from_slice(&lon_micro_u32(*lon_first, "lon_first")?.to_be_bytes());
            s3[46] = scanning.to_res_byte(0x30);
            s3[47..51].copy_from_slice(&encode_signed4(deg_micro_i64(*lad, "lad")?)?);
            s3[51..55].copy_from_slice(&lon_micro_u32(*lov, "lov")?.to_be_bytes());
            s3[55..59].copy_from_slice(&metres_to_mm_u32(*dx_metres, "dx_metres")?.to_be_bytes());
            s3[59..63].copy_from_slice(&metres_to_mm_u32(*dy_metres, "dy_metres")?.to_be_bytes());
            s3[63] = if *south_pole_on_plane { 0x80 } else { 0 };
            s3[64] = scanning.to_scan_byte();
            s3[65..69].copy_from_slice(&encode_signed4(deg_micro_i64(*latin1, "latin1")?)?);
            s3[69..73].copy_from_slice(&encode_signed4(deg_micro_i64(*latin2, "latin2")?)?);
            s3[73..77].copy_from_slice(&encode_signed4(deg_micro_i64(
                *lat_south_pole,
                "lat_south_pole",
            )?)?);
            s3[77..81]
                .copy_from_slice(&lon_micro_u32(*lon_south_pole, "lon_south_pole")?.to_be_bytes());
            s3[81..85].copy_from_slice(&nux.to_be_bytes());
            s3[85..89].copy_from_slice(&ncx.to_be_bytes());
            s3[89..93].copy_from_slice(&nuy.to_be_bytes());
            s3[93..97].copy_from_slice(&ncy.to_be_bytes());
            Ok(s3)
        }
        ExtendedGridSpec::StretchedRotatedSh {
            j,
            k,
            m,
            spectral_type,
            spectral_mode,
            lat_south_pole,
            lon_south_pole,
            angle_of_rotation,
            lat_stretching_pole,
            lon_stretching_pole,
            stretching_factor,
        } => {
            let (n_pts, _, _) = ext.expected_points()?;
            let mut s3 = init_sec3(52, n_pts as u32, 53);
            s3[14..18].copy_from_slice(&j.to_be_bytes());
            s3[18..22].copy_from_slice(&k.to_be_bytes());
            s3[22..26].copy_from_slice(&m.to_be_bytes());
            s3[26] = *spectral_type;
            s3[27] = *spectral_mode;
            s3[28..32].copy_from_slice(&encode_signed4(deg_micro_i64(
                *lat_south_pole,
                "lat_south_pole",
            )?)?);
            s3[32..36]
                .copy_from_slice(&lon_micro_u32(*lon_south_pole, "lon_south_pole")?.to_be_bytes());
            s3[36..40].copy_from_slice(&(*angle_of_rotation as f32).to_be_bytes());
            s3[40..44].copy_from_slice(&encode_signed4(deg_micro_i64(
                *lat_stretching_pole,
                "lat_stretching_pole",
            )?)?);
            s3[44..48].copy_from_slice(&encode_signed4(deg_micro_i64(
                *lon_stretching_pole,
                "lon_stretching_pole",
            )?)?);
            s3[48..52].copy_from_slice(
                &((*stretching_factor * 1_000_000.0).round() as u32).to_be_bytes(),
            );
            Ok(s3)
        }
        ExtendedGridSpec::MercatorBiFourier {
            bf,
            number_of_points,
            lat_first,
            lon_first,
            lad,
            lat_last,
            lon_last,
            orientation_of_grid,
        } => {
            let mut s3 = init_sec3(112, *number_of_points, 61);
            write_bifourier_prefix(&mut s3, bf)?;
            s3[88..92].copy_from_slice(&encode_signed4(deg_micro_i64(*lat_first, "lat_first")?)?);
            s3[92..96].copy_from_slice(&encode_signed4(deg_micro_i64(*lon_first, "lon_first")?)?);
            s3[96..100].copy_from_slice(&encode_signed4(deg_micro_i64(*lad, "lad")?)?);
            s3[100..104].copy_from_slice(&encode_signed4(deg_micro_i64(*lat_last, "lat_last")?)?);
            s3[104..108].copy_from_slice(&encode_signed4(deg_micro_i64(*lon_last, "lon_last")?)?);
            s3[108..112].copy_from_slice(
                &lon_micro_u32(*orientation_of_grid, "orientation")?.to_be_bytes(),
            );
            Ok(s3)
        }
        ExtendedGridSpec::PolarStereographicBiFourier {
            bf,
            number_of_points,
            lat_first,
            lon_first,
            res_flags,
            lad,
            lov,
            projection_centre_flag,
        } => {
            let mut s3 = init_sec3(106, *number_of_points, 62);
            write_bifourier_prefix(&mut s3, bf)?;
            s3[88..92].copy_from_slice(&encode_signed4(deg_micro_i64(*lat_first, "lat_first")?)?);
            s3[92..96].copy_from_slice(&lon_micro_u32(*lon_first, "lon_first")?.to_be_bytes());
            s3[96] = *res_flags;
            s3[97..101].copy_from_slice(&encode_signed4(deg_micro_i64(*lad, "lad")?)?);
            s3[101..105].copy_from_slice(&encode_signed4(deg_micro_i64(*lov, "lov")?)?);
            s3[105] = *projection_centre_flag;
            Ok(s3)
        }
        ExtendedGridSpec::LambertBiFourier {
            bf,
            number_of_points,
            lat_first,
            lon_first,
            lad,
            lov,
            projection_centre_flag,
            latin1,
            latin2,
            lat_south_pole,
            lon_south_pole,
        } => {
            let mut s3 = init_sec3(121, *number_of_points, 63);
            write_bifourier_prefix(&mut s3, bf)?;
            s3[88..92].copy_from_slice(&encode_signed4(deg_micro_i64(*lat_first, "lat_first")?)?);
            s3[92..96].copy_from_slice(&lon_micro_u32(*lon_first, "lon_first")?.to_be_bytes());
            s3[96..100].copy_from_slice(&encode_signed4(deg_micro_i64(*lad, "lad")?)?);
            s3[100..104].copy_from_slice(&lon_micro_u32(*lov, "lov")?.to_be_bytes());
            s3[104] = *projection_centre_flag;
            s3[105..109].copy_from_slice(&encode_signed4(deg_micro_i64(*latin1, "latin1")?)?);
            s3[109..113].copy_from_slice(&encode_signed4(deg_micro_i64(*latin2, "latin2")?)?);
            s3[113..117].copy_from_slice(&encode_signed4(deg_micro_i64(
                *lat_south_pole,
                "lat_south_pole",
            )?)?);
            s3[117..121]
                .copy_from_slice(&lon_micro_u32(*lon_south_pole, "lon_south_pole")?.to_be_bytes());
            Ok(s3)
        }
    }
}

// ============================================================================
// 11. Structured `grid_spec()` Enrichment Helper
// ============================================================================

/// Strongly-typed value used by [`grid_spec_enrichment`] for Python/Rust metadata consumers.
#[derive(Debug, Clone, PartialEq)]
pub enum GridSpecField {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    FloatList(Vec<f64>),
    IntList(Vec<i64>),
}

/// Return template-specific structured key/value enrichment for `GridInfo::grid_spec()`
/// across all Issue #22 & #25 grids.
pub fn grid_spec_enrichment(grid: &GridInfo) -> Vec<(&'static str, GridSpecField)> {
    let mut out: Vec<(&'static str, GridSpecField)> = Vec::new();
    let Some(ext) = grid.ext.as_deref() else {
        let _ = gaussian_latitudes;
        return out;
    };
    match ext {
        ExtendedGridInfo::AzimuthRange(r) => {
            out.push(("Nb", GridSpecField::Int(r.nb as i64)));
            out.push(("Nr", GridSpecField::Int(r.nr as i64)));
            out.push(("lat_centre", GridSpecField::Float(r.lat_centre)));
            out.push(("lon_centre", GridSpecField::Float(r.lon_centre)));
            out.push(("dx_m", GridSpecField::Float(r.dx_metres)));
            out.push(("dstart_m", GridSpecField::Float(r.dstart_metres)));
            out.push(("ranges_m", GridSpecField::FloatList(r.range_bins_m())));
            out.push(("azimuths_deg", GridSpecField::FloatList(r.azimuths_deg())));
            out.push((
                "starting_azimuths_deg",
                GridSpecField::FloatList(r.starting_azimuths_deg()),
            ));
            out.push((
                "azimuthal_widths_deg",
                GridSpecField::FloatList(r.azimuthal_widths_deg()),
            ));
        }
        ExtendedGridInfo::Triangular(t) => {
            out.push(("n2", GridSpecField::Int(t.n2 as i64)));
            out.push(("n3", GridSpecField::Int(t.n3 as i64)));
            out.push(("Ni", GridSpecField::Int(t.ni as i64)));
            out.push(("nd", GridSpecField::Int(t.nd as i64)));
            out.push(("nt", GridSpecField::Int(t.nt as i64)));
            out.push(("lat_pole", GridSpecField::Float(t.lat_pole)));
            out.push(("lon_pole", GridSpecField::Float(t.lon_pole)));
            out.push((
                "lon_first_diamond",
                GridSpecField::Float(t.lon_first_diamond),
            ));
            out.push((
                "grid_point_position",
                GridSpecField::Int(t.grid_point_position as i64),
            ));
            out.push((
                "numbering_order_of_diamonds",
                GridSpecField::Int(t.numbering_order_of_diamonds as i64),
            ));
            out.push((
                "scanning_mode_for_one_diamond",
                GridSpecField::Int(t.scanning_mode_for_one_diamond as i64),
            ));
        }
        ExtendedGridInfo::CrossSection(cs) => {
            out.push(("nh", GridSpecField::Int(cs.nh as i64)));
            out.push(("nv", GridSpecField::Int(cs.nv as i64)));
            out.push(("lat_first", GridSpecField::Float(cs.lat_first)));
            out.push(("lon_first", GridSpecField::Float(cs.lon_first)));
            out.push(("lat_last", GridSpecField::Float(cs.lat_last)));
            out.push(("lon_last", GridSpecField::Float(cs.lon_last)));
            out.push((
                "type_of_horizontal_line",
                GridSpecField::Int(cs.type_of_horizontal_line as i64),
            ));
            out.push((
                "meaning_of_vertical_coordinate",
                GridSpecField::Int(cs.meaning_of_vertical_coordinate as i64),
            ));
            out.push((
                "vertical_coordinate_mode",
                GridSpecField::Int(cs.vertical_coordinate_mode as i64),
            ));
            out.push((
                "vertical_coords",
                GridSpecField::FloatList(cs.vertical_coords()),
            ));
        }
        ExtendedGridInfo::Hovmoller(h) => {
            out.push(("nh", GridSpecField::Int(h.nh as i64)));
            out.push(("nt", GridSpecField::Int(h.nt as i64)));
            out.push(("lat_first", GridSpecField::Float(h.lat_first)));
            out.push(("lon_first", GridSpecField::Float(h.lon_first)));
            out.push(("lat_last", GridSpecField::Float(h.lat_last)));
            out.push(("lon_last", GridSpecField::Float(h.lon_last)));
            out.push((
                "type_of_horizontal_line",
                GridSpecField::Int(h.type_of_horizontal_line as i64),
            ));
            out.push((
                "offset_from_ref_first_time",
                GridSpecField::Int(h.offset_from_ref_first_time as i64),
            ));
            out.push((
                "time_increment",
                GridSpecField::Int(h.time_increment as i64),
            ));
            out.push(("year", GridSpecField::Int(h.year as i64)));
            out.push(("month", GridSpecField::Int(h.month as i64)));
            out.push(("day", GridSpecField::Int(h.day as i64)));
            out.push(("hour", GridSpecField::Int(h.hour as i64)));
            out.push(("minute", GridSpecField::Int(h.minute as i64)));
            out.push(("second", GridSpecField::Int(h.second as i64)));
        }
        ExtendedGridInfo::TimeSection(ts) => {
            out.push(("nt", GridSpecField::Int(ts.nt as i64)));
            out.push(("nv", GridSpecField::Int(ts.nv as i64)));
            out.push((
                "offset_from_ref_first_time",
                GridSpecField::Int(ts.offset_from_ref_first_time as i64),
            ));
            out.push((
                "time_increment",
                GridSpecField::Int(ts.time_increment as i64),
            ));
            out.push(("year", GridSpecField::Int(ts.year as i64)));
            out.push(("month", GridSpecField::Int(ts.month as i64)));
            out.push(("day", GridSpecField::Int(ts.day as i64)));
            out.push(("hour", GridSpecField::Int(ts.hour as i64)));
            out.push(("minute", GridSpecField::Int(ts.minute as i64)));
            out.push(("second", GridSpecField::Int(ts.second as i64)));
            out.push((
                "vertical_coords",
                GridSpecField::FloatList(ts.vertical_coords()),
            ));
        }
        ExtendedGridInfo::VarResLatLon(v) => {
            out.push(("ni", GridSpecField::Int(v.ni as i64)));
            out.push(("nj", GridSpecField::Int(v.nj as i64)));
            out.push(("is_rotated", GridSpecField::Bool(v.is_rotated)));
            out.push((
                "latitudes_1d",
                GridSpecField::FloatList(v.latitudes.clone()),
            ));
            out.push((
                "longitudes_1d",
                GridSpecField::FloatList(v.longitudes.clone()),
            ));
            if let Some(sp_lat) = v.lat_south_pole {
                out.push(("lat_south_pole", GridSpecField::Float(sp_lat)));
            }
            if let Some(sp_lon) = v.lon_south_pole {
                out.push(("lon_south_pole", GridSpecField::Float(sp_lon)));
            }
            if let Some(ang) = v.angle_of_rotation {
                out.push(("angle_of_rotation", GridSpecField::Float(ang)));
            }
        }
        ExtendedGridInfo::IrregularLatLon(ir) => {
            out.push((
                "number_of_points",
                GridSpecField::Int(ir.latitudes.len() as i64),
            ));
            out.push(("latitudes", GridSpecField::FloatList(ir.latitudes.clone())));
            out.push((
                "longitudes",
                GridSpecField::FloatList(ir.longitudes.clone()),
            ));
        }
        ExtendedGridInfo::EquatorialAzimuthalEquidistant(eq) => {
            out.push(("ni", GridSpecField::Int(eq.nx as i64)));
            out.push(("nj", GridSpecField::Int(eq.ny as i64)));
            out.push(("lat_tangency", GridSpecField::Float(eq.lat_tangency)));
            out.push(("lon_tangency", GridSpecField::Float(eq.lon_tangency)));
            out.push(("dx_m", GridSpecField::Float(eq.dx_metres)));
            out.push(("dy_m", GridSpecField::Float(eq.dy_metres)));
            out.push((
                "projection_centre_flag",
                GridSpecField::Int(eq.projection_centre_flag as i64),
            ));
        }
        ExtendedGridInfo::LamSubdomain(lam) => {
            out.push(("nux", GridSpecField::Int(lam.nux as i64)));
            out.push(("ncx", GridSpecField::Int(lam.ncx as i64)));
            out.push(("nuy", GridSpecField::Int(lam.nuy as i64)));
            out.push(("ncy", GridSpecField::Int(lam.ncy as i64)));
        }
        ExtendedGridInfo::BiFourier(bf) => {
            out.push(("spectral_type", GridSpecField::Int(bf.spectral_type as i64)));
            out.push(("bifourier_n", GridSpecField::Int(bf.n as i64)));
            out.push(("bifourier_m", GridSpecField::Int(bf.m as i64)));
            out.push((
                "bifourier_truncation_type",
                GridSpecField::Int(bf.truncation_type as i64),
            ));
            out.push((
                "bifourier_truncation",
                GridSpecField::Str(bf.truncation_name().to_string()),
            ));
            out.push(("lx_m", GridSpecField::Int(bf.lx_m as i64)));
            out.push(("lux_m", GridSpecField::Int(bf.lux_m as i64)));
            out.push(("lcx_m", GridSpecField::Int(bf.lcx_m as i64)));
            out.push(("ly_m", GridSpecField::Int(bf.ly_m as i64)));
            out.push(("luy_m", GridSpecField::Int(bf.luy_m as i64)));
            out.push(("lcy_m", GridSpecField::Int(bf.lcy_m as i64)));
        }
        ExtendedGridInfo::StretchedRotatedSh(sh) => {
            out.push(("spectral_type", GridSpecField::Int(sh.spectral_type as i64)));
            out.push(("spectral_mode", GridSpecField::Int(sh.spectral_mode as i64)));
            if let Some(v) = sh.lat_south_pole {
                out.push(("lat_south_pole", GridSpecField::Float(v)));
            }
            if let Some(v) = sh.lon_south_pole {
                out.push(("lon_south_pole", GridSpecField::Float(v)));
            }
            if let Some(v) = sh.angle_of_rotation {
                out.push(("angle_of_rotation", GridSpecField::Float(v)));
            }
            if let Some(v) = sh.lat_stretching_pole {
                out.push(("lat_stretching_pole", GridSpecField::Float(v)));
            }
            if let Some(v) = sh.lon_stretching_pole {
                out.push(("lon_stretching_pole", GridSpecField::Float(v)));
            }
            if let Some(v) = sh.stretching_factor {
                out.push(("stretching_factor", GridSpecField::Float(v)));
            }
        }
        ExtendedGridInfo::Ncep32769(n) => {
            out.push((
                "centreLatitudeInDegrees",
                GridSpecField::Float(n.centre_latitude_deg),
            ));
            out.push((
                "centreLongitudeInDegrees",
                GridSpecField::Float(n.centre_longitude_deg),
            ));
            if let Some(di) = n.di {
                out.push(("Di", GridSpecField::Int(i64::from(di))));
            }
            if let Some(dj) = n.dj {
                out.push(("Dj", GridSpecField::Int(i64::from(dj))));
            }
            out.push((
                "latitudeOfGridPoints",
                GridSpecField::Int(i64::from(n.latitude_of_grid_points)),
            ));
            out.push((
                "longitudeOfGridPoints",
                GridSpecField::Int(i64::from(n.longitude_of_grid_points)),
            ));
            out.push((
                "scanning_mode",
                GridSpecField::Int(i64::from(n.scanning_mode)),
            ));
            out.push((
                "staggered",
                GridSpecField::Bool((n.scanning_mode & 0x0f) != 0),
            ));
        }
        ExtendedGridInfo::Grib1Local(loc) => match loc {
            Grib1LocalGridInfo::Ocean192_98 { ni, nj, lat_first } => {
                out.push(("ni", GridSpecField::Int(*ni as i64)));
                out.push(("nj", GridSpecField::Int(*nj as i64)));
                out.push(("lat_first", GridSpecField::Float(*lat_first)));
            }
            Grib1LocalGridInfo::QuasiRegular193_98 {
                nrj,
                nj,
                lar1,
                lor1,
                lar2,
                lor2,
            } => {
                if let Some(v) = nrj {
                    out.push(("nrj", GridSpecField::Int(*v as i64)));
                }
                out.push(("nj", GridSpecField::Int(*nj as i64)));
                out.push(("lar1", GridSpecField::Float(*lar1)));
                out.push(("lor1", GridSpecField::Float(*lor1)));
                out.push(("lar2", GridSpecField::Float(*lar2)));
                out.push(("lor2", GridSpecField::Float(*lor2)));
            }
            Grib1LocalGridInfo::Historical { drt, name } => {
                out.push(("data_representation_type", GridSpecField::Int(*drt as i64)));
                out.push((
                    "historical_grid_name",
                    GridSpecField::Str((*name).to_string()),
                ));
            }
        },
    }
    let _ = EPS;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::sections::build_section3;
    use crate::grid::{
        build_grid_coordinates, grid_family_and_name, parse_grib1_grid,
        parse_grib1_grid_with_centre, parse_grib2_grid, GridCoordinates,
    };

    fn hex_to_bytes(hex: &str) -> Vec<u8> {
        assert_eq!(hex.len() % 2, 0);
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn gdt_3_120_azimuth_range_roundtrip_axes_and_latlons() {
        let ec_s3 = hex_to_bytes(
            "0000002f0300000001f000000078000000040000000202160ec007270e00000001f4000000fa008032006403848096",
        );
        let parsed = parse_azimuth_range(&ec_s3).unwrap();
        assert_eq!(parsed.nb, 4);
        assert_eq!(parsed.nr, 2);
        assert!((parsed.lat_centre - 35.0).abs() < 1e-12);
        assert!((parsed.lon_centre - 120.0).abs() < 1e-12);
        assert!((parsed.dx_metres - 500.0).abs() < 1e-12);
        assert!((parsed.dstart_metres - 250.0).abs() < 1e-12);
        assert_eq!(parsed.radials.len(), 2);
        assert!((parsed.radials[0].starting_azimuth_deg - (-5.0)).abs() < 1e-12);
        assert!((parsed.radials[0].azimuthal_width_deg - 1.0).abs() < 1e-12);
        assert!((parsed.radials[0].center_azimuth_deg - 355.5).abs() < 1e-12);
        assert!((parsed.radials[1].starting_azimuth_deg - 90.0).abs() < 1e-12);
        assert!((parsed.radials[1].azimuthal_width_deg - (-1.5)).abs() < 1e-12);
        assert!((parsed.radials[1].center_azimuth_deg - 89.25).abs() < 1e-12);

        // Range bins: 250 + (0.5, 1.5, 2.5, 3.5)*500 = 500, 1000, 1500, 2000 m
        assert_eq!(parsed.range_bins_m(), vec![500.0, 1000.0, 1500.0, 2000.0]);

        let info = parse_grib2_grid(&ec_s3, 0);
        assert_eq!(info.grid_type, "azimuth_range");
        assert_eq!(grid_family_and_name(&info).0, "azimuth_range");
        let coords = build_grid_coordinates(&info).unwrap();
        match coords {
            GridCoordinates::Regular2D {
                ny,
                nx,
                latitudes,
                longitudes,
            } => {
                assert_eq!((ny, nx), (2, 4));
                assert_eq!(latitudes.len(), 8);
                assert_eq!(longitudes.len(), 8);
                // Radial 0 points ~355.5 deg (northward), so lat > 35.0 and increasing with bin
                assert!(latitudes[0] > 35.0);
                assert!(latitudes[3] > latitudes[0]);
                // Radial 1 points ~89.25 deg (eastward), so lon > 120.0 and increasing with bin
                assert!(longitudes[4] > 120.0);
                assert!(longitudes[7] > longitudes[4]);
            }
            other => panic!("expected Regular2D, got {other:?}"),
        }

        let enrich = grid_spec_enrichment(&info);
        assert!(enrich.iter().any(|(k, _)| *k == "Nb"));
        assert!(enrich.iter().any(|(k, _)| *k == "ranges_m"));
        assert!(enrich.iter().any(|(k, _)| *k == "azimuths_deg"));

        let mut enc_spec = Grib2EncodeSpec::default();
        enc_spec.extended_grid = Some(ExtendedGridSpec::AzimuthRange(parsed));
        let rebuilt = build_section3(&enc_spec).unwrap();
        assert_eq!(&rebuilt[14..], &ec_s3[14..]);
        assert_eq!(u32_be(&rebuilt[6..10]), 8);
    }

    #[test]
    fn gdt_3_100_triangular_grid_roundtrip_and_coords() {
        let ec_s3 = hex_to_bytes(
            "000000260300000001f000000064030100180a055d4a8000000000022551000000000000186a",
        );
        let parsed = parse_triangular_grid(&ec_s3).unwrap();
        assert_eq!(parsed.n2, 3);
        assert_eq!(parsed.n3, 1);
        assert_eq!(parsed.ni, 24);
        assert_eq!(parsed.nd, 10);
        assert!((parsed.lat_pole - 90.0).abs() < 1e-12);
        assert!((parsed.lon_pole - 0.0).abs() < 1e-12);
        assert!((parsed.lon_first_diamond - 36.0).abs() < 1e-12);
        assert_eq!(parsed.nt, 6250);

        let info = parse_grib2_grid(&ec_s3, 0);
        assert_eq!(info.grid_type, "triangular_grid");
        assert_eq!(
            grid_family_and_name(&info),
            ("triangular", Some("T_ico_24".to_string()), None)
        );
        let coords = build_grid_coordinates(&info).unwrap();
        match coords {
            GridCoordinates::Reduced1D {
                latitudes,
                longitudes,
            } => {
                assert_eq!(latitudes.len(), 6250);
                assert_eq!(longitudes.len(), 6250);
                // First point of diamond 0 is North Pole (90.0 deg)
                assert!((latitudes[0] - 90.0).abs() < 1e-9);
                // Last point of diamond 9 is South Pole (-90.0 deg)
                assert!((latitudes[6249] + 90.0).abs() < 1e-9);
            }
            other => panic!("expected Reduced1D, got {other:?}"),
        }

        let mut enc_spec = Grib2EncodeSpec::default();
        enc_spec.extended_grid = Some(ExtendedGridSpec::Triangular(parsed));
        let rebuilt = build_section3(&enc_spec).unwrap();
        assert_eq!(&rebuilt[14..], &ec_s3[14..]);
        assert_eq!(u32_be(&rebuilt[6..10]), 6250);
    }

    #[test]
    fn gdt_3_1000_1100_1200_sections_roundtrip_and_axes() {
        // 3.1000 cross_section
        let ec_1000 = hex_to_bytes(
            "000000420300000001f0000003e800ffffffffffffffffffffffffffffff0000000400000000ffffffff0098968001312d000002625a0002faf08001000300000000",
        );
        let cs = parse_cross_section(&ec_1000).unwrap();
        assert_eq!((cs.nh, cs.nv), (4, 3));
        assert_eq!(cs.type_of_horizontal_line, 1);
        let (hlats, hlons) = cs.horizontal_latlons().unwrap();
        assert_eq!(hlats.len(), 4);
        assert!((hlats[0] - 10.0).abs() < 1e-9);
        assert!((hlats[3] - 40.0).abs() < 1e-9);
        assert!((hlons[0] - 20.0).abs() < 1e-9);
        assert!((hlons[3] - 50.0).abs() < 1e-9);

        let info_1000 = parse_grib2_grid(&ec_1000, 0);
        assert_eq!(info_1000.grid_type, "cross_section");
        assert!(matches!(
            build_grid_coordinates(&info_1000).unwrap(),
            GridCoordinates::Regular2D { ny: 3, nx: 4, .. }
        ));
        let mut cs_enc = cs.clone();
        cs_enc.vertical_coordinate_mode = 1;
        cs_enc.coefficients = vec![1000.0, -250.0];
        assert_eq!(cs_enc.vertical_coords(), vec![1000.0, 750.0, 500.0]);
        let mut enc_spec = Grib2EncodeSpec::default();
        enc_spec.extended_grid = Some(ExtendedGridSpec::CrossSection(cs));
        assert_eq!(&build_section3(&enc_spec).unwrap()[14..], &ec_1000[14..]);

        // 3.1100 Hovmoller
        let ec_1100 = hex_to_bytes(
            "000000530300000001f00000044c00ffffffffffffffffffffffffffffff000000000400000000ffffffff0098968001312d00000098968002faf0800000000003000000000000000000000007e805010c0000",
        );
        let hov = parse_hovmoller(&ec_1100).unwrap();
        assert_eq!((hov.nh, hov.nt), (4, 3));
        assert_eq!((hov.year, hov.month, hov.day), (2024, 5, 1));
        let info_1100 = parse_grib2_grid(&ec_1100, 0);
        assert_eq!(info_1100.grid_type, "Hovmoller");
        assert!(matches!(
            build_grid_coordinates(&info_1100).unwrap(),
            GridCoordinates::Regular2D { ny: 3, nx: 4, .. }
        ));
        enc_spec.extended_grid = Some(ExtendedGridSpec::Hovmoller(hov));
        assert_eq!(&build_section3(&enc_spec).unwrap()[14..], &ec_1100[14..]);

        // 3.1200 time_section
        let ec_1200 = hex_to_bytes(
            "0000002a0300000001f0000004b000000004000000000000000000000007e805010c0000000300000000",
        );
        let ts = parse_time_section(&ec_1200).unwrap();
        assert_eq!((ts.nt, ts.nv), (4, 3));
        let info_1200 = parse_grib2_grid(&ec_1200, 0);
        assert_eq!(info_1200.grid_type, "time_section");
        assert!(matches!(
            build_grid_coordinates(&info_1200).unwrap(),
            GridCoordinates::UnsupportedProjection { .. }
        ));
        enc_spec.extended_grid = Some(ExtendedGridSpec::TimeSection(ts));
        assert_eq!(&build_section3(&enc_spec).unwrap()[14..], &ec_1200[14..]);
    }

    #[test]
    fn gdt_3_4_3_5_3_130_varres_and_irregular_roundtrip() {
        let ec_4 = hex_to_bytes(
            "000000400300000001f00000000400ffffffffffffffffffffffffffffff000000020000000200000000ffffffff3000000f4240001e8480002dc6c0003d0900",
        );
        let v4 = parse_varres_latlon(&ec_4).unwrap();
        assert!(!v4.is_rotated);
        assert_eq!(v4.longitudes, vec![1.0, 2.0]);
        assert_eq!(v4.latitudes, vec![3.0, 4.0]);
        let info4 = parse_grib2_grid(&ec_4, 0);
        assert_eq!(info4.grid_type, "varres_ll");
        match build_grid_coordinates(&info4).unwrap() {
            GridCoordinates::Regular1D {
                latitudes,
                longitudes,
            } => {
                assert_eq!(latitudes, vec![3.0, 4.0]);
                assert_eq!(longitudes, vec![1.0, 2.0]);
            }
            other => panic!("expected Regular1D, got {other:?}"),
        }
        let mut enc_spec = Grib2EncodeSpec::default();
        enc_spec.extended_grid = Some(ExtendedGridSpec::VarResLatLon(v4));
        assert_eq!(&build_section3(&enc_spec).unwrap()[14..], &ec_4[14..]);

        let ec_5 = hex_to_bytes(
            "0000004c0300000001f00000000500ffffffffffffffffffffffffffffff000000020000000200000000ffffffff3000000f4240001e8480002dc6c0003d090081c9c3800098968040a00000",
        );
        let v5 = parse_varres_latlon(&ec_5).unwrap();
        assert!(v5.is_rotated);
        assert!((v5.lat_south_pole.unwrap() - (-30.0)).abs() < 1e-12);
        assert!((v5.lon_south_pole.unwrap() - 10.0).abs() < 1e-12);
        assert!((v5.angle_of_rotation.unwrap() - 5.0).abs() < 1e-6);
        let info5 = parse_grib2_grid(&ec_5, 0);
        assert_eq!(info5.grid_type, "varres_rotated_ll");
        assert!(matches!(
            build_grid_coordinates(&info5).unwrap(),
            GridCoordinates::Regular2D { ny: 2, nx: 2, .. }
        ));
        enc_spec.extended_grid = Some(ExtendedGridSpec::VarResLatLon(v5));
        assert_eq!(&build_section3(&enc_spec).unwrap()[14..], &ec_5[14..]);

        let ec_130 = hex_to_bytes(
            "0000002e0300000000020000008200ffffffffffffffffffffffffffffff0098968001c9c38081312d0082625a00",
        );
        let ir = parse_irregular_latlon(&ec_130).unwrap();
        assert_eq!(ir.latitudes, vec![10.0, -20.0]);
        assert_eq!(ir.longitudes, vec![30.0, -40.0]);
        let info130 = parse_grib2_grid(&ec_130, 0);
        assert_eq!(info130.grid_type, "irregular_latlon");
        match build_grid_coordinates(&info130).unwrap() {
            GridCoordinates::Reduced1D {
                latitudes,
                longitudes,
            } => {
                assert_eq!(latitudes, vec![10.0, -20.0]);
                assert_eq!(longitudes, vec![30.0, -40.0]);
            }
            other => panic!("expected Reduced1D, got {other:?}"),
        }
        enc_spec.extended_grid = Some(ExtendedGridSpec::IrregularLatLon(ir));
        assert_eq!(build_section3(&enc_spec).unwrap(), ec_130);
    }

    #[test]
    fn gdt_3_13_23_33_lam_and_3_61_62_63_bifourier_and_3_53_and_3_110() {
        // 3.13, 3.23, 3.33
        let ec_13 = hex_to_bytes(
            "000000580300000001f00000000d00ffffffffffffffffffffffffffffff0000000300000003039387000000000030000000000000000001c9c3800000000000000000000000000000000002000000010000000200000001",
        );
        let info13 = parse_grib2_grid(&ec_13, 0);
        assert_eq!(info13.grid_type, "mercator_lam");
        assert!(matches!(
            info13.ext.as_deref(),
            Some(ExtendedGridInfo::LamSubdomain(LamSubdomainInfo {
                base_gdt: 13,
                nux: 2,
                ncx: 1,
                nuy: 2,
                ncy: 1
            }))
        ));

        let ec_23 = hex_to_bytes(
            "000000510300000000090000001700ffffffffffffffffffffffffffffff00000003000000030393870000000000300000000000000000001e8480001e8480000000000002000000010000000200000001",
        );
        let info23 = parse_grib2_grid(&ec_23, 0);
        assert_eq!(info23.grid_type, "polar_stereographic_lam");
        assert!(matches!(
            build_grid_coordinates(&info23).unwrap(),
            GridCoordinates::Regular2D { ny: 3, nx: 3, .. }
        ));

        let ec_33 = hex_to_bytes(
            "000000610300000000090000002100ffffffffffffffffffffffffffffff00000003000000030393870000000000300000000000000000001e8480001e848000000000000000000000000000000000000000000002000000010000000200000001",
        );
        let info33_meta = parse_grib2_grid(&ec_33, 0);
        assert_eq!(info33_meta.grid_type, "lambert_lam");
        assert!(matches!(
            info33_meta.ext.as_deref(),
            Some(ExtendedGridInfo::LamSubdomain(LamSubdomainInfo {
                base_gdt: 33,
                nux: 2,
                ncx: 1,
                nuy: 2,
                ncy: 1
            }))
        ));

        let mut enc_spec = Grib2EncodeSpec::default();
        enc_spec.shape_of_the_earth = 0;
        enc_spec.extended_grid = Some(ExtendedGridSpec::LambertLam {
            nx: 2,
            ny: 2,
            lat_first: 45.0,
            lon_first: 10.0,
            lad: 45.0,
            lov: 0.0,
            dx_metres: 10_000.0,
            dy_metres: 10_000.0,
            latin1: 45.0,
            latin2: 45.0,
            lat_south_pole: 0.0,
            lon_south_pole: 0.0,
            south_pole_on_plane: false,
            scanning: ScanningMode {
                j_scans_positively: true,
                ..Default::default()
            },
            nux: 2,
            ncx: 1,
            nuy: 2,
            ncy: 1,
        });
        let built_33 = build_section3(&enc_spec).unwrap();
        let info33 = parse_grib2_grid(&built_33, 0);
        match build_grid_coordinates(&info33).unwrap() {
            GridCoordinates::Regular2D {
                ny,
                nx,
                latitudes,
                longitudes,
            } => {
                assert_eq!((ny, nx), (2, 2));
                // Matches ecCodes 2.50.0 GDT 3.33 iterator
                assert!((latitudes[0] - 45.0).abs() < 1e-6);
                assert!((latitudes[1] - 44.98885361).abs() < 1e-5);
                assert!((latitudes[2] - 45.08929653).abs() < 1e-5);
                assert!((latitudes[3] - 45.07813275).abs() < 1e-5);
                assert!((longitudes[0] - 10.0).abs() < 1e-6);
                assert!((longitudes[1] - 10.12626141).abs() < 1e-5);
                assert!((longitudes[2] - 10.01568944).abs() < 1e-5);
                assert!((longitudes[3] - 10.14214483).abs() < 1e-5);
            }
            other => panic!("expected Regular2D, got {other:?}"),
        }

        // Also test MercatorLam and PolarStereographicLam encoding round-trips
        enc_spec.extended_grid = Some(ExtendedGridSpec::MercatorLam {
            ni: 2,
            nj: 2,
            lat_first: 10.0,
            lon_first: 20.0,
            lat_last: 11.0,
            lon_last: 21.0,
            lad: 0.0,
            orientation_of_grid: 0.0,
            dx_metres: 10_000.0,
            dy_metres: 10_000.0,
            scanning: ScanningMode {
                j_scans_positively: true,
                ..Default::default()
            },
            nux: 2,
            ncx: 1,
            nuy: 2,
            ncy: 1,
        });
        let info_13_enc = parse_grib2_grid(&build_section3(&enc_spec).unwrap(), 0);
        assert_eq!(info_13_enc.grid_type, "mercator_lam");
        assert!(matches!(
            build_grid_coordinates(&info_13_enc).unwrap(),
            GridCoordinates::Regular2D { ny: 2, nx: 2, .. }
        ));

        enc_spec.extended_grid = Some(ExtendedGridSpec::PolarStereographicLam {
            nx: 2,
            ny: 2,
            lat_first: 60.0,
            lon_first: 0.0,
            lad: 60.0,
            lov: 0.0,
            dx_metres: 10_000.0,
            dy_metres: 10_000.0,
            south_pole_on_plane: false,
            scanning: ScanningMode::default(),
            nux: 2,
            ncx: 1,
            nuy: 2,
            ncy: 1,
        });
        let info_23_enc = parse_grib2_grid(&build_section3(&enc_spec).unwrap(), 0);
        assert_eq!(info_23_enc.grid_type, "polar_stereographic_lam");
        assert!(matches!(
            build_grid_coordinates(&info_23_enc).unwrap(),
            GridCoordinates::Regular2D { ny: 2, nx: 2, .. }
        ));

        // 3.61, 3.62, 3.63
        let ec_61 = hex_to_bytes(
            "000000700300000000700000003d0200000004000000065800000000000003e80000000000000000000000000000000000000000000007d00000000000000000000000000000000006ffffffffffffffffffffffffffffff02aea540804c4b4002bde78002dc6c00004c4b4000000000",
        );
        let info61 = parse_grib2_grid(&ec_61, 0);
        assert_eq!(info61.grid_type, "mercator_bf");
        assert_eq!(
            (info61.j_param, info61.k_param, info61.m_param),
            (Some(4), Some(6), Some(88))
        );
        assert!((info61.lat_first.unwrap() - 45.0).abs() < 1e-9);
        assert!((info61.lon_first.unwrap() - (-5.0)).abs() < 1e-9);

        let ec_62 = hex_to_bytes(
            "0000006a0300000000700000003e0200000004000000064d00000000000007d00000000000000000000000000000000000000000000000000000000000000000000000000000000006ffffffffffffffffffffffffffffff02faf0800098968000039387008098968000",
        );
        let info62 = parse_grib2_grid(&ec_62, 0);
        assert_eq!(info62.grid_type, "polar_stereographic_bf");
        assert_eq!(
            (info62.j_param, info62.k_param, info62.m_param),
            (Some(4), Some(6), Some(77))
        );

        let ec_63 = hex_to_bytes(
            "000000790300000000700000003f0200000004000000075800000000000007d00000000000000000000000000000000000000000000000000000000000000000000000000000000006ffffffffffffffffffffffffffffff040ca3b1017fe1850000000001967e80000403d5000403d5000000000000000000",
        );
        let info63 = parse_grib2_grid(&ec_63, 0);
        assert_eq!(info63.grid_type, "lambert_bf");
        assert_eq!(
            (info63.j_param, info63.k_param, info63.m_param),
            (Some(4), Some(7), Some(88))
        );
        assert!((info63.latin1.unwrap() - 67.36).abs() < 1e-6);

        let mut enc_spec = Grib2EncodeSpec::default();
        if let Some(ExtendedGridInfo::BiFourier(bf)) = info63.ext.as_deref().cloned() {
            enc_spec.extended_grid = Some(ExtendedGridSpec::LambertBiFourier {
                bf,
                number_of_points: 112,
                lat_first: info63.lat_first.unwrap(),
                lon_first: info63.lon_first.unwrap(),
                lad: info63.lad.unwrap(),
                lov: info63.lov.unwrap(),
                projection_centre_flag: 0,
                latin1: info63.latin1.unwrap(),
                latin2: info63.latin2.unwrap(),
                lat_south_pole: info63.lat_south_pole.unwrap(),
                lon_south_pole: info63.lon_south_pole.unwrap(),
            });
            assert_eq!(build_section3(&enc_spec).unwrap(), ec_63);
        } else {
            panic!("missing BiFourier ext on 3.63");
        }

        // 3.53 stretched_rotated_sh
        let ec_53 = hex_to_bytes(
            "0000003403000000104000000035000000140000001400000014010182160ec000e4e1c040a0000002aea54080989680002625a0",
        );
        let info53 = parse_grib2_grid(&ec_53, 0);
        assert_eq!(info53.grid_type, "stretched_rotated_sh");
        assert!((info53.lat_south_pole.unwrap() - (-35.0)).abs() < 1e-12);
        assert!((info53.lon_south_pole.unwrap() - 15.0).abs() < 1e-12);
        assert!((info53.angle_of_rotation.unwrap() - 5.0).abs() < 1e-6);
        assert!(matches!(
            info53.ext.as_deref(),
            Some(ExtendedGridInfo::StretchedRotatedSh(StretchedRotatedShInfo {
                stretching_factor: Some(sf),
                ..
            })) if (sf - 2.5).abs() < 1e-9
        ));
        enc_spec.extended_grid = Some(ExtendedGridSpec::StretchedRotatedSh {
            j: 20,
            k: 20,
            m: 20,
            spectral_type: 1,
            spectral_mode: 1,
            lat_south_pole: -35.0,
            lon_south_pole: 15.0,
            angle_of_rotation: 5.0,
            lat_stretching_pole: 45.0,
            lon_stretching_pole: -10.0,
            stretching_factor: 2.5,
        });
        let rebuilt_53 = build_section3(&enc_spec).unwrap();
        assert_eq!(u32_be(&rebuilt_53[6..10]), 462);
        assert_eq!(&rebuilt_53[14..], &ec_53[14..]);

        // 3.110 equatorial_azimuthal_equidistant
        let ec_110 = hex_to_bytes(
            "000000390300000001f00000006e00ffffffffffffffffffffffffffffff000000050000000500000000009896803002faf08002faf0800000",
        );
        let info110 = parse_grib2_grid(&ec_110, 0);
        assert_eq!(info110.grid_type, "equatorial_azimuthal_equidistant");
        match build_grid_coordinates(&info110).unwrap() {
            GridCoordinates::Regular2D {
                ny,
                nx,
                latitudes,
                longitudes,
            } => {
                assert_eq!((ny, nx), (5, 5));
                // Center pixel (2,2) -> index 12 matches tangency point (0.0, 10.0)
                assert!(latitudes[12].abs() < 1e-12);
                assert!((longitudes[12] - 10.0).abs() < 1e-12);
            }
            other => panic!("expected Regular2D, got {other:?}"),
        }
        let parsed110 = parse_equatorial_azimuthal_equidistant(&ec_110).unwrap();
        enc_spec.extended_grid = Some(ExtendedGridSpec::EquatorialAzimuthalEquidistant(parsed110));
        assert_eq!(&build_section3(&enc_spec).unwrap()[14..], &ec_110[14..]);
    }

    #[test]
    fn grib1_local_and_legacy_grids_parity() {
        // 192.98 ECMWF ocean
        let g1_192_98 =
            hex_to_bytes("00002000ffc0000b001600303980000000000000000000000000000000000000");
        let info_ocean = parse_grib1_grid_with_centre(&g1_192_98, Some(98));
        assert_eq!(info_ocean.grid_type, "ecmwf_ocean");
        assert_eq!((info_ocean.ni, info_ocean.nj), (Some(11), Some(22)));
        assert!((info_ocean.lat_first.unwrap() - 12.345).abs() < 1e-9);
        assert!(info_ocean.i_scans_negatively);
        // Heuristic without centre must match too
        assert_eq!(parse_grib1_grid(&g1_192_98).grid_type, "ecmwf_ocean");

        // 192.78 DWD icosahedral
        let g1_192_78 =
            hex_to_bytes("00002000ffc00003000100000a00001800055d4a800000000002255100004000");
        let info_dwd = parse_grib1_grid_with_centre(&g1_192_78, Some(78));
        assert_eq!(info_dwd.grid_type, "triangular_grid");
        assert_eq!((info_dwd.ni, info_dwd.nj), (Some(24), Some(10)));
        assert_eq!(info_dwd.number_of_points, 6250);
        assert_eq!(parse_grib1_grid(&g1_192_78).grid_type, "triangular_grid");

        // 193.98 ECMWF quasi-regular lat/lon
        let g1_193_98 = hex_to_bytes(
            "00002800ffc1000a000b015f9000000080815f90057a5803e803e800002b670056ce80823500ad9c",
        );
        let info_193 = parse_grib1_grid_with_centre(&g1_193_98, Some(98));
        assert_eq!(info_193.grid_type, "quasi_regular_ll");
        assert_eq!((info_193.ni, info_193.nj), (Some(10), Some(11)));
        assert!(matches!(
            build_grid_coordinates(&info_193).unwrap(),
            GridCoordinates::Regular1D { .. }
        ));

        // 80 stretched_rotated_sh
        let g1_80 = hex_to_bytes(
            "00003400ff5000150015001501020000000000000000000000000000000000008088b8003a984150000000afc800271041280000",
        );
        let info_80 = parse_grib1_grid(&g1_80);
        assert_eq!(info_80.grid_type, "stretched_rotated_sh");
        assert!((info_80.lat_south_pole.unwrap() - (-35.0)).abs() < 1e-9);
        assert!((info_80.lon_south_pole.unwrap() - 15.0).abs() < 1e-9);
        assert!((info_80.angle_of_rotation.unwrap() - 5.0).abs() < 1e-6);
        assert!(matches!(
            info_80.ext.as_deref(),
            Some(ExtendedGridInfo::StretchedRotatedSh(StretchedRotatedShInfo {
                stretching_factor: Some(sf),
                ..
            })) if (sf - 2.5).abs() < 1e-6
        ));

        // 13 oblique_lambert
        let g1_13 = hex_to_bytes(
            "00002a00ff0d016800b5015f900000008000000000000000000000000000000000000000000000000000",
        );
        let info_13 = parse_grib1_grid(&g1_13);
        assert_eq!(info_13.grid_type, "oblique_lambert");
        assert_eq!(grid_family_and_name(&info_13).0, "projection");

        // Historical DRT 6 (UTM), 7 (simple_polyconic), 9 (miller)
        for (drt, expected_name) in [(6u8, "UTM"), (7u8, "simple_polyconic"), (9u8, "miller")] {
            let mut s2 = vec![0u8; 32];
            s2[2] = 32;
            s2[4] = 0xff;
            s2[5] = drt;
            s2[6..8].copy_from_slice(&4u16.to_be_bytes());
            s2[8..10].copy_from_slice(&3u16.to_be_bytes());
            s2[10..13].copy_from_slice(&[0x00, 0x27, 0x10]); // 10.0 deg
            s2[16] = 0x80;
            s2[17..20].copy_from_slice(&[0x00, 0x4e, 0x20]); // 20.0 deg
            s2[20..23].copy_from_slice(&[0x00, 0x75, 0x30]); // 30.0 deg
            let info = parse_grib1_grid(&s2);
            assert_eq!(info.grid_type, expected_name);
            assert_eq!(grid_family_and_name(&info).0, "projection");
            if drt == 9 {
                assert!(matches!(
                    build_grid_coordinates(&info).unwrap(),
                    GridCoordinates::Regular1D { .. }
                ));
            }
        }
    }

    #[test]
    fn triangular_grid_azimuth_polarity_centres_scanning_and_overflow() {
        // 1. Non-zero lon_pole must not double-rotate diamond 0 centre line
        let g_rot = TriangularGrid {
            n2: 1,
            n3: 1,
            ni: 2,
            nd: 10,
            lat_pole: 90.0,
            lon_pole: 20.0,
            lon_first_diamond: 36.0,
            grid_point_position: 0,
            numbering_order_of_diamonds: 0x80,
            scanning_mode_for_one_diamond: 0,
            nt: 0,
        };
        let (_, lons) = g_rot.latlons().unwrap();
        // Diamond 0 centre-line point (i=1, j=1) at index 4 should sit at lon_first_diamond=36.0
        assert!((lons[4] - 36.0).abs() < 1e-11, "got lon={}", lons[4]);

        // 2. Diamond numbering polarity: 0x00=clockwise (0,4,3,2,1), 0x80=anti-clockwise (0,1,2,3,4)
        let g_cw = TriangularGrid {
            numbering_order_of_diamonds: 0x00,
            ..g_rot.clone()
        };
        let (_, lons_cw) = g_cw.latlons().unwrap();
        // Diamond 1 midpoint (index 9 + 4 = 13) is at sector 4 (324 deg) for CW vs sector 1 (108 deg) for CCW
        assert!((lons_cw[13] - 324.0).abs() < 1e-11);
        assert!((lons[13] - 108.0).abs() < 1e-11);

        // 3. grid_point_position == 1 with nt == 0 computes 2 * nd * ni * ni and builds valid Section 3
        let g_centres = TriangularGrid {
            grid_point_position: 1,
            nt: 0,
            ..g_rot.clone()
        };
        assert_eq!(g_centres.effective_point_count(), 80);
        let (clats, clons) = g_centres.latlons().unwrap();
        assert_eq!(clats.len(), 80);
        assert_eq!(clons.len(), 80);
        let s3 = build_triangular_grid_section3(&g_centres).unwrap();
        assert_eq!(parse_triangular_grid(&s3).unwrap().nt, 80);

        // 4. Cell-centre scanning flags i_neg, j_neg, j_consec reorder points vs default 0x00
        let g_scan = TriangularGrid {
            scanning_mode_for_one_diamond: 0xe0, // i_neg | j_neg | j_consec
            ..g_centres.clone()
        };
        let (slats, slons) = g_scan.latlons().unwrap();
        assert_eq!(slats.len(), 80);
        assert!((slats[0] - clats[0]).abs() > 1.0 || (slons[0] - clons[0]).abs() > 1.0);

        // 5. Overflow rejection on huge GRIB1 192.78 nd/ni
        let mut s2_big = vec![0u8; 31];
        s2_big[5] = 192;
        s2_big[10..13].copy_from_slice(&[0xff, 0xff, 0xff]); // nd = 16_777_215
        s2_big[13..16].copy_from_slice(&[0xff, 0xff, 0xff]); // ni = 16_777_215
        let big = parse_grib1_dwd_192_78(&s2_big).unwrap();
        assert!(big.latlons().is_err());
    }

    #[test]
    fn interpolate_horizontal_line_antipodal_and_rhumb_loxodrome() {
        // Antipodal great circle (0, 0) -> (0, 180), n=3 must have zero NaNs
        let (glats, glons) = interpolate_horizontal_line(0.0, 0.0, 0.0, 180.0, 3, 1).unwrap();
        assert_eq!(glats.len(), 3);
        assert!(glats.iter().all(|v| v.is_finite()));
        assert!(glons.iter().all(|v| v.is_finite()));
        assert!((glats[1].abs() - 90.0).abs() < 1e-12 || (glons[1] - 90.0).abs() < 1e-12);

        // Rhumb line (0, 0) -> (60, 90), n=3: midpoint latitude 30 deg, true loxodrome lon = 37.539249...
        let (rlats, rlons) = interpolate_horizontal_line(0.0, 0.0, 60.0, 90.0, 3, 0).unwrap();
        assert!((rlats[1] - 30.0).abs() < 1e-12);
        let psi = |phi_deg: f64| {
            (std::f64::consts::FRAC_PI_4 + 0.5 * phi_deg.to_radians())
                .tan()
                .ln()
        };
        let expected_lon = 90.0 * (psi(30.0) / psi(60.0));
        assert!((rlons[1] - expected_lon).abs() < 1e-10);
    }
}
