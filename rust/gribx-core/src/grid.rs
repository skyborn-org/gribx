//! Grid description section (GDS) parsing and coordinate generation.
//!
//! Supports GRIB1 Section 2 & GRIB2 Section 3 metadata extraction, Gaussian latitude
//! Gauss-Legendre Newton-Raphson solver (`grib_geography.cc`), regular/reduced
//! latlon & Gaussian coordinate arrays, spherical harmonics descriptors, and lazy `PV`/`PL`.

use std::f64::consts::PI;
use std::sync::Arc;

use crate::bitstream::{f32_be, ibm_to_f64, signed3, signed4, u16_be, u24_be, u32_be, u32_opt};
use crate::error::DecodeError;
use crate::grids_ext::{
    parse_azimuth_range, parse_bifourier_grid, parse_cross_section,
    parse_equatorial_azimuthal_equidistant, parse_grib1_dwd_192_78, parse_grib1_sh_ext,
    parse_grib2_sh_ext, parse_hovmoller, parse_irregular_latlon, parse_time_section,
    parse_triangular_grid, parse_varres_latlon, ExtendedGridInfo, Grib1LocalGridInfo,
    LamSubdomainInfo, Ncep32769Info,
};
use crate::projections::{
    decode_scaled_value, parse_projection_section3, parse_stretched_rotated, projection_latlons,
    EarthShape, ProjectionGrid, ScanningMode, StretchedRotatedGrid, StretchedRotatedKind,
};

#[derive(Debug, Clone)]
pub struct GridInfo {
    pub grid_type: String,
    pub grid_definition_template_number: i64,
    pub number_of_points: usize,
    pub ni: Option<u32>,
    pub nj: Option<u32>,
    pub n: Option<u32>,
    pub pl: Option<Arc<[u32]>>,
    pub j_param: Option<u32>,
    pub k_param: Option<u32>,
    pub m_param: Option<u32>,
    pub lat_first: Option<f64>,
    pub lat_last: Option<f64>,
    pub lon_first: Option<f64>,
    pub lon_last: Option<f64>,
    pub di: Option<f64>,
    pub dj: Option<f64>,
    pub i_scans_negatively: bool,
    pub j_scans_positively: bool,
    pub j_points_are_consecutive: bool,
    pub alternative_row_scanning: bool,
    pub uv_relative_to_grid: i64,
    pub angle_subdivisions: Option<f64>,
    // Projection fields (for rotated / lambert / mercator / polar_stereographic metadata)
    pub angle_of_rotation: Option<f64>,
    pub lat_south_pole: Option<f64>,
    pub lon_south_pole: Option<f64>,
    pub lad: Option<f64>,
    pub lov: Option<f64>,
    pub latin1: Option<f64>,
    pub latin2: Option<f64>,
    pub dx_metres: Option<f64>,
    pub dy_metres: Option<f64>,
    pub orientation_of_grid: Option<f64>,
    pub projection_centre_flag: Option<u8>,
    pub south_pole_on_plane: bool,
    pub earth_is_oblate: bool,
    pub earth_radius_metres: Option<f64>,
    pub earth_major_axis_metres: Option<f64>,
    pub earth_minor_axis_metres: Option<f64>,
    pub ordering_convention: Option<String>,
    pub grid_point_position: Option<u8>,
    pub projection: Option<ProjectionGrid>,
    pub nv: usize,
    pub ext: Option<Arc<ExtendedGridInfo>>,
    pub injected_latitudes: Option<Arc<[f64]>>,
    pub injected_longitudes: Option<Arc<[f64]>>,
}

impl Default for GridInfo {
    fn default() -> Self {
        Self {
            grid_type: "unknown".to_string(),
            grid_definition_template_number: 0,
            number_of_points: 0,
            ni: None,
            nj: None,
            n: None,
            pl: None,
            j_param: None,
            k_param: None,
            m_param: None,
            lat_first: None,
            lat_last: None,
            lon_first: None,
            lon_last: None,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: 0,
            angle_subdivisions: None,
            angle_of_rotation: None,
            lat_south_pole: None,
            lon_south_pole: None,
            lad: None,
            lov: None,
            latin1: None,
            latin2: None,
            dx_metres: None,
            dy_metres: None,
            orientation_of_grid: None,
            projection_centre_flag: None,
            south_pole_on_plane: false,
            earth_is_oblate: false,
            earth_radius_metres: None,
            earth_major_axis_metres: None,
            earth_minor_axis_metres: None,
            ordering_convention: None,
            grid_point_position: None,
            projection: None,
            nv: 0,
            ext: None,
            injected_latitudes: None,
            injected_longitudes: None,
        }
    }
}

impl GridInfo {
    /// Return a cloned [`GridInfo`] with injected 1D coordinates (`clat`/`clon`) for
    /// unstructured or triangular grids (`3.100`/`3.101`).
    pub fn with_injected_latlons(
        &self,
        latitudes: Arc<[f64]>,
        longitudes: Arc<[f64]>,
    ) -> Result<Self, DecodeError> {
        if latitudes.len() != longitudes.len() {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "injected clat length {} does not match clon length {}",
                    latitudes.len(),
                    longitudes.len()
                ),
            });
        }
        if latitudes.len() != self.number_of_points {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "injected clat/clon length {} does not match grid numberOfPoints {}",
                    latitudes.len(),
                    self.number_of_points
                ),
            });
        }
        let mut cloned = self.clone();
        cloned.injected_latitudes = Some(latitudes);
        cloned.injected_longitudes = Some(longitudes);
        Ok(cloned)
    }
}

#[derive(Debug, Clone)]
pub enum GridCoordinates {
    Regular1D {
        latitudes: Vec<f64>,
        longitudes: Vec<f64>,
    },
    Regular2D {
        ny: usize,
        nx: usize,
        latitudes: Vec<f64>,
        longitudes: Vec<f64>,
    },
    Reduced1D {
        latitudes: Vec<f64>,
        longitudes: Vec<f64>,
    },
    Spectral {
        j: u32,
        k: u32,
        m: u32,
    },
    UnsupportedProjection {
        grid_type: String,
    },
}

/// Parse GRIB1 Section 2 (GDS) into [`GridInfo`].
pub fn parse_grib1_grid(sec2: &[u8]) -> GridInfo {
    parse_grib1_grid_with_centre(sec2, None)
}

/// Parse GRIB1 Section 2 (GDS) into [`GridInfo`] with optional originating `centre`
/// (used to disambiguate local DRT `192`: DWD `192.78` vs ECMWF `192.98`).
pub fn parse_grib1_grid_with_centre(sec2: &[u8], centre: Option<u16>) -> GridInfo {
    let mut g = GridInfo::default();
    if sec2.len() < 6 {
        return g;
    }
    let nv = sec2[3] as usize;
    let pv_loc = sec2[4] as usize;
    let drt = sec2[5];
    g.nv = nv;
    g.earth_radius_metres = Some(6_367_470.0);

    g.grid_definition_template_number = match drt {
        0 | 193 => 0,
        1 => 10,
        3 | 13 => 30,
        4 => 40,
        5 => 20,
        10 => 1,
        14 => 41,
        20 => 2,
        24 => 42,
        30 => 3,
        34 => 43,
        50 => 50,
        60 => 51,
        70 => 52,
        80 => 53,
        _ => drt as i64,
    };

    if drt == 50 || drt == 60 || drt == 70 || drt == 80 {
        // Spherical harmonics (50=sh, 60=rotated, 70=stretched, 80=stretched+rotated)
        if sec2.len() >= 12 {
            let j = u16_be(&sec2[6..8]) as u32;
            let k = u16_be(&sec2[8..10]) as u32;
            let m = u16_be(&sec2[10..12]) as u32;
            g.j_param = Some(j);
            g.k_param = Some(k);
            g.m_param = Some(m);
            g.number_of_points = spectral_truncation_count(j, k, m);
            if let Some(sh_ext) = parse_grib1_sh_ext(sec2) {
                g.lat_south_pole = sh_ext.lat_south_pole;
                g.lon_south_pole = sh_ext.lon_south_pole;
                g.angle_of_rotation = sh_ext.angle_of_rotation;
                g.ext = Some(Arc::new(ExtendedGridInfo::StretchedRotatedSh(sh_ext)));
            }
            g.grid_type = match drt {
                50 => "sh",
                60 => "rotated_sh",
                70 => "stretched_sh",
                _ => "stretched_rotated_sh",
            }
            .to_string();
        }
        return g;
    }

    // Local GRIB1 DRT 192: DWD 192.78 (icosahedral) vs ECMWF 192.98 (ocean)
    if drt == 192 && sec2.len() >= 14 {
        let is_dwd = match centre {
            Some(78) => true,
            Some(98) => false,
            _ => sec2.len() >= 31 && sec2[14..31].iter().any(|&b| b != 0),
        };
        if is_dwd {
            if let Ok(t) = parse_grib1_dwd_192_78(sec2) {
                g.grid_definition_template_number = 100;
                g.grid_type = "triangular_grid".to_string();
                g.n = Some(t.ni);
                g.ni = Some(t.ni);
                g.nj = Some(t.nd);
                g.lat_first = Some(t.lat_pole);
                g.lon_first = Some(t.lon_pole);
                g.orientation_of_grid = Some(t.lon_first_diamond);
                g.grid_point_position = Some(0);
                g.number_of_points = t.effective_point_count();
                g.ext = Some(Arc::new(ExtendedGridInfo::Triangular(t)));
            }
            return g;
        }
        let ni = u16_be(&sec2[6..8]) as u32;
        let nj = u16_be(&sec2[8..10]) as u32;
        let lat1 = signed3(&sec2[10..13]) as f64 / 1000.0;
        g.scan_flags_grib1(sec2[13]);
        g.ni = Some(ni);
        g.nj = Some(nj);
        g.lat_first = Some(lat1);
        g.number_of_points = (ni as usize) * (nj as usize);
        g.grid_type = "ecmwf_ocean".to_string();
        g.ext = Some(Arc::new(ExtendedGridInfo::Grib1Local(
            Grib1LocalGridInfo::Ocean192_98 {
                ni,
                nj,
                lat_first: lat1,
            },
        )));
        return g;
    }

    // Local GRIB1 DRT 193.98: ECMWF quasi-regular lat/lon grid
    if drt == 193 && sec2.len() >= 40 {
        let raw_nrj = u16_be(&sec2[6..8]);
        let raw_nj = u16_be(&sec2[8..10]);
        let nrj = (raw_nrj != 0xffff).then_some(raw_nrj as u32);
        let nj = (raw_nj != 0xffff).then_some(raw_nj as u32);
        g.ni = nrj;
        g.nj = nj;

        let lat1 = signed3(&sec2[10..13]) as f64 / 1000.0;
        let lon1 = signed3(&sec2[13..16]) as f64 / 1000.0;
        let res_flags = sec2[16];
        let ij_given = (res_flags & 0x80) != 0;
        g.uv_relative_to_grid = ((res_flags >> 3) & 1) as i64;
        if (res_flags & 0x40) != 0 {
            g.earth_is_oblate = true;
            g.earth_major_axis_metres = Some(6_378_160.0);
            g.earth_minor_axis_metres = Some(6_356_775.0);
        }
        let lat2 = signed3(&sec2[17..20]) as f64 / 1000.0;
        let lon2 = signed3(&sec2[20..23]) as f64 / 1000.0;
        g.lat_first = Some(lat1);
        g.lon_first = Some(lon1);
        g.lat_last = Some(lat2);
        g.lon_last = Some(lon2);

        let raw_di = u16_be(&sec2[23..25]);
        let raw_dj = u16_be(&sec2[25..27]);
        g.scan_flags_grib1(sec2[27]);

        if let Some(nx) = nrj {
            g.di = Some(compute_increment(
                ij_given,
                (raw_di != 0xffff).then_some(raw_di as f64 / 1000.0),
                !g.i_scans_negatively,
                lon1,
                lon2,
                nx,
                true,
            ));
        }
        if let Some(ny) = nj {
            g.dj = Some(compute_increment(
                ij_given,
                (raw_dj != 0xffff).then_some(raw_dj as f64 / 1000.0),
                g.j_scans_positively,
                lat1,
                lat2,
                ny,
                false,
            ));
        }

        let lar1 = signed3(&sec2[28..31]) as f64 / 1000.0;
        let lor1 = signed3(&sec2[31..34]) as f64 / 1000.0;
        let lar2 = signed3(&sec2[34..37]) as f64 / 1000.0;
        let lor2 = signed3(&sec2[37..40]) as f64 / 1000.0;

        let pv_off = grib1_pv_offset_from_loc(sec2[5], pv_loc, centre, sec2.len(), nv);
        let pl_off = pv_off + 4 * nv;
        let nj_usize = nj.unwrap_or(0) as usize;
        if nj_usize > 0 && sec2.len() > pl_off && sec2.len() >= pl_off + 2 * nj_usize {
            let mut pl = Vec::with_capacity(nj_usize);
            let mut total = 0usize;
            for row in 0..nj_usize {
                let v = u16_be(&sec2[pl_off + 2 * row..pl_off + 2 * row + 2]) as u32;
                total += v as usize;
                pl.push(v);
            }
            g.number_of_points = total;
            g.pl = Some(Arc::from(pl));
        } else if let (Some(nx), Some(ny)) = (nrj, nj) {
            g.number_of_points = (nx as usize) * (ny as usize);
        }

        g.grid_type = "quasi_regular_ll".to_string();
        g.ext = Some(Arc::new(ExtendedGridInfo::Grib1Local(
            Grib1LocalGridInfo::QuasiRegular193_98 {
                nrj,
                nj: nj.unwrap_or(0),
                lar1,
                lor1,
                lar2,
                lor2,
            },
        )));
        return g;
    }

    // Standard latlon / gaussian common layout (bytes 6..32)
    if matches!(drt, 0 | 4 | 10 | 14 | 20 | 24 | 30 | 34) && sec2.len() >= 28 {
        let raw_ni = u16_be(&sec2[6..8]);
        let raw_nj = u16_be(&sec2[8..10]);
        let ni = if raw_ni == 0xffff {
            None
        } else {
            Some(raw_ni as u32)
        };
        let nj = if raw_nj == 0xffff {
            None
        } else {
            Some(raw_nj as u32)
        };
        g.ni = ni;
        g.nj = nj;

        let lat1 = signed3(&sec2[10..13]) as f64 / 1000.0;
        let lon1 = signed3(&sec2[13..16]) as f64 / 1000.0;
        let res_flags = sec2[16];
        let ij_given = (res_flags & 0x80) != 0;
        g.uv_relative_to_grid = ((res_flags >> 3) & 1) as i64;
        if (res_flags & 0x40) != 0 {
            g.earth_is_oblate = true;
            g.earth_major_axis_metres = Some(6_378_160.0);
            g.earth_minor_axis_metres = Some(6_356_775.0);
        }

        let lat2 = signed3(&sec2[17..20]) as f64 / 1000.0;
        let lon2 = signed3(&sec2[20..23]) as f64 / 1000.0;
        g.lat_first = Some(lat1);
        g.lon_first = Some(lon1);
        g.lat_last = Some(lat2);
        g.lon_last = Some(lon2);

        let raw_di = u16_be(&sec2[23..25]);
        let scan = sec2[27];
        g.i_scans_negatively = (scan & 0x80) != 0;
        g.j_scans_positively = (scan & 0x40) != 0;
        g.j_points_are_consecutive = (scan & 0x20) != 0;
        // GRIB1 does not use bit 4 for alternativeRowScanning (`grib1/scanning_mode.def:9`)
        g.alternative_row_scanning = false;

        let is_gauss = matches!(drt, 4 | 14 | 24 | 34);
        if is_gauss {
            let n_val = u16_be(&sec2[25..27]);
            if n_val != 0xffff {
                g.n = Some(n_val as u32);
            }
            if raw_di != 0xffff {
                g.di = Some(raw_di as f64 / 1000.0);
            }
        } else {
            let raw_dj = u16_be(&sec2[25..27]);
            if let Some(nx) = ni {
                g.di = Some(compute_increment(
                    ij_given,
                    if raw_di == 0xffff {
                        None
                    } else {
                        Some(raw_di as f64 / 1000.0)
                    },
                    !g.i_scans_negatively,
                    lon1,
                    lon2,
                    nx,
                    true,
                ));
            }
            if let Some(ny) = nj {
                g.dj = Some(compute_increment(
                    ij_given,
                    if raw_dj == 0xffff {
                        None
                    } else {
                        Some(raw_dj as f64 / 1000.0)
                    },
                    g.j_scans_positively,
                    lat1,
                    lat2,
                    ny,
                    false,
                ));
            }
        }

        // Rotated south pole metadata for 10 / 14 / 30 / 34 (octets 33..42 -> sec2[32..42])
        if matches!(drt, 10 | 14 | 30 | 34) && sec2.len() >= 42 {
            g.lat_south_pole = Some(signed3(&sec2[32..35]) as f64 / 1000.0);
            g.lon_south_pole = Some(signed3(&sec2[35..38]) as f64 / 1000.0);
            g.angle_of_rotation = Some(ibm_to_f64(u32_be(&sec2[38..42])));
        }

        // PV & PL (`grib1/section.2.def:25-44`)
        let pv_off = grib1_pv_offset_from_loc(drt, pv_loc, centre, sec2.len(), nv);
        let pl_off = pv_off + 4 * nv;
        let nj_usize = nj.unwrap_or(0) as usize;
        let pl_present = nj_usize > 0 && sec2.len() > pl_off && sec2.len() >= pl_off + 2 * nj_usize;
        if pl_present {
            let mut pl = Vec::with_capacity(nj_usize);
            let mut total = 0usize;
            for row in 0..nj_usize {
                let v = u16_be(&sec2[pl_off + 2 * row..pl_off + 2 * row + 2]) as u32;
                total += v as usize;
                pl.push(v);
            }
            g.number_of_points = total;
            g.pl = Some(Arc::from(pl));
        } else if let (Some(nx), Some(ny)) = (ni, nj) {
            g.number_of_points = (nx as usize) * (ny as usize);
        }

        g.grid_type = match (drt, pl_present) {
            (0, false) => "regular_ll",
            (0, true) => "reduced_ll",
            (4, false) => "regular_gg",
            (4, true) => "reduced_gg",
            (10, false) => "rotated_ll",
            (14, false) => "rotated_gg",
            (14, true) => "reduced_rotated_gg",
            (20, false) => "stretched_ll",
            (24, false) => "stretched_gg",
            (24, true) => "reduced_stretched_gg",
            (30, false) => "stretched_rotated_ll",
            (34, false) => "stretched_rotated_gg",
            (34, true) => "reduced_stretched_rotated_gg",
            _ => "unknown",
        }
        .to_string();

        if matches!(drt, 20 | 24 | 30 | 34) {
            let sr_kind = match drt {
                20 => StretchedRotatedKind::StretchedLl,
                24 => StretchedRotatedKind::StretchedGg,
                30 => StretchedRotatedKind::StretchedRotatedLl,
                _ => StretchedRotatedKind::StretchedRotatedGg,
            };
            let (lat_stretching_pole, lon_stretching_pole, stretching_factor) =
                if matches!(drt, 20 | 24) && sec2.len() >= 42 {
                    (
                        signed3(&sec2[32..35]) as f64 / 1000.0,
                        signed3(&sec2[35..38]) as f64 / 1000.0,
                        ibm_to_f64(u32_be(&sec2[38..42])),
                    )
                } else if matches!(drt, 30 | 34) && sec2.len() >= 52 {
                    (
                        signed3(&sec2[42..45]) as f64 / 1000.0,
                        signed3(&sec2[45..48]) as f64 / 1000.0,
                        ibm_to_f64(u32_be(&sec2[48..52])),
                    )
                } else {
                    (90.0, 0.0, 1.0)
                };
            let earth = if g.earth_is_oblate {
                EarthShape::Oblate {
                    shape_code: 2,
                    major_m: 6_378_160.0,
                    minor_m: 6_356_775.0,
                }
            } else {
                EarthShape::Sphere {
                    shape_code: 0,
                    radius_m: 6_367_470.0,
                }
            };
            g.projection = Some(ProjectionGrid::StretchedRotated(StretchedRotatedGrid {
                kind: sr_kind,
                ni: g.ni,
                nj: g.nj.unwrap_or(0),
                n: g.n,
                pl: g.pl.as_ref().map(|p| p.to_vec()),
                lat_first: lat1,
                lon_first: lon1,
                lat_last: lat2,
                lon_last: lon2,
                di: g.di,
                dj: g.dj,
                lat_south_pole: g.lat_south_pole.unwrap_or(-90.0),
                lon_south_pole: g.lon_south_pole.unwrap_or(0.0),
                angle_of_rotation: g.angle_of_rotation.unwrap_or(0.0),
                lat_stretching_pole,
                lon_stretching_pole,
                stretching_factor,
                earth,
                scanning: ScanningMode {
                    i_scans_negatively: g.i_scans_negatively,
                    j_scans_positively: g.j_scans_positively,
                    j_points_are_consecutive: g.j_points_are_consecutive,
                    alternative_row_scanning: g.alternative_row_scanning,
                    uv_relative_to_grid: g.uv_relative_to_grid != 0,
                },
                res_flags: (if ij_given { 0x30 } else { 0x00 })
                    | (if g.uv_relative_to_grid != 0 {
                        0x08
                    } else {
                        0x00
                    }),
            }));
        }
        return g;
    }

    // Other GRIB1 projections (1 = mercator, 3 = lambert, 5 = polar_stereographic, etc.)
    if sec2.len() >= 28 {
        g.ni = Some(u16_be(&sec2[6..8]) as u32);
        g.nj = Some(u16_be(&sec2[8..10]) as u32);
        if let (Some(nx), Some(ny)) = (g.ni, g.nj) {
            g.number_of_points = (nx as usize) * (ny as usize);
        }
        let res_flags = sec2[16];
        g.uv_relative_to_grid = ((res_flags >> 3) & 1) as i64;
        if (res_flags & 0x40) != 0 {
            g.earth_is_oblate = true;
            g.earth_major_axis_metres = Some(6_378_160.0);
            g.earth_minor_axis_metres = Some(6_356_775.0);
        }
        g.scan_flags_grib1(sec2[27]);
        g.lat_first = Some(signed3(&sec2[10..13]) as f64 / 1000.0);
        g.lon_first = Some(signed3(&sec2[13..16]) as f64 / 1000.0);
        if drt == 1 && sec2.len() >= 34 {
            // GRIB1 Mercator (`grid_definition_1.def`)
            g.lat_last = Some(signed3(&sec2[17..20]) as f64 / 1000.0);
            g.lon_last = Some(signed3(&sec2[20..23]) as f64 / 1000.0);
            g.lad = Some(signed3(&sec2[23..26]) as f64 / 1000.0);
            g.dx_metres = Some(signed3(&sec2[28..31]) as f64);
            g.dy_metres = Some(signed3(&sec2[31..34]) as f64);
            g.orientation_of_grid = Some(0.0);
        } else if (drt == 3 || drt == 13) && sec2.len() >= 40 {
            // GRIB1 Lambert Conformal / Oblique Lambert (`grid_definition_lambert.def`, `grid_definition_13.def`)
            g.lov = Some(signed3(&sec2[17..20]) as f64 / 1000.0);
            g.dx_metres = Some(u24_be(&sec2[20..23]) as f64);
            g.dy_metres = Some(u24_be(&sec2[23..26]) as f64);
            g.projection_centre_flag = Some(sec2[26]);
            g.south_pole_on_plane = (sec2[26] & 0x80) != 0;
            g.scan_flags_grib1(sec2[27]);
            let latin1 = signed3(&sec2[28..31]) as f64 / 1000.0;
            g.latin1 = Some(latin1);
            g.lad = Some(latin1);
            g.latin2 = Some(signed3(&sec2[31..34]) as f64 / 1000.0);
            g.lat_south_pole = Some(signed3(&sec2[34..37]) as f64 / 1000.0);
            g.lon_south_pole = Some(signed3(&sec2[37..40]) as f64 / 1000.0);
        } else if drt == 5 && sec2.len() >= 28 {
            // GRIB1 Polar Stereographic (`grid_definition_5.def`)
            g.lov = Some(signed3(&sec2[17..20]) as f64 / 1000.0);
            g.dx_metres = Some(u24_be(&sec2[20..23]) as f64);
            g.dy_metres = Some(u24_be(&sec2[23..26]) as f64);
            g.projection_centre_flag = Some(sec2[26]);
            g.south_pole_on_plane = (sec2[26] & 0x80) != 0;
            g.lad = Some(60.0);
        } else if matches!(drt, 6 | 7 | 9) && sec2.len() >= 28 {
            g.lat_last = Some(signed3(&sec2[17..20]) as f64 / 1000.0);
            g.lon_last = Some(signed3(&sec2[20..23]) as f64 / 1000.0);
            let raw_di = u16_be(&sec2[23..25]);
            let raw_dj = u16_be(&sec2[25..27]);
            if drt == 9 {
                let ij_given = (res_flags & 0x80) != 0;
                if let (Some(nx), Some(ny)) = (g.ni, g.nj) {
                    g.di = Some(compute_increment(
                        ij_given,
                        (raw_di != 0xffff).then_some(raw_di as f64 / 1000.0),
                        !g.i_scans_negatively,
                        g.lon_first.unwrap_or(0.0),
                        g.lon_last.unwrap_or(0.0),
                        nx,
                        true,
                    ));
                    g.dj = Some(compute_increment(
                        ij_given,
                        (raw_dj != 0xffff).then_some(raw_dj as f64 / 1000.0),
                        g.j_scans_positively,
                        g.lat_first.unwrap_or(0.0),
                        g.lat_last.unwrap_or(0.0),
                        ny,
                        false,
                    ));
                }
            } else {
                g.dx_metres = Some(u24_be(&sec2[20..23]) as f64);
                g.dy_metres = Some(u24_be(&sec2[23..26]) as f64);
            }
            let name = match drt {
                6 => "UTM",
                7 => "simple_polyconic",
                _ => "miller",
            };
            g.ext = Some(Arc::new(ExtendedGridInfo::Grib1Local(
                Grib1LocalGridInfo::Historical { drt, name },
            )));
        }
    }
    g.grid_type = match drt {
        1 => "mercator",
        3 => "lambert",
        5 => "polar_stereographic",
        6 => "UTM",
        7 => "simple_polyconic",
        8 => "albers",
        9 => "miller",
        13 => "oblique_lambert",
        90 => "space_view",
        _ => "unknown",
    }
    .to_string();
    g
}

impl GridInfo {
    fn scan_flags_grib1(&mut self, scan: u8) {
        self.i_scans_negatively = (scan & 0x80) != 0;
        self.j_scans_positively = (scan & 0x40) != 0;
        self.j_points_are_consecutive = (scan & 0x20) != 0;
        self.alternative_row_scanning = false;
    }

    fn scan_flags_grib2(&mut self, scan: u8) {
        self.i_scans_negatively = (scan & 0x80) != 0;
        self.j_scans_positively = (scan & 0x40) != 0;
        self.j_points_are_consecutive = (scan & 0x20) != 0;
        self.alternative_row_scanning = (scan & 0x10) != 0;
    }
}

/// Compute GRIB1 Section 2 PV byte offset from `dataRepresentationType`, `pv_loc` (`sec2[4]`),
/// optional originating `centre` (needed for space-view DRT `90`: `38` for ECMWF `98`, `44`
/// otherwise), `sec2_len`, and `nv`.
#[inline]
pub(crate) fn grib1_pv_offset_from_loc(
    drt: u8,
    pv_loc: usize,
    centre: Option<u16>,
    sec2_len: usize,
    nv: usize,
) -> usize {
    if pv_loc != 255 && pv_loc >= 1 {
        pv_loc - 1
    } else {
        match drt {
            1 | 3 | 10 | 13 | 14 | 20 | 24 | 60 | 70 => 42,
            30 | 34 | 80 => 52,
            90 => match centre {
                Some(98) => 38,
                Some(_) => 44,
                None => {
                    if sec2_len == 38 + 4 * nv || 44 + 4 * nv > sec2_len {
                        38
                    } else {
                        44
                    }
                }
            },
            193 => 40,
            _ => 32,
        }
    }
}

/// Compute `(pv_off, nv)` for GRIB1 Section 2 vertical coordinate coefficients (`PV`),
/// returning `None` if `nv == 0` or the PV slice extends past `sec2.len()`.
#[inline]
pub(crate) fn grib1_pv_offset_and_len_with_centre(
    sec2: &[u8],
    centre: Option<u16>,
) -> Option<(usize, usize)> {
    if sec2.len() < 6 {
        return None;
    }
    let nv = sec2[3] as usize;
    if nv == 0 {
        return None;
    }
    let pv_off = grib1_pv_offset_from_loc(sec2[5], sec2[4] as usize, centre, sec2.len(), nv);
    if pv_off + 4 * nv > sec2.len() {
        return None;
    }
    Some((pv_off, nv))
}

/// Extract vertical coordinate array `PV` from GRIB1 Section 2 (`nv` IBM floats),
/// using originating `centre` to disambiguate space-view (`drt == 90`) PV offsets.
pub fn read_grib1_pv_with_centre(sec2: &[u8], centre: Option<u16>) -> Vec<f64> {
    let Some((pv_off, nv)) = grib1_pv_offset_and_len_with_centre(sec2, centre) else {
        return Vec::new();
    };
    (0..nv)
        .map(|i| ibm_to_f64(u32_be(&sec2[pv_off + 4 * i..pv_off + 4 * i + 4])))
        .collect()
}

/// Extract vertical coordinate array `PV` from GRIB1 Section 2 (`nv` IBM floats).
pub fn read_grib1_pv(sec2: &[u8]) -> Vec<f64> {
    read_grib1_pv_with_centre(sec2, None)
}

/// Generalized vertical height coordinate descriptors (`typeOfFirstFixedSurface == 150`, `NV == 6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenVertHeightCoords {
    pub nlev: f64,
    pub number_of_vgrid_used: f64,
    pub uuid_of_vgrid: [u8; 16],
}

impl GenVertHeightCoords {
    /// Format `uuid_of_vgrid` as 32 lowercase hexadecimal characters matching `ecCodes` `Bytes.cc`.
    #[inline]
    pub fn uuid_hex(&self) -> String {
        crate::projections::format_uuid_hex(&self.uuid_of_vgrid)
    }
}

/// Return `true` when GRIB2 `typeOfFirstFixedSurface` is `150` (`generalVertical` / `generalVerticalLayer`).
#[inline]
pub(crate) fn is_gen_vert_height_surface(type_of_first_fixed_surface: Option<i64>) -> bool {
    type_of_first_fixed_surface == Some(150)
}

#[inline]
pub(crate) fn grib2_sec4_first_surface_type(sec4: &[u8]) -> Option<i64> {
    if sec4.len() < 9 {
        return None;
    }
    let nv = u16_be(&sec4[5..7]) as usize;
    let pdt = u16_be(&sec4[7..9]) as i64;
    crate::pdt_ext::extract_grib2_pdt_tier1(pdt, &sec4[9..], sec4.len(), nv)
        .type_of_first_fixed_surface
}

#[inline]
pub(crate) fn grib2_sec4_is_gen_vert_height_coords(sec4: &[u8]) -> bool {
    is_gen_vert_height_surface(grib2_sec4_first_surface_type(sec4))
}

/// Return `true` when GRIB2 Section 4 carries a valid, non-150 `4 * NV` vertical PV tail.
pub(crate) fn grib2_sec4_has_pv_tail(sec4: &[u8]) -> bool {
    if sec4.len() < 9 {
        return false;
    }
    let nv = u16_be(&sec4[5..7]) as usize;
    if nv == 0 || grib2_sec4_is_gen_vert_height_coords(sec4) {
        return false;
    }
    let min_body = match crate::pdt_ext::compute_grib2_pdt_layout(sec4) {
        Ok(layout) => layout.min_body_len,
        Err(_) => 9,
    };
    sec4.len() >= min_body.saturating_add(4 * nv)
}

/// Extract vertical coordinate array `PV` from GRIB2 Section 4 (`nv` IEEE `f32` values at tail),
/// returning an empty `Vec` when `typeOfFirstFixedSurface == 150` (`genVertHeightCoords == 1`)
/// or when Section 4 is truncated before `min_body_len + 4 * nv`.
pub fn read_grib2_pv_with_surface(
    sec4: &[u8],
    type_of_first_fixed_surface: Option<i64>,
) -> Vec<f64> {
    if is_gen_vert_height_surface(type_of_first_fixed_surface) || sec4.len() < 9 {
        return Vec::new();
    }
    let nv = u16_be(&sec4[5..7]) as usize;
    if nv == 0 {
        return Vec::new();
    }
    let min_body = match crate::pdt_ext::compute_grib2_pdt_layout(sec4) {
        Ok(layout) => layout.min_body_len,
        Err(_) => 9,
    };
    if sec4.len() < min_body.saturating_add(4 * nv) {
        return Vec::new();
    }
    let tail = &sec4[sec4.len() - 4 * nv..];
    (0..nv)
        .map(|i| f32_be(&tail[4 * i..4 * i + 4]) as f64)
        .collect()
}

/// Extract vertical coordinate array `PV` from GRIB2 Section 4 (`nv` IEEE `f32` values at tail),
/// returning an empty `Vec` when `typeOfFirstFixedSurface == 150` (`genVertHeightCoords == 1`).
pub fn read_grib2_pv(sec4: &[u8]) -> Vec<f64> {
    if sec4.len() < 9 || u16_be(&sec4[5..7]) == 0 {
        return Vec::new();
    }
    read_grib2_pv_with_surface(sec4, grib2_sec4_first_surface_type(sec4))
}

/// Parse `nlev`, `numberOfVGridUsed`, and `uuidOfVGrid` from GRIB2 Section 4 when
/// `typeOfFirstFixedSurface == 150` and `NV >= 6`.
pub fn parse_grib2_gen_vert_height_coords_with_surface(
    sec4: &[u8],
    type_of_first_fixed_surface: Option<i64>,
) -> Option<GenVertHeightCoords> {
    if !is_gen_vert_height_surface(type_of_first_fixed_surface) || sec4.len() < 9 {
        return None;
    }
    let nv = u16_be(&sec4[5..7]) as usize;
    let layout = crate::pdt_ext::compute_grib2_pdt_layout(sec4).ok()?;
    if nv < 6 || sec4.len() < layout.min_body_len.saturating_add(4 * nv) {
        return None;
    }
    let tail = &sec4[sec4.len() - 4 * nv..];
    let mut uuid_of_vgrid = [0u8; 16];
    uuid_of_vgrid.copy_from_slice(&tail[8..24]);
    Some(GenVertHeightCoords {
        nlev: f32_be(&tail[0..4]) as f64,
        number_of_vgrid_used: f32_be(&tail[4..8]) as f64,
        uuid_of_vgrid,
    })
}

/// Parse `nlev`, `numberOfVGridUsed`, and `uuidOfVGrid` from GRIB2 Section 4 when
/// `typeOfFirstFixedSurface == 150` and `NV >= 6`.
pub fn parse_grib2_gen_vert_height_coords(sec4: &[u8]) -> Option<GenVertHeightCoords> {
    parse_grib2_gen_vert_height_coords_with_surface(sec4, grib2_sec4_first_surface_type(sec4))
}

/// Apply GRIB2 `scaleFactor` and `scaledValue` (`FromScaleFactorScaledValue.cc:121-133`).
#[inline]
fn from_scale_factor_scaled_value(scale_factor: u8, scaled_value: u32) -> Option<f64> {
    decode_scaled_value(scale_factor, scaled_value)
}

/// Apply WMO Code Table 3.2 fixed spherical/oblate earth parameters from `shapeOfTheEarth`.
/// Codes without fixed constants (`1`, `3`, `7`, or unknown) fall back to the
/// spherical default radius `6_367_470.0` m without reading extended scale octets.
#[inline]
fn apply_fixed_earth_shape(shape: u8, g: &mut GridInfo) {
    let earth = EarthShape::from_fixed_code(shape).unwrap_or(EarthShape::Sphere {
        shape_code: shape,
        radius_m: 6_367_470.0,
    });
    apply_earth_shape(&earth, g);
}

/// Parse single-byte GRIB2 `shapeOfTheEarth` (`sec3[14]`) for templates such as
/// GDT `3.101` (`unstructured_grid`) that omit the 15-byte scale/axis block (`sec3[15..30]`).
fn parse_grib2_earth_shape_code_only(sec3: &[u8], g: &mut GridInfo) {
    if sec3.len() < 15 {
        g.earth_radius_metres = Some(6_367_470.0);
        return;
    }
    apply_fixed_earth_shape(sec3[14], g);
}

/// Parse GRIB2 `template.3.shape_of_the_earth.def` (`sec3[14..30]`).
fn parse_grib2_earth_shape(sec3: &[u8], g: &mut GridInfo) {
    if sec3.len() < 30 {
        g.earth_radius_metres = Some(6_367_470.0);
        return;
    }
    let shape = sec3[14];
    match shape {
        1 => {
            g.earth_is_oblate = false;
            g.earth_radius_metres = from_scale_factor_scaled_value(sec3[15], u32_be(&sec3[16..20]))
                .or(Some(6_367_470.0));
        }
        3 => {
            g.earth_is_oblate = true;
            g.earth_major_axis_metres =
                from_scale_factor_scaled_value(sec3[20], u32_be(&sec3[21..25])).map(|v| v * 1000.0);
            g.earth_minor_axis_metres =
                from_scale_factor_scaled_value(sec3[25], u32_be(&sec3[26..30])).map(|v| v * 1000.0);
        }
        7 => {
            g.earth_is_oblate = true;
            g.earth_major_axis_metres =
                from_scale_factor_scaled_value(sec3[20], u32_be(&sec3[21..25]));
            g.earth_minor_axis_metres =
                from_scale_factor_scaled_value(sec3[25], u32_be(&sec3[26..30]));
        }
        other => apply_fixed_earth_shape(other, g),
    }
}

#[inline]
fn apply_earth_shape(earth: &EarthShape, g: &mut GridInfo) {
    match *earth {
        EarthShape::Sphere { radius_m, .. } => {
            g.earth_is_oblate = false;
            g.earth_radius_metres = Some(radius_m);
            g.earth_major_axis_metres = None;
            g.earth_minor_axis_metres = None;
        }
        EarthShape::Oblate {
            major_m, minor_m, ..
        } => {
            g.earth_is_oblate = true;
            g.earth_radius_metres = None;
            g.earth_major_axis_metres = Some(major_m);
            g.earth_minor_axis_metres = Some(minor_m);
        }
    }
}

/// Parse GRIB2 Section 3 (GDS) into [`GridInfo`].
pub fn parse_grib2_grid(sec3: &[u8], nv: usize) -> GridInfo {
    let mut g = GridInfo::default();
    g.nv = nv;
    if sec3.len() < 14 {
        return g;
    }
    let num_data_points = u32_be(&sec3[6..10]) as usize;
    let pl_octets = sec3[10] as usize;
    let pl_present = pl_octets != 0;
    let gdt = u16_be(&sec3[12..14]);
    g.grid_definition_template_number = gdt as i64;
    g.number_of_points = num_data_points;
    if gdt == 101 {
        parse_grib2_earth_shape_code_only(sec3, &mut g);
    } else if !matches!(gdt, 50..=53 | 61..=63 | 100 | 120 | 1200) {
        parse_grib2_earth_shape(sec3, &mut g);
    } else {
        g.earth_radius_metres = Some(6_367_470.0);
    }

    match gdt {
        // Spherical harmonics (50..=53)
        50..=53 => {
            if sec3.len() >= 28 {
                let j = u32_be(&sec3[14..18]);
                let k = u32_be(&sec3[18..22]);
                let m = u32_be(&sec3[22..26]);
                g.j_param = Some(j);
                g.k_param = Some(k);
                g.m_param = Some(m);
                if g.number_of_points == 0 {
                    g.number_of_points = spectral_truncation_count(j, k, m);
                }
                if let Some(sh_ext) = parse_grib2_sh_ext(sec3) {
                    g.lat_south_pole = sh_ext.lat_south_pole;
                    g.lon_south_pole = sh_ext.lon_south_pole;
                    g.angle_of_rotation = sh_ext.angle_of_rotation;
                    g.ext = Some(Arc::new(ExtendedGridInfo::StretchedRotatedSh(sh_ext)));
                }
            }
            g.grid_type = match gdt {
                50 => "sh",
                51 => "rotated_sh",
                52 => "stretched_sh",
                _ => "stretched_rotated_sh",
            }
            .to_string();
            return g;
        }
        // Variable-resolution lat/lon (4) & rotated lat/lon (5)
        4 | 5 => {
            if let Ok(v) = parse_varres_latlon(sec3) {
                g.ni = Some(v.ni);
                g.nj = Some(v.nj);
                g.lat_first = v.latitudes.first().copied();
                g.lat_last = v.latitudes.last().copied();
                g.lon_first = v.longitudes.first().copied();
                g.lon_last = v.longitudes.last().copied();
                g.uv_relative_to_grid = i64::from(v.scanning.uv_relative_to_grid);
                g.scan_flags_grib2(v.scanning.to_scan_byte());
                g.lat_south_pole = v.lat_south_pole;
                g.lon_south_pole = v.lon_south_pole;
                g.angle_of_rotation = v.angle_of_rotation;
                if g.number_of_points == 0 {
                    g.number_of_points = (v.ni as usize).saturating_mul(v.nj as usize);
                }
                g.ext = Some(Arc::new(ExtendedGridInfo::VarResLatLon(v)));
            }
            g.grid_type = if gdt == 4 {
                "varres_ll"
            } else {
                "varres_rotated_ll"
            }
            .to_string();
            return g;
        }
        // Lat/Lon (0, 1, 2, 3) & Gaussian (40, 41, 42, 43)
        0 | 1 | 2 | 3 | 40 | 41 | 42 | 43 => {
            if sec3.len() < 72 {
                return g;
            }
            g.ni = u32_opt(&sec3[30..34]).map(|v| v as u32);
            let nj_raw = u32_be(&sec3[34..38]);
            g.nj = Some(nj_raw);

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
            g.angle_subdivisions = Some(div / mul);

            let lat1 = signed4(&sec3[46..50]) as f64 * scale;
            let lon1 = signed4(&sec3[50..54]) as f64 * scale;
            let res_flags = sec3[54];
            let i_given = (res_flags & 0x20) != 0;
            let j_given = (res_flags & 0x10) != 0;
            g.uv_relative_to_grid = ((res_flags >> 3) & 1) as i64;

            let lat2 = signed4(&sec3[55..59]) as f64 * scale;
            let lon2 = signed4(&sec3[59..63]) as f64 * scale;
            g.lat_first = Some(lat1);
            g.lon_first = Some(lon1);
            g.lat_last = Some(lat2);
            g.lon_last = Some(lon2);

            let raw_di = u32_opt(&sec3[63..67]).map(|v| v as f64 * scale);
            let is_gauss = matches!(gdt, 40..=43);
            if is_gauss {
                g.n = u32_opt(&sec3[67..71]).map(|v| v as u32);
                if i_given {
                    g.di = raw_di;
                }
            } else {
                let raw_dj = u32_opt(&sec3[67..71]).map(|v| v as f64 * scale);
                let scan = sec3[71];
                g.scan_flags_grib2(scan);
                if let Some(nx) = g.ni {
                    g.di = Some(compute_increment(
                        i_given,
                        raw_di,
                        !g.i_scans_negatively,
                        lon1,
                        lon2,
                        nx,
                        true,
                    ));
                }
                if let Some(ny) = g.nj {
                    g.dj = Some(compute_increment(
                        j_given,
                        raw_dj,
                        g.j_scans_positively,
                        lat1,
                        lat2,
                        ny,
                        false,
                    ));
                }
            }
            if is_gauss {
                g.scan_flags_grib2(sec3[71]);
            }

            let mut pl_start = 72usize;
            if gdt == 1 && sec3.len() >= 84 {
                g.lat_south_pole = Some(signed4(&sec3[72..76]) as f64 * 1e-6);
                g.lon_south_pole = Some(u32_be(&sec3[76..80]) as f64 * 1e-6);
                g.angle_of_rotation = Some(f32_be(&sec3[80..84]) as f64);
                pl_start = 84;
            } else if matches!(gdt, 2 | 3 | 41 | 42 | 43) {
                pl_start = match gdt {
                    2 | 41 | 42 => 84,
                    3 | 43 => 96,
                    _ => 84,
                };
                if let Ok(sr) = parse_stretched_rotated(sec3) {
                    if sr.kind.has_rotation() {
                        g.lat_south_pole = Some(sr.lat_south_pole);
                        g.lon_south_pole = Some(sr.lon_south_pole);
                        g.angle_of_rotation = Some(sr.angle_of_rotation);
                    }
                    g.projection = Some(ProjectionGrid::StretchedRotated(sr));
                }
            }

            if pl_present && nj_raw > 0 {
                let nj_u = nj_raw as usize;
                let need = pl_start + pl_octets * nj_u;
                if sec3.len() >= need {
                    let mut pl = Vec::with_capacity(nj_u);
                    for r in 0..nj_u {
                        let off = pl_start + r * pl_octets;
                        let val = match pl_octets {
                            1 => sec3[off] as u32,
                            2 => u16_be(&sec3[off..off + 2]) as u32,
                            3 => u24_be(&sec3[off..off + 3]) as u32,
                            4 => u32_be(&sec3[off..off + 4]),
                            _ => 0,
                        };
                        pl.push(val);
                    }
                    g.pl = Some(Arc::from(pl));
                }
            }

            g.grid_type = match (gdt, pl_present) {
                (0, false) => "regular_ll",
                (0, true) => "reduced_ll",
                (1, false) => "rotated_ll",
                (2, false) => "stretched_ll",
                (3, false) => "stretched_rotated_ll",
                (40, false) => "regular_gg",
                (40, true) => "reduced_gg",
                (41, false) => "rotated_gg",
                (41, true) => "reduced_rotated_gg",
                (42, false) => "stretched_gg",
                (42, true) => "reduced_stretched_gg",
                (43, false) => "stretched_rotated_gg",
                (43, true) => "reduced_stretched_rotated_gg",
                _ => "unknown",
            }
            .to_string();
            return g;
        }
        // Mercator (10) & Mercator LAM (13)
        10 | 13 if sec3.len() >= 72 => {
            g.ni = u32_opt(&sec3[30..34]).map(|v| v as u32);
            g.nj = u32_opt(&sec3[34..38]).map(|v| v as u32);
            g.lat_first = Some(signed4(&sec3[38..42]) as f64 * 1e-6);
            g.lon_first = Some(signed4(&sec3[42..46]) as f64 * 1e-6);
            let res_flags = sec3[46];
            g.uv_relative_to_grid = ((res_flags >> 3) & 1) as i64;
            g.lad = Some(signed4(&sec3[47..51]) as f64 * 1e-6);
            g.lat_last = Some(signed4(&sec3[51..55]) as f64 * 1e-6);
            g.lon_last = Some(signed4(&sec3[55..59]) as f64 * 1e-6);
            g.scan_flags_grib2(sec3[59]);
            g.orientation_of_grid = Some(u32_be(&sec3[60..64]) as f64 * 1e-6);
            g.dx_metres = Some(u32_be(&sec3[64..68]) as f64 * 1e-3);
            g.dy_metres = Some(u32_be(&sec3[68..72]) as f64 * 1e-3);
            if gdt == 13 && sec3.len() >= 88 {
                g.ext = Some(Arc::new(ExtendedGridInfo::LamSubdomain(LamSubdomainInfo {
                    base_gdt: 13,
                    nux: u32_be(&sec3[72..76]),
                    ncx: u32_be(&sec3[76..80]),
                    nuy: u32_be(&sec3[80..84]),
                    ncy: u32_be(&sec3[84..88]),
                })));
            }
            g.grid_type = if gdt == 13 {
                "mercator_lam"
            } else {
                "mercator"
            }
            .to_string();
            return g;
        }
        // Polar stereographic (20) & Polar stereographic LAM (23)
        20 | 23 if sec3.len() >= 65 => {
            g.ni = u32_opt(&sec3[30..34]).map(|v| v as u32);
            g.nj = u32_opt(&sec3[34..38]).map(|v| v as u32);
            g.lat_first = Some(signed4(&sec3[38..42]) as f64 * 1e-6);
            g.lon_first = Some(u32_be(&sec3[42..46]) as f64 * 1e-6);
            g.uv_relative_to_grid = ((sec3[46] >> 3) & 1) as i64;
            g.lad = Some(signed4(&sec3[47..51]) as f64 * 1e-6);
            g.lov = Some(signed4(&sec3[51..55]) as f64 * 1e-6);
            g.dx_metres = Some(u32_be(&sec3[55..59]) as f64 * 1e-3);
            g.dy_metres = Some(u32_be(&sec3[59..63]) as f64 * 1e-3);
            g.projection_centre_flag = Some(sec3[63]);
            g.south_pole_on_plane = (sec3[63] & 0x80) != 0;
            g.scan_flags_grib2(sec3[64]);
            if gdt == 23 && sec3.len() >= 81 {
                g.ext = Some(Arc::new(ExtendedGridInfo::LamSubdomain(LamSubdomainInfo {
                    base_gdt: 23,
                    nux: u32_be(&sec3[65..69]),
                    ncx: u32_be(&sec3[69..73]),
                    nuy: u32_be(&sec3[73..77]),
                    ncy: u32_be(&sec3[77..81]),
                })));
            }
            g.grid_type = if gdt == 23 {
                "polar_stereographic_lam"
            } else {
                "polar_stereographic"
            }
            .to_string();
            return g;
        }
        // Lambert Conformal (30) & Lambert LAM (33)
        30 | 33 if sec3.len() >= 81 => {
            g.ni = u32_opt(&sec3[30..34]).map(|v| v as u32);
            g.nj = u32_opt(&sec3[34..38]).map(|v| v as u32);
            g.lat_first = Some(signed4(&sec3[38..42]) as f64 * 1e-6);
            g.lon_first = Some(u32_be(&sec3[42..46]) as f64 * 1e-6);
            g.uv_relative_to_grid = ((sec3[46] >> 3) & 1) as i64;
            g.lad = Some(signed4(&sec3[47..51]) as f64 * 1e-6);
            g.lov = Some(u32_be(&sec3[51..55]) as f64 * 1e-6);
            g.dx_metres = Some(u32_be(&sec3[55..59]) as f64 * 1e-3);
            g.dy_metres = Some(u32_be(&sec3[59..63]) as f64 * 1e-3);
            g.projection_centre_flag = Some(sec3[63]);
            g.south_pole_on_plane = (sec3[63] & 0x80) != 0;
            g.scan_flags_grib2(sec3[64]);
            g.latin1 = Some(signed4(&sec3[65..69]) as f64 * 1e-6);
            g.latin2 = Some(signed4(&sec3[69..73]) as f64 * 1e-6);
            g.lat_south_pole = Some(signed4(&sec3[73..77]) as f64 * 1e-6);
            g.lon_south_pole = Some(u32_be(&sec3[77..81]) as f64 * 1e-6);
            if gdt == 33 && sec3.len() >= 97 {
                g.ext = Some(Arc::new(ExtendedGridInfo::LamSubdomain(LamSubdomainInfo {
                    base_gdt: 33,
                    nux: u32_be(&sec3[81..85]),
                    ncx: u32_be(&sec3[85..89]),
                    nuy: u32_be(&sec3[89..93]),
                    ncy: u32_be(&sec3[93..97]),
                })));
            }
            g.grid_type = if gdt == 33 { "lambert_lam" } else { "lambert" }.to_string();
            return g;
        }
        // HEALPix (150)
        150 => {
            if let Some(hp) = crate::healpix::parse_grib2_healpix_section3(sec3) {
                g.grid_type = "healpix".to_string();
                g.n = Some(hp.nside);
                g.lon_first = Some(hp.lon_first_deg);
                g.ordering_convention = Some(match hp.ordering_convention {
                    0 => "ring".to_string(),
                    1 => "nested".to_string(),
                    other => other.to_string(),
                });
                g.grid_point_position = Some(hp.grid_point_position);
                g.uv_relative_to_grid = i64::from(hp.uv_relative_to_grid);
                g.scan_flags_grib2(hp.scanning_mode);
            }
            return g;
        }
        // Issue #8 projections: Transverse Mercator (12), Albers (31), Space View (90),
        // Unstructured Grid (101), Lambert Azimuthal Equal Area (140)
        12 | 31 | 90 | 101 | 140 => {
            if let Ok(proj) = parse_projection_section3(sec3) {
                match &proj {
                    ProjectionGrid::Laea(l) => {
                        g.grid_type = "lambert_azimuthal_equal_area".to_string();
                        g.ni = Some(l.nx);
                        g.nj = Some(l.ny);
                        g.lat_first = Some(l.lat_first);
                        g.lon_first = Some(l.lon_first);
                        g.lad = Some(l.standard_parallel);
                        g.lov = Some(l.central_longitude);
                        g.dx_metres = Some(l.dx_metres);
                        g.dy_metres = Some(l.dy_metres);
                        g.uv_relative_to_grid = i64::from(l.scanning.uv_relative_to_grid);
                        g.scan_flags_grib2(l.scanning.to_scan_byte());
                    }
                    ProjectionGrid::Albers(a) => {
                        g.grid_type = "albers".to_string();
                        g.ni = Some(a.nx);
                        g.nj = Some(a.ny);
                        g.lat_first = Some(a.lat_first);
                        g.lon_first = Some(a.lon_first);
                        g.lad = Some(a.lad);
                        g.lov = Some(a.lov);
                        g.dx_metres = Some(a.dx_metres);
                        g.dy_metres = Some(a.dy_metres);
                        g.latin1 = Some(a.latin1);
                        g.latin2 = Some(a.latin2);
                        g.lat_south_pole = Some(a.lat_south_pole);
                        g.lon_south_pole = Some(a.lon_south_pole);
                        g.projection_centre_flag = Some(a.projection_centre_flag);
                        g.south_pole_on_plane = (a.projection_centre_flag & 0x80) != 0;
                        g.uv_relative_to_grid = i64::from(a.scanning.uv_relative_to_grid);
                        g.scan_flags_grib2(a.scanning.to_scan_byte());
                    }
                    ProjectionGrid::SpaceView(sv) => {
                        g.grid_type = "space_view".to_string();
                        g.ni = Some(sv.nx);
                        g.nj = Some(sv.ny);
                        g.orientation_of_grid = Some(sv.orientation);
                        g.uv_relative_to_grid = i64::from(sv.scanning.uv_relative_to_grid);
                        g.scan_flags_grib2(sv.scanning.to_scan_byte());
                    }
                    ProjectionGrid::TransverseMercator(tm) => {
                        g.grid_type = "transverse_mercator".to_string();
                        g.ni = Some(tm.ni);
                        g.nj = Some(tm.nj);
                        g.uv_relative_to_grid = i64::from(tm.scanning.uv_relative_to_grid);
                        g.scan_flags_grib2(tm.scanning.to_scan_byte());
                    }
                    ProjectionGrid::Unstructured(_) => {
                        g.grid_type = "unstructured_grid".to_string();
                    }
                    ProjectionGrid::StretchedRotated(_) => {}
                }
                g.projection = Some(proj);
            } else {
                g.grid_type = match gdt {
                    12 => "transverse_mercator",
                    31 => "albers",
                    90 => "space_view",
                    101 => "unstructured_grid",
                    140 => "lambert_azimuthal_equal_area",
                    _ => "unknown",
                }
                .to_string();
            }
            return g;
        }
        // Bi-Fourier Spectral LAM (61: Mercator, 62: Polar Stereographic, 63: Lambert)
        61 | 62 | 63 => {
            if let Ok(bf) = parse_bifourier_grid(sec3) {
                g.j_param = Some(bf.n);
                g.k_param = Some(bf.m);
                g.m_param = Some(bf.truncation_type as u32);
                apply_earth_shape(&bf.earth, &mut g);
                match gdt {
                    61 if sec3.len() >= 112 => {
                        g.lat_first = Some(signed4(&sec3[88..92]) as f64 * 1e-6);
                        g.lon_first = Some(signed4(&sec3[92..96]) as f64 * 1e-6);
                        g.lad = Some(signed4(&sec3[96..100]) as f64 * 1e-6);
                        g.lat_last = Some(signed4(&sec3[100..104]) as f64 * 1e-6);
                        g.lon_last = Some(signed4(&sec3[104..108]) as f64 * 1e-6);
                        g.orientation_of_grid = Some(u32_be(&sec3[108..112]) as f64 * 1e-6);
                    }
                    62 if sec3.len() >= 106 => {
                        g.lat_first = Some(signed4(&sec3[88..92]) as f64 * 1e-6);
                        g.lon_first = Some(u32_be(&sec3[92..96]) as f64 * 1e-6);
                        g.uv_relative_to_grid = ((sec3[96] >> 3) & 1) as i64;
                        g.lad = Some(signed4(&sec3[97..101]) as f64 * 1e-6);
                        g.lov = Some(signed4(&sec3[101..105]) as f64 * 1e-6);
                        g.projection_centre_flag = Some(sec3[105]);
                        g.south_pole_on_plane = (sec3[105] & 0x80) != 0;
                    }
                    63 if sec3.len() >= 121 => {
                        g.lat_first = Some(signed4(&sec3[88..92]) as f64 * 1e-6);
                        g.lon_first = Some(u32_be(&sec3[92..96]) as f64 * 1e-6);
                        g.lad = Some(signed4(&sec3[96..100]) as f64 * 1e-6);
                        g.lov = Some(u32_be(&sec3[100..104]) as f64 * 1e-6);
                        g.projection_centre_flag = Some(sec3[104]);
                        g.south_pole_on_plane = (sec3[104] & 0x80) != 0;
                        g.latin1 = Some(signed4(&sec3[105..109]) as f64 * 1e-6);
                        g.latin2 = Some(signed4(&sec3[109..113]) as f64 * 1e-6);
                        g.lat_south_pole = Some(signed4(&sec3[113..117]) as f64 * 1e-6);
                        g.lon_south_pole = Some(u32_be(&sec3[117..121]) as f64 * 1e-6);
                    }
                    _ => {}
                }
                g.ext = Some(Arc::new(ExtendedGridInfo::BiFourier(bf)));
            }
            g.grid_type = match gdt {
                61 => "mercator_bf",
                62 => "polar_stereographic_bf",
                _ => "lambert_bf",
            }
            .to_string();
            return g;
        }
        // Triangular icosahedral grid (100)
        100 => {
            if let Ok(t) = parse_triangular_grid(sec3) {
                g.n = Some(t.ni);
                g.ni = Some(t.ni);
                g.nj = Some(t.nd);
                g.lat_first = Some(t.lat_pole);
                g.lon_first = Some(t.lon_pole);
                g.orientation_of_grid = Some(t.lon_first_diamond);
                g.grid_point_position = Some(t.grid_point_position);
                if g.number_of_points == 0 {
                    g.number_of_points = t.effective_point_count();
                }
                g.ext = Some(Arc::new(ExtendedGridInfo::Triangular(t)));
            }
            g.grid_type = "triangular_grid".to_string();
            return g;
        }
        // Equatorial azimuthal equidistant (110)
        110 => {
            if let Ok(eq) = parse_equatorial_azimuthal_equidistant(sec3) {
                g.ni = Some(eq.nx);
                g.nj = Some(eq.ny);
                g.lat_first = Some(eq.lat_tangency);
                g.lon_first = Some(eq.lon_tangency);
                g.dx_metres = Some(eq.dx_metres);
                g.dy_metres = Some(eq.dy_metres);
                g.uv_relative_to_grid = i64::from(eq.scanning.uv_relative_to_grid);
                g.scan_flags_grib2(eq.scanning.to_scan_byte());
                g.projection_centre_flag = Some(eq.projection_centre_flag);
                g.south_pole_on_plane = (eq.projection_centre_flag & 0x80) != 0;
                if g.number_of_points == 0 {
                    g.number_of_points = (eq.nx as usize).saturating_mul(eq.ny as usize);
                }
                g.ext = Some(Arc::new(ExtendedGridInfo::EquatorialAzimuthalEquidistant(
                    eq,
                )));
            }
            g.grid_type = "equatorial_azimuthal_equidistant".to_string();
            return g;
        }
        // Azimuth-range radar polar scan (120)
        120 => {
            if let Ok(r) = parse_azimuth_range(sec3) {
                g.ni = Some(r.nb);
                g.nj = Some(r.nr);
                g.lat_first = Some(r.lat_centre);
                g.lon_first = Some(r.lon_centre);
                g.dx_metres = Some(r.dx_metres);
                g.scan_flags_grib2(r.scanning.to_scan_byte());
                if g.number_of_points == 0 {
                    g.number_of_points = (r.nb as usize).saturating_mul(r.nr as usize);
                }
                g.ext = Some(Arc::new(ExtendedGridInfo::AzimuthRange(r)));
            }
            g.grid_type = "azimuth_range".to_string();
            return g;
        }
        // Irregular lat/lon (130)
        130 => {
            if let Ok(ir) = parse_irregular_latlon(sec3) {
                if g.number_of_points == 0 {
                    g.number_of_points = ir.latitudes.len();
                }
                g.lat_first = ir.latitudes.first().copied();
                g.lon_first = ir.longitudes.first().copied();
                g.lat_last = ir.latitudes.last().copied();
                g.lon_last = ir.longitudes.last().copied();
                g.ext = Some(Arc::new(ExtendedGridInfo::IrregularLatLon(ir)));
            }
            g.grid_type = "irregular_latlon".to_string();
            return g;
        }
        // Cross-section (1000)
        1000 => {
            if let Ok(cs) = parse_cross_section(sec3) {
                g.ni = Some(cs.nh);
                g.nj = Some(cs.nv as u32);
                g.lat_first = Some(cs.lat_first);
                g.lon_first = Some(cs.lon_first);
                g.lat_last = Some(cs.lat_last);
                g.lon_last = Some(cs.lon_last);
                g.scan_flags_grib2(cs.scanning.to_scan_byte());
                if g.number_of_points == 0 {
                    g.number_of_points = (cs.nh as usize).saturating_mul(cs.nv as usize);
                }
                g.ext = Some(Arc::new(ExtendedGridInfo::CrossSection(cs)));
            }
            g.grid_type = "cross_section".to_string();
            return g;
        }
        // Hovmoller diagram (1100)
        1100 => {
            if let Ok(h) = parse_hovmoller(sec3) {
                g.ni = u32::try_from(h.nh).ok();
                g.nj = Some(h.nt);
                g.lat_first = Some(h.lat_first);
                g.lon_first = Some(h.lon_first);
                g.lat_last = Some(h.lat_last);
                g.lon_last = Some(h.lon_last);
                g.scan_flags_grib2(h.scanning.to_scan_byte());
                if g.number_of_points == 0 {
                    g.number_of_points = (h.nh as usize).saturating_mul(h.nt as usize);
                }
                g.ext = Some(Arc::new(ExtendedGridInfo::Hovmoller(h)));
            }
            g.grid_type = "Hovmoller".to_string();
            return g;
        }
        // Time section (1200)
        1200 => {
            if let Ok(ts) = parse_time_section(sec3) {
                g.ni = Some(ts.nt);
                g.nj = Some(ts.nv as u32);
                if g.number_of_points == 0 {
                    g.number_of_points = (ts.nt as usize).saturating_mul(ts.nv as usize);
                }
                g.ext = Some(Arc::new(ExtendedGridInfo::TimeSection(ts)));
            }
            g.grid_type = "time_section".to_string();
            return g;
        }
        // NCEP local rotated Arakawa grid (32769)
        32769 => {
            if sec3.len() < 80 {
                return g;
            }
            g.ni = u32_opt(&sec3[30..34]).map(|v| v as u32);
            let nj_raw = u32_be(&sec3[34..38]);
            g.nj = Some(nj_raw);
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
            g.angle_subdivisions = Some(div / mul);
            let lat1 = signed4(&sec3[46..50]) as f64 * scale;
            let lon1 = signed4(&sec3[50..54]) as f64 * scale;
            g.uv_relative_to_grid = ((sec3[54] >> 3) & 1) as i64;
            let lat2 = signed4(&sec3[55..59]) as f64 * scale;
            let lon2 = signed4(&sec3[59..63]) as f64 * scale;
            g.lat_first = Some(lat1);
            g.lon_first = Some(lon1);
            g.lat_last = Some(lat2);
            g.lon_last = Some(lon2);
            let di = u32_opt(&sec3[63..67]).map(|v| v as u32);
            let dj = u32_opt(&sec3[67..71]).map(|v| v as u32);
            g.di = di.map(|v| f64::from(v) * scale);
            g.dj = dj.map(|v| f64::from(v) * scale);
            g.scan_flags_grib2(sec3[71]);
            if g.number_of_points == 0 {
                if let Some(ni) = g.ni {
                    g.number_of_points = (ni as usize).saturating_mul(nj_raw as usize);
                }
            }
            g.ext = Some(Arc::new(ExtendedGridInfo::Ncep32769(Ncep32769Info {
                centre_latitude_deg: lat2,
                centre_longitude_deg: lon2,
                di,
                dj,
                latitude_of_grid_points: signed4(&sec3[72..76]) as i32,
                longitude_of_grid_points: u32_be(&sec3[76..80]),
            })));
            g.grid_type = "ncep_32769".to_string();
            return g;
        }
        40110 | 40120 => g.grid_type = "lambert_bf".to_string(),
        _ => {}
    }
    g
}

#[inline]
fn spectral_truncation_count(j: u32, k: u32, m: u32) -> usize {
    let total: u128 = if j == k && j == m {
        let j1 = u128::from(j) + 1;
        j1 * (j1 + 1)
    } else {
        // Closed-form arithmetic series for pentagonal truncation coefficient count:
        // sum_{mm=0..=m} max(0, min(k, j + mm) - mm + 1) * 2
        let j_u = u128::from(j);
        let k_u = u128::from(k);
        let m_u = u128::from(m);
        let mut pairs = 0u128;
        let a = if k_u >= j_u {
            let m1 = m_u.min(k_u - j_u);
            pairs += (m1 + 1) * (j_u + 1);
            k_u - j_u + 1
        } else {
            0
        };
        let b = m_u.min(k_u);
        if a <= b {
            let count = b - a + 1;
            let first = k_u - a + 1;
            let last = k_u - b + 1;
            pairs += count * (first + last) / 2;
        }
        pairs * 2
    };
    usize::try_from(total).unwrap_or(usize::MAX)
}

/// Match `ecCodes` `LatlonIncrement.cc:76-114`.
fn compute_increment(
    given: bool,
    raw_inc: Option<f64>,
    scans_positively: bool,
    first: f64,
    mut last: f64,
    n_points: u32,
    is_longitude: bool,
) -> f64 {
    if is_longitude && last < first && scans_positively {
        last += 360.0;
    }
    if given {
        if let Some(v) = raw_inc {
            return v;
        }
    }
    if n_points < 2 {
        return raw_inc.unwrap_or(0.0);
    }
    let denom = (n_points - 1) as f64;
    if !is_longitude {
        return (first - last).abs() / denom;
    }
    if !scans_positively {
        if first > last {
            (first - last) / denom
        } else {
            (first + 360.0 - last) / denom
        }
    } else if last > first {
        (last - first) / denom
    } else {
        (last + 360.0 - first) / denom
    }
}

#[inline]
pub(crate) fn normalise_longitude(mut lon: f64) -> f64 {
    while lon < 0.0 {
        lon += 360.0;
    }
    while lon >= 360.0 {
        lon -= 360.0;
    }
    lon
}

/// Compute `2 * trunc` Gaussian latitudes in descending order (+90 -> -90),
/// matching `grib_geography.cc:29-150` (`precision = 1e-14`, Newton-Raphson on Legendre polynomials).
pub fn gaussian_latitudes(trunc: usize) -> Result<Vec<f64>, DecodeError> {
    if trunc == 0 {
        return Err(DecodeError::InvalidData {
            msg: "Gaussian N cannot be 0".to_string(),
        });
    }
    const BESSEL_ZEROS: [f64; 50] = [
        2.4048255577E0,
        5.5200781103E0,
        8.6537279129E0,
        11.7915344391E0,
        14.9309177086E0,
        18.0710639679E0,
        21.2116366299E0,
        24.3524715308E0,
        27.4934791320E0,
        30.6346064684E0,
        33.7758202136E0,
        36.9170983537E0,
        40.0584257646E0,
        43.1997917132E0,
        46.3411883717E0,
        49.4826098974E0,
        52.6240518411E0,
        55.7655107550E0,
        58.9069839261E0,
        62.0484691902E0,
        65.1899648002E0,
        68.3314693299E0,
        71.4729816036E0,
        74.6145006437E0,
        77.7560256304E0,
        80.8975558711E0,
        84.0390907769E0,
        87.1806298436E0,
        90.3221726372E0,
        93.4637187819E0,
        96.6052679510E0,
        99.7468198587E0,
        102.8883742542E0,
        106.0299309165E0,
        109.1714896498E0,
        112.3130502805E0,
        115.4546126537E0,
        118.5961766309E0,
        121.7377420880E0,
        124.8793089132E0,
        128.0208770059E0,
        131.1624462752E0,
        134.3040166383E0,
        137.4455880203E0,
        140.5871603528E0,
        143.7287335737E0,
        146.8703076258E0,
        150.0118824570E0,
        153.1534580192E0,
        156.2950342685E0,
    ];

    let nlat = trunc * 2;
    let mut lats = vec![0.0_f64; nlat];
    for i in 0..trunc {
        lats[i] = if i < BESSEL_ZEROS.len() {
            BESSEL_ZEROS[i]
        } else {
            lats[i - 1] + PI
        };
    }

    let rad2deg = 180.0 / PI;
    let convval = 1.0 - ((2.0 / PI) * (2.0 / PI)) * 0.25;
    let denom = (((nlat as f64) + 0.5) * ((nlat as f64) + 0.5) + convval).sqrt();
    let precision = 1.0e-14_f64;

    for jlat in 0..trunc {
        let mut root = (lats[jlat] / denom).cos();
        let mut iter = 0usize;
        let mut conv = 1.0_f64;

        while conv.abs() >= precision {
            let mut mem2 = 1.0_f64;
            let mut mem1 = root;
            let mut legfonc = 0.0_f64;
            for legi in 0..nlat {
                let lp1 = (legi + 1) as f64;
                legfonc = ((2.0 * lp1 - 1.0) * root * mem1 - (legi as f64) * mem2) / lp1;
                mem2 = mem1;
                mem1 = legfonc;
            }
            conv = legfonc / (((nlat as f64) * (mem2 - root * legfonc)) / (1.0 - root * root));
            root -= conv;
            iter += 1;
            if iter > 10 {
                return Err(DecodeError::InvalidData {
                    msg: format!("Gaussian latitude solver did not converge for N={trunc}"),
                });
            }
        }
        lats[jlat] = root.asin() * rad2deg;
        lats[nlat - 1 - jlat] = -lats[jlat];
    }

    Ok(lats)
}

fn generate_regular_longitudes(
    lon1: f64,
    lon2: f64,
    ni: usize,
    i_scans_negatively: bool,
) -> Vec<f64> {
    let mut lons = vec![0.0_f64; ni];
    if ni == 0 {
        return lons;
    }
    let mut idir = if ni > 1 {
        if i_scans_negatively {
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
    if i_scans_negatively {
        idir = -idir;
    } else if ni > 1 && cur + ((ni - 2) as f64) * idir > 360.0 {
        cur -= 360.0;
    }

    for slot in lons.iter_mut() {
        *slot = cur;
        cur += idir;
    }
    lons[ni - 1] = if lon2 > 0.0 {
        normalise_longitude(lon2)
    } else {
        lon2
    };
    lons
}

/// Binary search matching `Gaussian.cc:98-119`.
fn binary_search_gaussian_lat(lats: &[f64], target: f64) -> Option<usize> {
    let mut low = 0isize;
    let mut high = lats.len() as isize - 1;
    while low <= high {
        let mid = ((low + high) / 2) as usize;
        if (target - lats[mid]).abs() < 1e-3 {
            return Some(mid);
        }
        if target < lats[mid] {
            low = mid as isize + 1;
        } else {
            high = mid as isize - 1;
        }
    }
    None
}

pub(crate) fn binary_search_descending_floor(lats: &[f64], x: f64) -> usize {
    let mut jl = 0usize;
    let mut ju = lats.len() - 1;
    while ju - jl > 1 {
        let jm = (ju + jl) >> 1;
        if (x - lats[jm]).abs() < 1e-3 {
            return jm;
        }
        if x < lats[jm] {
            jl = jm;
        } else {
            ju = jm;
        }
    }
    jl
}

pub(crate) fn is_gaussian_global(
    lat1: f64,
    lat2: f64,
    lon1: f64,
    lon2: f64,
    num_points_equator: u32,
    lats: &[f64],
    angular_precision: f64,
) -> bool {
    if lats.len() < 2 || num_points_equator == 0 {
        return false;
    }
    let d = (lats[0] - lats[1]).abs();
    let delta = 360.0 / (num_points_equator as f64);
    let lon2_global = 360.0 - delta;
    let lon2_diff = (lon2 - lon2_global).abs() - delta;
    !((lat1 - lats[0]).abs() >= d
        || (lat2 + lats[0]).abs() >= d
        || lon1 != 0.0
        || lon2_diff > angular_precision)
}

/// Compute `npoints` and `olon_first` for one row of a reduced Gaussian subarea
/// (`grib_gaussian_reduced.cc:270-310`). Uses exact rational microdegree comparison.
pub(crate) fn reduced_row_subarea(pl_j: u32, lon_first: f64, lon_last: f64) -> (usize, f64) {
    let mut lon_e = lon_last;
    while lon_e < lon_first {
        lon_e += 360.0;
    }
    // Compare using 10^9 scaled integers to avoid precision drift at 360 / pl_j multiples
    const SCALE: i128 = 1_000_000_000;
    let w_num = (lon_first * SCALE as f64).round() as i128;
    let e_num = (lon_e * SCALE as f64).round() as i128;
    let pl_i = pl_j as i128;
    let num_360 = 360 * SCALE;

    // Nw = ceil(w / (360/pl)) = ceil(w_num * pl / num_360)
    let nw =
        (w_num * pl_i).div_euclid(num_360) + i128::from((w_num * pl_i).rem_euclid(num_360) != 0);
    // Ne = floor(e / (360/pl)) = floor(e_num * pl / num_360)
    let ne = (e_num * pl_i).div_euclid(num_360);
    if nw > ne {
        return (0, 0.0);
    }
    let count = (pl_i.min(ne - nw + 1)) as usize;
    let olon_first = (nw as f64) * 360.0 / (pl_j as f64);
    (count, olon_first)
}

const PROJ_RAD2DEG: f64 = 57.295_779_513_082_32;
const PROJ_DEG2RAD: f64 = 0.017_453_292_519_943_295;
const PROJ_PI_OVER_2: f64 = std::f64::consts::FRAC_PI_2;
const PROJ_EPSILON: f64 = 1.0e-10;

/// Port of `ecCodes` `unrotate` (`grib_geography.cc:279-330`).
#[inline]
fn unrotate_point(
    inlat: f64,
    inlon: f64,
    angle_of_rot: f64,
    south_pole_lat: f64,
    south_pole_lon: f64,
) -> (f64, f64) {
    let latr = inlat * PROJ_DEG2RAD;
    let lonr = inlon * PROJ_DEG2RAD;
    let xd = lonr.cos() * latr.cos();
    let yd = lonr.sin() * latr.cos();
    let zd = latr.sin();

    let t = -(90.0 + south_pole_lat);
    let o = -south_pole_lon;

    let sin_t = (PROJ_DEG2RAD * t).sin();
    let cos_t = (PROJ_DEG2RAD * t).cos();
    let sin_o = (PROJ_DEG2RAD * o).sin();
    let cos_o = (PROJ_DEG2RAD * o).cos();

    let x = cos_t * cos_o * xd + sin_o * yd + sin_t * cos_o * zd;
    let y = -cos_t * sin_o * xd + cos_o * yd - sin_t * sin_o * zd;
    let z = (-sin_t * xd + cos_t * zd).clamp(-1.0, 1.0);

    let ret_lat = z.asin() * PROJ_RAD2DEG;
    let ret_lon = y.atan2(x) * PROJ_RAD2DEG;

    let rounded_lat = ((ret_lat * 1_000_000.0) as f32).round() as f64 / 1_000_000.0;
    let rounded_lon = ((ret_lon * 1_000_000.0) as f32).round() as f64 / 1_000_000.0 - angle_of_rot;
    (rounded_lat, rounded_lon)
}

#[inline]
fn adjust_lon_radians(mut lon: f64) -> f64 {
    if lon > PI {
        lon -= 2.0 * PI;
    }
    if lon < -PI {
        lon += 2.0 * PI;
    }
    lon
}

#[inline]
fn compute_ellipsoid_phi(eccent: f64, ts: f64) -> Result<f64, DecodeError> {
    let eccnth = 0.5 * eccent;
    let mut phi = std::f64::consts::FRAC_PI_2 - 2.0 * ts.atan();
    for _ in 0..=15 {
        let sinpi = phi.sin();
        let con = eccent * sinpi;
        let dphi = std::f64::consts::FRAC_PI_2
            - 2.0 * (ts * ((1.0 - con) / (1.0 + con)).powf(eccnth)).atan()
            - phi;
        phi += dphi;
        if dphi.abs() <= PROJ_EPSILON {
            return Ok(phi);
        }
    }
    Err(DecodeError::InvalidData {
        msg: "ellipsoid inverse latitude computation failed to converge".to_string(),
    })
}

#[inline]
fn compute_ellipsoid_m(eccent: f64, sinphi: f64, cosphi: f64) -> f64 {
    let con = eccent * sinphi;
    cosphi / (1.0 - con * con).sqrt()
}

#[inline]
fn compute_ellipsoid_t(eccent: f64, phi: f64, sinphi: f64) -> f64 {
    let con = eccent * sinphi;
    let com = 0.5 * eccent;
    let factor = ((1.0 - con) / (1.0 + con)).powf(com);
    (0.5 * (std::f64::consts::FRAC_PI_2 - phi)).tan() / factor
}

fn build_miller_1d(grid: &GridInfo) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
    let ni = grid.ni.ok_or_else(|| DecodeError::InvalidData {
        msg: format!("{} missing Ni", grid.grid_type),
    })? as usize;
    let nj = grid.nj.ok_or_else(|| DecodeError::InvalidData {
        msg: format!("{} missing Nj", grid.grid_type),
    })? as usize;
    let lat1 = grid.lat_first.unwrap_or(0.0);
    let lat2 = grid.lat_last.unwrap_or(0.0);
    let lon1 = grid.lon_first.unwrap_or(0.0);
    let lon2 = grid.lon_last.unwrap_or(0.0);
    let mut lats = Vec::with_capacity(nj);
    if nj == 1 {
        lats.push(lat1);
    } else if nj > 1 {
        let y1 = 1.25 * (0.8 * lat1.to_radians()).tan().asinh();
        let y2 = 1.25 * (0.8 * lat2.to_radians()).tan().asinh();
        let denom = (nj - 1) as f64;
        for j in 0..nj {
            if j == 0 {
                lats.push(lat1);
            } else if j == nj - 1 {
                lats.push(lat2);
            } else {
                let f = (j as f64) / denom;
                let y = y1 + f * (y2 - y1);
                lats.push((1.25 * (0.8 * y).sinh().atan()).to_degrees());
            }
        }
    }
    let lons = generate_regular_longitudes(lon1, lon2, ni, grid.i_scans_negatively);
    Ok((lats, lons))
}

pub(crate) fn build_regular_ll_1d(grid: &GridInfo) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
    let ni = grid.ni.ok_or_else(|| DecodeError::InvalidData {
        msg: format!("{} missing Ni", grid.grid_type),
    })? as usize;
    let nj = grid.nj.ok_or_else(|| DecodeError::InvalidData {
        msg: format!("{} missing Nj", grid.grid_type),
    })? as usize;
    let lat1 = grid.lat_first.unwrap_or(0.0);
    let lat2 = grid.lat_last.unwrap_or(0.0);
    let lon1 = grid.lon_first.unwrap_or(0.0);
    let lon2 = grid.lon_last.unwrap_or(0.0);
    let mut jdir = if let Some(dj) = grid.dj {
        dj
    } else if nj > 1 {
        (lat1 - lat2).abs() / ((nj - 1) as f64)
    } else {
        0.0
    };
    if grid.j_scans_positively {
        jdir = -jdir;
    }
    let mut lats = Vec::with_capacity(nj);
    let mut cur_lat = lat1;
    for _ in 0..nj {
        lats.push(cur_lat);
        cur_lat -= jdir;
    }
    if nj > 0 {
        lats[nj - 1] = lat2;
    }
    let lons = generate_regular_longitudes(lon1, lon2, ni, grid.i_scans_negatively);
    Ok((lats, lons))
}

pub(crate) fn build_regular_gg_1d(grid: &GridInfo) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
    let ni = grid.ni.ok_or_else(|| DecodeError::InvalidData {
        msg: format!("{} missing Ni", grid.grid_type),
    })? as usize;
    let nj = grid.nj.ok_or_else(|| DecodeError::InvalidData {
        msg: format!("{} missing Nj", grid.grid_type),
    })? as usize;
    let trunc = grid.n.ok_or_else(|| DecodeError::InvalidData {
        msg: format!("{} missing N", grid.grid_type),
    })? as usize;
    let full_lats = gaussian_latitudes(trunc)?;
    let size = full_lats.len();
    let lat1 = grid.lat_first.unwrap_or(full_lats[0]);
    let mut istart =
        binary_search_gaussian_lat(&full_lats, lat1).ok_or_else(|| DecodeError::InvalidData {
            msg: format!("failed to locate Gaussian start latitude {lat1}"),
        })?;
    let mut lats = Vec::with_capacity(nj);
    if grid.j_scans_positively {
        for _ in 0..nj {
            lats.push(full_lats[istart]);
            if istart == 0 {
                istart = size - 1;
            } else {
                istart -= 1;
            }
        }
    } else {
        for _ in 0..nj {
            lats.push(full_lats[istart]);
            istart += 1;
            if istart >= size {
                istart = 0;
            }
        }
    }
    let lons = generate_regular_longitudes(
        grid.lon_first.unwrap_or(0.0),
        grid.lon_last.unwrap_or(0.0),
        ni,
        grid.i_scans_negatively,
    );
    Ok((lats, lons))
}

fn build_reduced_gg_1d(grid: &GridInfo) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
    let trunc = grid.n.ok_or_else(|| DecodeError::InvalidData {
        msg: format!("{} missing N", grid.grid_type),
    })? as usize;
    let pl = grid.pl.as_ref().ok_or_else(|| DecodeError::InvalidData {
        msg: format!("{} missing pl array", grid.grid_type),
    })?;
    let full_lats = gaussian_latitudes(trunc)?;
    let nv = grid.number_of_points;
    let mut lats = Vec::with_capacity(nv);
    let mut lons = Vec::with_capacity(nv);

    let lat_first = grid.lat_first.unwrap_or(full_lats[0]);
    let lat_last = grid.lat_last.unwrap_or(*full_lats.last().unwrap_or(&0.0));
    let lon_first = normalise_longitude(grid.lon_first.unwrap_or(0.0));
    let lon_last = normalise_longitude(grid.lon_last.unwrap_or(0.0));
    let max_pl = pl.iter().copied().max().unwrap_or(0);
    let ang_prec = grid
        .angle_subdivisions
        .map(|s| 1.0 / s)
        .unwrap_or(1.0 / 1_000_000.0);
    let is_global = is_gaussian_global(
        lat_first, lat_last, lon_first, lon_last, max_pl, &full_lats, ang_prec,
    );

    if is_global && pl.len() <= full_lats.len() {
        let mut overflow = false;
        for (j, &row_count) in pl.iter().enumerate() {
            if lats.len() + (row_count as usize) > nv {
                overflow = true;
                break;
            }
            let lat_j = full_lats[j];
            let rc_f = row_count as f64;
            for i in 0..row_count {
                lons.push((i as f64) * 360.0 / rc_f);
                lats.push(lat_j);
            }
        }
        if !overflow && lats.len() == nv {
            return Ok((lats, lons));
        }
        lats.clear();
        lons.clear();
    }

    let start_lat_idx = binary_search_descending_floor(&full_lats, lat_first);
    for (j, &pl_j) in pl.iter().enumerate() {
        if pl_j == 0 {
            continue;
        }
        let delta = 360.0 / (pl_j as f64);
        let (row_count, olon_first) = reduced_row_subarea(pl_j, lon_first, lon_last);
        let lat_j = full_lats.get(start_lat_idx + j).copied().unwrap_or(0.0);
        for i in 0..row_count {
            lons.push(normalise_longitude(olon_first + (i as f64) * delta));
            lats.push(lat_j);
        }
    }
    Ok((lats, lons))
}

/// Emit 2D projected coordinates in raw GRIB scan order (`i_scans_negatively`,
/// `j_scans_positively`, `j_points_are_consecutive`) so `(latitudes[k], longitudes[k])`
/// aligns 1:1 with raw decoded `values[k]` at every flat index `k`.
#[inline]
fn emit_scan_ordered_2d<F>(
    nx: usize,
    ny: usize,
    grid: &GridInfo,
    mut point_fn: F,
) -> Result<GridCoordinates, DecodeError>
where
    F: FnMut(usize, usize) -> Result<(f64, f64), DecodeError>,
{
    let total = nx * ny;
    let mut latitudes = Vec::with_capacity(total);
    let mut longitudes = Vec::with_capacity(total);
    let i_neg = grid.i_scans_negatively;
    let j_pos = grid.j_scans_positively;
    if grid.j_points_are_consecutive {
        for i_scan in 0..nx {
            let i = if i_neg { nx - 1 - i_scan } else { i_scan };
            for j_scan in 0..ny {
                let j = if j_pos { j_scan } else { ny - 1 - j_scan };
                let (lat, lon) = point_fn(i, j)?;
                latitudes.push(lat);
                longitudes.push(lon);
            }
        }
    } else {
        for j_scan in 0..ny {
            let j = if j_pos { j_scan } else { ny - 1 - j_scan };
            for i_scan in 0..nx {
                let i = if i_neg { nx - 1 - i_scan } else { i_scan };
                let (lat, lon) = point_fn(i, j)?;
                latitudes.push(lat);
                longitudes.push(lon);
            }
        }
    }
    Ok(GridCoordinates::Regular2D {
        ny,
        nx,
        latitudes,
        longitudes,
    })
}

/// Port of `PolarStereographic.cc:88-228`.
fn build_polar_stereographic(grid: &GridInfo) -> Result<GridCoordinates, DecodeError> {
    if grid.earth_is_oblate {
        return Err(DecodeError::InvalidData {
            msg: "polar_stereographic only supported for spherical earth".to_string(),
        });
    }
    let nx = grid.ni.ok_or_else(|| DecodeError::InvalidData {
        msg: "polar_stereographic missing Nx".to_string(),
    })? as usize;
    let ny = grid.nj.ok_or_else(|| DecodeError::InvalidData {
        msg: "polar_stereographic missing Ny".to_string(),
    })? as usize;
    let nv = grid.number_of_points;
    if nv != nx * ny {
        return Err(DecodeError::InvalidData {
            msg: format!("polar_stereographic point count mismatch ({nv} != {nx}x{ny})"),
        });
    }
    let radius = grid.earth_radius_metres.unwrap_or(6_367_470.0);
    let dx = grid.dx_metres.unwrap_or(0.0);
    let dy = grid.dy_metres.unwrap_or(0.0);
    let central_lon = grid.lov.unwrap_or(0.0) * PROJ_DEG2RAD;
    let central_lat = grid.lad.unwrap_or(60.0) * PROJ_DEG2RAD;
    let lat_first = grid.lat_first.unwrap_or(0.0) * PROJ_DEG2RAD;
    let lon_first = grid.lon_first.unwrap_or(0.0) * PROJ_DEG2RAD;

    let sign = if central_lat < 0.0 { -1.0 } else { 1.0 };
    let has_secant = (central_lat.abs() - PROJ_PI_OVER_2).abs() > PROJ_EPSILON;
    let (mcs, tcs) = if has_secant {
        let con1 = sign * central_lat;
        (con1.cos(), (0.5 * (PROJ_PI_OVER_2 - con1)).tan())
    } else {
        (0.0, 1.0)
    };

    let con1 = sign * (lon_first - central_lon);
    let ts_init = (0.5 * (PROJ_PI_OVER_2 - sign * lat_first)).tan();
    let height = if has_secant {
        radius * mcs * ts_init / tcs
    } else {
        2.0 * radius * ts_init
    };
    let false_easting = -(sign * height * con1.sin());
    let false_northing = -(-sign * height * con1.cos());

    emit_scan_ordered_2d(nx, ny, grid, |i, j| {
        let x = (i as f64) * dx;
        let y = (j as f64) * dy;
        let px = (x - false_easting) * sign;
        let py = (y - false_northing) * sign;
        let rh = (px * px + py * py).sqrt();
        let ts = if has_secant {
            rh * tcs / (radius * mcs)
        } else {
            rh / (2.0 * radius)
        };
        let lat_deg = sign * (PROJ_PI_OVER_2 - 2.0 * ts.atan()) * PROJ_RAD2DEG;
        let lon_rad = if rh == 0.0 {
            sign * central_lon
        } else {
            sign * px.atan2(-py) + central_lon
        };
        let mut lon_deg = lon_rad * PROJ_RAD2DEG;
        while lon_deg < 0.0 {
            lon_deg += 360.0;
        }
        while lon_deg > 360.0 {
            lon_deg -= 360.0;
        }
        Ok((lat_deg, lon_deg))
    })
}

/// Port of `LambertConformal.cc:99-454`.
fn build_lambert(grid: &GridInfo) -> Result<GridCoordinates, DecodeError> {
    let nx = grid.ni.ok_or_else(|| DecodeError::InvalidData {
        msg: "lambert missing Nx".to_string(),
    })? as usize;
    let ny = grid.nj.ok_or_else(|| DecodeError::InvalidData {
        msg: "lambert missing Ny".to_string(),
    })? as usize;
    let nv = grid.number_of_points;
    if nv != nx * ny {
        return Err(DecodeError::InvalidData {
            msg: format!("lambert point count mismatch ({nv} != {nx}x{ny})"),
        });
    }
    let latin1_deg = grid.latin1.unwrap_or(0.0);
    let latin2_deg = grid.latin2.unwrap_or(latin1_deg);
    if (latin1_deg + latin2_deg).abs() < PROJ_EPSILON {
        return Err(DecodeError::InvalidData {
            msg: "lambert standard parallels cannot be equal and opposite across the equator"
                .to_string(),
        });
    }

    let dx = grid.dx_metres.unwrap_or(0.0);
    let dy = grid.dy_metres.unwrap_or(0.0);
    let lat_first_rad = grid.lat_first.unwrap_or(0.0) * PROJ_DEG2RAD;
    let lon_first_rad = grid.lon_first.unwrap_or(0.0) * PROJ_DEG2RAD;
    let lov_rad = grid.lov.unwrap_or(0.0) * PROJ_DEG2RAD;
    let lad_rad = grid.lad.unwrap_or(latin1_deg) * PROJ_DEG2RAD;
    let latin1_rad = latin1_deg * PROJ_DEG2RAD;
    let latin2_rad = latin2_deg * PROJ_DEG2RAD;

    if grid.earth_is_oblate {
        let minor = grid.earth_minor_axis_metres.unwrap_or(6_356_752.314);
        let major = grid.earth_major_axis_metres.unwrap_or(6_378_137.0);
        let ratio = minor / major;
        let e = (1.0 - ratio * ratio).sqrt();

        let sin1 = latin1_rad.sin();
        let ms1 = compute_ellipsoid_m(e, sin1, latin1_rad.cos());
        let ts1 = compute_ellipsoid_t(e, latin1_rad, sin1);

        let sin2 = latin2_rad.sin();
        let ms2 = compute_ellipsoid_m(e, sin2, latin2_rad.cos());
        let ts2 = compute_ellipsoid_t(e, latin2_rad, sin2);

        let ts0 = compute_ellipsoid_t(e, lad_rad, lad_rad.sin());
        let ns = if (latin1_rad - latin2_rad).abs() > PROJ_EPSILON {
            (ms1 / ms2).ln() / (ts1 / ts2).ln()
        } else {
            sin1
        };
        let f = ms1 / (ns * ts1.powf(ns));
        let rh = major * f * ts0.powf(ns);

        let rh1_init = if (lat_first_rad.abs() - std::f64::consts::FRAC_PI_2).abs() > PROJ_EPSILON {
            let ts = compute_ellipsoid_t(e, lat_first_rad, lat_first_rad.sin());
            major * f * ts.powf(ns)
        } else {
            if lat_first_rad * ns <= 0.0 {
                return Err(DecodeError::InvalidData {
                    msg: "lambert first point cannot be projected at opposite pole".to_string(),
                });
            }
            0.0
        };
        let theta0 = ns * adjust_lon_radians(lon_first_rad - lov_rad);
        let false_easting = -(rh1_init * theta0.sin());
        let false_northing = -(rh - rh1_init * theta0.cos());

        return emit_scan_ordered_2d(nx, ny, grid, |i, j| {
            let x = (i as f64) * dx;
            let y = (j as f64) * dy;
            let px = x - false_easting;
            let py = rh - y + false_northing;
            let mut rh1 = (px * px + py * py).sqrt();
            let mut con = 1.0;
            if ns <= 0.0 {
                rh1 = -rh1;
                con = -con;
            }
            let theta = if rh1 != 0.0 {
                (con * px).atan2(con * py)
            } else {
                0.0
            };
            let lat_rad = if rh1 != 0.0 || ns > 0.0 {
                let ts = (rh1 / (major * f)).powf(1.0 / ns);
                compute_ellipsoid_phi(e, ts)?
            } else {
                -std::f64::consts::FRAC_PI_2
            };
            let lon_rad = adjust_lon_radians(theta / ns + lov_rad);
            Ok((
                lat_rad * PROJ_RAD2DEG,
                normalise_longitude(lon_rad * PROJ_RAD2DEG),
            ))
        });
    }

    let radius = grid.earth_radius_metres.unwrap_or(6_367_470.0);
    let n = if (latin1_rad - latin2_rad).abs() < 1.0e-9 {
        latin1_rad.sin()
    } else {
        (latin1_rad.cos() / latin2_rad.cos()).ln()
            / ((std::f64::consts::FRAC_PI_4 + latin2_rad / 2.0).tan()
                / (std::f64::consts::FRAC_PI_4 + latin1_rad / 2.0).tan())
            .ln()
    };
    let f = (latin1_rad.cos()
        * (std::f64::consts::FRAC_PI_4 + latin1_rad / 2.0)
            .tan()
            .powf(n))
        / n;
    let rho = radius
        * f
        * (std::f64::consts::FRAC_PI_4 + lat_first_rad / 2.0)
            .tan()
            .powf(-n);
    let rho0_bare = f * (std::f64::consts::FRAC_PI_4 + lad_rad / 2.0).tan().powf(-n);
    let rho0 = radius * rho0_bare;
    let lon_diff = adjust_lon_radians(lon_first_rad - lov_rad);
    let angle = n * lon_diff;
    let x0 = rho * angle.sin();
    let y0 = rho0 - rho * angle.cos();

    emit_scan_ordered_2d(nx, ny, grid, |i, j| {
        let x = x0 + (i as f64) * dx;
        let y = y0 + (j as f64) * dy;
        let mut px = x / radius;
        let mut py = rho0_bare - (y / radius);
        let mut rho_pt = px.hypot(py);
        let (lon_deg, lat_deg) = if rho_pt != 0.0 {
            if n < 0.0 {
                rho_pt = -rho_pt;
                px = -px;
                py = -py;
            }
            let lat_rad = 2.0 * (f / rho_pt).powf(1.0 / n).atan() - std::f64::consts::FRAC_PI_2;
            let lon_rad = px.atan2(py) / n;
            ((lon_rad + lov_rad) * PROJ_RAD2DEG, lat_rad * PROJ_RAD2DEG)
        } else {
            (
                0.0,
                (if n > 0.0 {
                    std::f64::consts::FRAC_PI_2
                } else {
                    -std::f64::consts::FRAC_PI_2
                }) * PROJ_RAD2DEG,
            )
        };
        Ok((lat_deg, normalise_longitude(lon_deg)))
    })
}

/// Port of `Mercator.cc:85-249`.
fn build_mercator(grid: &GridInfo) -> Result<GridCoordinates, DecodeError> {
    let nx = grid.ni.ok_or_else(|| DecodeError::InvalidData {
        msg: "mercator missing Ni".to_string(),
    })? as usize;
    let ny = grid.nj.ok_or_else(|| DecodeError::InvalidData {
        msg: "mercator missing Nj".to_string(),
    })? as usize;
    let nv = grid.number_of_points;
    if nv != nx * ny {
        return Err(DecodeError::InvalidData {
            msg: format!("mercator point count mismatch ({nv} != {nx}x{ny})"),
        });
    }

    let (minor, major) = if grid.earth_is_oblate {
        (
            grid.earth_minor_axis_metres.unwrap_or(6_356_752.314),
            grid.earth_major_axis_metres.unwrap_or(6_378_137.0),
        )
    } else {
        let r = grid.earth_radius_metres.unwrap_or(6_367_470.0);
        (r, r)
    };

    let di = grid.dx_metres.unwrap_or(0.0);
    let dj = grid.dy_metres.unwrap_or(0.0);
    let lat_first_rad = grid.lat_first.unwrap_or(0.0) * PROJ_DEG2RAD;
    let lon_first_rad = grid.lon_first.unwrap_or(0.0) * PROJ_DEG2RAD;
    let lad_rad = grid.lad.unwrap_or(0.0) * PROJ_DEG2RAD;
    let orient_rad = grid.orientation_of_grid.unwrap_or(0.0) * PROJ_DEG2RAD;

    if (lat_first_rad.abs() - std::f64::consts::FRAC_PI_2).abs() <= PROJ_EPSILON {
        return Err(DecodeError::InvalidData {
            msg: "mercator transformation cannot be computed at the poles".to_string(),
        });
    }

    let temp = minor / major;
    let es = 1.0 - temp * temp;
    let e = es.sqrt();
    let sin_lad = lad_rad.sin();
    let m1 = lad_rad.cos() / (1.0 - es * sin_lad * sin_lad).sqrt();

    let ts0 = compute_ellipsoid_t(e, lat_first_rad, lat_first_rad.sin());
    let false_easting = -(major * m1 * adjust_lon_radians(lon_first_rad - orient_rad));
    let false_northing = -(-major * m1 * ts0.ln());

    let mut lat_by_j = Vec::with_capacity(ny);
    for j in 0..ny {
        let y = (j as f64) * dj;
        let py = y - false_northing;
        let ts = (-py / (major * m1)).exp();
        lat_by_j.push(compute_ellipsoid_phi(e, ts)? * PROJ_RAD2DEG);
    }
    let mut lon_by_i = Vec::with_capacity(nx);
    for i in 0..nx {
        let x = (i as f64) * di;
        let px = x - false_easting;
        let lon_rad = adjust_lon_radians(orient_rad + px / (major * m1));
        lon_by_i.push(normalise_longitude(lon_rad * PROJ_RAD2DEG));
    }

    emit_scan_ordered_2d(nx, ny, grid, |i, j| Ok((lat_by_j[j], lon_by_i[i])))
}

fn injected_unstructured_coords(grid: &GridInfo) -> Result<Option<GridCoordinates>, DecodeError> {
    match (
        grid.injected_latitudes.as_deref(),
        grid.injected_longitudes.as_deref(),
    ) {
        (None, None) => Ok(None),
        (Some(_), None) | (None, Some(_)) => Err(DecodeError::InvalidData {
            msg: "both injected clat and clon coordinates must be provided together".to_string(),
        }),
        (Some(lats), Some(lons)) => {
            if lats.len() != lons.len() {
                return Err(DecodeError::InvalidData {
                    msg: format!(
                        "injected clat length {} does not match clon length {}",
                        lats.len(),
                        lons.len()
                    ),
                });
            }
            if lats.len() != grid.number_of_points {
                return Err(DecodeError::InvalidData {
                    msg: format!(
                        "injected clat/clon length {} does not match grid numberOfPoints {}",
                        lats.len(),
                        grid.number_of_points
                    ),
                });
            }
            Ok(Some(GridCoordinates::Reduced1D {
                latitudes: lats.to_vec(),
                longitudes: lons.to_vec(),
            }))
        }
    }
}

/// Generate coordinate arrays for `grid`.
pub fn build_grid_coordinates(grid: &GridInfo) -> Result<GridCoordinates, DecodeError> {
    if let Some(ref proj) = grid.projection {
        if !matches!(
            proj,
            ProjectionGrid::StretchedRotated(sr)
                if sr.kind == crate::projections::StretchedRotatedKind::RotatedGg && sr.pl.is_none()
        ) {
            return match proj {
                ProjectionGrid::Unstructured(_) => {
                    if let Some(coords) = injected_unstructured_coords(grid)? {
                        Ok(coords)
                    } else {
                        Ok(GridCoordinates::UnsupportedProjection {
                            grid_type: "unstructured_grid".to_string(),
                        })
                    }
                }
                ProjectionGrid::StretchedRotated(sr) => {
                    let (latitudes, longitudes) = projection_latlons(proj)?;
                    if sr.pl.is_some() {
                        Ok(GridCoordinates::Reduced1D {
                            latitudes,
                            longitudes,
                        })
                    } else {
                        Ok(GridCoordinates::Regular2D {
                            ny: sr.nj as usize,
                            nx: sr.ni.unwrap_or(0) as usize,
                            latitudes,
                            longitudes,
                        })
                    }
                }
                ProjectionGrid::Laea(g) => {
                    let (latitudes, longitudes) = projection_latlons(proj)?;
                    Ok(GridCoordinates::Regular2D {
                        ny: g.ny as usize,
                        nx: g.nx as usize,
                        latitudes,
                        longitudes,
                    })
                }
                ProjectionGrid::Albers(g) => {
                    let (latitudes, longitudes) = projection_latlons(proj)?;
                    Ok(GridCoordinates::Regular2D {
                        ny: g.ny as usize,
                        nx: g.nx as usize,
                        latitudes,
                        longitudes,
                    })
                }
                ProjectionGrid::SpaceView(g) => {
                    let (latitudes, longitudes) = projection_latlons(proj)?;
                    Ok(GridCoordinates::Regular2D {
                        ny: g.ny as usize,
                        nx: g.nx as usize,
                        latitudes,
                        longitudes,
                    })
                }
                ProjectionGrid::TransverseMercator(g) => {
                    let (latitudes, longitudes) = projection_latlons(proj)?;
                    Ok(GridCoordinates::Regular2D {
                        ny: g.nj as usize,
                        nx: g.ni as usize,
                        latitudes,
                        longitudes,
                    })
                }
            };
        }
    }

    match grid.grid_type.as_str() {
        "regular_ll" => {
            let (latitudes, longitudes) = build_regular_ll_1d(grid)?;
            Ok(GridCoordinates::Regular1D {
                latitudes,
                longitudes,
            })
        }
        "rotated_ll" => {
            let (lats_1d, lons_1d) = build_regular_ll_1d(grid)?;
            let ny = lats_1d.len();
            let nx = lons_1d.len();
            let nv = ny * nx;
            let angle = grid.angle_of_rotation.unwrap_or(0.0);
            let sp_lat = grid.lat_south_pole.unwrap_or(0.0);
            let sp_lon = grid.lon_south_pole.unwrap_or(0.0);
            let mut lats = Vec::with_capacity(nv);
            let mut lons = Vec::with_capacity(nv);
            if !grid.j_points_are_consecutive {
                for &rlat in &lats_1d {
                    for &rlon in &lons_1d {
                        let (ulat, ulon) = unrotate_point(rlat, rlon, angle, sp_lat, sp_lon);
                        lats.push(ulat);
                        lons.push(ulon);
                    }
                }
            } else {
                for e in 0..nv {
                    let rlat = lats_1d[e % ny];
                    let rlon = lons_1d[e / ny];
                    let (ulat, ulon) = unrotate_point(rlat, rlon, angle, sp_lat, sp_lon);
                    lats.push(ulat);
                    lons.push(ulon);
                }
            }
            Ok(GridCoordinates::Regular2D {
                ny,
                nx,
                latitudes: lats,
                longitudes: lons,
            })
        }
        "regular_gg" => {
            let (latitudes, longitudes) = build_regular_gg_1d(grid)?;
            Ok(GridCoordinates::Regular1D {
                latitudes,
                longitudes,
            })
        }
        "rotated_gg" => {
            let (lats_1d, lons_1d) = build_regular_gg_1d(grid)?;
            let ny = lats_1d.len();
            let nx = lons_1d.len();
            let nv = ny * nx;
            let mut lats = Vec::with_capacity(nv);
            let mut lons = Vec::with_capacity(nv);
            if !grid.j_points_are_consecutive {
                for &rlat in &lats_1d {
                    for &rlon in &lons_1d {
                        lats.push(rlat);
                        lons.push(rlon);
                    }
                }
            } else {
                for e in 0..nv {
                    lats.push(lats_1d[e % ny]);
                    lons.push(lons_1d[e / ny]);
                }
            }
            Ok(GridCoordinates::Regular2D {
                ny,
                nx,
                latitudes: lats,
                longitudes: lons,
            })
        }
        "reduced_gg" => {
            let (latitudes, longitudes) = build_reduced_gg_1d(grid)?;
            Ok(GridCoordinates::Reduced1D {
                latitudes,
                longitudes,
            })
        }
        "reduced_rotated_gg" => {
            let (mut latitudes, mut longitudes) = build_reduced_gg_1d(grid)?;
            let angle = grid.angle_of_rotation.unwrap_or(0.0);
            let sp_lat = grid.lat_south_pole.unwrap_or(0.0);
            let sp_lon = grid.lon_south_pole.unwrap_or(0.0);
            for (lat, lon) in latitudes.iter_mut().zip(longitudes.iter_mut()) {
                let (ulat, ulon) = unrotate_point(*lat, *lon, angle, sp_lat, sp_lon);
                *lat = ulat;
                *lon = ulon;
            }
            Ok(GridCoordinates::Reduced1D {
                latitudes,
                longitudes,
            })
        }
        "polar_stereographic" | "polar_stereographic_lam" => build_polar_stereographic(grid),
        "lambert" | "lambert_lam" | "oblique_lambert" => build_lambert(grid),
        "mercator" | "mercator_lam" => build_mercator(grid),
        "azimuth_range" => match grid.ext.as_deref() {
            Some(ExtendedGridInfo::AzimuthRange(r)) => {
                let r_earth = grid.earth_radius_metres.unwrap_or(6_367_470.0);
                let (latitudes, longitudes) = r.latlons(r_earth)?;
                Ok(GridCoordinates::Regular2D {
                    ny: r.nr as usize,
                    nx: r.nb as usize,
                    latitudes,
                    longitudes,
                })
            }
            _ => Ok(GridCoordinates::UnsupportedProjection {
                grid_type: "azimuth_range".to_string(),
            }),
        },
        "unstructured_grid" => {
            if let Some(coords) = injected_unstructured_coords(grid)? {
                Ok(coords)
            } else {
                Ok(GridCoordinates::UnsupportedProjection {
                    grid_type: "unstructured_grid".to_string(),
                })
            }
        }
        "triangular_grid" => {
            if let Some(coords) = injected_unstructured_coords(grid)? {
                Ok(coords)
            } else {
                match grid.ext.as_deref() {
                    Some(ExtendedGridInfo::Triangular(t)) => match t.latlons() {
                        Ok((latitudes, longitudes)) => Ok(GridCoordinates::Reduced1D {
                            latitudes,
                            longitudes,
                        }),
                        Err(_) => Ok(GridCoordinates::UnsupportedProjection {
                            grid_type: "triangular_grid".to_string(),
                        }),
                    },
                    _ => Ok(GridCoordinates::UnsupportedProjection {
                        grid_type: "triangular_grid".to_string(),
                    }),
                }
            }
        }
        "cross_section" => match grid.ext.as_deref() {
            Some(ExtendedGridInfo::CrossSection(cs)) if cs.nh > 0 && cs.nv > 0 => {
                let (latitudes, longitudes) = cs.latlons()?;
                Ok(GridCoordinates::Regular2D {
                    ny: cs.nv as usize,
                    nx: cs.nh as usize,
                    latitudes,
                    longitudes,
                })
            }
            _ => Ok(GridCoordinates::UnsupportedProjection {
                grid_type: "cross_section".to_string(),
            }),
        },
        "Hovmoller" => match grid.ext.as_deref() {
            Some(ExtendedGridInfo::Hovmoller(h)) if h.nh > 0 && h.nt > 0 => {
                let (latitudes, longitudes) = h.latlons()?;
                Ok(GridCoordinates::Regular2D {
                    ny: h.nt as usize,
                    nx: h.nh as usize,
                    latitudes,
                    longitudes,
                })
            }
            _ => Ok(GridCoordinates::UnsupportedProjection {
                grid_type: "Hovmoller".to_string(),
            }),
        },
        "varres_ll" => match grid.ext.as_deref() {
            Some(ExtendedGridInfo::VarResLatLon(v)) => Ok(GridCoordinates::Regular1D {
                latitudes: v.latitudes.clone(),
                longitudes: v.longitudes.clone(),
            }),
            _ => Ok(GridCoordinates::UnsupportedProjection {
                grid_type: "varres_ll".to_string(),
            }),
        },
        "varres_rotated_ll" => match grid.ext.as_deref() {
            Some(ExtendedGridInfo::VarResLatLon(v)) => {
                let (latitudes, longitudes) = v.rotated_2d_latlons()?;
                Ok(GridCoordinates::Regular2D {
                    ny: v.nj as usize,
                    nx: v.ni as usize,
                    latitudes,
                    longitudes,
                })
            }
            _ => Ok(GridCoordinates::UnsupportedProjection {
                grid_type: "varres_rotated_ll".to_string(),
            }),
        },
        "irregular_latlon" => match grid.ext.as_deref() {
            Some(ExtendedGridInfo::IrregularLatLon(ir)) => Ok(GridCoordinates::Reduced1D {
                latitudes: ir.latitudes.clone(),
                longitudes: ir.longitudes.clone(),
            }),
            _ => Ok(GridCoordinates::UnsupportedProjection {
                grid_type: "irregular_latlon".to_string(),
            }),
        },
        "equatorial_azimuthal_equidistant" => match grid.ext.as_deref() {
            Some(ExtendedGridInfo::EquatorialAzimuthalEquidistant(eq)) => {
                let (latitudes, longitudes) = eq.latlons()?;
                Ok(GridCoordinates::Regular2D {
                    ny: eq.ny as usize,
                    nx: eq.nx as usize,
                    latitudes,
                    longitudes,
                })
            }
            _ => Ok(GridCoordinates::UnsupportedProjection {
                grid_type: "equatorial_azimuthal_equidistant".to_string(),
            }),
        },
        "miller" => {
            if grid.ni.is_some() && grid.nj.is_some() {
                let (latitudes, longitudes) = build_miller_1d(grid)?;
                Ok(GridCoordinates::Regular1D {
                    latitudes,
                    longitudes,
                })
            } else {
                Ok(GridCoordinates::UnsupportedProjection {
                    grid_type: "miller".to_string(),
                })
            }
        }
        "reduced_ll" | "quasi_regular_ll" => {
            if grid.grid_type == "quasi_regular_ll" && grid.pl.is_none() {
                if grid.ni.is_some() && grid.nj.is_some() {
                    let (latitudes, longitudes) = build_regular_ll_1d(grid)?;
                    return Ok(GridCoordinates::Regular1D {
                        latitudes,
                        longitudes,
                    });
                }
                return Ok(GridCoordinates::UnsupportedProjection {
                    grid_type: "quasi_regular_ll".to_string(),
                });
            }
            let nj = grid.nj.ok_or_else(|| DecodeError::InvalidData {
                msg: "reduced_ll missing Nj".to_string(),
            })? as usize;
            let pl = grid.pl.as_ref().ok_or_else(|| DecodeError::InvalidData {
                msg: "reduced_ll missing pl array".to_string(),
            })?;
            let lat1 = grid.lat_first.unwrap_or(0.0);
            let lat2 = grid.lat_last.unwrap_or(0.0);
            let lon1 = grid.lon_first.unwrap_or(0.0);
            let lon2 = grid.lon_last.unwrap_or(0.0);
            let mut jdirinc = grid.dj.unwrap_or_else(|| {
                if nj > 1 {
                    (lat1 - lat2).abs() / ((nj - 1) as f64)
                } else {
                    0.0
                }
            });
            if lat1 > lat2 {
                jdirinc = -jdirinc;
            }
            let plmax = pl.iter().copied().max().unwrap_or(1).max(1) as f64;
            let dimin = 360.0 / plmax;
            let (dlon, is_local) = if 360.0 - (lon2 - lon1).abs() < 2.0 * dimin {
                (360.0, 0usize)
            } else if lon2 < lon1 {
                (lon2 + 360.0 - lon1, 1usize)
            } else {
                (lon2 - lon1, 1usize)
            };
            let nv = grid.number_of_points;
            let mut lats = Vec::with_capacity(nv);
            let mut lons = Vec::with_capacity(nv);
            let mut laf = lat1;
            for &pl_j in pl.iter() {
                let nlons = pl_j as usize;
                let nlons2 = nlons.saturating_sub(is_local).max(1) as f64;
                let idirinc = dlon / nlons2;
                let mut tlof = lon1;
                for _ in 0..nlons {
                    lats.push(laf);
                    lons.push(tlof);
                    tlof += idirinc;
                }
                laf += jdirinc;
            }
            Ok(GridCoordinates::Reduced1D {
                latitudes: lats,
                longitudes: lons,
            })
        }
        "sh" | "rotated_sh" | "stretched_sh" | "stretched_rotated_sh" => {
            Ok(GridCoordinates::Spectral {
                j: grid.j_param.unwrap_or(0),
                k: grid.k_param.unwrap_or(0),
                m: grid.m_param.unwrap_or(0),
            })
        }
        "healpix" => {
            let nside = grid.n.ok_or_else(|| DecodeError::InvalidData {
                msg: "healpix missing Nside".to_string(),
            })?;
            let nested = match grid.ordering_convention.as_deref() {
                Some("nested") | Some("1") => true,
                Some("ring") | Some("0") | None => false,
                Some(other) => {
                    return Err(DecodeError::InvalidData {
                        msg: format!("unsupported HEALPix orderingConvention '{other}'"),
                    });
                }
            };
            let lon_first = grid.lon_first.unwrap_or(45.0);
            let (latitudes, longitudes) =
                crate::healpix::healpix_latlons(nside, nested, lon_first)?;
            Ok(GridCoordinates::Reduced1D {
                latitudes,
                longitudes,
            })
        }
        other => Ok(GridCoordinates::UnsupportedProjection {
            grid_type: other.to_string(),
        }),
    }
}

/// Return `true` iff `pl` defines a symmetric ECMWF octahedral reduced Gaussian grid for `N = n`.
pub fn is_octahedral_pl(n: u32, pl: &[u32]) -> bool {
    let Some(expected_len) = (n as usize).checked_mul(2) else {
        return false;
    };
    if n == 0 || pl.len() != expected_len {
        return false;
    }
    for j in 0..n as usize {
        let Some(expected) = (j as u32).checked_mul(4).and_then(|v| v.checked_add(20)) else {
            return false;
        };
        if pl[j] != expected || pl[pl.len() - 1 - j] != pl[j] {
            return false;
        }
    }
    true
}

/// Classify a [`GridInfo`] into `(grid_family, grid_name, gaussian_kind)`.
pub fn grid_family_and_name(
    grid: &GridInfo,
) -> (&'static str, Option<String>, Option<&'static str>) {
    match grid.grid_type.as_str() {
        "regular_ll" => ("regular_ll", None, None),
        "reduced_ll" => ("reduced_ll", None, None),
        "regular_gg" => ("regular_gg", grid.n.map(|n| format!("F{n}")), Some("full")),
        "reduced_gg" => {
            let oct = match (grid.n, grid.pl.as_deref()) {
                (Some(n), Some(pl)) => is_octahedral_pl(n, pl),
                _ => false,
            };
            (
                "reduced_gg",
                grid.n.map(|n| {
                    if oct {
                        format!("O{n}")
                    } else {
                        format!("N{n}")
                    }
                }),
                Some(if oct { "octahedral" } else { "reduced" }),
            )
        }
        "healpix" => ("healpix", grid.n.map(|n| format!("H{n}")), None),
        "sh" | "rotated_sh" | "stretched_sh" | "stretched_rotated_sh" => (
            "spherical_harmonics",
            grid.j_param.map(|j| format!("T{j}")),
            None,
        ),
        "unstructured_grid" => ("unstructured", None, None),
        "azimuth_range" => ("azimuth_range", None, None),
        "triangular_grid" => ("triangular", grid.n.map(|n| format!("T_ico_{n}")), None),
        "cross_section" => ("cross_section", None, None),
        "Hovmoller" => ("hovmoller", None, None),
        "time_section" => ("time_section", None, None),
        "irregular_latlon" => ("irregular_latlon", None, None),
        "mercator_bf" | "polar_stereographic_bf" | "lambert_bf" => ("bifourier", None, None),
        "ecmwf_ocean" => ("ocean", None, None),
        "lambert"
        | "lambert_lam"
        | "oblique_lambert"
        | "polar_stereographic"
        | "polar_stereographic_lam"
        | "mercator"
        | "mercator_lam"
        | "rotated_ll"
        | "varres_ll"
        | "varres_rotated_ll"
        | "quasi_regular_ll"
        | "equatorial_azimuthal_equidistant"
        | "UTM"
        | "simple_polyconic"
        | "miller"
        | "rotated_gg"
        | "reduced_rotated_gg"
        | "lambert_azimuthal_equal_area"
        | "space_view"
        | "transverse_mercator"
        | "albers"
        | "stretched_ll"
        | "stretched_rotated_ll"
        | "stretched_gg"
        | "reduced_stretched_gg"
        | "stretched_rotated_gg"
        | "reduced_stretched_rotated_gg" => ("projection", None, None),
        _ => ("unknown", None, None),
    }
}

/// Map a `typeOfLevel` string to `(coordinate_system, units)`.
pub fn vertical_coordinate_system_and_units(type_of_level: &str) -> (&'static str, &'static str) {
    match type_of_level {
        "hybrid" | "hybridLayer" => ("hybrid_sigma_pressure", "1"),
        "hybridHeight" => ("hybrid_height", "1"),
        "generalVertical" | "generalVerticalLayer" => ("generalized_vertical_height", "1"),
        "isobaricInhPa" => ("isobaric", "hPa"),
        "isobaricInPa" | "isobaricLayer" => ("isobaric", "Pa"),
        "heightAboveGround" | "heightAboveGroundLayer" => ("height", "m"),
        "heightAboveSea" | "heightAboveSeaLayer" => ("altitude", "m"),
        "surface" => ("surface", "1"),
        "meanSea" => ("mean_sea", "1"),
        "cloudBase" => ("cloud_base", "1"),
        "cloudTop" => ("cloud_top", "1"),
        "maxWind" => ("max_wind", "1"),
        "depthBelowLand" | "depthBelowLandLayer" | "depthBelowSea" | "depthBelowSeaLayer" => {
            ("depth", "m")
        }
        "oceanModel" | "oceanModelLayer" => ("ocean_model", "1"),
        "theta" | "thetaLayer" => ("isentropic", "K"),
        "potentialVorticity" => ("potential_vorticity", "1e-6 K m2 kg-1 s-1"),
        "sigma" | "sigmaLayer" => ("sigma", "1"),
        _ => ("other", "1"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_latitudes_n2_symmetry_and_values() {
        // N=2 -> 4 Gaussian latitudes: ±52.4357... and ±18.1886...
        let lats = gaussian_latitudes(2).unwrap();
        assert_eq!(lats.len(), 4);
        assert!((lats[0] - (-lats[3])).abs() < 1e-13);
        assert!((lats[1] - (-lats[2])).abs() < 1e-13);
        // Cos(lat) = roots of P_4(mu) = (35*mu^4 - 30*mu^2 + 3)/8 -> mu^2 = (15 ± sqrt(120))/35
        let mu0 = ((15.0 + 120.0_f64.sqrt()) / 35.0).sqrt();
        let expected_lat0 = mu0.asin() * 180.0 / PI;
        assert!((lats[0] - expected_lat0).abs() < 1e-12);
    }

    fn make_octahedral_pl(n: u32) -> Vec<u32> {
        let mut pl = Vec::with_capacity((2 * n) as usize);
        for j in 0..n {
            pl.push(20 + 4 * j);
        }
        for j in (0..n).rev() {
            pl.push(20 + 4 * j);
        }
        pl
    }

    #[test]
    fn octahedral_pl_detection() {
        let o320 = make_octahedral_pl(320);
        assert!(is_octahedral_pl(320, &o320));
        let o1280 = make_octahedral_pl(1280);
        assert!(is_octahedral_pl(1280, &o1280));

        // Classic N320 (does not start at 20 with +4 per row)
        let mut classic_n320 = vec![18u32; 640];
        classic_n320[319] = 1280;
        classic_n320[320] = 1280;
        assert!(!is_octahedral_pl(320, &classic_n320));

        // Asymmetric / wrong length / zero N
        let mut broken = o320.clone();
        broken[639] += 4;
        assert!(!is_octahedral_pl(320, &broken));
        assert!(!is_octahedral_pl(320, &o320[..639]));
        assert!(!is_octahedral_pl(0, &[]));
    }

    #[test]
    fn grid_family_and_name_all_families() {
        let g = GridInfo {
            grid_type: "regular_ll".to_string(),
            ..Default::default()
        };
        assert_eq!(grid_family_and_name(&g), ("regular_ll", None, None));

        let g = GridInfo {
            grid_type: "reduced_ll".to_string(),
            ..Default::default()
        };
        assert_eq!(grid_family_and_name(&g), ("reduced_ll", None, None));

        let g = GridInfo {
            grid_type: "regular_gg".to_string(),
            n: Some(320),
            ..Default::default()
        };
        assert_eq!(
            grid_family_and_name(&g),
            ("regular_gg", Some("F320".to_string()), Some("full"))
        );

        let g = GridInfo {
            grid_type: "reduced_gg".to_string(),
            n: Some(320),
            pl: Some(Arc::from(make_octahedral_pl(320))),
            ..Default::default()
        };
        assert_eq!(
            grid_family_and_name(&g),
            ("reduced_gg", Some("O320".to_string()), Some("octahedral"))
        );

        let g = GridInfo {
            grid_type: "reduced_gg".to_string(),
            n: Some(320),
            pl: Some(Arc::from(vec![18u32; 640])),
            ..Default::default()
        };
        assert_eq!(
            grid_family_and_name(&g),
            ("reduced_gg", Some("N320".to_string()), Some("reduced"))
        );

        let g = GridInfo {
            grid_type: "healpix".to_string(),
            n: Some(128),
            ..Default::default()
        };
        assert_eq!(
            grid_family_and_name(&g),
            ("healpix", Some("H128".to_string()), None)
        );

        for sh_type in ["sh", "rotated_sh", "stretched_sh", "stretched_rotated_sh"] {
            let g = GridInfo {
                grid_type: sh_type.to_string(),
                j_param: Some(1279),
                ..Default::default()
            };
            assert_eq!(
                grid_family_and_name(&g),
                ("spherical_harmonics", Some("T1279".to_string()), None)
            );
        }

        let g = GridInfo {
            grid_type: "unstructured_grid".to_string(),
            ..Default::default()
        };
        assert_eq!(grid_family_and_name(&g), ("unstructured", None, None));

        for proj_type in [
            "lambert",
            "polar_stereographic",
            "mercator",
            "rotated_ll",
            "rotated_gg",
            "reduced_rotated_gg",
            "lambert_azimuthal_equal_area",
            "space_view",
            "transverse_mercator",
            "albers",
            "stretched_ll",
            "stretched_rotated_ll",
            "stretched_gg",
            "reduced_stretched_gg",
            "stretched_rotated_gg",
            "reduced_stretched_rotated_gg",
        ] {
            let g = GridInfo {
                grid_type: proj_type.to_string(),
                ..Default::default()
            };
            assert_eq!(grid_family_and_name(&g), ("projection", None, None));
        }

        let g = GridInfo {
            grid_type: "custom_other".to_string(),
            ..Default::default()
        };
        assert_eq!(grid_family_and_name(&g), ("unknown", None, None));
    }

    #[test]
    fn vertical_coordinate_system_and_units_mapping() {
        assert_eq!(
            vertical_coordinate_system_and_units("hybrid"),
            ("hybrid_sigma_pressure", "1")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("hybridHeight"),
            ("hybrid_height", "1")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("generalVertical"),
            ("generalized_vertical_height", "1")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("generalVerticalLayer"),
            ("generalized_vertical_height", "1")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("isobaricInhPa"),
            ("isobaric", "hPa")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("isobaricInPa"),
            ("isobaric", "Pa")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("heightAboveGround"),
            ("height", "m")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("heightAboveSea"),
            ("altitude", "m")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("heightAboveSeaLayer"),
            ("altitude", "m")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("surface"),
            ("surface", "1")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("meanSea"),
            ("mean_sea", "1")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("cloudBase"),
            ("cloud_base", "1")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("cloudTop"),
            ("cloud_top", "1")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("maxWind"),
            ("max_wind", "1")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("depthBelowLand"),
            ("depth", "m")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("depthBelowLandLayer"),
            ("depth", "m")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("depthBelowSea"),
            ("depth", "m")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("depthBelowSeaLayer"),
            ("depth", "m")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("oceanModel"),
            ("ocean_model", "1")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("oceanModelLayer"),
            ("ocean_model", "1")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("theta"),
            ("isentropic", "K")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("potentialVorticity"),
            ("potential_vorticity", "1e-6 K m2 kg-1 s-1")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("sigma"),
            ("sigma", "1")
        );
        assert_eq!(
            vertical_coordinate_system_and_units("unknownLevel"),
            ("other", "1")
        );
    }

    #[test]
    fn parse_grib2_and_grib1_projection_centre_flag_raw_byte() {
        // GRIB2 GDT 20 (Polar Stereographic): sec3[63] = 0 (North) and 128 (South)
        let mut sec3_ps = vec![0u8; 65];
        sec3_ps[4] = 3;
        sec3_ps[6..10].copy_from_slice(&12u32.to_be_bytes());
        sec3_ps[12..14].copy_from_slice(&20u16.to_be_bytes());
        sec3_ps[30..34].copy_from_slice(&4u32.to_be_bytes());
        sec3_ps[34..38].copy_from_slice(&3u32.to_be_bytes());
        sec3_ps[51..55].copy_from_slice(&260_000_000i32.to_be_bytes());
        sec3_ps[55..59].copy_from_slice(&50_000_000u32.to_be_bytes());
        sec3_ps[59..63].copy_from_slice(&50_000_000u32.to_be_bytes());
        sec3_ps[63] = 0;
        let g_np = parse_grib2_grid(&sec3_ps, 0);
        assert_eq!(g_np.grid_type, "polar_stereographic");
        assert_eq!(g_np.projection_centre_flag, Some(0));
        assert!(!g_np.south_pole_on_plane);
        assert_eq!(g_np.lov, Some(260.0));

        sec3_ps[63] = 128;
        let g_sp = parse_grib2_grid(&sec3_ps, 0);
        assert_eq!(g_sp.projection_centre_flag, Some(128));
        assert!(g_sp.south_pole_on_plane);

        // GRIB2 GDT 30 (Lambert): sec3[63] = 128
        let mut sec3_lam = vec![0u8; 81];
        sec3_lam[4] = 3;
        sec3_lam[6..10].copy_from_slice(&12u32.to_be_bytes());
        sec3_lam[12..14].copy_from_slice(&30u16.to_be_bytes());
        sec3_lam[30..34].copy_from_slice(&4u32.to_be_bytes());
        sec3_lam[34..38].copy_from_slice(&3u32.to_be_bytes());
        sec3_lam[63] = 128;
        let g_lam = parse_grib2_grid(&sec3_lam, 0);
        assert_eq!(g_lam.grid_type, "lambert");
        assert_eq!(g_lam.projection_centre_flag, Some(128));
        assert!(g_lam.south_pole_on_plane);

        // GRIB1 DRT 5 (Polar Stereographic): sec2[26] = 128
        let mut sec2_ps = vec![0u8; 32];
        sec2_ps[5] = 5;
        sec2_ps[6..8].copy_from_slice(&4u16.to_be_bytes());
        sec2_ps[8..10].copy_from_slice(&3u16.to_be_bytes());
        sec2_ps[26] = 128;
        let g1_ps = parse_grib1_grid_with_centre(&sec2_ps, None);
        assert_eq!(g1_ps.grid_type, "polar_stereographic");
        assert_eq!(g1_ps.projection_centre_flag, Some(128));
        assert!(g1_ps.south_pole_on_plane);

        // GRIB1 DRT 3 (Lambert): sec2[26] = 0
        let mut sec2_lam = vec![0u8; 42];
        sec2_lam[5] = 3;
        sec2_lam[6..8].copy_from_slice(&4u16.to_be_bytes());
        sec2_lam[8..10].copy_from_slice(&3u16.to_be_bytes());
        sec2_lam[26] = 0;
        let g1_lam = parse_grib1_grid_with_centre(&sec2_lam, None);
        assert_eq!(g1_lam.grid_type, "lambert");
        assert_eq!(g1_lam.projection_centre_flag, Some(0));
        assert!(!g1_lam.south_pole_on_plane);
    }

    #[test]
    fn projected_grids_respect_all_scan_flag_combinations() {
        let base_lam = GridInfo {
            grid_type: "lambert".to_string(),
            number_of_points: 6,
            ni: Some(3),
            nj: Some(2),
            lat_first: Some(40.0),
            lon_first: Some(260.0),
            lad: Some(40.0),
            lov: Some(260.0),
            latin1: Some(30.0),
            latin2: Some(50.0),
            dx_metres: Some(100_000.0),
            dy_metres: Some(100_000.0),
            j_scans_positively: true,
            ..GridInfo::default()
        };
        let base_lam_oblate = GridInfo {
            earth_is_oblate: true,
            earth_major_axis_metres: Some(6_378_137.0),
            earth_minor_axis_metres: Some(6_356_752.314),
            ..base_lam.clone()
        };
        let base_ps = GridInfo {
            grid_type: "polar_stereographic".to_string(),
            number_of_points: 6,
            ni: Some(3),
            nj: Some(2),
            lat_first: Some(55.0),
            lon_first: Some(350.0),
            lad: Some(60.0),
            lov: Some(-45.0),
            dx_metres: Some(50_000.0),
            dy_metres: Some(50_000.0),
            j_scans_positively: true,
            ..GridInfo::default()
        };
        let base_merc = GridInfo {
            grid_type: "mercator".to_string(),
            number_of_points: 6,
            ni: Some(3),
            nj: Some(2),
            lat_first: Some(10.0),
            lon_first: Some(100.0),
            lad: Some(20.0),
            orientation_of_grid: Some(0.0),
            dx_metres: Some(50_000.0),
            dy_metres: Some(50_000.0),
            j_scans_positively: true,
            ..GridInfo::default()
        };

        for base in [base_lam, base_lam_oblate, base_ps, base_merc] {
            let (canon_lats, canon_lons) = match build_grid_coordinates(&base).unwrap() {
                GridCoordinates::Regular2D {
                    latitudes,
                    longitudes,
                    ..
                } => (latitudes, longitudes),
                other => panic!("expected Regular2D, got {other:?}"),
            };
            let nx = 3usize;
            let ny = 2usize;
            for i_neg in [false, true] {
                for j_pos in [false, true] {
                    for j_consec in [false, true] {
                        let mut g = base.clone();
                        g.i_scans_negatively = i_neg;
                        g.j_scans_positively = j_pos;
                        g.j_points_are_consecutive = j_consec;
                        let (lats, lons) = match build_grid_coordinates(&g).unwrap() {
                            GridCoordinates::Regular2D {
                                latitudes,
                                longitudes,
                                ..
                            } => (latitudes, longitudes),
                            other => panic!("expected Regular2D, got {other:?}"),
                        };
                        let mut k = 0usize;
                        if j_consec {
                            for i_s in 0..nx {
                                let i = if i_neg { nx - 1 - i_s } else { i_s };
                                for j_s in 0..ny {
                                    let j = if j_pos { j_s } else { ny - 1 - j_s };
                                    assert_eq!(lats[k], canon_lats[j * nx + i]);
                                    assert_eq!(lons[k], canon_lons[j * nx + i]);
                                    k += 1;
                                }
                            }
                        } else {
                            for j_s in 0..ny {
                                let j = if j_pos { j_s } else { ny - 1 - j_s };
                                for i_s in 0..nx {
                                    let i = if i_neg { nx - 1 - i_s } else { i_s };
                                    assert_eq!(lats[k], canon_lats[j * nx + i]);
                                    assert_eq!(lons[k], canon_lons[j * nx + i]);
                                    k += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn grib1_drt_20_24_30_34_oblate_pv_and_miller_regressions() {
        // 1. compute_increment never adds 360.0 to latitudes
        assert!((compute_increment(false, None, false, 10.0, 30.0, 3, false) - 10.0).abs() < 1e-12);
        assert!((compute_increment(false, None, false, 10.0, 10.0, 2, false) - 0.0).abs() < 1e-12);

        // 2. Oblate Earth flag (0x40) on GRIB1 regular_ll
        let mut s2_ob = vec![0u8; 32];
        s2_ob[2] = 32;
        s2_ob[4] = 255;
        s2_ob[5] = 0;
        s2_ob[6..8].copy_from_slice(&3u16.to_be_bytes());
        s2_ob[8..10].copy_from_slice(&3u16.to_be_bytes());
        s2_ob[16] = 0xc0; // ij_given (0x80) | oblate (0x40)
        let g_ob = parse_grib1_grid(&s2_ob);
        assert!(g_ob.earth_is_oblate);
        assert_eq!(g_ob.earth_major_axis_metres, Some(6_378_160.0));
        assert_eq!(g_ob.earth_minor_axis_metres, Some(6_356_775.0));

        // 3. DRT 20, 24, 30, 34 with nj=4 and pv_loc=255 must not misparse pole bytes as pl
        for (drt, expected_type, sec_len) in [
            (20u8, "stretched_ll", 42usize),
            (24u8, "stretched_gg", 42usize),
            (30u8, "stretched_rotated_ll", 52usize),
            (34u8, "stretched_rotated_gg", 52usize),
        ] {
            let mut s2 = vec![0u8; sec_len];
            s2[2] = sec_len as u8;
            s2[4] = 255;
            s2[5] = drt;
            s2[6..8].copy_from_slice(&4u16.to_be_bytes());
            s2[8..10].copy_from_slice(&4u16.to_be_bytes());
            // lat1=30.0, lon1=0.0, lat2=0.0, lon2=30.0
            s2[10..13].copy_from_slice(&[0x00, 0x75, 0x30]);
            s2[20..23].copy_from_slice(&[0x00, 0x75, 0x30]);
            if matches!(drt, 24 | 34) {
                s2[10..13].copy_from_slice(&[0x00, 0xe8, 0x34]); // ~59.444
                s2[17..20].copy_from_slice(&[0x80, 0xe8, 0x34]); // ~-59.444
                s2[25..27].copy_from_slice(&2u16.to_be_bytes()); // N=2
            }
            if matches!(drt, 30 | 34) {
                // South pole (-35.0, 15.0)
                s2[32..35].copy_from_slice(&[0x80, 0x88, 0xb8]);
                s2[35..38].copy_from_slice(&[0x00, 0x3a, 0x98]);
                // Stretching pole (45.0, 10.0), IBM 2.0 (0x41200000)
                s2[42..45].copy_from_slice(&[0x00, 0xaf, 0xc8]);
                s2[45..48].copy_from_slice(&[0x00, 0x27, 0x10]);
                s2[48..52].copy_from_slice(&0x4120_0000u32.to_be_bytes());
            } else {
                // Stretching pole (45.0, 10.0), IBM 2.0
                s2[32..35].copy_from_slice(&[0x00, 0xaf, 0xc8]);
                s2[35..38].copy_from_slice(&[0x00, 0x27, 0x10]);
                s2[38..42].copy_from_slice(&0x4120_0000u32.to_be_bytes());
            }
            let g = parse_grib1_grid(&s2);
            assert_eq!(g.grid_type, expected_type);
            assert_eq!(g.number_of_points, 16);
            assert!(g.pl.is_none());
            if matches!(drt, 30 | 34) {
                assert_eq!(g.lat_south_pole, Some(-35.0));
                assert_eq!(g.lon_south_pole, Some(15.0));
            }
            // read_grib1_pv with pv_loc=255 and nv=1 reads after base GDS length
            let mut s2_pv = s2.clone();
            s2_pv[2] = (sec_len + 4) as u8;
            s2_pv[3] = 1;
            s2_pv.extend_from_slice(&0x4110_0000u32.to_be_bytes()); // IBM 1.0
            let pv = read_grib1_pv(&s2_pv);
            assert_eq!(pv.len(), 1);
            assert!((pv[0] - 1.0).abs() < 1e-12);
        }

        // 4. GRIB1 Miller Cylindrical latitude spacing (0..60 deg, nj=3 -> midpoint ~33.0475 deg)
        let mut s2_mil = vec![0u8; 32];
        s2_mil[2] = 32;
        s2_mil[4] = 255;
        s2_mil[5] = 9;
        s2_mil[6..8].copy_from_slice(&3u16.to_be_bytes());
        s2_mil[8..10].copy_from_slice(&3u16.to_be_bytes());
        s2_mil[17..20].copy_from_slice(&[0x00, 0xea, 0x60]); // 60.0 deg
        s2_mil[20..23].copy_from_slice(&[0x00, 0xea, 0x60]); // 60.0 deg
        let g_mil = parse_grib1_grid(&s2_mil);
        if let GridCoordinates::Regular1D { latitudes, .. } =
            build_grid_coordinates(&g_mil).unwrap()
        {
            assert_eq!(latitudes.len(), 3);
            let y60 = 1.25 * (0.8 * 60.0_f64.to_radians()).tan().asinh();
            let expected_mid = (1.25 * (0.8 * (0.5 * y60)).sinh().atan()).to_degrees();
            assert!((latitudes[1] - expected_mid).abs() < 1e-12);
            assert!((latitudes[1] - 33.0475).abs() < 1e-3);
        } else {
            panic!("expected Regular1D for miller");
        }
    }

    #[test]
    fn grib2_earth_shape_negative_scale_factors_and_polar_stereographic_parity() {
        use crate::projections::parse_earth_shape_slice;

        let make_polar_sec3 =
            |shape: u8, sf_r: u8, sv_r: u32, sf_maj: u8, sv_maj: u32, sf_min: u8, sv_min: u32| {
                let mut s3 = vec![0u8; 65];
                s3[0..4].copy_from_slice(&65u32.to_be_bytes());
                s3[4] = 3;
                s3[6..10].copy_from_slice(&4u32.to_be_bytes());
                s3[12..14].copy_from_slice(&20u16.to_be_bytes()); // GDT 3.20 polar_stereographic
                s3[14] = shape;
                s3[15] = sf_r;
                s3[16..20].copy_from_slice(&sv_r.to_be_bytes());
                s3[20] = sf_maj;
                s3[21..25].copy_from_slice(&sv_maj.to_be_bytes());
                s3[25] = sf_min;
                s3[26..30].copy_from_slice(&sv_min.to_be_bytes());
                s3[30..34].copy_from_slice(&2u32.to_be_bytes()); // Nx=2
                s3[34..38].copy_from_slice(&2u32.to_be_bytes()); // Ny=2
                s3[38..42].copy_from_slice(&60_000_000i32.to_be_bytes()); // lat_first=60
                s3[42..46].copy_from_slice(&0u32.to_be_bytes()); // lon_first=0
                s3[46] = 0x30;
                s3[47..51].copy_from_slice(&60_000_000i32.to_be_bytes()); // LaD=60
                s3[51..55].copy_from_slice(&0u32.to_be_bytes()); // LoV=0
                s3[55..59].copy_from_slice(&10_000_000u32.to_be_bytes()); // Dx=10km
                s3[59..63].copy_from_slice(&10_000_000u32.to_be_bytes()); // Dy=10km
                s3
            };

        // Code 1: negative scaleFactor -3 (0x83), sv=6371 -> 6_371_000.0 m
        let s3_neg1 = make_polar_sec3(1, 0x83, 6371, 0xff, u32::MAX, 0xff, u32::MAX);
        let s3_pos1 = make_polar_sec3(1, 0, 6_371_000, 0xff, u32::MAX, 0xff, u32::MAX);
        let g_neg1 = parse_grib2_grid(&s3_neg1, 0);
        let g_pos1 = parse_grib2_grid(&s3_pos1, 0);
        let e_neg1 = parse_earth_shape_slice(&s3_neg1[14..30]).unwrap();
        let _ = e_neg1.radii();
        match e_neg1 {
            EarthShape::Sphere { radius_m, .. } => {
                assert!((g_neg1.earth_radius_metres.unwrap() - radius_m).abs() < 1e-12);
                assert!((radius_m - 6_371_000.0).abs() < 1e-12);
            }
            _ => panic!("expected Sphere for code 1"),
        }
        let (
            GridCoordinates::Regular2D {
                latitudes: lats_neg,
                longitudes: lons_neg,
                ..
            },
            GridCoordinates::Regular2D {
                latitudes: lats_pos,
                longitudes: lons_pos,
                ..
            },
        ) = (
            build_grid_coordinates(&g_neg1).unwrap(),
            build_grid_coordinates(&g_pos1).unwrap(),
        )
        else {
            panic!("expected Regular2D for polar_stereographic");
        };
        for (a, b) in lats_neg.iter().zip(&lats_pos) {
            assert!((a - b).abs() < 1e-12);
        }
        for (a, b) in lons_neg.iter().zip(&lons_pos) {
            assert!((a - b).abs() < 1e-12);
        }

        // Code 3 (km): sf=-1 (0x81), sv=637 -> 6370 km = 6_370_000 m; sf=-3 (0x83), sv=6 -> 6000 km = 6_000_000 m
        let s3_3 = make_polar_sec3(3, 0xff, u32::MAX, 0x81, 637, 0x83, 6);
        let g_3 = parse_grib2_grid(&s3_3, 0);
        let e_3 = parse_earth_shape_slice(&s3_3[14..30]).unwrap();
        let (maj3, min3, ob3) = e_3.radii();
        assert!(ob3 && g_3.earth_is_oblate);
        assert!((g_3.earth_major_axis_metres.unwrap() - maj3).abs() < 1e-12);
        assert!((g_3.earth_minor_axis_metres.unwrap() - min3).abs() < 1e-12);
        assert!((maj3 - 6_370_000.0).abs() < 1e-12);
        assert!((min3 - 6_000_000.0).abs() < 1e-12);

        // Code 7 (m): sf=-3 (0x83), sv=6378 -> 6_378_000 m; sf=-1 (0x81), sv=635675 -> 6_356_750 m
        let s3_7 = make_polar_sec3(7, 0xff, u32::MAX, 0x83, 6378, 0x81, 635_675);
        let g_7 = parse_grib2_grid(&s3_7, 0);
        let e_7 = parse_earth_shape_slice(&s3_7[14..30]).unwrap();
        let (maj7, min7, ob7) = e_7.radii();
        assert!(ob7 && g_7.earth_is_oblate);
        assert!((g_7.earth_major_axis_metres.unwrap() - maj7).abs() < 1e-12);
        assert!((g_7.earth_minor_axis_metres.unwrap() - min7).abs() < 1e-12);
        assert!((maj7 - 6_378_000.0).abs() < 1e-12);
        assert!((min7 - 6_356_750.0).abs() < 1e-12);
    }

    #[test]
    fn spectral_truncation_count_o1_parity_and_overflow_safety() {
        fn naive_spectral_count(j: u32, k: u32, m: u32) -> usize {
            let mut pairs = 0usize;
            for mm in 0..=m as usize {
                let n_max = (k as usize).min((j as usize) + mm);
                if n_max >= mm {
                    pairs += n_max - mm + 1;
                }
            }
            pairs * 2
        }

        for j in [0u32, 1, 3, 5, 11, 21] {
            for k in [0u32, 1, 3, 6, 10, 21] {
                for m in [0u32, 1, 3, 5, 10, 25] {
                    assert_eq!(
                        spectral_truncation_count(j, k, m),
                        naive_spectral_count(j, k, m),
                        "mismatch at ({j}, {k}, {m})"
                    );
                }
            }
        }

        // Issue #236 MRE: O(1) without hang or overflow panic
        assert_eq!(spectral_truncation_count(0, 1, u32::MAX), 4);
        assert_eq!(
            spectral_truncation_count(u32::MAX, u32::MAX, u32::MAX),
            usize::MAX
        );

        let mut sec3 = vec![0u8; 28];
        sec3[0..4].copy_from_slice(&28u32.to_be_bytes());
        sec3[4] = 3;
        sec3[12..14].copy_from_slice(&50u16.to_be_bytes()); // GDT 3.50
        sec3[14..18].copy_from_slice(&u32::MAX.to_be_bytes());
        sec3[18..22].copy_from_slice(&u32::MAX.to_be_bytes());
        sec3[22..26].copy_from_slice(&u32::MAX.to_be_bytes());
        let g_max = parse_grib2_grid(&sec3, 0);
        assert_eq!(g_max.number_of_points, usize::MAX);

        sec3[14..18].copy_from_slice(&0u32.to_be_bytes());
        sec3[18..22].copy_from_slice(&1u32.to_be_bytes());
        sec3[22..26].copy_from_slice(&u32::MAX.to_be_bytes());
        let g_m = parse_grib2_grid(&sec3, 0);
        assert_eq!(g_m.number_of_points, 4);
    }

    #[test]
    fn generalized_vertical_height_coords_parse_and_pv_exclusion() {
        let mut s4 = vec![0u8; 58];
        s4[0..4].copy_from_slice(&58u32.to_be_bytes());
        s4[4] = 4;
        s4[5..7].copy_from_slice(&6u16.to_be_bytes()); // NV = 6
        s4[7..9].copy_from_slice(&0u16.to_be_bytes()); // PDT 4.0
        s4[22] = 150; // typeOfFirstFixedSurface = 150
        s4[28] = 255;
        s4[34..38].copy_from_slice(&90.0_f32.to_be_bytes());
        s4[38..42].copy_from_slice(&2.0_f32.to_be_bytes());
        let uuid: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        s4[42..58].copy_from_slice(&uuid);

        assert!(read_grib2_pv(&s4).is_empty());
        assert!(read_grib2_pv_with_surface(&s4, Some(150)).is_empty());
        let gv = parse_grib2_gen_vert_height_coords(&s4).expect("parse level 150 coords");
        assert_eq!(gv.nlev, 90.0);
        assert_eq!(gv.number_of_vgrid_used, 2.0);
        assert_eq!(gv.uuid_of_vgrid, uuid);
        assert_eq!(gv.uuid_hex(), "0102030405060708090a0b0c0d0e0f10");

        // Changing surface to hybrid (105) yields PV floats instead of genVertHeightCoords
        s4[22] = 105;
        assert!(parse_grib2_gen_vert_height_coords(&s4).is_none());
        assert_eq!(read_grib2_pv(&s4).len(), 6);

        // Malformed short Section 4 missing its 24-byte vertical tail must return None
        let mut short_pdt0 = vec![0u8; 34];
        short_pdt0[0..4].copy_from_slice(&34u32.to_be_bytes());
        short_pdt0[4] = 4;
        short_pdt0[5..7].copy_from_slice(&6u16.to_be_bytes());
        short_pdt0[7..9].copy_from_slice(&0u16.to_be_bytes());
        short_pdt0[22] = 150;
        short_pdt0[28] = 255;
        assert!(parse_grib2_gen_vert_height_coords(&short_pdt0).is_none());

        let mut short_pdt8 = vec![0u8; 58];
        short_pdt8[0..4].copy_from_slice(&58u32.to_be_bytes());
        short_pdt8[4] = 4;
        short_pdt8[5..7].copy_from_slice(&6u16.to_be_bytes());
        short_pdt8[7..9].copy_from_slice(&8u16.to_be_bytes());
        short_pdt8[22] = 150;
        short_pdt8[28] = 255;
        short_pdt8[34 + 7] = 1;
        assert!(parse_grib2_gen_vert_height_coords(&short_pdt8).is_none());
    }

    #[test]
    fn gdt_101_unstructured_earth_shape_ignores_grid_id_and_uuid_octets() {
        let make_sec3 = |shape: u8| {
            let mut s3 = vec![0u8; 35];
            s3[0..4].copy_from_slice(&35u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&4u32.to_be_bytes());
            s3[12..14].copy_from_slice(&101u16.to_be_bytes());
            s3[14] = shape;
            // Non-zero numberOfGridUsed, numberOfGridInReference, and uuidOfHGrid
            // occupying sec3[15..35], overlapping sec3[15..30].
            s3[15] = 0x02;
            s3[16..18].copy_from_slice(&26u16.to_be_bytes());
            s3[18] = 1;
            s3[19..35].copy_from_slice(&[
                0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0x00, 0xaa, 0xbb, 0xcc, 0xdd,
                0xee, 0xff,
            ]);
            s3
        };

        for shape in [0u8, 1, 3, 7, 255] {
            let g = parse_grib2_grid(&make_sec3(shape), 0);
            assert_eq!(g.grid_type, "unstructured_grid");
            assert!(!g.earth_is_oblate, "shape={shape} must not be oblate");
            assert_eq!(g.earth_radius_metres, Some(6_367_470.0), "shape={shape}");
            assert_eq!(g.earth_major_axis_metres, None, "shape={shape}");
            assert_eq!(g.earth_minor_axis_metres, None, "shape={shape}");
        }

        for (shape, expected_r) in [
            (6u8, 6_371_229.0),
            (8u8, 6_371_200.0),
            (11u8, 695_990_000.0),
        ] {
            let g = parse_grib2_grid(&make_sec3(shape), 0);
            assert!(!g.earth_is_oblate);
            assert_eq!(g.earth_radius_metres, Some(expected_r));
            assert_eq!(g.earth_major_axis_metres, None);
            assert_eq!(g.earth_minor_axis_metres, None);
        }

        for (shape, expected_maj, expected_min) in [
            (2u8, 6_378_160.0, 6_356_775.0),
            (4u8, 6_378_137.0, 6_356_752.314),
            (5u8, 6_378_137.0, 6_356_752.314),
            (9u8, 6_377_563.396, 6_356_256.909),
            (10u8, 6_378_137.0, 6_356_752.314),
        ] {
            let g = parse_grib2_grid(&make_sec3(shape), 0);
            assert!(g.earth_is_oblate, "shape={shape} should be oblate");
            assert_eq!(g.earth_radius_metres, None, "shape={shape}");
            assert_eq!(g.earth_major_axis_metres, Some(expected_maj));
            assert_eq!(g.earth_minor_axis_metres, Some(expected_min));
        }

        // Verify code-only lookup works even on a minimal 15-byte slice
        let short = &make_sec3(6)[..15];
        let mut g_short = GridInfo::default();
        parse_grib2_earth_shape_code_only(short, &mut g_short);
        assert_eq!(g_short.earth_radius_metres, Some(6_371_229.0));
    }

    #[test]
    fn ncep_32769_grid_parsing() {
        let mut s3 = vec![0u8; 80];
        s3[0..4].copy_from_slice(&80u32.to_be_bytes());
        s3[4] = 3;
        s3[6..10].copy_from_slice(&(12u32).to_be_bytes());
        s3[12..14].copy_from_slice(&32769u16.to_be_bytes());
        s3[14] = 6;
        s3[30..34].copy_from_slice(&4u32.to_be_bytes());
        s3[34..38].copy_from_slice(&3u32.to_be_bytes());
        s3[46..50].copy_from_slice(&(0x8000_0000u32 | 15_000_000).to_be_bytes());
        s3[50..54].copy_from_slice(&(0x8000_0000u32 | 20_000_000).to_be_bytes());
        s3[55..59].copy_from_slice(&(38_000_000i32).to_be_bytes());
        s3[59..63].copy_from_slice(&(260_000_000i32).to_be_bytes());
        s3[63..67].copy_from_slice(&125_000u32.to_be_bytes());
        s3[67..71].copy_from_slice(&125_000u32.to_be_bytes());
        s3[71] = 0x40;
        s3[72..76].copy_from_slice(&(0x8000_0000u32 | 30_000_000).to_be_bytes());
        s3[76..80].copy_from_slice(&40_000_000u32.to_be_bytes());

        let g = parse_grib2_grid(&s3, 0);
        assert_eq!(g.grid_type, "ncep_32769");
        assert_eq!(g.ni, Some(4));
        assert_eq!(g.nj, Some(3));
        assert_eq!(g.lat_first, Some(-15.0));
        assert_eq!(g.lon_first, Some(-20.0));
        match g.ext.as_deref() {
            Some(ExtendedGridInfo::Ncep32769(n)) => {
                assert_eq!(n.centre_latitude_deg, 38.0);
                assert_eq!(n.centre_longitude_deg, 260.0);
                assert_eq!(n.di, Some(125_000));
                assert_eq!(n.dj, Some(125_000));
                assert_eq!(n.latitude_of_grid_points, -30_000_000);
                assert_eq!(n.longitude_of_grid_points, 40_000_000);
            }
            other => panic!("expected Ncep32769, got {other:?}"),
        }
    }
}
