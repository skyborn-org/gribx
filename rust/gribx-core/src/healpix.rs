//! Pure-Rust GRIB2 Template 3.150 (HEALPix) parser, Section 3 builder,
//! and ring/nested coordinate generator (Górski et al. 2005 / ecCodes `Healpix.cc`).

use crate::bitstream::{u16_be, u32_be};
use crate::error::{DecodeError, EncodeError};

/// Grid definition template number for HEALPix (GRIB2 Section 3 Template 3.150).
pub const GRIB2_HEALPIX_TEMPLATE: u16 = 150;

/// Length in bytes of a GRIB2 Section 3 with Template 3.150.
pub const GRIB2_HEALPIX_SECTION3_LEN: usize = 42;

pub(crate) const JRLL: [i64; 12] = [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4];
pub(crate) const JPLL: [i64; 12] = [1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7];

/// Parameters extracted from or encoded into GRIB2 Grid Definition Template 3.150 (HEALPix).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HealpixParams {
    pub nside: u32,
    pub lon_first_deg: f64,
    pub grid_point_position: u8,
    pub ordering_convention: u8,
    pub scanning_mode: u8,
    pub uv_relative_to_grid: bool,
}

impl Default for HealpixParams {
    fn default() -> Self {
        Self {
            nside: 1,
            lon_first_deg: 45.0,
            grid_point_position: 4,
            ordering_convention: 0,
            scanning_mode: 0,
            uv_relative_to_grid: false,
        }
    }
}

/// Parse a GRIB2 Section 3 buffer containing Grid Definition Template 3.150 (HEALPix).
pub fn parse_grib2_healpix_section3(sec3: &[u8]) -> Option<HealpixParams> {
    if sec3.len() < GRIB2_HEALPIX_SECTION3_LEN {
        return None;
    }
    let gdt = u16_be(&sec3[12..14]);
    if gdt != GRIB2_HEALPIX_TEMPLATE {
        return None;
    }
    let res_flags = sec3[30];
    let nside = u32_be(&sec3[31..35]);
    let lon_first_deg = u32_be(&sec3[35..39]) as f64 / 1_000_000.0;
    let grid_point_position = sec3[39];
    let ordering_convention = sec3[40];
    let scanning_mode = sec3[41];
    Some(HealpixParams {
        nside,
        lon_first_deg,
        grid_point_position,
        ordering_convention,
        scanning_mode,
        uv_relative_to_grid: (res_flags & 0x08) != 0,
    })
}

/// Build a 42-byte GRIB2 Section 3 for Template 3.150 (HEALPix) with WMO sphere (shape=6).
pub fn build_grib2_healpix_section3(params: &HealpixParams) -> Result<Vec<u8>, EncodeError> {
    if params.nside == 0 {
        return Err(EncodeError::InvalidParameter {
            msg: "HEALPix nside must be >= 1".to_string(),
        });
    }
    if params.ordering_convention > 1 {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "HEALPix ordering_convention must be 0 (ring) or 1 (nested), got {}",
                params.ordering_convention
            ),
        });
    }
    if params.ordering_convention == 1 && !params.nside.is_power_of_two() {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "HEALPix nested ordering requires power-of-two nside, got {}",
                params.nside
            ),
        });
    }
    if !params.lon_first_deg.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: "HEALPix lon_first_deg must be finite".to_string(),
        });
    }

    let npix_u64 = (params.nside as u64)
        .checked_mul(params.nside as u64)
        .and_then(|v| v.checked_mul(12))
        .ok_or_else(|| EncodeError::InvalidParameter {
            msg: format!(
                "HEALPix numberOfPoints overflows for nside={}",
                params.nside
            ),
        })?;
    let npix_u32 = u32::try_from(npix_u64).map_err(|_| EncodeError::InvalidParameter {
        msg: format!(
            "HEALPix numberOfPoints {npix_u64} overflows u32 for nside={}",
            params.nside
        ),
    })?;

    let lon_wrapped = params.lon_first_deg.rem_euclid(360.0);
    let lon_micro = ((lon_wrapped * 1_000_000.0).round() as u32) % 360_000_000;
    let res_flags = 0x30 | if params.uv_relative_to_grid { 0x08 } else { 0 };

    let mut sec3 = vec![0u8; GRIB2_HEALPIX_SECTION3_LEN];
    sec3[0..4].copy_from_slice(&(GRIB2_HEALPIX_SECTION3_LEN as u32).to_be_bytes());
    sec3[4] = 3;
    sec3[5] = 0;
    sec3[6..10].copy_from_slice(&npix_u32.to_be_bytes());
    sec3[10] = 0;
    sec3[11] = 0;
    sec3[12..14].copy_from_slice(&GRIB2_HEALPIX_TEMPLATE.to_be_bytes());
    // Standard WMO sphere R = 6,371,229 m (shapeOfTheEarth = 6, missing scale/value bytes = 0xff).
    sec3[14] = 6;
    sec3[15..30].fill(0xff);
    sec3[30] = res_flags;
    sec3[31..35].copy_from_slice(&params.nside.to_be_bytes());
    sec3[35..39].copy_from_slice(&lon_micro.to_be_bytes());
    sec3[39] = params.grid_point_position;
    sec3[40] = params.ordering_convention;
    sec3[41] = params.scanning_mode;
    Ok(sec3)
}

/// Compact even bits of a 64-bit Morton code into a 32-bit coordinate.
#[inline(always)]
fn compact_even_bits(mut x: u64) -> i64 {
    x &= 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x >> 4)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x >> 8)) & 0x0000_ffff_0000_ffff;
    x = (x | (x >> 16)) & 0x0000_0000_ffff_ffff;
    x as i64
}

#[inline(always)]
pub(crate) fn wrap_lon_360(mut lon: f64) -> f64 {
    if lon < 0.0 {
        lon += 360.0;
    }
    if lon >= 360.0 {
        lon -= 360.0;
    }
    if lon == -0.0 {
        0.0
    } else {
        lon
    }
}

/// Precompute per-ring `(lat_deg, dlon_deg)` for rings `jr = 1..=(4*nside - 1)`.
pub(crate) fn build_ring_table(nside: u64, fact1: f64, fact2: f64) -> Vec<(f64, f64)> {
    let n_rings = (4 * nside - 1) as usize;
    let mut table = vec![(0.0_f64, 0.0_f64); n_rings];
    let dlon_eq = 90.0 / (nside as f64);
    let mid = (2 * nside) as usize;

    for jr in 1..=mid {
        let (z, dlon) = if (jr as u64) < nside {
            let jr_u = jr as u64;
            (1.0 - ((jr_u * jr_u) as f64) * fact2, 90.0 / (jr_u as f64))
        } else {
            let z = ((2 * nside) as i64 - jr as i64) as f64 * fact1;
            (z, dlon_eq)
        };
        let lat_deg = z.clamp(-1.0, 1.0).asin().to_degrees();
        let idx = jr - 1;
        table[idx] = (lat_deg, dlon);
        let sym_idx = n_rings - 1 - idx;
        if sym_idx != idx {
            table[sym_idx] = (-lat_deg, dlon);
        }
    }
    table
}

/// Compute `(lat_deg, lon_deg)` for a single nested-order HEALPix pixel `(face, ix, iy)`.
#[inline]
pub(crate) fn nested_ix_iy_latlon(
    nside_i64: i64,
    face: usize,
    ix: i64,
    iy: i64,
    ring_table: &[(f64, f64)],
    lon_offset: f64,
    zero_offset: bool,
) -> (f64, f64) {
    let jr_base = JRLL[face] * nside_i64 - 1;
    let jpll_face = JPLL[face];
    let jr = jr_base - ix - iy;
    let (lat_deg, dlon) = ring_table[(jr - 1) as usize];
    let (nr, kshift) = if jr < nside_i64 {
        (jr, 0i64)
    } else if jr > 3 * nside_i64 {
        (4 * nside_i64 - jr, 0i64)
    } else {
        (nside_i64, (jr - nside_i64) & 1)
    };
    let mut jp = (jpll_face * nr + ix - iy + 1 + kshift) >> 1;
    let n4 = 4 * nr;
    if jp > n4 {
        jp -= n4;
    }
    if jp < 1 {
        jp += n4;
    }
    let base_lon = ((jp as f64) - ((kshift + 1) as f64) * 0.5) * dlon;
    let lon_deg = if zero_offset {
        if base_lon >= 360.0 {
            0.0
        } else {
            base_lon
        }
    } else {
        wrap_lon_360(base_lon + lon_offset)
    };
    (lat_deg, lon_deg)
}

/// Generate HEALPix pixel-center `(latitudes_deg, longitudes_deg)` in ring or nested ordering.
///
/// Longitudes are normalized into `[0, 360)`. Standard WMO / `ecCodes` convention sets
/// `lon_first_deg = 45.0`; non-45 values apply a rigid eastward longitude offset of
/// `lon_first_deg - 45.0` degrees.
pub fn healpix_latlons(
    nside: u32,
    nested: bool,
    lon_first_deg: f64,
) -> Result<(Vec<f64>, Vec<f64>), DecodeError> {
    if nside == 0 {
        return Err(DecodeError::InvalidData {
            msg: "HEALPix nside must be >= 1".to_string(),
        });
    }
    if nested && !nside.is_power_of_two() {
        return Err(DecodeError::InvalidData {
            msg: format!("HEALPix nested ordering requires power-of-two nside, got {nside}"),
        });
    }
    if !lon_first_deg.is_finite() {
        return Err(DecodeError::InvalidData {
            msg: "HEALPix lon_first_deg must be finite".to_string(),
        });
    }

    let nside_u64 = nside as u64;
    let npface = nside_u64
        .checked_mul(nside_u64)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: format!("HEALPix nside^2 overflows u64 for nside={nside}"),
        })?;
    let npix_u64 = npface
        .checked_mul(12)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: format!("HEALPix 12*nside^2 overflows u64 for nside={nside}"),
        })?;
    let npix = usize::try_from(npix_u64).map_err(|_| DecodeError::InvalidData {
        msg: format!("HEALPix point count {npix_u64} overflows usize"),
    })?;

    let fact2 = 4.0 / (npix_u64 as f64);
    let fact1 = ((2 * nside_u64) as f64) * fact2;
    let lon_offset = (lon_first_deg - 45.0).rem_euclid(360.0);
    let zero_offset = lon_offset == 0.0;

    let ring_table = build_ring_table(nside_u64, fact1, fact2);
    let mut lats = Vec::with_capacity(npix);
    let mut lons = Vec::with_capacity(npix);

    if !nested {
        for (jr_idx, &(lat_deg, dlon)) in ring_table.iter().enumerate() {
            let jr = (jr_idx as u64) + 1;
            let (n_in_ring, fodd) = if jr < nside_u64 {
                (4 * jr, 0.5_f64)
            } else if jr <= 3 * nside_u64 {
                let odd = if ((jr + nside_u64) & 1) == 1 {
                    1.0_f64
                } else {
                    0.5_f64
                };
                (4 * nside_u64, odd)
            } else {
                (4 * (4 * nside_u64 - jr), 0.5_f64)
            };
            lats.resize(lats.len() + n_in_ring as usize, lat_deg);
            if zero_offset {
                for iphi in 1..=n_in_ring {
                    let lon = ((iphi as f64) - fodd) * dlon;
                    lons.push(if lon >= 360.0 { 0.0 } else { lon });
                }
            } else {
                for iphi in 1..=n_in_ring {
                    let base = ((iphi as f64) - fodd) * dlon;
                    lons.push(wrap_lon_360(base + lon_offset));
                }
            }
        }
        return Ok((lats, lons));
    }

    let nside_i64 = nside_u64 as i64;
    for face in 0..12usize {
        let jr_base = JRLL[face] * nside_i64 - 1;
        let jpll_face = JPLL[face];
        for ipf in 0..npface {
            let ix = compact_even_bits(ipf);
            let iy = compact_even_bits(ipf >> 1);

            let jr = jr_base - ix - iy;
            let (lat_deg, dlon) = ring_table[(jr - 1) as usize];
            let (nr, kshift) = if jr < nside_i64 {
                (jr, 0i64)
            } else if jr > 3 * nside_i64 {
                (4 * nside_i64 - jr, 0i64)
            } else {
                (nside_i64, (jr - nside_i64) & 1)
            };

            let mut jp = (jpll_face * nr + ix - iy + 1 + kshift) >> 1;
            let n4 = 4 * nr;
            if jp > n4 {
                jp -= n4;
            }
            if jp < 1 {
                jp += n4;
            }
            let base_lon = ((jp as f64) - ((kshift + 1) as f64) * 0.5) * dlon;
            let lon_deg = if zero_offset {
                if base_lon >= 360.0 {
                    0.0
                } else {
                    base_lon
                }
            } else {
                wrap_lon_360(base_lon + lon_offset)
            };
            lats.push(lat_deg);
            lons.push(lon_deg);
        }
    }

    Ok((lats, lons))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn default_params_match_wmo_spec() {
        let p = HealpixParams::default();
        assert_eq!(p.nside, 1);
        assert_eq!(p.lon_first_deg, 45.0);
        assert_eq!(p.grid_point_position, 4);
        assert_eq!(p.ordering_convention, 0);
        assert_eq!(p.scanning_mode, 0);
        assert!(!p.uv_relative_to_grid);
    }

    #[test]
    fn section3_roundtrip_ring_and_nested() {
        let cases = [
            HealpixParams::default(),
            HealpixParams {
                nside: 3,
                lon_first_deg: 45.0,
                grid_point_position: 4,
                ordering_convention: 0,
                scanning_mode: 0,
                uv_relative_to_grid: false,
            },
            HealpixParams {
                nside: 16,
                lon_first_deg: 45.0,
                grid_point_position: 4,
                ordering_convention: 1,
                scanning_mode: 0,
                uv_relative_to_grid: true,
            },
            HealpixParams {
                nside: 8,
                lon_first_deg: -45.0,
                grid_point_position: 1,
                ordering_convention: 1,
                scanning_mode: 0x40,
                uv_relative_to_grid: false,
            },
        ];

        for params in cases {
            let sec3 = build_grib2_healpix_section3(&params).expect("build should succeed");
            assert_eq!(sec3.len(), 42);
            assert_eq!(u32_be(&sec3[0..4]), 42);
            assert_eq!(sec3[4], 3);
            assert_eq!(sec3[5], 0);
            assert_eq!(u32_be(&sec3[6..10]), 12 * params.nside * params.nside);
            assert_eq!(sec3[10], 0);
            assert_eq!(sec3[11], 0);
            assert_eq!(u16_be(&sec3[12..14]), 150);
            assert_eq!(sec3[14], 6);
            assert!(sec3[15..30].iter().all(|&b| b == 0xff));
            assert_eq!(
                sec3[30],
                0x30 | if params.uv_relative_to_grid { 0x08 } else { 0 }
            );

            let parsed = parse_grib2_healpix_section3(&sec3).expect("parse should succeed");
            let expected_lon = params.lon_first_deg.rem_euclid(360.0);
            assert_eq!(parsed.nside, params.nside);
            assert!((parsed.lon_first_deg - expected_lon).abs() < 1e-6);
            assert_eq!(parsed.grid_point_position, params.grid_point_position);
            assert_eq!(parsed.ordering_convention, params.ordering_convention);
            assert_eq!(parsed.scanning_mode, params.scanning_mode);
            assert_eq!(parsed.uv_relative_to_grid, params.uv_relative_to_grid);
        }
    }

    #[test]
    fn parse_rejects_short_or_wrong_template() {
        assert!(parse_grib2_healpix_section3(&[0u8; 41]).is_none());

        let mut wrong_gdt = vec![0u8; 42];
        wrong_gdt[12..14].copy_from_slice(&0u16.to_be_bytes());
        assert!(parse_grib2_healpix_section3(&wrong_gdt).is_none());
    }

    #[test]
    fn build_rejects_invalid_params() {
        let zero_nside = HealpixParams {
            nside: 0,
            ..Default::default()
        };
        assert!(build_grib2_healpix_section3(&zero_nside).is_err());

        let bad_order = HealpixParams {
            ordering_convention: 2,
            ..Default::default()
        };
        assert!(build_grib2_healpix_section3(&bad_order).is_err());

        let non_pow2_nested = HealpixParams {
            nside: 3,
            ordering_convention: 1,
            ..Default::default()
        };
        assert!(build_grib2_healpix_section3(&non_pow2_nested).is_err());

        let overflow_nside = HealpixParams {
            nside: 20_000,
            ordering_convention: 0,
            ..Default::default()
        };
        assert!(build_grib2_healpix_section3(&overflow_nside).is_err());

        let nan_lon = HealpixParams {
            lon_first_deg: f64::NAN,
            ..Default::default()
        };
        assert!(build_grib2_healpix_section3(&nan_lon).is_err());
    }

    #[test]
    fn healpix_latlons_rejects_invalid_inputs() {
        assert!(healpix_latlons(0, false, 45.0).is_err());
        assert!(healpix_latlons(3, true, 45.0).is_err());
        assert!(healpix_latlons(2, false, f64::INFINITY).is_err());
    }

    #[test]
    fn healpix_latlons_nside1_ring_and_nested() {
        let lat41 = (2.0_f64 / 3.0).asin().to_degrees();
        let expected_lats = [
            lat41, lat41, lat41, lat41, 0.0, 0.0, 0.0, 0.0, -lat41, -lat41, -lat41, -lat41,
        ];
        let expected_lons = [
            45.0, 135.0, 225.0, 315.0, 0.0, 90.0, 180.0, 270.0, 45.0, 135.0, 225.0, 315.0,
        ];

        for nested in [false, true] {
            let (lats, lons) = healpix_latlons(1, nested, 45.0).unwrap();
            assert_eq!(lats.len(), 12);
            assert_eq!(lons.len(), 12);
            for i in 0..12 {
                assert!((lats[i] - expected_lats[i]).abs() < 1e-12);
                assert!((lons[i] - expected_lons[i]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn healpix_latlons_nside2_nested_first6_matches_eccodes() {
        let (lats, lons) = healpix_latlons(2, true, 45.0).unwrap();
        assert_eq!(lats.len(), 48);
        assert_eq!(lons.len(), 48);

        let expected_lats = [
            19.471220634490685,
            41.81031489577859,
            41.81031489577859,
            66.44353569089877,
            19.471220634490685,
            41.81031489577859,
        ];
        let expected_lons = [45.0, 67.5, 22.5, 45.0, 135.0, 157.5];

        for i in 0..6 {
            assert!(
                (lats[i] - expected_lats[i]).abs() < 1e-12,
                "lat[{i}] = {}, expected {}",
                lats[i],
                expected_lats[i]
            );
            assert!(
                (lons[i] - expected_lons[i]).abs() < 1e-12,
                "lon[{i}] = {}, expected {}",
                lons[i],
                expected_lons[i]
            );
        }
    }

    #[test]
    fn healpix_latlons_ring_and_nested_bijection_and_bounds() {
        for nside in [1u32, 2, 4, 8, 16, 32] {
            let npix = 12 * (nside as usize) * (nside as usize);
            let (ring_lats, ring_lons) = healpix_latlons(nside, false, 45.0).unwrap();
            let (nest_lats, nest_lons) = healpix_latlons(nside, true, 45.0).unwrap();

            assert_eq!(ring_lats.len(), npix);
            assert_eq!(ring_lons.len(), npix);
            assert_eq!(nest_lats.len(), npix);
            assert_eq!(nest_lons.len(), npix);

            let mut lat_sum = 0.0;
            let mut ring_set = BTreeSet::new();
            let mut nest_set = BTreeSet::new();

            for i in 0..npix {
                assert!(ring_lats[i].is_finite() && ring_lats[i].abs() < 90.0);
                assert!(ring_lons[i].is_finite() && (0.0..360.0).contains(&ring_lons[i]));
                assert!(nest_lats[i].is_finite() && nest_lats[i].abs() < 90.0);
                assert!(nest_lons[i].is_finite() && (0.0..360.0).contains(&nest_lons[i]));

                lat_sum += ring_lats[i];
                // Quantize to 1e-11 deg to verify ring and nested visit the exact same pixel set.
                ring_set.insert((
                    (ring_lats[i] * 1e11).round() as i64,
                    (ring_lons[i] * 1e11).round() as i64,
                ));
                nest_set.insert((
                    (nest_lats[i] * 1e11).round() as i64,
                    (nest_lons[i] * 1e11).round() as i64,
                ));
            }

            assert!(lat_sum.abs() < 1e-10);
            assert_eq!(ring_set.len(), npix);
            assert_eq!(ring_set, nest_set);
        }

        // Non-power-of-two nside is valid in ring ordering.
        for nside in [3u32, 5, 6] {
            let npix = 12 * (nside as usize) * (nside as usize);
            let (lats, lons) = healpix_latlons(nside, false, 45.0).unwrap();
            assert_eq!(lats.len(), npix);
            assert_eq!(lons.len(), npix);
            assert!(lats.iter().all(|&la| la.is_finite() && la.abs() < 90.0));
            assert!(lons
                .iter()
                .all(|&lo| lo.is_finite() && (0.0..360.0).contains(&lo)));
        }
    }

    #[test]
    fn healpix_latlons_lon_first_offset() {
        let (lats_45, lons_45) = healpix_latlons(2, false, 45.0).unwrap();
        let (lats_0, lons_0) = healpix_latlons(2, false, 0.0).unwrap();
        assert_eq!(lats_45, lats_0);
        for i in 0..lons_45.len() {
            let expected = (lons_45[i] - 45.0).rem_euclid(360.0);
            assert!((lons_0[i] - expected).abs() < 1e-12);
        }
    }
}
