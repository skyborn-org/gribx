//! Pure-Rust spherical nearest-grid-point lookup with `JumpPlan` / sliced-payload partial decoding.
//!
//! Supports `regular_ll`, `regular_gg`, `reduced_gg`, `HEALPix` (ring and nested),
//! and projected/irregular grids (`lambert`, `polar_stereographic`, `mercator`,
//! `rotated_ll`, `laea`, `albers`, `space_view`, `transverse_mercator`, etc.).

use std::cmp::Ordering;
use std::f64::consts::PI;

use crate::bitstream::OutputSlice;
use crate::decode::jump::submessage_bitmap;
use crate::decode::{
    decode_grib_ranges, decode_submessage_sliced_payload_with_bitmap, logical_to_physical_ranges,
    plan_submessage_byte_ranges, DecodeOptions, JumpPlan, RangeSpec, SubmessageByteRange,
};
use crate::error::DecodeError;
use crate::grid::{
    build_grid_coordinates, gaussian_latitudes, is_gaussian_global, normalise_longitude,
    GridCoordinates, GridInfo,
};
use crate::header::SubmessageRef;
use crate::healpix::{build_ring_table, wrap_lon_360};

/// Standard WMO spherical Earth radius in kilometres (matching `ecCodes` `RADIUS_IN_KM`).
pub const WMO_EARTH_RADIUS_KM: f64 = 6371.229;

const DEG_TO_RAD: f64 = PI / 180.0;
const RAD_TO_DEG: f64 = 180.0 / PI;

/// One nearest grid point returned by [`nearest_points`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearestPoint {
    pub index: usize,
    pub lat: f64,
    pub lon: f64,
    pub value: f64,
    pub distance_km: f64,
    pub bearing_deg: f64,
}

/// Grid-geometry candidate prior to decoding Section 7/4 values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearestCandidate {
    pub index: usize,
    pub lat: f64,
    pub lon: f64,
    pub distance_km: f64,
    pub bearing_deg: f64,
}

/// Partial-decode telemetry for [`nearest_points_with_stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NearestDecodeStats {
    pub decoded_points: usize,
    pub total_points: usize,
    pub used_sliced_payload: bool,
    pub sliced_bytes: usize,
}

/// Optional land-sea mask constraint for nearest-point queries.
#[derive(Debug, Clone, Copy)]
pub enum LsmConstraint<'a> {
    /// No land-sea mask filtering.
    None,
    /// Precomputed boolean eligibility mask (`true` = eligible candidate) of length `numberOfPoints`.
    Mask(&'a [bool]),
    /// Filter using the target message's own decoded values (`val.is_finite() && val >= threshold`).
    SelfValues { threshold: f64 },
}

/// Wrap longitude difference `lon_b - lon_a` into `[-180, 180)`.
#[inline]
pub fn wrap_dlon_deg(dlon_deg: f64) -> f64 {
    (dlon_deg + 180.0).rem_euclid(360.0) - 180.0
}

#[inline]
fn haversine_a(q_lat_rad: f64, q_cos_lat: f64, q_lon_deg: f64, pt_lat: f64, pt_lon: f64) -> f64 {
    let pt_lat_rad = pt_lat * DEG_TO_RAD;
    let dlat = pt_lat_rad - q_lat_rad;
    let dlon = wrap_dlon_deg(pt_lon - q_lon_deg) * DEG_TO_RAD;
    let sin_dlat = (0.5 * dlat).sin();
    let sin_dlon = (0.5 * dlon).sin();
    (sin_dlat * sin_dlat + q_cos_lat * pt_lat_rad.cos() * sin_dlon * sin_dlon).clamp(0.0, 1.0)
}

#[inline]
fn haversine_a_to_km(a: f64) -> f64 {
    let c = 2.0 * a.sqrt().atan2((1.0 - a).max(0.0).sqrt());
    WMO_EARTH_RADIUS_KM * c
}

/// Spherical great-circle distance in kilometres using [`WMO_EARTH_RADIUS_KM`].
#[inline]
pub fn haversine_distance_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let lat1_rad = lat1 * DEG_TO_RAD;
    let a = haversine_a(lat1_rad, lat1_rad.cos(), lon1, lat2, lon2);
    haversine_a_to_km(a)
}

/// Initial forward azimuth (bearing) in degrees `[0, 360)` clockwise from true North
/// from `(lat1, lon1)` to `(lat2, lon2)`. Returns `0.0` when points coincide.
#[inline]
pub fn initial_bearing_deg(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let dlon_deg = wrap_dlon_deg(lon2 - lon1);
    if (lat1 - lat2).abs() < 1e-14 && dlon_deg.abs() < 1e-14 {
        return 0.0;
    }
    let phi1 = lat1 * DEG_TO_RAD;
    let phi2 = lat2 * DEG_TO_RAD;
    let dlam = dlon_deg * DEG_TO_RAD;
    let y = dlam.sin() * phi2.cos();
    let x = phi1.cos() * phi2.sin() - phi1.sin() * phi2.cos() * dlam.cos();
    let deg = y.atan2(x) * RAD_TO_DEG;
    let wrapped = deg.rem_euclid(360.0);
    if wrapped >= 360.0 || wrapped == -0.0 {
        0.0
    } else {
        wrapped
    }
}

#[derive(Debug, Clone, Copy)]
struct RawCandidate {
    a: f64,
    index: usize,
    lat: f64,
    lon: f64,
}

impl RawCandidate {
    #[inline]
    fn cmp_key(&self, other: &Self) -> Ordering {
        self.a
            .total_cmp(&other.a)
            .then_with(|| self.index.cmp(&other.index))
    }
}

struct TopKCollector {
    limit: usize,
    items: Vec<RawCandidate>,
}

impl TopKCollector {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            items: Vec::with_capacity(limit.min(64)),
        }
    }

    #[inline]
    fn max_a(&self) -> f64 {
        if self.items.len() < self.limit {
            f64::INFINITY
        } else {
            self.items.last().map_or(f64::INFINITY, |c| c.a)
        }
    }

    #[inline]
    fn push(&mut self, cand: RawCandidate) {
        if self.limit == 0 {
            return;
        }
        if self.items.len() == self.limit {
            let last = self.items.last().expect("non-empty");
            if cand.cmp_key(last) != Ordering::Less {
                return;
            }
        }
        let pos = self
            .items
            .binary_search_by(|existing| existing.cmp_key(&cand))
            .unwrap_or_else(|p| p);
        if self.items.len() < self.limit {
            self.items.insert(pos, cand);
        } else {
            self.items.pop();
            self.items.insert(pos, cand);
        }
    }

    fn into_candidates(self, query_lat: f64, query_lon: f64) -> Vec<NearestCandidate> {
        self.items
            .into_iter()
            .map(|c| NearestCandidate {
                index: c.index,
                lat: c.lat,
                lon: c.lon,
                distance_km: haversine_a_to_km(c.a),
                bearing_deg: initial_bearing_deg(query_lat, query_lon, c.lat, c.lon),
            })
            .collect()
    }
}

fn validate_query(lat: f64, lon: f64, k: usize) -> Result<(), DecodeError> {
    if !lat.is_finite() || !(-90.0..=90.0).contains(&lat) {
        return Err(DecodeError::InvalidData {
            msg: format!("query latitude must be finite in [-90, 90], got {lat}"),
        });
    }
    if !lon.is_finite() {
        return Err(DecodeError::InvalidData {
            msg: format!("query longitude must be finite, got {lon}"),
        });
    }
    if k == 0 {
        return Err(DecodeError::InvalidData {
            msg: "k must be >= 1".to_string(),
        });
    }
    Ok(())
}

/// Find the `k` nearest grid-point candidates for `(query_lat, query_lon)` using grid geometry only.
pub fn find_nearest_candidates(
    grid: &GridInfo,
    query_lat: f64,
    query_lon: f64,
    k: usize,
    lsm: Option<&[bool]>,
) -> Result<Vec<NearestCandidate>, DecodeError> {
    validate_query(query_lat, query_lon, k)?;
    let n_points = grid.number_of_points;
    if n_points == 0 {
        return Ok(Vec::new());
    }
    if let Some(mask) = lsm {
        if mask.len() != n_points {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "lsm mask length {} does not match grid numberOfPoints {n_points}",
                    mask.len()
                ),
            });
        }
    }

    let limit = k.min(n_points);
    let q_lat_rad = query_lat * DEG_TO_RAD;
    let q_cos_lat = q_lat_rad.cos();
    let mut collector = TopKCollector::new(limit);

    // Fast path 1: Global reduced_gg without materializing full 1D lat/lon vectors.
    if grid.projection.is_none() && grid.grid_type == "reduced_gg" {
        if let (Some(trunc), Some(pl)) = (grid.n, grid.pl.as_ref()) {
            let full_lats = gaussian_latitudes(trunc as usize)?;
            let lat_first = grid.lat_first.unwrap_or(full_lats[0]);
            let lat_last = grid.lat_last.unwrap_or(*full_lats.last().unwrap_or(&0.0));
            let lon_first = normalise_longitude(grid.lon_first.unwrap_or(0.0));
            let lon_last = normalise_longitude(grid.lon_last.unwrap_or(0.0));
            let max_pl = pl.iter().copied().max().unwrap_or(0);
            let ang_prec = grid
                .angle_subdivisions
                .map(|s| 1.0 / s)
                .unwrap_or(1.0 / 1_000_000.0);
            let total_pl: usize = pl.iter().map(|&c| c as usize).sum();
            if is_gaussian_global(
                lat_first, lat_last, lon_first, lon_last, max_pl, &full_lats, ang_prec,
            ) && pl.len() <= full_lats.len()
                && total_pl == n_points
            {
                let qlon_360 = query_lon.rem_euclid(360.0);
                let mut row_offset = 0usize;
                for (j, &rc_u32) in pl.iter().enumerate() {
                    let row_count = rc_u32 as usize;
                    if row_count == 0 {
                        continue;
                    }
                    let lat_j = full_lats[j];
                    let half_dlat = 0.5 * ((lat_j - query_lat) * DEG_TO_RAD);
                    let row_min_a = half_dlat.sin().powi(2);
                    if row_min_a <= collector.max_a() {
                        let dlon = 360.0 / (row_count as f64);
                        if let Some(mask) = lsm {
                            for i in 0..row_count {
                                let idx = row_offset + i;
                                if !mask[idx] {
                                    continue;
                                }
                                let lon_i = (i as f64) * dlon;
                                let a = haversine_a(q_lat_rad, q_cos_lat, query_lon, lat_j, lon_i);
                                collector.push(RawCandidate {
                                    a,
                                    index: idx,
                                    lat: lat_j,
                                    lon: lon_i,
                                });
                            }
                        } else {
                            let window = (limit + 2) as isize;
                            if (window * 2 + 1) as usize >= row_count {
                                for i in 0..row_count {
                                    let lon_i = (i as f64) * dlon;
                                    let a =
                                        haversine_a(q_lat_rad, q_cos_lat, query_lon, lat_j, lon_i);
                                    collector.push(RawCandidate {
                                        a,
                                        index: row_offset + i,
                                        lat: lat_j,
                                        lon: lon_i,
                                    });
                                }
                            } else {
                                let i0 = (qlon_360 / dlon).round() as isize;
                                for delta in -window..=window {
                                    let i = (i0 + delta).rem_euclid(row_count as isize) as usize;
                                    let lon_i = (i as f64) * dlon;
                                    let a =
                                        haversine_a(q_lat_rad, q_cos_lat, query_lon, lat_j, lon_i);
                                    collector.push(RawCandidate {
                                        a,
                                        index: row_offset + i,
                                        lat: lat_j,
                                        lon: lon_i,
                                    });
                                }
                            }
                        }
                    }
                    row_offset += row_count;
                }
                return Ok(collector.into_candidates(query_lat, query_lon));
            }
        }
    }

    // Fast path 2: Ring-ordered HEALPix without materializing 12*nside^2 coordinates.
    if grid.projection.is_none() && grid.grid_type == "healpix" {
        let nested = match grid.ordering_convention.as_deref() {
            Some("nested") | Some("1") => true,
            Some("ring") | Some("0") | None => false,
            Some(other) => {
                return Err(DecodeError::InvalidData {
                    msg: format!("unsupported HEALPix orderingConvention '{other}'"),
                });
            }
        };
        if !nested {
            let nside = grid.n.ok_or_else(|| DecodeError::InvalidData {
                msg: "healpix missing Nside".to_string(),
            })?;
            if nside == 0 {
                return Err(DecodeError::InvalidData {
                    msg: "HEALPix nside must be >= 1".to_string(),
                });
            }
            let lon_first = grid.lon_first.unwrap_or(45.0);
            if !lon_first.is_finite() {
                return Err(DecodeError::InvalidData {
                    msg: "HEALPix lon_first_deg must be finite".to_string(),
                });
            }
            let nside_u64 = nside as u64;
            let npix_u64 = 12 * nside_u64 * nside_u64;
            let fact2 = 4.0 / (npix_u64 as f64);
            let fact1 = ((2 * nside_u64) as f64) * fact2;
            let lon_offset = (lon_first - 45.0).rem_euclid(360.0);
            let zero_offset = lon_offset == 0.0;
            let ring_table = build_ring_table(nside_u64, fact1, fact2);

            let mut ring_start = 0usize;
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
                let n_ring = n_in_ring as usize;
                let half_dlat = 0.5 * ((lat_deg - query_lat) * DEG_TO_RAD);
                let row_min_a = half_dlat.sin().powi(2);
                if row_min_a <= collector.max_a() {
                    let ring_lon = |iphi_0: usize| -> f64 {
                        let base = (((iphi_0 + 1) as f64) - fodd) * dlon;
                        if zero_offset {
                            if base >= 360.0 {
                                0.0
                            } else {
                                base
                            }
                        } else {
                            wrap_lon_360(base + lon_offset)
                        }
                    };

                    if let Some(mask) = lsm {
                        for iphi_0 in 0..n_ring {
                            let idx = ring_start + iphi_0;
                            if idx >= n_points || !mask[idx] {
                                continue;
                            }
                            let lon_deg = ring_lon(iphi_0);
                            let a = haversine_a(q_lat_rad, q_cos_lat, query_lon, lat_deg, lon_deg);
                            collector.push(RawCandidate {
                                a,
                                index: idx,
                                lat: lat_deg,
                                lon: lon_deg,
                            });
                        }
                    } else {
                        let window = (limit + 2) as isize;
                        if (window * 2 + 1) as usize >= n_ring {
                            for iphi_0 in 0..n_ring {
                                let idx = ring_start + iphi_0;
                                if idx >= n_points {
                                    break;
                                }
                                let lon_deg = ring_lon(iphi_0);
                                let a =
                                    haversine_a(q_lat_rad, q_cos_lat, query_lon, lat_deg, lon_deg);
                                collector.push(RawCandidate {
                                    a,
                                    index: idx,
                                    lat: lat_deg,
                                    lon: lon_deg,
                                });
                            }
                        } else {
                            let base_target = (query_lon - lon_offset).rem_euclid(360.0);
                            let iphi_center = ((base_target / dlon) + fodd - 1.0).round() as isize;
                            for delta in -window..=window {
                                let iphi_0 =
                                    (iphi_center + delta).rem_euclid(n_ring as isize) as usize;
                                let idx = ring_start + iphi_0;
                                if idx >= n_points {
                                    continue;
                                }
                                let lon_deg = ring_lon(iphi_0);
                                let a =
                                    haversine_a(q_lat_rad, q_cos_lat, query_lon, lat_deg, lon_deg);
                                collector.push(RawCandidate {
                                    a,
                                    index: idx,
                                    lat: lat_deg,
                                    lon: lon_deg,
                                });
                            }
                        }
                    }
                }
                ring_start += n_ring;
            }
            return Ok(collector.into_candidates(query_lat, query_lon));
        }
    }

    // General coordinate dispatch via build_grid_coordinates.
    let coords = build_grid_coordinates(grid)?;
    match coords {
        GridCoordinates::Regular1D {
            latitudes,
            longitudes,
        } => {
            let nj = latitudes.len();
            let ni = longitudes.len();
            if nj == 0 || ni == 0 {
                return Ok(Vec::new());
            }
            let j_consec = grid.j_points_are_consecutive;
            if let Some(mask) = lsm {
                for (j, &lat_j) in latitudes.iter().enumerate() {
                    let half_dlat = 0.5 * ((lat_j - query_lat) * DEG_TO_RAD);
                    let row_min_a = half_dlat.sin().powi(2);
                    if row_min_a > collector.max_a() {
                        continue;
                    }
                    for (i, &lon_i) in longitudes.iter().enumerate() {
                        let idx = if j_consec { i * nj + j } else { j * ni + i };
                        if idx >= n_points || !mask[idx] {
                            continue;
                        }
                        let a = haversine_a(q_lat_rad, q_cos_lat, query_lon, lat_j, lon_i);
                        collector.push(RawCandidate {
                            a,
                            index: idx,
                            lat: lat_j,
                            lon: lon_i,
                        });
                    }
                }
            } else {
                // On Regular1D grids without LSM, the top-k spherical nearest points are guaranteed
                // to lie within the top-(k+2) longitudes sorted by |wrap_dlon_deg|.
                let mut lon_order: Vec<(f64, usize)> = longitudes
                    .iter()
                    .enumerate()
                    .map(|(i, &lon)| (wrap_dlon_deg(lon - query_lon).abs(), i))
                    .collect();
                let take_cols = (limit + 2).min(ni);
                if take_cols < ni {
                    lon_order.select_nth_unstable_by(take_cols - 1, |a, b| {
                        a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                    });
                    lon_order.truncate(take_cols);
                }
                for (j, &lat_j) in latitudes.iter().enumerate() {
                    let half_dlat = 0.5 * ((lat_j - query_lat) * DEG_TO_RAD);
                    let row_min_a = half_dlat.sin().powi(2);
                    if row_min_a > collector.max_a() {
                        continue;
                    }
                    for &(_, i) in &lon_order {
                        let idx = if j_consec { i * nj + j } else { j * ni + i };
                        if idx >= n_points {
                            continue;
                        }
                        let lon_i = longitudes[i];
                        let a = haversine_a(q_lat_rad, q_cos_lat, query_lon, lat_j, lon_i);
                        collector.push(RawCandidate {
                            a,
                            index: idx,
                            lat: lat_j,
                            lon: lon_i,
                        });
                    }
                }
            }
        }
        GridCoordinates::Regular2D {
            latitudes,
            longitudes,
            ..
        }
        | GridCoordinates::Reduced1D {
            latitudes,
            longitudes,
        } => {
            let len = latitudes.len().min(longitudes.len()).min(n_points);
            if let Some(mask) = lsm {
                for idx in 0..len {
                    if !mask[idx] {
                        continue;
                    }
                    let lat = latitudes[idx];
                    let lon = longitudes[idx];
                    let a = haversine_a(q_lat_rad, q_cos_lat, query_lon, lat, lon);
                    collector.push(RawCandidate {
                        a,
                        index: idx,
                        lat,
                        lon,
                    });
                }
            } else {
                for idx in 0..len {
                    let lat = latitudes[idx];
                    let lon = longitudes[idx];
                    let a = haversine_a(q_lat_rad, q_cos_lat, query_lon, lat, lon);
                    collector.push(RawCandidate {
                        a,
                        index: idx,
                        lat,
                        lon,
                    });
                }
            }
        }
        GridCoordinates::Spectral { .. } | GridCoordinates::UnsupportedProjection { .. } => {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "nearest_points is not supported for gridType '{}'",
                    grid.grid_type
                ),
            });
        }
    }

    Ok(collector.into_candidates(query_lat, query_lon))
}

/// Decode values at `candidates` using `decode_submessage_sliced_payload` when applicable,
/// falling back to `JumpPlan` (`decode_grib_ranges`) for compressed/bitmap packings.
fn decode_candidate_values(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    plan: Option<&JumpPlan>,
    opts: DecodeOptions,
    candidates: &[NearestCandidate],
) -> Result<(Vec<f64>, NearestDecodeStats), DecodeError> {
    let total_points = grid.number_of_points;
    if candidates.is_empty() {
        return Ok((
            Vec::new(),
            NearestDecodeStats {
                decoded_points: 0,
                total_points,
                used_sliced_payload: false,
                sliced_bytes: 0,
            },
        ));
    }

    let n_cands = candidates.len();
    let mut indexed: Vec<(usize, usize)> = candidates
        .iter()
        .enumerate()
        .map(|(pos, c)| (pos, c.index))
        .collect();
    indexed.sort_unstable_by_key(|&(_, pt)| pt);

    let mut gather_map = vec![0usize; n_cands];
    let mut ranges: Vec<RangeSpec> = Vec::new();
    let mut n_unique = 0usize;
    let mut prev_p: Option<usize> = None;
    for (orig_pos, p) in indexed {
        match prev_p {
            Some(pp) if pp == p => {
                gather_map[orig_pos] = n_unique - 1;
            }
            Some(pp) if pp + 1 == p => {
                ranges.last_mut().expect("non-empty").len += 1;
                gather_map[orig_pos] = n_unique;
                n_unique += 1;
                prev_p = Some(p);
            }
            _ => {
                ranges.push(RangeSpec { start: p, len: 1 });
                gather_map[orig_pos] = n_unique;
                n_unique += 1;
                prev_p = Some(p);
            }
        }
    }

    let mut decoded_unique = vec![0.0_f64; n_unique];
    let phys_ranges = logical_to_physical_ranges(&ranges, grid, opts.apply_alternative_row_scan);
    let mut used_sliced_payload = false;
    let mut sliced_bytes = 0usize;

    if let Some(byte_ranges) = plan_submessage_byte_ranges(data, sub, grid, &phys_ranges)? {
        let data_span = if sub.edition == 1 {
            sub.sections[4]
        } else {
            sub.sections[7]
        };
        let header_span = if sub.edition == 1 {
            sub.sections[4]
        } else {
            sub.sections[5]
        };
        if let (Some(data_sec), Some(hdr_sec)) = (data_span, header_span) {
            let mut slices: Vec<(SubmessageByteRange, &[u8])> =
                Vec::with_capacity(byte_ranges.len());
            let mut valid_bounds = true;
            for &br in &byte_ranges {
                let start = data_sec.offset + br.section7_rel_offset;
                let end = start.saturating_add(br.byte_len);
                if end > data.len() {
                    valid_bounds = false;
                    break;
                }
                sliced_bytes += br.byte_len;
                slices.push((br, &data[start..end]));
            }
            if valid_bounds {
                let sec1 = sub.sections[1].map(|s| s.slice(data));
                let data_hdr = hdr_sec.slice(data);
                let bmp = submessage_bitmap(data, sub)?;
                let mut os = OutputSlice::F64(&mut decoded_unique);
                decode_submessage_sliced_payload_with_bitmap(
                    sub.edition,
                    if sub.edition == 1 { sec1 } else { None },
                    data_hdr,
                    bmp,
                    grid,
                    opts,
                    &slices,
                    &ranges,
                    &mut os,
                )?;
                used_sliced_payload = true;
            }
        }
    }

    if !used_sliced_payload {
        let mut os = OutputSlice::F64(&mut decoded_unique);
        decode_grib_ranges(data, sub, grid, plan, opts, &ranges, &mut os)?;
    }

    let values = gather_map.into_iter().map(|u| decoded_unique[u]).collect();
    Ok((
        values,
        NearestDecodeStats {
            decoded_points: n_unique,
            total_points,
            used_sliced_payload,
            sliced_bytes,
        },
    ))
}

/// Find the `k` nearest grid points to `(query_lat, query_lon)` in one GRIB1/GRIB2 submessage,
/// using partial range decoding (`decode_submessage_sliced_payload` / `JumpPlan`), and return
/// both the points and partial-decode telemetry.
pub fn nearest_points_with_stats(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    plan: Option<&JumpPlan>,
    query_lat: f64,
    query_lon: f64,
    k: usize,
    lsm: LsmConstraint<'_>,
) -> Result<(Vec<NearestPoint>, NearestDecodeStats), DecodeError> {
    validate_query(query_lat, query_lon, k)?;
    let n_points = grid.number_of_points;
    if n_points == 0 {
        return Ok((
            Vec::new(),
            NearestDecodeStats {
                decoded_points: 0,
                total_points: 0,
                used_sliced_payload: false,
                sliced_bytes: 0,
            },
        ));
    }

    let opts = DecodeOptions {
        missing_value: f64::NAN,
        apply_alternative_row_scan: true,
    };

    match lsm {
        LsmConstraint::None => {
            let cands = find_nearest_candidates(grid, query_lat, query_lon, k, None)?;
            let (vals, stats) = decode_candidate_values(data, sub, grid, plan, opts, &cands)?;
            let pts = cands
                .into_iter()
                .zip(vals)
                .map(|(c, v)| NearestPoint {
                    index: c.index,
                    lat: c.lat,
                    lon: c.lon,
                    value: v,
                    distance_km: c.distance_km,
                    bearing_deg: c.bearing_deg,
                })
                .collect();
            Ok((pts, stats))
        }
        LsmConstraint::Mask(mask) => {
            let cands = find_nearest_candidates(grid, query_lat, query_lon, k, Some(mask))?;
            let (vals, stats) = decode_candidate_values(data, sub, grid, plan, opts, &cands)?;
            let pts = cands
                .into_iter()
                .zip(vals)
                .map(|(c, v)| NearestPoint {
                    index: c.index,
                    lat: c.lat,
                    lon: c.lon,
                    value: v,
                    distance_km: c.distance_km,
                    bearing_deg: c.bearing_deg,
                })
                .collect();
            Ok((pts, stats))
        }
        LsmConstraint::SelfValues { threshold } => {
            let target_k = k.min(n_points);
            let mut batch_limit = (target_k.saturating_mul(8)).max(32).min(n_points);
            let mut checked = 0usize;
            let mut results: Vec<NearestPoint> = Vec::with_capacity(target_k);
            let mut total_decoded = 0usize;
            let mut total_sliced_bytes = 0usize;
            let mut all_sliced = true;

            loop {
                let cands = find_nearest_candidates(grid, query_lat, query_lon, batch_limit, None)?;
                if checked < cands.len() {
                    let slice = &cands[checked..];
                    let (vals, stats) =
                        decode_candidate_values(data, sub, grid, plan, opts, slice)?;
                    total_decoded += stats.decoded_points;
                    total_sliced_bytes += stats.sliced_bytes;
                    all_sliced &= stats.used_sliced_payload;
                    for (c, v) in slice.iter().zip(vals) {
                        if v.is_finite() && v >= threshold {
                            results.push(NearestPoint {
                                index: c.index,
                                lat: c.lat,
                                lon: c.lon,
                                value: v,
                                distance_km: c.distance_km,
                                bearing_deg: c.bearing_deg,
                            });
                            if results.len() == target_k {
                                break;
                            }
                        }
                    }
                    checked = cands.len();
                }

                if results.len() >= target_k || batch_limit >= n_points {
                    break;
                }
                batch_limit = batch_limit.saturating_mul(4).min(n_points);
            }

            let stats = NearestDecodeStats {
                decoded_points: total_decoded,
                total_points: n_points,
                used_sliced_payload: all_sliced && total_decoded > 0,
                sliced_bytes: total_sliced_bytes,
            };
            Ok((results, stats))
        }
    }
}

/// Find the `k` nearest grid points to `(query_lat, query_lon)` in one GRIB1/GRIB2 submessage
/// using partial range decoding (`decode_submessage_sliced_payload` / `JumpPlan`).
pub fn nearest_points(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    plan: Option<&JumpPlan>,
    query_lat: f64,
    query_lon: f64,
    k: usize,
    lsm: LsmConstraint<'_>,
) -> Result<Vec<NearestPoint>, DecodeError> {
    let (pts, _) = nearest_points_with_stats(data, sub, grid, plan, query_lat, query_lon, k, lsm)?;
    Ok(pts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::build_jump_plan;
    use crate::encode::{
        encode_grib2_message, Grib2EncodeSpec, GridSpec, InputValues, PackingSpec,
    };
    use crate::header::{extract_submessage_grid, scan_bytes};

    fn make_reg_ll_bytes(
        ni: usize,
        nj: usize,
        lat1: f64,
        lat2: f64,
        lon1: f64,
        lon2: f64,
        packing: PackingSpec,
        values: &[f64],
    ) -> Vec<u8> {
        let di = if ni > 1 {
            let span = if lon2 >= lon1 {
                lon2 - lon1
            } else {
                lon2 + 360.0 - lon1
            };
            span / ((ni - 1) as f64)
        } else {
            0.0
        };
        let dj = if nj > 1 {
            (lat1 - lat2).abs() / ((nj - 1) as f64)
        } else {
            0.0
        };
        let spec = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: ni as u32,
                nj: nj as u32,
                lat_first: lat1,
                lat_last: lat2,
                lon_first: lon1,
                lon_last: lon2,
                di: Some(di),
                dj: Some(dj),
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib2EncodeSpec::default()
        };
        encode_grib2_message(InputValues::F64(values), &spec, packing)
            .expect("encode should succeed")
    }

    #[test]
    fn nearest_regular_ll_partial_decode_and_lon_wrap() {
        let ni = 72;
        let nj = 37;
        let vals: Vec<f64> = (0..(ni * nj)).map(|i| 250.0 + (i as f64) * 0.1).collect();
        let bytes = make_reg_ll_bytes(
            ni,
            nj,
            90.0,
            -90.0,
            0.0,
            355.0,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 1,
            },
            &vals,
        );
        let subs = scan_bytes(&bytes);
        let sub = &subs[0];
        let grid = extract_submessage_grid(&bytes, sub);
        let plan = build_jump_plan(&bytes, sub, &grid).expect("jump plan");

        // Query (-10 deg lon wraps to 350 deg -> i=70; lat=12 -> closest lat=10 -> j=16)
        let (pts, stats) = nearest_points_with_stats(
            &bytes,
            sub,
            &grid,
            Some(&plan),
            12.0,
            -10.0,
            1,
            LsmConstraint::None,
        )
        .expect("nearest ok");
        assert_eq!(pts.len(), 1);
        assert!(stats.used_sliced_payload);
        assert_eq!(stats.decoded_points, 1);
        assert_eq!(stats.total_points, ni * nj);
        assert!(stats.sliced_bytes < 16);
        assert_eq!(pts[0].index, 16 * ni + 70);
        assert!((pts[0].lat - 10.0).abs() < 1e-9);
        assert!((pts[0].lon - 350.0).abs() < 1e-9);
        assert!((pts[0].value - vals[pts[0].index]).abs() < 0.1);
        assert!(pts[0].bearing_deg >= 0.0 && pts[0].bearing_deg < 360.0);

        // k=4 sorted ascending by distance
        let (pts4, stats4) = nearest_points_with_stats(
            &bytes,
            sub,
            &grid,
            Some(&plan),
            12.0,
            -10.0,
            4,
            LsmConstraint::None,
        )
        .expect("nearest k=4 ok");
        assert_eq!(pts4.len(), 4);
        assert_eq!(pts4[0].index, pts[0].index);
        assert!(stats4.decoded_points <= 4);
        for w in pts4.windows(2) {
            assert!(w[0].distance_km <= w[1].distance_km + 1e-12);
        }
    }

    #[test]
    fn nearest_ccsds_uses_jump_plan_partial_decode_and_lsm_mask() {
        let ni = 36;
        let nj = 19;
        let mut vals: Vec<f64> = vec![0.0; ni * nj];
        // Mark only a single point near (lat=20, lon=30) -> j=7, i=3 as land (1.0)
        let land_idx = 7 * ni + 3;
        vals[land_idx] = 1.0;

        let bytes = make_reg_ll_bytes(
            ni,
            nj,
            90.0,
            -90.0,
            0.0,
            350.0,
            PackingSpec::Ccsds {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                block_size: 32,
                rsi: 64,
                flags: 0x0e,
            },
            &vals,
        );
        let subs = scan_bytes(&bytes);
        let sub = &subs[0];
        let grid = extract_submessage_grid(&bytes, sub);
        let plan = build_jump_plan(&bytes, sub, &grid).expect("ccsds plan");

        let (pts, stats) = nearest_points_with_stats(
            &bytes,
            sub,
            &grid,
            Some(&plan),
            -80.0,
            180.0,
            1,
            LsmConstraint::SelfValues { threshold: 0.5 },
        )
        .expect("self lsm ok");
        assert_eq!(pts.len(), 1);
        assert_eq!(pts[0].index, land_idx);
        assert!((pts[0].value - 1.0).abs() < 1e-6);
        assert!(!stats.used_sliced_payload);

        let mut mask = vec![false; ni * nj];
        mask[2 * ni + 1] = true;
        let (masked, stats_m) = nearest_points_with_stats(
            &bytes,
            sub,
            &grid,
            Some(&plan),
            -80.0,
            180.0,
            1,
            LsmConstraint::Mask(&mask),
        )
        .expect("mask ok");
        assert_eq!(masked.len(), 1);
        assert_eq!(masked[0].index, 2 * ni + 1);
        assert_eq!(stats_m.decoded_points, 1);
    }

    #[test]
    fn nearest_healpix_and_reduced_gg_candidates() {
        // HEALPix ring nside=4 (192 pts)
        let hp_grid = GridInfo {
            grid_type: "healpix".to_string(),
            number_of_points: 12 * 4 * 4,
            n: Some(4),
            lon_first: Some(45.0),
            ordering_convention: Some("ring".to_string()),
            ..GridInfo::default()
        };
        let hp_cands = find_nearest_candidates(&hp_grid, 15.0, -30.0, 4, None).expect("hp cands");
        assert_eq!(hp_cands.len(), 4);
        for w in hp_cands.windows(2) {
            assert!(w[0].distance_km <= w[1].distance_km + 1e-12);
        }

        // Cross-check fast HEALPix path against explicit brute-force build_grid_coordinates
        let coords = build_grid_coordinates(&hp_grid).expect("hp coords");
        let (lats, lons) = match coords {
            GridCoordinates::Reduced1D {
                latitudes,
                longitudes,
            } => (latitudes, longitudes),
            _ => unreachable!(),
        };
        let (best_idx, _) = lats
            .iter()
            .zip(lons.iter())
            .enumerate()
            .min_by(|(_, (la, loa)), (_, (lb, lob))| {
                let da = haversine_distance_km(15.0, -30.0, **la, **loa);
                let db = haversine_distance_km(15.0, -30.0, **lb, **lob);
                da.total_cmp(&db)
            })
            .unwrap();
        assert_eq!(hp_cands[0].index, best_idx);
    }

    #[test]
    fn nearest_bitmapped_simple_partial_decode_parity() {
        use crate::decode::decode_submessage;

        let ni = 36;
        let nj = 19;
        let mut vals: Vec<f64> = (0..(ni * nj)).map(|i| 250.0 + (i as f64) * 0.25).collect();
        // Inject missing points before and at candidate targets to exercise bitmap rank slicing.
        for idx in (0..vals.len()).step_by(7) {
            vals[idx] = f64::NAN;
        }
        // Target (lat=20, lon=250 -> j=7, i=25 -> idx=277, finite; neighbor 273 is NaN)
        let target_nan_idx = 11 * ni + 25; // (lat=0, lon=250 -> 421); make sure some missing exist
        vals[target_nan_idx] = f64::NAN;

        let bytes = make_reg_ll_bytes(
            ni,
            nj,
            90.0,
            -90.0,
            0.0,
            350.0,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 1,
            },
            &vals,
        );
        let subs = scan_bytes(&bytes);
        let sub = &subs[0];
        let grid = extract_submessage_grid(&bytes, sub);

        let mut full = vec![0.0_f64; grid.number_of_points];
        decode_submessage(
            &bytes,
            sub,
            &grid,
            DecodeOptions::default(),
            &mut OutputSlice::F64(&mut full),
        )
        .expect("full decode ok");

        // 1. Finite nearest points (with preceding NaNs compressing bitmap offsets)
        let (pts, stats) = nearest_points_with_stats(
            &bytes,
            sub,
            &grid,
            None,
            25.0,
            -110.0,
            4,
            LsmConstraint::None,
        )
        .expect("bitmapped nearest ok");
        assert!(stats.used_sliced_payload);
        assert_eq!(pts.len(), 4);
        for p in &pts {
            let expected = full[p.index];
            if expected.is_nan() {
                assert!(p.value.is_nan(), "expected NaN at idx {}", p.index);
            } else {
                assert_eq!(p.value.to_bits(), expected.to_bits());
            }
        }

        // 2. Query directly hitting an explicitly masked (NaN) grid point
        let (pts_nan, stats_nan) = nearest_points_with_stats(
            &bytes,
            sub,
            &grid,
            None,
            -20.0,
            -110.0,
            2,
            LsmConstraint::None,
        )
        .expect("bitmapped NaN target ok");
        assert!(stats_nan.used_sliced_payload);
        assert_eq!(pts_nan[0].index, target_nan_idx);
        assert!(pts_nan[0].value.is_nan());
        assert_eq!(pts_nan[1].value.to_bits(), full[pts_nan[1].index].to_bits());
    }
}
