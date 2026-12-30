//! Pure-Rust Polytope-style geographic polygon, bounding-box, and native sparse
//! grid-index planning (`regular_ll`, `regular_gg`, `reduced_gg`, `HEALPix` ring/nested)
//! feeding directly into [`JumpPlan`] / [`decode_grib_ranges`] without expanding full global arrays.

use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use crate::bitstream::OutputSliceElement;
use crate::decode::{
    decode_grib_ranges, get_or_build_jump_plan, DecodeOptions, JumpPlan, RangeSpec,
};
use crate::error::DecodeError;
use crate::grid::{
    binary_search_descending_floor, build_grid_coordinates, build_regular_gg_1d,
    build_regular_ll_1d, gaussian_latitudes, is_gaussian_global, normalise_longitude,
    reduced_row_subarea, GridCoordinates, GridInfo,
};
use crate::header::{GribFile, SubmessageMeta};
use crate::healpix::{build_ring_table, nested_ix_iy_latlon, wrap_lon_360, JRLL};

const COORD_EPS: f64 = 1.0e-9;
pub(crate) const MAX_HEALPIX_NSIDE: u32 = 1 << 20;

/// Polar-encirclement resolution policy for polygons whose unwrapped longitudes wind by `±360°`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PoleMode {
    /// Automatically choose the encircled pole from mean vertex latitude (`>= 0` North, `< 0` South).
    #[default]
    Auto,
    /// Force North Pole (`+90°`) encirclement.
    North,
    /// Force South Pole (`-90°`) encirclement.
    South,
}

#[derive(Debug, Clone, Copy)]
struct Edge {
    lon0: f64,
    lat0: f64,
    lon1: f64,
    lat1: f64,
}

/// Geographic polygon with automatic antimeridian unwrapping and polar-encirclement support.
#[derive(Debug, Clone)]
pub struct GeoPolygon {
    edges: Vec<Edge>,
    lat_min: f64,
    lat_max: f64,
    edge_lat_min: f64,
    edge_lat_max: f64,
    is_polar: bool,
    pole_is_north: bool,
    wrapped_lon_bounds: Vec<(f64, f64)>,
}

#[inline]
fn wrap_180(d: f64) -> f64 {
    let mut x = d.rem_euclid(360.0);
    if x > 180.0 {
        x -= 360.0;
    }
    x
}

#[inline]
fn unwrap_lon_step(raw_diff: f64) -> f64 {
    // Preserve explicit ±180° edge sign; only wrap jumps strictly wider than 180°.
    if raw_diff.abs() <= 180.0 {
        raw_diff
    } else {
        wrap_180(raw_diff)
    }
}

#[inline]
fn wrap_lon_360_clean(lon: f64) -> f64 {
    let mut l = lon.rem_euclid(360.0);
    if l >= 360.0 - 1.0e-12 {
        l = 0.0;
    }
    if l == -0.0 {
        0.0
    } else {
        l
    }
}

fn coalesce_lon_intervals(intervals: &mut Vec<(f64, f64)>) {
    if intervals.is_empty() {
        return;
    }
    for iv in intervals.iter_mut() {
        iv.0 = iv.0.clamp(0.0, 360.0);
        iv.1 = iv.1.clamp(0.0, 360.0);
        if iv.0 > iv.1 {
            std::mem::swap(&mut iv.0, &mut iv.1);
        }
    }
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut write = 0usize;
    for i in 1..intervals.len() {
        let cur = intervals[i];
        if cur.0 <= intervals[write].1 + 1.0e-12 {
            if cur.1 > intervals[write].1 {
                intervals[write].1 = cur.1;
            }
        } else {
            write += 1;
            intervals[write] = cur;
        }
    }
    intervals.truncate(write + 1);
}

fn push_wrapped_lon_span(out: &mut Vec<(f64, f64)>, a: f64, b: f64) {
    let lo = a.min(b);
    let hi = a.max(b);
    let span = hi - lo;
    if span >= 360.0 - 1.0e-12 {
        out.push((0.0, 360.0));
        return;
    }
    let a_mod = wrap_lon_360_clean(lo);
    let end = a_mod + span;
    if end <= 360.0 + 1.0e-12 {
        out.push((a_mod, end.min(360.0)));
    } else {
        out.push((a_mod, 360.0));
        out.push((0.0, (end - 360.0).min(360.0)));
    }
}

#[inline]
fn lon_in_intervals(lon_deg: f64, intervals: &[(f64, f64)]) -> bool {
    let l = wrap_lon_360_clean(lon_deg);
    for &(a, b) in intervals {
        if (l >= a - COORD_EPS && l <= b + COORD_EPS)
            || (l <= COORD_EPS && b >= 360.0 - COORD_EPS)
            || (l >= 360.0 - COORD_EPS && a <= COORD_EPS)
        {
            return true;
        }
    }
    false
}

#[inline]
fn intervals_overlap(lhs: &[(f64, f64)], rhs: &[(f64, f64)], eps: f64) -> bool {
    for &(a0, a1) in lhs {
        for &(b0, b1) in rhs {
            if a0 <= b1 + eps && b0 <= a1 + eps {
                return true;
            }
        }
    }
    false
}

#[inline]
fn point_to_segment_dist_sq(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = bx - ax;
    let dy = by - ay;
    let len_sq = dx * dx + dy * dy;
    if len_sq == 0.0 {
        let ex = px - ax;
        let ey = py - ay;
        return ex * ex + ey * ey;
    }
    let t = ((px - ax) * dx + (py - ay) * dy) / len_sq;
    let tc = t.clamp(0.0, 1.0);
    let cx = ax + tc * dx;
    let cy = ay + tc * dy;
    let ex = px - cx;
    let ey = py - cy;
    ex * ex + ey * ey
}

impl GeoPolygon {
    /// Construct a [`GeoPolygon`] from `(lat_deg, lon_deg)` vertices using [`PoleMode::Auto`].
    pub fn new(vertices: &[(f64, f64)]) -> Result<Self, DecodeError> {
        Self::new_with_pole(vertices, PoleMode::Auto)
    }

    /// Construct a [`GeoPolygon`] from `(lat_deg, lon_deg)` vertices with an explicit [`PoleMode`].
    pub fn new_with_pole(vertices: &[(f64, f64)], pole: PoleMode) -> Result<Self, DecodeError> {
        if vertices.len() < 3 {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "polygon must have at least 3 vertices, got {}",
                    vertices.len()
                ),
            });
        }
        for (idx, &(lat, lon)) in vertices.iter().enumerate() {
            if !lat.is_finite() || !lon.is_finite() {
                return Err(DecodeError::InvalidData {
                    msg: format!("polygon vertex {idx} has non-finite coordinate ({lat}, {lon})"),
                });
            }
            if !(-90.0001..=90.0001).contains(&lat) {
                return Err(DecodeError::InvalidData {
                    msg: format!("polygon vertex {idx} latitude {lat} out of [-90, 90]"),
                });
            }
        }

        // Strip redundant closing vertex if first == last (modulo 360 in lon).
        let mut ring: Vec<(f64, f64)> = vertices.to_vec();
        if ring.len() > 3 {
            let (lat0, lon0) = ring[0];
            let (lat_n, lon_n) = ring[ring.len() - 1];
            if (lat0 - lat_n).abs() <= 1.0e-12 && wrap_180(lon_n - lon0).abs() <= 1.0e-12 {
                ring.pop();
            }
        }
        if ring.len() < 3 {
            return Err(DecodeError::InvalidData {
                msg: "polygon must have at least 3 distinct vertices".to_string(),
            });
        }

        // Unwrap longitudes sequentially via shortest arc along the ring.
        let n = ring.len();
        let mut ulons = Vec::with_capacity(n + 1);
        let mut lats = Vec::with_capacity(n + 1);
        ulons.push(ring[0].1);
        lats.push(ring[0].0.clamp(-90.0, 90.0));
        for k in 1..n {
            let prev_raw = ring[k - 1].1;
            let cur_raw = ring[k].1;
            let d = unwrap_lon_step(cur_raw - prev_raw);
            ulons.push(ulons[k - 1] + d);
            lats.push(ring[k].0.clamp(-90.0, 90.0));
        }
        let d_close = unwrap_lon_step(ring[0].1 - ring[n - 1].1);
        let mut lon_end = ulons[n - 1] + d_close;
        let total_dlon = lon_end - ulons[0];
        let winding = (total_dlon / 360.0).round() as i32;
        let is_polar = winding != 0;
        if !is_polar {
            lon_end = ulons[0];
        }
        ulons.push(lon_end);
        lats.push(lats[0]);

        let mut edges = Vec::with_capacity(n);
        let mut edge_lat_min = f64::INFINITY;
        let mut edge_lat_max = f64::NEG_INFINITY;
        let mut u_lon_min = f64::INFINITY;
        let mut u_lon_max = f64::NEG_INFINITY;
        let mut lat_sum = 0.0_f64;

        for k in 0..n {
            lat_sum += lats[k];
            let e = Edge {
                lon0: ulons[k],
                lat0: lats[k],
                lon1: ulons[k + 1],
                lat1: lats[k + 1],
            };
            edge_lat_min = edge_lat_min.min(e.lat0.min(e.lat1));
            edge_lat_max = edge_lat_max.max(e.lat0.max(e.lat1));
            u_lon_min = u_lon_min.min(e.lon0.min(e.lon1));
            u_lon_max = u_lon_max.max(e.lon0.max(e.lon1));
            edges.push(e);
        }

        let mean_lat = lat_sum / (n as f64);
        let pole_is_north = match pole {
            PoleMode::Auto => mean_lat >= 0.0,
            PoleMode::North => true,
            PoleMode::South => false,
        };

        let (lat_min, lat_max) = if is_polar {
            if pole_is_north {
                (edge_lat_min, 90.0)
            } else {
                (-90.0, edge_lat_max)
            }
        } else {
            (edge_lat_min, edge_lat_max)
        };

        let mut wrapped_lon_bounds = Vec::new();
        if is_polar {
            wrapped_lon_bounds.push((0.0, 360.0));
        } else {
            push_wrapped_lon_span(&mut wrapped_lon_bounds, u_lon_min, u_lon_max);
            coalesce_lon_intervals(&mut wrapped_lon_bounds);
        }

        Ok(Self {
            edges,
            lat_min,
            lat_max,
            edge_lat_min,
            edge_lat_max,
            is_polar,
            pole_is_north,
            wrapped_lon_bounds,
        })
    }

    /// Whether the polygon encircles a geographic pole (`|winding| >= 1`).
    #[inline]
    pub fn is_polar(&self) -> bool {
        self.is_polar
    }

    /// Latitude bounding interval `(lat_min, lat_max)` in degrees.
    #[inline]
    pub fn lat_bounds(&self) -> (f64, f64) {
        (self.lat_min, self.lat_max)
    }

    fn polar_meridian_contains_impl(&self, lat: f64, lon_deg: f64, include_boundary: bool) -> bool {
        let lon_q = wrap_lon_360_clean(lon_deg);
        let mut crossings = 0usize;
        for e in &self.edges {
            let e_min = e.lon0.min(e.lon1);
            let e_max = e.lon0.max(e.lon1);
            let m_lo = ((e_min - COORD_EPS - lon_q) / 360.0).floor() as i32;
            let m_hi = ((e_max + COORD_EPS - lon_q) / 360.0).ceil() as i32;
            for m in m_lo..=m_hi {
                let x_q = lon_q + (m as f64) * 360.0;
                if include_boundary
                    && point_to_segment_dist_sq(x_q, lat, e.lon0, e.lat0, e.lon1, e.lat1)
                        <= COORD_EPS * COORD_EPS
                {
                    return true;
                }
                if (e.lon0 > x_q) != (e.lon1 > x_q) {
                    let t = (x_q - e.lon0) / (e.lon1 - e.lon0);
                    let y_cross = e.lat0 + t * (e.lat1 - e.lat0);
                    if self.pole_is_north {
                        if y_cross > lat {
                            crossings += 1;
                        }
                    } else if y_cross < lat {
                        crossings += 1;
                    }
                }
            }
        }
        (crossings & 1) == 0
    }

    fn largest_uncovered_circle_lon(
        intervals: &[(f64, f64)],
        avoid_lon: Option<f64>,
    ) -> Option<f64> {
        let mut blocked: Vec<(f64, f64)> = intervals.to_vec();
        if let Some(lon) = avoid_lon {
            push_wrapped_lon_span(&mut blocked, lon - 1.0e-7, lon + 1.0e-7);
        }
        coalesce_lon_intervals(&mut blocked);
        if blocked.is_empty() {
            return Some(180.0);
        }
        let mut best_width = 0.0_f64;
        let mut best_mid = 0.0_f64;
        for i in 0..blocked.len() {
            let ga = blocked[i].1;
            let gb = if i + 1 < blocked.len() {
                blocked[i + 1].0
            } else {
                blocked[0].0 + 360.0
            };
            let w = gb - ga;
            if w > best_width {
                best_width = w;
                best_mid = wrap_lon_360_clean(0.5 * (ga + gb));
            }
        }
        (best_width > 4.0 * COORD_EPS).then_some(best_mid)
    }

    fn largest_uncovered_arc_lon(a: f64, b: f64, intervals: &[(f64, f64)]) -> Option<f64> {
        let mut cur = a;
        let mut best_width = 0.0_f64;
        let mut best_mid = 0.0_f64;
        for shift in [0.0_f64, 360.0_f64] {
            for &(lo0, hi0) in intervals {
                let lo = lo0 + shift;
                let hi = hi0 + shift;
                if hi <= cur {
                    continue;
                }
                if lo >= b {
                    break;
                }
                if lo > cur {
                    let w = lo - cur;
                    if w > best_width {
                        best_width = w;
                        best_mid = wrap_lon_360_clean(0.5 * (cur + lo));
                    }
                }
                cur = cur.max(hi);
                if cur >= b {
                    break;
                }
            }
            if cur >= b {
                break;
            }
        }
        if cur < b {
            let w = b - cur;
            if w > best_width {
                best_width = w;
                best_mid = wrap_lon_360_clean(0.5 * (cur + b));
            }
        }
        (best_width > 4.0 * COORD_EPS).then_some(best_mid)
    }

    /// Compute sorted, coalesced longitude intervals in `[0.0, 360.0]` at latitude `lat`
    /// lying inside (or on the boundary of) this polygon, appending them into `out`.
    pub fn lon_intervals_at_lat_into(&self, lat: f64, out: &mut Vec<(f64, f64)>) {
        out.clear();
        if lat < self.lat_min - COORD_EPS || lat > self.lat_max + COORD_EPS {
            return;
        }
        if self.is_polar {
            if self.pole_is_north && lat > self.edge_lat_max + COORD_EPS {
                out.push((0.0, 360.0));
                return;
            }
            if !self.pole_is_north && lat < self.edge_lat_min - COORD_EPS {
                out.push((0.0, 360.0));
                return;
            }
        }

        let mut crossings: Vec<f64> = Vec::new();
        for e in &self.edges {
            if (e.lat0 - lat).abs() <= COORD_EPS && (e.lat1 - lat).abs() <= COORD_EPS {
                push_wrapped_lon_span(out, e.lon0, e.lon1);
            } else if (e.lat0 - lat).abs() <= COORD_EPS {
                let x = wrap_lon_360_clean(e.lon0);
                out.push((x, x));
            } else if (e.lat1 - lat).abs() <= COORD_EPS {
                let x = wrap_lon_360_clean(e.lon1);
                out.push((x, x));
            }
            if (e.lat0 > lat) != (e.lat1 > lat) {
                let t = (lat - e.lat0) / (e.lat1 - e.lat0);
                let x = e.lon0 + t * (e.lon1 - e.lon0);
                crossings.push(x);
            }
        }

        if !self.is_polar {
            if !crossings.is_empty() {
                crossings.sort_by(|a, b| a.total_cmp(b));
                for pair in crossings.chunks_exact(2) {
                    push_wrapped_lon_span(out, pair[0], pair[1]);
                }
            }
            coalesce_lon_intervals(out);
            return;
        }

        // Polar-encircling curve: crossings wrapped to [0, 360) partition the circle into arcs.
        for x in &mut crossings {
            *x = wrap_lon_360_clean(*x);
        }
        crossings.sort_by(|a, b| a.total_cmp(b));
        coalesce_lon_intervals(out);

        if crossings.is_empty() {
            if let Some(probe_lon) = Self::largest_uncovered_circle_lon(out, None) {
                if self.polar_meridian_contains_impl(lat, probe_lon, false) {
                    out.push((0.0, 360.0));
                }
            }
            coalesce_lon_intervals(out);
            return;
        }

        let m = crossings.len();
        // Find a non-degenerate arc outside existing boundary intervals to anchor parity
        // via strict-interior meridian ray-cast to the pole.
        let mut anchor_idx = None;
        let mut anchor_lon = 0.0_f64;
        for k in 0..m {
            let a = crossings[k];
            let b = if k + 1 < m {
                crossings[k + 1]
            } else {
                crossings[0] + 360.0
            };
            if b - a > 1.0e-7 {
                if let Some(mid) = Self::largest_uncovered_arc_lon(a, b, out) {
                    anchor_idx = Some(k);
                    anchor_lon = mid;
                    break;
                }
            }
        }
        if let Some(k0) = anchor_idx {
            let anchor_inside = self.polar_meridian_contains_impl(lat, anchor_lon, false);
            for k in 0..m {
                let is_inside = if (k ^ k0) & 1 == 0 {
                    anchor_inside
                } else {
                    !anchor_inside
                };
                if !is_inside {
                    continue;
                }
                let a = crossings[k];
                let b = if k + 1 < m {
                    crossings[k + 1]
                } else {
                    crossings[0] + 360.0
                };
                if b <= 360.0 {
                    out.push((a, b));
                } else {
                    out.push((a, 360.0));
                    out.push((0.0, b - 360.0));
                }
            }
        } else if let Some(probe_lon) = Self::largest_uncovered_circle_lon(out, Some(crossings[0]))
        {
            if self.polar_meridian_contains_impl(lat, probe_lon, false) {
                out.push((0.0, 360.0));
            }
        }

        coalesce_lon_intervals(out);
    }

    /// Return sorted, coalesced longitude intervals in `[0.0, 360.0]` at latitude `lat`.
    pub fn lon_intervals_at_lat(&self, lat: f64) -> Vec<(f64, f64)> {
        let mut out = Vec::new();
        self.lon_intervals_at_lat_into(lat, &mut out);
        out
    }

    /// Test whether `(lat, lon)` lies inside or on the boundary of this polygon.
    #[inline]
    pub fn contains_point(&self, lat: f64, lon: f64) -> bool {
        let mut buf = Vec::with_capacity(8);
        self.contains_point_with_scratch(lat, lon, &mut buf)
    }

    #[inline]
    fn contains_point_with_scratch(
        &self,
        lat: f64,
        lon: f64,
        scratch: &mut Vec<(f64, f64)>,
    ) -> bool {
        if lat < self.lat_min - COORD_EPS || lat > self.lat_max + COORD_EPS {
            return false;
        }
        self.lon_intervals_at_lat_into(lat, scratch);
        lon_in_intervals(lon, scratch)
    }

    fn any_edge_overlaps_box(&self, lat_lo: f64, lat_hi: f64, lon_boxes: &[(f64, f64)]) -> bool {
        let mut edge_lons = Vec::with_capacity(2);
        for e in &self.edges {
            let e_lat_lo = e.lat0.min(e.lat1);
            let e_lat_hi = e.lat0.max(e.lat1);
            if e_lat_hi < lat_lo - COORD_EPS || e_lat_lo > lat_hi + COORD_EPS {
                continue;
            }
            edge_lons.clear();
            push_wrapped_lon_span(&mut edge_lons, e.lon0, e.lon1);
            coalesce_lon_intervals(&mut edge_lons);
            if intervals_overlap(&edge_lons, lon_boxes, COORD_EPS) {
                return true;
            }
        }
        false
    }
}

/// Planned sparse grid extraction: coalesced [`RangeSpec`] runs plus selected coordinates.
#[derive(Debug, Clone)]
pub struct PolygonPlan {
    pub ranges: Vec<RangeSpec>,
    pub latitudes: Vec<f64>,
    pub longitudes: Vec<f64>,
    pub total_points: usize,
}

/// Sort and coalesce overlapping or adjacent [`RangeSpec`] runs in-place.
pub fn coalesce_range_specs(ranges: &mut Vec<RangeSpec>) {
    ranges.retain(|r| r.len > 0);
    if ranges.is_empty() {
        return;
    }
    ranges.sort_unstable_by_key(|r| r.start);
    let mut write = 0usize;
    for i in 1..ranges.len() {
        let cur = ranges[i];
        let prev_end = ranges[write].start.saturating_add(ranges[write].len);
        if cur.start <= prev_end {
            let cur_end = cur.start.saturating_add(cur.len);
            if cur_end > prev_end {
                ranges[write].len = cur_end - ranges[write].start;
            }
        } else {
            write += 1;
            ranges[write] = cur;
        }
    }
    ranges.truncate(write + 1);
}

/// Sort, deduplicate, and coalesce point indices into contiguous [`RangeSpec`] runs,
/// returning `(ranges, gather_map, unique_count)`.
///
/// `gather_map[orig_pos]` maps each input position to its index inside the concatenated
/// decoded output of `ranges` (whose total length is `unique_count`).
pub fn coalesce_point_indices<I>(pts: I) -> (Vec<RangeSpec>, Vec<usize>, usize)
where
    I: IntoIterator<Item = usize>,
{
    let mut indexed: Vec<(usize, usize)> = pts.into_iter().enumerate().collect();
    let n_pts = indexed.len();
    indexed.sort_unstable_by_key(|&(_, p)| p);
    let mut gather_map = vec![0usize; n_pts];
    let mut ranges: Vec<RangeSpec> = Vec::new();
    let mut n_unique = 0usize;
    let mut prev_p: Option<usize> = None;
    for (orig_pos, p) in indexed {
        match prev_p {
            Some(pp) if pp == p => {
                gather_map[orig_pos] = n_unique.saturating_sub(1);
            }
            Some(pp) if pp.checked_add(1) == Some(p) => {
                if let Some(last) = ranges.last_mut() {
                    last.len += 1;
                } else {
                    ranges.push(RangeSpec { start: p, len: 1 });
                }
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
    (ranges, gather_map, n_unique)
}

#[inline]
fn push_coalesced_range(ranges: &mut Vec<RangeSpec>, start: usize, len: usize) {
    if len == 0 {
        return;
    }
    if let Some(last) = ranges.last_mut() {
        if last.start + last.len == start {
            last.len += len;
            return;
        }
    }
    ranges.push(RangeSpec { start, len });
}

fn push_point_index(ranges: &mut Vec<RangeSpec>, idx: usize) {
    push_coalesced_range(ranges, idx, 1);
}

fn plan_intervals_regular_1d(
    grid: &GridInfo,
    lats_1d: &[f64],
    lons_1d: &[f64],
    lat_min: f64,
    lat_max: f64,
    include_coords: bool,
    mut intervals_for_lat: impl FnMut(f64, &mut Vec<(f64, f64)>),
) -> PolygonPlan {
    let nj = lats_1d.len();
    let ni = lons_1d.len();
    let mut ranges = Vec::new();
    let mut out_lats = Vec::new();
    let mut out_lons = Vec::new();
    let mut total_points = 0usize;
    let mut iv_buf = Vec::with_capacity(8);

    if !grid.j_points_are_consecutive {
        for (j, &lat_j) in lats_1d.iter().enumerate() {
            if lat_j < lat_min - COORD_EPS || lat_j > lat_max + COORD_EPS {
                continue;
            }
            intervals_for_lat(lat_j, &mut iv_buf);
            if iv_buf.is_empty() {
                continue;
            }
            let row_off = j * ni;
            let mut run_start: Option<usize> = None;
            for (i, &lon_i) in lons_1d.iter().enumerate() {
                if lon_in_intervals(lon_i, &iv_buf) {
                    if run_start.is_none() {
                        run_start = Some(i);
                    }
                    total_points += 1;
                    if include_coords {
                        out_lats.push(lat_j);
                        out_lons.push(lon_i);
                    }
                } else if let Some(s) = run_start.take() {
                    push_coalesced_range(&mut ranges, row_off + s, i - s);
                }
            }
            if let Some(s) = run_start {
                push_coalesced_range(&mut ranges, row_off + s, ni - s);
            }
        }
    } else {
        let mut pts: Vec<(usize, f64, f64)> = Vec::new();
        for (j, &lat_j) in lats_1d.iter().enumerate() {
            if lat_j < lat_min - COORD_EPS || lat_j > lat_max + COORD_EPS {
                continue;
            }
            intervals_for_lat(lat_j, &mut iv_buf);
            if iv_buf.is_empty() {
                continue;
            }
            for (i, &lon_i) in lons_1d.iter().enumerate() {
                if lon_in_intervals(lon_i, &iv_buf) {
                    pts.push((i * nj + j, lat_j, lon_i));
                }
            }
        }
        pts.sort_unstable_by_key(|t| t.0);
        total_points = pts.len();
        if include_coords {
            out_lats.reserve(total_points);
            out_lons.reserve(total_points);
        }
        for (idx, lat, lon) in pts {
            push_point_index(&mut ranges, idx);
            if include_coords {
                out_lats.push(lat);
                out_lons.push(lon);
            }
        }
    }

    PolygonPlan {
        ranges,
        latitudes: out_lats,
        longitudes: out_lons,
        total_points,
    }
}

fn plan_intervals_reduced_gg(
    grid: &GridInfo,
    lat_min: f64,
    lat_max: f64,
    include_coords: bool,
    mut intervals_for_lat: impl FnMut(f64, &mut Vec<(f64, f64)>),
) -> Result<PolygonPlan, DecodeError> {
    let trunc = grid.n.ok_or_else(|| DecodeError::InvalidData {
        msg: format!("{} missing N", grid.grid_type),
    })? as usize;
    let pl = grid.pl.as_ref().ok_or_else(|| DecodeError::InvalidData {
        msg: format!("{} missing pl array", grid.grid_type),
    })?;
    let full_lats = gaussian_latitudes(trunc)?;
    let nv = grid.number_of_points;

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
    let global_total: usize = pl.iter().map(|&c| c as usize).sum();
    let use_global_fast = is_global && pl.len() <= full_lats.len() && global_total == nv;

    let mut ranges = Vec::new();
    let mut out_lats = Vec::new();
    let mut out_lons = Vec::new();
    let mut total_points = 0usize;
    let mut iv_buf = Vec::with_capacity(8);
    let mut row_offset = 0usize;

    if use_global_fast {
        let mut row_selected_idx: Vec<usize> = Vec::new();
        for (j, &row_count_u32) in pl.iter().enumerate() {
            let row_count = row_count_u32 as usize;
            if row_count == 0 {
                continue;
            }
            let lat_j = full_lats[j];
            if lat_j < lat_min - COORD_EPS || lat_j > lat_max + COORD_EPS {
                row_offset += row_count;
                continue;
            }
            intervals_for_lat(lat_j, &mut iv_buf);
            if iv_buf.is_empty() {
                row_offset += row_count;
                continue;
            }
            let rc_f = row_count as f64;
            let dlon = 360.0 / rc_f;
            row_selected_idx.clear();

            for &(a, b) in &iv_buf {
                if b >= 360.0 - COORD_EPS && row_count > 0 && lon_in_intervals(0.0, &iv_buf) {
                    row_selected_idx.push(0);
                }
                let i_lo =
                    (((a - COORD_EPS) / dlon).floor() as isize - 1).clamp(0, row_count as isize);
                let i_hi = (((b + COORD_EPS) / dlon).ceil() as isize + 1)
                    .clamp(-1, row_count as isize - 1);
                if i_lo <= i_hi {
                    for i in (i_lo as usize)..=(i_hi as usize) {
                        let lon_i = (i as f64) * 360.0 / rc_f;
                        if lon_in_intervals(lon_i, &iv_buf) {
                            row_selected_idx.push(i);
                        }
                    }
                }
            }
            row_selected_idx.sort_unstable();
            row_selected_idx.dedup();
            total_points += row_selected_idx.len();
            if include_coords {
                out_lats.reserve(row_selected_idx.len());
                out_lons.reserve(row_selected_idx.len());
            }
            let mut k = 0usize;
            while k < row_selected_idx.len() {
                let s = row_selected_idx[k];
                let mut e = s;
                while k + 1 < row_selected_idx.len() && row_selected_idx[k + 1] == e + 1 {
                    k += 1;
                    e = row_selected_idx[k];
                }
                push_coalesced_range(&mut ranges, row_offset + s, e - s + 1);
                if include_coords {
                    for i in s..=e {
                        out_lats.push(lat_j);
                        out_lons.push((i as f64) * 360.0 / rc_f);
                    }
                }
                k += 1;
            }
            row_offset += row_count;
        }
    } else {
        let start_lat_idx = binary_search_descending_floor(&full_lats, lat_first);
        for (j, &pl_j) in pl.iter().enumerate() {
            if pl_j == 0 {
                continue;
            }
            let delta = 360.0 / (pl_j as f64);
            let (row_count, olon_first) = reduced_row_subarea(pl_j, lon_first, lon_last);
            let lat_j = full_lats.get(start_lat_idx + j).copied().unwrap_or(0.0);
            if lat_j < lat_min - COORD_EPS || lat_j > lat_max + COORD_EPS {
                row_offset += row_count;
                continue;
            }
            intervals_for_lat(lat_j, &mut iv_buf);
            if iv_buf.is_empty() {
                row_offset += row_count;
                continue;
            }
            let mut run_start: Option<usize> = None;
            for i in 0..row_count {
                let lon_i = normalise_longitude(olon_first + (i as f64) * delta);
                if lon_in_intervals(lon_i, &iv_buf) {
                    if run_start.is_none() {
                        run_start = Some(i);
                    }
                    total_points += 1;
                    if include_coords {
                        out_lats.push(lat_j);
                        out_lons.push(lon_i);
                    }
                } else if let Some(s) = run_start.take() {
                    push_coalesced_range(&mut ranges, row_offset + s, i - s);
                }
            }
            if let Some(s) = run_start {
                push_coalesced_range(&mut ranges, row_offset + s, row_count - s);
            }
            row_offset += row_count;
        }
    }

    Ok(PolygonPlan {
        ranges,
        latitudes: out_lats,
        longitudes: out_lons,
        total_points,
    })
}

pub(crate) fn validate_healpix_grid(
    grid: &GridInfo,
    require_exact_points: bool,
) -> Result<(u32, u64, bool, f64), DecodeError> {
    let nside = grid.n.ok_or_else(|| DecodeError::InvalidData {
        msg: "healpix missing Nside".to_string(),
    })?;
    if nside == 0 {
        return Err(DecodeError::InvalidData {
            msg: "HEALPix nside must be >= 1".to_string(),
        });
    }
    if nside > MAX_HEALPIX_NSIDE {
        return Err(DecodeError::InvalidData {
            msg: format!("HEALPix nside={nside} exceeds maximum supported {MAX_HEALPIX_NSIDE}"),
        });
    }
    let nested = match grid.ordering_convention.as_deref() {
        Some("nested") | Some("1") => true,
        Some("ring") | Some("0") | None => false,
        Some(other) => {
            return Err(DecodeError::InvalidData {
                msg: format!("unsupported HEALPix orderingConvention '{other}'"),
            });
        }
    };
    if nested && !nside.is_power_of_two() {
        return Err(DecodeError::InvalidData {
            msg: format!("HEALPix nested ordering requires power-of-two nside, got {nside}"),
        });
    }
    let lon_first_deg = grid.lon_first.unwrap_or(45.0);
    if !lon_first_deg.is_finite() {
        return Err(DecodeError::InvalidData {
            msg: "HEALPix lon_first_deg must be finite".to_string(),
        });
    }
    let nside_u64 = u64::from(nside);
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
    if (require_exact_points || grid.number_of_points != 0) && grid.number_of_points != npix {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "HEALPix numberOfPoints {} does not match 12*nside^2={npix} for nside={nside}",
                grid.number_of_points
            ),
        });
    }
    Ok((nside, npix_u64, nested, lon_first_deg))
}

#[inline]
fn latlon_to_unit_xyz(lat_deg: f64, lon_deg: f64) -> [f64; 3] {
    let lat_r = lat_deg.to_radians();
    let lon_r = lon_deg.to_radians();
    let cl = lat_r.cos();
    [cl * lon_r.cos(), cl * lon_r.sin(), lat_r.sin()]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn plan_healpix_ring(
    nside: u32,
    lon_first_deg: f64,
    ring_table: &[(f64, f64)],
    lat_min: f64,
    lat_max: f64,
    include_coords: bool,
    mut intervals_for_lat: impl FnMut(f64, &mut Vec<(f64, f64)>),
) -> PolygonPlan {
    let nside_u64 = nside as u64;
    let lon_offset = (lon_first_deg - 45.0).rem_euclid(360.0);
    let zero_offset = lon_offset == 0.0;

    let mut ranges = Vec::new();
    let mut out_lats = Vec::new();
    let mut out_lons = Vec::new();
    let mut total_points = 0usize;
    let mut iv_buf = Vec::with_capacity(8);
    let mut shifted_iv_buf = Vec::with_capacity(8);
    let mut ring_selected: Vec<usize> = Vec::new();
    let mut ring_offset = 0usize;

    for (jr_idx, &(lat_deg, dlon)) in ring_table.iter().enumerate() {
        let jr = (jr_idx as u64) + 1;
        let (n_in_ring_u64, fodd) = if jr < nside_u64 {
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
        let n_in_ring = n_in_ring_u64 as usize;
        if lat_deg < lat_min - COORD_EPS || lat_deg > lat_max + COORD_EPS {
            ring_offset += n_in_ring;
            continue;
        }
        intervals_for_lat(lat_deg, &mut iv_buf);
        if iv_buf.is_empty() {
            ring_offset += n_in_ring;
            continue;
        }

        // Map polygon intervals back by `-lon_offset` to query unshifted `base_lon`.
        shifted_iv_buf.clear();
        for &(a, b) in &iv_buf {
            if b - a >= 360.0 - 1.0e-12 {
                shifted_iv_buf.push((0.0, 360.0));
            } else {
                push_wrapped_lon_span(&mut shifted_iv_buf, a - lon_offset, b - lon_offset);
            }
        }
        coalesce_lon_intervals(&mut shifted_iv_buf);

        ring_selected.clear();
        let pixel_lon = |k: usize| -> f64 {
            let base = ((k as f64 + 1.0) - fodd) * dlon;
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

        for &(sa, sb) in &shifted_iv_buf {
            // `base = (k + 1 - fodd) * dlon`
            let k_lo = (((sa - COORD_EPS) / dlon + fodd - 1.0).floor() as isize - 1)
                .clamp(0, n_in_ring as isize);
            let k_hi = (((sb + COORD_EPS) / dlon + fodd - 1.0).ceil() as isize + 1)
                .clamp(-1, n_in_ring as isize - 1);
            if k_lo <= k_hi {
                for k in (k_lo as usize)..=(k_hi as usize) {
                    let lon = pixel_lon(k);
                    if lon_in_intervals(lon, &iv_buf) {
                        ring_selected.push(k);
                    }
                }
            }
            if sb >= 360.0 - COORD_EPS && n_in_ring > 0 {
                for &k_edge in &[0usize, n_in_ring - 1] {
                    if lon_in_intervals(pixel_lon(k_edge), &iv_buf) {
                        ring_selected.push(k_edge);
                    }
                }
            }
        }

        ring_selected.sort_unstable();
        ring_selected.dedup();
        total_points += ring_selected.len();
        if include_coords {
            out_lats.reserve(ring_selected.len());
            out_lons.reserve(ring_selected.len());
        }
        let mut p = 0usize;
        while p < ring_selected.len() {
            let s = ring_selected[p];
            let mut e = s;
            while p + 1 < ring_selected.len() && ring_selected[p + 1] == e + 1 {
                p += 1;
                e = ring_selected[p];
            }
            push_coalesced_range(&mut ranges, ring_offset + s, e - s + 1);
            if include_coords {
                for k in s..=e {
                    out_lats.push(lat_deg);
                    out_lons.push(pixel_lon(k));
                }
            }
            p += 1;
        }
        ring_offset += n_in_ring;
    }

    PolygonPlan {
        ranges,
        latitudes: out_lats,
        longitudes: out_lons,
        total_points,
    }
}

struct HealpixNestedCtx<'a> {
    nside_i64: i64,
    npface: usize,
    ring_table: &'a [(f64, f64)],
    lon_offset: f64,
    zero_offset: bool,
    pixel_margin_rad: f64,
    include_coords: bool,
    ranges: Vec<RangeSpec>,
    out_lats: Vec<f64>,
    out_lons: Vec<f64>,
    total_points: usize,
    iv_buf: Vec<(f64, f64)>,
}

enum QuadDecision {
    Prune,
    Recurse,
    AcceptAll,
}

fn recurse_healpix_nested(
    ctx: &mut HealpixNestedCtx<'_>,
    face: usize,
    ix0: i64,
    iy0: i64,
    s: i64,
    ipf_base: usize,
    decide_quad: &mut impl FnMut(f64, f64, f64, f64, f64, bool) -> QuadDecision,
    test_leaf: &mut impl FnMut(f64, f64, &mut Vec<(f64, f64)>) -> bool,
) {
    let jr_base = JRLL[face] * ctx.nside_i64 - 1;
    let max_jr = (4 * ctx.nside_i64 - 1) as usize;
    let jr_min = (jr_base - (ix0 + s - 1) - (iy0 + s - 1)).clamp(1, max_jr as i64) as usize;
    let jr_max = (jr_base - ix0 - iy0).clamp(1, max_jr as i64) as usize;
    let lat_hi = ctx.ring_table[jr_min - 1].0;
    let lat_lo = ctx.ring_table[jr_max - 1].0;

    if s == 1 {
        let (lat, lon) = nested_ix_iy_latlon(
            ctx.nside_i64,
            face,
            ix0,
            iy0,
            ctx.ring_table,
            ctx.lon_offset,
            ctx.zero_offset,
        );
        if test_leaf(lat, lon, &mut ctx.iv_buf) {
            push_point_index(&mut ctx.ranges, face * ctx.npface + ipf_base);
            ctx.total_points += 1;
            if ctx.include_coords {
                ctx.out_lats.push(lat);
                ctx.out_lons.push(lon);
            }
        }
        return;
    }

    let half = s >> 1;
    let (lat_c, lon_c) = nested_ix_iy_latlon(
        ctx.nside_i64,
        face,
        ix0 + half,
        iy0 + half,
        ctx.ring_table,
        ctx.lon_offset,
        ctx.zero_offset,
    );
    let c_xyz = latlon_to_unit_xyz(lat_c, lon_c);
    let corners = [
        (ix0, iy0),
        (ix0 + s - 1, iy0),
        (ix0, iy0 + s - 1),
        (ix0 + s - 1, iy0 + s - 1),
    ];
    let mut min_dot = 1.0_f64;
    for &(cx, cy) in &corners {
        let (clat, clon) = nested_ix_iy_latlon(
            ctx.nside_i64,
            face,
            cx,
            cy,
            ctx.ring_table,
            ctx.lon_offset,
            ctx.zero_offset,
        );
        min_dot = min_dot.min(dot3(c_xyz, latlon_to_unit_xyz(clat, clon)));
    }
    let r_max = min_dot.clamp(-1.0, 1.0).acos() + ctx.pixel_margin_rad;
    let (full_lon, dlon_cap) =
        if lat_c.abs().to_radians() + r_max >= std::f64::consts::FRAC_PI_2 - 1.0e-5 {
            (true, 180.0)
        } else {
            let cap = (r_max.sin() / lat_c.to_radians().cos())
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            (cap >= 180.0 - 1.0e-4, cap)
        };

    match decide_quad(lat_lo, lat_hi, lat_c, lon_c, dlon_cap, full_lon) {
        QuadDecision::Prune => {}
        QuadDecision::AcceptAll => {
            let block = (s as usize) * (s as usize);
            push_coalesced_range(&mut ctx.ranges, face * ctx.npface + ipf_base, block);
            ctx.total_points += block;
            if ctx.include_coords {
                ctx.out_lats.reserve(block);
                ctx.out_lons.reserve(block);
                // Traverse in Z-order so coordinates match [ipf_base .. ipf_base + block) 1:1.
                emit_nested_block_coords(ctx, face, ix0, iy0, s);
            }
        }
        QuadDecision::Recurse => {
            let sub_block = (half as usize) * (half as usize);
            recurse_healpix_nested(ctx, face, ix0, iy0, half, ipf_base, decide_quad, test_leaf);
            recurse_healpix_nested(
                ctx,
                face,
                ix0 + half,
                iy0,
                half,
                ipf_base + sub_block,
                decide_quad,
                test_leaf,
            );
            recurse_healpix_nested(
                ctx,
                face,
                ix0,
                iy0 + half,
                half,
                ipf_base + 2 * sub_block,
                decide_quad,
                test_leaf,
            );
            recurse_healpix_nested(
                ctx,
                face,
                ix0 + half,
                iy0 + half,
                half,
                ipf_base + 3 * sub_block,
                decide_quad,
                test_leaf,
            );
        }
    }
}

fn emit_nested_block_coords(
    ctx: &mut HealpixNestedCtx<'_>,
    face: usize,
    ix0: i64,
    iy0: i64,
    s: i64,
) {
    if s == 1 {
        let (lat, lon) = nested_ix_iy_latlon(
            ctx.nside_i64,
            face,
            ix0,
            iy0,
            ctx.ring_table,
            ctx.lon_offset,
            ctx.zero_offset,
        );
        ctx.out_lats.push(lat);
        ctx.out_lons.push(lon);
        return;
    }
    let half = s >> 1;
    emit_nested_block_coords(ctx, face, ix0, iy0, half);
    emit_nested_block_coords(ctx, face, ix0 + half, iy0, half);
    emit_nested_block_coords(ctx, face, ix0, iy0 + half, half);
    emit_nested_block_coords(ctx, face, ix0 + half, iy0 + half, half);
}

fn plan_healpix_nested(
    nside: u32,
    lon_first_deg: f64,
    ring_table: &[(f64, f64)],
    include_coords: bool,
    mut decide_quad: impl FnMut(f64, f64, f64, f64, f64, bool) -> QuadDecision,
    mut test_leaf: impl FnMut(f64, f64, &mut Vec<(f64, f64)>) -> bool,
) -> PolygonPlan {
    let nside_i64 = nside as i64;
    let npface = (nside as usize) * (nside as usize);
    let lon_offset = (lon_first_deg - 45.0).rem_euclid(360.0);
    let mut ctx = HealpixNestedCtx {
        nside_i64,
        npface,
        ring_table,
        lon_offset,
        zero_offset: lon_offset == 0.0,
        pixel_margin_rad: (2.0 * 90.0 / (nside as f64)).to_radians(),
        include_coords,
        ranges: Vec::new(),
        out_lats: Vec::new(),
        out_lons: Vec::new(),
        total_points: 0,
        iv_buf: Vec::with_capacity(8),
    };

    for face in 0..12usize {
        recurse_healpix_nested(
            &mut ctx,
            face,
            0,
            0,
            nside_i64,
            0,
            &mut decide_quad,
            &mut test_leaf,
        );
    }

    PolygonPlan {
        ranges: ctx.ranges,
        latitudes: ctx.out_lats,
        longitudes: ctx.out_lons,
        total_points: ctx.total_points,
    }
}

fn plan_healpix_with_polygon(
    grid: &GridInfo,
    poly: &GeoPolygon,
    include_coords: bool,
) -> Result<PolygonPlan, DecodeError> {
    let (nside, npix_u64, nested, lon_first_deg) = validate_healpix_grid(grid, false)?;
    let nside_u64 = u64::from(nside);
    let fact2 = 4.0 / (npix_u64 as f64);
    let fact1 = ((2 * nside_u64) as f64) * fact2;
    let ring_table = build_ring_table(nside_u64, fact1, fact2);

    if !nested {
        return Ok(plan_healpix_ring(
            nside,
            lon_first_deg,
            &ring_table,
            poly.lat_min,
            poly.lat_max,
            include_coords,
            |lat, buf| poly.lon_intervals_at_lat_into(lat, buf),
        ));
    }

    let mut quad_lons = Vec::with_capacity(2);
    Ok(plan_healpix_nested(
        nside,
        lon_first_deg,
        &ring_table,
        include_coords,
        |lat_lo, lat_hi, lat_c, lon_c, dlon_cap, full_lon| {
            if lat_hi < poly.lat_min - COORD_EPS || lat_lo > poly.lat_max + COORD_EPS {
                return QuadDecision::Prune;
            }
            if !full_lon {
                quad_lons.clear();
                push_wrapped_lon_span(&mut quad_lons, lon_c - dlon_cap, lon_c + dlon_cap);
                coalesce_lon_intervals(&mut quad_lons);
                if !poly.is_polar
                    && !intervals_overlap(&quad_lons, &poly.wrapped_lon_bounds, COORD_EPS)
                {
                    return QuadDecision::Prune;
                }
                if lat_lo > poly.lat_min + COORD_EPS
                    && lat_hi < poly.lat_max - COORD_EPS
                    && !poly.any_edge_overlaps_box(lat_lo, lat_hi, &quad_lons)
                    && poly.contains_point(lat_c, lon_c)
                {
                    return QuadDecision::AcceptAll;
                }
            }
            QuadDecision::Recurse
        },
        |lat, lon, buf| poly.contains_point_with_scratch(lat, lon, buf),
    ))
}

fn plan_fallback_coords(
    grid: &GridInfo,
    lat_min: f64,
    lat_max: f64,
    include_coords: bool,
    mut test_point: impl FnMut(f64, f64, &mut Vec<(f64, f64)>) -> bool,
) -> Result<PolygonPlan, DecodeError> {
    let coords = build_grid_coordinates(grid)?;
    let mut scratch = Vec::with_capacity(8);
    let mut ranges = Vec::new();
    let mut out_lats = Vec::new();
    let mut out_lons = Vec::new();
    let mut total_points = 0usize;

    let mut push_hit = |idx: usize, lat: f64, lon: f64| {
        push_point_index(&mut ranges, idx);
        total_points += 1;
        if include_coords {
            out_lats.push(lat);
            out_lons.push(lon);
        }
    };

    match coords {
        GridCoordinates::Regular1D {
            latitudes,
            longitudes,
        } => {
            let ni = longitudes.len();
            let nj = latitudes.len();
            if !grid.j_points_are_consecutive {
                for (j, &lat) in latitudes.iter().enumerate() {
                    if lat < lat_min - COORD_EPS || lat > lat_max + COORD_EPS {
                        continue;
                    }
                    for (i, &lon) in longitudes.iter().enumerate() {
                        if test_point(lat, lon, &mut scratch) {
                            push_hit(j * ni + i, lat, lon);
                        }
                    }
                }
            } else {
                for i in 0..ni {
                    let lon = longitudes[i];
                    for j in 0..nj {
                        let lat = latitudes[j];
                        if test_point(lat, lon, &mut scratch) {
                            push_hit(i * nj + j, lat, lon);
                        }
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
            for (idx, (&lat, &lon)) in latitudes.iter().zip(longitudes.iter()).enumerate() {
                if lat >= lat_min - COORD_EPS
                    && lat <= lat_max + COORD_EPS
                    && test_point(lat, lon, &mut scratch)
                {
                    push_hit(idx, lat, lon);
                }
            }
        }
        GridCoordinates::Spectral { .. } => {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "polygon/bbox extraction is not supported on spectral grid '{}'",
                    grid.grid_type
                ),
            });
        }
        GridCoordinates::UnsupportedProjection { grid_type } => {
            return Err(DecodeError::InvalidData {
                msg: format!("polygon/bbox extraction unsupported for gridType '{grid_type}'"),
            });
        }
    }

    Ok(PolygonPlan {
        ranges,
        latitudes: out_lats,
        longitudes: out_lons,
        total_points,
    })
}

/// Plan sorted, coalesced [`RangeSpec`] runs for `polygon` on `grid` without expanding
/// full global coordinate arrays for `regular_ll`, `regular_gg`, `reduced_gg`, or `healpix`.
pub fn plan_polygon_ranges(
    grid: &GridInfo,
    polygon: &GeoPolygon,
    include_coords: bool,
) -> Result<PolygonPlan, DecodeError> {
    if grid.projection.is_none() {
        match grid.grid_type.as_str() {
            "regular_ll" if grid.pl.is_none() => {
                let (lats, lons) = build_regular_ll_1d(grid)?;
                return Ok(plan_intervals_regular_1d(
                    grid,
                    &lats,
                    &lons,
                    polygon.lat_min,
                    polygon.lat_max,
                    include_coords,
                    |lat, buf| polygon.lon_intervals_at_lat_into(lat, buf),
                ));
            }
            "regular_gg" if grid.pl.is_none() => {
                let (lats, lons) = build_regular_gg_1d(grid)?;
                return Ok(plan_intervals_regular_1d(
                    grid,
                    &lats,
                    &lons,
                    polygon.lat_min,
                    polygon.lat_max,
                    include_coords,
                    |lat, buf| polygon.lon_intervals_at_lat_into(lat, buf),
                ));
            }
            "reduced_gg" => {
                return plan_intervals_reduced_gg(
                    grid,
                    polygon.lat_min,
                    polygon.lat_max,
                    include_coords,
                    |lat, buf| polygon.lon_intervals_at_lat_into(lat, buf),
                );
            }
            "healpix" => {
                return plan_healpix_with_polygon(grid, polygon, include_coords);
            }
            _ => {}
        }
    }

    plan_fallback_coords(
        grid,
        polygon.lat_min,
        polygon.lat_max,
        include_coords,
        |lat, lon, buf| polygon.contains_point_with_scratch(lat, lon, buf),
    )
}

fn bbox_lon_intervals(lon_min: f64, lon_max: f64) -> Result<Vec<(f64, f64)>, DecodeError> {
    if !lon_min.is_finite() || !lon_max.is_finite() {
        return Err(DecodeError::InvalidData {
            msg: "bounding box longitudes must be finite".to_string(),
        });
    }
    let mut out = Vec::with_capacity(2);
    if lon_min <= lon_max {
        push_wrapped_lon_span(&mut out, lon_min, lon_max);
    } else {
        // Explicit antimeridian / 0-seam wrap (e.g. lon_min=170, lon_max=-170 or lon_min=350, lon_max=10)
        let a = wrap_lon_360_clean(lon_min);
        let b = wrap_lon_360_clean(lon_max);
        if (a - b).abs() <= 1.0e-12 {
            if lon_min - lon_max >= 360.0 - 1.0e-12 {
                out.push((0.0, 360.0));
            } else {
                out.push((a, a));
            }
        } else if a > b {
            out.push((a, 360.0));
            out.push((0.0, b));
        } else {
            out.push((a, b));
        }
    }
    coalesce_lon_intervals(&mut out);
    Ok(out)
}

/// Plan sorted, coalesced [`RangeSpec`] runs for a geographic bounding box
/// `[lat_min, lat_max] × [lon_min, lon_max]` (handling antimeridian wrap when `lon_min > lon_max`
/// or negative longitudes) without expanding full global arrays.
pub fn plan_bbox_ranges(
    grid: &GridInfo,
    lat_min: f64,
    lat_max: f64,
    lon_min: f64,
    lon_max: f64,
    include_coords: bool,
) -> Result<PolygonPlan, DecodeError> {
    if !lat_min.is_finite() || !lat_max.is_finite() {
        return Err(DecodeError::InvalidData {
            msg: "bounding box latitudes must be finite".to_string(),
        });
    }
    let (lat_lo, lat_hi) = if lat_min <= lat_max {
        (lat_min, lat_max)
    } else {
        (lat_max, lat_min)
    };
    let lon_ivs = bbox_lon_intervals(lon_min, lon_max)?;

    let fill_iv = |_: f64, buf: &mut Vec<(f64, f64)>| {
        buf.clear();
        buf.extend_from_slice(&lon_ivs);
    };

    if grid.projection.is_none() {
        match grid.grid_type.as_str() {
            "regular_ll" if grid.pl.is_none() => {
                let (lats, lons) = build_regular_ll_1d(grid)?;
                return Ok(plan_intervals_regular_1d(
                    grid,
                    &lats,
                    &lons,
                    lat_lo,
                    lat_hi,
                    include_coords,
                    fill_iv,
                ));
            }
            "regular_gg" if grid.pl.is_none() => {
                let (lats, lons) = build_regular_gg_1d(grid)?;
                return Ok(plan_intervals_regular_1d(
                    grid,
                    &lats,
                    &lons,
                    lat_lo,
                    lat_hi,
                    include_coords,
                    fill_iv,
                ));
            }
            "reduced_gg" => {
                return plan_intervals_reduced_gg(grid, lat_lo, lat_hi, include_coords, fill_iv);
            }
            "healpix" => {
                let (nside, npix_u64, nested, lon_first_deg) = validate_healpix_grid(grid, false)?;
                let nside_u64 = u64::from(nside);
                let fact2 = 4.0 / (npix_u64 as f64);
                let fact1 = ((2 * nside_u64) as f64) * fact2;
                let ring_table = build_ring_table(nside_u64, fact1, fact2);
                if !nested {
                    return Ok(plan_healpix_ring(
                        nside,
                        lon_first_deg,
                        &ring_table,
                        lat_lo,
                        lat_hi,
                        include_coords,
                        fill_iv,
                    ));
                }
                let mut quad_lons = Vec::with_capacity(2);
                return Ok(plan_healpix_nested(
                    nside,
                    lon_first_deg,
                    &ring_table,
                    include_coords,
                    |q_lat_lo, q_lat_hi, _lat_c, lon_c, dlon_cap, full_lon| {
                        if q_lat_hi < lat_lo - COORD_EPS || q_lat_lo > lat_hi + COORD_EPS {
                            return QuadDecision::Prune;
                        }
                        if !full_lon {
                            quad_lons.clear();
                            push_wrapped_lon_span(
                                &mut quad_lons,
                                lon_c - dlon_cap,
                                lon_c + dlon_cap,
                            );
                            coalesce_lon_intervals(&mut quad_lons);
                            if !intervals_overlap(&quad_lons, &lon_ivs, COORD_EPS) {
                                return QuadDecision::Prune;
                            }
                            if q_lat_lo >= lat_lo - COORD_EPS
                                && q_lat_hi <= lat_hi + COORD_EPS
                                && quad_lons.iter().all(|&(a, b)| {
                                    lon_ivs
                                        .iter()
                                        .any(|&(la, lb)| a >= la - COORD_EPS && b <= lb + COORD_EPS)
                                })
                            {
                                return QuadDecision::AcceptAll;
                            }
                        }
                        QuadDecision::Recurse
                    },
                    |lat, lon, _| {
                        lat >= lat_lo - COORD_EPS
                            && lat <= lat_hi + COORD_EPS
                            && lon_in_intervals(lon, &lon_ivs)
                    },
                ));
            }
            _ => {}
        }
    }

    plan_fallback_coords(grid, lat_lo, lat_hi, include_coords, |lat, lon, _| {
        lat >= lat_lo - COORD_EPS && lat <= lat_hi + COORD_EPS && lon_in_intervals(lon, &lon_ivs)
    })
}

#[inline]
fn spherical_cap_dlon_deg(q_lat: f64, radius_deg: f64) -> f64 {
    if q_lat.abs() + radius_deg >= 90.0 {
        return 180.0;
    }
    let ratio = radius_deg.to_radians().sin() / q_lat.to_radians().cos();
    if !ratio.is_finite() || ratio >= 1.0 {
        180.0
    } else {
        (ratio.asin().to_degrees() + 1.0e-9).min(180.0)
    }
}

fn nearest_via_expanding_bbox(
    grid: &GridInfo,
    q_lat: f64,
    q_lon: f64,
    q_xyz: [f64; 3],
    initial_d_deg: f64,
) -> Result<Option<(usize, f64, f64)>, DecodeError> {
    let mut d_deg = initial_d_deg;
    loop {
        let lat_lo = (q_lat - d_deg).max(-90.0);
        let lat_hi = (q_lat + d_deg).min(90.0);
        let d_lon = spherical_cap_dlon_deg(q_lat, d_deg);
        let plan = plan_bbox_ranges(grid, lat_lo, lat_hi, q_lon - d_lon, q_lon + d_lon, true)?;
        if !plan.ranges.is_empty() && plan.total_points > 0 {
            let (idx, lat, lon, best_dot) = best_from_plan(&plan, q_xyz)?;
            if d_deg >= 180.0 || best_dot >= d_deg.to_radians().cos() {
                return Ok(Some((idx, lat, lon)));
            }
        }
        if d_deg >= 180.0 {
            return Ok(None);
        }
        d_deg = (d_deg * 2.5).min(180.0);
    }
}

/// Find the nearest grid point `(flat_index, lat_deg, lon_deg)` to `(q_lat, q_lon)`
/// without expanding full global arrays for `regular_ll`, `regular_gg`, `reduced_gg`, or `healpix`.
pub fn nearest_point_index(
    grid: &GridInfo,
    q_lat: f64,
    q_lon: f64,
) -> Result<(usize, f64, f64), DecodeError> {
    if !q_lat.is_finite() || !q_lon.is_finite() {
        return Err(DecodeError::InvalidData {
            msg: format!("nearest query has non-finite coordinate ({q_lat}, {q_lon})"),
        });
    }
    let q_xyz = latlon_to_unit_xyz(q_lat, q_lon);

    if grid.projection.is_none() {
        match grid.grid_type.as_str() {
            "regular_ll" if grid.pl.is_none() => {
                let (lats, lons) = build_regular_ll_1d(grid)?;
                return nearest_on_1d(grid, &lats, &lons, q_lat, q_lon);
            }
            "regular_gg" if grid.pl.is_none() => {
                let (lats, lons) = build_regular_gg_1d(grid)?;
                return nearest_on_1d(grid, &lats, &lons, q_lat, q_lon);
            }
            "reduced_gg" => {
                if let Some(hit) = nearest_via_expanding_bbox(grid, q_lat, q_lon, q_xyz, 2.0)? {
                    return Ok(hit);
                }
            }
            "healpix" => {
                let (nside, _, _, _) = validate_healpix_grid(grid, false)?;
                let initial_d = (180.0 / (nside as f64)).max(2.0);
                if let Some(hit) = nearest_via_expanding_bbox(grid, q_lat, q_lon, q_xyz, initial_d)?
                {
                    return Ok(hit);
                }
            }
            _ => {}
        }
    }

    let coords = build_grid_coordinates(grid)?;
    match coords {
        GridCoordinates::Regular1D {
            latitudes,
            longitudes,
        } => nearest_on_1d(grid, &latitudes, &longitudes, q_lat, q_lon),
        GridCoordinates::Regular2D {
            latitudes,
            longitudes,
            ..
        }
        | GridCoordinates::Reduced1D {
            latitudes,
            longitudes,
        } => {
            let mut best_idx = 0usize;
            let mut best_dot = -2.0_f64;
            let mut found = false;
            for (idx, (&lat, &lon)) in latitudes.iter().zip(longitudes.iter()).enumerate() {
                if !lat.is_finite() || !lon.is_finite() {
                    continue;
                }
                let d = dot3(q_xyz, latlon_to_unit_xyz(lat, lon));
                if d.is_finite() && (!found || d > best_dot) {
                    best_dot = d;
                    best_idx = idx;
                    found = true;
                }
            }
            if !found {
                return Err(DecodeError::InvalidData {
                    msg: "grid has zero finite points".to_string(),
                });
            }
            Ok((best_idx, latitudes[best_idx], longitudes[best_idx]))
        }
        GridCoordinates::Spectral { .. } => Err(DecodeError::InvalidData {
            msg: format!(
                "nearest point lookup unsupported on spectral grid '{}'",
                grid.grid_type
            ),
        }),
        GridCoordinates::UnsupportedProjection { grid_type } => Err(DecodeError::InvalidData {
            msg: format!("nearest point lookup unsupported for gridType '{grid_type}'"),
        }),
    }
}

fn nearest_on_1d(
    grid: &GridInfo,
    lats: &[f64],
    lons: &[f64],
    q_lat: f64,
    q_lon: f64,
) -> Result<(usize, f64, f64), DecodeError> {
    if lats.is_empty() || lons.is_empty() {
        return Err(DecodeError::InvalidData {
            msg: "grid has zero points".to_string(),
        });
    }
    let mut best_i = 0usize;
    let mut best_dlon = f64::INFINITY;
    let mut found_lon = false;
    for (i, &lon) in lons.iter().enumerate() {
        if !lon.is_finite() {
            continue;
        }
        let d = wrap_180(lon - q_lon).abs();
        if d.is_finite() && (!found_lon || d < best_dlon) {
            best_dlon = d;
            best_i = i;
            found_lon = true;
        }
    }
    if !found_lon {
        return Err(DecodeError::InvalidData {
            msg: "grid has zero finite longitudes".to_string(),
        });
    }
    let q_xyz = latlon_to_unit_xyz(q_lat, q_lon);
    let mut best_j = 0usize;
    let mut best_dot = -2.0_f64;
    let mut found_lat = false;
    let lon_best = lons[best_i];
    for (j, &lat) in lats.iter().enumerate() {
        if !lat.is_finite() {
            continue;
        }
        let d = dot3(q_xyz, latlon_to_unit_xyz(lat, lon_best));
        if d.is_finite() && (!found_lat || d > best_dot) {
            best_dot = d;
            best_j = j;
            found_lat = true;
        }
    }
    if !found_lat {
        return Err(DecodeError::InvalidData {
            msg: "grid has zero finite latitudes".to_string(),
        });
    }
    let flat_idx = if grid.j_points_are_consecutive {
        best_i * lats.len() + best_j
    } else {
        best_j * lons.len() + best_i
    };
    Ok((flat_idx, lats[best_j], lon_best))
}

fn best_from_plan(
    plan: &PolygonPlan,
    q_xyz: [f64; 3],
) -> Result<(usize, f64, f64, f64), DecodeError> {
    let mut best_idx = 0usize;
    let mut best_dot = -2.0_f64;
    let mut best_lat = 0.0_f64;
    let mut best_lon = 0.0_f64;
    let mut found = false;
    let mut pos = 0usize;
    for r in &plan.ranges {
        for off in 0..r.len {
            let lat = plan.latitudes[pos];
            let lon = plan.longitudes[pos];
            if lat.is_finite() && lon.is_finite() {
                let d = dot3(q_xyz, latlon_to_unit_xyz(lat, lon));
                if d.is_finite() && (!found || d > best_dot) {
                    best_dot = d;
                    best_idx = r.start + off;
                    best_lat = lat;
                    best_lon = lon;
                    found = true;
                }
            }
            pos += 1;
        }
    }
    if !found {
        return Err(DecodeError::InvalidData {
            msg: "nearest candidate window selected zero finite points".to_string(),
        });
    }
    Ok((best_idx, best_lat, best_lon, best_dot))
}

/// Validate `md5GridSection` against `expected_grid_hash` (case-insensitive) for every submessage
/// in `msg_indices`, failing loudly on any mismatch.
pub fn validate_grid_hash(
    metas: &[SubmessageMeta],
    msg_indices: &[usize],
    expected_grid_hash: &str,
) -> Result<(), DecodeError> {
    let expected_norm = expected_grid_hash.trim();
    for &idx in msg_indices {
        let meta = metas.get(idx).ok_or_else(|| DecodeError::InvalidData {
            msg: format!("submessage index {idx} out of range (len={})", metas.len()),
        })?;
        if !meta.md5_grid_section.eq_ignore_ascii_case(expected_norm) {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "md5GridSection mismatch at submessage index {idx} (msgOffset={}): expected '{expected_norm}', got '{}' (gridType='{}', numberOfPoints={})",
                    meta.msg_offset,
                    meta.md5_grid_section,
                    meta.grid.grid_type,
                    meta.grid.number_of_points
                ),
            });
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "generic grouped-range decoder takes file backing, metadata, cached jump plans, per-message ranges, options, and output"
)]
fn decode_grouped_ranges_slice<T: OutputSliceElement>(
    file: &GribFile,
    metas: &[SubmessageMeta],
    orig_indices: Option<&[usize]>,
    plans: &[OnceLock<Arc<JumpPlan>>],
    msg_indices: &[usize],
    per_msg_ranges: &[Vec<RangeSpec>],
    opts: DecodeOptions,
    expected_grid_hash: Option<&str>,
    out_flat: &mut [T],
    row_offsets: &[usize],
) -> Result<(), DecodeError> {
    if let Some(expected) = expected_grid_hash {
        validate_grid_hash(metas, msg_indices, expected)?;
    }
    if msg_indices.is_empty() {
        return Ok(());
    }
    let subs = file.submessages();
    if msg_indices.len() == 1 {
        let idx = msg_indices[0];
        let file_idx = match orig_indices {
            Some(map) => map[idx],
            None => idx,
        };
        let plan = get_or_build_jump_plan(file, metas, orig_indices, plans, idx)?;
        let mut os = T::into_output_slice(out_flat);
        return decode_grib_ranges(
            file.submessage_bytes(file_idx),
            &subs[file_idx],
            &metas[idx].grid,
            Some(plan),
            opts,
            &per_msg_ranges[0],
            &mut os,
        );
    }

    let total_len = out_flat.len();
    if row_offsets.len() <= msg_indices.len() {
        return Err(DecodeError::InvalidData {
            msg: "row_offsets length smaller than msg_indices + 1".to_string(),
        });
    }
    let mut row_slices: Vec<&mut [T]> = Vec::with_capacity(msg_indices.len());
    let mut rest = out_flat;
    let mut cursor = 0usize;
    for row_i in 0..msg_indices.len() {
        let start = row_offsets[row_i];
        let end = row_offsets[row_i + 1];
        if start < cursor || end < start || end > total_len {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "invalid row_offsets partition at row {row_i}: start={start}, end={end}, cursor={cursor}, total_len={total_len}"
                ),
            });
        }
        let (_, after_skip) = rest.split_at_mut(start - cursor);
        let (row_slice, tail) = after_skip.split_at_mut(end - start);
        row_slices.push(row_slice);
        rest = tail;
        cursor = end;
    }

    crate::planner::run_with_scoped_threads(|| {
        row_slices
            .into_par_iter()
            .enumerate()
            .try_for_each(|(row_i, slice)| {
                if slice.is_empty() {
                    return Ok(());
                }
                let idx = msg_indices[row_i];
                let file_idx = match orig_indices {
                    Some(map) => map[idx],
                    None => idx,
                };
                let plan = get_or_build_jump_plan(file, metas, orig_indices, plans, idx)?;
                let mut os = T::into_output_slice(slice);
                decode_grib_ranges(
                    file.submessage_bytes(file_idx),
                    &subs[file_idx],
                    &metas[idx].grid,
                    Some(plan),
                    opts,
                    &per_msg_ranges[row_i],
                    &mut os,
                )
            })
    })
}

/// Execute grouped per-message moving-window partial decodes in one parallel Rust pass,
/// returning a flat packed `Vec<f64>` concatenated in request order.
#[expect(
    clippy::too_many_arguments,
    reason = "public f64 grouped-range decoder forwards file backing, metadata, jump plans, ranges, options, and output buffer"
)]
pub fn decode_grouped_ranges_f64(
    file: &GribFile,
    metas: &[SubmessageMeta],
    orig_indices: Option<&[usize]>,
    plans: &[OnceLock<Arc<JumpPlan>>],
    msg_indices: &[usize],
    per_msg_ranges: &[Vec<RangeSpec>],
    opts: DecodeOptions,
    expected_grid_hash: Option<&str>,
    out_flat: &mut [f64],
    row_offsets: &[usize],
) -> Result<(), DecodeError> {
    decode_grouped_ranges_slice(
        file,
        metas,
        orig_indices,
        plans,
        msg_indices,
        per_msg_ranges,
        opts,
        expected_grid_hash,
        out_flat,
        row_offsets,
    )
}

/// Execute grouped per-message moving-window partial decodes in one parallel Rust pass (`f32`).
#[expect(
    clippy::too_many_arguments,
    reason = "public f32 grouped-range decoder forwards file backing, metadata, jump plans, ranges, options, and output buffer"
)]
pub fn decode_grouped_ranges_f32(
    file: &GribFile,
    metas: &[SubmessageMeta],
    orig_indices: Option<&[usize]>,
    plans: &[OnceLock<Arc<JumpPlan>>],
    msg_indices: &[usize],
    per_msg_ranges: &[Vec<RangeSpec>],
    opts: DecodeOptions,
    expected_grid_hash: Option<&str>,
    out_flat: &mut [f32],
    row_offsets: &[usize],
) -> Result<(), DecodeError> {
    decode_grouped_ranges_slice(
        file,
        metas,
        orig_indices,
        plans,
        msg_indices,
        per_msg_ranges,
        opts,
        expected_grid_hash,
        out_flat,
        row_offsets,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force_polygon_points(
        grid: &GridInfo,
        poly: &GeoPolygon,
    ) -> (Vec<usize>, Vec<f64>, Vec<f64>) {
        let coords = build_grid_coordinates(grid).unwrap();
        let mut idxs = Vec::new();
        let mut lats = Vec::new();
        let mut lons = Vec::new();
        match coords {
            GridCoordinates::Regular1D {
                latitudes,
                longitudes,
            } => {
                let ni = longitudes.len();
                for (j, &lat) in latitudes.iter().enumerate() {
                    for (i, &lon) in longitudes.iter().enumerate() {
                        if poly.contains_point(lat, lon) {
                            idxs.push(j * ni + i);
                            lats.push(lat);
                            lons.push(lon);
                        }
                    }
                }
            }
            GridCoordinates::Reduced1D {
                latitudes,
                longitudes,
            } => {
                for (idx, (&lat, &lon)) in latitudes.iter().zip(longitudes.iter()).enumerate() {
                    if poly.contains_point(lat, lon) {
                        idxs.push(idx);
                        lats.push(lat);
                        lons.push(lon);
                    }
                }
            }
            _ => unreachable!(),
        }
        (idxs, lats, lons)
    }

    fn expand_plan_indices(plan: &PolygonPlan) -> Vec<usize> {
        let mut out = Vec::with_capacity(plan.total_points);
        for r in &plan.ranges {
            for k in 0..r.len {
                out.push(r.start + k);
            }
        }
        out
    }

    #[test]
    fn polygon_antimeridian_and_pole_geometry() {
        // Antimeridian crossing: [170, -170] across +-180
        let anti = GeoPolygon::new(&[(10.0, 170.0), (10.0, -170.0), (20.0, -170.0), (20.0, 170.0)])
            .unwrap();
        assert!(!anti.is_polar());
        assert!(anti.contains_point(15.0, 175.0));
        assert!(anti.contains_point(15.0, -175.0));
        assert!(anti.contains_point(15.0, 185.0));
        assert!(!anti.contains_point(15.0, 0.0));
        assert!(!anti.contains_point(15.0, 160.0));

        // 0/360 prime meridian crossing
        let prime =
            GeoPolygon::new(&[(35.0, 350.0), (35.0, 15.0), (45.0, 15.0), (45.0, 350.0)]).unwrap();
        assert!(!prime.is_polar());
        assert!(prime.contains_point(40.0, 0.0));
        assert!(prime.contains_point(40.0, 355.0));
        assert!(prime.contains_point(40.0, -5.0));
        assert!(!prime.contains_point(40.0, 180.0));

        // North polar cap (CCW and CW both work!)
        let np_ccw =
            GeoPolygon::new(&[(75.0, 0.0), (75.0, 90.0), (75.0, 180.0), (75.0, 270.0)]).unwrap();
        let np_cw =
            GeoPolygon::new(&[(75.0, 0.0), (75.0, 270.0), (75.0, 180.0), (75.0, 90.0)]).unwrap();
        assert!(np_ccw.is_polar());
        assert!(np_cw.is_polar());
        for poly in [&np_ccw, &np_cw] {
            assert!(poly.contains_point(90.0, 0.0));
            assert!(poly.contains_point(80.0, 123.0));
            assert!(poly.contains_point(75.0, 45.0));
            assert!(!poly.contains_point(70.0, 45.0));
            assert!(!poly.contains_point(-80.0, 0.0));
        }

        // South polar cap
        let sp = GeoPolygon::new(&[(-78.0, 0.0), (-78.0, 90.0), (-78.0, 180.0), (-78.0, 270.0)])
            .unwrap();
        assert!(sp.is_polar());
        assert!(sp.contains_point(-90.0, 10.0));
        assert!(sp.contains_point(-82.0, 210.0));
        assert!(!sp.contains_point(-70.0, 210.0));
        assert!(!sp.contains_point(85.0, 0.0));
    }

    #[test]
    fn polygon_180_deg_hemisphere_boxes_are_non_polar() {
        let grid = GridInfo {
            grid_type: "regular_ll".to_string(),
            number_of_points: 36 * 19,
            ni: Some(36),
            nj: Some(19),
            lat_first: Some(90.0),
            lat_last: Some(-90.0),
            lon_first: Some(0.0),
            lon_last: Some(350.0),
            di: Some(10.0),
            dj: Some(10.0),
            ..GridInfo::default()
        };
        for (lon_w, lon_e) in [(0.0, 180.0), (-180.0, 0.0), (-90.0, 90.0), (90.0, 270.0)] {
            let ccw =
                GeoPolygon::new(&[(10.0, lon_w), (10.0, lon_e), (50.0, lon_e), (50.0, lon_w)])
                    .unwrap();
            let cw = GeoPolygon::new(&[(10.0, lon_w), (50.0, lon_w), (50.0, lon_e), (10.0, lon_e)])
                .unwrap();
            for poly in [&ccw, &cw] {
                assert!(
                    !poly.is_polar(),
                    "box [{lon_w}, {lon_e}] misclassified polar"
                );
                assert_eq!(poly.lat_bounds(), (10.0, 50.0));
                let plan = plan_polygon_ranges(&grid, poly, true).unwrap();
                // 5 latitudes (10..50) * 19 longitudes (180/10 + 1) = 95 points
                assert_eq!(plan.total_points, 95);
                let (exp_idx, _, _) = brute_force_polygon_points(&grid, poly);
                assert_eq!(expand_plan_indices(&plan), exp_idx);
            }
        }
        // Genuine >=3-meridian polar-encircling rings still detect |winding| == 1
        for polar_ring in [
            vec![(75.0, 0.0), (75.0, 120.0), (75.0, 240.0)],
            vec![(75.0, -180.0), (75.0, -90.0), (75.0, 0.0), (75.0, 90.0)],
            vec![(75.0, 0.0), (75.0, 180.0), (75.0, 270.0)],
        ] {
            let p = GeoPolygon::new(&polar_ring).unwrap();
            assert!(p.is_polar());
        }
    }

    #[test]
    fn bbox_antimeridian_intervals_and_grid_parity() {
        assert_eq!(
            bbox_lon_intervals(170.0, -170.0).unwrap(),
            vec![(170.0, 190.0)]
        );
        assert_eq!(
            bbox_lon_intervals(150.0, -120.0).unwrap(),
            vec![(150.0, 240.0)]
        );
        assert_eq!(
            bbox_lon_intervals(350.0, 10.0).unwrap(),
            vec![(0.0, 10.0), (350.0, 360.0)]
        );
        assert_eq!(
            bbox_lon_intervals(-10.0, 10.0).unwrap(),
            vec![(0.0, 10.0), (350.0, 360.0)]
        );
        assert_eq!(bbox_lon_intervals(0.0, 360.0).unwrap(), vec![(0.0, 360.0)]);
        assert_eq!(
            bbox_lon_intervals(180.0, -180.0).unwrap(),
            vec![(0.0, 360.0)]
        );
        assert_eq!(bbox_lon_intervals(360.0, 0.0).unwrap(), vec![(0.0, 360.0)]);
        assert_eq!(
            bbox_lon_intervals(10.0 + 1.0e-13, 10.0).unwrap(),
            vec![(10.0 + 1.0e-13, 10.0 + 1.0e-13)]
        );

        let ll_grid = GridInfo {
            grid_type: "regular_ll".to_string(),
            number_of_points: 36 * 19,
            ni: Some(36),
            nj: Some(19),
            lat_first: Some(90.0),
            lat_last: Some(-90.0),
            lon_first: Some(0.0),
            lon_last: Some(350.0),
            di: Some(10.0),
            dj: Some(10.0),
            ..GridInfo::default()
        };
        let p_ll = plan_bbox_ranges(&ll_grid, 0.0, 20.0, 170.0, -170.0, true).unwrap();
        assert_eq!(p_ll.total_points, 9);

        let n = 8usize;
        let mut pl = Vec::with_capacity(2 * n);
        for j in 0..n {
            pl.push((20 + 4 * j) as u32);
        }
        for j in (0..n).rev() {
            pl.push((20 + 4 * j) as u32);
        }
        let np: usize = pl.iter().map(|&v| v as usize).sum();
        let full_lats = gaussian_latitudes(n).unwrap();
        let max_pl = *pl.iter().max().unwrap();
        let rgg_grid = GridInfo {
            grid_type: "reduced_gg".to_string(),
            number_of_points: np,
            n: Some(n as u32),
            pl: Some(Arc::from(pl)),
            lat_first: Some(full_lats[0]),
            lat_last: Some(*full_lats.last().unwrap()),
            lon_first: Some(0.0),
            lon_last: Some(360.0 - 360.0 / (max_pl as f64)),
            ..GridInfo::default()
        };

        let hp_ring = GridInfo {
            grid_type: "healpix".to_string(),
            number_of_points: 12 * 8 * 8,
            n: Some(8),
            lon_first: Some(45.0),
            ordering_convention: Some("ring".to_string()),
            ..GridInfo::default()
        };
        let hp_nest = GridInfo {
            ordering_convention: Some("nested".to_string()),
            ..hp_ring.clone()
        };

        for grid in [&ll_grid, &rgg_grid, &hp_ring, &hp_nest] {
            let coords = build_grid_coordinates(grid).unwrap();
            let (all_lats, all_lons) = match coords {
                GridCoordinates::Regular1D {
                    latitudes,
                    longitudes,
                } => {
                    let mut al = Vec::with_capacity(latitudes.len() * longitudes.len());
                    let mut ao = Vec::with_capacity(latitudes.len() * longitudes.len());
                    for &la in &latitudes {
                        for &lo in &longitudes {
                            al.push(la);
                            ao.push(lo);
                        }
                    }
                    (al, ao)
                }
                GridCoordinates::Reduced1D {
                    latitudes,
                    longitudes,
                } => (latitudes, longitudes),
                _ => unreachable!(),
            };
            for (lon_min, lon_max) in [
                (170.0, -170.0),
                (150.0, -120.0),
                (350.0, 10.0),
                (-10.0, 10.0),
                (0.0, 360.0),
            ] {
                let ivs = bbox_lon_intervals(lon_min, lon_max).unwrap();
                let plan = plan_bbox_ranges(grid, -25.0, 35.0, lon_min, lon_max, true).unwrap();
                let exp_idx: Vec<usize> = all_lats
                    .iter()
                    .zip(all_lons.iter())
                    .enumerate()
                    .filter(|&(_, (&la, &lo))| {
                        la >= -25.0 - COORD_EPS
                            && la <= 35.0 + COORD_EPS
                            && lon_in_intervals(lo, &ivs)
                    })
                    .map(|(idx, _)| idx)
                    .collect();
                assert_eq!(
                    expand_plan_indices(&plan),
                    exp_idx,
                    "bbox ({lon_min}, {lon_max}) mismatch on {}",
                    grid.grid_type
                );
            }
        }
    }

    #[test]
    fn native_reduced_gg_matches_bruteforce_exactly() {
        let n = 16usize;
        let mut pl = Vec::with_capacity(2 * n);
        for j in 0..n {
            pl.push((20 + 4 * j) as u32);
        }
        for j in (0..n).rev() {
            pl.push((20 + 4 * j) as u32);
        }
        let np: usize = pl.iter().map(|&v| v as usize).sum();
        let full_lats = gaussian_latitudes(n).unwrap();
        let max_pl = *pl.iter().max().unwrap();
        let grid = GridInfo {
            grid_type: "reduced_gg".to_string(),
            number_of_points: np,
            n: Some(n as u32),
            pl: Some(Arc::from(pl)),
            lat_first: Some(full_lats[0]),
            lat_last: Some(*full_lats.last().unwrap()),
            lon_first: Some(0.0),
            lon_last: Some(360.0 - 360.0 / (max_pl as f64)),
            ..GridInfo::default()
        };

        for poly in [
            GeoPolygon::new(&[(10.0, 165.0), (15.0, -165.0), (50.0, -170.0), (45.0, 170.0)])
                .unwrap(),
            GeoPolygon::new(&[(72.0, 0.0), (78.0, 90.0), (72.0, 180.0), (75.0, 270.0)]).unwrap(),
            GeoPolygon::new(&[(-40.0, 345.0), (-40.0, 20.0), (10.0, 10.0), (5.0, 350.0)]).unwrap(),
        ] {
            let plan = plan_polygon_ranges(&grid, &poly, true).unwrap();
            let (exp_idx, exp_lats, exp_lons) = brute_force_polygon_points(&grid, &poly);
            assert_eq!(expand_plan_indices(&plan), exp_idx);
            assert_eq!(plan.latitudes, exp_lats);
            assert_eq!(plan.longitudes, exp_lons);
            // Strictly coalesced & sorted
            for w in plan.ranges.windows(2) {
                assert!(w[0].start + w[0].len < w[1].start);
            }
        }
    }

    #[test]
    fn native_healpix_ring_and_nested_match_bruteforce_exactly() {
        for ordering in ["ring", "nested"] {
            let nside = 8u32;
            let grid = GridInfo {
                grid_type: "healpix".to_string(),
                number_of_points: 12 * (nside as usize) * (nside as usize),
                n: Some(nside),
                lon_first: Some(45.0),
                ordering_convention: Some(ordering.to_string()),
                ..GridInfo::default()
            };
            for poly in [
                GeoPolygon::new(&[
                    (-20.0, 160.0),
                    (-15.0, -160.0),
                    (35.0, -155.0),
                    (30.0, 165.0),
                ])
                .unwrap(),
                GeoPolygon::new(&[(70.0, 0.0), (75.0, 90.0), (70.0, 180.0), (73.0, 270.0)])
                    .unwrap(),
                GeoPolygon::new(&[(-75.0, 0.0), (-75.0, 90.0), (-75.0, 180.0), (-75.0, 270.0)])
                    .unwrap(),
                GeoPolygon::new(&[(20.0, 345.0), (20.0, 25.0), (55.0, 30.0), (50.0, 350.0)])
                    .unwrap(),
            ] {
                let plan = plan_polygon_ranges(&grid, &poly, true).unwrap();
                let (exp_idx, exp_lats, exp_lons) = brute_force_polygon_points(&grid, &poly);
                assert_eq!(
                    expand_plan_indices(&plan),
                    exp_idx,
                    "index mismatch for ordering={ordering}"
                );
                assert_eq!(plan.latitudes, exp_lats);
                assert_eq!(plan.longitudes, exp_lons);
                for w in plan.ranges.windows(2) {
                    assert!(w[0].start + w[0].len < w[1].start);
                }
            }
        }
    }

    #[test]
    fn validate_grid_hash_fails_loudly_on_mismatch() {
        use gribx_registry::{resolve_grib2, Grib2Fields, Registry};
        let resolved = resolve_grib2(Registry::global(), &Grib2Fields::default());
        let make_meta = |hash: &str, offset: usize| SubmessageMeta {
            resolved: resolved.clone(),
            top_level: 0.0,
            bottom_level: 0.0,
            grid: GridInfo::default(),
            packing_type: "grid_simple".to_string(),
            bits_per_value: 16,
            drt_number: Some(0),
            ieee_precision: None,
            missing_value: 9999.0,
            bitmap_present: false,
            number_of_missing: 0,
            number_of_coded_values: 0,
            tables_version: None,
            table2_version: None,
            local_tables_version: None,
            significance_of_reference_time: None,
            production_status: None,
            type_of_processed_data: None,
            type_of_generating_process: None,
            background_process: None,
            generating_process_identifier: None,
            missing_value_management_used: None,
            primary_missing_value_substitute: None,
            secondary_missing_value_substitute: None,
            md5_grid_section: hash.to_string(),
            number: None,
            total_number: None,
            direction_number: None,
            frequency_number: None,
            number_of_directions: None,
            number_of_frequencies: None,
            has_pv: false,
            pv: None,
            gen_vert_height_coords: None,
            satellite: None,
            local: None,
            specialized_pdt: None,
            pdt_supported: true,
            calendar_id_present: false,
            calendar_identification_template_number: None,
            type_of_calendar: None,
            paleontological_offset: None,
            msg_offset: offset,
            msg_len: 100,
            sub_index: 0,
        };
        let metas = vec![
            make_meta("0123456789abcdef0123456789abcdef", 0),
            make_meta("fedcba9876543210fedcba9876543210", 128),
        ];
        assert!(validate_grid_hash(&metas, &[0], "0123456789ABCDEF0123456789ABCDEF").is_ok());
        let err =
            validate_grid_hash(&metas, &[0, 1], "0123456789abcdef0123456789abcdef").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("md5GridSection mismatch"));
        assert!(msg.contains("msgOffset=128"));
    }

    #[test]
    fn polar_cap_extreme_vertex_and_horizontal_edge_on_prime_meridian() {
        let ll_grid = GridInfo {
            grid_type: "regular_ll".to_string(),
            number_of_points: 36 * 19,
            ni: Some(36),
            nj: Some(19),
            lat_first: Some(90.0),
            lat_last: Some(-90.0),
            lon_first: Some(0.0),
            lon_last: Some(350.0),
            di: Some(10.0),
            dj: Some(10.0),
            ..GridInfo::default()
        };

        // South polar cap with northernmost vertex at (-70.0, 0.0)
        let sp_vertex =
            GeoPolygon::new(&[(-70.0, 0.0), (-80.0, 90.0), (-80.0, 180.0), (-80.0, 270.0)])
                .unwrap();
        assert!(sp_vertex.is_polar());
        assert!(sp_vertex.contains_point(-70.0, 0.0));
        assert!(!sp_vertex.contains_point(-70.0, 90.0));
        assert!(!sp_vertex.contains_point(-70.0, 180.0));
        assert!(!sp_vertex.contains_point(-70.0, 270.0));
        assert!(sp_vertex.contains_point(-80.0, 180.0));
        assert!(sp_vertex.contains_point(-90.0, 0.0));
        let plan_sp_v = plan_polygon_ranges(&ll_grid, &sp_vertex, true).unwrap();
        let lons_at_m70: Vec<f64> = plan_sp_v
            .latitudes
            .iter()
            .zip(plan_sp_v.longitudes.iter())
            .filter(|(&la, _)| (la - (-70.0)).abs() < 1e-6)
            .map(|(_, &lo)| lo)
            .collect();
        assert_eq!(lons_at_m70, vec![0.0]);

        // South polar cap with horizontal edge [350, 10] at lat = -70.0
        let sp_edge = GeoPolygon::new(&[
            (-70.0, 350.0),
            (-70.0, 10.0),
            (-80.0, 90.0),
            (-80.0, 180.0),
            (-80.0, 270.0),
        ])
        .unwrap();
        assert!(sp_edge.is_polar());
        assert!(sp_edge.contains_point(-70.0, 0.0));
        assert!(sp_edge.contains_point(-70.0, 350.0));
        assert!(sp_edge.contains_point(-70.0, 10.0));
        assert!(!sp_edge.contains_point(-70.0, 90.0));
        assert!(!sp_edge.contains_point(-70.0, 180.0));
        assert!(!sp_edge.contains_point(-70.0, 270.0));
        let plan_sp_e = plan_polygon_ranges(&ll_grid, &sp_edge, true).unwrap();
        let mut lons_m70_e: Vec<f64> = plan_sp_e
            .latitudes
            .iter()
            .zip(plan_sp_e.longitudes.iter())
            .filter(|(&la, _)| (la - (-70.0)).abs() < 1e-6)
            .map(|(_, &lo)| lo)
            .collect();
        lons_m70_e.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(lons_m70_e, vec![0.0, 10.0, 350.0]);

        // North polar cap with southernmost vertex at (70.0, 0.0)
        let np_vertex =
            GeoPolygon::new(&[(70.0, 0.0), (80.0, 90.0), (80.0, 180.0), (80.0, 270.0)]).unwrap();
        assert!(np_vertex.is_polar());
        assert!(np_vertex.contains_point(70.0, 0.0));
        assert!(!np_vertex.contains_point(70.0, 90.0));
        assert!(!np_vertex.contains_point(70.0, 180.0));
        assert!(!np_vertex.contains_point(70.0, 270.0));
        assert!(np_vertex.contains_point(80.0, 180.0));
        assert!(np_vertex.contains_point(90.0, 0.0));
        let plan_np_v = plan_polygon_ranges(&ll_grid, &np_vertex, true).unwrap();
        let lons_at_p70: Vec<f64> = plan_np_v
            .latitudes
            .iter()
            .zip(plan_np_v.longitudes.iter())
            .filter(|(&la, _)| (la - 70.0).abs() < 1e-6)
            .map(|(_, &lo)| lo)
            .collect();
        assert_eq!(lons_at_p70, vec![0.0]);

        // North polar cap with horizontal edge [350, 10] at lat = 70.0
        let np_edge = GeoPolygon::new(&[
            (70.0, 350.0),
            (70.0, 10.0),
            (80.0, 90.0),
            (80.0, 180.0),
            (80.0, 270.0),
        ])
        .unwrap();
        assert!(np_edge.is_polar());
        assert!(np_edge.contains_point(70.0, 0.0));
        assert!(np_edge.contains_point(70.0, 350.0));
        assert!(np_edge.contains_point(70.0, 10.0));
        assert!(!np_edge.contains_point(70.0, 90.0));
        assert!(!np_edge.contains_point(70.0, 180.0));
        assert!(!np_edge.contains_point(70.0, 270.0));
    }

    #[test]
    fn nearest_point_index_skips_off_disk_and_negative_nan() {
        use crate::projections::{EarthShape, ProjectionGrid, ScanningMode, SpaceViewGrid};

        // 5x5 space_view with off-disk NaN corners and valid central points
        let sv = SpaceViewGrid {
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
            earth: EarthShape::Sphere {
                shape_code: 6,
                radius_m: 6_371_229.0,
            },
            scanning: ScanningMode::default(),
            res_flags: 0x30,
        };
        let valid_grid = GridInfo {
            grid_type: "space_view".to_string(),
            number_of_points: 25,
            ni: Some(5),
            nj: Some(5),
            projection: Some(ProjectionGrid::SpaceView(sv.clone())),
            ..GridInfo::default()
        };
        let (idx, lat, lon) = nearest_point_index(&valid_grid, 0.0, 9.5).unwrap();
        assert!(lat.is_finite() && lon.is_finite());
        assert_eq!(idx, 12);

        // Off-disk crop (all points NaN) must return Err(InvalidData), never Ok((0, NaN, NaN))
        let off_disk_sv = SpaceViewGrid {
            xp: 100.0,
            yp: 100.0,
            ..sv
        };
        let off_disk_grid = GridInfo {
            grid_type: "space_view".to_string(),
            number_of_points: 25,
            ni: Some(5),
            nj: Some(5),
            projection: Some(ProjectionGrid::SpaceView(off_disk_sv)),
            ..GridInfo::default()
        };
        assert!(nearest_point_index(&off_disk_grid, 0.0, 9.5).is_err());

        // Verify valid_grid indeed has off-disk NaN corners
        let coords = build_grid_coordinates(&valid_grid).unwrap();
        if let GridCoordinates::Regular2D {
            latitudes,
            longitudes,
            ..
        } = coords
        {
            assert!(latitudes[0].is_nan());
            assert!(!longitudes.is_empty());
        } else {
            unreachable!();
        }
    }

    #[test]
    fn nearest_point_index_spherical_cap_bound_and_healpix_nside_guard() {
        // 1. Spherical cap half-width exactness proof
        let cap_dlon = spherical_cap_dlon_deg(86.9, 2.0);
        assert!(cap_dlon > 40.19 && cap_dlon < 40.20);
        // Point (87.60, 38.5) is strictly closer to (86.9, 0.0) than (84.95, 0.0)
        let q = latlon_to_unit_xyz(86.9, 0.0);
        let d_corner = dot3(q, latlon_to_unit_xyz(87.60, 38.5));
        let d_south = dot3(q, latlon_to_unit_xyz(84.95, 0.0));
        assert!(d_corner > d_south);
        assert!(38.5 < cap_dlon);

        // Construct sparse regional reduced_gg where the true nearest point lies in the
        // spherical-cap corner outside d_lat / cos(q_lat) (step d_lat=12.5 at q_lat=73.8)
        let n = 40usize;
        let full_lats = gaussian_latitudes(n).unwrap();
        let grid = GridInfo {
            grid_type: "reduced_gg".to_string(),
            number_of_points: 12,
            n: Some(n as u32),
            pl: Some(Arc::from(vec![4u32, 0, 0, 0, 0, 0, 0, 8])),
            lat_first: Some(full_lats[5]),
            lat_last: Some(full_lats[12]),
            lon_first: Some(0.0),
            lon_last: Some(315.0),
            ..GridInfo::default()
        };
        let q_lat = 73.8_f64;
        let q_lon = 44.9_f64;
        let q_xyz = latlon_to_unit_xyz(q_lat, q_lon);
        let coords = build_grid_coordinates(&grid).unwrap();
        let (exp_idx, exp_lat, exp_lon) = match coords {
            GridCoordinates::Reduced1D {
                latitudes,
                longitudes,
            } => latitudes
                .iter()
                .zip(longitudes.iter())
                .enumerate()
                .max_by(|(_, (&la, &lo)), (_, (&lb, &lob))| {
                    dot3(q_xyz, latlon_to_unit_xyz(la, lo))
                        .total_cmp(&dot3(q_xyz, latlon_to_unit_xyz(lb, lob)))
                })
                .map(|(i, (&la, &lo))| (i, la, lo))
                .unwrap(),
            _ => unreachable!(),
        };
        let (got_idx, got_lat, got_lon) = nearest_point_index(&grid, q_lat, q_lon).unwrap();
        assert_eq!(got_idx, exp_idx);
        assert!((got_lat - exp_lat).abs() < 1e-12);
        assert!((got_lon - exp_lon).abs() < 1e-12);

        // 2. Malformed HEALPix nside values must return Err(InvalidData), never overflow/OOM
        let poly = GeoPolygon::new(&[(0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (10.0, 0.0)]).unwrap();
        for bad_nside in [0u32, 100_000_000, 1_239_850_263, u32::MAX] {
            let bad_hp = GridInfo {
                grid_type: "healpix".to_string(),
                number_of_points: 192,
                n: Some(bad_nside),
                lon_first: Some(45.0),
                ordering_convention: Some("ring".to_string()),
                ..GridInfo::default()
            };
            assert!(plan_polygon_ranges(&bad_hp, &poly, false).is_err());
            assert!(plan_bbox_ranges(&bad_hp, -10.0, 10.0, 0.0, 20.0, false).is_err());
            assert!(nearest_point_index(&bad_hp, 0.0, 45.0).is_err());
        }
    }

    #[test]
    fn coalesce_point_indices_matches_slice_and_iterator_callers() {
        assert_eq!(
            coalesce_point_indices(std::iter::empty()),
            (vec![], vec![], 0)
        );

        let pts = [10usize, 5, 11, 5, 2, 12, 3, 10];
        let expected_ranges = vec![
            RangeSpec { start: 2, len: 2 },
            RangeSpec { start: 5, len: 1 },
            RangeSpec { start: 10, len: 3 },
        ];
        // Unique sorted values: [2, 3, 5, 10, 11, 12]
        let expected_gather = vec![3, 2, 4, 2, 0, 5, 1, 3];

        // Slice-based caller pattern (gribx-py)
        let from_slice = coalesce_point_indices(pts.iter().copied());
        assert_eq!(
            from_slice,
            (expected_ranges.clone(), expected_gather.clone(), 6)
        );

        // Iterator-mapped caller pattern (nearest.rs)
        let wrapped: Vec<(usize, usize)> = pts.iter().copied().enumerate().collect();
        let from_iter = coalesce_point_indices(wrapped.iter().map(|&(_, idx)| idx));
        assert_eq!(from_iter, from_slice);

        // Verify gather_map reconstructs original point indices from coalesced ranges
        let expanded: Vec<usize> = from_slice
            .0
            .iter()
            .flat_map(|r| r.start..r.start + r.len)
            .collect();
        assert_eq!(expanded.len(), from_slice.2);
        let reconstructed: Vec<usize> = from_slice.1.iter().map(|&g| expanded[g]).collect();
        assert_eq!(reconstructed, pts);
    }
}
