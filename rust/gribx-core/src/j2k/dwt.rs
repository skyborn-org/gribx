//! ISO/IEC 15444-1 Annex F 5/3 reversible (`i64`) and 9/7 irreversible (`f64`)
//! 1D/2D lifting DWT + Annex B.5 exact subband bounding boxes.

/// Subband orientation within a resolution level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubbandOrientation {
    Ll,
    Hl,
    Lh,
    Hh,
}

impl SubbandOrientation {
    /// Gain exponent `gain_b` (`0` for LL, `1` for HL/LH, `2` for HH).
    #[inline]
    pub const fn gain(self) -> u8 {
        match self {
            Self::Ll => 0,
            Self::Hl | Self::Lh => 1,
            Self::Hh => 2,
        }
    }

    #[inline]
    pub const fn x0b(self) -> usize {
        match self {
            Self::Ll | Self::Lh => 0,
            Self::Hl | Self::Hh => 1,
        }
    }

    #[inline]
    pub const fn y0b(self) -> usize {
        match self {
            Self::Ll | Self::Hl => 0,
            Self::Lh | Self::Hh => 1,
        }
    }
}

/// Exact integer bounds `[x0, x1) x [y0, y1)` of a subband or resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x0: usize,
    pub x1: usize,
    pub y0: usize,
    pub y1: usize,
}

impl Rect {
    #[inline]
    pub const fn width(self) -> usize {
        self.x1.saturating_sub(self.x0)
    }

    #[inline]
    pub const fn height(self) -> usize {
        self.y1.saturating_sub(self.y0)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }

    #[inline]
    pub fn intersect(self, other: Self) -> Self {
        let x0 = self.x0.max(other.x0);
        let x1 = self.x1.min(other.x1);
        let y0 = self.y0.max(other.y0);
        let y1 = self.y1.min(other.y1);
        if x1 <= x0 || y1 <= y0 {
            Self {
                x0: 0,
                x1: 0,
                y0: 0,
                y1: 0,
            }
        } else {
            Self { x0, x1, y0, y1 }
        }
    }

    #[inline]
    pub fn expand_clamped(self, halo: usize, bounds: Self) -> Self {
        if self.is_empty() || bounds.is_empty() {
            return Self {
                x0: 0,
                x1: 0,
                y0: 0,
                y1: 0,
            };
        }
        Self {
            x0: self.x0.saturating_sub(halo).max(bounds.x0),
            x1: self.x1.saturating_add(halo).min(bounds.x1),
            y0: self.y0.saturating_sub(halo).max(bounds.y0),
            y1: self.y1.saturating_add(halo).min(bounds.y1),
        }
    }
}

/// Per-resolution ROI window and subband bounds for partial inverse DWT.
#[derive(Clone, Copy, Debug, Default)]
pub struct DwtRoiLevel {
    pub win: Rect,
    pub need: Rect,
    pub prev_need: Rect,
    pub hl_need: Rect,
    pub lh_need: Rect,
    pub hh_need: Rect,
}

/// Multi-level inverse DWT ROI plan mapping a target tile rectangle to exact subband windows.
#[derive(Clone, Debug)]
pub struct DwtRoiPlan {
    pub ll_need: Rect,
    /// Ordered from resolution `1` (`levels[0]`) up to `nl` (`levels[nl - 1]`).
    pub levels: Vec<DwtRoiLevel>,
}

impl DwtRoiPlan {
    /// Compute exact per-level subband windows required to reconstruct `req` inside `tile`
    /// bit-for-bit identically to full-tile DWT (`wavelet == 1` uses 5/3 halo `2`; `0` uses 9/7 halo `4`).
    pub fn build(tile: Rect, nl: u8, req: Rect, wavelet: u8) -> Self {
        let clamped = req.intersect(tile);
        if nl == 0 || clamped.is_empty() {
            return Self {
                ll_need: clamped,
                levels: Vec::new(),
            };
        }
        let halo = if wavelet == 1 { 2usize } else { 4usize };
        let mut levels = vec![DwtRoiLevel::default(); nl as usize];
        let mut cur_need = clamped;
        for res in (1..=nl).rev() {
            let rb = resolution_bounds(tile, nl, res);
            let win = cur_need.expand_clamped(halo, rb);
            let prev_need = Rect {
                x0: ceil_div2(win.x0),
                x1: ceil_div2(win.x1),
                y0: ceil_div2(win.y0),
                y1: ceil_div2(win.y1),
            };
            let hl_need = Rect {
                x0: floor_div2(win.x0),
                x1: floor_div2(win.x1),
                y0: prev_need.y0,
                y1: prev_need.y1,
            };
            let lh_need = Rect {
                x0: prev_need.x0,
                x1: prev_need.x1,
                y0: floor_div2(win.y0),
                y1: floor_div2(win.y1),
            };
            let hh_need = Rect {
                x0: hl_need.x0,
                x1: hl_need.x1,
                y0: lh_need.y0,
                y1: lh_need.y1,
            };
            levels[res as usize - 1] = DwtRoiLevel {
                win,
                need: cur_need,
                prev_need,
                hl_need,
                lh_need,
                hh_need,
            };
            cur_need = prev_need;
        }
        Self {
            ll_need: cur_need,
            levels,
        }
    }

    /// Return the exact subband rect needed for each subband in `build_subbands(tile, nl)` order.
    pub fn subband_needs(&self) -> Vec<Rect> {
        let mut out = Vec::with_capacity(1 + 3 * self.levels.len());
        out.push(self.ll_need);
        for lev in &self.levels {
            out.push(lev.hl_need);
            out.push(lev.lh_need);
            out.push(lev.hh_need);
        }
        out
    }
}

impl Default for Rect {
    fn default() -> Self {
        Self {
            x0: 0,
            x1: 0,
            y0: 0,
            y1: 0,
        }
    }
}

/// Metadata for a single subband in a tile-component.
#[derive(Clone, Copy, Debug)]
pub struct SubbandGeom {
    pub orientation: SubbandOrientation,
    /// Resolution level `0..=nl`.
    pub res: u8,
    /// Decomposition level `n_b` (`1..=nl`, or `nl` for `LL`).
    pub decomp_level: u8,
    pub bounds: Rect,
}

#[inline]
pub fn ceil_div2(x: usize) -> usize {
    x.div_ceil(2)
}

#[inline]
pub fn floor_div2(x: usize) -> usize {
    x / 2
}

#[inline]
pub fn ceil_div_pow2(x: usize, shift: u8) -> usize {
    if shift == 0 {
        return x;
    }
    if shift >= 64 {
        return usize::from(x > 0);
    }
    let add = (1u64 << shift) - 1;
    usize::try_from(((x as u64).saturating_add(add)) >> shift).unwrap_or(usize::MAX)
}

/// Compute resolution `r` (`0..=nl`) bounds `[trx0, trx1) x [try0, try1)` per ISO Eq. B-14.
#[inline]
pub fn resolution_bounds(tile: Rect, nl: u8, r: u8) -> Rect {
    let shift = nl - r;
    Rect {
        x0: ceil_div_pow2(tile.x0, shift),
        x1: ceil_div_pow2(tile.x1, shift),
        y0: ceil_div_pow2(tile.y0, shift),
        y1: ceil_div_pow2(tile.y1, shift),
    }
}

/// Compute subband bounds `[tbx0, tbx1) x [tby0, tby1)` per ISO Eq. B-15.
#[inline]
pub fn subband_bounds(tile: Rect, nl: u8, res: u8, orient: SubbandOrientation) -> Rect {
    if res == 0 {
        debug_assert_eq!(orient, SubbandOrientation::Ll);
        return resolution_bounds(tile, nl, 0);
    }
    let parent = resolution_bounds(tile, nl, res);
    let (x0, x1) = match orient.x0b() {
        0 => (ceil_div2(parent.x0), ceil_div2(parent.x1)),
        _ => (floor_div2(parent.x0), floor_div2(parent.x1)),
    };
    let (y0, y1) = match orient.y0b() {
        0 => (ceil_div2(parent.y0), ceil_div2(parent.y1)),
        _ => (floor_div2(parent.y0), floor_div2(parent.y1)),
    };
    Rect { x0, x1, y0, y1 }
}

/// Build the flat ordered list of subbands for a tile-component (`LL_NL`, then for `r = 1..=NL`: `HL, LH, HH`).
pub fn build_subbands(tile: Rect, nl: u8) -> Vec<SubbandGeom> {
    let mut out = Vec::with_capacity(1 + 3 * nl as usize);
    out.push(SubbandGeom {
        orientation: SubbandOrientation::Ll,
        res: 0,
        decomp_level: nl,
        bounds: subband_bounds(tile, nl, 0, SubbandOrientation::Ll),
    });
    for res in 1..=nl {
        let decomp_level = nl - res + 1;
        for orient in [
            SubbandOrientation::Hl,
            SubbandOrientation::Lh,
            SubbandOrientation::Hh,
        ] {
            out.push(SubbandGeom {
                orientation: orient,
                res,
                decomp_level,
                bounds: subband_bounds(tile, nl, res, orient),
            });
        }
    }
    out
}

#[inline(always)]
fn lift_53_step<const ADD: bool, const ROUND: i64, const SHIFT: u8>(buf: &mut [i64], start: usize) {
    let n = buf.len();
    debug_assert!(n >= 2);
    let mut k = if start == 0 {
        let delta = (buf[1] + buf[1] + ROUND) >> SHIFT;
        if ADD {
            buf[0] += delta;
        } else {
            buf[0] -= delta;
        }
        2
    } else {
        1
    };
    while k >= 1 && k + 1 < n {
        let delta = (buf[k - 1] + buf[k + 1] + ROUND) >> SHIFT;
        if ADD {
            buf[k] += delta;
        } else {
            buf[k] -= delta;
        }
        k += 2;
    }
    if k == n - 1 {
        let delta = (buf[n - 2] + buf[n - 2] + ROUND) >> SHIFT;
        if ADD {
            buf[n - 1] += delta;
        } else {
            buf[n - 1] -= delta;
        }
    }
}

#[inline(always)]
fn lift_97_step<const SUB: bool>(buf: &mut [f64], start: usize, coeff: f64) {
    let n = buf.len();
    debug_assert!(n >= 2);
    let mut k = if start == 0 {
        let delta = coeff * (buf[1] + buf[1]);
        if SUB {
            buf[0] -= delta;
        } else {
            buf[0] += delta;
        }
        2
    } else {
        1
    };
    while k >= 1 && k + 1 < n {
        let delta = coeff * (buf[k - 1] + buf[k + 1]);
        if SUB {
            buf[k] -= delta;
        } else {
            buf[k] += delta;
        }
        k += 2;
    }
    if k == n - 1 {
        let delta = coeff * (buf[n - 2] + buf[n - 2]);
        if SUB {
            buf[n - 1] -= delta;
        } else {
            buf[n - 1] += delta;
        }
    }
}

/// 1D forward 5/3 reversible DWT in `i64` on `[i0, i1)` (`buf.len() == i1 - i0`).
/// Splits into `low` (`ceil(i1/2) - ceil(i0/2)`) and `high` (`floor(i1/2) - floor(i0/2)`).
pub fn dwt_53_forward_1d(buf: &mut [i64], i0: usize, low: &mut [i64], high: &mut [i64]) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        if i0 & 1 == 0 {
            low[0] = buf[0];
        } else {
            high[0] = buf[0] << 1;
        }
        return;
    }

    let first_odd = (i0 & 1) ^ 1;
    let first_even = i0 & 1;

    // Step 1: High-pass prediction at global odd positions.
    lift_53_step::<false, 0, 1>(buf, first_odd);
    // Step 2: Low-pass update at global even positions.
    lift_53_step::<true, 2, 2>(buf, first_even);

    // De-interleave into low & high.
    let mut li = 0usize;
    let mut hi = 0usize;
    for (idx, &v) in buf.iter().enumerate() {
        if (i0 + idx) & 1 == 0 {
            low[li] = v;
            li += 1;
        } else {
            high[hi] = v;
            hi += 1;
        }
    }
}

/// 1D inverse 5/3 reversible DWT in `i64` reconstructing `[i0, i0 + out.len())`.
pub fn dwt_53_inverse_1d(low: &[i64], high: &[i64], i0: usize, out: &mut [i64]) {
    let n = out.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        if i0 & 1 == 0 {
            out[0] = low[0];
        } else {
            out[0] = high[0] >> 1;
        }
        return;
    }

    let mut li = 0usize;
    let mut hi = 0usize;
    for (idx, slot) in out.iter_mut().enumerate() {
        if (i0 + idx) & 1 == 0 {
            *slot = low[li];
            li += 1;
        } else {
            *slot = high[hi];
            hi += 1;
        }
    }

    let first_even = i0 & 1;
    let first_odd = (i0 & 1) ^ 1;

    // Step 1: Undo low-pass update.
    lift_53_step::<false, 2, 2>(out, first_even);
    // Step 2: Undo high-pass prediction.
    lift_53_step::<true, 0, 1>(out, first_odd);
}

// Exact ISO/IEC 15444-1 Table F.4 9/7 lifting constants.
const ALPHA: f64 = -1.586134342059924;
const BETA: f64 = -0.052980118572961;
const GAMMA: f64 = 0.882911075530934;
const DELTA: f64 = 0.443506852043971;
const K_97: f64 = 1.230174104914001;
const INV_K_97: f64 = 1.0 / K_97;

/// 1D forward 9/7 irreversible DWT in `f64` on `[i0, i0 + buf.len())`.
pub fn dwt_97_forward_1d(buf: &mut [f64], i0: usize, low: &mut [f64], high: &mut [f64]) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        if i0 & 1 == 0 {
            low[0] = buf[0];
        } else {
            high[0] = buf[0] * 2.0;
        }
        return;
    }

    let first_odd = (i0 & 1) ^ 1;
    let first_even = i0 & 1;

    lift_97_step::<false>(buf, first_odd, ALPHA);
    lift_97_step::<false>(buf, first_even, BETA);
    lift_97_step::<false>(buf, first_odd, GAMMA);
    lift_97_step::<false>(buf, first_even, DELTA);

    let mut li = 0usize;
    let mut hi = 0usize;
    for (idx, &v) in buf.iter().enumerate() {
        if (i0 + idx) & 1 == 0 {
            low[li] = v * INV_K_97;
            li += 1;
        } else {
            high[hi] = v * K_97;
            hi += 1;
        }
    }
}

/// 1D inverse 9/7 irreversible DWT in `f64` reconstructing `[i0, i0 + out.len())`.
pub fn dwt_97_inverse_1d(low: &[f64], high: &[f64], i0: usize, out: &mut [f64]) {
    let n = out.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        if i0 & 1 == 0 {
            out[0] = low[0];
        } else {
            out[0] = high[0] * 0.5;
        }
        return;
    }

    let mut li = 0usize;
    let mut hi = 0usize;
    for (idx, slot) in out.iter_mut().enumerate() {
        if (i0 + idx) & 1 == 0 {
            *slot = low[li] * K_97;
            li += 1;
        } else {
            *slot = high[hi] * INV_K_97;
            hi += 1;
        }
    }

    let first_even = i0 & 1;
    let first_odd = (i0 & 1) ^ 1;

    lift_97_step::<true>(out, first_even, DELTA);
    lift_97_step::<true>(out, first_odd, GAMMA);
    lift_97_step::<true>(out, first_even, BETA);
    lift_97_step::<true>(out, first_odd, ALPHA);
}

/// 2D forward 5/3 reversible DWT across `nl` decomposition levels (ISO `2D_SD`: vertical then horizontal).
/// Returns one `Vec<i64>` per subband in `build_subbands(tile, nl)` order.
pub fn dwt_53_forward_2d(data: &[i64], tile: Rect, nl: u8) -> Vec<Vec<i64>> {
    let subbands = build_subbands(tile, nl);
    let mut out = vec![Vec::new(); subbands.len()];
    if tile.is_empty() {
        return out;
    }

    let mut cur = data.to_vec();
    let mut cur_rect = tile;

    for lev in 0..nl {
        let res = nl - lev;
        let w = cur_rect.width();
        let h = cur_rect.height();

        let ll_rect = resolution_bounds(tile, nl, res - 1);
        let hl_rect = subband_bounds(tile, nl, res, SubbandOrientation::Hl);
        let lh_rect = subband_bounds(tile, nl, res, SubbandOrientation::Lh);

        let lw = ll_rect.width();
        let hw = hl_rect.width();
        let lh_h = lh_rect.height();
        let ll_h = ll_rect.height();

        // Step 1 (ISO 2D_SD): Vertical 1D DWT on each column -> `l_rows` (`w x ll_h`) and `h_rows` (`w x lh_h`).
        let mut l_rows = vec![0i64; w * ll_h];
        let mut h_rows = vec![0i64; w * lh_h];
        let mut col_buf = vec![0i64; h];
        let mut col_l = vec![0i64; ll_h];
        let mut col_h = vec![0i64; lh_h];
        for x in 0..w {
            for y in 0..h {
                col_buf[y] = cur[y * w + x];
            }
            dwt_53_forward_1d(&mut col_buf, cur_rect.y0, &mut col_l, &mut col_h);
            for y in 0..ll_h {
                l_rows[y * w + x] = col_l[y];
            }
            for y in 0..lh_h {
                h_rows[y * w + x] = col_h[y];
            }
        }

        // Step 2: Horizontal 1D DWT on `l_rows` -> LL (`lw x ll_h`) + HL (`hw x ll_h`).
        let mut ll = vec![0i64; lw * ll_h];
        let mut hl = vec![0i64; hw * ll_h];
        let mut row_buf = vec![0i64; w];
        for y in 0..ll_h {
            row_buf.copy_from_slice(&l_rows[y * w..(y + 1) * w]);
            dwt_53_forward_1d(
                &mut row_buf,
                cur_rect.x0,
                &mut ll[y * lw..(y + 1) * lw],
                &mut hl[y * hw..(y + 1) * hw],
            );
        }

        // Step 3: Horizontal 1D DWT on `h_rows` -> LH (`lw x lh_h`) + HH (`hw x lh_h`).
        let mut lh = vec![0i64; lw * lh_h];
        let mut hh = vec![0i64; hw * lh_h];
        for y in 0..lh_h {
            row_buf.copy_from_slice(&h_rows[y * w..(y + 1) * w]);
            dwt_53_forward_1d(
                &mut row_buf,
                cur_rect.x0,
                &mut lh[y * lw..(y + 1) * lw],
                &mut hh[y * hw..(y + 1) * hw],
            );
        }

        let base = 1 + 3 * (res as usize - 1);
        out[base] = hl;
        out[base + 1] = lh;
        out[base + 2] = hh;

        cur = ll;
        cur_rect = ll_rect;
    }

    out[0] = cur;
    out
}

/// 2D inverse 5/3 reversible DWT (ISO `2D_SR`: horizontal then vertical).
pub fn dwt_53_inverse_2d(subbands_data: &[Vec<i64>], tile: Rect, nl: u8) -> Vec<i64> {
    if tile.is_empty() {
        return Vec::new();
    }
    let mut cur = subbands_data[0].clone();
    let mut cur_rect = subband_bounds(tile, nl, 0, SubbandOrientation::Ll);

    for res in 1..=nl {
        let base = 1 + 3 * (res as usize - 1);
        let hl = &subbands_data[base];
        let lh = &subbands_data[base + 1];
        let hh = &subbands_data[base + 2];

        let next_rect = resolution_bounds(tile, nl, res);
        let w = next_rect.width();
        let h = next_rect.height();

        let lw = cur_rect.width();
        let ll_h = cur_rect.height();
        let hl_rect = subband_bounds(tile, nl, res, SubbandOrientation::Hl);
        let lh_rect = subband_bounds(tile, nl, res, SubbandOrientation::Lh);
        let hw = hl_rect.width();
        let lh_h = lh_rect.height();

        // Step 1 (ISO 2D_SR): Horizontal 1D inverse DWT -> `l_rows` (`w x ll_h`) and `h_rows` (`w x lh_h`).
        let mut l_rows = vec![0i64; w * ll_h];
        let mut h_rows = vec![0i64; w * lh_h];
        for y in 0..ll_h {
            dwt_53_inverse_1d(
                &cur[y * lw..(y + 1) * lw],
                &hl[y * hw..(y + 1) * hw],
                next_rect.x0,
                &mut l_rows[y * w..(y + 1) * w],
            );
        }
        for y in 0..lh_h {
            dwt_53_inverse_1d(
                &lh[y * lw..(y + 1) * lw],
                &hh[y * hw..(y + 1) * hw],
                next_rect.x0,
                &mut h_rows[y * w..(y + 1) * w],
            );
        }

        // Step 2: Vertical 1D inverse DWT -> `next` (`w x h`).
        let mut next = vec![0i64; w * h];
        let mut col_l = vec![0i64; ll_h];
        let mut col_h = vec![0i64; lh_h];
        let mut col_out = vec![0i64; h];
        for x in 0..w {
            for y in 0..ll_h {
                col_l[y] = l_rows[y * w + x];
            }
            for y in 0..lh_h {
                col_h[y] = h_rows[y * w + x];
            }
            dwt_53_inverse_1d(&col_l, &col_h, next_rect.y0, &mut col_out);
            for y in 0..h {
                next[y * w + x] = col_out[y];
            }
        }

        cur = next;
        cur_rect = next_rect;
    }

    cur
}

/// 2D forward 9/7 irreversible DWT in `f64` across `nl` decomposition levels (ISO `2D_SD`: vertical then horizontal).
pub fn dwt_97_forward_2d(data: &[f64], tile: Rect, nl: u8) -> Vec<Vec<f64>> {
    let subbands = build_subbands(tile, nl);
    let mut out = vec![Vec::new(); subbands.len()];
    if tile.is_empty() {
        return out;
    }

    let mut cur = data.to_vec();
    let mut cur_rect = tile;

    for lev in 0..nl {
        let res = nl - lev;
        let w = cur_rect.width();
        let h = cur_rect.height();

        let ll_rect = resolution_bounds(tile, nl, res - 1);
        let hl_rect = subband_bounds(tile, nl, res, SubbandOrientation::Hl);
        let lh_rect = subband_bounds(tile, nl, res, SubbandOrientation::Lh);

        let lw = ll_rect.width();
        let hw = hl_rect.width();
        let ll_h = ll_rect.height();
        let lh_h = lh_rect.height();

        let mut l_rows = vec![0.0_f64; w * ll_h];
        let mut h_rows = vec![0.0_f64; w * lh_h];
        let mut col_buf = vec![0.0_f64; h];
        let mut col_l = vec![0.0_f64; ll_h];
        let mut col_h = vec![0.0_f64; lh_h];
        for x in 0..w {
            for y in 0..h {
                col_buf[y] = cur[y * w + x];
            }
            dwt_97_forward_1d(&mut col_buf, cur_rect.y0, &mut col_l, &mut col_h);
            for y in 0..ll_h {
                l_rows[y * w + x] = col_l[y];
            }
            for y in 0..lh_h {
                h_rows[y * w + x] = col_h[y];
            }
        }

        let mut ll = vec![0.0_f64; lw * ll_h];
        let mut hl = vec![0.0_f64; hw * ll_h];
        let mut row_buf = vec![0.0_f64; w];
        for y in 0..ll_h {
            row_buf.copy_from_slice(&l_rows[y * w..(y + 1) * w]);
            dwt_97_forward_1d(
                &mut row_buf,
                cur_rect.x0,
                &mut ll[y * lw..(y + 1) * lw],
                &mut hl[y * hw..(y + 1) * hw],
            );
        }

        let mut lh = vec![0.0_f64; lw * lh_h];
        let mut hh = vec![0.0_f64; hw * lh_h];
        for y in 0..lh_h {
            row_buf.copy_from_slice(&h_rows[y * w..(y + 1) * w]);
            dwt_97_forward_1d(
                &mut row_buf,
                cur_rect.x0,
                &mut lh[y * lw..(y + 1) * lw],
                &mut hh[y * hw..(y + 1) * hw],
            );
        }

        let base = 1 + 3 * (res as usize - 1);
        out[base] = hl;
        out[base + 1] = lh;
        out[base + 2] = hh;

        cur = ll;
        cur_rect = ll_rect;
    }

    out[0] = cur;
    out
}

/// 2D inverse 9/7 irreversible DWT in `f64` (ISO `2D_SR`: horizontal then vertical).
pub fn dwt_97_inverse_2d(subbands_data: &[Vec<f64>], tile: Rect, nl: u8) -> Vec<f64> {
    if tile.is_empty() {
        return Vec::new();
    }
    let mut cur = subbands_data[0].clone();
    let mut cur_rect = subband_bounds(tile, nl, 0, SubbandOrientation::Ll);

    for res in 1..=nl {
        let base = 1 + 3 * (res as usize - 1);
        let hl = &subbands_data[base];
        let lh = &subbands_data[base + 1];
        let hh = &subbands_data[base + 2];

        let next_rect = resolution_bounds(tile, nl, res);
        let w = next_rect.width();
        let h = next_rect.height();

        let lw = cur_rect.width();
        let ll_h = cur_rect.height();
        let hl_rect = subband_bounds(tile, nl, res, SubbandOrientation::Hl);
        let lh_rect = subband_bounds(tile, nl, res, SubbandOrientation::Lh);
        let hw = hl_rect.width();
        let lh_h = lh_rect.height();

        let mut l_rows = vec![0.0_f64; w * ll_h];
        let mut h_rows = vec![0.0_f64; w * lh_h];
        for y in 0..ll_h {
            dwt_97_inverse_1d(
                &cur[y * lw..(y + 1) * lw],
                &hl[y * hw..(y + 1) * hw],
                next_rect.x0,
                &mut l_rows[y * w..(y + 1) * w],
            );
        }
        for y in 0..lh_h {
            dwt_97_inverse_1d(
                &lh[y * lw..(y + 1) * lw],
                &hh[y * hw..(y + 1) * hw],
                next_rect.x0,
                &mut h_rows[y * w..(y + 1) * w],
            );
        }

        let mut next = vec![0.0_f64; w * h];
        let mut col_l = vec![0.0_f64; ll_h];
        let mut col_h = vec![0.0_f64; lh_h];
        let mut col_out = vec![0.0_f64; h];
        for x in 0..w {
            for y in 0..ll_h {
                col_l[y] = l_rows[y * w + x];
            }
            for y in 0..lh_h {
                col_h[y] = h_rows[y * w + x];
            }
            dwt_97_inverse_1d(&col_l, &col_h, next_rect.y0, &mut col_out);
            for y in 0..h {
                next[y * w + x] = col_out[y];
            }
        }

        cur = next;
        cur_rect = next_rect;
    }

    cur
}

fn dwt_inverse_2d_roi_impl<T: Copy + Default, F: Fn(&[T], &[T], usize, &mut [T])>(
    subbands_data: &[Vec<T>],
    plan: &DwtRoiPlan,
    inv_1d: F,
) -> Vec<T> {
    if plan.ll_need.is_empty() && plan.levels.is_empty() {
        return Vec::new();
    }
    let mut cur = subbands_data[0].clone();
    for (idx, lev) in plan.levels.iter().enumerate() {
        let res = idx + 1;
        let base = 1 + 3 * (res - 1);
        let hl = &subbands_data[base];
        let lh = &subbands_data[base + 1];
        let hh = &subbands_data[base + 2];

        let w = lev.win.width();
        let win_h = lev.win.height();
        let out_w = lev.need.width();
        let out_h = lev.need.height();
        if out_w == 0 || out_h == 0 || w == 0 || win_h == 0 {
            cur = Vec::new();
            continue;
        }
        let lw = lev.prev_need.width();
        let ll_h = lev.prev_need.height();
        let hw = lev.hl_need.width();
        let lh_h = lev.lh_need.height();

        let mut l_rows = vec![T::default(); w * ll_h];
        let mut h_rows = vec![T::default(); w * lh_h];
        for y in 0..ll_h {
            inv_1d(
                &cur[y * lw..(y + 1) * lw],
                &hl[y * hw..(y + 1) * hw],
                lev.win.x0,
                &mut l_rows[y * w..(y + 1) * w],
            );
        }
        for y in 0..lh_h {
            inv_1d(
                &lh[y * lw..(y + 1) * lw],
                &hh[y * hw..(y + 1) * hw],
                lev.win.x0,
                &mut h_rows[y * w..(y + 1) * w],
            );
        }

        let mut next = vec![T::default(); out_w * out_h];
        let mut col_l = vec![T::default(); ll_h];
        let mut col_h = vec![T::default(); lh_h];
        let mut col_out = vec![T::default(); win_h];
        let x_off = lev.need.x0 - lev.win.x0;
        let y_off = lev.need.y0 - lev.win.y0;
        for ox in 0..out_w {
            let wx = x_off + ox;
            for y in 0..ll_h {
                col_l[y] = l_rows[y * w + wx];
            }
            for y in 0..lh_h {
                col_h[y] = h_rows[y * w + wx];
            }
            inv_1d(&col_l, &col_h, lev.win.y0, &mut col_out);
            for oy in 0..out_h {
                next[oy * out_w + ox] = col_out[y_off + oy];
            }
        }
        cur = next;
    }
    cur
}

/// 2D cropped inverse 5/3 reversible DWT reconstructing ONLY `plan.levels.last().need`
/// (or `plan.ll_need` when `nl == 0`) bit-for-bit identically to [`dwt_53_inverse_2d`].
pub fn dwt_53_inverse_2d_roi(subbands_data: &[Vec<i64>], plan: &DwtRoiPlan) -> Vec<i64> {
    dwt_inverse_2d_roi_impl(subbands_data, plan, dwt_53_inverse_1d)
}

/// 2D cropped inverse 9/7 irreversible DWT reconstructing ONLY `plan.levels.last().need`
/// (or `plan.ll_need` when `nl == 0`) bit-for-bit identically to [`dwt_97_inverse_2d`].
pub fn dwt_97_inverse_2d_roi(subbands_data: &[Vec<f64>], plan: &DwtRoiPlan) -> Vec<f64> {
    dwt_inverse_2d_roi_impl(subbands_data, plan, dwt_97_inverse_1d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dwt_53_roundtrip_odd_even_and_1d_and_32bit() {
        for (x0, y0, w, h, nl) in [
            (0, 0, 1, 1, 0),
            (0, 0, 17, 1, 3),
            (0, 0, 1, 13, 3),
            (0, 0, 4, 3, 2),
            (0, 0, 33, 29, 4),
            (3, 5, 19, 11, 3),
        ] {
            let tile = Rect {
                x0,
                x1: x0 + w,
                y0,
                y1: y0 + h,
            };
            let mut input = Vec::with_capacity(w * h);
            for i in 0..(w * h) {
                // Full signed 32-bit range values to verify zero i32 overflow.
                let v = ((i as i64).wrapping_mul(1_103_515_245).wrapping_add(12345) & 0xFFFF_FFFF)
                    - 0x8000_0000;
                input.push(v);
            }
            let subs = dwt_53_forward_2d(&input, tile, nl);
            let recon = dwt_53_inverse_2d(&subs, tile, nl);
            assert_eq!(recon, input, "5/3 mismatch for {tile:?} nl={nl}");
        }
    }

    #[test]
    fn dwt_1d_strip_yields_empty_lh_hh() {
        let tile = Rect {
            x0: 0,
            x1: 15,
            y0: 0,
            y1: 1,
        };
        let subs = build_subbands(tile, 3);
        for sb in &subs {
            if matches!(
                sb.orientation,
                SubbandOrientation::Lh | SubbandOrientation::Hh
            ) {
                assert!(sb.bounds.is_empty(), "expected empty {sb:?}");
            }
        }
    }

    #[test]
    fn dwt_97_roundtrip_accuracy() {
        for (w, h, nl) in [(17, 1, 3), (1, 19, 3), (35, 27, 4)] {
            let tile = Rect {
                x0: 0,
                x1: w,
                y0: 0,
                y1: h,
            };
            let input: Vec<f64> = (0..w * h)
                .map(|i| ((i * 37 % 255) as f64) - 128.0)
                .collect();
            let subs = dwt_97_forward_2d(&input, tile, nl);
            let recon = dwt_97_inverse_2d(&subs, tile, nl);
            for (a, b) in input.iter().zip(recon.iter()) {
                assert!((a - b).abs() < 1e-9, "9/7 error too large: {a} vs {b}");
            }
        }
    }

    fn sym_ext_ref(idx: isize, n: usize) -> usize {
        let period = 2 * (n as isize - 1);
        let mut k = idx.rem_euclid(period);
        if k >= n as isize {
            k = period - k;
        }
        k as usize
    }

    fn dwt_53_forward_1d_ref(buf: &mut [i64], i0: usize, low: &mut [i64], high: &mut [i64]) {
        let n = buf.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            if i0 & 1 == 0 {
                low[0] = buf[0];
            } else {
                high[0] = buf[0] << 1;
            }
            return;
        }
        let first_odd = (i0 & 1) ^ 1;
        let first_even = i0 & 1;
        let mut k = first_odd;
        while k < n {
            buf[k] -=
                (buf[sym_ext_ref(k as isize - 1, n)] + buf[sym_ext_ref(k as isize + 1, n)]) >> 1;
            k += 2;
        }
        let mut k = first_even;
        while k < n {
            buf[k] +=
                (buf[sym_ext_ref(k as isize - 1, n)] + buf[sym_ext_ref(k as isize + 1, n)] + 2)
                    >> 2;
            k += 2;
        }
        let mut li = 0usize;
        let mut hi = 0usize;
        for (idx, &v) in buf.iter().enumerate() {
            if (i0 + idx) & 1 == 0 {
                low[li] = v;
                li += 1;
            } else {
                high[hi] = v;
                hi += 1;
            }
        }
    }

    fn dwt_53_inverse_1d_ref(low: &[i64], high: &[i64], i0: usize, out: &mut [i64]) {
        let n = out.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            if i0 & 1 == 0 {
                out[0] = low[0];
            } else {
                out[0] = high[0] >> 1;
            }
            return;
        }
        let mut li = 0usize;
        let mut hi = 0usize;
        for (idx, slot) in out.iter_mut().enumerate() {
            if (i0 + idx) & 1 == 0 {
                *slot = low[li];
                li += 1;
            } else {
                *slot = high[hi];
                hi += 1;
            }
        }
        let first_even = i0 & 1;
        let first_odd = (i0 & 1) ^ 1;
        let mut k = first_even;
        while k < n {
            out[k] -=
                (out[sym_ext_ref(k as isize - 1, n)] + out[sym_ext_ref(k as isize + 1, n)] + 2)
                    >> 2;
            k += 2;
        }
        let mut k = first_odd;
        while k < n {
            out[k] +=
                (out[sym_ext_ref(k as isize - 1, n)] + out[sym_ext_ref(k as isize + 1, n)]) >> 1;
            k += 2;
        }
    }

    fn dwt_97_forward_1d_ref(buf: &mut [f64], i0: usize, low: &mut [f64], high: &mut [f64]) {
        let n = buf.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            if i0 & 1 == 0 {
                low[0] = buf[0];
            } else {
                high[0] = buf[0] * 2.0;
            }
            return;
        }
        let first_odd = (i0 & 1) ^ 1;
        let first_even = i0 & 1;
        for (start, coeff) in [
            (first_odd, ALPHA),
            (first_even, BETA),
            (first_odd, GAMMA),
            (first_even, DELTA),
        ] {
            let mut k = start;
            while k < n {
                buf[k] += coeff
                    * (buf[sym_ext_ref(k as isize - 1, n)] + buf[sym_ext_ref(k as isize + 1, n)]);
                k += 2;
            }
        }
        let mut li = 0usize;
        let mut hi = 0usize;
        for (idx, &v) in buf.iter().enumerate() {
            if (i0 + idx) & 1 == 0 {
                low[li] = v * INV_K_97;
                li += 1;
            } else {
                high[hi] = v * K_97;
                hi += 1;
            }
        }
    }

    fn dwt_97_inverse_1d_ref(low: &[f64], high: &[f64], i0: usize, out: &mut [f64]) {
        let n = out.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            if i0 & 1 == 0 {
                out[0] = low[0];
            } else {
                out[0] = high[0] * 0.5;
            }
            return;
        }
        let mut li = 0usize;
        let mut hi = 0usize;
        for (idx, slot) in out.iter_mut().enumerate() {
            if (i0 + idx) & 1 == 0 {
                *slot = low[li] * K_97;
                li += 1;
            } else {
                *slot = high[hi] * INV_K_97;
                hi += 1;
            }
        }
        let first_even = i0 & 1;
        let first_odd = (i0 & 1) ^ 1;
        for (start, coeff) in [
            (first_even, DELTA),
            (first_odd, GAMMA),
            (first_even, BETA),
            (first_odd, ALPHA),
        ] {
            let mut k = start;
            while k < n {
                out[k] -= coeff
                    * (out[sym_ext_ref(k as isize - 1, n)] + out[sym_ext_ref(k as isize + 1, n)]);
                k += 2;
            }
        }
    }

    #[test]
    fn dwt_1d_peeled_boundaries_match_sym_ext_reference_bit_for_bit() {
        for n in 1..=33usize {
            for i0 in 0..=1usize {
                let i1 = i0 + n;
                let low_len = ceil_div2(i1) - ceil_div2(i0);
                let high_len = floor_div2(i1) - floor_div2(i0);

                // 5/3 reversible DWT
                let orig_i64: Vec<i64> = (0..n)
                    .map(|k| ((k as i64) * 131 - 500) ^ ((k as i64 & 1) * 77))
                    .collect();
                let mut buf_fast = orig_i64.clone();
                let mut buf_ref = orig_i64.clone();
                let mut low_fast = vec![0i64; low_len];
                let mut high_fast = vec![0i64; high_len];
                let mut low_ref = vec![0i64; low_len];
                let mut high_ref = vec![0i64; high_len];
                dwt_53_forward_1d(&mut buf_fast, i0, &mut low_fast, &mut high_fast);
                dwt_53_forward_1d_ref(&mut buf_ref, i0, &mut low_ref, &mut high_ref);
                assert_eq!(low_fast, low_ref, "5/3 fwd low n={n} i0={i0}");
                assert_eq!(high_fast, high_ref, "5/3 fwd high n={n} i0={i0}");

                let mut rec_fast = vec![0i64; n];
                let mut rec_ref = vec![0i64; n];
                dwt_53_inverse_1d(&low_fast, &high_fast, i0, &mut rec_fast);
                dwt_53_inverse_1d_ref(&low_ref, &high_ref, i0, &mut rec_ref);
                assert_eq!(rec_fast, rec_ref, "5/3 inv n={n} i0={i0}");
                assert_eq!(rec_fast, orig_i64, "5/3 roundtrip n={n} i0={i0}");

                // 9/7 irreversible DWT (exact IEEE-754 bit parity)
                let orig_f64: Vec<f64> = (0..n)
                    .map(|k| ((k as f64) * 1.375 - 17.25) + ((k % 5) as f64) * 0.5)
                    .collect();
                let mut buf_f_fast = orig_f64.clone();
                let mut buf_f_ref = orig_f64.clone();
                let mut low_f_fast = vec![0.0_f64; low_len];
                let mut high_f_fast = vec![0.0_f64; high_len];
                let mut low_f_ref = vec![0.0_f64; low_len];
                let mut high_f_ref = vec![0.0_f64; high_len];
                dwt_97_forward_1d(&mut buf_f_fast, i0, &mut low_f_fast, &mut high_f_fast);
                dwt_97_forward_1d_ref(&mut buf_f_ref, i0, &mut low_f_ref, &mut high_f_ref);
                assert_eq!(
                    low_f_fast.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    low_f_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "9/7 fwd low bit mismatch n={n} i0={i0}"
                );
                assert_eq!(
                    high_f_fast.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    high_f_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "9/7 fwd high bit mismatch n={n} i0={i0}"
                );

                let mut rec_f_fast = vec![0.0_f64; n];
                let mut rec_f_ref = vec![0.0_f64; n];
                dwt_97_inverse_1d(&low_f_fast, &high_f_fast, i0, &mut rec_f_fast);
                dwt_97_inverse_1d_ref(&low_f_ref, &high_f_ref, i0, &mut rec_f_ref);
                assert_eq!(
                    rec_f_fast.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    rec_f_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "9/7 inv bit mismatch n={n} i0={i0}"
                );
            }
        }
    }
}
