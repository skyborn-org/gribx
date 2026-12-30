//! ISO/IEC 15444-1 Annex B Tier-2 tag trees, packet header bitstream
//! (`0xFF` bit-stuffing), progression orders, and packet encoder/decoder.

use crate::error::{DecodeError, EncodeError};

use super::dwt::{ceil_div2, resolution_bounds, Rect, SubbandGeom};
use super::tier1::CodeblockSegment;

/// Progression order (`SGcod` byte 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgressionOrder {
    Lrcp = 0,
    Rlcp = 1,
    Rpcl = 2,
    Pcrl = 3,
    Cprl = 4,
}

impl ProgressionOrder {
    pub fn from_byte(b: u8) -> Result<Self, DecodeError> {
        match b {
            0 => Ok(Self::Lrcp),
            1 => Ok(Self::Rlcp),
            2 => Ok(Self::Rpcl),
            3 => Ok(Self::Pcrl),
            4 => Ok(Self::Cprl),
            other => Err(DecodeError::InvalidData {
                msg: format!("unsupported JPEG2000 progression order {other}"),
            }),
        }
    }
}

/// Tag-tree node state.
#[derive(Clone, Copy, Debug, Default)]
struct TagNode {
    state: u32,
    known: bool,
    val: u32,
}

/// 2D Tag-tree encoder & decoder (ISO/IEC 15444-1 Annex B.10.2).
#[derive(Clone, Debug)]
pub struct TagTree {
    widths: Vec<usize>,
    heights: Vec<usize>,
    levels: Vec<Vec<TagNode>>,
}

impl TagTree {
    /// Create a tag tree of leaf dimensions `w x h` (all values initialized to `0`).
    pub fn new(w: usize, h: usize) -> Self {
        if w == 0 || h == 0 {
            return Self {
                widths: Vec::new(),
                heights: Vec::new(),
                levels: Vec::new(),
            };
        }
        let mut widths = Vec::new();
        let mut heights = Vec::new();
        let mut levels = Vec::new();
        let mut cw = w;
        let mut ch = h;
        loop {
            widths.push(cw);
            heights.push(ch);
            levels.push(vec![TagNode::default(); cw * ch]);
            if cw == 1 && ch == 1 {
                break;
            }
            cw = ceil_div2(cw);
            ch = ceil_div2(ch);
        }
        Self {
            widths,
            heights,
            levels,
        }
    }

    /// Populate leaf values for encoding (`vals.len() == w * h`) and propagate mins up to root.
    pub fn from_values(w: usize, h: usize, vals: &[u32]) -> Self {
        let mut tree = Self::new(w, h);
        if tree.levels.is_empty() {
            return tree;
        }
        for (i, &v) in vals.iter().enumerate() {
            tree.levels[0][i].val = v;
        }
        for lev in 1..tree.levels.len() {
            let pw = tree.widths[lev - 1];
            let ph = tree.heights[lev - 1];
            let cw = tree.widths[lev];
            let ch = tree.heights[lev];
            for y in 0..ch {
                for x in 0..cw {
                    let mut m = u32::MAX;
                    for dy in 0..2 {
                        let py = y * 2 + dy;
                        if py >= ph {
                            continue;
                        }
                        for dx in 0..2 {
                            let px = x * 2 + dx;
                            if px >= pw {
                                continue;
                            }
                            m = m.min(tree.levels[lev - 1][py * pw + px].val);
                        }
                    }
                    tree.levels[lev][y * cw + x].val = m;
                }
            }
        }
        tree
    }

    /// Encode leaf `(x, y)` up to `threshold` into `bw`.
    pub fn encode(&mut self, x: usize, y: usize, threshold: u32, bw: &mut PacketBitWriter) {
        if self.levels.is_empty() {
            return;
        }
        let mut path = [(0usize, 0usize); 32];
        let depth = self.levels.len();
        let mut cx = x;
        let mut cy = y;
        for lev in 0..depth {
            path[lev] = (lev, cy * self.widths[lev] + cx);
            cx >>= 1;
            cy >>= 1;
        }
        let mut low = 0u32;
        for lev in (0..depth).rev() {
            let (l, idx) = path[lev];
            let node = &mut self.levels[l][idx];
            if node.state < low {
                node.state = low;
            }
            while !node.known && node.state < threshold {
                if node.val > node.state {
                    bw.write_bit(0);
                    node.state += 1;
                } else {
                    bw.write_bit(1);
                    node.known = true;
                }
            }
            low = node.state;
        }
    }

    /// Decode leaf `(x, y)` up to `threshold` from `br`.
    /// Returns `Ok(Some(value))` if known and `< threshold`, `Ok(None)` if `>= threshold`.
    pub fn decode(
        &mut self,
        x: usize,
        y: usize,
        threshold: u32,
        br: &mut PacketBitReader<'_>,
    ) -> Result<Option<u32>, DecodeError> {
        if self.levels.is_empty() {
            return Ok(None);
        }
        let mut path = [(0usize, 0usize); 32];
        let depth = self.levels.len();
        let mut cx = x;
        let mut cy = y;
        for lev in 0..depth {
            path[lev] = (lev, cy * self.widths[lev] + cx);
            cx >>= 1;
            cy >>= 1;
        }
        let mut low = 0u32;
        for lev in (0..depth).rev() {
            let (l, idx) = path[lev];
            let node = &mut self.levels[l][idx];
            if node.state < low {
                node.state = low;
            }
            while !node.known && node.state < threshold {
                let bit = br.read_bit()?;
                if bit == 0 {
                    node.state += 1;
                } else {
                    node.known = true;
                }
            }
            low = node.state;
        }
        let leaf = self.levels[0][y * self.widths[0] + x];
        if leaf.known && leaf.state < threshold {
            Ok(Some(leaf.state))
        } else {
            Ok(None)
        }
    }
}

/// MSB-first packet header bit writer with ISO B.10.1 `0xFF` bit-stuffing.
pub struct PacketBitWriter {
    buf: Vec<u8>,
    cur: u8,
    bits_used: u8,
    max_bits: u8,
}

impl Default for PacketBitWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl PacketBitWriter {
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(64),
            cur: 0,
            bits_used: 0,
            max_bits: 8,
        }
    }

    #[inline]
    pub fn write_bit(&mut self, bit: u8) {
        self.cur = (self.cur << 1) | (bit & 1);
        self.bits_used += 1;
        if self.bits_used == self.max_bits {
            self.buf.push(self.cur);
            self.max_bits = if self.cur == 0xFF { 7 } else { 8 };
            self.cur = 0;
            self.bits_used = 0;
        }
    }

    #[inline]
    pub fn write_bits(&mut self, val: u32, nbits: u8) {
        for i in (0..nbits).rev() {
            self.write_bit(((val >> i) & 1) as u8);
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        if self.bits_used > 0 {
            let byte = self.cur << (self.max_bits - self.bits_used);
            self.buf.push(byte);
            if byte == 0xFF {
                self.buf.push(0x00);
            }
        } else if self.max_bits == 7 {
            // Last emitted byte was 0xFF; emit stuffed 0x00 byte per ISO B.10.1.
            self.buf.push(0x00);
        }
        self.buf
    }
}

/// MSB-first packet header bit reader with ISO B.10.1 `0xFF` bit-stuffing.
pub struct PacketBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    cur: u8,
    bits_left: u8,
    prev_ff: bool,
}

impl<'a> PacketBitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            cur: 0,
            bits_left: 0,
            prev_ff: false,
        }
    }

    #[inline]
    pub fn read_bit(&mut self) -> Result<u8, DecodeError> {
        if self.bits_left == 0 {
            if self.pos >= self.data.len() {
                return Err(DecodeError::Truncated {
                    offset: self.pos,
                    msg: "truncated JPEG2000 packet header",
                });
            }
            self.cur = self.data[self.pos];
            self.pos += 1;
            self.bits_left = if self.prev_ff { 7 } else { 8 };
            self.prev_ff = self.cur == 0xFF;
        }
        self.bits_left -= 1;
        Ok((self.cur >> self.bits_left) & 1)
    }

    #[inline]
    pub fn read_bits(&mut self, nbits: usize) -> Result<u32, DecodeError> {
        let mut v = 0u32;
        for _ in 0..nbits {
            v = (v << 1) | (self.read_bit()? as u32);
        }
        Ok(v)
    }

    /// Align to byte boundary at end of packet header (consuming stuffed byte after `0xFF`).
    pub fn finish_header(mut self) -> Result<usize, DecodeError> {
        if self.bits_left == 0 && self.prev_ff {
            if self.pos >= self.data.len() {
                return Err(DecodeError::Truncated {
                    offset: self.pos,
                    msg: "truncated stuffed byte after 0xFF in packet header",
                });
            }
            self.pos += 1;
        }
        Ok(self.pos)
    }
}

#[inline]
pub fn write_num_passes(bw: &mut PacketBitWriter, n: usize) -> Result<(), EncodeError> {
    match n {
        1 => bw.write_bit(0),
        2 => bw.write_bits(0b10, 2),
        3..=5 => {
            bw.write_bits(0b11, 2);
            bw.write_bits(u32::try_from(n - 3).unwrap_or(0), 2);
        }
        6..=36 => {
            bw.write_bits(0b1111, 4);
            bw.write_bits(u32::try_from(n - 6).unwrap_or(0), 5);
        }
        37..=164 => {
            bw.write_bits(0b1_1111_1111, 9);
            bw.write_bits(u32::try_from(n - 37).unwrap_or(0), 7);
        }
        _ => {
            return Err(EncodeError::InvalidParameter {
                msg: format!("invalid J2K coding pass count {n}"),
            });
        }
    }
    Ok(())
}

#[inline]
pub fn read_num_passes(br: &mut PacketBitReader<'_>) -> Result<usize, DecodeError> {
    if br.read_bit()? == 0 {
        return Ok(1);
    }
    if br.read_bit()? == 0 {
        return Ok(2);
    }
    let two = br.read_bits(2)?;
    if two != 0b11 {
        return Ok(3 + two as usize);
    }
    let five = br.read_bits(5)?;
    if five != 0b1_1111 {
        return Ok(6 + five as usize);
    }
    let seven = br.read_bits(7)?;
    Ok(37 + seven as usize)
}

#[inline]
fn floor_log2(x: usize) -> u32 {
    if x <= 1 {
        0
    } else {
        usize::BITS - 1 - x.leading_zeros()
    }
}

/// Codeblock contribution to a single-layer packet encoder.
pub struct EncPacketCodeblock<'a> {
    pub zero_bitplanes: u8,
    pub num_passes: usize,
    pub data: &'a [u8],
}

/// Compute `(cb_x0, cb_y0, cb_nx, cb_ny)` within a subband for one precinct `[pr_x0, pr_x1) x [pr_y0, pr_y1)`.
#[expect(
    clippy::too_many_arguments,
    reason = "computes code-block grid bounds for a precinct from resolution level, subband geometry, precinct rect, and code-block size"
)]
fn precinct_subband_cb_rect(
    r: u8,
    sb: &SubbandGeom,
    pr_x0: usize,
    pr_x1: usize,
    pr_y0: usize,
    pr_y1: usize,
    cbw: usize,
    cbh: usize,
) -> (usize, usize, usize, usize) {
    if sb.bounds.is_empty() {
        return (0, 0, 0, 0);
    }
    let (sb_pr_x0, sb_pr_x1, sb_pr_y0, sb_pr_y1) = if r == 0 {
        (
            pr_x0.max(sb.bounds.x0),
            pr_x1.min(sb.bounds.x1),
            pr_y0.max(sb.bounds.y0),
            pr_y1.min(sb.bounds.y1),
        )
    } else {
        let x0b = sb.orientation.x0b();
        let y0b = sb.orientation.y0b();
        let sx0 = if pr_x0 <= x0b {
            0
        } else {
            (pr_x0 - x0b).div_ceil(2)
        };
        let sx1 = if pr_x1 <= x0b {
            0
        } else {
            (pr_x1 - x0b).div_ceil(2)
        };
        let sy0 = if pr_y0 <= y0b {
            0
        } else {
            (pr_y0 - y0b).div_ceil(2)
        };
        let sy1 = if pr_y1 <= y0b {
            0
        } else {
            (pr_y1 - y0b).div_ceil(2)
        };
        (
            sx0.max(sb.bounds.x0),
            sx1.min(sb.bounds.x1),
            sy0.max(sb.bounds.y0),
            sy1.min(sb.bounds.y1),
        )
    };
    if sb_pr_x1 <= sb_pr_x0 || sb_pr_y1 <= sb_pr_y0 {
        return (0, 0, 0, 0);
    }
    let sb_cb_x0 = sb.bounds.x0 / cbw;
    let sb_cb_y0 = sb.bounds.y0 / cbh;
    let cbx0 = sb_pr_x0 / cbw - sb_cb_x0;
    let cbx1 = sb_pr_x1.div_ceil(cbw) - sb_cb_x0;
    let cby0 = sb_pr_y0 / cbh - sb_cb_y0;
    let cby1 = sb_pr_y1.div_ceil(cbh) - sb_cb_y0;
    (cbx0, cby0, cbx1 - cbx0, cby1 - cby0)
}

/// Encode a single-layer LRCP packet stream for one tile-component (with default `PPx=15, PPy=15` precincts).
pub fn encode_single_layer_lrcp_packets(
    tile: Rect,
    nl: u8,
    xcb: u8,
    ycb: u8,
    subbands: &[SubbandGeom],
    cb_grid_dims: &[(usize, usize)],
    codeblocks: &[Vec<EncPacketCodeblock<'_>>],
) -> Result<Vec<u8>, EncodeError> {
    let prec_sizes = vec![(15u8, 15u8); nl as usize + 1];
    encode_single_layer_lrcp_packets_with_precincts(
        tile,
        nl,
        xcb,
        ycb,
        &prec_sizes,
        subbands,
        cb_grid_dims,
        codeblocks,
    )
}

/// Encode a single-layer LRCP packet stream for one tile-component with explicit per-resolution precinct exponents.
#[expect(
    clippy::too_many_arguments,
    reason = "encodes single-layer LRCP packets from tile rect, decomposition levels, code-block/precinct geometry, and encoded code-blocks"
)]
pub(crate) fn encode_single_layer_lrcp_packets_with_precincts(
    tile: Rect,
    nl: u8,
    xcb: u8,
    ycb: u8,
    prec_sizes: &[(u8, u8)],
    subbands: &[SubbandGeom],
    cb_grid_dims: &[(usize, usize)],
    codeblocks: &[Vec<EncPacketCodeblock<'_>>],
) -> Result<Vec<u8>, EncodeError> {
    let cb_sizes: Vec<(usize, usize)> = subbands
        .iter()
        .map(|sb| {
            let (_, _, cbw, cbh) = subband_cb_grid(sb, nl, xcb, ycb, prec_sizes);
            (cbw, cbh)
        })
        .collect();

    let mut out = Vec::new();
    for res in 0..=nl {
        let r_bounds = resolution_bounds(tile, nl, res);
        if r_bounds.is_empty() {
            // ISO/IEC 15444-1 Annex B.6 Eq. B-16: empty resolution has 0 precincts -> 0 packets.
            continue;
        }
        let (ppx, ppy) = prec_sizes[res as usize];
        let pw = 1usize << ppx;
        let ph = 1usize << ppy;
        let px0 = r_bounds.x0 / pw;
        let px1 = r_bounds.x1.div_ceil(pw);
        let py0 = r_bounds.y0 / ph;
        let py1 = r_bounds.y1.div_ceil(ph);

        let single = [0usize];
        let triple;
        let indices: &[usize] = if res == 0 {
            &single
        } else {
            let base = 1 + 3 * (res as usize - 1);
            triple = [base, base + 1, base + 2];
            &triple
        };

        for py in py0..py1 {
            for px in px0..px1 {
                let pr_x0 = px * pw;
                let pr_x1 = pr_x0 + pw;
                let pr_y0 = py * ph;
                let pr_y1 = pr_y0 + ph;

                let mut prec_sbs = Vec::with_capacity(indices.len());
                let mut any_non_empty = false;
                for &si in indices {
                    let (cbw, cbh) = cb_sizes[si];
                    let (cbx0, cby0, cnx, cny) = precinct_subband_cb_rect(
                        res,
                        &subbands[si],
                        pr_x0,
                        pr_x1,
                        pr_y0,
                        pr_y1,
                        cbw,
                        cbh,
                    );
                    let (full_nx, _) = cb_grid_dims[si];
                    if cnx > 0 && cny > 0 && !any_non_empty {
                        'outer: for ly in 0..cny {
                            for lx in 0..cnx {
                                let cbi = (cby0 + ly) * full_nx + (cbx0 + lx);
                                if codeblocks[si][cbi].num_passes > 0 {
                                    any_non_empty = true;
                                    break 'outer;
                                }
                            }
                        }
                    }
                    prec_sbs.push((si, cbx0, cby0, cnx, cny, full_nx));
                }

                if !any_non_empty {
                    out.push(0x00);
                    continue;
                }

                let mut bw = PacketBitWriter::new();
                bw.write_bit(1); // non-empty packet

                let mut body = Vec::new();
                for (si, cbx0, cby0, cnx, cny, full_nx) in prec_sbs {
                    if cnx == 0 || cny == 0 {
                        continue;
                    }
                    let mut inc_vals = Vec::with_capacity(cnx * cny);
                    let mut zbp_vals = Vec::with_capacity(cnx * cny);
                    for ly in 0..cny {
                        for lx in 0..cnx {
                            let cbi = (cby0 + ly) * full_nx + (cbx0 + lx);
                            let cb = &codeblocks[si][cbi];
                            inc_vals.push(if cb.num_passes > 0 { 0 } else { 1 });
                            zbp_vals.push(cb.zero_bitplanes as u32);
                        }
                    }
                    let mut inc_tree = TagTree::from_values(cnx, cny, &inc_vals);
                    let mut zbp_tree = TagTree::from_values(cnx, cny, &zbp_vals);

                    for ly in 0..cny {
                        for lx in 0..cnx {
                            let cbi = (cby0 + ly) * full_nx + (cbx0 + lx);
                            let cb = &codeblocks[si][cbi];
                            inc_tree.encode(lx, ly, 1, &mut bw);
                            if cb.num_passes == 0 {
                                continue;
                            }
                            zbp_tree.encode(lx, ly, u32::MAX, &mut bw);
                            write_num_passes(&mut bw, cb.num_passes)?;

                            let lblock = 3u32;
                            let len = cb.data.len();
                            let min_bits = lblock + floor_log2(cb.num_passes);
                            let mut k = 0u32;
                            while (len >> (min_bits + k)) > 0 {
                                k += 1;
                            }
                            for _ in 0..k {
                                bw.write_bit(1);
                            }
                            bw.write_bit(0);
                            let len_u32 =
                                u32::try_from(len).map_err(|_| EncodeError::InvalidParameter {
                                    msg: "J2K codeblock segment length overflows u32".to_string(),
                                })?;
                            let nbits = u8::try_from(min_bits + k).map_err(|_| {
                                EncodeError::InvalidParameter {
                                    msg: "J2K codeblock length bit width overflows u8".to_string(),
                                }
                            })?;
                            bw.write_bits(len_u32, nbits);
                            body.extend_from_slice(cb.data);
                        }
                    }
                }

                out.extend_from_slice(&bw.finish());
                out.extend_from_slice(&body);
            }
        }
    }
    Ok(out)
}

/// Decoded per-codeblock accumulated segments from Tier-2 packet parsing.
#[derive(Clone, Debug)]
pub struct DecodedCbPackets {
    pub zero_bitplanes: u8,
    pub total_passes: usize,
    pub segments: Vec<CodeblockSegment>,
}

struct CbDecodeState {
    included: bool,
    lblock: u32,
    zero_bitplanes: u8,
    total_passes: usize,
    segments: Vec<CodeblockSegment>,
}

impl CbDecodeState {
    fn new() -> Self {
        Self {
            included: false,
            lblock: 3,
            zero_bitplanes: 0,
            total_passes: 0,
            segments: Vec::new(),
        }
    }
}

#[derive(Clone)]
struct PrecinctSubbandTree {
    sb_idx: usize,
    cb_x0: usize,
    cb_y0: usize,
    cb_nx: usize,
    cb_ny: usize,
    inc_tree: TagTree,
    zbp_tree: TagTree,
}

#[derive(Clone)]
struct PrecinctDecodeState {
    subbands: Vec<PrecinctSubbandTree>,
}

/// Compute subband codeblock grid dimensions `(cb_nx, cb_ny, cbw, cbh)` for a subband.
pub fn subband_cb_grid(
    sb: &SubbandGeom,
    _nl: u8,
    xcb: u8,
    ycb: u8,
    prec_sizes: &[(u8, u8)],
) -> (usize, usize, usize, usize) {
    if sb.bounds.is_empty() {
        return (0, 0, 1 << xcb, 1 << ycb);
    }
    let (ppx, ppy) = prec_sizes[sb.res as usize];
    let (xcb_eff, ycb_eff) = if sb.res == 0 {
        (xcb.min(ppx), ycb.min(ppy))
    } else {
        (
            xcb.min(ppx.saturating_sub(1)),
            ycb.min(ppy.saturating_sub(1)),
        )
    };
    let cbw = 1usize << xcb_eff;
    let cbh = 1usize << ycb_eff;
    let cb_x0 = sb.bounds.x0 / cbw;
    let cb_x1 = sb.bounds.x1.div_ceil(cbw);
    let cb_y0 = sb.bounds.y0 / cbh;
    let cb_y1 = sb.bounds.y1.div_ceil(cbh);
    (cb_x1 - cb_x0, cb_y1 - cb_y0, cbw, cbh)
}

/// Per-resolution precinct grid geometry: `(px0, py0, pnx, pny, pw, ph)`.
fn resolution_precinct_dims(
    tile: Rect,
    nl: u8,
    prec_sizes: &[(u8, u8)],
) -> Result<Vec<(usize, usize, usize, usize, usize, usize)>, DecodeError> {
    let mut out = Vec::with_capacity(nl as usize + 1);
    let mut total_precincts = 0usize;
    for r in 0..=nl {
        let r_bounds = resolution_bounds(tile, nl, r);
        let (ppx, ppy) = prec_sizes[r as usize];
        let pw = 1usize << ppx;
        let ph = 1usize << ppy;
        let (px0, px1, py0, py1) = if r_bounds.is_empty() {
            (0, 0, 0, 0)
        } else {
            (
                r_bounds.x0 / pw,
                r_bounds.x1.div_ceil(pw),
                r_bounds.y0 / ph,
                r_bounds.y1.div_ceil(ph),
            )
        };
        let pnx = px1 - px0;
        let pny = py1 - py0;
        let prec_count = pnx
            .checked_mul(pny)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "J2K precinct count overflow".to_string(),
            })?;
        total_precincts =
            total_precincts
                .checked_add(prec_count)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "J2K total precinct count overflow".to_string(),
                })?;
        if total_precincts > 1_048_576 {
            return Err(DecodeError::InvalidData {
                msg: format!("J2K precinct count {total_precincts} exceeds limit"),
            });
        }
        out.push((px0, py0, pnx, pny, pw, ph));
    }
    Ok(out)
}

/// Count total spatial precincts across resolutions `0..=nl` for `tile`.
pub fn count_tile_precincts(tile: Rect, nl: u8, prec_sizes: &[(u8, u8)]) -> usize {
    let mut total = 0usize;
    for r in 0..=nl {
        let r_bounds = resolution_bounds(tile, nl, r);
        if r_bounds.is_empty() {
            continue;
        }
        let (ppx, ppy) = prec_sizes[r as usize];
        let pw = 1usize << ppx;
        let ph = 1usize << ppy;
        let pnx = r_bounds.x1.div_ceil(pw) - r_bounds.x0 / pw;
        let pny = r_bounds.y1.div_ceil(ph) - r_bounds.y0 / ph;
        total = total.saturating_add(pnx.saturating_mul(pny));
    }
    total
}

/// Build the packet progression sequence `(layer, res, prec_idx)` for a tile.
pub fn build_tile_packet_order(
    tile: Rect,
    nl: u8,
    num_layers: u16,
    prog: ProgressionOrder,
    prec_sizes: &[(u8, u8)],
    max_packets: usize,
) -> Result<Vec<(u16, u8, usize)>, DecodeError> {
    let res_prec_dims = resolution_precinct_dims(tile, nl, prec_sizes)?;

    let mut order: Vec<(u16, u8, usize)> = Vec::new();
    match prog {
        ProgressionOrder::Lrcp => {
            'lrcp: for l in 0..num_layers {
                for r in 0..=nl {
                    let (_, _, pnx, pny, _, _) = res_prec_dims[r as usize];
                    for p in 0..(pnx * pny) {
                        if order.len() >= max_packets {
                            break 'lrcp;
                        }
                        order.push((l, r, p));
                    }
                }
            }
        }
        ProgressionOrder::Rlcp => {
            'rlcp: for r in 0..=nl {
                let (_, _, pnx, pny, _, _) = res_prec_dims[r as usize];
                for l in 0..num_layers {
                    for p in 0..(pnx * pny) {
                        if order.len() >= max_packets {
                            break 'rlcp;
                        }
                        order.push((l, r, p));
                    }
                }
            }
        }
        ProgressionOrder::Rpcl => {
            'rpcl: for r in 0..=nl {
                let (_, _, pnx, pny, _, _) = res_prec_dims[r as usize];
                for p in 0..(pnx * pny) {
                    for l in 0..num_layers {
                        if order.len() >= max_packets {
                            break 'rpcl;
                        }
                        order.push((l, r, p));
                    }
                }
            }
        }
        ProgressionOrder::Pcrl | ProgressionOrder::Cprl => {
            let mut xs = vec![tile.x0];
            let mut ys = vec![tile.y0];
            for r in 0..=nl {
                let (_, _, pnx, pny, pw, ph) = res_prec_dims[r as usize];
                if pnx == 0 || pny == 0 {
                    continue;
                }
                let shift = (nl - r) as u32;
                let sx = (pw as u64) << shift;
                let sy = (ph as u64) << shift;
                let mut x = ((tile.x0 as u64 / sx) + 1).saturating_mul(sx);
                while x < tile.x1 as u64 {
                    if let Ok(xv) = usize::try_from(x) {
                        xs.push(xv);
                    } else {
                        break;
                    }
                    x = x.saturating_add(sx);
                }
                let mut y = ((tile.y0 as u64 / sy) + 1).saturating_mul(sy);
                while y < tile.y1 as u64 {
                    if let Ok(yv) = usize::try_from(y) {
                        ys.push(yv);
                    } else {
                        break;
                    }
                    y = y.saturating_add(sy);
                }
            }
            xs.sort_unstable();
            xs.dedup();
            ys.sort_unstable();
            ys.dedup();

            'pcrl: for &y in &ys {
                for &x in &xs {
                    for r in 0..=nl {
                        let (px0, py0, pnx, pny, pw, ph) = res_prec_dims[r as usize];
                        if pnx == 0 || pny == 0 {
                            continue;
                        }
                        let shift = (nl - r) as u32;
                        let sx = (pw as u64) << shift;
                        let sy = (ph as u64) << shift;
                        let r_bounds = resolution_bounds(tile, nl, r);
                        let rx = usize::try_from((x as u64) >> shift).unwrap_or(usize::MAX);
                        let ry = usize::try_from((y as u64) >> shift).unwrap_or(usize::MAX);
                        let match_x = (x == tile.x0 && (r_bounds.x0 / pw) == (rx / pw))
                            || ((x as u64) % sx == 0);
                        let match_y = (y == tile.y0 && (r_bounds.y0 / ph) == (ry / ph))
                            || ((y as u64) % sy == 0);
                        if !match_x || !match_y {
                            continue;
                        }
                        let px = if x == tile.x0 {
                            0
                        } else {
                            (rx / pw).saturating_sub(px0)
                        };
                        let py = if y == tile.y0 {
                            0
                        } else {
                            (ry / ph).saturating_sub(py0)
                        };
                        if px < pnx && py < pny {
                            let pidx = py * pnx + px;
                            for l in 0..num_layers {
                                if order.len() >= max_packets {
                                    break 'pcrl;
                                }
                                order.push((l, r, pidx));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(order)
}

pub struct PendingPacketRead {
    sb_idx: usize,
    cb_idx: usize,
    is_raw: bool,
    num_passes: usize,
    byte_len: usize,
    new_seg: bool,
}

/// Reusable Tier-2 precinct/codeblock layout for sequential or sparse packet decoding.
pub struct TileTier2Layout {
    cb_grids: Vec<(usize, usize, usize, usize)>,
    cb_states: Vec<Vec<CbDecodeState>>,
    precincts: Vec<Vec<PrecinctDecodeState>>,
}

impl TileTier2Layout {
    pub fn new(
        tile: Rect,
        nl: u8,
        xcb: u8,
        ycb: u8,
        prec_sizes: &[(u8, u8)],
        subbands: &[SubbandGeom],
    ) -> Result<Self, DecodeError> {
        let mut cb_grids = Vec::with_capacity(subbands.len());
        let mut cb_states: Vec<Vec<CbDecodeState>> = Vec::with_capacity(subbands.len());
        for sb in subbands {
            let (nx, ny, cbw, cbh) = subband_cb_grid(sb, nl, xcb, ycb, prec_sizes);
            cb_grids.push((nx, ny, cbw, cbh));
            let count = nx.checked_mul(ny).ok_or_else(|| DecodeError::InvalidData {
                msg: "J2K codeblock count overflow".to_string(),
            })?;
            let mut vec = Vec::with_capacity(count);
            for _ in 0..count {
                vec.push(CbDecodeState::new());
            }
            cb_states.push(vec);
        }

        let res_prec_dims = resolution_precinct_dims(tile, nl, prec_sizes)?;
        let mut precincts: Vec<Vec<PrecinctDecodeState>> = Vec::with_capacity(nl as usize + 1);
        for (r_idx, &(px0, py0, pnx, pny, pw, ph)) in res_prec_dims.iter().enumerate() {
            let r = u8::try_from(r_idx).unwrap_or(u8::MAX);
            let sb_range: Vec<usize> = if r == 0 {
                vec![0]
            } else {
                let base = 1 + 3 * (r_idx - 1);
                vec![base, base + 1, base + 2]
            };

            let mut plist = Vec::with_capacity(pnx * pny);
            for py in py0..(py0 + pny) {
                for px in px0..(px0 + pnx) {
                    let pr_x0 = px * pw;
                    let pr_x1 = pr_x0 + pw;
                    let pr_y0 = py * ph;
                    let pr_y1 = pr_y0 + ph;
                    let mut sb_trees = Vec::with_capacity(sb_range.len());
                    for &si in &sb_range {
                        let sb = &subbands[si];
                        let (_, _, cbw, cbh) = cb_grids[si];
                        let (cbx0, cby0, cnx, cny) =
                            precinct_subband_cb_rect(r, sb, pr_x0, pr_x1, pr_y0, pr_y1, cbw, cbh);
                        sb_trees.push(PrecinctSubbandTree {
                            sb_idx: si,
                            cb_x0: cbx0,
                            cb_y0: cby0,
                            cb_nx: cnx,
                            cb_ny: cny,
                            inc_tree: TagTree::new(cnx, cny),
                            zbp_tree: TagTree::new(cnx, cny),
                        });
                    }
                    plist.push(PrecinctDecodeState { subbands: sb_trees });
                }
            }
            precincts.push(plist);
        }

        Ok(Self {
            cb_grids,
            cb_states,
            precincts,
        })
    }

    /// Compute per-resolution precinct needed mask from `needed_cbs[si][cb_idx]` without re-building layout.
    pub fn needed_precincts(&self, needed_cbs: &[Vec<bool>]) -> Vec<Vec<bool>> {
        let mut out = Vec::with_capacity(self.precincts.len());
        for plist in &self.precincts {
            let mut mask = Vec::with_capacity(plist.len());
            for prec in plist {
                let mut any = false;
                'outer: for psb in &prec.subbands {
                    let si = psb.sb_idx;
                    let (full_nx, _, _, _) = self.cb_grids[si];
                    for ly in 0..psb.cb_ny {
                        for lx in 0..psb.cb_nx {
                            let cb_idx = (psb.cb_y0 + ly) * full_nx + (psb.cb_x0 + lx);
                            if needed_cbs[si][cb_idx] {
                                any = true;
                                break 'outer;
                            }
                        }
                    }
                }
                mask.push(any);
            }
            out.push(mask);
        }
        out
    }

    /// Parse ONE packet header starting at `pkt_data[0..]` for `(layer, res, pidx)`,
    /// returning `(hdr_bytes_including_sop_eph, total_body_bytes, pending_reads)`.
    ///
    /// Transactional: tag-tree and codeblock state mutations are staged and committed ONLY
    /// when header parsing (including `EPH` boundary checks when `is_partial_probe` is true)
    /// succeeds, so retrying with a larger probe buffer on `Err(DecodeError::Truncated)` is
    /// always safe.
    #[expect(
        clippy::too_many_arguments,
        reason = "parses a J2K packet header using layer/resolution/precinct coordinates and COD/COC coding-style flags"
    )]
    pub fn parse_packet_header(
        &mut self,
        pkt_data: &[u8],
        layer: u16,
        res: u8,
        pidx: usize,
        has_sop: bool,
        has_eph: bool,
        termall: bool,
        bypass: bool,
        is_partial_probe: bool,
    ) -> Result<(usize, usize, Vec<PendingPacketRead>), DecodeError> {
        let mut pos = 0usize;
        if has_sop {
            if pkt_data.len() < 6 {
                if is_partial_probe {
                    return Err(DecodeError::Truncated {
                        offset: 0,
                        msg: "truncated J2K SOP marker probe",
                    });
                }
            } else if pkt_data[0] == 0xFF && pkt_data[1] == 0x91 {
                pos += 6;
            }
        }
        let mut br = PacketBitReader::new(&pkt_data[pos..]);
        let non_empty = br.read_bit()?;
        if non_empty == 0 {
            let hdr_bytes = br.finish_header()?;
            pos += hdr_bytes;
            pos = consume_eph_marker(pkt_data, pos, has_eph, is_partial_probe)?;
            return Ok((pos, 0, Vec::new()));
        }

        let mut pending = Vec::new();
        let mut body_len = 0usize;
        let mut prec_tmp = self.precincts[res as usize][pidx].clone();
        let mut staged_cbs: Vec<(usize, usize, bool, u8, u32, usize)> = Vec::new();
        for psb in &mut prec_tmp.subbands {
            if psb.cb_nx == 0 || psb.cb_ny == 0 {
                continue;
            }
            let si = psb.sb_idx;
            let (full_nx, _, _, _) = self.cb_grids[si];
            for ly in 0..psb.cb_ny {
                for lx in 0..psb.cb_nx {
                    let cb_idx = (psb.cb_y0 + ly) * full_nx + (psb.cb_x0 + lx);
                    let cb = &self.cb_states[si][cb_idx];
                    let mut included = cb.included;
                    let mut zero_bitplanes = cb.zero_bitplanes;
                    let mut lblock = cb.lblock;
                    let mut total_passes = cb.total_passes;

                    let inc = if !included {
                        let res_inc = psb.inc_tree.decode(lx, ly, layer as u32 + 1, &mut br)?;
                        if res_inc.is_some() {
                            included = true;
                            let zbp_raw =
                                psb.zbp_tree.decode(lx, ly, u32::MAX, &mut br)?.unwrap_or(0);
                            zero_bitplanes =
                                u8::try_from(zbp_raw).map_err(|_| DecodeError::InvalidData {
                                    msg: format!("J2K zero bitplanes {zbp_raw} exceeds u8"),
                                })?;
                            true
                        } else {
                            false
                        }
                    } else {
                        br.read_bit()? != 0
                    };

                    if !inc {
                        continue;
                    }

                    let n_passes = read_num_passes(&mut br)?;
                    let mut k = 0u32;
                    while br.read_bit()? == 1 {
                        k = k.saturating_add(1);
                        if k > 32 {
                            return Err(DecodeError::InvalidData {
                                msg: "J2K packet header Lblock increment exceeds 32".to_string(),
                            });
                        }
                    }
                    lblock = lblock.saturating_add(k);

                    let seg_plan =
                        partition_passes_into_segments(total_passes, n_passes, termall, bypass);
                    for (seg_passes, is_raw, new_seg) in seg_plan {
                        let len_bits = lblock as usize + floor_log2(seg_passes) as usize;
                        if len_bits > 32 {
                            return Err(DecodeError::InvalidData {
                                msg: format!("J2K packet length bit count {len_bits} exceeds 32"),
                            });
                        }
                        let byte_len = br.read_bits(len_bits)? as usize;
                        body_len = body_len.saturating_add(byte_len);
                        pending.push(PendingPacketRead {
                            sb_idx: si,
                            cb_idx,
                            is_raw,
                            num_passes: seg_passes,
                            byte_len,
                            new_seg,
                        });
                    }
                    total_passes += n_passes;
                    staged_cbs.push((si, cb_idx, included, zero_bitplanes, lblock, total_passes));
                }
            }
        }

        let hdr_bytes = br.finish_header()?;
        pos += hdr_bytes;
        pos = consume_eph_marker(pkt_data, pos, has_eph, is_partial_probe)?;

        // Commit staged state only after full packet header + EPH succeeded.
        self.precincts[res as usize][pidx] = prec_tmp;
        for (si, cb_idx, included, zero_bitplanes, lblock, total_passes) in staged_cbs {
            let cb = &mut self.cb_states[si][cb_idx];
            cb.included = included;
            cb.zero_bitplanes = zero_bitplanes;
            cb.lblock = lblock;
            cb.total_passes = total_passes;
        }
        Ok((pos, body_len, pending))
    }

    pub fn push_packet_body(
        &mut self,
        body: &[u8],
        pending: Vec<PendingPacketRead>,
        needed_cbs: Option<&[Vec<bool>]>,
    ) {
        let mut pos = 0usize;
        for p in pending {
            let end = pos.saturating_add(p.byte_len).min(body.len());
            let keep = needed_cbs.is_none_or(|mask| mask[p.sb_idx][p.cb_idx]);
            if keep {
                let slice = &body[pos..end];
                let cb = &mut self.cb_states[p.sb_idx][p.cb_idx];
                if !p.new_seg {
                    if let Some(last) = cb.segments.last_mut() {
                        last.num_passes += p.num_passes;
                        last.data.extend_from_slice(slice);
                        pos = end;
                        continue;
                    }
                }
                cb.segments.push(CodeblockSegment {
                    is_raw: p.is_raw,
                    num_passes: p.num_passes,
                    data: slice.to_vec(),
                });
            }
            pos = end;
        }
    }

    pub fn into_decoded(self) -> Vec<Vec<DecodedCbPackets>> {
        self.cb_states
            .into_iter()
            .map(|sb_cbs| {
                sb_cbs
                    .into_iter()
                    .map(|cb| DecodedCbPackets {
                        zero_bitplanes: cb.zero_bitplanes,
                        total_passes: cb.total_passes,
                        segments: cb.segments,
                    })
                    .collect()
            })
            .collect()
    }
}

/// Decode all packets of a tile-component across arbitrary progression orders, layers, precincts,
/// SOP/EPH markers, and `TERMALL`/`BYPASS` segments.
#[expect(
    clippy::too_many_arguments,
    reason = "decodes all tile packets from codestream slice, tile rect, progression/coding flags, precinct sizes, and subband geometry"
)]
pub fn decode_tile_packets(
    data: &[u8],
    tile: Rect,
    nl: u8,
    num_layers: u16,
    prog: ProgressionOrder,
    csty: u8,
    cbstyle: u8,
    xcb: u8,
    ycb: u8,
    prec_sizes: &[(u8, u8)],
    subbands: &[SubbandGeom],
) -> Result<Vec<Vec<DecodedCbPackets>>, DecodeError> {
    decode_tile_packets_filtered(
        data, tile, nl, num_layers, prog, csty, cbstyle, xcb, ycb, prec_sizes, subbands, None,
    )
}

/// Decode tile packets while skipping packet-body allocation for codeblocks where `needed_cbs[si][cb]` is false.
#[expect(
    clippy::too_many_arguments,
    reason = "extends decode_tile_packets with an optional code-block filter mask for partial ROI decoding"
)]
pub fn decode_tile_packets_filtered(
    data: &[u8],
    tile: Rect,
    nl: u8,
    num_layers: u16,
    prog: ProgressionOrder,
    csty: u8,
    cbstyle: u8,
    xcb: u8,
    ycb: u8,
    prec_sizes: &[(u8, u8)],
    subbands: &[SubbandGeom],
    needed_cbs: Option<&[Vec<bool>]>,
) -> Result<Vec<Vec<DecodedCbPackets>>, DecodeError> {
    let has_sop = (csty & 0x02) != 0;
    let has_eph = (csty & 0x04) != 0;
    let termall = (cbstyle & 0x04) != 0;
    let bypass = (cbstyle & 0x01) != 0;

    let mut layout = TileTier2Layout::new(tile, nl, xcb, ycb, prec_sizes, subbands)?;
    let order = build_tile_packet_order(tile, nl, num_layers, prog, prec_sizes, data.len())?;

    let mut pos = 0usize;
    for (layer, res, pidx) in order {
        if pos >= data.len() {
            break;
        }
        let (hdr_len, body_len, pending) = layout.parse_packet_header(
            &data[pos..],
            layer,
            res,
            pidx,
            has_sop,
            has_eph,
            termall,
            bypass,
            false,
        )?;
        pos += hdr_len;
        let body_end = pos.saturating_add(body_len).min(data.len());
        layout.push_packet_body(&data[pos..body_end], pending, needed_cbs);
        pos = body_end;
    }

    Ok(layout.into_decoded())
}

fn consume_eph_marker(
    pkt_data: &[u8],
    pos: usize,
    has_eph: bool,
    is_partial_probe: bool,
) -> Result<usize, DecodeError> {
    if !has_eph {
        return Ok(pos);
    }
    if pos + 2 > pkt_data.len() {
        if is_partial_probe {
            return Err(DecodeError::Truncated {
                offset: pos,
                msg: "truncated J2K EPH marker probe",
            });
        }
        return Ok(pos);
    }
    if pkt_data[pos] == 0xFF && pkt_data[pos + 1] == 0x92 {
        return Ok(pos + 2);
    }
    Ok(pos)
}

/// Partition `n_passes` starting at `start_pass` into `(seg_passes, is_raw, starts_new_segment)`.
fn partition_passes_into_segments(
    start_pass: usize,
    n_passes: usize,
    termall: bool,
    bypass: bool,
) -> Vec<(usize, bool, bool)> {
    if termall {
        return (0..n_passes)
            .map(|i| {
                let p = start_pass + i;
                let is_raw = bypass && p >= 10 && ((p - 10) % 3 != 2);
                (1, is_raw, true)
            })
            .collect();
    }
    if !bypass {
        return vec![(n_passes, false, start_pass == 0)];
    }

    let mut out = Vec::new();
    let mut cur = start_pass;
    let end = start_pass + n_passes;
    while cur < end {
        if cur < 10 {
            let take = (10 - cur).min(end - cur);
            out.push((take, false, cur == 0));
            cur += take;
        } else {
            let rem = (cur - 10) % 3;
            if rem == 2 {
                // Cleanup pass: 1 MQ pass
                out.push((1, false, true));
                cur += 1;
            } else {
                // SPP (0) + MRP (1): up to 2 raw passes
                let take = (2 - rem).min(end - cur);
                out.push((take, true, rem == 0));
                cur += take;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_tree_roundtrip() {
        let vals = vec![3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8];
        let mut enc = TagTree::from_values(4, 3, &vals);
        let mut bw = PacketBitWriter::new();
        for y in 0..3 {
            for x in 0..4 {
                enc.encode(x, y, 4, &mut bw);
            }
        }
        for y in 0..3 {
            for x in 0..4 {
                enc.encode(x, y, u32::MAX, &mut bw);
            }
        }
        let bytes = bw.finish();

        let mut dec = TagTree::new(4, 3);
        let mut br = PacketBitReader::new(&bytes);
        for y in 0..3 {
            for x in 0..4 {
                let expected = vals[y * 4 + x];
                let got = dec.decode(x, y, 4, &mut br).unwrap();
                if expected < 4 {
                    assert_eq!(got, Some(expected));
                } else {
                    assert_eq!(got, None);
                }
            }
        }
        for y in 0..3 {
            for x in 0..4 {
                let got = dec.decode(x, y, u32::MAX, &mut br).unwrap();
                assert_eq!(got, Some(vals[y * 4 + x]));
            }
        }
    }

    #[test]
    fn packet_bit_ff_stuffing_roundtrip() {
        let mut bw = PacketBitWriter::new();
        for _ in 0..16 {
            bw.write_bit(1);
        }
        bw.write_bit(0);
        bw.write_bit(1);
        let bytes = bw.finish();
        assert_eq!(bytes[0], 0xFF);
        assert_eq!(bytes[1] & 0x80, 0);

        let mut br = PacketBitReader::new(&bytes);
        for _ in 0..16 {
            assert_eq!(br.read_bit().unwrap(), 1);
        }
        assert_eq!(br.read_bit().unwrap(), 0);
        assert_eq!(br.read_bit().unwrap(), 1);
        let consumed = br.finish_header().unwrap();
        assert_eq!(consumed, bytes.len());
    }

    #[test]
    fn multi_tile_empty_resolution_edge_tile_roundtrips_bit_exact() {
        let samples: Vec<u32> = (0..100).map(|i| ((i * 17 + 13) % 4096) as u32).collect();
        let cs = crate::j2k::encoder::encode_j2k_u32_with_options(
            &samples,
            10,
            10,
            12,
            false,
            0,
            Some((9, 9)),
            None,
        )
        .unwrap();
        let decoded = crate::j2k::decode_j2k_u32(&cs).unwrap();
        assert_eq!(decoded.samples.len(), samples.len());
        let max_abs = samples
            .iter()
            .zip(decoded.samples.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert_eq!(
            max_abs, 0,
            "edge tile roundtrip mismatch: {:?}",
            decoded.samples
        );
    }
}
