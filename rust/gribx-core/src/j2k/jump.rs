//! Tile- and precinct-level partial JPEG2000 decoding for GribJump (`JumpPlan::J2k` and `ByteRangeSource`).

use std::borrow::Cow;

use hayro_jpeg2000::{DecodeSettings, DecoderContext, Image};

use crate::bitstream::{codes_pow10, codes_pow2, f32_be, signed2, u16_be, OutputSlice};
use crate::decode::jump::{
    apply_segment_reversals, decode_segs_with_bitmap, fill_prefix, validate_ranges,
    BitmapJumpIndex, PhysSegment, RangeSpec,
};
use crate::decode::scanning::BitmapRef;
use crate::decode::DecodeOptions;
use crate::error::DecodeError;
use crate::grid::GridInfo;
use crate::range_source::{ByteRangeSource, DEFAULT_SOURCE_MAX_CHUNK_BYTES};
use crate::remote_index::{coalesce_byte_ranges, ByteSpan};

use super::decoder::{
    build_j2k_codestream_index, compute_needed_codeblocks, decode_j2k_tile_roi, init_tile_entries,
    parse_j2k_main_header, parse_tile_part_header, reconstruct_tile_roi,
    tiles_are_single_tile_single_precinct, CodingParams, J2kCodestreamIndex, J2kMainHeader,
    J2kTileEntry, QuantParams,
};
use super::dwt::{build_subbands, DwtRoiPlan, Rect};
use super::tier2::{build_tile_packet_order, TileTier2Layout};

/// Cached tile/precinct jump index for multi-tile or multi-precinct GRIB2 Template `5.40`.
#[derive(Debug, Clone)]
pub struct J2kJumpIndex {
    pub(crate) ref_val: f64,
    pub(crate) bin_scale: f64,
    pub(crate) dec_scale: f64,
    pub(crate) bpv: u8,
    pub(crate) n_vals: usize,
    pub(crate) index: J2kCodestreamIndex,
    pub(crate) bitmap: Option<BitmapJumpIndex>,
}

impl J2kJumpIndex {
    /// Build a [`J2kJumpIndex`] from Section 5 parameters and Section 7 J2K codestream `payload`.
    /// Returns `Ok(None)` when the codestream is single-tile AND single-precinct-per-resolution
    /// (so callers should fall back to `JumpPlan::FullFallback`).
    pub fn build(
        ref_val: f64,
        bin_scale: f64,
        dec_scale: f64,
        bpv: u8,
        payload: &[u8],
        n_vals: usize,
        max_image_samples: usize,
        bitmap: Option<BitmapJumpIndex>,
    ) -> Result<Option<Self>, DecodeError> {
        let index = build_j2k_codestream_index(payload, Some((n_vals, max_image_samples)))?;
        if index.is_single_tile_single_precinct() {
            return Ok(None);
        }
        Ok(Some(Self {
            ref_val,
            bin_scale,
            dec_scale,
            bpv,
            n_vals,
            index,
            bitmap,
        }))
    }

    /// Decode coded sample `ranges` (`0..self.n_vals`) from full J2K codestream `payload`.
    pub fn decode_coded_ranges(
        &self,
        payload: &[u8],
        ranges: &[RangeSpec],
        out: &mut OutputSlice<'_>,
    ) -> Result<(), DecodeError> {
        let total_req = validate_ranges(ranges, self.n_vals, out.len())?;
        if total_req == 0 {
            return Ok(());
        }
        let tile_reqs = compute_tile_roi_requests(&self.index.header, &self.index.tiles, ranges);
        let mut decoded_tiles: Vec<(usize, Rect, Vec<u32>)> = Vec::with_capacity(tile_reqs.len());

        for (tidx, req_rect) in tile_reqs {
            let tile = &self.index.tiles[tidx];
            if tile.parts.is_empty() || req_rect.is_empty() {
                continue;
            }
            let stream: Cow<'_, [u8]> = if tile.parts.len() == 1 {
                let p = &tile.parts[0];
                Cow::Borrowed(&payload[p.data_start..p.data_end])
            } else {
                let mut combined = Vec::new();
                for p in &tile.parts {
                    combined.extend_from_slice(&payload[p.data_start..p.data_end]);
                }
                Cow::Owned(combined)
            };
            let samples =
                decode_tile_roi_dispatch(&self.index.header, tile, &stream, req_rect, self.bpv)?;
            decoded_tiles.push((tidx, req_rect, samples));
        }

        write_j2k_ranges_from_tiles(
            &self.index.header,
            &decoded_tiles,
            ranges,
            self.ref_val,
            self.bin_scale,
            self.dec_scale,
            out,
        );
        Ok(())
    }
}

/// Split coded `ranges` into per-tile bounding rectangles `(tile_idx, req_rect)`.
pub fn compute_tile_roi_requests(
    header: &J2kMainHeader,
    tiles: &[J2kTileEntry],
    ranges: &[RangeSpec],
) -> Vec<(usize, Rect)> {
    let width = header.width;
    if width == 0 {
        return Vec::new();
    }
    let mut img_rects: Vec<Rect> = Vec::with_capacity(ranges.len() * 3);
    for &r in ranges {
        if r.len == 0 {
            continue;
        }
        let c_start = r.start;
        let c_end = r.start + r.len;
        let row0 = c_start / width;
        let row1 = (c_end - 1) / width;
        let col0 = c_start % width;
        let col1_end = ((c_end - 1) % width) + 1;
        if row0 == row1 {
            img_rects.push(Rect {
                x0: header.xosiz + col0,
                x1: header.xosiz + col1_end,
                y0: header.yosiz + row0,
                y1: header.yosiz + row0 + 1,
            });
        } else {
            let mut mid_y0 = row0;
            if col0 != 0 {
                img_rects.push(Rect {
                    x0: header.xosiz + col0,
                    x1: header.xsiz,
                    y0: header.yosiz + row0,
                    y1: header.yosiz + row0 + 1,
                });
                mid_y0 = row0 + 1;
            }
            let mid_y1 = if col1_end == width { row1 + 1 } else { row1 };
            if mid_y1 > mid_y0 {
                img_rects.push(Rect {
                    x0: header.xosiz,
                    x1: header.xsiz,
                    y0: header.yosiz + mid_y0,
                    y1: header.yosiz + mid_y1,
                });
            }
            if col1_end != width {
                img_rects.push(Rect {
                    x0: header.xosiz,
                    x1: header.xosiz + col1_end,
                    y0: header.yosiz + row1,
                    y1: header.yosiz + row1 + 1,
                });
            }
        }
    }

    let mut per_tile_bbox: Vec<Option<Rect>> = vec![None; tiles.len()];
    for ir in &img_rects {
        let tx0 = (ir.x0.saturating_sub(header.xtosiz)) / header.xtsiz;
        let tx1 = ((ir.x1 - 1).saturating_sub(header.xtosiz) / header.xtsiz)
            .min(header.num_tiles_x.saturating_sub(1));
        let ty0 = (ir.y0.saturating_sub(header.ytosiz)) / header.ytsiz;
        let ty1 = ((ir.y1 - 1).saturating_sub(header.ytosiz) / header.ytsiz)
            .min(header.num_tiles_y.saturating_sub(1));
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let tidx = ty * header.num_tiles_x + tx;
                let inter = ir.intersect(tiles[tidx].tile_rect);
                if inter.is_empty() {
                    continue;
                }
                per_tile_bbox[tidx] = Some(match per_tile_bbox[tidx] {
                    None => inter,
                    Some(prev) => Rect {
                        x0: prev.x0.min(inter.x0),
                        x1: prev.x1.max(inter.x1),
                        y0: prev.y0.min(inter.y0),
                        y1: prev.y1.max(inter.y1),
                    },
                });
            }
        }
    }

    per_tile_bbox
        .into_iter()
        .enumerate()
        .filter_map(|(tidx, opt)| opt.map(|rect| (tidx, rect)))
        .collect()
}

fn decode_tile_roi_dispatch(
    header: &J2kMainHeader,
    tile: &J2kTileEntry,
    stream: &[u8],
    req_rect: Rect,
    bpv: u8,
) -> Result<Vec<u32>, DecodeError> {
    if bpv < 20 && tile.cod.wavelet == 0 && header.num_tiles > 1 {
        if let Some(samples) = try_decode_single_tile_hayro(header, tile, stream, req_rect)? {
            return Ok(samples);
        }
    }
    if bpv < 20 && tile.cod.wavelet == 0 && header.num_tiles == 1 {
        if let Some(samples) =
            try_decode_single_tile_precinct_hayro(header, tile, stream, req_rect)?
        {
            return Ok(samples);
        }
    }
    decode_j2k_tile_roi(
        header.bit_depth,
        tile.tile_rect,
        &tile.cod,
        &tile.qcd,
        stream,
        req_rect,
    )
}

fn encode_single_tile_codestream(
    bit_depth: u8,
    tile_rect: Rect,
    cod: &CodingParams,
    qcd: &QuantParams,
    tile_stream: &[u8],
) -> Vec<u8> {
    let mut cs = Vec::with_capacity(128 + tile_stream.len());
    let u32_c = |v: usize| u32::try_from(v).unwrap_or(u32::MAX).to_be_bytes();
    // SOC
    cs.extend_from_slice(&[0xFF, 0x4F]);
    // SIZ
    cs.extend_from_slice(&[0xFF, 0x51]);
    cs.extend_from_slice(&41u16.to_be_bytes());
    cs.extend_from_slice(&0u16.to_be_bytes());
    cs.extend_from_slice(&u32_c(tile_rect.x1));
    cs.extend_from_slice(&u32_c(tile_rect.y1));
    cs.extend_from_slice(&u32_c(tile_rect.x0));
    cs.extend_from_slice(&u32_c(tile_rect.y0));
    cs.extend_from_slice(&u32_c(tile_rect.width()));
    cs.extend_from_slice(&u32_c(tile_rect.height()));
    cs.extend_from_slice(&u32_c(tile_rect.x0));
    cs.extend_from_slice(&u32_c(tile_rect.y0));
    cs.extend_from_slice(&1u16.to_be_bytes());
    cs.push(bit_depth - 1);
    cs.push(1);
    cs.push(1);

    // COD
    let has_prec = (cod.csty & 0x01) != 0;
    let lcod = u16::try_from(12 + if has_prec { cod.nl as usize + 1 } else { 0 }).unwrap_or(12);
    cs.extend_from_slice(&[0xFF, 0x52]);
    cs.extend_from_slice(&lcod.to_be_bytes());
    cs.push(cod.csty & 0x01);
    cs.push(cod.prog as u8);
    cs.extend_from_slice(&cod.num_layers.to_be_bytes());
    cs.push(0);
    cs.push(cod.nl);
    cs.push(cod.xcb - 2);
    cs.push(cod.ycb - 2);
    cs.push(cod.cbstyle);
    cs.push(cod.wavelet);
    if has_prec {
        for &(px, py) in &cod.prec_sizes[..=cod.nl as usize] {
            cs.push((px & 0x0F) | ((py & 0x0F) << 4));
        }
    }

    // QCD
    cs.extend_from_slice(&[0xFF, 0x5C]);
    let sqcd = ((qcd.guard_bits & 0x07) << 5) | (qcd.style & 0x1F);
    let q_bytes = if qcd.style == 0 {
        qcd.entries.len()
    } else {
        qcd.entries.len() * 2
    };
    let lqcd = u16::try_from(3 + q_bytes).unwrap_or(u16::MAX);
    cs.extend_from_slice(&lqcd.to_be_bytes());
    cs.push(sqcd);
    if qcd.style == 0 {
        for &(eps, _) in &qcd.entries {
            cs.push((eps & 0x1F) << 3);
        }
    } else {
        for &(eps, mu) in &qcd.entries {
            let v = ((u16::from(eps & 0x1F)) << 11) | (mu & 0x07FF);
            cs.extend_from_slice(&v.to_be_bytes());
        }
    }

    // SOT + SOD + stream + EOC
    let psot = u32::try_from(12 + 2 + tile_stream.len()).unwrap_or(0);
    cs.extend_from_slice(&[0xFF, 0x90]);
    cs.extend_from_slice(&10u16.to_be_bytes());
    cs.extend_from_slice(&0u16.to_be_bytes());
    cs.extend_from_slice(&psot.to_be_bytes());
    cs.push(0);
    cs.push(1);
    cs.extend_from_slice(&[0xFF, 0x93]);
    cs.extend_from_slice(tile_stream);
    cs.extend_from_slice(&[0xFF, 0xD9]);
    cs
}

fn decode_hayro_and_crop(
    cs: &[u8],
    tile_rect: Rect,
    req_rect: Rect,
) -> Result<Option<Vec<u32>>, DecodeError> {
    let settings = DecodeSettings {
        resolve_palette_indices: false,
        strict: false,
        target_resolution: None,
        cancel: None,
    };
    let Ok(image) = Image::new(cs, &settings) else {
        return Ok(None);
    };
    let depth = image.original_bit_depth();
    if depth >= 20 {
        return Ok(None);
    }
    let mut ctx = DecoderContext::default();
    let Ok(decoded) = image.decode(&mut ctx) else {
        return Ok(None);
    };
    let comps = decoded.components();
    if comps.len() != 1 {
        return Ok(None);
    }
    let comp = &comps[0];
    let comp_depth = comp.bit_depth();
    if comp_depth >= 20 {
        return Ok(None);
    }
    let max_val = if comp_depth == 0 {
        0i64
    } else {
        i64::try_from((1u64 << comp_depth) - 1).unwrap_or(i64::MAX)
    };
    let samples = comp.samples();
    let tw = tile_rect.width();
    let th = tile_rect.height();
    if samples.len() < tw * th {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(req_rect.width() * req_rect.height());
    for y in req_rect.y0..req_rect.y1 {
        let row = (y - tile_rect.y0) * tw;
        for x in req_rect.x0..req_rect.x1 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "decoded hayro float sample is rounded and clamped to unsigned bit depth"
            )]
            let rounded = samples[row + (x - tile_rect.x0)].round() as i64;
            let v = rounded.clamp(0, max_val);
            out.push(u32::try_from(v).unwrap_or(0));
        }
    }
    Ok(Some(out))
}

fn try_decode_single_tile_hayro(
    header: &J2kMainHeader,
    tile: &J2kTileEntry,
    stream: &[u8],
    req_rect: Rect,
) -> Result<Option<Vec<u32>>, DecodeError> {
    if (tile.cod.csty & 0x06) != 0 {
        // Preserve SOP/EPH only via pure-Rust decoder if tile stream uses them.
        return Ok(None);
    }
    let cs = encode_single_tile_codestream(
        header.bit_depth,
        tile.tile_rect,
        &tile.cod,
        &tile.qcd,
        stream,
    );
    decode_hayro_and_crop(&cs, tile.tile_rect, req_rect)
}

fn try_decode_single_tile_precinct_hayro(
    header: &J2kMainHeader,
    tile: &J2kTileEntry,
    stream: &[u8],
    req_rect: Rect,
) -> Result<Option<Vec<u32>>, DecodeError> {
    if (tile.cod.csty & 0x06) != 0 {
        return Ok(None);
    }
    let subbands = build_subbands(tile.tile_rect, tile.cod.nl);
    let roi_plan = DwtRoiPlan::build(tile.tile_rect, tile.cod.nl, req_rect, tile.cod.wavelet);
    let sb_needs = roi_plan.subband_needs();
    let needed_cbs = compute_needed_codeblocks(&subbands, &sb_needs, &tile.cod);

    let mut layout = TileTier2Layout::new(
        tile.tile_rect,
        tile.cod.nl,
        tile.cod.xcb,
        tile.cod.ycb,
        &tile.cod.prec_sizes,
        &subbands,
    )?;
    let needed_precs = layout.needed_precincts(&needed_cbs);
    let order = build_tile_packet_order(
        tile.tile_rect,
        tile.cod.nl,
        tile.cod.num_layers,
        tile.cod.prog,
        &tile.cod.prec_sizes,
        stream.len(),
    )?;
    let termall = (tile.cod.cbstyle & 0x04) != 0;
    let bypass = (tile.cod.cbstyle & 0x01) != 0;
    let mut filtered_stream = Vec::with_capacity(stream.len() / 2 + 64);
    let mut pos = 0usize;
    for (layer, res, pidx) in order {
        if pos >= stream.len() {
            break;
        }
        let pkt_start = pos;
        let (hdr_len, body_len, _) = layout.parse_packet_header(
            &stream[pos..],
            layer,
            res,
            pidx,
            false,
            false,
            termall,
            bypass,
            false,
        )?;
        let pkt_end = (pos + hdr_len + body_len).min(stream.len());
        if needed_precs[res as usize][pidx] {
            filtered_stream.extend_from_slice(&stream[pkt_start..pkt_end]);
        } else {
            filtered_stream.push(0x00);
        }
        pos = pkt_end;
    }

    let cs = encode_single_tile_codestream(
        header.bit_depth,
        tile.tile_rect,
        &tile.cod,
        &tile.qcd,
        &filtered_stream,
    );
    decode_hayro_and_crop(&cs, tile.tile_rect, req_rect)
}

fn write_j2k_ranges_from_tiles(
    header: &J2kMainHeader,
    decoded_tiles: &[(usize, Rect, Vec<u32>)],
    ranges: &[RangeSpec],
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    out: &mut OutputSlice<'_>,
) {
    let width = header.width;
    let mut out_off = 0usize;
    for &r in ranges {
        for k in 0..r.len {
            let c_idx = r.start + k;
            let img_x = header.xosiz + (c_idx % width);
            let img_y = header.yosiz + (c_idx / width);
            let tx = (img_x - header.xtosiz) / header.xtsiz;
            let ty = (img_y - header.ytosiz) / header.ytsiz;
            let tidx = ty * header.num_tiles_x + tx;
            let mut raw = 0u32;
            for (dt_idx, rect, buf) in decoded_tiles {
                if *dt_idx == tidx
                    && img_x >= rect.x0
                    && img_x < rect.x1
                    && img_y >= rect.y0
                    && img_y < rect.y1
                {
                    let lx = img_x - rect.x0;
                    let ly = img_y - rect.y0;
                    raw = buf[ly * rect.width() + lx];
                    break;
                }
            }
            let val = (((raw as f64) * bin_scale) + ref_val) * dec_scale;
            out.set(out_off + k, val);
        }
        out_off += r.len;
    }
}

/// Non-generic GRIB2 Template `5.40` / `5.40000` Section 5 + Section 7 `ByteRangeSource`
/// dispatcher (handles constant `bpv == 0`, empty Section 7, and `n_vals == 0` all-masked
/// bitmaps before delegating to [`jump_decode_j2k_from_source`]).
#[expect(
    clippy::too_many_arguments,
    reason = "J2K section jump decoder takes range source, section 5/7 bounds, bitmap, grid info, decode options, and output"
)]
pub(crate) fn jump_decode_j2k_section_from_source(
    counter: &dyn ByteRangeSource,
    msg_offset: u64,
    sec5_bytes: &[u8],
    sec7_off: u64,
    sec7_len: usize,
    bmp: Option<&BitmapRef<'_>>,
    grid: &GridInfo,
    opts: DecodeOptions,
    segs: &[PhysSegment],
    total_req: usize,
    out: &mut OutputSlice<'_>,
) -> Result<Option<(usize, &'static str)>, DecodeError> {
    let tpl = &sec5_bytes[11..];
    if tpl.len() < 10 {
        return Err(DecodeError::Truncated {
            offset: usize::try_from(msg_offset).unwrap_or(usize::MAX),
            msg: "GRIB2 Template 5.40 shorter than 10 bytes",
        });
    }
    let bpv = tpl[8];
    let ref_val = f32_be(&tpl[0..4]) as f64;
    let bin_scale = i32::try_from(signed2(&tpl[4..6])).map_err(|_| DecodeError::InvalidData {
        msg: "GRIB2 Template 5.40 binary scale overflow".to_string(),
    })?;
    let dec_scale = signed2(&tpl[6..8]);
    let n_points = grid.number_of_points;
    let bmp_idx = match bmp {
        Some(b) => Some(BitmapJumpIndex::from_bitmap(b, n_points)?),
        None => None,
    };
    let n_vals = bmp_idx.as_ref().map_or(n_points, |bi| bi.total_valid());

    if n_vals == 0 {
        fill_prefix(out, total_req, opts.missing_value);
        return Ok(Some((0, "constant_fill")));
    }

    if bpv == 0 || sec7_len <= 5 {
        if let (Some(b), Some(bi)) = (bmp, bmp_idx.as_ref()) {
            decode_segs_with_bitmap(segs, b, bi, opts.missing_value, out, |cr, coded_out| {
                let cnt: usize = cr.iter().map(|r| r.len).sum();
                fill_prefix(coded_out, cnt, ref_val);
                Ok(())
            })?;
        } else {
            fill_prefix(out, total_req, ref_val);
        }
        return Ok(Some((0, "constant_fill")));
    }

    if bpv <= 32 {
        return jump_decode_j2k_from_source(
            counter,
            sec7_off + 5,
            sec7_len - 5,
            ref_val,
            codes_pow2(bin_scale),
            codes_pow10(-dec_scale),
            bpv,
            bmp,
            bmp_idx.as_ref(),
            grid,
            opts,
            segs,
            out,
        );
    }
    Ok(None)
}

/// Partial J2K decoding over a [`ByteRangeSource`] (skips unneeded tiles via SOT `Psot` seeks
/// and skips unneeded precinct packet bodies via `PLT` or compact packet-header hopping).
/// Returns `Ok(Some(strategy))` when partial J2K succeeded, or `Ok(None)` for single-tile
/// single-precinct streams that must fall back to full read.
#[expect(
    clippy::too_many_arguments,
    reason = "J2K codestream jump decoder takes range source, payload bounds, GRIB scaling, bitmap/index, grid info, options, and output"
)]
pub(crate) fn jump_decode_j2k_from_source(
    counter: &dyn ByteRangeSource,
    sec7_payload_off: u64,
    sec7_payload_len: usize,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    bpv: u8,
    bmp: Option<&BitmapRef<'_>>,
    bmp_idx: Option<&BitmapJumpIndex>,
    grid: &GridInfo,
    opts: DecodeOptions,
    segs: &[PhysSegment],
    out: &mut OutputSlice<'_>,
) -> Result<Option<(usize, &'static str)>, DecodeError> {
    let n_points = grid.number_of_points;
    let n_vals = bmp_idx.map_or(n_points, |bi| bi.total_valid());

    // Read J2K main header (expanding probe if main header exceeds 128 bytes).
    let mut probe_len = sec7_payload_len.min(128);
    let (header, first_sot) = loop {
        let hdr_buf = counter.read_range(sec7_payload_off, probe_len)?;
        match parse_j2k_main_header(&hdr_buf, Some((n_vals, n_points))) {
            Ok(res) => break res,
            Err(DecodeError::Truncated { .. }) if probe_len < sec7_payload_len => {
                probe_len = (probe_len * 2).min(sec7_payload_len);
            }
            Err(e) => return Err(e),
        }
    };

    // Walk tile-part headers via SOT .. SOD without reading tile-part packet payloads.
    let mut tiles = init_tile_entries(&header);

    let tail_check_off = sec7_payload_off + sec7_payload_len.saturating_sub(2) as u64;
    let has_eoc = if sec7_payload_len >= 2 {
        let mut tail = [0u8; 2];
        counter.read_exact_at(tail_check_off, &mut tail)?;
        tail == [0xFF, 0xD9]
    } else {
        false
    };

    let mut pos = first_sot;
    while pos + 2 <= sec7_payload_len {
        let mut marker_probe = 16usize.min(sec7_payload_len - pos);
        let first2 = counter.read_range(sec7_payload_off + pos as u64, marker_probe)?;
        let marker = u16_be(&first2[0..2]);
        if marker == 0xFFD9 {
            break;
        }
        if marker != 0xFF90 {
            return Err(DecodeError::InvalidData {
                msg: format!("expected J2K SOT (0xFF90) or EOC (0xFFD9), got 0x{marker:04X}"),
            });
        }
        let mut tp_buf = first2;
        let (part, cod_ov, qcd_ov) = loop {
            match parse_tile_part_header(&tp_buf, pos, sec7_payload_len, has_eoc, &header, &tiles) {
                Ok(res) => break res,
                Err(DecodeError::Truncated { .. }) if marker_probe < sec7_payload_len - pos => {
                    marker_probe = (marker_probe * 2).min(sec7_payload_len - pos);
                    tp_buf = counter.read_range(sec7_payload_off + pos as u64, marker_probe)?;
                }
                Err(e) => return Err(e),
            }
        };
        let isot = part.isot;
        if let Some(c) = cod_ov {
            tiles[isot].cod = c;
        }
        if let Some(q) = qcd_ov {
            tiles[isot].qcd = q;
        }
        pos = part.data_end;
        tiles[isot].parts.push(part);
    }

    for t in &mut tiles {
        t.parts.sort_by_key(|p| p.tpsot);
    }

    if tiles_are_single_tile_single_precinct(&tiles) {
        return Ok(None);
    }

    let coded_ranges = map_segs_to_coded_ranges(segs, bmp, bmp_idx);

    let tile_reqs = compute_tile_roi_requests(&header, &tiles, &coded_ranges);
    let mut decoded_tiles: Vec<(usize, Rect, Vec<u32>)> = Vec::with_capacity(tile_reqs.len());
    let mut spans_fetched = 0usize;

    if tiles.len() > 1 {
        // Multi-tile: fetch ONLY the tile-parts for overlapping tiles.
        let mut raw_spans: Vec<(usize, u64, usize)> = Vec::new();
        for &(tidx, _) in &tile_reqs {
            for p in &tiles[tidx].parts {
                let len = p.data_end.saturating_sub(p.data_start);
                if len > 0 {
                    raw_spans.push((tidx, sec7_payload_off + p.data_start as u64, len));
                }
            }
        }
        let spans: Vec<ByteSpan> = raw_spans
            .iter()
            .enumerate()
            .map(|(id, &(_, offset, length))| ByteSpan {
                id,
                offset,
                length: length as u64,
            })
            .collect();
        let coalesced = coalesce_byte_ranges(&spans, 0, DEFAULT_SOURCE_MAX_CHUNK_BYTES);
        spans_fetched = coalesced.len();
        let reqs: Vec<(u64, usize)> = coalesced
            .iter()
            .map(|cr| {
                let len = usize::try_from(cr.byte_len()).map_err(|_| DecodeError::InvalidData {
                    msg: "J2K tile span exceeds usize".to_string(),
                })?;
                Ok((cr.start, len))
            })
            .collect::<Result<_, DecodeError>>()?;
        let fetched = if reqs.is_empty() {
            Vec::new()
        } else {
            counter.read_ranges(&reqs)?
        };
        let mut span_slices: Vec<&[u8]> = vec![&[][..]; raw_spans.len()];
        for (cr, buf) in coalesced.iter().zip(fetched.iter()) {
            for item in &cr.items {
                span_slices[item.id] = &buf[item.rel_offset..item.rel_offset + item.length];
            }
        }
        // Assemble each tile's bytes in `raw_spans` (`tpsot`) order rather than file-offset order.
        let mut per_tile_bytes: Vec<Vec<u8>> = vec![Vec::new(); tiles.len()];
        for (idx, &(tidx, _, _)) in raw_spans.iter().enumerate() {
            per_tile_bytes[tidx].extend_from_slice(span_slices[idx]);
        }
        for (tidx, req_rect) in tile_reqs {
            let samples = decode_tile_roi_dispatch(
                &header,
                &tiles[tidx],
                &per_tile_bytes[tidx],
                req_rect,
                bpv,
            )?;
            decoded_tiles.push((tidx, req_rect, samples));
        }
    } else if let Some((tidx, req_rect)) = tile_reqs.into_iter().next() {
        // Single-tile multi-precinct: skip unneeded precinct packet bodies via PLT or packet-header hopping.
        let tile = &tiles[tidx];
        let subbands = build_subbands(tile.tile_rect, tile.cod.nl);
        let roi_plan = DwtRoiPlan::build(tile.tile_rect, tile.cod.nl, req_rect, tile.cod.wavelet);
        let sb_needs = roi_plan.subband_needs();
        let needed_cbs = compute_needed_codeblocks(&subbands, &sb_needs, &tile.cod);

        let all_plt: Vec<usize> = tile
            .parts
            .iter()
            .flat_map(|p| p.plt_lengths.iter().copied())
            .collect();
        let total_stream_len: usize = tile
            .parts
            .iter()
            .map(|p| p.data_end.saturating_sub(p.data_start))
            .sum();

        let use_filtered_hayro = bpv < 20
            && header.bit_depth < 20
            && tile.cod.wavelet == 0
            && (tile.cod.csty & 0x06) == 0;

        if !all_plt.is_empty() && tile.parts.len() == 1 && !use_filtered_hayro {
            let mut layout = TileTier2Layout::new(
                tile.tile_rect,
                tile.cod.nl,
                tile.cod.xcb,
                tile.cod.ycb,
                &tile.cod.prec_sizes,
                &subbands,
            )?;
            let needed_precs = layout.needed_precincts(&needed_cbs);
            let base_off = tile.parts[0].data_start;
            let part_end = tile.parts[0].data_end;
            let order = build_tile_packet_order(
                tile.tile_rect,
                tile.cod.nl,
                tile.cod.num_layers,
                tile.cod.prog,
                &tile.cod.prec_sizes,
                all_plt.len(),
            )?;
            let mut pkt_off = 0usize;
            let mut needed_pkts: Vec<(usize, u16, u8, usize, usize, usize)> = Vec::new();
            let mut spans = Vec::new();
            for (k, (&plen, &(layer, res, pidx))) in all_plt.iter().zip(order.iter()).enumerate() {
                let abs_off =
                    base_off
                        .checked_add(pkt_off)
                        .ok_or_else(|| DecodeError::InvalidData {
                            msg: "J2K PLT packet offset overflow".to_string(),
                        })?;
                let pkt_end =
                    abs_off
                        .checked_add(plen)
                        .ok_or_else(|| DecodeError::InvalidData {
                            msg: "J2K PLT packet length overflow".to_string(),
                        })?;
                if pkt_end > part_end {
                    return Err(DecodeError::InvalidData {
                        msg: format!(
                            "J2K PLT packet end {pkt_end} exceeds tile-part end {part_end}"
                        ),
                    });
                }
                if needed_precs[res as usize][pidx] && plen > 0 {
                    spans.push(ByteSpan {
                        id: needed_pkts.len(),
                        offset: sec7_payload_off + abs_off as u64,
                        length: plen as u64,
                    });
                    needed_pkts.push((k, layer, res, pidx, pkt_off, plen));
                }
                pkt_off = pkt_off
                    .checked_add(plen)
                    .ok_or_else(|| DecodeError::InvalidData {
                        msg: "J2K PLT cumulative offset overflow".to_string(),
                    })?;
            }
            let coalesced = coalesce_byte_ranges(&spans, 0, DEFAULT_SOURCE_MAX_CHUNK_BYTES);
            spans_fetched = coalesced.len();
            let reqs: Vec<(u64, usize)> = coalesced
                .iter()
                .map(|cr| {
                    let len =
                        usize::try_from(cr.byte_len()).map_err(|_| DecodeError::InvalidData {
                            msg: "J2K packet span exceeds usize".to_string(),
                        })?;
                    Ok((cr.start, len))
                })
                .collect::<Result<_, DecodeError>>()?;
            let fetched = if reqs.is_empty() {
                Vec::new()
            } else {
                counter.read_ranges(&reqs)?
            };
            let mut pkt_slices: Vec<&[u8]> = vec![&[][..]; needed_pkts.len()];
            for (cr, buf) in coalesced.iter().zip(fetched.iter()) {
                for item in &cr.items {
                    pkt_slices[item.id] = &buf[item.rel_offset..item.rel_offset + item.length];
                }
            }
            let has_sop = (tile.cod.csty & 0x02) != 0;
            let has_eph = (tile.cod.csty & 0x04) != 0;
            let termall = (tile.cod.cbstyle & 0x04) != 0;
            let bypass = (tile.cod.cbstyle & 0x01) != 0;
            for (idx_p, &(_, layer, res, pidx, _, _)) in needed_pkts.iter().enumerate() {
                let pdata = pkt_slices[idx_p];
                let (hdr_len, body_len, pending) = layout.parse_packet_header(
                    pdata, layer, res, pidx, has_sop, has_eph, termall, bypass, false,
                )?;
                let body_end = (hdr_len + body_len).min(pdata.len());
                layout.push_packet_body(&pdata[hdr_len..body_end], pending, Some(&needed_cbs));
            }
            let pkt_cbs = layout.into_decoded();
            let samples = reconstruct_tile_roi(
                header.bit_depth,
                &tile.cod,
                &tile.qcd,
                &pkt_cbs,
                &subbands,
                &roi_plan,
                Some(&needed_cbs),
            )?;
            decoded_tiles.push((tidx, req_rect, samples));
        } else if tile.parts.len() == 1 {
            // Packet-header hopping over ByteRangeSource (skips reading unneeded packet bodies).
            let part = &tile.parts[0];
            let stream_end = part.data_end;
            let has_sop = (tile.cod.csty & 0x02) != 0;
            let has_eph = (tile.cod.csty & 0x04) != 0;
            let termall = (tile.cod.cbstyle & 0x04) != 0;
            let bypass = (tile.cod.cbstyle & 0x01) != 0;
            let mut layout = TileTier2Layout::new(
                tile.tile_rect,
                tile.cod.nl,
                tile.cod.xcb,
                tile.cod.ycb,
                &tile.cod.prec_sizes,
                &subbands,
            )?;
            let needed_precs = layout.needed_precincts(&needed_cbs);
            let order = build_tile_packet_order(
                tile.tile_rect,
                tile.cod.nl,
                tile.cod.num_layers,
                tile.cod.prog,
                &tile.cod.prec_sizes,
                total_stream_len,
            )?;

            let mut filtered_hayro = if use_filtered_hayro {
                Some(Vec::with_capacity(total_stream_len / 2 + 64))
            } else {
                None
            };
            let mut pos = part.data_start;
            for (layer, res, pidx) in order {
                if pos >= stream_end {
                    break;
                }
                let mut hdr_probe = 32usize.min(stream_end - pos);
                let mut hdr_buf = counter.read_range(sec7_payload_off + pos as u64, hdr_probe)?;
                spans_fetched += 1;
                let (hdr_len, body_len, pending) = loop {
                    let is_partial = hdr_probe < stream_end - pos;
                    match layout.parse_packet_header(
                        &hdr_buf, layer, res, pidx, has_sop, has_eph, termall, bypass, is_partial,
                    ) {
                        Ok(res) => break res,
                        Err(DecodeError::Truncated { .. }) if is_partial => {
                            hdr_probe = (hdr_probe * 2).min(stream_end - pos);
                            hdr_buf =
                                counter.read_range(sec7_payload_off + pos as u64, hdr_probe)?;
                            spans_fetched += 1;
                        }
                        Err(e) => return Err(e),
                    }
                };
                let body_start = pos + hdr_len;
                let body_end = body_start.saturating_add(body_len).min(stream_end);
                let actual_body_len = body_end.saturating_sub(body_start);
                if needed_precs[res as usize][pidx] {
                    let body_vec;
                    let body_slice: &[u8] = if hdr_buf.len() >= hdr_len + actual_body_len {
                        &hdr_buf[hdr_len..hdr_len + actual_body_len]
                    } else {
                        let already = hdr_buf.len().saturating_sub(hdr_len);
                        let mut full = Vec::with_capacity(actual_body_len);
                        if already > 0 {
                            full.extend_from_slice(&hdr_buf[hdr_len..]);
                        }
                        let rem = actual_body_len - already;
                        if rem > 0 {
                            let tail = counter.read_range(
                                sec7_payload_off + (body_start + already) as u64,
                                rem,
                            )?;
                            spans_fetched += 1;
                            full.extend_from_slice(&tail);
                        }
                        body_vec = full;
                        &body_vec
                    };
                    if let Some(ref mut fh) = filtered_hayro {
                        fh.extend_from_slice(&hdr_buf[..hdr_len]);
                        fh.extend_from_slice(body_slice);
                    } else {
                        layout.push_packet_body(body_slice, pending, Some(&needed_cbs));
                    }
                } else if let Some(ref mut fh) = filtered_hayro {
                    fh.push(0x00);
                }
                pos = body_end;
            }

            let samples = if let Some(fh) = filtered_hayro {
                let cs = encode_single_tile_codestream(
                    header.bit_depth,
                    tile.tile_rect,
                    &tile.cod,
                    &tile.qcd,
                    &fh,
                );
                if let Some(h_samples) = decode_hayro_and_crop(&cs, tile.tile_rect, req_rect)? {
                    h_samples
                } else {
                    return Ok(None);
                }
            } else {
                let pkt_cbs = layout.into_decoded();
                reconstruct_tile_roi(
                    header.bit_depth,
                    &tile.cod,
                    &tile.qcd,
                    &pkt_cbs,
                    &subbands,
                    &roi_plan,
                    Some(&needed_cbs),
                )?
            };
            decoded_tiles.push((tidx, req_rect, samples));
        } else {
            // Multi-part single tile: read concatenated stream.
            let mut combined = Vec::with_capacity(total_stream_len);
            for p in &tile.parts {
                let len = p.data_end.saturating_sub(p.data_start);
                if len > 0 {
                    combined.extend_from_slice(
                        &counter.read_range(sec7_payload_off + p.data_start as u64, len)?,
                    );
                    spans_fetched += 1;
                }
            }
            let samples = decode_tile_roi_dispatch(&header, tile, &combined, req_rect, bpv)?;
            decoded_tiles.push((tidx, req_rect, samples));
        }
    }

    if let (Some(b), Some(bi)) = (bmp, bmp_idx) {
        decode_segs_with_bitmap(segs, b, bi, opts.missing_value, out, |cr, coded_out| {
            write_j2k_ranges_from_tiles(
                &header,
                &decoded_tiles,
                cr,
                ref_val,
                bin_scale,
                dec_scale,
                coded_out,
            );
            Ok(())
        })?;
    } else {
        write_j2k_ranges_from_tiles(
            &header,
            &decoded_tiles,
            &coded_ranges,
            ref_val,
            bin_scale,
            dec_scale,
            out,
        );
        apply_segment_reversals(segs, out);
    }

    let strategy = match (tiles.len() > 1, bmp.is_some()) {
        (true, true) => "bitmap_j2k_tile_jump",
        (true, false) => "j2k_tile_jump",
        (false, true) => "bitmap_j2k_precinct_jump",
        (false, false) => "j2k_precinct_jump",
    };
    Ok(Some((spans_fetched, strategy)))
}

pub(crate) fn map_segs_to_coded_ranges(
    segs: &[PhysSegment],
    bmp: Option<&BitmapRef<'_>>,
    bmp_idx: Option<&BitmapJumpIndex>,
) -> Vec<RangeSpec> {
    let mut coded_ranges = Vec::with_capacity(segs.len());
    if let (Some(b), Some(bi)) = (bmp, bmp_idx) {
        for s in segs {
            let c_start = bi.rank(b, s.phys_start);
            let c_end = bi.rank(b, s.phys_start + s.len);
            coded_ranges.push(RangeSpec {
                start: c_start,
                len: c_end - c_start,
            });
        }
    } else {
        for s in segs {
            coded_ranges.push(RangeSpec {
                start: s.phys_start,
                len: s.len,
            });
        }
    }
    coded_ranges
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::decode_submessage;
    use crate::decode::jump::{build_jump_plan, decode_grib_ranges, JumpPlan};
    use crate::decode::jump_info::jump_decode_from_source;
    use crate::encode::{
        bundle_grib2_messages, encode_grib2_message, Grib2EncodeSpec, GridSpec, InputValues,
        PackingSpec,
    };
    use crate::header::GribFile;
    use crate::j2k::dwt::{
        dwt_53_forward_2d, dwt_53_inverse_2d, dwt_53_inverse_2d_roi, dwt_97_forward_2d,
        dwt_97_inverse_2d, dwt_97_inverse_2d_roi,
    };
    use crate::j2k::encoder::encode_j2k_u32_with_options;
    use gribx_registry::Registry;

    struct NonContiguousSlice<'a>(&'a [u8]);

    impl ByteRangeSource for NonContiguousSlice<'_> {
        fn total_len(&self) -> Option<u64> {
            Some(self.0.len() as u64)
        }

        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), DecodeError> {
            let off = usize::try_from(offset).map_err(|_| DecodeError::Truncated {
                offset: usize::MAX,
                msg: "offset overflow",
            })?;
            let end = off.checked_add(buf.len()).ok_or(DecodeError::Truncated {
                offset: off,
                msg: "end overflow",
            })?;
            if end > self.0.len() {
                return Err(DecodeError::Truncated {
                    offset: self.0.len(),
                    msg: "truncated slice",
                });
            }
            buf.copy_from_slice(&self.0[off..end]);
            Ok(())
        }
    }

    fn splice_j2k_sec7(base_msg: &[u8], codestream: &[u8]) -> Vec<u8> {
        let gf = GribFile::from_bytes(base_msg.to_vec());
        let sub = &gf.submessages()[0];
        let s7 = sub.sections[7].unwrap();
        let mut out = Vec::with_capacity(s7.offset + 5 + codestream.len() + 4);
        out.extend_from_slice(&base_msg[..s7.offset]);
        let new_s7_len = (5 + codestream.len()) as u32;
        out.extend_from_slice(&new_s7_len.to_be_bytes());
        out.push(7);
        out.extend_from_slice(codestream);
        out.extend_from_slice(b"7777");
        let total = out.len() as u64;
        out[8..16].copy_from_slice(&total.to_be_bytes());
        out
    }

    fn inject_plt_marker(codestream: &[u8]) -> Vec<u8> {
        let header_res = parse_j2k_main_header(codestream, None).unwrap();
        let (hdr, mut pos) = header_res;
        let has_eoc = codestream.ends_with(&[0xFF, 0xD9]);
        let mut out = Vec::with_capacity(codestream.len() + 256);
        out.extend_from_slice(&codestream[..pos]);
        while pos + 2 <= codestream.len() {
            let m = u16_be(&codestream[pos..pos + 2]);
            if m == 0xFFD9 {
                out.extend_from_slice(&codestream[pos..]);
                break;
            }
            assert_eq!(m, 0xFF90);
            let (part, cod_ov, _) = parse_tile_part_header(
                &codestream[pos..],
                pos,
                codestream.len(),
                has_eoc,
                &hdr,
                &[],
            )
            .unwrap();
            let cod = cod_ov.as_ref().unwrap_or(&hdr.main_cod);
            let t_rect = hdr.tile_rect(part.isot % hdr.num_tiles_x, part.isot / hdr.num_tiles_x);
            let subbands = build_subbands(t_rect, cod.nl);
            let pkt_data = &codestream[part.data_start..part.data_end];
            let order = build_tile_packet_order(
                t_rect,
                cod.nl,
                cod.num_layers,
                cod.prog,
                &cod.prec_sizes,
                usize::MAX,
            )
            .unwrap();
            let mut layout =
                TileTier2Layout::new(t_rect, cod.nl, cod.xcb, cod.ycb, &cod.prec_sizes, &subbands)
                    .unwrap();
            let has_sop = (cod.csty & 0x02) != 0;
            let has_eph = (cod.csty & 0x04) != 0;
            let termall = (cod.cbstyle & 0x04) != 0;
            let bypass = (cod.cbstyle & 0x01) != 0;
            let mut pkt_pos = 0usize;
            let mut plt_payload = vec![0u8]; // Zplt = 0
            for (layer, res, pidx) in order {
                if pkt_pos >= pkt_data.len() {
                    break;
                }
                let (hdr_len, body_len, _) = layout
                    .parse_packet_header(
                        &pkt_data[pkt_pos..],
                        layer,
                        res,
                        pidx,
                        has_sop,
                        has_eph,
                        termall,
                        bypass,
                        false,
                    )
                    .unwrap();
                let mut len = hdr_len + body_len;
                pkt_pos += len;
                let mut enc = Vec::new();
                enc.push((len & 0x7F) as u8);
                len >>= 7;
                while len > 0 {
                    enc.push(((len & 0x7F) as u8) | 0x80);
                    len >>= 7;
                }
                for &b in enc.iter().rev() {
                    plt_payload.push(b);
                }
            }
            let lplt = (2 + plt_payload.len()) as u16;
            let plt_seg_len = 2 + 2 + plt_payload.len();
            let new_psot = (part.data_end - pos + plt_seg_len) as u32;
            // Write updated SOT + pre-SOD markers + PLT + SOD + payload
            out.extend_from_slice(&[0xFF, 0x90]);
            out.extend_from_slice(&10u16.to_be_bytes());
            out.extend_from_slice(&(part.isot as u16).to_be_bytes());
            out.extend_from_slice(&new_psot.to_be_bytes());
            out.push(part.tpsot);
            out.push(1); // TNsot
                         // Any COD/QCD between SOT+12 and SOD
            out.extend_from_slice(&codestream[pos + 12..part.data_start - 2]);
            out.extend_from_slice(&[0xFF, 0x58]);
            out.extend_from_slice(&lplt.to_be_bytes());
            out.extend_from_slice(&plt_payload);
            out.extend_from_slice(&[0xFF, 0x93]);
            out.extend_from_slice(&codestream[part.data_start..part.data_end]);
            pos = part.data_end;
        }
        out
    }

    fn assert_f64_ranges_exact(sliced: &[f64], full: &[f64], ranges: &[RangeSpec]) {
        let mut cursor = 0usize;
        for r in ranges {
            for k in 0..r.len {
                let got = sliced[cursor];
                let exp = full[r.start + k];
                if exp.is_nan() {
                    assert!(got.is_nan(), "idx {}: expected NaN, got {got}", r.start + k);
                } else {
                    assert_eq!(got, exp, "mismatch at logical index {}", r.start + k);
                }
                cursor += 1;
            }
        }
        assert_eq!(cursor, sliced.len());
    }

    fn crop_subband<T: Copy>(data: &[T], bounds: Rect, need: Rect) -> Vec<T> {
        if need.is_empty() {
            return Vec::new();
        }
        let bw = bounds.width();
        let mut out = Vec::with_capacity(need.width() * need.height());
        for y in need.y0..need.y1 {
            let row = (y - bounds.y0) * bw;
            let x0 = need.x0 - bounds.x0;
            let x1 = need.x1 - bounds.x0;
            out.extend_from_slice(&data[row + x0..row + x1]);
        }
        out
    }

    #[test]
    fn dwt_roi_matches_full_inverse() {
        let tile = Rect {
            x0: 0,
            x1: 64,
            y0: 0,
            y1: 64,
        };
        let nl = 4u8;
        let subbands = build_subbands(tile, nl);
        let ints: Vec<i64> = (0..64 * 64)
            .map(|i| (((i * 37) ^ (i >> 3)) % 1024) as i64 - 512)
            .collect();
        let sb53 = dwt_53_forward_2d(&ints, tile, nl);
        let full53 = dwt_53_inverse_2d(&sb53, tile, nl);

        let floats: Vec<f64> = ints.iter().map(|&v| v as f64).collect();
        let sb97 = dwt_97_forward_2d(&floats, tile, nl);
        let full97 = dwt_97_inverse_2d(&sb97, tile, nl);

        for req in [
            Rect {
                x0: 0,
                x1: 1,
                y0: 0,
                y1: 1,
            },
            Rect {
                x0: 1,
                x1: 2,
                y0: 1,
                y1: 2,
            },
            Rect {
                x0: 3,
                x1: 29,
                y0: 5,
                y1: 41,
            },
            Rect {
                x0: 31,
                x1: 64,
                y0: 33,
                y1: 64,
            },
        ] {
            let plan = DwtRoiPlan::build(tile, nl, req, 1);
            let needs53 = plan.subband_needs();
            let cropped53: Vec<Vec<i64>> = sb53
                .iter()
                .enumerate()
                .map(|(si, d)| crop_subband(d, subbands[si].bounds, needs53[si]))
                .collect();
            let roi53 = dwt_53_inverse_2d_roi(&cropped53, &plan);
            for y in req.y0..req.y1 {
                for x in req.x0..req.x1 {
                    let g = roi53[(y - req.y0) * req.width() + (x - req.x0)];
                    let e = full53[y * tile.width() + x];
                    assert_eq!(g, e, "5/3 ROI mismatch at ({x},{y}) for {req:?}");
                }
            }

            let plan97 = DwtRoiPlan::build(tile, nl, req, 0);
            let needs97 = plan97.subband_needs();
            let cropped97: Vec<Vec<f64>> = sb97
                .iter()
                .enumerate()
                .map(|(si, d)| crop_subband(d, subbands[si].bounds, needs97[si]))
                .collect();
            let roi97 = dwt_97_inverse_2d_roi(&cropped97, &plan97);
            for y in req.y0..req.y1 {
                for x in req.x0..req.x1 {
                    let g = roi97[(y - req.y0) * req.width() + (x - req.x0)];
                    let e = full97[y * tile.width() + x];
                    assert!(
                        (g - e).abs() <= 1e-10,
                        "9/7 ROI mismatch at ({x},{y}): {g} vs {e}"
                    );
                }
            }
        }
    }

    #[test]
    fn j2k_single_tile_single_precinct_falls_back() {
        let nx = 64usize;
        let ny = 32usize;
        let vals: Vec<f64> = (0..nx * ny)
            .map(|i| 250.0 + (i % 97) as f64 * 0.25)
            .collect();
        let spec = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: nx as u32,
                nj: ny as u32,
                lat_first: 10.0,
                lat_last: -10.0,
                lon_first: 0.0,
                lon_last: 20.0,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib2EncodeSpec::default()
        };
        let msg = encode_grib2_message(
            InputValues::F64(&vals),
            &spec,
            PackingSpec::Jpeg2000 {
                bits_per_value: 12,
                decimal_scale_factor: 1,
                compression_type: 0,
                compression_ratio: 255,
            },
        )
        .unwrap();
        let gf = GribFile::from_bytes(msg);
        let meta = gf.resolve_all_meta(Registry::global(), false, false);
        let sub = &gf.submessages()[0];
        let plan = build_jump_plan(gf.as_bytes(), sub, &meta[0].grid).unwrap();
        assert!(matches!(plan, JumpPlan::FullFallback));

        let ranges = [RangeSpec {
            start: 100,
            len: 50,
        }];
        let src = NonContiguousSlice(gf.as_bytes());
        let mut out = vec![0.0_f64; 50];
        let stats = jump_decode_from_source(
            &src,
            sub.msg_offset as u64,
            sub.sub_index,
            DecodeOptions::default(),
            None,
            &ranges,
            &mut OutputSlice::F64(&mut out),
        )
        .unwrap();
        assert_eq!(stats.strategy, "full_fallback");
    }

    #[test]
    fn j2k_multi_tile_jump_parity_and_telemetry() {
        let nx = 256usize;
        let ny = 128usize;
        let n_pts = nx * ny;
        let spec = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: nx as u32,
                nj: ny as u32,
                lat_first: 50.0,
                lat_last: -50.0,
                lon_first: 0.0,
                lon_last: 350.0,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib2EncodeSpec::default()
        };

        let ranges = [
            RangeSpec {
                start: 68 * nx + 70,
                len: 40,
            },
            RangeSpec {
                start: 90 * nx + 140,
                len: 55,
            },
        ];
        let total_req = 95usize;

        for (bpv, lossy, ratio) in [(12u8, false, 255u8), (24, false, 255), (16, true, 12)] {
            for with_nan in [false, true] {
                let mut vals = Vec::with_capacity(n_pts);
                for y in 0..ny {
                    for x in 0..nx {
                        if with_nan && (x == 5 && y == 5) {
                            vals.push(f64::NAN);
                        } else {
                            let s = (((x * 13 + y * 29) % 1000) as f64) * 0.25;
                            vals.push(s);
                        }
                    }
                }
                let base_msg = encode_grib2_message(
                    InputValues::F64(&vals),
                    &spec,
                    PackingSpec::Jpeg2000 {
                        bits_per_value: bpv,
                        decimal_scale_factor: 0,
                        compression_type: if lossy { 1 } else { 0 },
                        compression_ratio: ratio,
                    },
                )
                .unwrap();

                // Extract Sec5 parameters via decode_submessage? Simpler: encode raw integer samples matching Sec5 ref/scale,
                // OR build integer samples scaled to [0..max_q] and replace Sec7. Wait: if we encode vals with integer values >= 0,
                // wait: we can extract Sec5 ref/bin/dec from base_msg, or encode simple integers 0..=max with a known ref=0,
                // but `splice_j2k_sec7` with base_msg's Sec5 expects J2K samples matching base_msg's Sec5 ref/bin/dec.
                // Let's compute the exact quantized u32 samples matching base_msg's Sec5!
                let gf0 = GribFile::from_bytes(base_msg.clone());
                let s5 = gf0.submessages()[0].sections[5]
                    .unwrap()
                    .slice(gf0.as_bytes());
                let ref_val = crate::bitstream::f32_be(&s5[11..15]) as f64;
                let bin_e = i32::try_from(crate::bitstream::signed2(&s5[15..17])).unwrap();
                let dec_d = crate::bitstream::signed2(&s5[17..19]);
                let bin_factor = crate::bitstream::codes_pow2(-bin_e);
                let dec_factor = crate::bitstream::codes_pow10(dec_d);
                let n_coded = vals.iter().filter(|v| !v.is_nan()).count();
                let mut q_samples = Vec::with_capacity(n_coded);
                let max_int = (1u64 << bpv) - 1;
                for &v in &vals {
                    if !v.is_nan() {
                        let q = (((v * dec_factor - ref_val) * bin_factor).round())
                            .clamp(0.0, max_int as f64) as u32;
                        q_samples.push(q);
                    }
                }
                let (w_j2k, h_j2k) = if with_nan { (n_coded, 1) } else { (nx, ny) };
                let (tw, th) = if with_nan { (4096, 1) } else { (64, 64) };
                let cs = encode_j2k_u32_with_options(
                    &q_samples,
                    w_j2k,
                    h_j2k,
                    bpv,
                    lossy,
                    ratio,
                    Some((tw, th)),
                    None,
                )
                .unwrap();
                let msg = splice_j2k_sec7(&base_msg, &cs);

                let gf = GribFile::from_bytes(msg);
                let meta = gf.resolve_all_meta(Registry::global(), false, false);
                let sub = &gf.submessages()[0];
                let grid = &meta[0].grid;

                let plan = build_jump_plan(gf.as_bytes(), sub, grid).unwrap();
                assert!(
                    matches!(plan, JumpPlan::J2k(_)),
                    "expected JumpPlan::J2k for multi-tile bpv={bpv} lossy={lossy}"
                );

                for alt_scan in [false, true] {
                    let opts = DecodeOptions {
                        missing_value: f64::NAN,
                        apply_alternative_row_scan: alt_scan,
                    };
                    let mut full = vec![0.0_f64; n_pts];
                    decode_submessage(
                        gf.as_bytes(),
                        sub,
                        grid,
                        opts,
                        &mut OutputSlice::F64(&mut full),
                    )
                    .unwrap();

                    let mut jumped = vec![0.0_f64; total_req];
                    decode_grib_ranges(
                        gf.as_bytes(),
                        sub,
                        grid,
                        Some(&plan),
                        opts,
                        &ranges,
                        &mut OutputSlice::F64(&mut jumped),
                    )
                    .unwrap();
                    assert_f64_ranges_exact(&jumped, &full, &ranges);

                    let src = NonContiguousSlice(gf.as_bytes());
                    let mut src_out = vec![0.0_f64; total_req];
                    let stats = jump_decode_from_source(
                        &src,
                        sub.msg_offset as u64,
                        sub.sub_index,
                        opts,
                        None,
                        &ranges,
                        &mut OutputSlice::F64(&mut src_out),
                    )
                    .unwrap();
                    assert_f64_ranges_exact(&src_out, &full, &ranges);
                    let exp_strat = if with_nan {
                        "bitmap_j2k_tile_jump"
                    } else {
                        "j2k_tile_jump"
                    };
                    assert_eq!(stats.strategy, exp_strat);
                    let bmp_bytes = if with_nan {
                        n_pts.div_ceil(8) as u64
                    } else {
                        0
                    };
                    let msg_bytes = gf.as_bytes().len() as u64;
                    let payload_budget = bmp_bytes + (msg_bytes - bmp_bytes) * 55 / 100;
                    assert!(
                        stats.bytes_read < payload_budget,
                        "multi-tile bpv={bpv} lossy={lossy} nan={with_nan}: read {} / {} (budget {payload_budget})",
                        stats.bytes_read,
                        msg_bytes
                    );
                }
            }
        }
    }

    #[test]
    fn j2k_multi_precinct_jump_parity_and_telemetry() {
        let nx = 512usize;
        let ny = 256usize;
        let n_pts = nx * ny;
        let spec = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: nx as u32,
                nj: ny as u32,
                lat_first: 40.0,
                lat_last: -40.0,
                lon_first: 0.0,
                lon_last: 120.0,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib2EncodeSpec::default()
        };
        let ranges = [RangeSpec {
            start: 4 * nx + 8,
            len: 32,
        }];

        for (bpv, lossy, ratio, with_plt) in [
            (12u8, false, 255u8, false),
            (22, false, 255, true),
            (16, true, 10, true),
        ] {
            let vals: Vec<f64> = (0..n_pts)
                .map(|i| (((i * 19) % 4096) as f64) * 0.25)
                .collect();
            let base_msg = encode_grib2_message(
                InputValues::F64(&vals),
                &spec,
                PackingSpec::Jpeg2000 {
                    bits_per_value: bpv,
                    decimal_scale_factor: 0,
                    compression_type: if lossy { 1 } else { 0 },
                    compression_ratio: ratio,
                },
            )
            .unwrap();
            let gf0 = GribFile::from_bytes(base_msg.clone());
            let s5 = gf0.submessages()[0].sections[5]
                .unwrap()
                .slice(gf0.as_bytes());
            let ref_val = crate::bitstream::f32_be(&s5[11..15]) as f64;
            let bin_e = i32::try_from(crate::bitstream::signed2(&s5[15..17])).unwrap();
            let dec_d = crate::bitstream::signed2(&s5[17..19]);
            let bin_factor = crate::bitstream::codes_pow2(-bin_e);
            let dec_factor = crate::bitstream::codes_pow10(dec_d);
            let max_int = (1u64 << bpv) - 1;
            let q_samples: Vec<u32> = vals
                .iter()
                .map(|&v| {
                    (((v * dec_factor - ref_val) * bin_factor).round()).clamp(0.0, max_int as f64)
                        as u32
                })
                .collect();

            let raw_cs = encode_j2k_u32_with_options(
                &q_samples,
                nx,
                ny,
                bpv,
                lossy,
                ratio,
                None,
                Some((6, 6)),
            )
            .unwrap();
            let cs = if with_plt {
                inject_plt_marker(&raw_cs)
            } else {
                raw_cs
            };
            let msg = splice_j2k_sec7(&base_msg, &cs);
            let gf = GribFile::from_bytes(msg);
            let meta = gf.resolve_all_meta(Registry::global(), false, false);
            let sub = &gf.submessages()[0];
            let grid = &meta[0].grid;

            let plan = build_jump_plan(gf.as_bytes(), sub, grid).unwrap();
            assert!(
                matches!(plan, JumpPlan::J2k(_)),
                "expected JumpPlan::J2k for multi-precinct bpv={bpv}"
            );

            let opts = DecodeOptions::default();
            let mut full = vec![0.0_f64; n_pts];
            decode_submessage(
                gf.as_bytes(),
                sub,
                grid,
                opts,
                &mut OutputSlice::F64(&mut full),
            )
            .unwrap();

            let mut jumped = vec![0.0_f64; 32];
            decode_grib_ranges(
                gf.as_bytes(),
                sub,
                grid,
                Some(&plan),
                opts,
                &ranges,
                &mut OutputSlice::F64(&mut jumped),
            )
            .unwrap();
            assert_f64_ranges_exact(&jumped, &full, &ranges);

            let src = NonContiguousSlice(gf.as_bytes());
            let mut src_out = vec![0.0_f64; 32];
            let stats = jump_decode_from_source(
                &src,
                sub.msg_offset as u64,
                sub.sub_index,
                opts,
                None,
                &ranges,
                &mut OutputSlice::F64(&mut src_out),
            )
            .unwrap();
            assert_f64_ranges_exact(&src_out, &full, &ranges);
            assert_eq!(stats.strategy, "j2k_precinct_jump");
            if with_plt {
                assert!(
                    stats.bytes_read < (gf.as_bytes().len() as u64) * 65 / 100,
                    "PLT multi-precinct bpv={bpv}: read {} / {}",
                    stats.bytes_read,
                    gf.as_bytes().len()
                );
            }
        }

        // Verify multi-submessage bundle mixing 5.40 + 5.50002
        let vals = vec![12.0_f64; n_pts];
        let m_so = encode_grib2_message(
            InputValues::F64(&vals),
            &spec,
            PackingSpec::SecondOrder {
                bits_per_value: 8,
                decimal_scale_factor: 0,
                spatial_diff_order: 1,
                boustrophedonic: true,
                drt: 50002,
            },
        )
        .unwrap();
        let m_j2k = encode_grib2_message(
            InputValues::F64(&vals),
            &spec,
            PackingSpec::Jpeg2000 {
                bits_per_value: 8,
                decimal_scale_factor: 0,
                compression_type: 0,
                compression_ratio: 255,
            },
        )
        .unwrap();
        let bundled = bundle_grib2_messages(&[m_so, m_j2k]).unwrap();
        let gf = GribFile::from_bytes(bundled);
        let meta = gf.resolve_all_meta(Registry::global(), false, false);
        for sidx in 0..2 {
            let mut got = vec![0.0_f64; 32];
            decode_grib_ranges(
                gf.as_bytes(),
                &gf.submessages()[sidx],
                &meta[sidx].grid,
                None,
                DecodeOptions::default(),
                &ranges,
                &mut OutputSlice::F64(&mut got),
            )
            .unwrap();
            assert_eq!(got, vec![12.0; 32]);
        }
    }

    #[test]
    fn j2k_probe_boundary_out_of_order_parts_plt_bounds_and_all_masked() {
        let nx = 256usize;
        let ny = 128usize;
        let n_pts = nx * ny;
        let spec = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: nx as u32,
                nj: ny as u32,
                lat_first: 40.0,
                lat_last: -40.0,
                lon_first: 0.0,
                lon_last: 120.0,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib2EncodeSpec::default()
        };
        let vals: Vec<f64> = (0..n_pts)
            .map(|i| (((i * 29) ^ (i >> 2)) % 4096) as f64)
            .collect();
        let base_msg = encode_grib2_message(
            InputValues::F64(&vals),
            &spec,
            PackingSpec::Jpeg2000 {
                bits_per_value: 12,
                decimal_scale_factor: 0,
                compression_type: 0,
                compression_ratio: 255,
            },
        )
        .unwrap();
        let q_samples: Vec<u32> = vals.iter().map(|&v| v as u32).collect();

        // 1) Main header truncated at exact 128-byte marker boundary before COM + SOT must
        //    return Truncated on parse_j2k_main_header and expand probe cleanly on ByteRangeSource.
        let mt_cs =
            encode_j2k_u32_with_options(&q_samples, nx, ny, 12, false, 255, Some((64, 64)), None)
                .unwrap();
        let first_sot = parse_j2k_main_header(&mt_cs, None).unwrap().1;
        let pad_target = 128usize;
        let mut padded_cs = Vec::with_capacity(mt_cs.len() + 64);
        padded_cs.extend_from_slice(&mt_cs[..first_sot]);
        if first_sot + 4 <= pad_target {
            let com_body = pad_target - first_sot - 4;
            padded_cs.extend_from_slice(&[0xFF, 0x64]);
            padded_cs.extend_from_slice(&((com_body + 2) as u16).to_be_bytes());
            padded_cs.extend(std::iter::repeat_n(0u8, com_body));
        }
        // Second COM right at byte 128 before SOT
        padded_cs.extend_from_slice(&[0xFF, 0x64, 0x00, 0x06, 0x00, 0x01, 0x02, 0x03]);
        padded_cs.extend_from_slice(&mt_cs[first_sot..]);
        assert!(matches!(
            parse_j2k_main_header(&padded_cs[..pad_target], None),
            Err(DecodeError::Truncated { .. })
        ));
        let padded_msg = splice_j2k_sec7(&base_msg, &padded_cs);
        let gf_pad = GribFile::from_bytes(padded_msg);
        let meta_pad = gf_pad.resolve_all_meta(Registry::global(), false, false);
        let mut full_pad = vec![0.0_f64; n_pts];
        decode_submessage(
            gf_pad.as_bytes(),
            &gf_pad.submessages()[0],
            &meta_pad[0].grid,
            DecodeOptions::default(),
            &mut OutputSlice::F64(&mut full_pad),
        )
        .unwrap();
        let ranges = [RangeSpec {
            start: 68 * nx + 70,
            len: 32,
        }];
        let mut got_pad = vec![0.0_f64; 32];
        jump_decode_from_source(
            &NonContiguousSlice(gf_pad.as_bytes()),
            0,
            0,
            DecodeOptions::default(),
            None,
            &ranges,
            &mut OutputSlice::F64(&mut got_pad),
        )
        .unwrap();
        assert_f64_ranges_exact(&got_pad, &full_pad, &ranges);

        // 2) Multi-tile codestream with tile split into two OUT-OF-ORDER tile-parts (tpsot=1 before tpsot=0)
        {
            let idx_mt = build_j2k_codestream_index(&mt_cs, None).unwrap();
            let mut ooo_cs = Vec::with_capacity(mt_cs.len() + 32);
            ooo_cs.extend_from_slice(&mt_cs[..first_sot]);
            for (tidx, t) in idx_mt.tiles.iter().enumerate() {
                let p = &t.parts[0];
                let body = &mt_cs[p.data_start..p.data_end];
                if tidx == 5 && body.len() > 20 {
                    let mid = body.len() / 2;
                    // Emit tpsot=1 BEFORE tpsot=0 to exercise non-monotonic file order
                    for (tpsot, chunk) in [(1u8, &body[mid..]), (0u8, &body[..mid])] {
                        let psot = (12 + 2 + chunk.len()) as u32;
                        ooo_cs.extend_from_slice(&[0xFF, 0x90]);
                        ooo_cs.extend_from_slice(&10u16.to_be_bytes());
                        ooo_cs.extend_from_slice(&(tidx as u16).to_be_bytes());
                        ooo_cs.extend_from_slice(&psot.to_be_bytes());
                        ooo_cs.push(tpsot);
                        ooo_cs.push(2);
                        ooo_cs.extend_from_slice(&[0xFF, 0x93]);
                        ooo_cs.extend_from_slice(chunk);
                    }
                } else {
                    let psot = (12 + 2 + body.len()) as u32;
                    ooo_cs.extend_from_slice(&[0xFF, 0x90]);
                    ooo_cs.extend_from_slice(&10u16.to_be_bytes());
                    ooo_cs.extend_from_slice(&(tidx as u16).to_be_bytes());
                    ooo_cs.extend_from_slice(&psot.to_be_bytes());
                    ooo_cs.push(0);
                    ooo_cs.push(1);
                    ooo_cs.extend_from_slice(&[0xFF, 0x93]);
                    ooo_cs.extend_from_slice(body);
                }
            }
            ooo_cs.extend_from_slice(&[0xFF, 0xD9]);
            let ooo_msg = splice_j2k_sec7(&base_msg, &ooo_cs);
            let mut got_ooo = vec![0.0_f64; 32];
            jump_decode_from_source(
                &NonContiguousSlice(&ooo_msg),
                0,
                0,
                DecodeOptions::default(),
                None,
                &ranges,
                &mut OutputSlice::F64(&mut got_ooo),
            )
            .unwrap();
            assert_f64_ranges_exact(&got_ooo, &full_pad, &ranges);
        }

        // 3) Packet header retry on Truncated (>32B packet header + SOP/EPH markers at probe boundary)
        {
            // Small codeblocks (xcb=4 -> 16x16) inside 128x128 precincts produce >32B packet headers!
            let mp_cs =
                encode_j2k_u32_with_options(&q_samples, nx, ny, 12, false, 255, None, Some((7, 7)))
                    .unwrap();
            // Inject SOP (0xFF91) and EPH (0xFF92) markers into every packet + set Scod |= 0x06
            let (hdr_mp, sot_pos) = parse_j2k_main_header(&mp_cs, None).unwrap();
            let (part_mp, _, _) =
                parse_tile_part_header(&mp_cs[sot_pos..], sot_pos, mp_cs.len(), true, &hdr_mp, &[])
                    .unwrap();
            let t_rect = hdr_mp.tile_rect(0, 0);
            let subbands = build_subbands(t_rect, hdr_mp.main_cod.nl);
            let mut layout = TileTier2Layout::new(
                t_rect,
                hdr_mp.main_cod.nl,
                hdr_mp.main_cod.xcb,
                hdr_mp.main_cod.ycb,
                &hdr_mp.main_cod.prec_sizes,
                &subbands,
            )
            .unwrap();
            let order = build_tile_packet_order(
                t_rect,
                hdr_mp.main_cod.nl,
                hdr_mp.main_cod.num_layers,
                hdr_mp.main_cod.prog,
                &hdr_mp.main_cod.prec_sizes,
                usize::MAX,
            )
            .unwrap();
            let raw_pkts = &mp_cs[part_mp.data_start..part_mp.data_end];
            let mut sop_eph_pkts = Vec::with_capacity(raw_pkts.len() + 256);
            let mut ppos = 0usize;
            for (pkt_idx, (layer, res, pidx)) in order.into_iter().enumerate() {
                if ppos >= raw_pkts.len() {
                    break;
                }
                let (hl, bl, _) = layout
                    .parse_packet_header(
                        &raw_pkts[ppos..],
                        layer,
                        res,
                        pidx,
                        false,
                        false,
                        false,
                        false,
                        false,
                    )
                    .unwrap();
                // Emit SOP + header + EPH + body
                let pkt_start = sop_eph_pkts.len();
                sop_eph_pkts.extend_from_slice(&[0xFF, 0x91, 0x00, 0x04]);
                sop_eph_pkts.extend_from_slice(&(pkt_idx as u16).to_be_bytes());
                sop_eph_pkts.extend_from_slice(&raw_pkts[ppos..ppos + hl]);
                sop_eph_pkts.extend_from_slice(&[0xFF, 0x92]);
                let expected_full_hl = sop_eph_pkts.len() - pkt_start;
                sop_eph_pkts.extend_from_slice(&raw_pkts[ppos + hl..ppos + hl + bl]);
                // Verify transactional rollback on EVERY truncated prefix (SOP, tag-trees, EPH)
                // using a single TileTier2Layout instance retried repeatedly before succeeding!
                if pkt_idx == 1 {
                    let mut retry_layout = TileTier2Layout::new(
                        t_rect,
                        hdr_mp.main_cod.nl,
                        hdr_mp.main_cod.xcb,
                        hdr_mp.main_cod.ycb,
                        &hdr_mp.main_cod.prec_sizes,
                        &subbands,
                    )
                    .unwrap();
                    let full_pkt = &sop_eph_pkts[pkt_start..];
                    for cut in 1..expected_full_hl {
                        let err = retry_layout.parse_packet_header(
                            &full_pkt[..cut],
                            layer,
                            res,
                            pidx,
                            true,
                            true,
                            false,
                            false,
                            true,
                        );
                        assert!(
                            matches!(err, Err(DecodeError::Truncated { .. })),
                            "expected Truncated at cut={cut}/{expected_full_hl}"
                        );
                    }
                    let (got_hl, got_bl, _) = retry_layout
                        .parse_packet_header(
                            full_pkt, layer, res, pidx, true, true, false, false, false,
                        )
                        .unwrap();
                    assert_eq!(got_hl, expected_full_hl);
                    assert_eq!(got_bl, bl);
                }
                ppos += hl + bl;
            }
            let mut sop_cs = mp_cs[..sot_pos].to_vec();
            // Locate COD (0xFF52) in main header and set Scod |= 0x06 (SOP + EPH)
            let cod_pos = sop_cs.windows(2).position(|w| w == [0xFF, 0x52]).unwrap();
            sop_cs[cod_pos + 4] |= 0x06;
            let psot = (12 + 2 + sop_eph_pkts.len()) as u32;
            sop_cs.extend_from_slice(&[0xFF, 0x90]);
            sop_cs.extend_from_slice(&10u16.to_be_bytes());
            sop_cs.extend_from_slice(&0u16.to_be_bytes());
            sop_cs.extend_from_slice(&psot.to_be_bytes());
            sop_cs.push(0);
            sop_cs.push(1);
            sop_cs.extend_from_slice(&[0xFF, 0x93]);
            sop_cs.extend_from_slice(&sop_eph_pkts);
            sop_cs.extend_from_slice(&[0xFF, 0xD9]);

            let sop_msg = splice_j2k_sec7(&base_msg, &sop_cs);
            let gf_sop = GribFile::from_bytes(sop_msg);
            let meta_sop = gf_sop.resolve_all_meta(Registry::global(), false, false);
            let mut full_sop = vec![0.0_f64; n_pts];
            decode_submessage(
                gf_sop.as_bytes(),
                &gf_sop.submessages()[0],
                &meta_sop[0].grid,
                DecodeOptions::default(),
                &mut OutputSlice::F64(&mut full_sop),
            )
            .unwrap();
            let mut got_sop = vec![0.0_f64; 32];
            let st_sop = jump_decode_from_source(
                &NonContiguousSlice(gf_sop.as_bytes()),
                0,
                0,
                DecodeOptions::default(),
                None,
                &ranges,
                &mut OutputSlice::F64(&mut got_sop),
            )
            .unwrap();
            assert_eq!(st_sop.strategy, "j2k_precinct_jump");
            assert_f64_ranges_exact(&got_sop, &full_sop, &ranges);
        }

        // 4) Crafted PLT varint overflow and out-of-bounds PLT packet length rejected cleanly
        {
            let mp_cs =
                encode_j2k_u32_with_options(&q_samples, nx, ny, 12, false, 255, None, Some((6, 6)))
                    .unwrap();
            let (hdr_mp, sot_pos) = parse_j2k_main_header(&mp_cs, None).unwrap();
            let (part_mp, _, _) =
                parse_tile_part_header(&mp_cs[sot_pos..], sot_pos, mp_cs.len(), true, &hdr_mp, &[])
                    .unwrap();
            // 4a) Overlong 12-byte varint in PLT -> InvalidData
            let mut bad_varint = mp_cs[..sot_pos].to_vec();
            let mut plt_ov = vec![0u8]; // Zplt
            plt_ov.extend(std::iter::repeat_n(0xFFu8, 11));
            plt_ov.push(0x01);
            let body = &mp_cs[part_mp.data_start..part_mp.data_end];
            let psot = (12 + 4 + plt_ov.len() + 2 + body.len()) as u32;
            bad_varint.extend_from_slice(&[0xFF, 0x90]);
            bad_varint.extend_from_slice(&10u16.to_be_bytes());
            bad_varint.extend_from_slice(&0u16.to_be_bytes());
            bad_varint.extend_from_slice(&psot.to_be_bytes());
            bad_varint.push(0);
            bad_varint.push(1);
            bad_varint.extend_from_slice(&[0xFF, 0x58]);
            bad_varint.extend_from_slice(&((2 + plt_ov.len()) as u16).to_be_bytes());
            bad_varint.extend_from_slice(&plt_ov);
            bad_varint.extend_from_slice(&[0xFF, 0x93]);
            bad_varint.extend_from_slice(body);
            bad_varint.extend_from_slice(&[0xFF, 0xD9]);
            assert!(matches!(
                build_j2k_codestream_index(&bad_varint, None),
                Err(DecodeError::InvalidData { .. })
            ));

            // 4b) PLT entry larger than tile-part data_end -> InvalidData (no OOB read/OOM)
            let mut bad_len = mp_cs[..sot_pos].to_vec();
            // Encode 1_000_000 (0x3D 0x84 0x40 -> 0xBD 0x84 0x40)
            let plt_oob = [0u8, 0xBD, 0x84, 0x40];
            let psot2 = (12 + 4 + plt_oob.len() + 2 + body.len()) as u32;
            bad_len.extend_from_slice(&[0xFF, 0x90]);
            bad_len.extend_from_slice(&10u16.to_be_bytes());
            bad_len.extend_from_slice(&0u16.to_be_bytes());
            bad_len.extend_from_slice(&psot2.to_be_bytes());
            bad_len.push(0);
            bad_len.push(1);
            bad_len.extend_from_slice(&[0xFF, 0x58]);
            bad_len.extend_from_slice(&((2 + plt_oob.len()) as u16).to_be_bytes());
            bad_len.extend_from_slice(&plt_oob);
            bad_len.extend_from_slice(&[0xFF, 0x93]);
            bad_len.extend_from_slice(body);
            bad_len.extend_from_slice(&[0xFF, 0xD9]);
            let bad_len_msg = splice_j2k_sec7(&base_msg, &bad_len);
            let mut out_err = vec![0.0_f64; 32];
            assert!(matches!(
                jump_decode_from_source(
                    &NonContiguousSlice(&bad_len_msg),
                    0,
                    0,
                    DecodeOptions::default(),
                    None,
                    &ranges,
                    &mut OutputSlice::F64(&mut out_err),
                ),
                Err(DecodeError::InvalidData { .. })
            ));
        }

        // 5) All-masked (n_vals == 0) GRIB2 5.40 with bpv > 0 and non-empty placeholder Sec 7
        {
            let all_nan = vec![f64::NAN; n_pts];
            let mut masked_msg = encode_grib2_message(
                InputValues::F64(&all_nan),
                &spec,
                PackingSpec::Jpeg2000 {
                    bits_per_value: 12,
                    decimal_scale_factor: 0,
                    compression_type: 0,
                    compression_ratio: 255,
                },
            )
            .unwrap();
            // Force bpv=12 and non-empty 4-byte placeholder Sec 7 payload
            let gf_m0 = GribFile::from_bytes(masked_msg.clone());
            let s5_off = gf_m0.submessages()[0].sections[5].unwrap().offset;
            masked_msg[s5_off + 19] = 12;
            masked_msg = splice_j2k_sec7(&masked_msg, &[0, 0, 0, 0]);
            let mut got_nan = vec![0.0_f64; 16];
            let st_nan = jump_decode_from_source(
                &NonContiguousSlice(&masked_msg),
                0,
                0,
                DecodeOptions::default(),
                None,
                &[RangeSpec { start: 10, len: 16 }],
                &mut OutputSlice::F64(&mut got_nan),
            )
            .unwrap();
            assert_eq!(st_nan.strategy, "constant_fill");
            assert!(got_nan.iter().all(|v| v.is_nan()));
        }
    }

    #[test]
    fn lossy_precinct_sop_eph_avoids_full_fallback() {
        let nx = 256usize;
        let ny = 256usize;
        let n_pts = nx * ny;
        let values: Vec<f64> = (0..n_pts)
            .map(|i| {
                let x = (i % nx) as f64;
                let y = (i / nx) as f64;
                250.0 + 18.0 * (x * 0.03).sin() + 12.0 * (y * 0.04).cos()
            })
            .collect();
        let spec = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: nx as u32,
                nj: ny as u32,
                lat_first: 60.0,
                lat_last: 0.0,
                lon_first: 0.0,
                lon_last: 60.0,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib2EncodeSpec::default()
        };
        let base_msg = encode_grib2_message(
            InputValues::F64(&values),
            &spec,
            PackingSpec::Jpeg2000 {
                bits_per_value: 12,
                decimal_scale_factor: 0,
                compression_type: 1,
                compression_ratio: 4,
            },
        )
        .unwrap();
        let q_samples: Vec<u32> = values
            .iter()
            .map(|&v| ((v - 220.0) * 60.0).clamp(0.0, 4095.0) as u32)
            .collect();
        let mp_cs =
            encode_j2k_u32_with_options(&q_samples, nx, ny, 12, true, 4, None, Some((6, 6)))
                .unwrap();

        let (hdr_mp, sot_pos) = parse_j2k_main_header(&mp_cs, None).unwrap();
        assert_eq!(hdr_mp.main_cod.wavelet, 0);
        let (part_mp, _, _) =
            parse_tile_part_header(&mp_cs[sot_pos..], sot_pos, mp_cs.len(), true, &hdr_mp, &[])
                .unwrap();
        let t_rect = hdr_mp.tile_rect(0, 0);
        let subbands = build_subbands(t_rect, hdr_mp.main_cod.nl);
        let order = build_tile_packet_order(
            t_rect,
            hdr_mp.main_cod.nl,
            hdr_mp.main_cod.num_layers,
            hdr_mp.main_cod.prog,
            &hdr_mp.main_cod.prec_sizes,
            usize::MAX,
        )
        .unwrap();
        let raw_pkts = &mp_cs[part_mp.data_start..part_mp.data_end];

        for (flag_bit, add_sop, add_eph) in [(0x02u8, true, false), (0x04u8, false, true)] {
            let mut l_iter = TileTier2Layout::new(
                t_rect,
                hdr_mp.main_cod.nl,
                hdr_mp.main_cod.xcb,
                hdr_mp.main_cod.ycb,
                &hdr_mp.main_cod.prec_sizes,
                &subbands,
            )
            .unwrap();
            let mut marked_pkts = Vec::with_capacity(raw_pkts.len() + 256);
            let mut ppos = 0usize;
            for (pkt_idx, &(layer, res, pidx)) in order.iter().enumerate() {
                if ppos >= raw_pkts.len() {
                    break;
                }
                let (hl, bl, _) = l_iter
                    .parse_packet_header(
                        &raw_pkts[ppos..],
                        layer,
                        res,
                        pidx,
                        false,
                        false,
                        false,
                        false,
                        false,
                    )
                    .unwrap();
                if add_sop {
                    marked_pkts.extend_from_slice(&[0xFF, 0x91, 0x00, 0x04]);
                    marked_pkts.extend_from_slice(&(pkt_idx as u16).to_be_bytes());
                }
                marked_pkts.extend_from_slice(&raw_pkts[ppos..ppos + hl]);
                if add_eph {
                    marked_pkts.extend_from_slice(&[0xFF, 0x92]);
                }
                marked_pkts.extend_from_slice(&raw_pkts[ppos + hl..ppos + hl + bl]);
                ppos += hl + bl;
            }
            let mut marked_cs = mp_cs[..sot_pos].to_vec();
            let cod_pos = marked_cs
                .windows(2)
                .position(|w| w == [0xFF, 0x52])
                .unwrap();
            marked_cs[cod_pos + 4] |= flag_bit;
            let psot = (12 + 2 + marked_pkts.len()) as u32;
            marked_cs.extend_from_slice(&[0xFF, 0x90]);
            marked_cs.extend_from_slice(&10u16.to_be_bytes());
            marked_cs.extend_from_slice(&0u16.to_be_bytes());
            marked_cs.extend_from_slice(&psot.to_be_bytes());
            marked_cs.push(0);
            marked_cs.push(1);
            marked_cs.extend_from_slice(&[0xFF, 0x93]);
            marked_cs.extend_from_slice(&marked_pkts);
            marked_cs.extend_from_slice(&[0xFF, 0xD9]);

            let msg = splice_j2k_sec7(&base_msg, &marked_cs);
            let gf = GribFile::from_bytes(msg.clone());
            let meta = gf.resolve_all_meta(Registry::global(), false, false);
            let mut full = vec![0.0_f64; n_pts];
            decode_submessage(
                gf.as_bytes(),
                &gf.submessages()[0],
                &meta[0].grid,
                DecodeOptions::default(),
                &mut OutputSlice::F64(&mut full),
            )
            .unwrap();

            let ranges = [RangeSpec {
                start: 16 * nx + 16,
                len: 16,
            }];
            let mut got = vec![0.0_f64; 16];
            let stats = jump_decode_from_source(
                &NonContiguousSlice(&msg),
                0,
                0,
                DecodeOptions::default(),
                None,
                &ranges,
                &mut OutputSlice::F64(&mut got),
            )
            .unwrap();
            assert_eq!(stats.strategy, "j2k_precinct_jump");
            assert!(
                stats.bytes_read < msg.len() as u64,
                "expected partial read for flag 0x{flag_bit:02x}, got {} >= {}",
                stats.bytes_read,
                msg.len()
            );
            assert_f64_ranges_exact(&got, &full, &ranges);
        }
    }
}
