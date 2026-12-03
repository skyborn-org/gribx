//! Pure-Rust ISO/IEC 15444-1 JPEG2000 codestream decoder (`1..=32`-bit).

use std::borrow::Cow;

use crate::bitstream::u16_be;
use crate::error::DecodeError;

use super::dwt::{build_subbands, dwt_53_inverse_2d, dwt_97_inverse_2d, Rect, SubbandGeom};
use super::tier1::decode_codeblock;
use super::tier2::{decode_tile_packets, subband_cb_grid, ProgressionOrder};

/// Result of decoding a 1-component JPEG2000 codestream at full `u32` precision.
#[derive(Clone, Debug)]
pub struct DecodedJ2k {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub samples: Vec<u32>,
}

#[derive(Clone, Debug)]
struct CodingParams {
    csty: u8,
    prog: ProgressionOrder,
    num_layers: u16,
    nl: u8,
    xcb: u8,
    ycb: u8,
    cbstyle: u8,
    wavelet: u8, // 0 = 9/7 irreversible, 1 = 5/3 reversible
    prec_sizes: Vec<(u8, u8)>,
}

#[derive(Clone, Debug)]
struct QuantParams {
    style: u8, // 0 = reversible, 1 = scalar derived, 2 = scalar expounded
    guard_bits: u8,
    entries: Vec<(u8, u16)>, // (epsilon, mu)
}

impl QuantParams {
    fn subband_q(&self, sb_idx: usize, sb: &SubbandGeom, nl: u8) -> Result<(u8, u16), DecodeError> {
        match self.style {
            0 | 2 => self
                .entries
                .get(sb_idx)
                .copied()
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: format!("QCD/QCC missing entry for subband {sb_idx}"),
                }),
            1 => {
                let (e0, m0) =
                    self.entries
                        .first()
                        .copied()
                        .ok_or_else(|| DecodeError::InvalidData {
                            msg: "QCD scalar-derived missing base entry".to_string(),
                        })?;
                let eb = (e0 as i32 - nl as i32 + sb.decomp_level as i32).max(0) as u8;
                Ok((eb, m0))
            }
            other => Err(DecodeError::InvalidData {
                msg: format!("unsupported JPEG2000 quantization style {other}"),
            }),
        }
    }
}

fn parse_cod_body(body: &[u8]) -> Result<CodingParams, DecodeError> {
    if body.len() < 10 {
        return Err(DecodeError::Truncated {
            offset: 0,
            msg: "truncated J2K COD marker",
        });
    }
    let csty = body[0];
    let prog = ProgressionOrder::from_byte(body[1])?;
    let num_layers = u16_be(&body[2..4]);
    let nl = body[5];
    let xcb = (body[6] & 0x0F) + 2;
    let ycb = (body[7] & 0x0F) + 2;
    let cbstyle = body[8];
    let wavelet = body[9];
    let prec_sizes = parse_prec_sizes(&body[10..], csty, nl)?;
    Ok(CodingParams {
        csty,
        prog,
        num_layers,
        nl,
        xcb,
        ycb,
        cbstyle,
        wavelet,
        prec_sizes,
    })
}

fn parse_coc_override(
    body: &[u8],
    csiz: u16,
    base: &CodingParams,
) -> Result<Option<CodingParams>, DecodeError> {
    let comp_bytes = if csiz < 257 { 1 } else { 2 };
    if body.len() < comp_bytes + 6 {
        return Err(DecodeError::Truncated {
            offset: 0,
            msg: "truncated J2K COC marker",
        });
    }
    let comp = if comp_bytes == 1 {
        body[0] as u16
    } else {
        u16_be(&body[0..2])
    };
    if comp != 0 {
        return Ok(None);
    }
    let rest = &body[comp_bytes..];
    let scoc = rest[0];
    let nl = rest[1];
    let xcb = (rest[2] & 0x0F) + 2;
    let ycb = (rest[3] & 0x0F) + 2;
    let cbstyle = rest[4];
    let wavelet = rest[5];
    let csty = (base.csty & !0x01) | (scoc & 0x01);
    let prec_sizes = parse_prec_sizes(&rest[6..], csty, nl)?;
    Ok(Some(CodingParams {
        csty,
        prog: base.prog,
        num_layers: base.num_layers,
        nl,
        xcb,
        ycb,
        cbstyle,
        wavelet,
        prec_sizes,
    }))
}

fn parse_prec_sizes(rest: &[u8], csty: u8, nl: u8) -> Result<Vec<(u8, u8)>, DecodeError> {
    let count = nl as usize + 1;
    if (csty & 0x01) == 0 {
        return Ok(vec![(15, 15); count]);
    }
    if rest.len() < count {
        return Err(DecodeError::Truncated {
            offset: 0,
            msg: "truncated J2K precinct sizes in COD/COC",
        });
    }
    Ok(rest[..count]
        .iter()
        .map(|&b| (b & 0x0F, (b >> 4) & 0x0F))
        .collect())
}

fn parse_qcd_body(body: &[u8]) -> Result<QuantParams, DecodeError> {
    if body.is_empty() {
        return Err(DecodeError::Truncated {
            offset: 0,
            msg: "empty J2K QCD marker",
        });
    }
    let sqcd = body[0];
    let style = sqcd & 0x1F;
    let guard_bits = (sqcd >> 5) & 0x07;
    let rest = &body[1..];
    let entries = match style {
        0 => rest.iter().map(|&b| ((b >> 3) & 0x1F, 0u16)).collect(),
        1 | 2 => rest
            .chunks_exact(2)
            .map(|c| {
                let v = u16_be(c);
                (((v >> 11) as u8) & 0x1F, v & 0x07FF)
            })
            .collect(),
        other => {
            return Err(DecodeError::InvalidData {
                msg: format!("unsupported J2K quantization style {other}"),
            });
        }
    };
    Ok(QuantParams {
        style,
        guard_bits,
        entries,
    })
}

fn parse_qcc_override(body: &[u8], csiz: u16) -> Result<Option<QuantParams>, DecodeError> {
    let comp_bytes = if csiz < 257 { 1 } else { 2 };
    if body.len() <= comp_bytes {
        return Err(DecodeError::Truncated {
            offset: 0,
            msg: "truncated J2K QCC marker",
        });
    }
    let comp = if comp_bytes == 1 {
        body[0] as u16
    } else {
        u16_be(&body[0..2])
    };
    if comp != 0 {
        return Ok(None);
    }
    Ok(Some(parse_qcd_body(&body[comp_bytes..])?))
}

#[inline]
fn read_marker_segment(data: &[u8], pos: &mut usize) -> Result<(u16, usize, usize), DecodeError> {
    if *pos + 2 > data.len() {
        return Err(DecodeError::Truncated {
            offset: *pos,
            msg: "truncated J2K marker",
        });
    }
    let marker = u16_be(&data[*pos..*pos + 2]);
    *pos += 2;
    if marker == 0xFF4F
        || marker == 0xFF93
        || marker == 0xFFD9
        || (0xFF30..=0xFF3F).contains(&marker)
    {
        return Ok((marker, *pos, *pos));
    }
    if *pos + 2 > data.len() {
        return Err(DecodeError::Truncated {
            offset: *pos,
            msg: "truncated J2K marker length",
        });
    }
    let len = u16_be(&data[*pos..*pos + 2]) as usize;
    if len < 2 || *pos + len > data.len() {
        return Err(DecodeError::Truncated {
            offset: *pos,
            msg: "invalid or truncated J2K marker segment",
        });
    }
    let body_start = *pos + 2;
    let body_end = *pos + len;
    *pos = body_end;
    Ok((marker, body_start, body_end))
}

/// Decode a raw ISO/IEC 15444-1 JPEG2000 codestream (`1..=32`-bit single component).
pub fn decode_j2k_u32(payload: &[u8]) -> Result<DecodedJ2k, DecodeError> {
    if payload.len() < 4 || payload[0] != 0xFF || payload[1] != 0x4F {
        return Err(DecodeError::InvalidData {
            msg: "missing JPEG2000 SOC marker".to_string(),
        });
    }
    let mut pos = 2usize;

    let mut xsiz = 0usize;
    let mut ysiz = 0usize;
    let mut xosiz = 0usize;
    let mut yosiz = 0usize;
    let mut xtsiz = 0usize;
    let mut ytsiz = 0usize;
    let mut xtosiz = 0usize;
    let mut ytosiz = 0usize;
    let mut csiz = 0u16;
    let mut bit_depth = 0u8;
    let mut is_signed = false;
    let mut got_siz = false;
    let mut main_cod: Option<CodingParams> = None;
    let mut main_qcd: Option<QuantParams> = None;

    // Parse main header up to first SOT (0xFF90) or EOC (0xFFD9).
    while pos < payload.len() {
        if pos + 2 > payload.len() {
            return Err(DecodeError::Truncated {
                offset: pos,
                msg: "truncated J2K main header",
            });
        }
        let peek = u16_be(&payload[pos..pos + 2]);
        if peek == 0xFF90 || peek == 0xFFD9 {
            break;
        }
        let (marker, bs, be) = read_marker_segment(payload, &mut pos)?;
        let body = &payload[bs..be];
        match marker {
            0xFF51 => {
                // SIZ
                if body.len() < 39 {
                    return Err(DecodeError::Truncated {
                        offset: bs,
                        msg: "truncated J2K SIZ marker",
                    });
                }
                xsiz = u32::from_be_bytes([body[2], body[3], body[4], body[5]]) as usize;
                ysiz = u32::from_be_bytes([body[6], body[7], body[8], body[9]]) as usize;
                xosiz = u32::from_be_bytes([body[10], body[11], body[12], body[13]]) as usize;
                yosiz = u32::from_be_bytes([body[14], body[15], body[16], body[17]]) as usize;
                xtsiz = u32::from_be_bytes([body[18], body[19], body[20], body[21]]) as usize;
                ytsiz = u32::from_be_bytes([body[22], body[23], body[24], body[25]]) as usize;
                xtosiz = u32::from_be_bytes([body[26], body[27], body[28], body[29]]) as usize;
                ytosiz = u32::from_be_bytes([body[30], body[31], body[32], body[33]]) as usize;
                csiz = u16_be(&body[34..36]);
                if csiz != 1 {
                    return Err(DecodeError::InvalidData {
                        msg: format!("GRIB2 JPEG2000 expected 1 component, got {csiz}"),
                    });
                }
                let ssiz = body[36];
                is_signed = (ssiz & 0x80) != 0;
                bit_depth = (ssiz & 0x7F) + 1;
                if body[37] != 1 || body[38] != 1 {
                    return Err(DecodeError::InvalidData {
                        msg: format!(
                            "unsupported J2K component subsampling XRsiz={} YRsiz={}",
                            body[37], body[38]
                        ),
                    });
                }
                got_siz = true;
            }
            0xFF52 => main_cod = Some(parse_cod_body(body)?),
            0xFF53 => {
                if let Some(base) = &main_cod {
                    if let Some(ov) = parse_coc_override(body, csiz.max(1), base)? {
                        main_cod = Some(ov);
                    }
                }
            }
            0xFF5C => main_qcd = Some(parse_qcd_body(body)?),
            0xFF5D => {
                if let Some(ov) = parse_qcc_override(body, csiz.max(1))? {
                    main_qcd = Some(ov);
                }
            }
            _ => {}
        }
    }

    if !got_siz {
        return Err(DecodeError::InvalidData {
            msg: "JPEG2000 codestream missing SIZ marker".to_string(),
        });
    }
    if bit_depth == 0 || bit_depth > 32 {
        return Err(DecodeError::InvalidData {
            msg: format!("JPEG2000 bit depth {bit_depth} outside 1..=32"),
        });
    }
    if xsiz <= xosiz || ysiz <= yosiz || xtsiz == 0 || ytsiz == 0 {
        return Err(DecodeError::InvalidData {
            msg: "invalid JPEG2000 SIZ dimensions".to_string(),
        });
    }
    let width = xsiz - xosiz;
    let height = ysiz - yosiz;
    let cod = main_cod.ok_or_else(|| DecodeError::InvalidData {
        msg: "JPEG2000 codestream missing COD marker".to_string(),
    })?;
    let qcd = main_qcd.ok_or_else(|| DecodeError::InvalidData {
        msg: "JPEG2000 codestream missing QCD marker".to_string(),
    })?;

    let num_tiles_x = (xsiz - xtosiz).div_ceil(xtsiz);
    let num_tiles_y = (ysiz - ytosiz).div_ceil(ytsiz);
    let num_tiles =
        num_tiles_x
            .checked_mul(num_tiles_y)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "J2K tile count overflow".to_string(),
            })?;

    struct TileAccum<'a> {
        cod: Option<CodingParams>,
        qcd: Option<QuantParams>,
        parts: Vec<(u8, &'a [u8])>,
    }
    let mut tiles: Vec<TileAccum<'_>> = (0..num_tiles)
        .map(|_| TileAccum {
            cod: None,
            qcd: None,
            parts: Vec::new(),
        })
        .collect();

    // Parse all SOT .. SOD .. tile-part bodies up to EOC.
    while pos + 2 <= payload.len() {
        let sot_start = pos;
        let marker = u16_be(&payload[pos..pos + 2]);
        if marker == 0xFFD9 {
            break;
        }
        if marker != 0xFF90 {
            return Err(DecodeError::InvalidData {
                msg: format!("expected J2K SOT (0xFF90) or EOC (0xFFD9), got 0x{marker:04X}"),
            });
        }
        let (_, bs, be) = read_marker_segment(payload, &mut pos)?;
        let sot = &payload[bs..be];
        if sot.len() < 8 {
            return Err(DecodeError::Truncated {
                offset: bs,
                msg: "truncated J2K SOT marker",
            });
        }
        let isot = u16_be(&sot[0..2]) as usize;
        let psot = u32::from_be_bytes([sot[2], sot[3], sot[4], sot[5]]) as usize;
        let tpsot = sot[6];
        if isot >= num_tiles {
            return Err(DecodeError::InvalidData {
                msg: format!("J2K tile index {isot} >= num_tiles {num_tiles}"),
            });
        }

        // Parse tile-part header markers up to SOD (0xFF93).
        let mut sod_reached = false;
        while pos + 2 <= payload.len() {
            let (tm, tbs, tbe) = read_marker_segment(payload, &mut pos)?;
            if tm == 0xFF93 {
                sod_reached = true;
                break;
            }
            let tbody = &payload[tbs..tbe];
            match tm {
                0xFF52 => tiles[isot].cod = Some(parse_cod_body(tbody)?),
                0xFF53 => {
                    let base = tiles[isot].cod.as_ref().unwrap_or(&cod);
                    if let Some(ov) = parse_coc_override(tbody, csiz, base)? {
                        tiles[isot].cod = Some(ov);
                    }
                }
                0xFF5C => tiles[isot].qcd = Some(parse_qcd_body(tbody)?),
                0xFF5D => {
                    if let Some(ov) = parse_qcc_override(tbody, csiz)? {
                        tiles[isot].qcd = Some(ov);
                    }
                }
                _ => {}
            }
        }
        if !sod_reached {
            return Err(DecodeError::Truncated {
                offset: pos,
                msg: "J2K tile-part missing SOD marker",
            });
        }

        let data_start = pos;
        let data_end = if psot == 0 {
            if payload.ends_with(&[0xFF, 0xD9]) && payload.len() >= data_start + 2 {
                payload.len() - 2
            } else {
                payload.len()
            }
        } else {
            let end = sot_start + psot;
            if end < data_start {
                return Err(DecodeError::InvalidData {
                    msg: "J2K Psot smaller than tile-part header".to_string(),
                });
            }
            end.min(payload.len())
        };
        tiles[isot]
            .parts
            .push((tpsot, &payload[data_start..data_end]));
        pos = data_end;
    }

    let mut out = vec![0u32; width * height];
    let dc_shift = if is_signed {
        0i64
    } else {
        1i64 << (bit_depth - 1)
    };
    let max_sample = if bit_depth == 32 {
        u32::MAX as i64
    } else {
        ((1u64 << bit_depth) - 1) as i64
    };

    for ty in 0..num_tiles_y {
        for tx in 0..num_tiles_x {
            let tidx = ty * num_tiles_x + tx;
            let t_x0 = (xtosiz + tx * xtsiz).max(xosiz);
            let t_x1 = (xtosiz + (tx + 1) * xtsiz).min(xsiz);
            let t_y0 = (ytosiz + ty * ytsiz).max(yosiz);
            let t_y1 = (ytosiz + (ty + 1) * ytsiz).min(ysiz);
            if t_x1 <= t_x0 || t_y1 <= t_y0 {
                continue;
            }
            let tile_rect = Rect {
                x0: t_x0,
                x1: t_x1,
                y0: t_y0,
                y1: t_y1,
            };

            let parts = std::mem::take(&mut tiles[tidx].parts);
            let t_cod = tiles[tidx].cod.as_ref().unwrap_or(&cod);
            let t_qcd = tiles[tidx].qcd.as_ref().unwrap_or(&qcd);
            if parts.is_empty() {
                continue;
            }
            let stream: Cow<'_, [u8]> = if parts.len() == 1 {
                Cow::Borrowed(parts[0].1)
            } else {
                let mut parts_sorted = parts;
                parts_sorted.sort_by_key(|p| p.0);
                let mut combined = Vec::new();
                for &(_, s) in parts_sorted.iter() {
                    combined.extend_from_slice(s);
                }
                Cow::Owned(combined)
            };

            let subbands = build_subbands(tile_rect, t_cod.nl);
            let pkt_cbs = decode_tile_packets(
                &stream,
                tile_rect,
                t_cod.nl,
                t_cod.num_layers,
                t_cod.prog,
                t_cod.csty,
                t_cod.cbstyle,
                t_cod.xcb,
                t_cod.ycb,
                &t_cod.prec_sizes,
                &subbands,
            )?;

            if t_cod.wavelet == 1 {
                // 5/3 reversible in i64
                let mut sb_data: Vec<Vec<i64>> = Vec::with_capacity(subbands.len());
                for (si, sb) in subbands.iter().enumerate() {
                    if sb.bounds.is_empty() {
                        sb_data.push(Vec::new());
                        continue;
                    }
                    let (eps, _) = t_qcd.subband_q(si, sb, t_cod.nl)?;
                    let m_b = t_qcd.guard_bits + eps - 1;
                    let (cb_nx, cb_ny, cbw, cbh) =
                        subband_cb_grid(sb, t_cod.nl, t_cod.xcb, t_cod.ycb, &t_cod.prec_sizes);
                    let sb_w = sb.bounds.width();
                    let sb_h = sb.bounds.height();
                    let sb_cb_x0 = sb.bounds.x0 / cbw;
                    let sb_cb_y0 = sb.bounds.y0 / cbh;
                    let mut coeffs = vec![0i64; sb_w * sb_h];

                    for cy in 0..cb_ny {
                        let gy0 = (sb_cb_y0 + cy) * cbh;
                        let ly0 = gy0.max(sb.bounds.y0) - sb.bounds.y0;
                        let ly1 = (gy0 + cbh).min(sb.bounds.y1) - sb.bounds.y0;
                        let ch = ly1 - ly0;
                        for cx in 0..cb_nx {
                            let gx0 = (sb_cb_x0 + cx) * cbw;
                            let lx0 = gx0.max(sb.bounds.x0) - sb.bounds.x0;
                            let lx1 = (gx0 + cbw).min(sb.bounds.x1) - sb.bounds.x0;
                            let cw = lx1 - lx0;
                            let cb_pkt = &pkt_cbs[si][cy * cb_nx + cx];
                            if cb_pkt.total_passes == 0 {
                                continue;
                            }
                            let dec = decode_codeblock(
                                cw,
                                ch,
                                sb.orientation,
                                t_cod.cbstyle,
                                m_b,
                                cb_pkt.zero_bitplanes,
                                cb_pkt.total_passes,
                                &cb_pkt.segments,
                            );
                            for y in 0..ch {
                                let dst_row = (ly0 + y) * sb_w;
                                let src_row = y * cw;
                                for x in 0..cw {
                                    let mag = dec.mags[src_row + x] as i64;
                                    coeffs[dst_row + lx0 + x] =
                                        if dec.signs[src_row + x] { -mag } else { mag };
                                }
                            }
                        }
                    }
                    sb_data.push(coeffs);
                }

                let recon = dwt_53_inverse_2d(&sb_data, tile_rect, t_cod.nl);
                let tw = tile_rect.width();
                let th = tile_rect.height();
                for y in 0..th {
                    let dst_y = t_y0 - yosiz + y;
                    let dst_x0 = t_x0 - xosiz;
                    let dst_row = dst_y * width + dst_x0;
                    let src_row = y * tw;
                    for x in 0..tw {
                        let v = (recon[src_row + x] + dc_shift).clamp(0, max_sample) as u32;
                        out[dst_row + x] = v;
                    }
                }
            } else {
                // 9/7 irreversible in f64
                let mut sb_data: Vec<Vec<f64>> = Vec::with_capacity(subbands.len());
                for (si, sb) in subbands.iter().enumerate() {
                    if sb.bounds.is_empty() {
                        sb_data.push(Vec::new());
                        continue;
                    }
                    let (eps, mu) = t_qcd.subband_q(si, sb, t_cod.nl)?;
                    let m_b = t_qcd.guard_bits + eps - 1;
                    let r_b = bit_depth as i32 + sb.orientation.gain() as i32;
                    let delta_b = 2.0_f64.powi(r_b - eps as i32) * (1.0 + (mu as f64) / 2048.0);
                    let (cb_nx, cb_ny, cbw, cbh) =
                        subband_cb_grid(sb, t_cod.nl, t_cod.xcb, t_cod.ycb, &t_cod.prec_sizes);
                    let sb_w = sb.bounds.width();
                    let sb_h = sb.bounds.height();
                    let sb_cb_x0 = sb.bounds.x0 / cbw;
                    let sb_cb_y0 = sb.bounds.y0 / cbh;
                    let mut coeffs = vec![0.0_f64; sb_w * sb_h];

                    for cy in 0..cb_ny {
                        let gy0 = (sb_cb_y0 + cy) * cbh;
                        let ly0 = gy0.max(sb.bounds.y0) - sb.bounds.y0;
                        let ly1 = (gy0 + cbh).min(sb.bounds.y1) - sb.bounds.y0;
                        let ch = ly1 - ly0;
                        for cx in 0..cb_nx {
                            let gx0 = (sb_cb_x0 + cx) * cbw;
                            let lx0 = gx0.max(sb.bounds.x0) - sb.bounds.x0;
                            let lx1 = (gx0 + cbw).min(sb.bounds.x1) - sb.bounds.x0;
                            let cw = lx1 - lx0;
                            let cb_pkt = &pkt_cbs[si][cy * cb_nx + cx];
                            if cb_pkt.total_passes == 0 {
                                continue;
                            }
                            let dec = decode_codeblock(
                                cw,
                                ch,
                                sb.orientation,
                                t_cod.cbstyle,
                                m_b,
                                cb_pkt.zero_bitplanes,
                                cb_pkt.total_passes,
                                &cb_pkt.segments,
                            );
                            let mid_offset = 0.5 * ((1u64 << dec.last_bp) as f64);
                            for y in 0..ch {
                                let dst_row = (ly0 + y) * sb_w;
                                let src_row = y * cw;
                                for x in 0..cw {
                                    let mag = dec.mags[src_row + x];
                                    if mag == 0 {
                                        continue;
                                    }
                                    let mag_f = (mag as f64) + mid_offset;
                                    let val = mag_f * delta_b;
                                    coeffs[dst_row + lx0 + x] =
                                        if dec.signs[src_row + x] { -val } else { val };
                                }
                            }
                        }
                    }
                    sb_data.push(coeffs);
                }

                let recon = dwt_97_inverse_2d(&sb_data, tile_rect, t_cod.nl);
                let tw = tile_rect.width();
                let th = tile_rect.height();
                for y in 0..th {
                    let dst_y = t_y0 - yosiz + y;
                    let dst_x0 = t_x0 - xosiz;
                    let dst_row = dst_y * width + dst_x0;
                    let src_row = y * tw;
                    for x in 0..tw {
                        let v = (recon[src_row + x].round() as i64 + dc_shift).clamp(0, max_sample)
                            as u32;
                        out[dst_row + x] = v;
                    }
                }
            }
        }
    }

    Ok(DecodedJ2k {
        width,
        height,
        bit_depth,
        samples: out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_hex(hex: &str) -> Vec<u8> {
        hex.as_bytes()
            .chunks_exact(2)
            .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
            .collect()
    }

    #[test]
    fn decode_eccodes_openjpeg_1d_strip_and_lossy_32x32() {
        // 53x1 12-bit 1D strip generated by OpenJPEG 2.5.2 (eccodes 2.50.0)
        let strip_hex = "ff4fff5100290000000000350000000100000000000000000000003500000001000000000000000000010b0101ff52000c00000001000004040001ff5c00044060ff640025000143726561746564206279204f70656e4a5045472076657273696f6e20322e352e32ff90000a00000000005c0001ff93dfe12c07e805e6c383b62f00a2e46c0f9bb76b8f4ae0de5141830b8cae1507b4788c365f8ea49002851d00eb8a92c278095065adfd1e2b9de8e3098d2cef9e7d0254b390ad8a81f320000000003fffd9";
        let dec_strip = decode_j2k_u32(&decode_hex(strip_hex)).unwrap();
        assert_eq!(dec_strip.width, 53);
        assert_eq!(dec_strip.height, 1);
        assert_eq!(dec_strip.bit_depth, 12);
        let expected_strip: Vec<u32> = (0..53).map(|i| ((i * 97) % 4096) as u32).collect();
        assert_eq!(dec_strip.samples, expected_strip);

        // 32x32 16-bit lossy (ratio=6) generated by OpenJPEG 2.5.2 (eccodes 2.50.0)
        let lossy_hex = "ff4fff5100290000000000200000002000000000000000000000002000000020000000000000000000010f0101ff52000c00000001000504040001ff5c00134080888890888890888890888890888890ff640025000143726561746564206279204f70656e4a5045472076657273696f6e20322e352e32ff90000a0000000003110001ff93c7fe0c0607747fc3ff0301c7fe1809000021087aef06c9ff7f07c3ff030443ff030440000840023f2c7f112a25e60b39907804b823e70fc3ff030ec1ff4006a000048022109b009070c6a1a37b1c281cbc37ab4bc667b8d98d16b0aaead9ed800375ff5cfe26b65ae818197a9ad476aa5f666655331bcd49247f0b4107a2c0ff05380fe51a0000ea4036a193ef424094b16575222d48546b3f59d0085ba9d33fb35d4e8f1cb043ba0bab5135ead4f6807034e5f785ae7214fd38c0d3a3b6c29c2aeb0150c2bf3f8c5e733e4ff2c15eb2cd78e0b65a2c9efeed4cb79f3da62d5f026e4e04edfbb84827c014d8f8e2d9ff6745167afa30c956ddd1b25f681eaa28fa5bc66570d9014e56fce82a5273ba8272aaa14db307a954aa2c4497cd3d2d8bac4719cdfadf9c4a7f5e435c9501a8430189b91fc03f6b6600fcec28000175005fa7c068f9aca96b3339daefd9754b24578b8bba9cb410b84dde3ea64ddb098b28f5ac6700000000063451cbdd03493942030efab074459c26f0e9b76466408a1e1c1b9e638ab3c6d7c19b2f6849aa118e3acca553670d2c1ae01802e3164fe29cc817a62fc272db8cbd097e139aa41c125f93d31844f66af939a06aebb42b6e6fecc7d49dda15b71e52fcd4b233ae032bc7744edda15b7850f00aada9d553ad3024a834db84fce72381c3675552abc2309cea9d3cdd851cb84f348af5222edb3d4f5a3c4299a149672b84e5db46a7ecdf405dcb5b1d74260e9dac29e9508377706ef24070546a63414aa02880900014404800397692d0c7f7b251636811251249249243dceca2c8669d3cd82dcd18218f64c03cb744fb36b9b612492492373191a32d54479bff699cadea36db687b5400000000000397d1527a31690dd3b80f51b6db6eadb4ea21138fca96d36db6db6d0f6a800000000001440fb923000000df27f1d442271f952da6db6db6d01b718d57b3defe1e7c6bbd348f5f33c2433b6317b2ba67e4f30721e45b23b4f7a9e24a6db6775d94361041c11f17eff4ca8d4ffca62e2b54a382e6a34182c6986140d43b988437f3a443b86cc047f5d93e7777917fffd9";
        let dec_lossy = decode_j2k_u32(&decode_hex(lossy_hex)).unwrap();
        assert_eq!(dec_lossy.width, 32);
        assert_eq!(dec_lossy.height, 32);
        assert_eq!(dec_lossy.bit_depth, 16);
        assert_eq!(
            &dec_lossy.samples[..10],
            &[29976, 32450, 34770, 36792, 38391, 39466, 39951, 39816, 39069, 37757]
        );
    }
}
