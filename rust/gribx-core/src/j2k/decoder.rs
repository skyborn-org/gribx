//! Pure-Rust ISO/IEC 15444-1 JPEG2000 codestream decoder (`1..=32`-bit).

use std::borrow::Cow;

use crate::bitstream::u16_be;
use crate::error::DecodeError;

use super::dwt::{build_subbands, dwt_53_inverse_2d, dwt_97_inverse_2d, Rect, SubbandGeom};
use super::tier1::decode_codeblock;
use super::tier2::{decode_tile_packets, subband_cb_grid, ProgressionOrder};

pub(crate) const MAX_J2K_SAMPLES: usize = 256 * 1024 * 1024;
const MAX_J2K_TILES: usize = 65_536;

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
                let eb_i32 = (i32::from(e0) - i32::from(nl) + i32::from(sb.decomp_level)).max(0);
                let eb = u8::try_from(eb_i32).unwrap_or(u8::MAX);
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
    if num_layers == 0 {
        return Err(DecodeError::InvalidData {
            msg: "invalid J2K COD num_layers=0".to_string(),
        });
    }
    let nl = body[5];
    if nl > 32 {
        return Err(DecodeError::InvalidData {
            msg: format!("J2K decomposition levels {nl} exceeds ISO maximum 32"),
        });
    }
    let xcb = (body[6] & 0x0F) + 2;
    let ycb = (body[7] & 0x0F) + 2;
    if xcb > 10 || ycb > 10 || xcb + ycb > 12 {
        return Err(DecodeError::InvalidData {
            msg: format!("invalid J2K codeblock exponents xcb={xcb}, ycb={ycb}"),
        });
    }
    let cbstyle = body[8];
    let wavelet = body[9];
    if wavelet > 1 {
        return Err(DecodeError::InvalidData {
            msg: format!("unsupported J2K wavelet transform {wavelet}"),
        });
    }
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
    if nl > 32 {
        return Err(DecodeError::InvalidData {
            msg: format!("J2K COC decomposition levels {nl} exceeds ISO maximum 32"),
        });
    }
    let xcb = (rest[2] & 0x0F) + 2;
    let ycb = (rest[3] & 0x0F) + 2;
    if xcb > 10 || ycb > 10 || xcb + ycb > 12 {
        return Err(DecodeError::InvalidData {
            msg: format!("invalid J2K COC codeblock exponents xcb={xcb}, ycb={ycb}"),
        });
    }
    let cbstyle = rest[4];
    let wavelet = rest[5];
    if wavelet > 1 {
        return Err(DecodeError::InvalidData {
            msg: format!("unsupported J2K COC wavelet transform {wavelet}"),
        });
    }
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

fn decode_subbands<T: Clone + Default, S, F>(
    subbands: &[SubbandGeom],
    pkt_cbs: &[Vec<super::tier2::DecodedCbPackets>],
    t_cod: &CodingParams,
    t_qcd: &QuantParams,
    mut make_scale: S,
    mut map_sample: F,
) -> Result<Vec<Vec<T>>, DecodeError>
where
    S: FnMut(u8, u16, &SubbandGeom) -> f64,
    F: FnMut(u64, u8, bool, f64) -> T,
{
    let mut sb_data: Vec<Vec<T>> = Vec::with_capacity(subbands.len());
    for (si, sb) in subbands.iter().enumerate() {
        if sb.bounds.is_empty() {
            sb_data.push(Vec::new());
            continue;
        }
        let (eps, mu) = t_qcd.subband_q(si, sb, t_cod.nl)?;
        let m_b = t_qcd
            .guard_bits
            .checked_add(eps)
            .and_then(|s| s.checked_sub(1))
            .ok_or_else(|| DecodeError::InvalidData {
                msg: format!(
                    "invalid J2K quantization parameters (guard_bits={}, eps={eps})",
                    t_qcd.guard_bits
                ),
            })?;
        let scale = make_scale(eps, mu, sb);
        let (cb_nx, cb_ny, cbw, cbh) =
            subband_cb_grid(sb, t_cod.nl, t_cod.xcb, t_cod.ycb, &t_cod.prec_sizes);
        let sb_w = sb.bounds.width();
        let sb_h = sb.bounds.height();
        let sb_cb_x0 = sb.bounds.x0 / cbw;
        let sb_cb_y0 = sb.bounds.y0 / cbh;
        let mut coeffs = vec![T::default(); sb_w * sb_h];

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
                        let raw_mag = dec.mags[src_row + x];
                        if raw_mag == 0 {
                            continue;
                        }
                        let bp_last = dec.last_bps[src_row + x];
                        coeffs[dst_row + lx0 + x] =
                            map_sample(raw_mag, bp_last, dec.signs[src_row + x], scale);
                    }
                }
            }
        }
        sb_data.push(coeffs);
    }
    Ok(sb_data)
}

/// Decode a raw ISO/IEC 15444-1 JPEG2000 codestream (`1..=32`-bit single component).
pub fn decode_j2k_u32(payload: &[u8]) -> Result<DecodedJ2k, DecodeError> {
    decode_j2k_u32_with_expected(payload, None)
}

/// Decode a raw ISO/IEC 15444-1 JPEG2000 codestream (`1..=32`-bit single component),
/// validating image dimensions against `expected_samples` before allocating buffers.
pub fn decode_j2k_u32_with_expected(
    payload: &[u8],
    expected_samples: Option<usize>,
) -> Result<DecodedJ2k, DecodeError> {
    decode_j2k_u32_inner(payload, expected_samples.map(|n| (n, n)))
}

/// Decode a raw ISO/IEC 15444-1 JPEG2000 codestream (`1..=32`-bit single component),
/// validating image dimensions against inclusive `min_samples..=max_samples` bounds
/// (supporting padded bitmapped codestreams).
pub fn decode_j2k_u32_with_bounds(
    payload: &[u8],
    min_samples: usize,
    max_samples: usize,
) -> Result<DecodedJ2k, DecodeError> {
    decode_j2k_u32_inner(payload, Some((min_samples, max_samples)))
}

fn decode_j2k_u32_inner(
    payload: &[u8],
    sample_bounds: Option<(usize, usize)>,
) -> Result<DecodedJ2k, DecodeError> {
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
    if is_signed {
        return Err(DecodeError::InvalidData {
            msg: "signed JPEG2000 components are not supported (expected unsigned GRIB2 samples)"
                .to_string(),
        });
    }
    if bit_depth == 0 || bit_depth > 32 {
        return Err(DecodeError::InvalidData {
            msg: format!("JPEG2000 bit depth {bit_depth} outside 1..=32"),
        });
    }
    if xsiz <= xosiz
        || ysiz <= yosiz
        || xtsiz == 0
        || ytsiz == 0
        || xtosiz > xosiz
        || ytosiz > yosiz
        || xosiz >= xtosiz.saturating_add(xtsiz)
        || yosiz >= ytosiz.saturating_add(ytsiz)
    {
        return Err(DecodeError::InvalidData {
            msg: "invalid JPEG2000 SIZ dimensions".to_string(),
        });
    }
    let width = xsiz - xosiz;
    let height = ysiz - yosiz;
    let total_samples = width
        .checked_mul(height)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "JPEG2000 image dimensions overflow".to_string(),
        })?;
    if total_samples > MAX_J2K_SAMPLES {
        return Err(DecodeError::InvalidData {
            msg: format!("JPEG2000 sample count {total_samples} exceeds cap {MAX_J2K_SAMPLES}"),
        });
    }
    if let Some((min_samples, max_samples)) = sample_bounds {
        if total_samples < min_samples || total_samples > max_samples {
            return Err(DecodeError::InvalidData {
                msg: if min_samples == max_samples {
                    format!(
                        "JPEG2000 SIZ dimensions {width}x{height}={total_samples} do not match expected {min_samples}"
                    )
                } else {
                    format!(
                        "JPEG2000 SIZ dimensions {width}x{height}={total_samples} outside valid range {min_samples}..={max_samples}"
                    )
                },
            });
        }
    }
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
    if num_tiles > MAX_J2K_TILES {
        return Err(DecodeError::InvalidData {
            msg: format!("J2K tile count {num_tiles} exceeds ISO limit {MAX_J2K_TILES}"),
        });
    }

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
            let end = sot_start
                .checked_add(psot)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "J2K Psot overflow".to_string(),
                })?;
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

    let mut out = vec![0u32; total_samples];
    let dc_shift = 1i64 << (bit_depth - 1);
    let max_sample = if bit_depth == 32 {
        i64::from(u32::MAX)
    } else {
        i64::try_from((1u64 << bit_depth) - 1).unwrap_or(i64::MAX)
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
                let sb_data = decode_subbands(
                    &subbands,
                    &pkt_cbs,
                    t_cod,
                    t_qcd,
                    |_, _, _| 1.0,
                    |raw_mag, bp_last, sign, _| {
                        let mid = if bp_last > 0 {
                            1u64 << (bp_last - 1)
                        } else {
                            0
                        };
                        let mag = i64::try_from(raw_mag + mid).unwrap_or(i64::MAX);
                        if sign {
                            -mag
                        } else {
                            mag
                        }
                    },
                )?;

                let recon = dwt_53_inverse_2d(&sb_data, tile_rect, t_cod.nl);
                let tw = tile_rect.width();
                let th = tile_rect.height();
                for y in 0..th {
                    let dst_y = t_y0 - yosiz + y;
                    let dst_x0 = t_x0 - xosiz;
                    let dst_row = dst_y * width + dst_x0;
                    let src_row = y * tw;
                    for x in 0..tw {
                        let clamped = (recon[src_row + x] + dc_shift).clamp(0, max_sample);
                        let v = u32::try_from(clamped).unwrap_or(u32::MAX);
                        out[dst_row + x] = v;
                    }
                }
            } else {
                // 9/7 irreversible in f64
                let sb_data = decode_subbands(
                    &subbands,
                    &pkt_cbs,
                    t_cod,
                    t_qcd,
                    |eps, mu, sb| {
                        let r_b = bit_depth as i32 + sb.orientation.gain() as i32;
                        2.0_f64.powi(r_b - eps as i32) * (1.0 + (mu as f64) / 2048.0)
                    },
                    |raw_mag, bp_last, sign, delta_b| {
                        let mid_offset = 0.5 * ((1u64 << bp_last) as f64);
                        let val = ((raw_mag as f64) + mid_offset) * delta_b;
                        if sign {
                            -val
                        } else {
                            val
                        }
                    },
                )?;

                let recon = dwt_97_inverse_2d(&sb_data, tile_rect, t_cod.nl);
                let tw = tile_rect.width();
                let th = tile_rect.height();
                for y in 0..th {
                    let dst_y = t_y0 - yosiz + y;
                    let dst_x0 = t_x0 - xosiz;
                    let dst_row = dst_y * width + dst_x0;
                    let src_row = y * tw;
                    for x in 0..tw {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "lossy 9-7 float reconstruction is clamped to 0..=max_sample"
                        )]
                        let rounded = recon[src_row + x].round() as i64;
                        let v = u32::try_from((rounded + dc_shift).clamp(0, max_sample))
                            .unwrap_or(u32::MAX);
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

    #[test]
    fn malformed_siz_cod_qcd_and_signed_return_invalid_data_without_panics() {
        let samples = vec![100u32, 200, 300, 400];
        let valid = crate::j2k::encode_j2k_u32(&samples, 2, 2, 25, false, 255).unwrap();

        let find_marker = |buf: &[u8], marker: [u8; 2]| -> usize {
            buf.windows(2).position(|w| w == marker).unwrap()
        };

        // 1. xtosiz > xsiz underflow
        let mut p1 = valid.clone();
        let siz = find_marker(&p1, [0xFF, 0x51]);
        p1[siz + 4 + 26..siz + 4 + 30].copy_from_slice(&16u32.to_be_bytes());
        assert!(matches!(
            decode_j2k_u32(&p1),
            Err(DecodeError::InvalidData { .. })
        ));

        // 2. huge xsiz/ysiz OOM guard
        let mut p2 = valid.clone();
        p2[siz + 4 + 2..siz + 4 + 6].copy_from_slice(&(1u32 << 30).to_be_bytes());
        p2[siz + 4 + 6..siz + 4 + 10].copy_from_slice(&(1u32 << 30).to_be_bytes());
        assert!(matches!(
            decode_j2k_u32(&p2),
            Err(DecodeError::InvalidData { .. })
        ));

        // 3. expected_samples mismatch & bounded range acceptance
        assert!(matches!(
            decode_j2k_u32_with_expected(&valid, Some(8)),
            Err(DecodeError::InvalidData { .. })
        ));
        assert!(decode_j2k_u32_with_bounds(&valid, 3, 4).is_ok());
        assert!(matches!(
            decode_j2k_u32_with_bounds(&valid, 1, 3),
            Err(DecodeError::InvalidData { .. })
        ));

        // 4. guard_bits=0, eps=0 -> m_b underflow prevented
        let mut p3 = valid.clone();
        let qcd = find_marker(&p3, [0xFF, 0x5C]);
        let lqcd = u16::from_be_bytes([p3[qcd + 2], p3[qcd + 3]]) as usize;
        p3[qcd + 4] = 0x00;
        for b in &mut p3[qcd + 5..qcd + 2 + lqcd] {
            *b = 0x00;
        }
        assert!(matches!(
            decode_j2k_u32(&p3),
            Err(DecodeError::InvalidData { .. })
        ));

        // 5. signed component rejected cleanly
        let mut p4 = valid.clone();
        p4[siz + 4 + 36] |= 0x80;
        assert!(matches!(
            decode_j2k_u32(&p4),
            Err(DecodeError::InvalidData { .. })
        ));

        // 6. nl > 32 and xcb + ycb > 12 rejected cleanly
        let cod = find_marker(&valid, [0xFF, 0x52]);
        let mut p5 = valid.clone();
        p5[cod + 4 + 5] = 65; // nl = 65 > 32
        assert!(matches!(
            decode_j2k_u32(&p5),
            Err(DecodeError::InvalidData { .. })
        ));

        let mut p6 = valid;
        p6[cod + 4 + 6] = 8; // xcb = 10
        p6[cod + 4 + 7] = 8; // ycb = 10 -> xcb + ycb = 20 > 12
        assert!(matches!(
            decode_j2k_u32(&p6),
            Err(DecodeError::InvalidData { .. })
        ));
    }

    #[test]
    fn tier1_per_sample_last_bp_tracks_mid_bitplane_truncation() {
        use super::super::dwt::SubbandOrientation;
        use super::super::tier1::{encode_codeblock, CodeblockSegment};

        // Sample 0 is significant at bp=3 (val=10=0b1010); Sample 1 becomes significant at bp=1 (val=2=0b0010).
        // Truncate after pass 6 (bitplane 1 SPP):
        // - bp=3 CUP (pass 1)
        // - bp=2 SPP (pass 2), MRP (pass 3), CUP (pass 4)
        // - bp=1 SPP (pass 5) -> sample 1 becomes sig at bp=1, while sample 0 was NOT refined at bp=1!
        let coeffs = vec![10i64, 2, 0, 0];
        let enc = encode_codeblock(&coeffs, 2, 2, SubbandOrientation::Ll, 8, 1.0, false);
        let zbp = enc.zero_bitplanes;
        let data = enc.into_bytes(5);
        let dec = decode_codeblock(
            2,
            2,
            SubbandOrientation::Ll,
            0,
            8,
            zbp,
            5,
            &[CodeblockSegment {
                is_raw: false,
                num_passes: 5,
                data,
            }],
        );
        assert_eq!(dec.last_bp, 1);
        assert_eq!(dec.mags[0], 8);
        assert_eq!(dec.last_bps[0], 2); // refined at bp=2, NOT bp=1
        assert_eq!(dec.mags[1], 2);
        assert_eq!(dec.last_bps[1], 1); // became significant at bp=1

        // 5/3 reversible midpoint reconstruction for truncated codeblocks:
        // sample 0 has last_bp=2 -> midpoint 1<<(2-1) = 2 -> 8+2 = 10 (exact!).
        // sample 1 has last_bp=1 -> midpoint 1<<(1-1) = 1 -> 2+1 = 3.
        let rev_recon: Vec<i64> = (0..4)
            .map(|i| {
                let raw_mag = dec.mags[i];
                if raw_mag == 0 {
                    return 0;
                }
                let bp_last = dec.last_bps[i];
                let mid = if bp_last > 0 {
                    1u64 << (bp_last - 1)
                } else {
                    0
                };
                let mag = (raw_mag + mid) as i64;
                if dec.signs[i] {
                    -mag
                } else {
                    mag
                }
            })
            .collect();
        assert_eq!(rev_recon, vec![10, 3, 0, 0]);

        // 9/7 irreversible midpoint reconstruction:
        // sample 0 has last_bp=2 -> 0.5 * (1<<2) = 2.0 -> 8 + 2.0 = 10.0.
        // sample 1 has last_bp=1 -> 0.5 * (1<<1) = 1.0 -> 2 + 1.0 = 3.0.
        let irrev_recon: Vec<f64> = (0..4)
            .map(|i| {
                let raw_mag = dec.mags[i];
                if raw_mag == 0 {
                    return 0.0;
                }
                let bp_last = dec.last_bps[i];
                let mid_offset = 0.5 * ((1u64 << bp_last) as f64);
                let val = (raw_mag as f64) + mid_offset;
                if dec.signs[i] {
                    -val
                } else {
                    val
                }
            })
            .collect();
        assert_eq!(irrev_recon, vec![10.0, 3.0, 0.0, 0.0]);
    }
}
