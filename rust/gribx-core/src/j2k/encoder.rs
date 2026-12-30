//! Pure-Rust ISO/IEC 15444-1 JPEG2000 codestream encoder (`1..=32`-bit unsigned).

use crate::error::EncodeError;

use super::dwt::{build_subbands, dwt_53_forward_2d, dwt_97_forward_2d, Rect, SubbandGeom};
use super::tier1::{encode_codeblock, EncodedCodeblock};
use super::tier2::{
    encode_single_layer_lrcp_packets_with_precincts, subband_cb_grid, EncPacketCodeblock,
};

/// Encode an unsigned `bpv`-bit (`1..=32`) single-component `width x height` image
/// into a raw ISO/IEC 15444-1 JPEG2000 codestream (`SOC ... EOC`).
///
/// - `lossy == false`: 5/3 reversible lossless (or `NL = 0` for `bpv >= 30` so external
///   32-bit signed decoders cannot overflow during 5/3 lifting).
/// - `lossy == true` and `target_ratio` in `1..=254`: targets
///   `((samples.len() * bpv as usize) / 8 / target_ratio as usize).max(64)` bytes via
///   DWT + EBCOT PCRD coding-pass truncation.
pub fn encode_j2k_u32(
    samples: &[u32],
    width: usize,
    height: usize,
    bpv: u8,
    lossy: bool,
    target_ratio: u8,
) -> Result<Vec<u8>, EncodeError> {
    encode_j2k_u32_with_options(samples, width, height, bpv, lossy, target_ratio, None, None)
}

/// Encode with optional explicit tile size `(xtsiz, ytsiz)` and uniform precinct exponents `(ppx, ppy)`.
#[expect(
    clippy::too_many_arguments,
    reason = "J2K encoder exposes sample slice, image dimensions, bit depth, lossy/ratio settings, tile size, and precinct exponents"
)]
pub(crate) fn encode_j2k_u32_with_options(
    samples: &[u32],
    width: usize,
    height: usize,
    bpv: u8,
    lossy: bool,
    target_ratio: u8,
    tile_dims: Option<(usize, usize)>,
    prec_exp: Option<(u8, u8)>,
) -> Result<Vec<u8>, EncodeError> {
    if width == 0 || height == 0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("J2K dimensions must be non-zero, got {width}x{height}"),
        });
    }
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| EncodeError::InvalidParameter {
            msg: format!("J2K dimensions {width}x{height} overflow usize"),
        })?;
    if samples.len() != expected {
        return Err(EncodeError::GridSizeMismatch {
            expected,
            actual: samples.len(),
        });
    }
    if !(1..=32).contains(&bpv) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("J2K bits_per_value={bpv} must be in 1..=32"),
        });
    }
    if lossy && !(1..=254).contains(&target_ratio) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("J2K lossy target_ratio={target_ratio} must be in 1..=254"),
        });
    }
    let (xt_usize, yt_usize) = tile_dims.unwrap_or((width, height));
    if xt_usize == 0 || yt_usize == 0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("J2K tile dimensions must be non-zero, got {xt_usize}x{yt_usize}"),
        });
    }
    let w32 = u32::try_from(width).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("J2K width {width} exceeds u32::MAX"),
    })?;
    let h32 = u32::try_from(height).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("J2K height {height} exceeds u32::MAX"),
    })?;
    let xt32 = u32::try_from(xt_usize).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("J2K tile width {xt_usize} exceeds u32::MAX"),
    })?;
    let yt32 = u32::try_from(yt_usize).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("J2K tile height {yt_usize} exceeds u32::MAX"),
    })?;

    let max_dim = xt_usize.max(yt_usize);
    let max_levels = if max_dim <= 1 {
        0u8
    } else {
        u8::try_from(max_dim.ilog2()).unwrap_or(u8::MAX)
    };
    let nl = if bpv >= 30 { 0 } else { max_levels.min(5) };

    let xcb = 6u8; // 2^6 = 64 (COD stores xcb - 2 = 4)
    let ycb = 6u8;
    let custom_prec = prec_exp.is_some();
    let prec_sizes: Vec<(u8, u8)> = match prec_exp {
        Some((ppx, ppy)) => {
            if ppx > 15 || ppy > 15 {
                return Err(EncodeError::InvalidParameter {
                    msg: format!("J2K precinct exponent ({ppx}, {ppy}) must be <= 15"),
                });
            }
            (0..=nl)
                .map(|r| {
                    if r == 0 {
                        (ppx, ppy)
                    } else {
                        (ppx.max(1), ppy.max(1))
                    }
                })
                .collect()
        }
        None => vec![(15u8, 15u8); nl as usize + 1],
    };

    let dc_shift = 1i64 << (bpv - 1);
    // Use 9/7 irreversible for lossy when `bpv <= 29`; 5/3 reversible for lossless and `bpv >= 30`.
    let use_97 = lossy && bpv <= 29 && nl > 0;

    let ntx = width.div_ceil(xt_usize);
    let nty = height.div_ceil(yt_usize);

    struct TileDwt {
        rect: Rect,
        subbands: Vec<SubbandGeom>,
        coeffs_i64: Vec<Vec<i64>>,
        weights_sq: Vec<f64>,
    }

    let mut tile_dwts: Vec<TileDwt> = Vec::with_capacity(ntx * nty);
    let num_subbands = 1 + 3 * (nl as usize);
    let mut global_guard_bits = 2u8;
    let mut global_epsilons = vec![0u8; num_subbands];

    for ty in 0..nty {
        let y0 = ty * yt_usize;
        let y1 = (y0 + yt_usize).min(height);
        for tx in 0..ntx {
            let x0 = tx * xt_usize;
            let x1 = (x0 + xt_usize).min(width);
            let tile = Rect { x0, x1, y0, y1 };
            let tw = x1 - x0;
            let th = y1 - y0;
            let subbands = build_subbands(tile, nl);

            let (g, eps, sb_i64, weights) = if use_97 {
                let mut shifted_f = Vec::with_capacity(tw * th);
                for y in y0..y1 {
                    let row = y * width;
                    for x in x0..x1 {
                        shifted_f.push(((samples[row + x] as i64) - dc_shift) as f64);
                    }
                }
                let sb_f = dwt_97_forward_2d(&shifted_f, tile, nl);
                let mut req_bps = Vec::with_capacity(subbands.len());
                let mut sb_i64 = Vec::with_capacity(subbands.len());
                let mut weights = Vec::with_capacity(subbands.len());
                let eps: Vec<u8> = subbands
                    .iter()
                    .map(|sb| (bpv + sb.orientation.gain()).min(31))
                    .collect();
                for (si, sb) in subbands.iter().enumerate() {
                    let r_b = bpv + sb.orientation.gain();
                    let delta_b = 2.0_f64.powi(r_b as i32 - eps[si] as i32);
                    let inv_delta = 1.0 / delta_b;
                    let mut max_q = 0u64;
                    let mut qvec = Vec::with_capacity(sb_f[si].len());
                    for &v in &sb_f[si] {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "quantized wavelet coefficients are bounded by the encoded sample dynamic range"
                        )]
                        let q = (v * inv_delta).trunc() as i64;
                        max_q = max_q.max(q.unsigned_abs());
                        qvec.push(q);
                    }
                    let req = if max_q == 0 {
                        0
                    } else {
                        u8::try_from(64 - max_q.leading_zeros()).unwrap_or(u8::MAX)
                    };
                    req_bps.push(req);
                    sb_i64.push(qvec);
                    weights.push(4.0_f64.powi(sb.decomp_level as i32) * delta_b * delta_b);
                }
                let mut g = 2u8;
                for (si, &req) in req_bps.iter().enumerate() {
                    while g < 7 && (g + eps[si] - 1) < req {
                        g += 1;
                    }
                }
                (g, eps, sb_i64, weights)
            } else {
                let mut shifted = Vec::with_capacity(tw * th);
                for y in y0..y1 {
                    let row = y * width;
                    for x in x0..x1 {
                        shifted.push((samples[row + x] as i64) - dc_shift);
                    }
                }
                let sb_i64 = dwt_53_forward_2d(&shifted, tile, nl);
                let weights: Vec<f64> = subbands
                    .iter()
                    .map(|sb| 4.0_f64.powi(sb.decomp_level as i32))
                    .collect();

                if bpv <= 24 {
                    let eps: Vec<u8> = subbands
                        .iter()
                        .map(|sb| bpv + sb.orientation.gain())
                        .collect();
                    (2u8, eps, sb_i64, weights)
                } else {
                    let mut req_bps = Vec::with_capacity(subbands.len());
                    let mut max_req = 1u8;
                    for v in &sb_i64 {
                        let max_mag = v.iter().map(|c| c.unsigned_abs()).max().unwrap_or(0);
                        let req = if max_mag == 0 {
                            0
                        } else {
                            u8::try_from(64 - max_mag.leading_zeros()).unwrap_or(u8::MAX)
                        };
                        max_req = max_req.max(req);
                        req_bps.push(req);
                    }
                    let g = max_req.saturating_sub(30).clamp(2, 7);
                    let eps: Vec<u8> = req_bps
                        .iter()
                        .map(|&req| req.saturating_add(1).saturating_sub(g).clamp(1, 31))
                        .collect();
                    (g, eps, sb_i64, weights)
                }
            };

            global_guard_bits = global_guard_bits.max(g);
            for (si, &e) in eps.iter().enumerate() {
                global_epsilons[si] = global_epsilons[si].max(e);
            }
            tile_dwts.push(TileDwt {
                rect: tile,
                subbands,
                coeffs_i64: sb_i64,
                weights_sq: weights,
            });
        }
    }

    // Build headers first so we know exact overhead for lossy rate control.
    let mut header = Vec::with_capacity(128);
    // SOC (0xFF4F)
    header.extend_from_slice(&[0xFF, 0x4F]);
    // SIZ (0xFF51)
    header.extend_from_slice(&[0xFF, 0x51]);
    header.extend_from_slice(&41u16.to_be_bytes()); // Lsiz = 38 + 3*1
    header.extend_from_slice(&0u16.to_be_bytes()); // Rsiz
    header.extend_from_slice(&w32.to_be_bytes());
    header.extend_from_slice(&h32.to_be_bytes());
    header.extend_from_slice(&0u32.to_be_bytes()); // XOsiz
    header.extend_from_slice(&0u32.to_be_bytes()); // YOsiz
    header.extend_from_slice(&xt32.to_be_bytes()); // XTsiz
    header.extend_from_slice(&yt32.to_be_bytes()); // YTsiz
    header.extend_from_slice(&0u32.to_be_bytes()); // XTOsiz
    header.extend_from_slice(&0u32.to_be_bytes()); // YTOsiz
    header.extend_from_slice(&1u16.to_be_bytes()); // Csiz = 1
    header.push(bpv - 1); // Ssiz: unsigned bpv-bit
    header.push(1); // XRsiz
    header.push(1); // YRsiz

    // COD (0xFF52)
    header.extend_from_slice(&[0xFF, 0x52]);
    let lcod = 12u16 + if custom_prec { nl as u16 + 1 } else { 0 };
    header.extend_from_slice(&lcod.to_be_bytes());
    header.push(if custom_prec { 0x01 } else { 0x00 }); // Scod
    header.push(0x00); // Progression: LRCP
    header.extend_from_slice(&1u16.to_be_bytes()); // 1 layer
    header.push(0x00); // MCT = 0
    header.push(nl); // Decomposition levels
    header.push(4); // xcb - 2 = 4 -> 64
    header.push(4); // ycb - 2 = 4 -> 64
    header.push(0x00); // cbstyle = 0x00
    header.push(if use_97 { 0 } else { 1 }); // 0 = 9/7 irrev, 1 = 5/3 rev
    if custom_prec {
        for &(ppx, ppy) in &prec_sizes {
            header.push(((ppy & 0x0F) << 4) | (ppx & 0x0F));
        }
    }

    // QCD (0xFF5C)
    header.extend_from_slice(&[0xFF, 0x5C]);
    if use_97 {
        let lqcd =
            u16::try_from(3 + 2 * num_subbands).map_err(|_| EncodeError::InvalidParameter {
                msg: "JPEG2000 QCD segment length overflows u16".to_string(),
            })?;
        header.extend_from_slice(&lqcd.to_be_bytes());
        header.push((global_guard_bits << 5) | 2); // scalar expounded
        for &e in &global_epsilons {
            let val = ((e as u16) & 0x1F) << 11;
            header.extend_from_slice(&val.to_be_bytes());
        }
    } else {
        let lqcd = u16::try_from(3 + num_subbands).map_err(|_| EncodeError::InvalidParameter {
            msg: "JPEG2000 QCD segment length overflows u16".to_string(),
        })?;
        header.extend_from_slice(&lqcd.to_be_bytes());
        header.push(global_guard_bits << 5); // reversible (style = 0)
        for &e in &global_epsilons {
            header.push((e & 0x1F) << 3);
        }
    }

    let mut codestream = Vec::with_capacity(header.len() + 256);
    codestream.extend_from_slice(&header);

    for (tidx, td) in tile_dwts.iter().enumerate() {
        let tile = td.rect;
        let subbands = &td.subbands;
        let mut cb_grid_dims: Vec<(usize, usize)> = Vec::with_capacity(subbands.len());
        let mut encoded_cbs: Vec<Vec<EncodedCodeblock>> = Vec::with_capacity(subbands.len());

        for (si, sb) in subbands.iter().enumerate() {
            let (cb_nx, cb_ny, cbw, cbh) = subband_cb_grid(sb, nl, xcb, ycb, &prec_sizes);
            cb_grid_dims.push((cb_nx, cb_ny));
            if cb_nx == 0 || cb_ny == 0 || sb.bounds.is_empty() {
                encoded_cbs.push(Vec::new());
                continue;
            }
            let m_b = global_guard_bits + global_epsilons[si] - 1;
            let sb_w = sb.bounds.width();
            let sb_cb_x0 = sb.bounds.x0 / cbw;
            let sb_cb_y0 = sb.bounds.y0 / cbh;
            let data = &td.coeffs_i64[si];

            let mut list = Vec::with_capacity(cb_nx * cb_ny);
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

                    let mut cb_buf = Vec::with_capacity(cw * ch);
                    for y in ly0..ly1 {
                        let row = y * sb_w;
                        cb_buf.extend_from_slice(&data[row + lx0..row + lx1]);
                    }
                    list.push(encode_codeblock(
                        &cb_buf,
                        cw,
                        ch,
                        sb.orientation,
                        m_b,
                        td.weights_sq[si],
                        lossy,
                    ));
                }
            }
            encoded_cbs.push(list);
        }

        // Determine passes to keep per codeblock.
        let mut keep_passes: Vec<Vec<usize>> = encoded_cbs
            .iter()
            .map(|sb| sb.iter().map(|c| c.total_passes).collect())
            .collect();

        if lossy {
            let tile_area = tile.width() * tile.height();
            let target_bytes = ((tile_area * bpv as usize) / 8 / target_ratio as usize).max(64);
            let sot_sod_eoc = 12 + 2 + if tidx == 0 { 2 } else { 0 };
            let header_share = if tidx == 0 { header.len() } else { 0 };
            let pkt_hdr_est =
                (nl as usize + 1) * 2 + 3 * keep_passes.iter().map(|s| s.len()).sum::<usize>();
            let budget = target_bytes.saturating_sub(header_share + sot_sod_eoc + pkt_hdr_est);

            // Convex hull PCRD rate-distortion optimization.
            struct HullStep {
                slope: f64,
                si: usize,
                cbi: usize,
                pass_count: usize,
                total_bytes: usize,
            }
            let mut steps: Vec<HullStep> = Vec::new();
            for (si, sb_cbs) in encoded_cbs.iter().enumerate() {
                for (cbi, cb) in sb_cbs.iter().enumerate() {
                    if cb.passes.is_empty() {
                        continue;
                    }
                    let mut hull: Vec<(usize, usize, f64, f64)> = Vec::new();
                    let mut cur_p = 0usize;
                    let mut cur_b = 0usize;
                    let mut cur_d = 0.0_f64;
                    for (pi, pinfo) in cb.passes.iter().enumerate() {
                        let p_cnt = pi + 1;
                        let b = pinfo.flushed_bytes;
                        let d = pinfo.cum_dist_red;
                        if b <= cur_b || d <= cur_d {
                            if b == cur_b && d > cur_d {
                                cur_d = d;
                                cur_p = p_cnt;
                                if let Some(last) = hull.last_mut() {
                                    last.0 = p_cnt;
                                    last.2 = d;
                                }
                            }
                            continue;
                        }
                        let mut slope = (d - cur_d) / ((b - cur_b) as f64);
                        while let Some(prev) = hull.last() {
                            if slope >= prev.3 {
                                hull.pop();
                                let (pb, pd) = hull.last().map_or((0, 0.0), |x| (x.1, x.2));
                                cur_b = pb;
                                cur_d = pd;
                                slope = (d - cur_d) / ((b - cur_b) as f64);
                            } else {
                                break;
                            }
                        }
                        hull.push((p_cnt, b, d, slope));
                        cur_p = p_cnt;
                        cur_b = b;
                        cur_d = d;
                    }
                    let _ = cur_p;
                    for (p_cnt, b, _, slope) in hull {
                        steps.push(HullStep {
                            slope,
                            si,
                            cbi,
                            pass_count: p_cnt,
                            total_bytes: b,
                        });
                    }
                }
            }

            steps.sort_by(|a, b| b.slope.total_cmp(&a.slope));
            for sb in &mut keep_passes {
                sb.fill(0);
            }
            let mut accepted_bytes: Vec<Vec<usize>> = encoded_cbs
                .iter()
                .map(|sb| vec![0usize; sb.len()])
                .collect();
            let mut closed: Vec<Vec<bool>> =
                encoded_cbs.iter().map(|sb| vec![false; sb.len()]).collect();
            let mut used = 0usize;
            for st in steps {
                if closed[st.si][st.cbi] {
                    continue;
                }
                let delta = st.total_bytes.saturating_sub(accepted_bytes[st.si][st.cbi]);
                if used + delta <= budget {
                    used += delta;
                    accepted_bytes[st.si][st.cbi] = st.total_bytes;
                    keep_passes[st.si][st.cbi] = keep_passes[st.si][st.cbi].max(st.pass_count);
                } else {
                    closed[st.si][st.cbi] = true;
                }
            }
        }

        // Materialize truncated codeblock byte payloads.
        let cb_bytes: Vec<Vec<(u8, usize, Vec<u8>)>> = encoded_cbs
            .into_iter()
            .enumerate()
            .map(|(si, sb)| {
                sb.into_iter()
                    .enumerate()
                    .map(|(cbi, cb)| {
                        let np = keep_passes[si][cbi];
                        let zbp = cb.zero_bitplanes;
                        let bytes = cb.into_bytes(np);
                        (zbp, np, bytes)
                    })
                    .collect()
            })
            .collect();

        let pkt_refs: Vec<Vec<EncPacketCodeblock<'_>>> = cb_bytes
            .iter()
            .map(|sb| {
                sb.iter()
                    .map(|(zbp, np, bytes)| EncPacketCodeblock {
                        zero_bitplanes: *zbp,
                        num_passes: *np,
                        data: bytes.as_slice(),
                    })
                    .collect()
            })
            .collect();

        let packets = encode_single_layer_lrcp_packets_with_precincts(
            tile,
            nl,
            xcb,
            ycb,
            &prec_sizes,
            subbands,
            &cb_grid_dims,
            &pkt_refs,
        )?;

        let psot =
            u32::try_from(12 + 2 + packets.len()).map_err(|_| EncodeError::InvalidParameter {
                msg: "JPEG2000 tile-part length overflows u32".to_string(),
            })?;
        let isot = u16::try_from(tidx).map_err(|_| EncodeError::InvalidParameter {
            msg: format!("JPEG2000 tile index {tidx} overflows u16"),
        })?;
        // SOT (0xFF90)
        codestream.extend_from_slice(&[0xFF, 0x90]);
        codestream.extend_from_slice(&10u16.to_be_bytes()); // Lsot
        codestream.extend_from_slice(&isot.to_be_bytes()); // Isot
        codestream.extend_from_slice(&psot.to_be_bytes());
        codestream.push(0); // TPsot
        codestream.push(1); // TNsot
                            // SOD (0xFF93)
        codestream.extend_from_slice(&[0xFF, 0x93]);
        codestream.extend_from_slice(&packets);
    }

    // EOC (0xFFD9)
    codestream.extend_from_slice(&[0xFF, 0xD9]);
    Ok(codestream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossy_pcrd_respects_budget_and_monotonic_sizes() {
        let ny = 128usize;
        let nx = 128usize;
        let mut samples = Vec::with_capacity(ny * nx);
        let mut state = 0x1234_5678_9abc_def0_u64;
        for y in 0..ny {
            for x in 0..nx {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let checker = (((x + y) & 1) as u32) * 30000;
                let noise = ((state >> 32) as u32) % 5000;
                samples.push(checker + noise);
            }
        }

        let mut prev_len = usize::MAX;
        for ratio in [10u8, 20, 30, 40, 50, 80, 120] {
            let cs = encode_j2k_u32(&samples, nx, ny, 16, true, ratio).unwrap();
            let target = ((samples.len() * 16) / 8 / ratio as usize).max(64);
            assert!(
                cs.len() <= target,
                "ratio={ratio}: codestream {} exceeded target {target}",
                cs.len()
            );
            assert!(
                cs.len() <= prev_len,
                "ratio={ratio}: codestream {} grew above previous {prev_len}",
                cs.len()
            );
            prev_len = cs.len();
        }
    }
}
