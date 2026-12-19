//! ISO/IEC 15444-1 Annex D EBCOT Tier-1 bit-plane encoder and decoder.
//!
//! Stores sample magnitudes in `u64` + `bool` sign so `25..=32`-bit images
//! (and higher dynamic range DWT subbands) never overflow.

use super::dwt::SubbandOrientation;
use super::mq::{MqContexts, MqDecoder, MqEncoder, MqSnapshot, RawBypassReader};

const SIG: u8 = 1 << 0;
const SIGN: u8 = 1 << 1;
const REFINE: u8 = 1 << 2;
const CODED_THIS_BP: u8 = 1 << 3;

// Neighbor bit positions inside the 8-bit significance mask:
// 0:W, 1:E, 2:N, 3:S, 4:NW, 5:NE, 6:SW, 7:SE.
// Under VSC (cbstyle & 0x08) on the bottom row of a 4-row stripe, S(3), SW(6), SE(7) are masked out.
const VSC_BOTTOM_MASK: u8 = 0b0011_0111;

const fn build_zc_lut(kind: u8) -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut m = 0usize;
    while m < 256 {
        let h = (m & 1) + ((m >> 1) & 1);
        let v = ((m >> 2) & 1) + ((m >> 3) & 1);
        let d = ((m >> 4) & 1) + ((m >> 5) & 1) + ((m >> 6) & 1) + ((m >> 7) & 1);
        let ctx = if kind == 0 {
            // LL / LH (ISO Table D.1)
            if h == 2 {
                8
            } else if h == 1 && v >= 1 {
                7
            } else if h == 1 && d >= 1 {
                6
            } else if h == 1 {
                5
            } else if v == 2 {
                4
            } else if v == 1 {
                3
            } else if d >= 2 {
                2
            } else if d == 1 {
                1
            } else {
                0
            }
        } else if kind == 1 {
            // HL (ISO Table D.1 with H/V swapped)
            if v == 2 {
                8
            } else if v == 1 && h >= 1 {
                7
            } else if v == 1 && d >= 1 {
                6
            } else if v == 1 {
                5
            } else if h == 2 {
                4
            } else if h == 1 {
                3
            } else if d >= 2 {
                2
            } else if d == 1 {
                1
            } else {
                0
            }
        } else {
            // HH (ISO Table D.2)
            let hv = h + v;
            if d >= 3 {
                8
            } else if d == 2 && hv >= 1 {
                7
            } else if d == 2 {
                6
            } else if d == 1 && hv >= 2 {
                5
            } else if d == 1 && hv == 1 {
                4
            } else if d == 1 {
                3
            } else if hv >= 2 {
                2
            } else if hv == 1 {
                1
            } else {
                0
            }
        };
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "MQ significance context labels are strictly in 0..=8"
        )]
        {
            lut[m] = ctx as u8;
        }
        m += 1;
    }
    lut
}

static ZC_LUT_LL_LH: [u8; 256] = build_zc_lut(0);
static ZC_LUT_HL: [u8; 256] = build_zc_lut(1);
static ZC_LUT_HH: [u8; 256] = build_zc_lut(2);

#[inline(always)]
fn zc_lut(orient: SubbandOrientation) -> &'static [u8; 256] {
    match orient {
        SubbandOrientation::Ll | SubbandOrientation::Lh => &ZC_LUT_LL_LH,
        SubbandOrientation::Hl => &ZC_LUT_HL,
        SubbandOrientation::Hh => &ZC_LUT_HH,
    }
}

#[inline(always)]
fn neighbor_mask(state: &[u8], idx: usize, bw: usize, mask_bottom: bool) -> u8 {
    let w = state[idx - 1] & SIG;
    let e = state[idx + 1] & SIG;
    let n = state[idx - bw] & SIG;
    let s = state[idx + bw] & SIG;
    let nw = state[idx - bw - 1] & SIG;
    let ne = state[idx - bw + 1] & SIG;
    let sw = state[idx + bw - 1] & SIG;
    let se = state[idx + bw + 1] & SIG;
    let m = w | (e << 1) | (n << 2) | (s << 3) | (nw << 4) | (ne << 5) | (sw << 6) | (se << 7);
    if mask_bottom {
        m & VSC_BOTTOM_MASK
    } else {
        m
    }
}

#[inline(always)]
fn sign_contrib(st: u8) -> i32 {
    if (st & SIG) == 0 {
        0
    } else if (st & SIGN) != 0 {
        -1
    } else {
        1
    }
}

/// Sign context (`9..=13`) and prediction xor bit (`0 | 1`) per ISO Table D.3.
#[inline(always)]
fn sign_ctx_xor(state: &[u8], idx: usize, bw: usize, mask_bottom: bool) -> (usize, u8) {
    let h = (sign_contrib(state[idx - 1]) + sign_contrib(state[idx + 1])).clamp(-1, 1);
    let s_contrib = if mask_bottom {
        0
    } else {
        sign_contrib(state[idx + bw])
    };
    let v = (sign_contrib(state[idx - bw]) + s_contrib).clamp(-1, 1);
    match (h, v) {
        (1, 1) => (13, 0),
        (1, 0) => (12, 0),
        (1, -1) => (11, 0),
        (0, 1) => (10, 0),
        (0, 0) => (9, 0),
        (0, -1) => (10, 1),
        (-1, 1) => (11, 1),
        (-1, 0) => (12, 1),
        (-1, -1) => (13, 1),
        _ => unreachable!(),
    }
}

/// Per-pass truncation point and distortion reduction for one encoded codeblock.
#[derive(Clone, Copy, Debug)]
pub struct EncodedPassInfo {
    pub snap: MqSnapshot,
    pub flushed_bytes: usize,
    pub cum_dist_red: f64,
}

/// Full encoded EBCOT Tier-1 output for one codeblock.
#[derive(Clone, Debug)]
pub struct EncodedCodeblock {
    pub zero_bitplanes: u8,
    pub total_passes: usize,
    pub encoder_buf: Option<MqEncoder>,
    pub passes: Vec<EncodedPassInfo>,
}

impl EncodedCodeblock {
    /// Materialize the codeblock byte slice truncated after `num_passes` coding passes.
    pub fn into_bytes(self, num_passes: usize) -> Vec<u8> {
        if num_passes == 0 || self.passes.is_empty() {
            return Vec::new();
        }
        let enc = match self.encoder_buf {
            Some(e) => e,
            None => return Vec::new(),
        };
        let p = num_passes.min(self.passes.len());
        if p == self.passes.len() {
            enc.finish()
        } else {
            enc.finish_truncated_at(self.passes[p - 1].snap)
        }
    }
}

/// Encode one codeblock (`w x h`) with `cbstyle = 0x00` in `u64` magnitude arithmetic.
pub fn encode_codeblock(
    coeffs: &[i64],
    w: usize,
    h: usize,
    orient: SubbandOrientation,
    m_b: u8,
    subband_weight_sq: f64,
    track_rd: bool,
) -> EncodedCodeblock {
    let n = w * h;
    if n == 0 || m_b == 0 {
        return EncodedCodeblock {
            zero_bitplanes: m_b,
            total_passes: 0,
            encoder_buf: None,
            passes: Vec::new(),
        };
    }

    let mut mags = vec![0u64; n];
    let mut signs = vec![false; n];
    let mut max_mag = 0u64;
    for (i, &c) in coeffs.iter().enumerate() {
        let m = c.unsigned_abs();
        mags[i] = m;
        signs[i] = c < 0;
        if m > max_mag {
            max_mag = m;
        }
    }

    if max_mag == 0 {
        return EncodedCodeblock {
            zero_bitplanes: m_b,
            total_passes: 0,
            encoder_buf: None,
            passes: Vec::new(),
        };
    }

    let active_bp = u8::try_from(64 - max_mag.leading_zeros()).unwrap_or(64);
    let zero_bitplanes = m_b.saturating_sub(active_bp);
    let p_start = m_b.saturating_sub(1).saturating_sub(zero_bitplanes);

    let bw = w + 2;
    let mut state = vec![0u8; (w + 2) * (h + 2)];
    let mut known = if track_rd { vec![0u64; n] } else { Vec::new() };
    let lut = zc_lut(orient);

    let mut mq = MqEncoder::new();
    let mut ctx = MqContexts::new();
    let mut passes = Vec::with_capacity(1 + 3 * p_start as usize);
    let mut cum_dist_red = 0.0_f64;

    let mut record_pass = |mq: &MqEncoder, cum_dist_red: f64| {
        let snap = mq.snapshot();
        let flushed_bytes = if track_rd {
            MqEncoder::flushed_tail_for_snapshot(snap).total_len
        } else {
            0
        };
        passes.push(EncodedPassInfo {
            snap,
            flushed_bytes,
            cum_dist_red,
        });
    };

    for bp in (0..=p_start).rev() {
        let bit_mask = 1u64 << bp;
        let half_new = if bp > 0 { 1u64 << (bp - 1) } else { 0 };

        if bp < p_start {
            // 1. Significance Propagation Pass (SPP)
            for y0 in (0..h).step_by(4) {
                let stripe_h = (h - y0).min(4);
                for x in 0..w {
                    for dy in 0..stripe_h {
                        let y = y0 + dy;
                        let sidx = (y + 1) * bw + (x + 1);
                        if (state[sidx] & SIG) != 0 {
                            continue;
                        }
                        let nm = neighbor_mask(&state, sidx, bw, false);
                        if nm == 0 {
                            continue;
                        }
                        state[sidx] |= CODED_THIS_BP;
                        let pidx = y * w + x;
                        let bit = ((mags[pidx] & bit_mask) != 0) as u8;
                        mq.encode(&mut ctx, lut[nm as usize] as usize, bit);
                        if bit != 0 {
                            let (sc_cx, xor_bit) = sign_ctx_xor(&state, sidx, bw, false);
                            let sbit = signs[pidx] as u8;
                            mq.encode(&mut ctx, sc_cx, sbit ^ xor_bit);
                            state[sidx] |= SIG | if sbit != 0 { SIGN } else { 0 };

                            if track_rd {
                                let mf = mags[pidx] as f64;
                                known[pidx] = bit_mask;
                                let new_r = (bit_mask | half_new) as f64;
                                let new_err = mf - new_r;
                                cum_dist_red += (mf * mf - new_err * new_err) * subband_weight_sq;
                            }
                        }
                    }
                }
            }
            record_pass(&mq, cum_dist_red);

            // 2. Magnitude Refinement Pass (MRP)
            for y0 in (0..h).step_by(4) {
                let stripe_h = (h - y0).min(4);
                for x in 0..w {
                    for dy in 0..stripe_h {
                        let y = y0 + dy;
                        let sidx = (y + 1) * bw + (x + 1);
                        let st = state[sidx];
                        if (st & SIG) == 0 || (st & CODED_THIS_BP) != 0 {
                            continue;
                        }
                        let mr_cx = if (st & REFINE) != 0 {
                            16
                        } else if neighbor_mask(&state, sidx, bw, false) != 0 {
                            15
                        } else {
                            14
                        };
                        let pidx = y * w + x;
                        let bit = ((mags[pidx] & bit_mask) != 0) as u8;
                        mq.encode(&mut ctx, mr_cx, bit);
                        state[sidx] |= REFINE;

                        if track_rd {
                            let mf = mags[pidx] as f64;
                            let old_r = (known[pidx] + bit_mask) as f64;
                            if bit != 0 {
                                known[pidx] |= bit_mask;
                            }
                            let new_r = (known[pidx] + half_new) as f64;
                            let old_err = mf - old_r;
                            let new_err = mf - new_r;
                            cum_dist_red +=
                                (old_err * old_err - new_err * new_err) * subband_weight_sq;
                        }
                    }
                }
            }
            record_pass(&mq, cum_dist_red);
        }

        // 3. Cleanup Pass (CUP)
        for y0 in (0..h).step_by(4) {
            let stripe_h = (h - y0).min(4);
            for x in 0..w {
                let mut start_dy = 0usize;
                let mut skip_first_zc = false;

                if stripe_h == 4 {
                    let s0 = (y0 + 1) * bw + (x + 1);
                    let s1 = s0 + bw;
                    let s2 = s1 + bw;
                    let s3 = s2 + bw;
                    let any_state =
                        (state[s0] | state[s1] | state[s2] | state[s3]) & (SIG | CODED_THIS_BP);
                    if any_state == 0
                        && neighbor_mask(&state, s0, bw, false) == 0
                        && neighbor_mask(&state, s1, bw, false) == 0
                        && neighbor_mask(&state, s2, bw, false) == 0
                        && neighbor_mask(&state, s3, bw, false) == 0
                    {
                        let p0 = y0 * w + x;
                        let p1 = p0 + w;
                        let p2 = p1 + w;
                        let p3 = p2 + w;
                        let b0 = (mags[p0] & bit_mask) != 0;
                        let b1 = (mags[p1] & bit_mask) != 0;
                        let b2 = (mags[p2] & bit_mask) != 0;
                        let b3 = (mags[p3] & bit_mask) != 0;
                        if !(b0 || b1 || b2 || b3) {
                            mq.encode(&mut ctx, 17, 0);
                            continue;
                        }
                        mq.encode(&mut ctx, 17, 1);
                        let run = if b0 {
                            0u8
                        } else if b1 {
                            1u8
                        } else if b2 {
                            2u8
                        } else {
                            3u8
                        };
                        mq.encode(&mut ctx, 18, (run >> 1) & 1);
                        mq.encode(&mut ctx, 18, run & 1);
                        start_dy = run as usize;
                        skip_first_zc = true;
                    }
                }

                for dy in start_dy..stripe_h {
                    let y = y0 + dy;
                    let sidx = (y + 1) * bw + (x + 1);
                    if !skip_first_zc {
                        if (state[sidx] & (SIG | CODED_THIS_BP)) != 0 {
                            continue;
                        }
                        let nm = neighbor_mask(&state, sidx, bw, false);
                        let pidx = y * w + x;
                        let bit = ((mags[pidx] & bit_mask) != 0) as u8;
                        mq.encode(&mut ctx, lut[nm as usize] as usize, bit);
                        if bit == 0 {
                            continue;
                        }
                    } else {
                        skip_first_zc = false;
                    }

                    let pidx = y * w + x;
                    let (sc_cx, xor_bit) = sign_ctx_xor(&state, sidx, bw, false);
                    let sbit = signs[pidx] as u8;
                    mq.encode(&mut ctx, sc_cx, sbit ^ xor_bit);
                    state[sidx] |= SIG | if sbit != 0 { SIGN } else { 0 };

                    if track_rd {
                        let mf = mags[pidx] as f64;
                        known[pidx] = bit_mask;
                        let new_r = (bit_mask | half_new) as f64;
                        let new_err = mf - new_r;
                        cum_dist_red += (mf * mf - new_err * new_err) * subband_weight_sq;
                    }
                }
            }
        }
        record_pass(&mq, cum_dist_red);

        // Clear CODED_THIS_BP for next bitplane.
        if bp > 0 {
            for y in 0..h {
                let row_off = (y + 1) * bw + 1;
                for st in &mut state[row_off..row_off + w] {
                    *st &= !CODED_THIS_BP;
                }
            }
        }
    }

    EncodedCodeblock {
        zero_bitplanes,
        total_passes: passes.len(),
        encoder_buf: Some(mq),
        passes,
    }
}

/// One terminated Tier-1 codeword segment belonging to a codeblock.
#[derive(Clone, Debug)]
pub struct CodeblockSegment {
    pub is_raw: bool,
    pub num_passes: usize,
    pub data: Vec<u8>,
}

/// Decoded codeblock coefficients (`u64` magnitude + `bool` sign) and per-sample
/// lowest coded/refined bit-plane index.
pub struct DecodedCodeblock {
    pub mags: Vec<u64>,
    pub signs: Vec<bool>,
    pub last_bps: Vec<u8>,
    pub last_bp: u8,
}

enum PassReader<'a> {
    Mq(MqDecoder<'a>),
    Raw(RawBypassReader<'a>),
}

/// Decode one EBCOT Tier-1 codeblock (`w x h`), supporting all ISO `cbstyle` flags
/// (`BYPASS`, `RESET`, `TERMALL`, `VSC`, `PREDTERM`, `SEGMARK`).
pub fn decode_codeblock(
    w: usize,
    h: usize,
    orient: SubbandOrientation,
    cbstyle: u8,
    m_b: u8,
    zero_bitplanes: u8,
    total_passes: usize,
    segments: &[CodeblockSegment],
) -> DecodedCodeblock {
    let n = w * h;
    let mut mags = vec![0u64; n];
    let mut signs = vec![false; n];
    let mut last_bps = vec![0u8; n];
    if n == 0 || total_passes == 0 || zero_bitplanes >= m_b || segments.is_empty() {
        return DecodedCodeblock {
            mags,
            signs,
            last_bps,
            last_bp: 0,
        };
    }

    let vsc = (cbstyle & 0x08) != 0;
    let reset = (cbstyle & 0x02) != 0;
    let segmark = (cbstyle & 0x20) != 0;

    let bw = w + 2;
    let mut state = vec![0u8; (w + 2) * (h + 2)];
    let lut = zc_lut(orient);
    let mut ctx = MqContexts::new();

    let mut bp = (m_b as i32) - 1 - (zero_bitplanes as i32);
    let mut pass_in_bp = 2u8; // Pass 0 of codeblock is Cleanup Pass
    let mut last_bp = u8::try_from(bp.max(0)).unwrap_or(0);
    let mut passes_left = total_passes;

    for seg in segments {
        if passes_left == 0 || bp < 0 {
            break;
        }
        let mut reader = if seg.is_raw {
            PassReader::Raw(RawBypassReader::new(&seg.data))
        } else {
            PassReader::Mq(MqDecoder::new(&seg.data))
        };

        let seg_passes = seg.num_passes.min(passes_left);
        for _ in 0..seg_passes {
            if bp < 0 {
                break;
            }
            let bp_u = u8::try_from(bp).unwrap_or(0);
            last_bp = bp_u;
            let bit_mask = 1u64 << bp_u;

            match pass_in_bp {
                0 => {
                    // SPP
                    for y0 in (0..h).step_by(4) {
                        let stripe_h = (h - y0).min(4);
                        for x in 0..w {
                            for dy in 0..stripe_h {
                                let y = y0 + dy;
                                let sidx = (y + 1) * bw + (x + 1);
                                if (state[sidx] & SIG) != 0 {
                                    continue;
                                }
                                let mask_bot = vsc && dy == 3;
                                let nm = neighbor_mask(&state, sidx, bw, mask_bot);
                                if nm == 0 {
                                    continue;
                                }
                                state[sidx] |= CODED_THIS_BP;
                                let bit = match &mut reader {
                                    PassReader::Mq(mq) => {
                                        mq.decode(&mut ctx, lut[nm as usize] as usize)
                                    }
                                    PassReader::Raw(raw) => raw.read_bit(),
                                };
                                if bit != 0 {
                                    let sbit = match &mut reader {
                                        PassReader::Mq(mq) => {
                                            let (sc_cx, xor_bit) =
                                                sign_ctx_xor(&state, sidx, bw, mask_bot);
                                            mq.decode(&mut ctx, sc_cx) ^ xor_bit
                                        }
                                        PassReader::Raw(raw) => raw.read_bit(),
                                    };
                                    let pidx = y * w + x;
                                    mags[pidx] |= bit_mask;
                                    signs[pidx] = sbit != 0;
                                    last_bps[pidx] = bp_u;
                                    state[sidx] |= SIG | if sbit != 0 { SIGN } else { 0 };
                                }
                            }
                        }
                    }
                    pass_in_bp = 1;
                }
                1 => {
                    // MRP
                    for y0 in (0..h).step_by(4) {
                        let stripe_h = (h - y0).min(4);
                        for x in 0..w {
                            for dy in 0..stripe_h {
                                let y = y0 + dy;
                                let sidx = (y + 1) * bw + (x + 1);
                                let st = state[sidx];
                                if (st & SIG) == 0 || (st & CODED_THIS_BP) != 0 {
                                    continue;
                                }
                                let bit = match &mut reader {
                                    PassReader::Mq(mq) => {
                                        let mr_cx = if (st & REFINE) != 0 {
                                            16
                                        } else {
                                            let mask_bot = vsc && dy == 3;
                                            if neighbor_mask(&state, sidx, bw, mask_bot) != 0 {
                                                15
                                            } else {
                                                14
                                            }
                                        };
                                        mq.decode(&mut ctx, mr_cx)
                                    }
                                    PassReader::Raw(raw) => raw.read_bit(),
                                };
                                let pidx = y * w + x;
                                if bit != 0 {
                                    mags[pidx] |= bit_mask;
                                }
                                last_bps[pidx] = bp_u;
                                state[sidx] |= REFINE;
                            }
                        }
                    }
                    pass_in_bp = 2;
                }
                _ => {
                    // Cleanup Pass (CUP) - always MQ coded
                    let mq = match &mut reader {
                        PassReader::Mq(mq) => mq,
                        PassReader::Raw(_) => {
                            // Defensive fallback if malformed header marks CUP raw
                            pass_in_bp = 0;
                            bp -= 1;
                            passes_left -= 1;
                            continue;
                        }
                    };
                    for y0 in (0..h).step_by(4) {
                        let stripe_h = (h - y0).min(4);
                        for x in 0..w {
                            let mut start_dy = 0usize;
                            let mut skip_first_zc = false;

                            if stripe_h == 4 {
                                let s0 = (y0 + 1) * bw + (x + 1);
                                let s1 = s0 + bw;
                                let s2 = s1 + bw;
                                let s3 = s2 + bw;
                                let any_state = (state[s0] | state[s1] | state[s2] | state[s3])
                                    & (SIG | CODED_THIS_BP);
                                if any_state == 0
                                    && neighbor_mask(&state, s0, bw, false) == 0
                                    && neighbor_mask(&state, s1, bw, false) == 0
                                    && neighbor_mask(&state, s2, bw, false) == 0
                                    && neighbor_mask(&state, s3, bw, vsc) == 0
                                {
                                    let nonzero = mq.decode(&mut ctx, 17);
                                    if nonzero == 0 {
                                        continue;
                                    }
                                    let b1 = mq.decode(&mut ctx, 18);
                                    let b0 = mq.decode(&mut ctx, 18);
                                    start_dy = ((b1 << 1) | b0) as usize;
                                    skip_first_zc = true;
                                }
                            }

                            for dy in start_dy..stripe_h {
                                let y = y0 + dy;
                                let sidx = (y + 1) * bw + (x + 1);
                                let mask_bot = vsc && dy == 3;
                                if !skip_first_zc {
                                    if (state[sidx] & (SIG | CODED_THIS_BP)) != 0 {
                                        continue;
                                    }
                                    let nm = neighbor_mask(&state, sidx, bw, mask_bot);
                                    let bit = mq.decode(&mut ctx, lut[nm as usize] as usize);
                                    if bit == 0 {
                                        continue;
                                    }
                                } else {
                                    skip_first_zc = false;
                                }

                                let (sc_cx, xor_bit) = sign_ctx_xor(&state, sidx, bw, mask_bot);
                                let sbit = mq.decode(&mut ctx, sc_cx) ^ xor_bit;
                                let pidx = y * w + x;
                                mags[pidx] |= bit_mask;
                                signs[pidx] = sbit != 0;
                                last_bps[pidx] = bp_u;
                                state[sidx] |= SIG | if sbit != 0 { SIGN } else { 0 };
                            }
                        }
                    }
                    if segmark {
                        for _ in 0..4 {
                            let _ = mq.decode(&mut ctx, 18);
                        }
                    }

                    // Clear CODED_THIS_BP for next bitplane.
                    for y in 0..h {
                        let row_off = (y + 1) * bw + 1;
                        for st in &mut state[row_off..row_off + w] {
                            *st &= !CODED_THIS_BP;
                        }
                    }
                    pass_in_bp = 0;
                    bp -= 1;
                }
            }

            if reset {
                ctx.reset();
            }
            passes_left -= 1;
        }
    }

    DecodedCodeblock {
        mags,
        signs,
        last_bps,
        last_bp,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier1_roundtrip_32bit_and_truncation() {
        let w = 16;
        let h = 13;
        let mut coeffs = Vec::with_capacity(w * h);
        for i in 0..(w * h) {
            let v = match i % 5 {
                0 => 0,
                1 => (1i64 << 31) - 1,
                2 => -(1i64 << 31),
                3 => ((i as i64) * 1234567) - 500_000_000,
                _ => -((i as i64) * 999999),
            };
            coeffs.push(v);
        }

        let m_b = 34u8;
        let enc = encode_codeblock(&coeffs, w, h, SubbandOrientation::Hl, m_b, 1.0, true);
        let zbp = enc.zero_bitplanes;
        let total = enc.total_passes;
        assert!(total > 0);
        let data = enc.into_bytes(total);

        let dec = decode_codeblock(
            w,
            h,
            SubbandOrientation::Hl,
            0,
            m_b,
            zbp,
            total,
            &[CodeblockSegment {
                is_raw: false,
                num_passes: total,
                data,
            }],
        );
        assert_eq!(dec.last_bp, 0);
        for (i, &orig) in coeffs.iter().enumerate() {
            let mag = dec.mags[i];
            let recon = if dec.signs[i] {
                -(mag as i128)
            } else {
                mag as i128
            };
            assert_eq!(recon, orig as i128, "idx {i}");
        }
    }
}
