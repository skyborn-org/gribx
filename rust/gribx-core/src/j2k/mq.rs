//! ISO/IEC 15444-1 Annex C 47-state MQ arithmetic encoder and decoder.

/// Initial number of EBCOT coding contexts (0..=18).
pub const NUM_CONTEXTS: usize = 19;

/// MQ probability estimation state entry (ISO/IEC 15444-1 Table C.2).
#[derive(Clone, Copy)]
struct MqState {
    qe: u16,
    nmps: u8,
    nlps: u8,
    switch: bool,
}

#[rustfmt::skip]
const MQ_STATES: [MqState; 47] = [
    MqState { qe: 0x5601, nmps:  1, nlps:  1, switch: true  }, // 0
    MqState { qe: 0x3401, nmps:  2, nlps:  6, switch: false }, // 1
    MqState { qe: 0x1801, nmps:  3, nlps:  9, switch: false }, // 2
    MqState { qe: 0x0AC1, nmps:  4, nlps: 12, switch: false }, // 3
    MqState { qe: 0x0521, nmps:  5, nlps: 29, switch: false }, // 4
    MqState { qe: 0x0221, nmps: 38, nlps: 33, switch: false }, // 5
    MqState { qe: 0x5601, nmps:  7, nlps:  6, switch: true  }, // 6
    MqState { qe: 0x5401, nmps:  8, nlps: 14, switch: false }, // 7
    MqState { qe: 0x4801, nmps:  9, nlps: 14, switch: false }, // 8
    MqState { qe: 0x3801, nmps: 10, nlps: 14, switch: false }, // 9
    MqState { qe: 0x3001, nmps: 11, nlps: 17, switch: false }, // 10
    MqState { qe: 0x2401, nmps: 12, nlps: 18, switch: false }, // 11
    MqState { qe: 0x1C01, nmps: 13, nlps: 20, switch: false }, // 12
    MqState { qe: 0x1601, nmps: 29, nlps: 21, switch: false }, // 13
    MqState { qe: 0x5601, nmps: 15, nlps: 14, switch: true  }, // 14
    MqState { qe: 0x5401, nmps: 16, nlps: 14, switch: false }, // 15
    MqState { qe: 0x5101, nmps: 17, nlps: 15, switch: false }, // 16
    MqState { qe: 0x4801, nmps: 18, nlps: 16, switch: false }, // 17
    MqState { qe: 0x3801, nmps: 19, nlps: 17, switch: false }, // 18
    MqState { qe: 0x3401, nmps: 20, nlps: 18, switch: false }, // 19
    MqState { qe: 0x3001, nmps: 21, nlps: 19, switch: false }, // 20
    MqState { qe: 0x2801, nmps: 22, nlps: 19, switch: false }, // 21
    MqState { qe: 0x2401, nmps: 23, nlps: 20, switch: false }, // 22
    MqState { qe: 0x2201, nmps: 24, nlps: 21, switch: false }, // 23
    MqState { qe: 0x1C01, nmps: 25, nlps: 22, switch: false }, // 24
    MqState { qe: 0x1801, nmps: 26, nlps: 23, switch: false }, // 25
    MqState { qe: 0x1601, nmps: 27, nlps: 24, switch: false }, // 26
    MqState { qe: 0x1401, nmps: 28, nlps: 25, switch: false }, // 27
    MqState { qe: 0x1201, nmps: 29, nlps: 26, switch: false }, // 28
    MqState { qe: 0x1101, nmps: 30, nlps: 27, switch: false }, // 29
    MqState { qe: 0x0AC1, nmps: 31, nlps: 28, switch: false }, // 30
    MqState { qe: 0x09C1, nmps: 32, nlps: 29, switch: false }, // 31
    MqState { qe: 0x08A1, nmps: 33, nlps: 30, switch: false }, // 32
    MqState { qe: 0x0521, nmps: 34, nlps: 31, switch: false }, // 33
    MqState { qe: 0x0441, nmps: 35, nlps: 32, switch: false }, // 34
    MqState { qe: 0x02A1, nmps: 36, nlps: 33, switch: false }, // 35
    MqState { qe: 0x0221, nmps: 37, nlps: 34, switch: false }, // 36
    MqState { qe: 0x0141, nmps: 38, nlps: 35, switch: false }, // 37
    MqState { qe: 0x0111, nmps: 39, nlps: 36, switch: false }, // 38
    MqState { qe: 0x0085, nmps: 40, nlps: 37, switch: false }, // 39
    MqState { qe: 0x0049, nmps: 41, nlps: 38, switch: false }, // 40
    MqState { qe: 0x0025, nmps: 42, nlps: 39, switch: false }, // 41
    MqState { qe: 0x0015, nmps: 43, nlps: 40, switch: false }, // 42
    MqState { qe: 0x0009, nmps: 44, nlps: 41, switch: false }, // 43
    MqState { qe: 0x0005, nmps: 45, nlps: 42, switch: false }, // 44
    MqState { qe: 0x0001, nmps: 45, nlps: 43, switch: false }, // 45
    MqState { qe: 0x5601, nmps: 46, nlps: 46, switch: false }, // 46
];

/// EBCOT context states (index in `0..47` and MPS bit `0 | 1`).
#[derive(Clone, Copy, Debug)]
pub struct MqContexts {
    state: [u8; NUM_CONTEXTS],
    mps: [u8; NUM_CONTEXTS],
}

impl Default for MqContexts {
    fn default() -> Self {
        Self::new()
    }
}

impl MqContexts {
    /// Initialize all 19 contexts per ISO/IEC 15444-1 Table D.7.
    #[inline]
    pub fn new() -> Self {
        let mut ctx = Self {
            state: [0; NUM_CONTEXTS],
            mps: [0; NUM_CONTEXTS],
        };
        ctx.reset();
        ctx
    }

    /// Reset all 19 contexts to Table D.7 initial values.
    #[inline]
    pub fn reset(&mut self) {
        self.state = [0; NUM_CONTEXTS];
        self.mps = [0; NUM_CONTEXTS];
        self.state[0] = 4;
        self.state[17] = 3;
        self.state[18] = 46;
    }
}

/// Snapshot of MQ encoder state at a pass boundary for O(1) exact truncation sizing.
#[derive(Clone, Copy, Debug)]
pub struct MqSnapshot {
    pub bp: usize,
    pub last_byte: u8,
    pub a: u32,
    pub c: u32,
    pub ct: u32,
}

/// Flushed tail produced when truncating an MQ stream at a [`MqSnapshot`].
#[derive(Clone, Debug)]
pub struct MqTruncatedTail {
    /// Byte length of the complete flushed codeword (`prefix_len + tail.len()`).
    pub total_len: usize,
    /// Offset in `buf[1..]` (`bp - 1`) where `tail` replaces/appends bytes.
    pub replace_from: usize,
    /// Exact tail bytes (`0..=3` bytes) replacing `output[replace_from..]`.
    pub tail: [u8; 3],
    pub tail_len: u8,
}

/// ISO/IEC 15444-1 Annex C MQ arithmetic encoder.
#[derive(Clone, Debug)]
pub struct MqEncoder {
    a: u32,
    c: u32,
    ct: u32,
    /// `buf[0]` is a dummy byte (`BPST - 1`); encoded bytes reside in `buf[1..]`.
    buf: Vec<u8>,
}

impl Default for MqEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MqEncoder {
    pub fn new() -> Self {
        let mut buf = Vec::with_capacity(256);
        buf.push(0);
        Self {
            a: 0x8000,
            c: 0,
            ct: 12,
            buf,
        }
    }

    #[inline(always)]
    fn byteout(&mut self) {
        let bp = self.buf.len() - 1;
        if self.buf[bp] == 0xFF {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "MQ byte-stuffing emits the low 8 bits after 0xFF"
            )]
            let out_byte = (self.c >> 20) as u8;
            self.buf.push(out_byte);
            self.c &= 0xF_FFFF;
            self.ct = 7;
        } else if (self.c & 0x800_0000) == 0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "MQ carry-free emission writes the low 8 bits of c >> 19"
            )]
            let out_byte = (self.c >> 19) as u8;
            self.buf.push(out_byte);
            self.c &= 0x7_FFFF;
            self.ct = 8;
        } else {
            self.buf[bp] = self.buf[bp].wrapping_add(1);
            if self.buf[bp] == 0xFF {
                self.c &= 0x7FF_FFFF;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "MQ carry-to-0xFF byte-stuffing emits the low 8 bits of c >> 20"
                )]
                let out_byte = (self.c >> 20) as u8;
                self.buf.push(out_byte);
                self.c &= 0xF_FFFF;
                self.ct = 7;
            } else {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "MQ carry-propagated emission writes the low 8 bits of c >> 19"
                )]
                let out_byte = (self.c >> 19) as u8;
                self.buf.push(out_byte);
                self.c &= 0x7_FFFF;
                self.ct = 8;
            }
        }
    }

    #[inline(always)]
    fn renorme(&mut self) {
        loop {
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if self.ct == 0 {
                self.byteout();
            }
            if (self.a & 0x8000) != 0 {
                break;
            }
        }
    }

    /// Encode one binary decision `bit` (`0 | 1`) under context `cx` (`0..19`).
    #[inline(always)]
    pub fn encode(&mut self, ctx: &mut MqContexts, cx: usize, bit: u8) {
        let st_idx = ctx.state[cx] as usize;
        let st = MQ_STATES[st_idx];
        let qe = st.qe as u32;
        if bit == ctx.mps[cx] {
            self.a -= qe;
            if (self.a & 0x8000) == 0 {
                if self.a < qe {
                    self.a = qe;
                } else {
                    self.c += qe;
                }
                ctx.state[cx] = st.nmps;
                self.renorme();
            } else {
                self.c += qe;
            }
        } else {
            self.a -= qe;
            if self.a < qe {
                self.c += qe;
            } else {
                self.a = qe;
            }
            if st.switch {
                ctx.mps[cx] ^= 1;
            }
            ctx.state[cx] = st.nlps;
            self.renorme();
        }
    }

    /// Capture current state at a coding pass boundary.
    #[inline]
    pub fn snapshot(&self) -> MqSnapshot {
        let bp = self.buf.len() - 1;
        MqSnapshot {
            bp,
            last_byte: self.buf[bp],
            a: self.a,
            c: self.c,
            ct: self.ct,
        }
    }

    /// Compute the exact truncated byte length and flushed tail bytes for `snap`
    /// without mutating `self`.
    pub fn flushed_tail_for_snapshot(snap: MqSnapshot) -> MqTruncatedTail {
        let mut mini = Self {
            a: snap.a,
            c: snap.c,
            ct: snap.ct,
            buf: vec![snap.last_byte],
        };
        mini.flush_into_buf();
        let replace_from = snap.bp.saturating_sub(1);
        let start = if snap.bp == 0 { 1 } else { 0 };
        let slice = &mini.buf[start..];
        let mut tail = [0u8; 3];
        let copy_len = slice.len().min(3);
        tail[..copy_len].copy_from_slice(&slice[..copy_len]);
        MqTruncatedTail {
            total_len: replace_from + copy_len,
            replace_from,
            tail,
            tail_len: u8::try_from(copy_len).unwrap_or(0),
        }
    }

    fn flush_into_buf(&mut self) {
        let temp_c = self.c + self.a;
        self.c |= 0xFFFF;
        if self.c >= temp_c {
            self.c -= 0x8000;
        }
        self.c <<= self.ct;
        self.byteout();
        self.c <<= self.ct;
        self.byteout();
        if self.buf.len() > 1 && self.buf.last() == Some(&0xFF) {
            self.buf.pop();
        }
    }

    /// Terminate the MQ stream per ISO Annex C.2.8 and return the encoded bytes
    /// (guaranteed not to end with a dangling `0xFF`).
    pub fn finish(mut self) -> Vec<u8> {
        self.flush_into_buf();
        self.buf.remove(0);
        self.buf
    }

    /// Truncate the continuous encoded buffer cleanly at `snap`.
    pub fn finish_truncated_at(mut self, snap: MqSnapshot) -> Vec<u8> {
        let t = Self::flushed_tail_for_snapshot(snap);
        self.buf.remove(0);
        self.buf.truncate(t.replace_from);
        self.buf.extend_from_slice(&t.tail[..t.tail_len as usize]);
        self.buf
    }
}

/// ISO/IEC 15444-1 Annex C MQ arithmetic decoder.
pub struct MqDecoder<'a> {
    data: &'a [u8],
    bp: usize,
    b: u8,
    a: u32,
    c: u32,
    ct: u32,
}

impl<'a> MqDecoder<'a> {
    /// Initialize the MQ decoder (`INITDEC`, ISO Annex C.3.5).
    pub fn new(data: &'a [u8]) -> Self {
        let b = if data.is_empty() { 0xFF } else { data[0] };
        let mut dec = Self {
            data,
            bp: 0,
            b,
            a: 0x8000,
            c: (b as u32) << 16,
            ct: 0,
        };
        dec.bytein();
        dec.c <<= 7;
        dec.ct -= 7;
        dec.a = 0x8000;
        dec
    }

    #[inline(always)]
    fn bytein(&mut self) {
        if self.b == 0xFF {
            let b1 = if self.bp + 1 < self.data.len() {
                self.data[self.bp + 1]
            } else {
                0xFF
            };
            if b1 > 0x8F {
                self.c += 0xFF00;
                self.ct = 8;
            } else {
                self.bp += 1;
                self.b = b1;
                self.c += (self.b as u32) << 9;
                self.ct = 7;
            }
        } else {
            self.bp += 1;
            self.b = if self.bp < self.data.len() {
                self.data[self.bp]
            } else {
                0xFF
            };
            self.c += (self.b as u32) << 8;
            self.ct = 8;
        }
    }

    #[inline(always)]
    fn renormd(&mut self) {
        loop {
            if self.ct == 0 {
                self.bytein();
            }
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if (self.a & 0x8000) != 0 {
                break;
            }
        }
    }

    /// Decode one binary decision under context `cx` (`0..19`).
    #[inline(always)]
    pub fn decode(&mut self, ctx: &mut MqContexts, cx: usize) -> u8 {
        let st_idx = ctx.state[cx] as usize;
        let st = MQ_STATES[st_idx];
        let qe = st.qe as u32;
        self.a -= qe;
        let c_high = self.c >> 16;
        if c_high < qe {
            let d = if self.a < qe {
                self.a = qe;
                ctx.state[cx] = st.nmps;
                ctx.mps[cx]
            } else {
                self.a = qe;
                let sym = ctx.mps[cx] ^ 1;
                if st.switch {
                    ctx.mps[cx] ^= 1;
                }
                ctx.state[cx] = st.nlps;
                sym
            };
            self.renormd();
            d
        } else {
            self.c -= qe << 16;
            if (self.a & 0x8000) == 0 {
                let d = if self.a < qe {
                    let sym = ctx.mps[cx] ^ 1;
                    if st.switch {
                        ctx.mps[cx] ^= 1;
                    }
                    ctx.state[cx] = st.nlps;
                    sym
                } else {
                    ctx.state[cx] = st.nmps;
                    ctx.mps[cx]
                };
                self.renormd();
                d
            } else {
                ctx.mps[cx]
            }
        }
    }
}

/// Raw bypass bit reader for EBCOT `BYPASS` (`0x01`) lazy coding mode,
/// obeying ISO `0xFF` bit-stuffing (MSB=0 skipped after `0xFF`).
pub struct RawBypassReader<'a> {
    data: &'a [u8],
    pos: usize,
    cur: u8,
    bits_left: u8,
    prev_ff: bool,
}

impl<'a> RawBypassReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            cur: 0,
            bits_left: 0,
            prev_ff: false,
        }
    }

    #[inline(always)]
    pub fn read_bit(&mut self) -> u8 {
        if self.bits_left == 0 {
            if self.pos < self.data.len() {
                self.cur = self.data[self.pos];
                self.pos += 1;
            } else {
                self.cur = 0xFF;
            }
            self.bits_left = if self.prev_ff { 7 } else { 8 };
            self.prev_ff = self.cur == 0xFF;
        }
        self.bits_left -= 1;
        (self.cur >> self.bits_left) & 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mq_roundtrip_and_snapshot_truncation() {
        let mut enc = MqEncoder::new();
        let mut enc_ctx = MqContexts::new();
        let mut seq = Vec::with_capacity(512);
        let mut state = 0x1234_5678u32;
        let mut snaps = Vec::new();
        for i in 0..512 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let cx = ((state >> 24) as usize) % 19;
            let bit = ((state >> 16) & 1) as u8;
            seq.push((cx, bit));
            enc.encode(&mut enc_ctx, cx, bit);
            if (i + 1) % 64 == 0 {
                snaps.push((i + 1, enc.snapshot()));
            }
        }
        let full = enc.finish();
        assert_ne!(full.last().copied(), Some(0xFF));

        let mut dec = MqDecoder::new(&full);
        let mut dec_ctx = MqContexts::new();
        for &(cx, bit) in &seq {
            assert_eq!(dec.decode(&mut dec_ctx, cx), bit);
        }

        // Verify prefix truncation at snapshot 192 bits.
        let mut enc2 = MqEncoder::new();
        let mut enc_ctx2 = MqContexts::new();
        for &(cx, bit) in &seq[..192] {
            enc2.encode(&mut enc_ctx2, cx, bit);
        }
        let snap2 = enc2.snapshot();
        let trunc = enc2.finish_truncated_at(snap2);
        assert_ne!(trunc.last().copied(), Some(0xFF));
        let mut dec2 = MqDecoder::new(&trunc);
        let mut dec_ctx2 = MqContexts::new();
        for &(cx, bit) in &seq[..192] {
            assert_eq!(dec2.decode(&mut dec_ctx2, cx), bit);
        }
    }

    #[test]
    fn mq_all_zeros_and_all_ones_no_dangling_ff() {
        for bit_val in [0u8, 1u8] {
            let mut enc = MqEncoder::new();
            let mut ctx = MqContexts::new();
            for _ in 0..2000 {
                enc.encode(&mut ctx, 0, bit_val);
            }
            let bytes = enc.finish();
            assert_ne!(bytes.last().copied(), Some(0xFF));
            for w in bytes.windows(2) {
                if w[0] == 0xFF {
                    assert_eq!(w[1] & 0x80, 0, "MSB after 0xFF must be 0");
                }
            }
            let mut dec = MqDecoder::new(&bytes);
            let mut dctx = MqContexts::new();
            for _ in 0..2000 {
                assert_eq!(dec.decode(&mut dctx, 0), bit_val);
            }
        }
    }
}
