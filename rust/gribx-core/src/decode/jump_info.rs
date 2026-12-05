//! Serializable opt-in [`JumpInfo`] (CCSDS RSI + Complex group offsets) and unified
//! [`ByteRangeSource`] positioned/remote partial decoder ([`jump_decode_from_source`]).

use std::collections::HashMap;
use std::fmt::Write as _;

use rust_aec::{decode_into as aec_decode_into, flags_from_grib2_ccsds_flags, AecFlags, AecParams};

use crate::bitstream::{read_bits_unchecked, u16_be, u24_be, u32_be, u64_be, OutputSlice};
use crate::decode::decode_submessage;
use crate::decode::jump::{
    apply_segment_reversals, decode_complex_raw_sample, decode_segs_with_bitmap,
    decode_submessage_sliced_payload_with_bitmap, expand_logical_ranges, fill_prefix,
    inspect_fixed_width_packing, plan_fixed_width_byte_ranges_from_kind, scale_i64_sample,
    submessage_bitmap, validate_ranges, write_scaled_ccsds_slice, BitmapJumpIndex, CcsdsRsiIndex,
    ComplexGroupIndex, RangeSpec, SubmessageByteRange,
};
use crate::decode::scanning::{grib1_bitmap, grib2_bitmap, BitmapRef};
use crate::decode::DecodeOptions;
use crate::error::DecodeError;
use crate::grid::{parse_grib1_grid_with_centre, parse_grib2_grid, GridInfo};
use crate::header::{SectionSpan, SubmessageRef};
use crate::range_source::{
    ByteRangeSource, CountingRangeSource, JumpStats, DEFAULT_SOURCE_MAX_CHUNK_BYTES,
    DEFAULT_SOURCE_MAX_GAP_BYTES,
};
use crate::remote_index::{
    coalesce_byte_ranges, parse_json_value, push_json_string, ByteSpan, JsonVal,
};

/// Codec-specific serializable jump table payload inside [`JumpInfo`].
#[derive(Debug, Clone, PartialEq)]
pub enum JumpInfoKind {
    Ccsds {
        flags: u8,
        bpv: u8,
        block_size: u16,
        rsi: u16,
        block_samples: usize,
        rsi_samples: usize,
        n_vals: usize,
        ref_val: f64,
        bin_scale: f64,
        dec_scale: f64,
        rsi_bit_offsets: Vec<u64>,
    },
    Complex {
        drt: u16,
        bpv: u8,
        missing_mgmt: u8,
        ngroups: usize,
        n_vals: usize,
        ref_val: f64,
        bin_scale: f64,
        dec_scale: f64,
        order_spd: u8,
        octets_extra: u8,
        extras: [i64; 2],
        bias: i64,
        hdr_bytes: usize,
        group_starts: Vec<usize>,
        group_bit_offsets: Vec<u64>,
        group_refs: Vec<i64>,
        group_widths: Vec<u16>,
    },
}

/// Opt-in serializable jump table for CCSDS (`5.42`) and Complex (`5.2`/`5.3`) submessages.
#[derive(Debug, Clone, PartialEq)]
pub struct JumpInfo {
    pub msg_index: usize,
    pub msg_offset: u64,
    pub msg_len: u64,
    pub packing: String,
    pub sec6_offset: Option<u64>,
    pub sec6_len: Option<u64>,
    pub sec7_payload_offset: u64,
    pub sec7_payload_len: u64,
    pub kind: JumpInfoKind,
}

impl JumpInfo {
    /// Build a [`JumpInfo`] from an in-memory submessage if its packing uses CCSDS (`5.42`)
    /// or Complex (`5.2`/`5.3`). Returns `Ok(None)` for fixed-width or unsupported packings.
    pub fn from_submessage(
        data: &[u8],
        sub: &SubmessageRef,
        grid: &GridInfo,
        msg_index: usize,
    ) -> Result<Option<Self>, DecodeError> {
        if sub.edition != 2 {
            return Ok(None);
        }
        let sec5 = sub.sections[5]
            .ok_or(DecodeError::Truncated {
                offset: sub.msg_offset,
                msg: "GRIB2 missing Section 5",
            })?
            .slice(data);
        let sec7_span = sub.sections[7].ok_or(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 missing Section 7",
        })?;
        let sec7 = sec7_span.slice(data);
        if sec5.len() < 11 || sec7.len() < 5 {
            return Err(DecodeError::Truncated {
                offset: sub.msg_offset,
                msg: "GRIB2 Section 5 or Section 7 too short",
            });
        }
        let drt = u16_be(&sec5[9..11]);
        if !matches!(drt, 2 | 3 | 42) {
            return Ok(None);
        }

        let n_points = grid.number_of_points;
        let bmp = submessage_bitmap(data, sub)?;
        let n_vals = match bmp {
            Some(b) => BitmapJumpIndex::from_bitmap(&b, n_points)?.total_valid(),
            None => n_points,
        };
        let (sec6_offset, sec6_len) = match sub.sections[6] {
            Some(s6) if bmp.is_some() => (
                Some(s6.offset.saturating_sub(sub.msg_offset) as u64),
                Some(s6.len as u64),
            ),
            _ => (None, None),
        };

        let tpl = &sec5[11..];
        let payload = &sec7[5..];
        let sec7_payload_offset = (sec7_span.offset + 5).saturating_sub(sub.msg_offset) as u64;
        let sec7_payload_len = payload.len() as u64;

        let (packing, kind) = match drt {
            42 => {
                let idx = CcsdsRsiIndex::build(tpl, payload, n_vals)?;
                (
                    "ccsds".to_string(),
                    JumpInfoKind::Ccsds {
                        flags: idx.flags,
                        bpv: idx.bpv,
                        block_size: idx.block_size,
                        rsi: idx.rsi,
                        block_samples: idx.block_samples,
                        rsi_samples: idx.rsi_samples,
                        n_vals,
                        ref_val: idx.ref_val,
                        bin_scale: idx.bin_scale,
                        dec_scale: idx.dec_scale,
                        rsi_bit_offsets: idx.rsi_bit_offsets,
                    },
                )
            }
            2 | 3 => {
                let idx = ComplexGroupIndex::build_with_groups(tpl, drt, payload, n_vals)?;
                let pack_name = if drt == 2 {
                    "complex".to_string()
                } else {
                    "complex_spatial".to_string()
                };
                (
                    pack_name,
                    JumpInfoKind::Complex {
                        drt,
                        bpv: idx.bpv as u8,
                        missing_mgmt: idx.missing_mgmt,
                        ngroups: idx.ngroups,
                        n_vals: idx.n_vals,
                        ref_val: idx.ref_val,
                        bin_scale: idx.bin_scale,
                        dec_scale: idx.dec_scale,
                        order_spd: idx.order_spd as u8,
                        octets_extra: idx.octets_extra as u8,
                        extras: idx.extras,
                        bias: idx.bias,
                        hdr_bytes: idx.hdr_bytes,
                        group_starts: idx.group_starts,
                        group_bit_offsets: idx
                            .group_bit_offsets
                            .into_iter()
                            .map(|b| b as u64)
                            .collect(),
                        group_refs: idx.group_refs,
                        group_widths: idx.group_widths,
                    },
                )
            }
            _ => unreachable!(),
        };

        Ok(Some(Self {
            msg_index,
            msg_offset: sub.msg_offset as u64,
            msg_len: sub.msg_len as u64,
            packing,
            sec6_offset,
            sec6_len,
            sec7_payload_offset,
            sec7_payload_len,
            kind,
        }))
    }

    /// Number of coded values covered by this [`JumpInfo`].
    #[inline]
    pub fn n_vals(&self) -> usize {
        match &self.kind {
            JumpInfoKind::Ccsds { n_vals, .. } => *n_vals,
            JumpInfoKind::Complex { n_vals, .. } => *n_vals,
        }
    }

    /// Serialize this [`JumpInfo`] into compact deterministic JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        self.write_json_into(&mut out);
        out
    }

    fn write_json_into(&self, out: &mut String) {
        out.push_str("{\"version\":1,\"msg_index\":");
        let _ = write!(out, "{}", self.msg_index);
        let _ = write!(
            out,
            ",\"msg_offset\":{},\"msg_len\":{},\"packing\":",
            self.msg_offset, self.msg_len
        );
        push_json_string(out, &self.packing);
        match (self.sec6_offset, self.sec6_len) {
            (Some(off), Some(len)) => {
                let _ = write!(out, ",\"sec6_offset\":{off},\"sec6_len\":{len}");
            }
            _ => {
                out.push_str(",\"sec6_offset\":null,\"sec6_len\":null");
            }
        }
        let _ = write!(
            out,
            ",\"sec7_payload_offset\":{},\"sec7_payload_len\":{}",
            self.sec7_payload_offset, self.sec7_payload_len
        );

        match &self.kind {
            JumpInfoKind::Ccsds {
                flags,
                bpv,
                block_size,
                rsi,
                block_samples,
                rsi_samples,
                n_vals,
                ref_val,
                bin_scale,
                dec_scale,
                rsi_bit_offsets,
            } => {
                let _ = write!(
                    out,
                    ",\"kind\":\"ccsds\",\"flags\":{flags},\"bpv\":{bpv},\"block_size\":{block_size},\
                     \"rsi\":{rsi},\"block_samples\":{block_samples},\"rsi_samples\":{rsi_samples},\
                     \"n_vals\":{n_vals},\"ref_val\":{ref_val:?},\"bin_scale\":{bin_scale:?},\
                     \"dec_scale\":{dec_scale:?},\"rsi_bit_offsets\":["
                );
                for (i, &off) in rsi_bit_offsets.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if off == u64::MAX {
                        out.push_str("null");
                    } else {
                        let _ = write!(out, "{off}");
                    }
                }
                out.push(']');
            }
            JumpInfoKind::Complex {
                drt,
                bpv,
                missing_mgmt,
                ngroups,
                n_vals,
                ref_val,
                bin_scale,
                dec_scale,
                order_spd,
                octets_extra,
                extras,
                bias,
                hdr_bytes,
                group_starts,
                group_bit_offsets,
                group_refs,
                group_widths,
            } => {
                let _ = write!(
                    out,
                    ",\"kind\":\"complex\",\"drt\":{drt},\"bpv\":{bpv},\"missing_mgmt\":{missing_mgmt},\
                     \"ngroups\":{ngroups},\"n_vals\":{n_vals},\"ref_val\":{ref_val:?},\
                     \"bin_scale\":{bin_scale:?},\"dec_scale\":{dec_scale:?},\
                     \"order_spd\":{order_spd},\"octets_extra\":{octets_extra},\
                     \"extras\":[{},{}],\"bias\":{bias},\"hdr_bytes\":{hdr_bytes}",
                    extras[0], extras[1]
                );
                out.push_str(",\"group_starts\":[");
                for (i, &v) in group_starts.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{v}");
                }
                out.push_str("],\"group_bit_offsets\":[");
                for (i, &v) in group_bit_offsets.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{v}");
                }
                out.push_str("],\"group_refs\":[");
                for (i, &v) in group_refs.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{v}");
                }
                out.push_str("],\"group_widths\":[");
                for (i, &v) in group_widths.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{v}");
                }
                out.push(']');
            }
        }
        out.push('}');
    }

    /// Deserialize a single [`JumpInfo`] from JSON.
    pub fn from_json(text: &str) -> Result<Self, DecodeError> {
        let val = parse_json_value(text).map_err(|e| DecodeError::InvalidData {
            msg: format!("invalid JumpInfo JSON: {e}"),
        })?;
        Self::from_json_val(&val)
    }

    /// Serialize a slice of [`JumpInfo`] entries as an explicit sidecar JSON document.
    pub fn sidecar_to_json(entries: &[JumpInfo]) -> String {
        let mut out = String::with_capacity(64 + entries.len() * 256);
        out.push_str("{\"version\":1,\"format\":\"gribx-jump-info\",\"entries\":[");
        for (i, ji) in entries.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            ji.write_json_into(&mut out);
        }
        out.push_str("]}");
        out
    }

    /// Parse [`JumpInfo`] entries from a single object JSON, array JSON, explicit sidecar JSON,
    /// or Kerchunk/VirtualiZarr JSON containing a top-level `"jump_info"` map.
    pub fn sidecar_from_json(text: &str) -> Result<Vec<(Option<String>, JumpInfo)>, DecodeError> {
        let val = parse_json_value(text).map_err(|e| DecodeError::InvalidData {
            msg: format!("invalid JumpInfo sidecar JSON: {e}"),
        })?;
        match &val {
            JsonVal::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push((None, Self::from_json_val(item)?));
                }
                Ok(out)
            }
            JsonVal::Object(pairs) => {
                if let Some((_, entries_val)) = pairs.iter().find(|(k, _)| k.as_ref() == "entries")
                {
                    let JsonVal::Array(items) = entries_val else {
                        return Err(DecodeError::InvalidData {
                            msg: "JumpInfo sidecar 'entries' must be an array".to_string(),
                        });
                    };
                    let mut out = Vec::with_capacity(items.len());
                    for item in items {
                        out.push((None, Self::from_json_val(item)?));
                    }
                    return Ok(out);
                }
                if let Some((_, ji_map)) = pairs.iter().find(|(k, _)| k.as_ref() == "jump_info") {
                    let JsonVal::Object(map_pairs) = ji_map else {
                        return Err(DecodeError::InvalidData {
                            msg: "Virtual references 'jump_info' must be an object".to_string(),
                        });
                    };
                    let mut out = Vec::with_capacity(map_pairs.len());
                    for (k, v) in map_pairs {
                        out.push((Some(k.as_ref().to_string()), Self::from_json_val(v)?));
                    }
                    return Ok(out);
                }
                Ok(vec![(None, Self::from_json_val(&val)?)])
            }
            _ => Err(DecodeError::InvalidData {
                msg: "expected JSON object or array for JumpInfo".to_string(),
            }),
        }
    }

    fn from_json_val(val: &JsonVal<'_>) -> Result<Self, DecodeError> {
        let JsonVal::Object(pairs) = val else {
            return Err(DecodeError::InvalidData {
                msg: "JumpInfo JSON must be an object".to_string(),
            });
        };
        let get = |name: &str| -> Option<&JsonVal<'_>> {
            pairs
                .iter()
                .find(|(k, _)| k.as_ref() == name)
                .map(|(_, v)| v)
        };
        let req_u64 = |name: &str| -> Result<u64, DecodeError> {
            get(name)
                .and_then(JsonVal::as_u64)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: format!("JumpInfo JSON missing or invalid u64 '{name}'"),
                })
        };
        let req_i64 = |name: &str| -> Result<i64, DecodeError> {
            get(name)
                .and_then(JsonVal::as_i64)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: format!("JumpInfo JSON missing or invalid i64 '{name}'"),
                })
        };
        let req_f64 = |name: &str| -> Result<f64, DecodeError> {
            get(name)
                .and_then(JsonVal::as_f64)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: format!("JumpInfo JSON missing or invalid f64 '{name}'"),
                })
        };

        let msg_index = get("msg_index").and_then(JsonVal::as_u64).unwrap_or(0) as usize;
        let msg_offset = get("msg_offset").and_then(JsonVal::as_u64).unwrap_or(0);
        let msg_len = get("msg_len").and_then(JsonVal::as_u64).unwrap_or(0);
        let packing = get("packing")
            .and_then(JsonVal::as_scalar_string)
            .map(|s| s.into_owned())
            .unwrap_or_default();
        let sec6_offset = get("sec6_offset").and_then(JsonVal::as_u64);
        let sec6_len = get("sec6_len").and_then(JsonVal::as_u64);
        let sec7_payload_offset = req_u64("sec7_payload_offset")?;
        let sec7_payload_len = req_u64("sec7_payload_len")?;
        let kind_str = get("kind")
            .and_then(JsonVal::as_scalar_string)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "JumpInfo JSON missing 'kind'".to_string(),
            })?;

        let kind = match kind_str.as_ref() {
            "ccsds" => {
                let flags = req_u64("flags")? as u8;
                let bpv = req_u64("bpv")? as u8;
                let block_size = req_u64("block_size")? as u16;
                let rsi = req_u64("rsi")? as u16;
                let block_samples = req_u64("block_samples")? as usize;
                let rsi_samples = req_u64("rsi_samples")? as usize;
                let n_vals = req_u64("n_vals")? as usize;
                let ref_val = req_f64("ref_val")?;
                let bin_scale = req_f64("bin_scale")?;
                let dec_scale = req_f64("dec_scale")?;
                let JsonVal::Array(arr) =
                    get("rsi_bit_offsets").ok_or_else(|| DecodeError::InvalidData {
                        msg: "JumpInfo CCSDS missing 'rsi_bit_offsets'".to_string(),
                    })?
                else {
                    return Err(DecodeError::InvalidData {
                        msg: "JumpInfo 'rsi_bit_offsets' must be an array".to_string(),
                    });
                };
                let mut rsi_bit_offsets = Vec::with_capacity(arr.len());
                for item in arr {
                    match item {
                        JsonVal::Null => rsi_bit_offsets.push(u64::MAX),
                        other => {
                            let v = other.as_u64().ok_or_else(|| DecodeError::InvalidData {
                                msg: "invalid entry in 'rsi_bit_offsets'".to_string(),
                            })?;
                            rsi_bit_offsets.push(v);
                        }
                    }
                }
                JumpInfoKind::Ccsds {
                    flags,
                    bpv,
                    block_size,
                    rsi,
                    block_samples,
                    rsi_samples,
                    n_vals,
                    ref_val,
                    bin_scale,
                    dec_scale,
                    rsi_bit_offsets,
                }
            }
            "complex" => {
                let drt = req_u64("drt")? as u16;
                let bpv = req_u64("bpv")? as u8;
                let missing_mgmt = req_u64("missing_mgmt")? as u8;
                let ngroups = req_u64("ngroups")? as usize;
                let n_vals = req_u64("n_vals")? as usize;
                let ref_val = req_f64("ref_val")?;
                let bin_scale = req_f64("bin_scale")?;
                let dec_scale = req_f64("dec_scale")?;
                let order_spd = req_u64("order_spd")? as u8;
                let octets_extra = req_u64("octets_extra")? as u8;
                let bias = req_i64("bias")?;
                let hdr_bytes = req_u64("hdr_bytes")? as usize;
                let JsonVal::Array(ex_arr) =
                    get("extras").ok_or_else(|| DecodeError::InvalidData {
                        msg: "JumpInfo Complex missing 'extras'".to_string(),
                    })?
                else {
                    return Err(DecodeError::InvalidData {
                        msg: "JumpInfo 'extras' must be an array".to_string(),
                    });
                };
                if ex_arr.len() != 2 {
                    return Err(DecodeError::InvalidData {
                        msg: "JumpInfo 'extras' must have 2 elements".to_string(),
                    });
                }
                let extras = [
                    ex_arr[0].as_i64().unwrap_or(0),
                    ex_arr[1].as_i64().unwrap_or(0),
                ];

                let parse_usize_vec = |name: &str| -> Result<Vec<usize>, DecodeError> {
                    let JsonVal::Array(arr) =
                        get(name).ok_or_else(|| DecodeError::InvalidData {
                            msg: format!("JumpInfo Complex missing '{name}'"),
                        })?
                    else {
                        return Err(DecodeError::InvalidData {
                            msg: format!("JumpInfo '{name}' must be an array"),
                        });
                    };
                    arr.iter()
                        .map(|v| {
                            v.as_u64()
                                .map(|n| n as usize)
                                .ok_or_else(|| DecodeError::InvalidData {
                                    msg: format!("invalid u64 in '{name}'"),
                                })
                        })
                        .collect()
                };
                let parse_u64_vec = |name: &str| -> Result<Vec<u64>, DecodeError> {
                    let JsonVal::Array(arr) =
                        get(name).ok_or_else(|| DecodeError::InvalidData {
                            msg: format!("JumpInfo Complex missing '{name}'"),
                        })?
                    else {
                        return Err(DecodeError::InvalidData {
                            msg: format!("JumpInfo '{name}' must be an array"),
                        });
                    };
                    arr.iter()
                        .map(|v| {
                            v.as_u64().ok_or_else(|| DecodeError::InvalidData {
                                msg: format!("invalid u64 in '{name}'"),
                            })
                        })
                        .collect()
                };
                let parse_i64_vec = |name: &str| -> Result<Vec<i64>, DecodeError> {
                    let JsonVal::Array(arr) =
                        get(name).ok_or_else(|| DecodeError::InvalidData {
                            msg: format!("JumpInfo Complex missing '{name}'"),
                        })?
                    else {
                        return Err(DecodeError::InvalidData {
                            msg: format!("JumpInfo '{name}' must be an array"),
                        });
                    };
                    arr.iter()
                        .map(|v| {
                            v.as_i64().ok_or_else(|| DecodeError::InvalidData {
                                msg: format!("invalid i64 in '{name}'"),
                            })
                        })
                        .collect()
                };
                let parse_u16_vec = |name: &str| -> Result<Vec<u16>, DecodeError> {
                    let JsonVal::Array(arr) =
                        get(name).ok_or_else(|| DecodeError::InvalidData {
                            msg: format!("JumpInfo Complex missing '{name}'"),
                        })?
                    else {
                        return Err(DecodeError::InvalidData {
                            msg: format!("JumpInfo '{name}' must be an array"),
                        });
                    };
                    arr.iter()
                        .map(|v| {
                            v.as_u64()
                                .map(|n| n as u16)
                                .ok_or_else(|| DecodeError::InvalidData {
                                    msg: format!("invalid u16 in '{name}'"),
                                })
                        })
                        .collect()
                };

                JumpInfoKind::Complex {
                    drt,
                    bpv,
                    missing_mgmt,
                    ngroups,
                    n_vals,
                    ref_val,
                    bin_scale,
                    dec_scale,
                    order_spd,
                    octets_extra,
                    extras,
                    bias,
                    hdr_bytes,
                    group_starts: parse_usize_vec("group_starts")?,
                    group_bit_offsets: parse_u64_vec("group_bit_offsets")?,
                    group_refs: parse_i64_vec("group_refs")?,
                    group_widths: parse_u16_vec("group_widths")?,
                }
            }
            other => {
                return Err(DecodeError::InvalidData {
                    msg: format!("unsupported JumpInfo kind '{other}'"),
                });
            }
        };

        Ok(Self {
            msg_index,
            msg_offset,
            msg_len,
            packing,
            sec6_offset,
            sec6_len,
            sec7_payload_offset,
            sec7_payload_len,
            kind,
        })
    }

    /// Plan coalesced Section 7 [`SubmessageByteRange`] spans for `phys_ranges` using this
    /// [`JumpInfo`] (and optional Section 6 `bmp`).
    pub fn plan_byte_ranges(
        &self,
        bmp: Option<&BitmapRef<'_>>,
        n_points: usize,
        phys_ranges: &[RangeSpec],
        max_gap_bytes: u64,
        max_chunk_bytes: u64,
    ) -> Result<Vec<SubmessageByteRange>, DecodeError> {
        let coded_ranges = map_phys_to_coded(bmp, n_points, phys_ranges)?;
        if coded_ranges.is_empty() {
            return Ok(Vec::new());
        }

        let mut raw_spans: Vec<(usize, usize, usize, usize)> = Vec::new();
        match &self.kind {
            JumpInfoKind::Ccsds {
                bpv,
                rsi_samples,
                n_vals,
                rsi_bit_offsets,
                ..
            } => {
                if *bpv == 0 || *n_vals == 0 || self.sec7_payload_len == 0 || *rsi_samples == 0 {
                    return Ok(Vec::new());
                }
                let num_rsis = rsi_bit_offsets.len().max(1);
                let mut anchors: Vec<usize> = Vec::new();
                for &r in &coded_ranges {
                    if r.len == 0 {
                        continue;
                    }
                    let end = (r.start + r.len).min(*n_vals);
                    if end <= r.start {
                        continue;
                    }
                    let r_first = r.start / *rsi_samples;
                    let r_last = (end - 1) / *rsi_samples;
                    for rsi_idx in r_first..=r_last {
                        let mut anchor = rsi_idx.min(num_rsis - 1);
                        while anchor > 0 && rsi_bit_offsets[anchor] == u64::MAX {
                            anchor -= 1;
                        }
                        anchors.push(anchor);
                    }
                }
                anchors.sort_unstable();
                anchors.dedup();

                for anchor_rsi in anchors {
                    let start_bit = rsi_bit_offsets[anchor_rsi] as usize;
                    let mut end_rsi = anchor_rsi + 1;
                    while end_rsi < num_rsis && rsi_bit_offsets[end_rsi] == u64::MAX {
                        end_rsi += 1;
                    }
                    let end_bit = if end_rsi < num_rsis {
                        rsi_bit_offsets[end_rsi] as usize
                    } else {
                        (self.sec7_payload_len as usize) * 8
                    };
                    let byte_start = start_bit >> 3;
                    let byte_end = end_bit.div_ceil(8).min(self.sec7_payload_len as usize);
                    if byte_end > byte_start {
                        let s0 = anchor_rsi * *rsi_samples;
                        let s1 = (end_rsi * *rsi_samples).min(*n_vals);
                        raw_spans.push((5 + byte_start, byte_end - byte_start, s0, s1 - s0));
                    }
                }
            }
            JumpInfoKind::Complex {
                ngroups,
                n_vals,
                order_spd,
                hdr_bytes,
                group_starts,
                group_bit_offsets,
                group_widths,
                ..
            } => {
                if *ngroups == 0 || *n_vals == 0 || self.sec7_payload_len == 0 {
                    return Ok(Vec::new());
                }
                if *order_spd > 0 {
                    let max_end = coded_ranges
                        .iter()
                        .map(|r| r.start + r.len)
                        .max()
                        .unwrap_or(0)
                        .min(*n_vals);
                    if max_end == 0 {
                        return Ok(Vec::new());
                    }
                    let g_last = group_starts
                        .partition_point(|&s| s <= max_end - 1)
                        .saturating_sub(1)
                        .min(*ngroups - 1);
                    let take = max_end - group_starts[g_last];
                    let end_bit =
                        group_bit_offsets[g_last] + (take as u64) * (group_widths[g_last] as u64);
                    let byte_end = (*hdr_bytes + end_bit.div_ceil(8) as usize)
                        .min(self.sec7_payload_len as usize);
                    let byte_start = (*hdr_bytes).min(byte_end);
                    if byte_end > byte_start {
                        raw_spans.push((5 + byte_start, byte_end - byte_start, 0, max_end));
                    }
                } else {
                    for &r in &coded_ranges {
                        if r.len == 0 {
                            continue;
                        }
                        let req_end = r.start + r.len;
                        let mut g = group_starts
                            .partition_point(|&s| s <= r.start)
                            .saturating_sub(1);
                        while g < *ngroups && group_starts[g] < req_end {
                            let gs = group_starts[g];
                            let ge = group_starts[g + 1];
                            let ov_start = gs.max(r.start);
                            let ov_end = ge.min(req_end);
                            if ov_start < ov_end {
                                let gw = group_widths[g] as u64;
                                if gw > 0 {
                                    let bit_start =
                                        group_bit_offsets[g] + ((ov_start - gs) as u64) * gw;
                                    let bit_end = bit_start + ((ov_end - ov_start) as u64) * gw;
                                    let byte_start = *hdr_bytes + (bit_start >> 3) as usize;
                                    let byte_end = (*hdr_bytes + bit_end.div_ceil(8) as usize)
                                        .min(self.sec7_payload_len as usize);
                                    if byte_end > byte_start {
                                        raw_spans.push((
                                            5 + byte_start,
                                            byte_end - byte_start,
                                            ov_start,
                                            ov_end - ov_start,
                                        ));
                                    }
                                }
                            }
                            g += 1;
                        }
                    }
                }
            }
        }

        if raw_spans.is_empty() {
            return Ok(Vec::new());
        }

        let spans: Vec<ByteSpan> = raw_spans
            .iter()
            .enumerate()
            .map(|(id, &(sec7_off, byte_len, _, _))| ByteSpan {
                id,
                offset: sec7_off as u64,
                length: byte_len as u64,
            })
            .collect();
        let coalesced = coalesce_byte_ranges(&spans, max_gap_bytes, max_chunk_bytes);
        let mut out = Vec::with_capacity(coalesced.len());
        for cr in coalesced {
            let mut min_pt = usize::MAX;
            let mut max_pt = 0usize;
            for item in &cr.items {
                let (_, _, s, c) = raw_spans[item.id];
                min_pt = min_pt.min(s);
                max_pt = max_pt.max(s + c);
            }
            out.push(SubmessageByteRange {
                section7_rel_offset: cr.start as usize,
                byte_len: cr.byte_len() as usize,
                start_point: if min_pt == usize::MAX { 0 } else { min_pt },
                point_count: max_pt.saturating_sub(min_pt),
            });
        }
        Ok(out)
    }

    /// Decode logical `ranges` using ONLY fetched [`SubmessageByteRange`] Section 7 slices,
    /// optional Section 6 `bmp`, and this [`JumpInfo`].
    #[allow(clippy::too_many_arguments)]
    pub fn decode_sliced(
        &self,
        bmp: Option<&BitmapRef<'_>>,
        grid: &GridInfo,
        opts: DecodeOptions,
        slices: &[(SubmessageByteRange, &[u8])],
        ranges: &[RangeSpec],
        out: &mut OutputSlice<'_>,
    ) -> Result<(), DecodeError> {
        let n_points = grid.number_of_points;
        let total_req = validate_ranges(ranges, n_points, out.len())?;
        if total_req == 0 {
            return Ok(());
        }
        let segs = expand_logical_ranges(ranges, grid, opts.apply_alternative_row_scan);

        if let Some(b) = bmp {
            let bmp_idx = BitmapJumpIndex::from_bitmap(b, n_points)?;
            return decode_segs_with_bitmap(
                &segs,
                b,
                &bmp_idx,
                opts.missing_value,
                out,
                |coded_ranges, coded_out| {
                    self.decode_coded_slices(coded_ranges, slices, opts.missing_value, coded_out)
                },
            );
        }

        let phys_ranges: Vec<RangeSpec> = segs
            .iter()
            .map(|s| RangeSpec {
                start: s.phys_start,
                len: s.len,
            })
            .collect();
        self.decode_coded_slices(&phys_ranges, slices, opts.missing_value, out)?;
        apply_segment_reversals(&segs, out);
        Ok(())
    }

    fn decode_coded_slices(
        &self,
        coded_ranges: &[RangeSpec],
        slices: &[(SubmessageByteRange, &[u8])],
        missing_value: f64,
        out: &mut OutputSlice<'_>,
    ) -> Result<(), DecodeError> {
        let total_req = validate_ranges(coded_ranges, self.n_vals(), out.len())?;
        if total_req == 0 {
            return Ok(());
        }

        match &self.kind {
            JumpInfoKind::Ccsds {
                flags,
                bpv,
                block_size,
                rsi,
                rsi_samples,
                n_vals,
                ref_val,
                bin_scale,
                dec_scale,
                rsi_bit_offsets,
                ..
            } => {
                if *bpv == 0 || *n_vals == 0 || self.sec7_payload_len == 0 {
                    fill_prefix(out, total_req, *ref_val);
                    return Ok(());
                }
                let nbytes = match *bpv {
                    1..=8 => 1usize,
                    9..=16 => 2usize,
                    17..=32 => 4usize,
                    other => {
                        return Err(DecodeError::InvalidData {
                            msg: format!("invalid CCSDS bitsPerValue {other}"),
                        });
                    }
                };
                let num_rsis = rsi_bit_offsets.len().max(1);
                let mut needed_rsis: Vec<usize> = Vec::with_capacity(coded_ranges.len() * 2);
                let mut req_intervals: Vec<(usize, usize, usize)> =
                    Vec::with_capacity(coded_ranges.len());
                let mut cur_out = 0usize;
                let mut is_disjoint_sorted = true;
                let mut prev_end = 0usize;

                for &r in coded_ranges {
                    if r.len > 0 {
                        let end = r.start + r.len;
                        if r.start < prev_end {
                            is_disjoint_sorted = false;
                        }
                        prev_end = end;
                        req_intervals.push((r.start, end, cur_out));
                        let r_first = r.start / *rsi_samples;
                        let r_last = (end - 1) / *rsi_samples;
                        for rsi_idx in r_first..=r_last {
                            let mut anchor = rsi_idx.min(num_rsis - 1);
                            while anchor > 0 && rsi_bit_offsets[anchor] == u64::MAX {
                                anchor -= 1;
                            }
                            if needed_rsis.last().copied() != Some(anchor) {
                                needed_rsis.push(anchor);
                            }
                        }
                    }
                    cur_out += r.len;
                }
                if !is_disjoint_sorted {
                    needed_rsis.sort_unstable();
                    needed_rsis.dedup();
                    req_intervals.sort_unstable_by_key(|x| x.0);
                    is_disjoint_sorted = req_intervals.windows(2).all(|w| w[0].1 <= w[1].0);
                }

                let mut aec_flags = flags_from_grib2_ccsds_flags(*flags);
                aec_flags.remove(AecFlags::DATA_3BYTE);
                aec_flags.insert(AecFlags::MSB);
                let aec_params = AecParams::new(*bpv, *block_size as u32, *rsi as u32, aec_flags);

                let mut shift_buf = Vec::new();
                let mut decoded_bytes = Vec::new();

                for &anchor_rsi in &needed_rsis {
                    let start_bit = rsi_bit_offsets[anchor_rsi] as usize;
                    let mut end_rsi = anchor_rsi + 1;
                    while end_rsi < num_rsis && rsi_bit_offsets[end_rsi] == u64::MAX {
                        end_rsi += 1;
                    }
                    let end_bit = if end_rsi < num_rsis {
                        rsi_bit_offsets[end_rsi] as usize
                    } else {
                        (self.sec7_payload_len as usize) * 8
                    };
                    let rsi_start_sample = anchor_rsi * *rsi_samples;
                    let rsi_end_sample = (end_rsi * *rsi_samples).min(*n_vals);
                    let count = rsi_end_sample - rsi_start_sample;

                    let byte_start = start_bit >> 3;
                    let byte_end = end_bit.div_ceil(8).min(self.sec7_payload_len as usize);
                    let raw_span = find_covering_sec7_bytes(
                        slices,
                        5 + byte_start,
                        byte_end.saturating_sub(byte_start),
                    )?;

                    let bit_shift = (start_bit & 7) as u32;
                    let rsi_slice: &[u8] = if bit_shift == 0 {
                        raw_span
                    } else {
                        let shifted_len = end_bit.saturating_sub(start_bit).div_ceil(8);
                        if shift_buf.len() < shifted_len {
                            shift_buf.resize(shifted_len, 0);
                        }
                        let sb = &mut shift_buf[..shifted_len];
                        for (i, dst) in sb.iter_mut().enumerate() {
                            let b0 = raw_span.get(i).copied().unwrap_or(0);
                            let b1 = raw_span.get(i + 1).copied().unwrap_or(0);
                            *dst = (b0 << bit_shift) | (b1 >> (8 - bit_shift));
                        }
                        sb
                    };

                    let dec_len = count * nbytes;
                    if decoded_bytes.len() < dec_len {
                        decoded_bytes.resize(dec_len, 0);
                    }
                    let dec_buf = &mut decoded_bytes[..dec_len];
                    aec_decode_into(rsi_slice, aec_params, count, dec_buf).map_err(|e| {
                        DecodeError::InvalidData {
                            msg: format!("CCSDS/AEC RSI {anchor_rsi} sliced decode error: {e}"),
                        }
                    })?;

                    let start_pos = if is_disjoint_sorted {
                        req_intervals.partition_point(|&(_, re, _)| re <= rsi_start_sample)
                    } else {
                        0
                    };
                    for &(rs, re, out_off) in &req_intervals[start_pos..] {
                        if rs >= rsi_end_sample {
                            break;
                        }
                        let ov_start = rs.max(rsi_start_sample);
                        let ov_end = re.min(rsi_end_sample);
                        if ov_start >= ov_end {
                            continue;
                        }
                        let local_start = ov_start - rsi_start_sample;
                        let local_end = ov_end - rsi_start_sample;
                        let dst_start = out_off + (ov_start - rs);
                        write_scaled_ccsds_slice(
                            &dec_buf[local_start * nbytes..local_end * nbytes],
                            nbytes,
                            *ref_val,
                            *bin_scale,
                            *dec_scale,
                            dst_start,
                            out,
                        );
                    }
                }
                Ok(())
            }
            JumpInfoKind::Complex {
                bpv,
                missing_mgmt,
                ngroups,
                n_vals,
                ref_val,
                bin_scale,
                dec_scale,
                order_spd,
                extras,
                bias,
                hdr_bytes,
                group_starts,
                group_bit_offsets,
                group_refs,
                group_widths,
                ..
            } => {
                if *ngroups == 0 {
                    fill_prefix(out, total_req, *ref_val);
                    return Ok(());
                }
                let check_sentinel = *missing_mgmt != 0;
                if *order_spd == 0 {
                    let total_coded = *group_starts.last().unwrap_or(&0);
                    let mut out_off = 0usize;
                    for &req in coded_ranges {
                        if req.len == 0 {
                            continue;
                        }
                        let req_end = req.start + req.len;
                        if req.start >= total_coded {
                            for slot_i in 0..req.len {
                                let v = scale_i64_sample(
                                    0,
                                    check_sentinel,
                                    *ref_val,
                                    *bin_scale,
                                    *dec_scale,
                                    missing_value,
                                );
                                out.set(out_off + slot_i, v);
                            }
                            out_off += req.len;
                            continue;
                        }
                        let mut g = group_starts
                            .partition_point(|&s| s <= req.start)
                            .saturating_sub(1);
                        let mut written = 0usize;
                        while g < *ngroups && group_starts[g] < req_end {
                            let gs = group_starts[g];
                            let ge = group_starts[g + 1];
                            let ov_start = gs.max(req.start);
                            let ov_end = ge.min(req_end);
                            if ov_start < ov_end {
                                let gw = group_widths[g] as usize;
                                let gref = group_refs[g];
                                let cnt = ov_end - ov_start;
                                let base_out = out_off + (ov_start - req.start);
                                if gw == 0 {
                                    let xv = decode_complex_raw_sample(
                                        0,
                                        gref,
                                        *bpv as usize,
                                        0,
                                        *missing_mgmt,
                                    );
                                    let v = scale_i64_sample(
                                        xv,
                                        check_sentinel,
                                        *ref_val,
                                        *bin_scale,
                                        *dec_scale,
                                        missing_value,
                                    );
                                    for i in 0..cnt {
                                        out.set(base_out + i, v);
                                    }
                                } else {
                                    let bit_start = group_bit_offsets[g]
                                        + ((ov_start - gs) as u64) * (gw as u64);
                                    let bit_end = bit_start + (cnt as u64) * (gw as u64);
                                    let byte_start = *hdr_bytes + (bit_start >> 3) as usize;
                                    let byte_end = (*hdr_bytes + bit_end.div_ceil(8) as usize)
                                        .min(self.sec7_payload_len as usize);
                                    let raw_span = find_covering_sec7_bytes(
                                        slices,
                                        5 + byte_start,
                                        byte_end.saturating_sub(byte_start),
                                    )?;
                                    let mut local_bit = (bit_start & 7) as usize;
                                    for i in 0..cnt {
                                        let raw = read_bits_unchecked(raw_span, local_bit, gw);
                                        local_bit += gw;
                                        let xv = decode_complex_raw_sample(
                                            raw,
                                            gref,
                                            *bpv as usize,
                                            gw,
                                            *missing_mgmt,
                                        );
                                        let v = scale_i64_sample(
                                            xv,
                                            check_sentinel,
                                            *ref_val,
                                            *bin_scale,
                                            *dec_scale,
                                            missing_value,
                                        );
                                        out.set(base_out + i, v);
                                    }
                                }
                                written += cnt;
                            }
                            g += 1;
                        }
                        while written < req.len {
                            let v = scale_i64_sample(
                                0,
                                check_sentinel,
                                *ref_val,
                                *bin_scale,
                                *dec_scale,
                                missing_value,
                            );
                            out.set(out_off + written, v);
                            written += 1;
                        }
                        out_off += req.len;
                    }
                    return Ok(());
                }

                // Complex Spatial Differencing (5.3): stream prefix from group 0 up to max_end.
                #[derive(Clone, Copy)]
                struct TargetInterval {
                    start: usize,
                    end: usize,
                    out_off: usize,
                }
                let mut intervals: Vec<TargetInterval> = Vec::with_capacity(coded_ranges.len());
                let mut cur_out = 0usize;
                let mut max_end = 0usize;
                for &r in coded_ranges {
                    if r.len > 0 {
                        let end = r.start + r.len;
                        intervals.push(TargetInterval {
                            start: r.start,
                            end,
                            out_off: cur_out,
                        });
                        max_end = max_end.max(end);
                    }
                    cur_out += r.len;
                }
                if max_end == 0 {
                    return Ok(());
                }
                intervals.sort_unstable_by_key(|t| t.start);

                let g_last = group_starts
                    .partition_point(|&s| s <= max_end - 1)
                    .saturating_sub(1)
                    .min(*ngroups - 1);
                let take_last = max_end - group_starts[g_last];
                let end_bit =
                    group_bit_offsets[g_last] + (take_last as u64) * (group_widths[g_last] as u64);
                let byte_end =
                    (*hdr_bytes + end_bit.div_ceil(8) as usize).min(self.sec7_payload_len as usize);
                let need_bytes = byte_end.saturating_sub(*hdr_bytes);
                let buf_vals = if need_bytes == 0 {
                    &[][..]
                } else {
                    find_covering_sec7_bytes(slices, 5 + *hdr_bytes, need_bytes)?
                };
                let buf_vals_bits = buf_vals.len() * 8;

                let mut seen_non_missing = 0usize;
                let mut penultimate = extras[0];
                let mut last = if *order_spd == 1 {
                    extras[0]
                } else {
                    extras[1]
                };
                let mut sample_idx = 0usize;
                let mut active_lo = 0usize;
                let mut next_req_start = intervals[0].start;
                let mut val_bit_pos = 0usize;

                for g in 0..*ngroups {
                    if sample_idx >= max_end {
                        break;
                    }
                    let gref = group_refs[g];
                    let gw = group_widths[g] as usize;
                    let nvals_per_group = group_starts[g + 1] - group_starts[g];
                    let group_take = nvals_per_group.min(max_end - sample_idx);
                    if gw > 0 && val_bit_pos + group_take * gw > buf_vals_bits {
                        return Err(DecodeError::Truncated {
                            offset: val_bit_pos / 8,
                            msg: "sliced 5.3 stream shorter than expected bit span",
                        });
                    }
                    for _ in 0..group_take {
                        let raw = if gw == 0 {
                            0
                        } else {
                            let v = read_bits_unchecked(buf_vals, val_bit_pos, gw);
                            val_bit_pos += gw;
                            v
                        };
                        let raw_val =
                            decode_complex_raw_sample(raw, gref, *bpv as usize, gw, *missing_mgmt);
                        let xv = if check_sentinel && raw_val == i64::MAX {
                            i64::MAX
                        } else if *order_spd == 1 {
                            if seen_non_missing == 0 {
                                seen_non_missing = 1;
                                last = extras[0];
                                extras[0]
                            } else {
                                last = raw_val.wrapping_add(last).wrapping_add(*bias);
                                last
                            }
                        } else if seen_non_missing == 0 {
                            seen_non_missing = 1;
                            penultimate = extras[0];
                            extras[0]
                        } else if seen_non_missing == 1 {
                            seen_non_missing = 2;
                            last = extras[1];
                            extras[1]
                        } else {
                            let next_v = raw_val
                                .wrapping_add(*bias)
                                .wrapping_add(last)
                                .wrapping_add(last)
                                .wrapping_sub(penultimate);
                            penultimate = last;
                            last = next_v;
                            next_v
                        };

                        if sample_idx >= next_req_start {
                            while active_lo < intervals.len()
                                && intervals[active_lo].end <= sample_idx
                            {
                                active_lo += 1;
                            }
                            if active_lo < intervals.len()
                                && intervals[active_lo].start <= sample_idx
                            {
                                let scaled = scale_i64_sample(
                                    xv,
                                    check_sentinel,
                                    *ref_val,
                                    *bin_scale,
                                    *dec_scale,
                                    missing_value,
                                );
                                for iv in &intervals[active_lo..] {
                                    if iv.start > sample_idx {
                                        break;
                                    }
                                    if sample_idx < iv.end {
                                        out.set(iv.out_off + (sample_idx - iv.start), scaled);
                                    }
                                }
                                next_req_start = intervals[active_lo].start;
                            } else {
                                next_req_start =
                                    intervals.get(active_lo).map_or(usize::MAX, |iv| iv.start);
                            }
                        }
                        sample_idx += 1;
                    }
                }
                while sample_idx < *n_vals && sample_idx < max_end {
                    let scaled = scale_i64_sample(
                        0,
                        check_sentinel,
                        *ref_val,
                        *bin_scale,
                        *dec_scale,
                        missing_value,
                    );
                    while active_lo < intervals.len() && intervals[active_lo].end <= sample_idx {
                        active_lo += 1;
                    }
                    for iv in &intervals[active_lo..] {
                        if iv.start > sample_idx {
                            break;
                        }
                        if sample_idx < iv.end {
                            out.set(iv.out_off + (sample_idx - iv.start), scaled);
                        }
                    }
                    sample_idx += 1;
                }
                Ok(())
            }
        }
    }
}

fn find_covering_sec7_bytes<'a>(
    slices: &'a [(SubmessageByteRange, &'a [u8])],
    sec7_rel_offset: usize,
    need_len: usize,
) -> Result<&'a [u8], DecodeError> {
    if need_len == 0 {
        return Ok(&[]);
    }
    let need_end = sec7_rel_offset + need_len;
    for &(br, chunk) in slices {
        let br_end = br.section7_rel_offset + br.byte_len;
        if br.section7_rel_offset <= sec7_rel_offset && need_end <= br_end {
            let local_start = sec7_rel_offset - br.section7_rel_offset;
            let local_end = local_start + need_len;
            if chunk.len() < local_end {
                return Err(DecodeError::Truncated {
                    offset: chunk.len(),
                    msg: "fetched Section 7 slice shorter than SubmessageByteRange.byte_len",
                });
            }
            return Ok(&chunk[local_start..local_end]);
        }
    }
    Err(DecodeError::InvalidData {
        msg: format!("no fetched Section 7 slice covers byte span [{sec7_rel_offset}..{need_end})"),
    })
}

fn map_phys_to_coded(
    bmp: Option<&BitmapRef<'_>>,
    n_points: usize,
    phys_ranges: &[RangeSpec],
) -> Result<Vec<RangeSpec>, DecodeError> {
    let mut non_empty = Vec::with_capacity(phys_ranges.len());
    for &r in phys_ranges {
        if r.start.saturating_add(r.len) > n_points {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "range [{}..{}) exceeds grid numberOfPoints {n_points}",
                    r.start,
                    r.start.saturating_add(r.len)
                ),
            });
        }
        if r.len > 0 {
            non_empty.push(r);
        }
    }
    if non_empty.is_empty() {
        return Ok(Vec::new());
    }
    let Some(b) = bmp else {
        return Ok(non_empty);
    };
    let bmp_idx = BitmapJumpIndex::from_bitmap(b, n_points)?;
    let mut out = Vec::with_capacity(non_empty.len());
    for r in non_empty {
        let c_start = bmp_idx.rank(b, r.start);
        let c_end = bmp_idx.rank(b, r.start + r.len);
        if c_end > c_start {
            out.push(RangeSpec {
                start: c_start,
                len: c_end - c_start,
            });
        }
    }
    Ok(out)
}

/// Partially decode logical `ranges` of one GRIB1/GRIB2 submessage from ANY [`ByteRangeSource`]
/// (`&[u8]`, unmapped [`crate::PositionedFileSource`], [`crate::ChunkedRangeSource`], or
/// [`crate::RemoteRangeSource`]) and return lightweight [`JumpStats`].
pub fn jump_decode_from_source<S: ByteRangeSource + ?Sized>(
    source: &S,
    msg_offset: u64,
    sub_index: u32,
    opts: DecodeOptions,
    jump_info: Option<&JumpInfo>,
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<JumpStats, DecodeError> {
    let counter = CountingRangeSource::new(source);
    let mut head = [0u8; 16];
    counter.read_exact_at(msg_offset, &mut head)?;
    if &head[0..4] != b"GRIB" {
        return Err(DecodeError::InvalidData {
            msg: format!("missing GRIB magic at offset {msg_offset}"),
        });
    }
    let edition = head[7];
    match edition {
        1 => jump_decode_grib1_from_source(&counter, msg_offset, &head, opts, ranges, out),
        2 => jump_decode_grib2_from_source(
            &counter, msg_offset, sub_index, &head, opts, jump_info, ranges, out,
        ),
        other => Err(DecodeError::InvalidData {
            msg: format!("unsupported GRIB edition {other}"),
        }),
    }
}

fn jump_decode_grib1_from_source<S: ByteRangeSource + ?Sized>(
    counter: &CountingRangeSource<'_, S>,
    msg_offset: u64,
    head16: &[u8; 16],
    opts: DecodeOptions,
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<JumpStats, DecodeError> {
    let raw_tlen = u24_be(&head16[4..7]) as usize;
    let mut cursor = msg_offset + 8;
    let mut s1_hdr = [0u8; 8];
    counter.read_exact_at(cursor, &mut s1_hdr)?;
    let sec1_len = u24_be(&s1_hdr[0..3]);
    let sec1 = counter.read_range(cursor, sec1_len)?;
    let flags = sec1[7];
    let has_sec2 = (flags & 0x80) != 0;
    let has_sec3 = (flags & 0x40) != 0;
    cursor += sec1_len as u64;

    let mut sec2_bytes = Vec::new();
    if has_sec2 {
        let mut h = [0u8; 3];
        counter.read_exact_at(cursor, &mut h)?;
        let len2 = u24_be(&h);
        sec2_bytes = counter.read_range(cursor, len2)?;
        cursor += len2 as u64;
    }

    let mut sec3_bytes = Vec::new();
    if has_sec3 {
        let mut h = [0u8; 3];
        counter.read_exact_at(cursor, &mut h)?;
        let len3 = u24_be(&h);
        sec3_bytes = counter.read_range(cursor, len3)?;
        cursor += len3 as u64;
    }

    let mut s4_hdr = [0u8; 14];
    counter.read_exact_at(cursor, &mut s4_hdr)?;
    let coded_sec4_len = u24_be(&s4_hdr[0..3]);
    let actual_total = if (raw_tlen & 0x80_0000) != 0 && coded_sec4_len < 120 {
        ((raw_tlen & 0x7f_ffff) * 120)
            .saturating_sub(coded_sec4_len)
            .saturating_add(4)
    } else {
        raw_tlen
    };
    let msg_bytes = actual_total as u64;

    let centre = sec1.get(4).copied().map(|b| b as u16);
    let grid = if has_sec2 {
        parse_grib1_grid_with_centre(&sec2_bytes, centre)
    } else {
        GridInfo::default()
    };
    let n_points = grid.number_of_points;
    let total_req = validate_ranges(ranges, n_points, out.len())?;
    if total_req == 0 {
        return Ok(JumpStats {
            bytes_read: counter.bytes_read(),
            message_bytes: msg_bytes,
            ranges_before: 0,
            ranges_after: 0,
            strategy: "empty",
        });
    }

    let segs = expand_logical_ranges(ranges, &grid, opts.apply_alternative_row_scan);
    let phys_ranges: Vec<RangeSpec> = segs
        .iter()
        .map(|s| RangeSpec {
            start: s.phys_start,
            len: s.len,
        })
        .collect();
    let bmp = grib1_bitmap(
        has_sec3.then_some(sec3_bytes.as_slice()),
        msg_offset as usize,
        actual_total,
        0,
    )?;

    if let Some(kind) = inspect_fixed_width_packing(1, Some(&sec1), &s4_hdr)? {
        let planned =
            plan_fixed_width_byte_ranges_from_kind(&kind, bmp.as_ref(), n_points, &phys_ranges)?;
        let span_reqs: Vec<(u64, usize)> = planned
            .iter()
            .map(|br| (cursor + br.section7_rel_offset as u64, br.byte_len))
            .collect();
        let fetched = if span_reqs.is_empty() {
            Vec::new()
        } else {
            counter.read_ranges(&span_reqs)?
        };
        let slices: Vec<(SubmessageByteRange, &[u8])> = planned
            .iter()
            .copied()
            .zip(fetched.iter().map(Vec::as_slice))
            .collect();
        decode_submessage_sliced_payload_with_bitmap(
            1,
            Some(&sec1),
            &s4_hdr,
            bmp,
            &grid,
            opts,
            &slices,
            ranges,
            out,
        )?;
        let strategy = match (&kind, has_sec3) {
            (crate::decode::jump::FixedWidthKind::Simple { .. }, true) => "bitmap_simple_slice",
            (crate::decode::jump::FixedWidthKind::Simple { .. }, false) => "simple_slice",
            (crate::decode::jump::FixedWidthKind::Ieee { .. }, true) => "bitmap_ieee_slice",
            (crate::decode::jump::FixedWidthKind::Ieee { .. }, false) => "ieee_slice",
        };
        return Ok(JumpStats {
            bytes_read: counter.bytes_read(),
            message_bytes: msg_bytes,
            ranges_before: phys_ranges.len(),
            ranges_after: planned.len(),
            strategy,
        });
    }

    // Fallback: read entire GRIB1 message
    let full = counter.read_range(msg_offset, actual_total)?;
    let subs = crate::header::scan_bytes(&full);
    let sub = subs.first().ok_or_else(|| DecodeError::InvalidData {
        msg: "failed to scan fallback GRIB1 message".to_string(),
    })?;
    decode_fallback_full(&full, sub, &grid, opts, ranges, out)?;
    Ok(JumpStats {
        bytes_read: counter.bytes_read(),
        message_bytes: msg_bytes,
        ranges_before: phys_ranges.len(),
        ranges_after: 1,
        strategy: "full_fallback",
    })
}

#[allow(clippy::too_many_arguments)]
fn jump_decode_grib2_from_source<S: ByteRangeSource + ?Sized>(
    counter: &CountingRangeSource<'_, S>,
    msg_offset: u64,
    sub_index: u32,
    head16: &[u8; 16],
    opts: DecodeOptions,
    jump_info: Option<&JumpInfo>,
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<JumpStats, DecodeError> {
    let discipline = head16[6];
    let msg_len = u64_be(&head16[8..16]);
    if msg_len < 20 {
        return Err(DecodeError::Truncated {
            offset: msg_offset as usize,
            msg: "GRIB2 message shorter than 20 bytes",
        });
    }
    let msg_end = msg_offset + msg_len - 4;
    let mut cursor = msg_offset + 16;

    // Walk sections up to target sub_index without reading Section 6 bitmap payload or Section 7 payload yet.
    let mut sec1_bytes = Vec::new();
    let mut sec3_bytes = Vec::new();
    let mut sec4_bytes = Vec::new();
    let mut sec5_bytes = Vec::new();
    let mut target_sec6_span: Option<(u64, usize, u8)> = None;
    let mut prev_sec6_span: Option<(u64, usize, u8)> = None;
    let mut sec7_cursor: Option<(u64, usize)> = None;
    let mut cur_sub = 0u32;

    let read_rest_of_section =
        |cursor: u64, sec_len: usize, prefix: &[u8]| -> Result<Vec<u8>, DecodeError> {
            let mut buf = Vec::with_capacity(sec_len);
            buf.extend_from_slice(prefix);
            if sec_len > prefix.len() {
                let tail_start = buf.len();
                buf.resize(sec_len, 0);
                counter.read_exact_at(cursor + prefix.len() as u64, &mut buf[tail_start..])?;
            }
            Ok(buf)
        };

    while cursor + 5 <= msg_end {
        let mut sh = [0u8; 6];
        let take = ((msg_end - cursor) as usize).min(6);
        counter.read_exact_at(cursor, &mut sh[..take])?;
        if &sh[..4] == b"7777" {
            break;
        }
        let sec_len = u32_be(&sh[..4]) as usize;
        let sec_num = sh[4];
        if sec_len < 5 || cursor + sec_len as u64 > msg_end {
            return Err(DecodeError::Truncated {
                offset: cursor as usize,
                msg: "GRIB2 section extends past message end",
            });
        }
        match sec_num {
            1 => {
                sec1_bytes = read_rest_of_section(cursor, sec_len, &sh[..take])?;
                sec3_bytes.clear();
                sec4_bytes.clear();
                sec5_bytes.clear();
                target_sec6_span = None;
            }
            2 => {
                sec4_bytes.clear();
                sec5_bytes.clear();
                target_sec6_span = None;
            }
            3 => {
                sec3_bytes = read_rest_of_section(cursor, sec_len, &sh[..take])?;
                sec4_bytes.clear();
                sec5_bytes.clear();
                target_sec6_span = None;
            }
            4 => {
                sec4_bytes = read_rest_of_section(cursor, sec_len, &sh[..take])?;
                sec5_bytes.clear();
                target_sec6_span = None;
            }
            5 => {
                sec5_bytes = read_rest_of_section(cursor, sec_len, &sh[..take])?;
            }
            6 => {
                let ind = if sec_len >= 6 { sh[5] } else { 255 };
                if ind == 254 {
                    target_sec6_span = prev_sec6_span;
                } else {
                    let sp = Some((cursor, sec_len, ind));
                    target_sec6_span = sp;
                    if ind == 0 {
                        prev_sec6_span = sp;
                    }
                }
            }
            7 => {
                if cur_sub == sub_index {
                    sec7_cursor = Some((cursor, sec_len));
                    break;
                }
                cur_sub += 1;
            }
            _ => {}
        }
        cursor += sec_len as u64;
    }

    let Some((sec7_off, sec7_len)) = sec7_cursor else {
        return Err(DecodeError::InvalidData {
            msg: format!("sub_index {sub_index} not found in GRIB2 message at {msg_offset}"),
        });
    };
    if sec1_bytes.is_empty()
        || sec3_bytes.is_empty()
        || sec4_bytes.is_empty()
        || sec5_bytes.len() < 11
    {
        return Err(DecodeError::Truncated {
            offset: msg_offset as usize,
            msg: "GRIB2 missing required Section 1/3/4/5",
        });
    }

    let n_points_hint = u32_be(&sec3_bytes[6..10]) as usize;
    let grid = parse_grib2_grid(&sec3_bytes, n_points_hint);
    let n_points = grid.number_of_points;
    let total_req = validate_ranges(ranges, n_points, out.len())?;
    if total_req == 0 {
        return Ok(JumpStats {
            bytes_read: counter.bytes_read(),
            message_bytes: msg_len,
            ranges_before: 0,
            ranges_after: 0,
            strategy: "empty",
        });
    }

    let segs = expand_logical_ranges(ranges, &grid, opts.apply_alternative_row_scan);
    let phys_ranges: Vec<RangeSpec> = segs
        .iter()
        .map(|s| RangeSpec {
            start: s.phys_start,
            len: s.len,
        })
        .collect();

    let is_spectral = grid.grid_type.ends_with("sh") || grid.grid_type.contains("spectral");
    let drt = u16_be(&sec5_bytes[9..11]);

    // Fetch compact Section 6 bitmap ONLY if needed & supported by fixed-width or JumpInfo!
    let can_jump_fixed =
        !is_spectral && inspect_fixed_width_packing(2, None, &sec5_bytes)?.is_some();
    let can_jump_info = !is_spectral && jump_info.is_some() && matches!(drt, 2 | 3 | 42);

    if can_jump_fixed || can_jump_info {
        let sec6_bytes = match target_sec6_span {
            Some((off, len, 0)) => Some(counter.read_range(off, len)?),
            _ => None,
        };
        let bmp = match sec6_bytes.as_deref() {
            Some(s6) => grib2_bitmap(Some(s6), msg_offset as usize, msg_len as usize, sub_index)?,
            None => None,
        };

        if let Some(kind) = inspect_fixed_width_packing(2, None, &sec5_bytes)? {
            let planned = plan_fixed_width_byte_ranges_from_kind(
                &kind,
                bmp.as_ref(),
                n_points,
                &phys_ranges,
            )?;
            let span_reqs: Vec<(u64, usize)> = planned
                .iter()
                .map(|br| (sec7_off + br.section7_rel_offset as u64, br.byte_len))
                .collect();
            let fetched = if span_reqs.is_empty() {
                Vec::new()
            } else {
                counter.read_ranges(&span_reqs)?
            };
            let slices: Vec<(SubmessageByteRange, &[u8])> = planned
                .iter()
                .copied()
                .zip(fetched.iter().map(Vec::as_slice))
                .collect();
            decode_submessage_sliced_payload_with_bitmap(
                2,
                None,
                &sec5_bytes,
                bmp,
                &grid,
                opts,
                &slices,
                ranges,
                out,
            )?;
            let has_bmp = sec6_bytes.is_some();
            let strategy = match (&kind, has_bmp) {
                (crate::decode::jump::FixedWidthKind::Simple { bpv: 0, .. }, _) => "constant_fill",
                (crate::decode::jump::FixedWidthKind::Simple { .. }, true) => "bitmap_simple_slice",
                (crate::decode::jump::FixedWidthKind::Simple { .. }, false) => "simple_slice",
                (crate::decode::jump::FixedWidthKind::Ieee { .. }, true) => "bitmap_ieee_slice",
                (crate::decode::jump::FixedWidthKind::Ieee { .. }, false) => "ieee_slice",
            };
            return Ok(JumpStats {
                bytes_read: counter.bytes_read(),
                message_bytes: msg_len,
                ranges_before: phys_ranges.len(),
                ranges_after: planned.len(),
                strategy,
            });
        }

        if let Some(ji) = jump_info {
            let planned = ji.plan_byte_ranges(
                bmp.as_ref(),
                n_points,
                &phys_ranges,
                DEFAULT_SOURCE_MAX_GAP_BYTES,
                DEFAULT_SOURCE_MAX_CHUNK_BYTES,
            )?;
            let span_reqs: Vec<(u64, usize)> = planned
                .iter()
                .map(|br| (sec7_off + br.section7_rel_offset as u64, br.byte_len))
                .collect();
            let fetched = if span_reqs.is_empty() {
                Vec::new()
            } else {
                counter.read_ranges(&span_reqs)?
            };
            let slices: Vec<(SubmessageByteRange, &[u8])> = planned
                .iter()
                .copied()
                .zip(fetched.iter().map(Vec::as_slice))
                .collect();
            ji.decode_sliced(bmp.as_ref(), &grid, opts, &slices, ranges, out)?;
            let has_bmp = sec6_bytes.is_some();
            let strategy = match (&ji.kind, has_bmp) {
                (JumpInfoKind::Ccsds { .. }, true) => "bitmap_ccsds_rsi_jump",
                (JumpInfoKind::Ccsds { .. }, false) => "ccsds_rsi_jump",
                (JumpInfoKind::Complex { order_spd: 0, .. }, true) => "bitmap_complex_group_jump",
                (JumpInfoKind::Complex { order_spd: 0, .. }, false) => "complex_group_jump",
                (JumpInfoKind::Complex { .. }, true) => "bitmap_complex_spatial_prefix",
                (JumpInfoKind::Complex { .. }, false) => "complex_spatial_prefix",
            };
            return Ok(JumpStats {
                bytes_read: counter.bytes_read(),
                message_bytes: msg_len,
                ranges_before: phys_ranges.len(),
                ranges_after: planned.len(),
                strategy,
            });
        }
    }

    // Fallback: fetch compactly if single submessage or full message for decode_submessage
    let sec6_bytes = match target_sec6_span {
        Some((off, len, 0)) => Some(counter.read_range(off, len)?),
        _ => None,
    };
    let sec7_bytes = counter.read_range(sec7_off, sec7_len)?;

    let mut assembled = Vec::with_capacity(
        16 + sec1_bytes.len()
            + sec3_bytes.len()
            + sec4_bytes.len()
            + sec5_bytes.len()
            + sec6_bytes.as_ref().map_or(0, Vec::len)
            + sec7_bytes.len()
            + 4,
    );
    assembled.extend_from_slice(head16);
    let mut off = 16usize;
    let mut push_sec = |bytes: &[u8]| -> Option<SectionSpan> {
        if bytes.is_empty() {
            return None;
        }
        let span = SectionSpan {
            offset: off,
            len: bytes.len(),
        };
        assembled.extend_from_slice(bytes);
        off += bytes.len();
        Some(span)
    };
    let s1 = push_sec(&sec1_bytes);
    let s3 = push_sec(&sec3_bytes);
    let s4 = push_sec(&sec4_bytes);
    let s5 = push_sec(&sec5_bytes);
    let s6 = sec6_bytes.as_deref().and_then(&mut push_sec);
    let s7 = push_sec(&sec7_bytes);
    assembled.extend_from_slice(b"7777");
    let sub = SubmessageRef {
        msg_offset: 0,
        msg_len: assembled.len(),
        sub_index: 0,
        edition: 2,
        discipline,
        sections: [None, s1, None, s3, s4, s5, s6, s7],
        md5_grid_section: [0u8; 16],
    };
    decode_fallback_full(&assembled, &sub, &grid, opts, ranges, out)?;
    Ok(JumpStats {
        bytes_read: counter.bytes_read(),
        message_bytes: msg_len,
        ranges_before: phys_ranges.len(),
        ranges_after: 1,
        strategy: "full_fallback",
    })
}

fn decode_fallback_full(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    opts: DecodeOptions,
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let n_points = grid.number_of_points;
    match out {
        OutputSlice::F32(dst) => {
            let mut full = vec![0.0_f32; n_points];
            let mut full_os = OutputSlice::F32(&mut full);
            decode_submessage(data, sub, grid, opts, &mut full_os)?;
            let mut pos = 0usize;
            for &r in ranges {
                if r.len > 0 {
                    dst[pos..pos + r.len].copy_from_slice(&full[r.start..r.start + r.len]);
                    pos += r.len;
                }
            }
        }
        OutputSlice::F64(dst) => {
            let mut full = vec![0.0_f64; n_points];
            let mut full_os = OutputSlice::F64(&mut full);
            decode_submessage(data, sub, grid, opts, &mut full_os)?;
            let mut pos = 0usize;
            for &r in ranges {
                if r.len > 0 {
                    dst[pos..pos + r.len].copy_from_slice(&full[r.start..r.start + r.len]);
                    pos += r.len;
                }
            }
        }
    }
    Ok(())
}

/// Match a list of `(optional_chunk_key, JumpInfo)` parsed from a sidecar or Kerchunk JSON
/// against message index or chunk key.
pub fn index_jump_info_entries(
    entries: Vec<(Option<String>, JumpInfo)>,
) -> (HashMap<String, JumpInfo>, HashMap<usize, JumpInfo>) {
    let mut by_key = HashMap::new();
    let mut by_idx = HashMap::new();
    for (k, ji) in entries {
        by_idx.insert(ji.msg_index, ji.clone());
        if let Some(key) = k {
            by_key.insert(key, ji);
        }
    }
    (by_key, by_idx)
}

/// Helper used by `encode` capture paths to populate [`JumpInfo`] without re-scanning bitstreams.
pub(crate) fn build_ccsds_jump_info_from_capture(
    msg_index: usize,
    msg_offset: u64,
    msg_len: u64,
    sec6_offset: Option<u64>,
    sec6_len: Option<u64>,
    sec7_payload_offset: u64,
    sec7_payload_len: u64,
    flags: u8,
    bpv: u8,
    block_size: u16,
    rsi: u16,
    n_vals: usize,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    rsi_bit_offsets: Vec<u64>,
) -> JumpInfo {
    let block_samples = block_size as usize;
    let rsi_samples = block_samples.saturating_mul(rsi as usize);
    JumpInfo {
        msg_index,
        msg_offset,
        msg_len,
        packing: "ccsds".to_string(),
        sec6_offset,
        sec6_len,
        sec7_payload_offset,
        sec7_payload_len,
        kind: JumpInfoKind::Ccsds {
            flags,
            bpv,
            block_size,
            rsi,
            block_samples,
            rsi_samples,
            n_vals,
            ref_val,
            bin_scale,
            dec_scale,
            rsi_bit_offsets,
        },
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_complex_jump_info_from_capture(
    msg_index: usize,
    msg_offset: u64,
    msg_len: u64,
    sec6_offset: Option<u64>,
    sec6_len: Option<u64>,
    sec7_payload_offset: u64,
    sec7_payload_len: u64,
    drt: u16,
    bpv: u8,
    missing_mgmt: u8,
    ngroups: usize,
    n_vals: usize,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    order_spd: u8,
    octets_extra: u8,
    extras: [i64; 2],
    bias: i64,
    hdr_bytes: usize,
    group_starts: Vec<usize>,
    group_bit_offsets: Vec<u64>,
    group_refs: Vec<i64>,
    group_widths: Vec<u16>,
) -> JumpInfo {
    JumpInfo {
        msg_index,
        msg_offset,
        msg_len,
        packing: if drt == 2 {
            "complex".to_string()
        } else {
            "complex_spatial".to_string()
        },
        sec6_offset,
        sec6_len,
        sec7_payload_offset,
        sec7_payload_len,
        kind: JumpInfoKind::Complex {
            drt,
            bpv,
            missing_mgmt,
            ngroups,
            n_vals,
            ref_val,
            bin_scale,
            dec_scale,
            order_spd,
            octets_extra,
            extras,
            bias,
            hdr_bytes,
            group_starts,
            group_bit_offsets,
            group_refs,
            group_widths,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{
        encode_grib2_message, Grib2EncodeSpec, GridSpec, InputValues, PackingSpec,
        DEFAULT_CCSDS_BLOCK_SIZE, DEFAULT_CCSDS_FLAGS, DEFAULT_CCSDS_RSI,
    };
    use crate::header::GribFile;
    use crate::range_source::PositionedFileSource;
    use gribx_registry::Registry;
    use std::io::Write;

    #[test]
    fn jump_info_roundtrip_and_positioned_source_decode() {
        let ni = 120usize;
        let nj = 60usize;
        let n = ni * nj;
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: ni as u32,
            nj: nj as u32,
            lat_first: 50.0,
            lat_last: -50.0,
            lon_first: 0.0,
            lon_last: 357.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: true,
            uv_relative_to_grid: false,
        };
        let mut vals: Vec<f64> = (0..n)
            .map(|i| {
                250.0
                    + 25.0 * ((i as f64) * 0.13).sin()
                    + 9.0 * ((i as f64) * 0.37).cos()
                    + ((i % 19) as f64) * 0.35
            })
            .collect();
        vals[10] = f64::NAN;
        vals[250] = f64::NAN;
        vals[700] = f64::NAN;

        for packing in [
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
            PackingSpec::Ieee { precision: 2 },
            PackingSpec::Ccsds {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                block_size: 8,
                rsi: 4,
                flags: DEFAULT_CCSDS_FLAGS,
            },
            PackingSpec::Complex {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                spatial_diff_order: 0,
            },
            PackingSpec::Complex {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                spatial_diff_order: 2,
            },
        ] {
            let msg = encode_grib2_message(InputValues::F64(&vals), &spec, packing).unwrap();
            let gf = GribFile::from_bytes(msg.clone());
            let metas = gf.resolve_all_meta(Registry::global(), false, false);
            let sub = &gf.submessages()[0];
            let grid = &metas[0].grid;

            let ji = JumpInfo::from_submessage(gf.as_bytes(), sub, grid, 0).unwrap();
            if let Some(ref info) = ji {
                let json = info.to_json();
                let parsed = JumpInfo::from_json(&json).unwrap();
                assert_eq!(&parsed, info);
                let sidecar = JumpInfo::sidecar_to_json(std::slice::from_ref(info));
                let loaded = JumpInfo::sidecar_from_json(&sidecar).unwrap();
                assert_eq!(loaded.len(), 1);
                assert_eq!(&loaded[0].1, info);
            }

            let tmp_path = std::env::temp_dir().join(format!(
                "gribx_ji_{}_{:?}.grib2",
                std::process::id(),
                std::thread::current().id()
            ));
            {
                let mut f = std::fs::File::create(&tmp_path).unwrap();
                f.write_all(&msg).unwrap();
            }
            let pos_src = PositionedFileSource::open(&tmp_path).unwrap();

            let ranges = [
                RangeSpec { start: 45, len: 18 },
                RangeSpec {
                    start: 620,
                    len: 35,
                },
            ];
            let total_req: usize = ranges.iter().map(|r| r.len).sum();
            let mut sliced = vec![0.0_f64; total_req];
            let mut os = OutputSlice::F64(&mut sliced);
            let opts = DecodeOptions {
                missing_value: f64::NAN,
                apply_alternative_row_scan: true,
            };
            let stats =
                jump_decode_from_source(&pos_src, 0, 0, opts, ji.as_ref(), &ranges, &mut os)
                    .unwrap();
            assert!(stats.bytes_read < stats.message_bytes);
            assert!(stats.savings_ratio() > 0.0);

            let mut full = vec![0.0_f64; n];
            let mut full_os = OutputSlice::F64(&mut full);
            decode_submessage(gf.as_bytes(), sub, grid, opts, &mut full_os).unwrap();

            let mut pos = 0usize;
            for r in &ranges {
                for k in 0..r.len {
                    let a = sliced[pos + k];
                    let e = full[r.start + k];
                    if e.is_nan() {
                        assert!(a.is_nan());
                    } else {
                        assert_eq!(a.to_bits(), e.to_bits());
                    }
                }
                pos += r.len;
            }
            let _ = std::fs::remove_file(&tmp_path);
        }

        let _ = (DEFAULT_CCSDS_BLOCK_SIZE, DEFAULT_CCSDS_RSI);
    }
}
