//! Template cloning encoder: preserves Sections 1/2/3/4 from an existing GRIB2 message
//! (with optional Section 0/1/4 overrides, PDT `0<->8` / `1<->11` promotion/demotion,
//! multi-submessage selection, and Section 5 packing inheritance) and re-encodes
//! Sections 5/6/7 with updated values.

use gribx_registry::loader::type_of_level_to_grib2_surface;
use gribx_registry::time::{
    compute_validity_datetime, days_to_yyyymmdd, grib2_unit_to_seconds, yyyymmdd_to_days,
};

use crate::bitstream::{signed2, signed4, u16_be, u32_be, u64_be};
use crate::encode::packing::{
    append_grib2_sections_5_6_7_with_all_trunc, encode_signed1, encode_signed4,
    estimate_sections_5_6_7_len, InputValues, PackingSpec,
};
use crate::encode::sections::{build_section0, encode_surface_level, step_type_to_stat_proc};
use crate::error::EncodeError;
use crate::grid::parse_grib2_grid;

/// Optional Section 0, Section 1, and Section 4 overrides applied when cloning a GRIB2 template.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TemplateOverrides {
    pub discipline: Option<u8>,
    pub centre: Option<u16>,
    pub sub_centre: Option<u16>,
    pub data_date: Option<u32>,
    pub data_time: Option<u32>,
    pub parameter_category: Option<u8>,
    pub parameter_number: Option<u8>,
    pub generating_process_identifier: Option<u8>,
    pub type_of_level: Option<String>,
    pub level: Option<f64>,
    pub step_units: Option<u8>,
    pub start_step: Option<i32>,
    pub end_step: Option<i32>,
    pub step_type: Option<String>,
}

impl TemplateOverrides {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.discipline.is_none()
            && self.centre.is_none()
            && self.sub_centre.is_none()
            && self.data_date.is_none()
            && self.data_time.is_none()
            && self.parameter_category.is_none()
            && self.parameter_number.is_none()
            && self.generating_process_identifier.is_none()
            && self.type_of_level.is_none()
            && self.level.is_none()
            && self.step_units.is_none()
            && self.start_step.is_none()
            && self.end_step.is_none()
            && self.step_type.is_none()
    }
}

/// Packing selection when encoding from a GRIB2 template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplatePacking {
    /// Inherit the packing algorithm (and parameters) from the template's Section 5,
    /// optionally overriding `bits_per_value` and/or `decimal_scale_factor`.
    Inherit {
        bits_per_value: Option<u8>,
        decimal_scale_factor: Option<i16>,
    },
    /// Use an explicit [`PackingSpec`].
    Explicit(PackingSpec),
}

impl Default for TemplatePacking {
    fn default() -> Self {
        Self::Inherit {
            bits_per_value: None,
            decimal_scale_factor: None,
        }
    }
}

/// Metadata hints extracted from a selected GRIB2 template sub-message for caller-side
/// parameter lookup (`paramId`/`shortName`) disambiguation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateHints {
    pub discipline: u8,
    pub centre: u16,
    pub pdt: u16,
    pub type_of_first_fixed_surface: Option<u8>,
    pub step_type: Option<&'static str>,
}

struct ExtractedTemplate<'a> {
    discipline: u8,
    sec1: &'a [u8],
    sec2: Option<&'a [u8]>,
    sec3: &'a [u8],
    sec4: &'a [u8],
    sec5: Option<&'a [u8]>,
}

fn extract_template_submessage(
    template: &[u8],
    sub_index: usize,
) -> Result<ExtractedTemplate<'_>, EncodeError> {
    if template.len() < 20 || &template[0..4] != b"GRIB" {
        return Err(EncodeError::InvalidTemplate {
            msg: "template must start with GRIB magic and be >= 20 bytes".to_string(),
        });
    }

    let mut msg_offset = 0usize;
    let mut cur_sub = 0usize;

    while msg_offset < template.len() {
        if msg_offset + 4 > template.len() || &template[msg_offset..msg_offset + 4] != b"GRIB" {
            if cur_sub == 0 {
                return Err(EncodeError::InvalidTemplate {
                    msg: "template must start with GRIB magic and be >= 20 bytes".to_string(),
                });
            }
            break;
        }
        if msg_offset + 20 > template.len() {
            return Err(EncodeError::InvalidTemplate {
                msg: "truncated GRIB2 message in template".to_string(),
            });
        }
        if template[msg_offset + 7] != 2 {
            return Err(EncodeError::InvalidTemplate {
                msg: format!(
                    "template must be GRIB edition 2, got {}",
                    template[msg_offset + 7]
                ),
            });
        }
        let total_len = u64_be(&template[msg_offset + 8..msg_offset + 16]) as usize;
        if total_len < 20
            || msg_offset + total_len > template.len()
            || &template[msg_offset + total_len - 4..msg_offset + total_len] != b"7777"
        {
            return Err(EncodeError::InvalidTemplate {
                msg: "template has invalid GRIB2 totalLength or missing 7777 trailer".to_string(),
            });
        }

        let discipline = template[msg_offset + 6];
        let body_end = msg_offset + total_len - 4;
        let mut cursor = msg_offset + 16;

        let mut sec1: Option<&[u8]> = None;
        let mut sec2: Option<&[u8]> = None;
        let mut sec3: Option<&[u8]> = None;
        let mut sec4: Option<&[u8]> = None;
        let mut sec5: Option<&[u8]> = None;

        while cursor < body_end {
            if cursor + 5 > body_end {
                return Err(EncodeError::InvalidTemplate {
                    msg: "truncated section header in GRIB2 template".to_string(),
                });
            }
            let sec_len = u32_be(&template[cursor..cursor + 4]) as usize;
            let sec_num = template[cursor + 4];
            if sec_len < 5 || cursor + sec_len > body_end {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("invalid section {sec_num} length {sec_len} in GRIB2 template"),
                });
            }
            let sec_slice = &template[cursor..cursor + sec_len];
            cursor += sec_len;

            match sec_num {
                1 => {
                    sec1 = Some(sec_slice);
                    sec2 = None;
                    sec3 = None;
                    sec4 = None;
                    sec5 = None;
                }
                2 => {
                    sec2 = Some(sec_slice);
                    sec4 = None;
                    sec5 = None;
                }
                3 => {
                    sec3 = Some(sec_slice);
                    sec4 = None;
                    sec5 = None;
                }
                4 => {
                    sec4 = Some(sec_slice);
                    sec5 = None;
                }
                5 => {
                    sec5 = Some(sec_slice);
                }
                6 => {}
                7 => {
                    let s1 = sec1.ok_or_else(|| EncodeError::InvalidTemplate {
                        msg: "GRIB2 template missing Section 1".to_string(),
                    })?;
                    let s3 = sec3.ok_or_else(|| EncodeError::InvalidTemplate {
                        msg: "GRIB2 template missing Section 3".to_string(),
                    })?;
                    let s4 = sec4.ok_or_else(|| EncodeError::InvalidTemplate {
                        msg: "GRIB2 template missing Section 4".to_string(),
                    })?;
                    if cur_sub == sub_index {
                        return Ok(ExtractedTemplate {
                            discipline,
                            sec1: s1,
                            sec2,
                            sec3: s3,
                            sec4: s4,
                            sec5,
                        });
                    }
                    cur_sub += 1;
                }
                _ => {}
            }
        }

        msg_offset += total_len;
    }

    if cur_sub == 0 {
        Err(EncodeError::InvalidTemplate {
            msg: "GRIB2 template missing required Section 1/3/4/7 submessage".to_string(),
        })
    } else {
        Err(EncodeError::InvalidParameter {
            msg: format!(
                "template sub_index={sub_index} out of range for template with {cur_sub} submessage(s)"
            ),
        })
    }
}

#[inline]
fn grib2_pdt_offsets(sec4: &[u8]) -> Option<(u16, usize, usize)> {
    if sec4.len() < 11 {
        return None;
    }
    let pdt = u16_be(&sec4[7..9]);
    let mut pos = 11usize;
    match pdt {
        40..=43 => pos += 2,
        57 | 58 | 67 | 68 => pos += 4,
        76..=79 => pos += 3,
        44..=47 | 50 | 85 => pos += 13,
        48 | 49 => pos += 24,
        70..=73 => pos += 4,
        _ => {}
    }
    let ft_bytes = if pdt == 44 { 9usize } else { 11usize };
    let ft_pos = pos;
    let surf_pos = ft_pos + ft_bytes;
    Some((pdt, ft_pos, surf_pos))
}

#[inline]
fn stat_proc_to_step_type(code: u8) -> Option<&'static str> {
    match code {
        0 => Some("avg"),
        1 => Some("accum"),
        2 => Some("max"),
        3 => Some("min"),
        4 => Some("diff"),
        5 => Some("rms"),
        6 => Some("sd"),
        7 => Some("cov"),
        8 => Some("sdiff"),
        9 => Some("ratio"),
        10 => Some("stdanom"),
        11 => Some("sum"),
        _ => None,
    }
}

/// Inspect basic Section 0/1/4 hints from the template sub-message at `sub_index`.
pub fn inspect_template_hints(
    template: &[u8],
    sub_index: usize,
) -> Result<TemplateHints, EncodeError> {
    let tpl = extract_template_submessage(template, sub_index)?;
    let centre = if tpl.sec1.len() >= 7 {
        u16_be(&tpl.sec1[5..7])
    } else {
        0
    };
    let pdt = if tpl.sec4.len() >= 9 {
        u16_be(&tpl.sec4[7..9])
    } else {
        0
    };
    let type_of_first_fixed_surface = grib2_pdt_offsets(tpl.sec4).and_then(|(p, _, surf_pos)| {
        (!matches!(p, 32..=34) && surf_pos < tpl.sec4.len()).then(|| tpl.sec4[surf_pos])
    });
    let step_type = match pdt {
        0 | 1 => Some("instant"),
        8 | 11 => {
            let stat_pos = if pdt == 8 { 34 } else { 37 };
            if tpl.sec4.len() >= stat_pos + 13 {
                stat_proc_to_step_type(tpl.sec4[stat_pos + 12])
            } else {
                None
            }
        }
        _ => None,
    };

    Ok(TemplateHints {
        discipline: tpl.discipline,
        centre,
        pdt,
        type_of_first_fixed_surface,
        step_type,
    })
}

fn values_are_constant(values: InputValues<'_>) -> bool {
    match values {
        InputValues::F32(slice) => {
            let mut first: Option<f32> = None;
            for &v in slice {
                if v.is_nan() {
                    continue;
                }
                match first {
                    None => first = Some(v),
                    Some(f) if v != f => return false,
                    _ => {}
                }
            }
            true
        }
        InputValues::F64(slice) => {
            let mut first: Option<f64> = None;
            for &v in slice {
                if v.is_nan() {
                    continue;
                }
                match first {
                    None => first = Some(v),
                    Some(f) if v != f => return false,
                    _ => {}
                }
            }
            true
        }
    }
}

fn resolve_template_packing(
    sec5: Option<&[u8]>,
    bpv_override: Option<u8>,
    dec_override: Option<i16>,
    values: InputValues<'_>,
) -> Result<PackingSpec, EncodeError> {
    let s5 = sec5.ok_or_else(|| EncodeError::InvalidTemplate {
        msg: "GRIB2 template missing Section 5; pass an explicit packing= override".to_string(),
    })?;
    if s5.len() < 11 {
        return Err(EncodeError::InvalidTemplate {
            msg: format!("GRIB2 template Section 5 too short ({} bytes)", s5.len()),
        });
    }

    let drt = u16_be(&s5[9..11]);
    let resolve_bpv = |tpl_bpv: u8| -> u8 {
        match bpv_override {
            Some(explicit) => explicit,
            None if tpl_bpv == 0 && !values_are_constant(values) => 16,
            None => tpl_bpv,
        }
    };

    match drt {
        0 => {
            if s5.len() < 21 {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.0 too short ({} bytes)", s5.len()),
                });
            }
            let tpl_bpv = s5[19];
            let tpl_dec = signed2(&s5[17..19]) as i16;
            Ok(PackingSpec::Simple {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec_override.unwrap_or(tpl_dec),
            })
        }
        1 => {
            if s5.len() < 29 {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.1 too short ({} bytes)", s5.len()),
                });
            }
            let tpl_bpv = s5[19];
            let tpl_dec = signed2(&s5[17..19]) as i16;
            let matrix_bitmaps_present = s5[20] != 0;
            let nr = u16_be(&s5[25..27]);
            let nc = u16_be(&s5[27..29]);
            Ok(PackingSpec::SimpleMatrix {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec_override.unwrap_or(tpl_dec),
                nr,
                nc,
                matrix_bitmaps_present,
            })
        }
        2 | 3 => {
            let min_len = if drt == 3 { 49 } else { 47 };
            if s5.len() < min_len {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.{drt} too short ({} bytes)", s5.len()),
                });
            }
            let tpl_dec = signed2(&s5[17..19]) as i16;
            let ngroups = u32_be(&s5[31..35]);
            let tpl_bpv = if ngroups == 0 {
                0
            } else {
                let ref_bpv = s5[19];
                let ref_gw = s5[35];
                let nbits_gw = s5[36];
                let gw_span = if nbits_gw >= 8 {
                    24
                } else {
                    ((1u32 << nbits_gw) - 1).min(24) as u8
                };
                let max_gw = ref_gw.saturating_add(gw_span);
                let est = ref_bpv.max(max_gw);
                if est == 0 {
                    16
                } else {
                    est.min(24)
                }
            };
            let spatial_diff_order = if drt == 3 {
                if s5[47] == 0 {
                    2
                } else {
                    s5[47].min(2)
                }
            } else {
                0
            };
            Ok(PackingSpec::Complex {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec_override.unwrap_or(tpl_dec),
                spatial_diff_order,
            })
        }
        4 => {
            if s5.len() < 12 {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.4 too short ({} bytes)", s5.len()),
                });
            }
            let tpl_prec = s5[11];
            if !matches!(tpl_prec, 1 | 2) {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.4 has invalid IEEE precision {tpl_prec}"),
                });
            }
            let precision = match bpv_override {
                Some(32) => 1,
                Some(64) => 2,
                Some(other) => {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!(
                            "IEEE float packing requires bits_per_value 32 or 64, got {other}"
                        ),
                    });
                }
                None => tpl_prec,
            };
            Ok(PackingSpec::Ieee { precision })
        }
        40 | 40000 => {
            if s5.len() < 23 {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.{drt} too short ({} bytes)", s5.len()),
                });
            }
            let tpl_bpv = s5[19];
            let tpl_dec = signed2(&s5[17..19]) as i16;
            let compression_type = s5[21];
            let compression_ratio = s5[22];
            Ok(PackingSpec::Jpeg2000 {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec_override.unwrap_or(tpl_dec),
                compression_type,
                compression_ratio,
            })
        }
        41 | 40010 => {
            if s5.len() < 21 {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.{drt} too short ({} bytes)", s5.len()),
                });
            }
            let tpl_bpv = s5[19];
            let tpl_dec = signed2(&s5[17..19]) as i16;
            Ok(PackingSpec::Png {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec_override.unwrap_or(tpl_dec),
            })
        }
        42 => {
            if s5.len() < 25 {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.42 too short ({} bytes)", s5.len()),
                });
            }
            let tpl_bpv = s5[19];
            let tpl_dec = signed2(&s5[17..19]) as i16;
            let flags = s5[21];
            let block_size = s5[22];
            let rsi = u16_be(&s5[23..25]);
            Ok(PackingSpec::Ccsds {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec_override.unwrap_or(tpl_dec),
                block_size,
                rsi,
                flags,
            })
        }
        50 => {
            if s5.len() < 24 {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.50 too short ({} bytes)", s5.len()),
                });
            }
            let tpl_bpv = s5[19];
            let tpl_dec = signed2(&s5[17..19]) as i16;
            Ok(PackingSpec::SpectralSimple {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec_override.unwrap_or(tpl_dec),
            })
        }
        51 => {
            if s5.len() < 35 {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.51 too short ({} bytes)", s5.len()),
                });
            }
            let tpl_bpv = s5[19];
            let tpl_dec = signed2(&s5[17..19]) as i16;
            let lap_scaled = signed4(&s5[20..24]);
            let lap_f64 = (lap_scaled as f64) / 1_000_000.0;
            let sub_k = u16_be(&s5[26..28]);
            Ok(PackingSpec::SpectralComplex {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec_override.unwrap_or(tpl_dec),
                sub_trunc: Some(sub_k),
                laplacian_bits: Some(lap_f64.to_bits()),
            })
        }
        53 => {
            if s5.len() < 35 {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.53 too short ({} bytes)", s5.len()),
                });
            }
            let tpl_bpv = s5[19];
            let tpl_dec = signed2(&s5[17..19]) as i16;
            let sub_trunc_type = s5[20];
            let packing_mode_for_axes = s5[21];
            let lap_scaled = signed4(&s5[22..26]);
            let lap_f64 = (lap_scaled as f64) / 1_000_000.0;
            let sub_i = u16_be(&s5[26..28]);
            let sub_j = u16_be(&s5[28..30]);
            let unpacked_precision = s5[34];
            Ok(PackingSpec::BifourierComplex {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec_override.unwrap_or(tpl_dec),
                sub_i: Some(sub_i),
                sub_j: Some(sub_j),
                sub_trunc_type,
                packing_mode_for_axes,
                unpacked_precision,
                laplacian_bits: Some(lap_f64.to_bits()),
            })
        }
        61 => {
            if s5.len() < 24 {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.61 too short ({} bytes)", s5.len()),
                });
            }
            let tpl_bpv = s5[19];
            let tpl_dec = signed2(&s5[17..19]) as i16;
            let pre_bits = u32_be(&s5[20..24]);
            Ok(PackingSpec::LogSimple {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec_override.unwrap_or(tpl_dec),
                pre_processing_param_bits: Some(pre_bits),
            })
        }
        200 => {
            if s5.len() < 17 {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.200 too short ({} bytes)", s5.len()),
                });
            }
            let tpl_bpv = s5[11];
            let tpl_dec = s5[16];
            let dec = dec_override
                .map(|d| d.clamp(0, 255) as u8)
                .unwrap_or(tpl_dec);
            Ok(PackingSpec::RunLength {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec,
            })
        }
        50000 | 50001 | 50002 => Err(EncodeError::UnsupportedPacking {
            msg: format!(
                "template uses decode-only packing template 5.{drt}; pass an explicit packing= override (e.g. packing='simple')"
            ),
        }),
        other => Err(EncodeError::UnsupportedPacking {
            msg: format!(
                "template uses unsupported packing template 5.{other}; pass an explicit packing= override"
            ),
        }),
    }
}

fn parse_data_time_hms(dt: u32) -> Result<(u8, u8, u8), EncodeError> {
    let (hh, mm, ss) = if dt <= 2359 {
        (dt / 100, dt % 100, 0)
    } else if (10_000..=235_959).contains(&dt) {
        (dt / 10_000, (dt / 100) % 100, dt % 100)
    } else {
        return Err(EncodeError::InvalidParameter {
            msg: format!("invalid dataTime {dt} (expected HHMM or HHMMSS)"),
        });
    };
    if hh > 23 || mm > 59 || ss > 59 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("invalid dataTime {dt} (hour/minute/second out of range)"),
        });
    }
    Ok((hh as u8, mm as u8, ss as u8))
}

fn compute_end_datetime(
    data_date: i64,
    hour: i64,
    minute: i64,
    second: i64,
    step: i64,
    unit: i64,
) -> (u16, u8, u8, u8, u8, u8) {
    if (unit == 13 || second != 0) && grib2_unit_to_seconds(unit).is_some() {
        let u_sec = grib2_unit_to_seconds(unit).unwrap();
        let total_sec = second + step * u_sec;
        let extra_mins = total_sec.div_euclid(60);
        let esec = total_sec.rem_euclid(60) as u8;
        let total_mins = minute + extra_mins;
        let extra_hrs = total_mins.div_euclid(60);
        let emin = total_mins.rem_euclid(60) as u8;
        let total_hrs = hour + extra_hrs;
        let extra_days = total_hrs.div_euclid(24);
        let ehour = total_hrs.rem_euclid(24) as u8;
        let jday = yyyymmdd_to_days(data_date) + extra_days;
        let eyyyymmdd = days_to_yyyymmdd(jday);
        return (
            (eyyyymmdd / 10_000) as u16,
            ((eyyyymmdd / 100) % 100) as u8,
            (eyyyymmdd % 100) as u8,
            ehour,
            emin,
            esec,
        );
    }

    let (eyyyymmdd, ehhmm) = compute_validity_datetime(data_date, hour * 100 + minute, step, unit);
    (
        (eyyyymmdd / 10_000) as u16,
        ((eyyyymmdd / 100) % 100) as u8,
        (eyyyymmdd % 100) as u8,
        (ehhmm / 100) as u8,
        (ehhmm % 100) as u8,
        second as u8,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_statistical_block(
    dst: &mut [u8],
    eff_date: i64,
    eff_hour: i64,
    eff_min: i64,
    eff_sec: i64,
    eff_start_step: i64,
    eff_end_step: i64,
    eff_unit: u8,
    stat_proc: u8,
    type_of_time_increment: u8,
) -> Result<(), EncodeError> {
    let range_len = u32::try_from(eff_end_step - eff_start_step).map_err(|_| {
        EncodeError::InvalidParameter {
            msg: format!(
                "statistical time range endStep ({eff_end_step}) < startStep ({eff_start_step})"
            ),
        }
    })?;
    let (eyear, emonth, eday, ehour, eminute, esecond) = compute_end_datetime(
        eff_date,
        eff_hour,
        eff_min,
        eff_sec,
        eff_end_step,
        eff_unit as i64,
    );
    dst[0..2].copy_from_slice(&eyear.to_be_bytes());
    dst[2] = emonth;
    dst[3] = eday;
    dst[4] = ehour;
    dst[5] = eminute;
    dst[6] = esecond;
    dst[7] = 1; // numberOfTimeRange
    dst[8..12].copy_from_slice(&0u32.to_be_bytes()); // totalNumberOfDataValuesMissing
    dst[12] = stat_proc;
    dst[13] = type_of_time_increment;
    dst[14] = eff_unit;
    dst[15..19].copy_from_slice(&range_len.to_be_bytes());
    dst[19] = 0xff; // indicatorOfUnitForTimeIncrement (missing)
    dst[20..24].copy_from_slice(&0u32.to_be_bytes());
    Ok(())
}

fn patch_section1(s1: &mut [u8], overrides: &TemplateOverrides) -> Result<(), EncodeError> {
    if overrides.centre.is_none()
        && overrides.sub_centre.is_none()
        && overrides.data_date.is_none()
        && overrides.data_time.is_none()
    {
        return Ok(());
    }
    if s1.len() < 19 {
        return Err(EncodeError::InvalidTemplate {
            msg: format!(
                "GRIB2 template Section 1 too short ({} bytes) for header override",
                s1.len()
            ),
        });
    }
    if let Some(centre) = overrides.centre {
        s1[5..7].copy_from_slice(&centre.to_be_bytes());
    }
    if let Some(sub_centre) = overrides.sub_centre {
        s1[7..9].copy_from_slice(&sub_centre.to_be_bytes());
    }
    if let Some(dd) = overrides.data_date {
        let year = u16::try_from(dd / 10_000).map_err(|_| EncodeError::InvalidParameter {
            msg: format!("invalid dataDate {dd}"),
        })?;
        let month = ((dd / 100) % 100) as u8;
        let day = (dd % 100) as u8;
        if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
            return Err(EncodeError::InvalidParameter {
                msg: format!("invalid calendar date {year}-{month:02}-{day:02}"),
            });
        }
        s1[12..14].copy_from_slice(&year.to_be_bytes());
        s1[14] = month;
        s1[15] = day;
    }
    if let Some(dt) = overrides.data_time {
        let (hh, mm, ss) = parse_data_time_hms(dt)?;
        s1[16] = hh;
        s1[17] = mm;
        s1[18] = ss;
    }
    Ok(())
}

fn patch_section4(
    s4: &mut Vec<u8>,
    s1: &[u8],
    overrides: &TemplateOverrides,
) -> Result<(), EncodeError> {
    if overrides.parameter_category.is_none()
        && overrides.parameter_number.is_none()
        && overrides.generating_process_identifier.is_none()
        && overrides.type_of_level.is_none()
        && overrides.level.is_none()
        && overrides.step_units.is_none()
        && overrides.start_step.is_none()
        && overrides.end_step.is_none()
        && overrides.step_type.is_none()
        && overrides.data_date.is_none()
        && overrides.data_time.is_none()
    {
        return Ok(());
    }
    if s4.len() < 11 {
        return Err(EncodeError::InvalidTemplate {
            msg: format!("GRIB2 template Section 4 too short ({} bytes)", s4.len()),
        });
    }

    if let Some(cat) = overrides.parameter_category {
        s4[9] = cat;
    }
    if let Some(num) = overrides.parameter_number {
        s4[10] = num;
    }

    let Some((pdt, ft_pos, surf_pos)) = grib2_pdt_offsets(s4) else {
        return Err(EncodeError::InvalidTemplate {
            msg: "GRIB2 template Section 4 missing PDT header".to_string(),
        });
    };

    if let Some(gpi) = overrides.generating_process_identifier {
        if ft_pos + 3 > s4.len() {
            return Err(EncodeError::InvalidTemplate {
                msg: format!(
                    "template Section 4.{pdt} truncated before generatingProcessIdentifier"
                ),
            });
        }
        s4[ft_pos + 2] = gpi;
    }

    let production_status = if s1.len() > 19 { s1[19] } else { 0 };
    if overrides.type_of_level.is_some() || overrides.level.is_some() {
        if matches!(pdt, 32..=34) {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "cannot override fixed surface level on satellite template Section 4.{pdt}"
                ),
            });
        }
        if surf_pos + 12 > s4.len() {
            return Err(EncodeError::InvalidTemplate {
                msg: format!("template Section 4.{pdt} truncated before fixed surfaces"),
            });
        }

        if let Some(tol) = overrides.type_of_level.as_deref() {
            let (surf_type, mult) = type_of_level_to_grib2_surface(tol).ok_or_else(|| {
                EncodeError::InvalidParameter {
                    msg: format!("unsupported GRIB2 typeOfLevel '{tol}'"),
                }
            })?;
            s4[surf_pos] = surf_type;
            if let Some(lvl) = overrides.level {
                let (sf, sv) = encode_surface_level(lvl * mult, surf_type, production_status)?;
                s4[surf_pos + 1] = match sf {
                    Some(v) => encode_signed1(v as i64)?,
                    None => 0xff,
                };
                s4[surf_pos + 2..surf_pos + 6]
                    .copy_from_slice(&sv.unwrap_or(0xffff_ffff).to_be_bytes());
            } else if matches!(surf_type, 1 | 4 | 7 | 8 | 10 | 101 | 255) {
                s4[surf_pos + 1] = 0xff;
                s4[surf_pos + 2..surf_pos + 6].fill(0xff);
            }
            // Switching to a single-surface level clears the second fixed surface.
            s4[surf_pos + 6..surf_pos + 12].fill(0xff);
        } else if let Some(lvl) = overrides.level {
            let surf_type = s4[surf_pos];
            let mult = if surf_type == 100 { 100.0 } else { 1.0 };
            let (sf, sv) = encode_surface_level(lvl * mult, surf_type, production_status)?;
            s4[surf_pos + 1] = match sf {
                Some(v) => encode_signed1(v as i64)?,
                None => 0xff,
            };
            s4[surf_pos + 2..surf_pos + 6]
                .copy_from_slice(&sv.unwrap_or(0xffff_ffff).to_be_bytes());
        }
    }

    let step_or_time_changed = overrides.step_units.is_some()
        || overrides.start_step.is_some()
        || overrides.end_step.is_some()
        || overrides.step_type.is_some()
        || overrides.data_date.is_some()
        || overrides.data_time.is_some();

    if !step_or_time_changed {
        return Ok(());
    }

    let ft_end = ft_pos + if pdt == 44 { 9 } else { 11 };
    if ft_end > s4.len() {
        return Err(EncodeError::InvalidTemplate {
            msg: format!("template Section 4.{pdt} truncated before forecast time"),
        });
    }

    let old_unit = s4[ft_pos + 6];
    let old_start: i32 = if pdt == 44 {
        u16_be(&s4[ft_pos + 7..ft_pos + 9]) as i32
    } else {
        signed4(&s4[ft_pos + 7..ft_pos + 11]) as i32
    };

    if let Some(u) = overrides.step_units {
        s4[ft_pos + 6] = u;
    }
    let eff_unit = s4[ft_pos + 6];

    if let Some(st) = overrides.start_step {
        if pdt == 44 {
            let st_u16 = u16::try_from(st).map_err(|_| EncodeError::InvalidParameter {
                msg: format!("startStep {st} out of u16 range for PDT 4.44"),
            })?;
            s4[ft_pos + 7..ft_pos + 9].copy_from_slice(&st_u16.to_be_bytes());
        } else {
            let enc = encode_signed4(st as i64)?;
            s4[ft_pos + 7..ft_pos + 11].copy_from_slice(&enc);
        }
    }
    let eff_start = overrides.start_step.unwrap_or(old_start);

    let (is_instant_req, requested_stat_proc) = match overrides.step_type.as_deref() {
        None => (false, None),
        Some("instant") => (true, None),
        Some(other) => {
            let code =
                step_type_to_stat_proc(other).ok_or_else(|| EncodeError::InvalidParameter {
                    msg: format!("unsupported stepType '{other}'"),
                })?;
            (false, Some(code))
        }
    };

    if s1.len() < 19 {
        return Err(EncodeError::InvalidTemplate {
            msg: format!("GRIB2 template Section 1 too short ({} bytes)", s1.len()),
        });
    }
    let eff_year = u16_be(&s1[12..14]) as i64;
    let eff_month = s1[14] as i64;
    let eff_day = s1[15] as i64;
    let eff_date = eff_year * 10_000 + eff_month * 100 + eff_day;
    let eff_hour = s1[16] as i64;
    let eff_min = s1[17] as i64;
    let eff_sec = s1[18] as i64;

    match pdt {
        0 | 1 => {
            if let Some(stat_proc) = requested_stat_proc {
                let stat_pos = if pdt == 0 { 34 } else { 37 };
                if s4.len() < stat_pos {
                    return Err(EncodeError::InvalidTemplate {
                        msg: format!("template Section 4.{pdt} shorter than {stat_pos} bytes"),
                    });
                }
                let eff_end = overrides.end_step.unwrap_or(eff_start);
                if eff_end < eff_start {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!(
                            "statistical time range endStep ({eff_end}) < startStep ({eff_start})"
                        ),
                    });
                }
                s4.splice(stat_pos..stat_pos, [0u8; 24]);
                let new_pdt: u16 = if pdt == 0 { 8 } else { 11 };
                s4[7..9].copy_from_slice(&new_pdt.to_be_bytes());
                let new_len = (s4.len() as u32).to_be_bytes();
                s4[0..4].copy_from_slice(&new_len);
                write_statistical_block(
                    &mut s4[stat_pos..stat_pos + 24],
                    eff_date,
                    eff_hour,
                    eff_min,
                    eff_sec,
                    eff_start as i64,
                    eff_end as i64,
                    eff_unit,
                    stat_proc,
                    2,
                )?;
            }
        }
        8 | 11 => {
            let stat_pos = if pdt == 8 { 34 } else { 37 };
            if s4.len() < stat_pos + 24 {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!(
                        "template Section 4.{pdt} shorter than {} bytes",
                        stat_pos + 24
                    ),
                });
            }
            if is_instant_req {
                s4.drain(stat_pos..stat_pos + 24);
                let new_pdt: u16 = if pdt == 8 { 0 } else { 1 };
                s4[7..9].copy_from_slice(&new_pdt.to_be_bytes());
                let new_len = (s4.len() as u32).to_be_bytes();
                s4[0..4].copy_from_slice(&new_len);
            } else {
                let stat_proc = requested_stat_proc.unwrap_or(s4[stat_pos + 12]);
                let time_inc_type = s4[stat_pos + 13];
                let old_stat_unit = s4[stat_pos + 14];
                let old_range_len = u32_be(&s4[stat_pos + 15..stat_pos + 19]) as i64;
                let old_range_in_eff = if old_stat_unit == eff_unit {
                    old_range_len
                } else if let (Some(os), Some(es)) = (
                    grib2_unit_to_seconds(old_stat_unit as i64),
                    grib2_unit_to_seconds(eff_unit as i64),
                ) {
                    if es > 0 && (old_range_len * os) % es == 0 {
                        (old_range_len * os) / es
                    } else {
                        old_range_len
                    }
                } else {
                    old_range_len
                };

                let eff_end = overrides.end_step.map(i64::from).unwrap_or_else(|| {
                    if overrides.start_step.is_some() || overrides.step_units.is_some() {
                        let start_in_eff = if overrides.start_step.is_some() || old_unit == eff_unit
                        {
                            i64::from(eff_start)
                        } else if let (Some(ou), Some(eu)) = (
                            grib2_unit_to_seconds(old_unit as i64),
                            grib2_unit_to_seconds(eff_unit as i64),
                        ) {
                            if eu > 0 && (i64::from(old_start) * ou) % eu == 0 {
                                (i64::from(old_start) * ou) / eu
                            } else {
                                i64::from(eff_start)
                            }
                        } else {
                            i64::from(eff_start)
                        };
                        start_in_eff + old_range_in_eff
                    } else {
                        i64::from(old_start) + old_range_in_eff
                    }
                });

                write_statistical_block(
                    &mut s4[stat_pos..stat_pos + 24],
                    eff_date,
                    eff_hour,
                    eff_min,
                    eff_sec,
                    i64::from(eff_start),
                    eff_end,
                    eff_unit,
                    stat_proc,
                    time_inc_type,
                )?;
            }
        }
        _ => {
            if requested_stat_proc.is_some() || is_instant_req {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "stepType promotion/demotion is only supported for PDT 4.0/4.1 <-> 4.8/4.11, got PDT 4.{pdt}"
                    ),
                });
            }
        }
    }

    Ok(())
}

/// Clone Sections 1, 2 (optional), 3, and 4 from `template` (GRIB2 message bytes)
/// and re-encode Sections 5, 6, 7 for `values` using `packing`.
pub fn encode_from_template<'a>(
    template: &[u8],
    values: impl Into<InputValues<'a>>,
    packing: PackingSpec,
) -> Result<Vec<u8>, EncodeError> {
    encode_from_template_with_options(
        template,
        values,
        &TemplateOverrides::default(),
        TemplatePacking::Explicit(packing),
        0,
    )
}

/// Clone Sections 1, 2 (optional), 3, and 4 from sub-message `sub_index` of `template`,
/// apply optional Section 0/1/4 `overrides`, resolve `packing` (explicit or inherited from
/// template Section 5), and re-encode Sections 5, 6, and 7 for `values`.
///
/// Section 2 (if present) and Section 3 are preserved bit-for-bit verbatim.
pub fn encode_from_template_with_options<'a>(
    template: &[u8],
    values: impl Into<InputValues<'a>>,
    overrides: &TemplateOverrides,
    packing: TemplatePacking,
    sub_index: usize,
) -> Result<Vec<u8>, EncodeError> {
    let values = values.into();
    let tpl = extract_template_submessage(template, sub_index)?;

    let grid = parse_grib2_grid(tpl.sec3, 0);
    if values.len() != grid.number_of_points {
        return Err(EncodeError::GridSizeMismatch {
            expected: grid.number_of_points,
            actual: values.len(),
        });
    }

    let resolved_packing = match packing {
        TemplatePacking::Explicit(spec) => spec,
        TemplatePacking::Inherit {
            bits_per_value,
            decimal_scale_factor,
        } => resolve_template_packing(tpl.sec5, bits_per_value, decimal_scale_factor, values)?,
    };

    let spectral_trunc = if matches!(grid.grid_definition_template_number, 50..=53) {
        match (grid.j_param, grid.k_param, grid.m_param) {
            (Some(j), Some(k), Some(m)) => Some((j, k, m)),
            _ => None,
        }
    } else {
        None
    };

    let bifourier_trunc = if tpl.sec3.len() >= 24 {
        let gdt = u16_be(&tpl.sec3[12..14]);
        if matches!(gdt, 61..=63) {
            Some((
                u32_be(&tpl.sec3[15..19]),
                u32_be(&tpl.sec3[19..23]),
                tpl.sec3[23],
            ))
        } else {
            None
        }
    } else {
        None
    };

    let discipline = overrides.discipline.unwrap_or(tpl.discipline);
    let mut patched_s1: Option<Vec<u8>> = None;
    let mut patched_s4: Option<Vec<u8>> = None;

    if overrides.centre.is_some()
        || overrides.sub_centre.is_some()
        || overrides.data_date.is_some()
        || overrides.data_time.is_some()
    {
        let mut v = tpl.sec1.to_vec();
        patch_section1(&mut v, overrides)?;
        patched_s1 = Some(v);
    }
    let s1_ref: &[u8] = patched_s1.as_deref().unwrap_or(tpl.sec1);

    if !overrides.is_empty() {
        let mut v = tpl.sec4.to_vec();
        patch_section4(&mut v, s1_ref, overrides)?;
        patched_s4 = Some(v);
    }
    let s4_ref: &[u8] = patched_s4.as_deref().unwrap_or(tpl.sec4);

    let cap = 16
        + s1_ref.len()
        + tpl.sec2.map_or(0, |s| s.len())
        + tpl.sec3.len()
        + s4_ref.len()
        + estimate_sections_5_6_7_len(values.len(), resolved_packing)
        + 4;
    let mut out = Vec::with_capacity(cap);
    out.resize(16, 0);
    out.extend_from_slice(s1_ref);
    if let Some(s2) = tpl.sec2 {
        out.extend_from_slice(s2);
    }
    out.extend_from_slice(tpl.sec3);
    out.extend_from_slice(s4_ref);
    append_grib2_sections_5_6_7_with_all_trunc(
        &mut out,
        values,
        resolved_packing,
        grid.ni,
        grid.nj,
        spectral_trunc,
        bifourier_trunc,
    )?;
    out.extend_from_slice(b"7777");
    let total_out_len = out.len() as u64;
    out[0..16].copy_from_slice(&build_section0(discipline, total_out_len));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::OutputSlice;
    use crate::decode::{decode_submessage, DecodeOptions};
    use crate::encode::{
        bundle_grib2_messages_slices, encode_grib2_message, EnsembleSpec, Grib2EncodeSpec,
        GridSpec, StatisticalSpec,
    };
    use crate::header::{extract_submessage_meta, scan_bytes};
    use gribx_registry::Registry;

    fn base_spec() -> Grib2EncodeSpec {
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 4,
            nj: 3,
            lat_first: 30.0,
            lat_last: 10.0,
            lon_first: 100.0,
            lon_last: 130.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        spec
    }

    #[test]
    fn template_pdt_promote_demote_preserves_pv_and_sec2_sec3() {
        let mut spec = base_spec();
        spec.pv = vec![10.0, 20.0, 30.0, 40.0];
        spec.ensemble = Some(EnsembleSpec {
            type_of_ensemble_forecast: 3,
            perturbation_number: 5,
            number_of_forecasts_in_ensemble: 20,
        });
        let vals: Vec<f64> = (0..12).map(|i| 250.0 + i as f64).collect();
        let raw_msg = encode_grib2_message(
            &vals,
            &spec,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();

        // Inject a synthetic Section 2 local-use section between Section 1 and Section 3.
        let subs0 = scan_bytes(&raw_msg);
        let s1 = subs0[0].sections[1].unwrap().slice(&raw_msg);
        let s3 = subs0[0].sections[3].unwrap().slice(&raw_msg);
        let s4 = subs0[0].sections[4].unwrap().slice(&raw_msg);
        let s5 = subs0[0].sections[5].unwrap().slice(&raw_msg);
        let s6 = subs0[0].sections[6].unwrap().slice(&raw_msg);
        let s7 = subs0[0].sections[7].unwrap().slice(&raw_msg);
        let custom_s2 = [0, 0, 0, 11, 2, 0xde, 0xad, 0xbe, 0xef, 0x42, 0x99];
        let mut tpl = Vec::new();
        tpl.resize(16, 0);
        tpl.extend_from_slice(s1);
        tpl.extend_from_slice(&custom_s2);
        tpl.extend_from_slice(s3);
        tpl.extend_from_slice(s4);
        tpl.extend_from_slice(s5);
        tpl.extend_from_slice(s6);
        tpl.extend_from_slice(s7);
        tpl.extend_from_slice(b"7777");
        let total = tpl.len() as u64;
        tpl[0..16].copy_from_slice(&build_section0(raw_msg[6], total));

        // Promote PDT 4.1 -> 4.11 with accum stepRange 6-12 and verify sec2/sec3/pv preserved.
        let ov = TemplateOverrides {
            centre: Some(7),
            sub_centre: Some(4),
            data_date: Some(20250615),
            data_time: Some(1200),
            start_step: Some(6),
            end_step: Some(12),
            step_type: Some("accum".to_string()),
            ..Default::default()
        };
        let new_vals: Vec<f64> = (0..12).map(|i| 1.5 * i as f64).collect();
        let promoted =
            encode_from_template_with_options(&tpl, &new_vals, &ov, TemplatePacking::default(), 0)
                .unwrap();
        let psubs = scan_bytes(&promoted);
        assert_eq!(psubs[0].sections[2].unwrap().slice(&promoted), &custom_s2);
        assert_eq!(psubs[0].sections[3].unwrap().slice(&promoted), s3);
        let pmeta = extract_submessage_meta(&promoted, &psubs[0], Registry::global(), false, true);
        assert_eq!(pmeta.resolved.centre, "kwbc");
        assert_eq!(pmeta.resolved.sub_centre, 4);
        assert_eq!(pmeta.resolved.data_date, 20250615);
        assert_eq!(pmeta.resolved.data_time, 1200);
        assert_eq!(pmeta.resolved.step_type, "accum");
        assert_eq!(pmeta.resolved.start_step, gribx_registry::StepValue::Int(6));
        assert_eq!(pmeta.resolved.end_step, gribx_registry::StepValue::Int(12));
        assert_eq!(pmeta.pv.as_deref(), Some(&[10.0, 20.0, 30.0, 40.0][..]));
        assert_eq!(
            u16_be(&psubs[0].sections[4].unwrap().slice(&promoted)[7..9]),
            11
        );

        // Now demote PDT 4.11 -> 4.1 via step_type = "instant" and preserve pv/sec2/sec3.
        let demote_ov = TemplateOverrides {
            step_type: Some("instant".to_string()),
            start_step: Some(18),
            ..Default::default()
        };
        let demoted = encode_from_template_with_options(
            &promoted,
            &new_vals,
            &demote_ov,
            TemplatePacking::default(),
            0,
        )
        .unwrap();
        let dsubs = scan_bytes(&demoted);
        assert_eq!(dsubs[0].sections[2].unwrap().slice(&demoted), &custom_s2);
        assert_eq!(dsubs[0].sections[3].unwrap().slice(&demoted), s3);
        assert_eq!(
            u16_be(&dsubs[0].sections[4].unwrap().slice(&demoted)[7..9]),
            1
        );
        let dmeta = extract_submessage_meta(&demoted, &dsubs[0], Registry::global(), false, true);
        assert_eq!(dmeta.resolved.step_type, "instant");
        assert_eq!(
            dmeta.resolved.start_step,
            gribx_registry::StepValue::Int(18)
        );
        assert_eq!(dmeta.pv.as_deref(), Some(&[10.0, 20.0, 30.0, 40.0][..]));
    }

    #[test]
    fn template_constant_guard_and_submessage_selection() {
        let mut s_a = base_spec();
        s_a.parameter_category = 0;
        s_a.parameter_number = 0;
        s_a.statistical = Some(StatisticalSpec {
            type_of_statistical_processing: 1,
            end_step: 6,
            type_of_time_increment: 2,
        });
        let const_vals = vec![0.0_f64; 12];
        let msg_a = encode_grib2_message(
            &const_vals,
            &s_a,
            PackingSpec::Simple {
                bits_per_value: 0,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();

        let mut s_b = base_spec();
        s_b.parameter_category = 1;
        s_b.parameter_number = 52;
        let var_vals: Vec<f64> = (0..12).map(|i| i as f64 * 0.25).collect();
        let msg_b = encode_grib2_message(
            &var_vals,
            &s_b,
            PackingSpec::Ccsds {
                bits_per_value: 12,
                decimal_scale_factor: 0,
                block_size: 16,
                rsi: 128,
                flags: 0x0e,
            },
        )
        .unwrap();

        let bundled = bundle_grib2_messages_slices(&[&msg_a, &msg_b]).unwrap();

        // Constant template at sub_index=0 cloned with non-constant data must NOT flatten to 0.
        let cloned_a = encode_from_template_with_options(
            &bundled,
            &var_vals,
            &TemplateOverrides::default(),
            TemplatePacking::default(),
            0,
        )
        .unwrap();
        let subs_a = scan_bytes(&cloned_a);
        let meta_a =
            extract_submessage_meta(&cloned_a, &subs_a[0], Registry::global(), false, true);
        assert_eq!(meta_a.bits_per_value, 16);
        let mut out_a = vec![0.0_f64; 12];
        let mut os_a = OutputSlice::F64(&mut out_a);
        decode_submessage(
            &cloned_a,
            &subs_a[0],
            &meta_a.grid,
            DecodeOptions::default(),
            &mut os_a,
        )
        .unwrap();
        for (x, y) in var_vals.iter().zip(out_a.iter()) {
            assert!((x - y).abs() < 1e-4);
        }

        // Sub-message 1 inherits CCSDS with 12 bits_per_value.
        let cloned_b = encode_from_template_with_options(
            &bundled,
            &var_vals,
            &TemplateOverrides::default(),
            TemplatePacking::default(),
            1,
        )
        .unwrap();
        let subs_b = scan_bytes(&cloned_b);
        let meta_b =
            extract_submessage_meta(&cloned_b, &subs_b[0], Registry::global(), false, true);
        assert_eq!(meta_b.packing_type, "grid_ccsds");
        assert_eq!(meta_b.bits_per_value, 12);

        // Out-of-range sub_index reports requested index & total count.
        let err = encode_from_template_with_options(
            &bundled,
            &var_vals,
            &TemplateOverrides::default(),
            TemplatePacking::default(),
            2,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("2") && msg.contains("2 submessage"),
            "got: {msg}"
        );
    }
}
