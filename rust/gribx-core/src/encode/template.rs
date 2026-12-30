//! Template cloning encoder: preserves Sections 1/2/3/4 from an existing GRIB2 message
//! (with optional Section 0/1/4 overrides, PDT `0<->8` / `1<->11` promotion/demotion,
//! multi-submessage selection, and Section 5 packing inheritance) and re-encodes
//! Sections 5/6/7 with updated values.

use gribx_registry::time::{add_seconds_to_datetime, grib2_unit_to_seconds};

use crate::bitstream::{signed1_opt, signed2, signed4, signed4_opt, u16_be, u32_be, u64_be};
use crate::encode::common::values_are_constant;
use crate::encode::packing::{
    encode_signed1, encode_signed4, estimate_sections_5_6_7_len, InputValues, PackingSpec,
};
use crate::encode::sections::{
    build_section0, classify_grib2_type_of_level, encode_surface_level, is_valueless_grib2_surface,
    step_type_to_stat_proc, Grib2LevelSurfaceKind,
};
use crate::error::EncodeError;
use crate::grid::{parse_grib2_gen_vert_height_coords_with_surface, parse_grib2_grid};

/// All GRIB2 override keys supported by [`TemplateOverrides`] and template cloning.
pub const SUPPORTED_TEMPLATE_OVERRIDE_KEYS: &[&str] = &[
    // Section 0
    "discipline",
    // Section 1
    "centre",
    "subCentre",
    "tablesVersion",
    "localTablesVersion",
    "significanceOfReferenceTime",
    "dataDate",
    "dataTime",
    "productionStatusOfProcessedData",
    "typeOfProcessedData",
    "dataType",
    // Section 2 (local-use / MARS)
    "localDefinitionNumber",
    "marsClass",
    "marsType",
    "marsStream",
    "experimentVersionNumber",
    "expver",
    // Section 4 (parameter)
    "parameterCategory",
    "parameterNumber",
    "shortName",
    "paramId",
    // Section 4 (process & cutoff)
    "typeOfGeneratingProcess",
    "backgroundProcess",
    "generatingProcessIdentifier",
    "hoursAfterDataCutoff",
    "minutesAfterDataCutoff",
    // Section 4 (levels / fixed surfaces)
    "typeOfLevel",
    "level",
    "topLevel",
    "typeOfSecondFixedSurface",
    "scaleFactorOfSecondFixedSurface",
    "scaledValueOfSecondFixedSurface",
    "secondLevel",
    "bottomLevel",
    "level2",
    "nlev",
    "numberOfVGridUsed",
    "uuidOfVGrid",
    // Section 4 (time / step / statistical)
    "stepUnits",
    "indicatorOfUnitOfTimeRange",
    "stepRange",
    "startStep",
    "forecastTime",
    "endStep",
    "stepType",
    // Section 4 (ensemble)
    "typeOfEnsembleForecast",
    "perturbationNumber",
    "number",
    "numberOfForecastsInEnsemble",
    "totalNumber",
];

/// Return `true` if `key` is a supported template override key name.
#[inline]
pub fn is_supported_template_override_key(key: &str) -> bool {
    SUPPORTED_TEMPLATE_OVERRIDE_KEYS.contains(&key)
}

/// Optional Section 0, Section 1, Section 2, and Section 4 overrides applied when cloning a GRIB2 template.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TemplateOverrides {
    // Section 0
    pub discipline: Option<u8>,
    // Section 1
    pub centre: Option<u16>,
    pub sub_centre: Option<u16>,
    pub tables_version: Option<u8>,
    pub local_tables_version: Option<u8>,
    pub significance_of_reference_time: Option<u8>,
    pub data_date: Option<u32>,
    pub data_time: Option<u32>,
    pub production_status: Option<u8>,
    pub type_of_processed_data: Option<u8>,
    // Section 2 (local-use / MARS)
    pub local_definition_number: Option<u16>,
    pub mars_class: Option<u16>,
    pub mars_type: Option<u16>,
    pub mars_stream: Option<u16>,
    pub experiment_version_number: Option<[u8; 4]>,
    // Section 4 (parameter, process & cutoff)
    pub parameter_category: Option<u8>,
    pub parameter_number: Option<u8>,
    pub type_of_generating_process: Option<u8>,
    pub background_process: Option<u8>,
    pub generating_process_identifier: Option<u8>,
    pub hours_after_data_cutoff: Option<u16>,
    pub minutes_after_data_cutoff: Option<u8>,
    // Section 4 (fixed surfaces)
    pub type_of_level: Option<String>,
    pub level: Option<f64>,
    pub type_of_second_fixed_surface: Option<u8>,
    pub scale_factor_of_second_fixed_surface: Option<Option<i8>>,
    pub scaled_value_of_second_fixed_surface: Option<Option<u32>>,
    pub second_level: Option<f64>,
    pub nlev: Option<f64>,
    pub number_of_vgrid_used: Option<f64>,
    pub uuid_of_vgrid: Option<[u8; 16]>,
    // Section 4 (step & statistical)
    pub step_units: Option<u8>,
    pub start_step: Option<i32>,
    pub end_step: Option<i32>,
    pub step_type: Option<String>,
    // Section 4 (ensemble)
    pub type_of_ensemble_forecast: Option<u8>,
    pub perturbation_number: Option<u8>,
    pub number_of_forecasts_in_ensemble: Option<u8>,
}

impl TemplateOverrides {
    #[inline]
    pub fn has_sec1_overrides(&self) -> bool {
        self.centre.is_some()
            || self.sub_centre.is_some()
            || self.tables_version.is_some()
            || self.local_tables_version.is_some()
            || self.significance_of_reference_time.is_some()
            || self.data_date.is_some()
            || self.data_time.is_some()
            || self.production_status.is_some()
            || self.type_of_processed_data.is_some()
    }

    #[inline]
    pub fn has_sec2_overrides(&self) -> bool {
        self.local_definition_number.is_some()
            || self.mars_class.is_some()
            || self.mars_type.is_some()
            || self.mars_stream.is_some()
            || self.experiment_version_number.is_some()
    }

    #[inline]
    pub fn has_sec4_overrides(&self) -> bool {
        self.parameter_category.is_some()
            || self.parameter_number.is_some()
            || self.type_of_generating_process.is_some()
            || self.background_process.is_some()
            || self.generating_process_identifier.is_some()
            || self.hours_after_data_cutoff.is_some()
            || self.minutes_after_data_cutoff.is_some()
            || self.type_of_level.is_some()
            || self.level.is_some()
            || self.type_of_second_fixed_surface.is_some()
            || self.scale_factor_of_second_fixed_surface.is_some()
            || self.scaled_value_of_second_fixed_surface.is_some()
            || self.second_level.is_some()
            || self.nlev.is_some()
            || self.number_of_vgrid_used.is_some()
            || self.uuid_of_vgrid.is_some()
            || self.step_units.is_some()
            || self.start_step.is_some()
            || self.end_step.is_some()
            || self.step_type.is_some()
            || self.type_of_ensemble_forecast.is_some()
            || self.perturbation_number.is_some()
            || self.number_of_forecasts_in_ensemble.is_some()
            || self.data_date.is_some()
            || self.data_time.is_some()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.discipline.is_none()
            && !self.has_sec1_overrides()
            && !self.has_sec2_overrides()
            && !self.has_sec4_overrides()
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
    pub type_of_second_fixed_surface: Option<u8>,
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
    let layout_opt = crate::pdt_ext::compute_grib2_pdt_layout(tpl.sec4).ok();
    let type_of_first_fixed_surface =
        layout_opt.and_then(|layout| layout.surf_pos.and_then(|p| tpl.sec4.get(p).copied()));
    let type_of_second_fixed_surface =
        layout_opt.and_then(|layout| layout.surf_pos.and_then(|p| tpl.sec4.get(p + 6).copied()));
    let step_type = if let Some(stat_pos) = layout_opt.and_then(|l| l.stat_pos) {
        if tpl.sec4.len() >= stat_pos + 13 {
            gribx_registry::dispatch::stat_proc_code_to_step_type(i64::from(
                tpl.sec4[stat_pos + 12],
            ))
        } else {
            None
        }
    } else if matches!(pdt, 0 | 1) {
        Some("instant")
    } else {
        None
    };

    Ok(TemplateHints {
        discipline: tpl.discipline,
        centre,
        pdt,
        type_of_first_fixed_surface,
        type_of_second_fixed_surface,
        step_type,
    })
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
                    64
                } else {
                    ((1u32 << nbits_gw) - 1).min(64) as u8
                };
                let max_gw = ref_gw.saturating_add(gw_span);
                let est = ref_bpv.max(max_gw);
                if est == 0 {
                    16
                } else {
                    est.min(64)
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
            let laplacian_bits = opt_laplacian_bits(&s5[20..24]);
            let sub_k = u16_be(&s5[26..28]);
            Ok(PackingSpec::SpectralComplex {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec_override.unwrap_or(tpl_dec),
                sub_trunc: Some(sub_k),
                laplacian_bits,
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
            let laplacian_bits = opt_laplacian_bits(&s5[22..26]);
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
                laplacian_bits,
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
            let dec = match dec_override {
                Some(d) => u8::try_from(d).map_err(|_| EncodeError::InvalidParameter {
                    msg: format!("run_length decimal_scale_factor={d} must be in 0..=255"),
                })?,
                None => tpl_dec,
            };
            Ok(PackingSpec::RunLength {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec,
            })
        }
        50001 | 50002 => {
            let min_len = if drt == 50002 { 33 } else { 32 };
            if s5.len() < min_len {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.{drt} too short ({} bytes)", s5.len()),
                });
            }
            let tpl_bpv = s5[19];
            let tpl_dec = signed2(&s5[17..19]) as i16;
            let boustrophedonic = drt == 50002 && (s5[31] & 0x80) != 0;
            let spatial_diff_order = if drt == 50002 { s5[32] } else { s5[31] };
            Ok(PackingSpec::SecondOrder {
                bits_per_value: resolve_bpv(tpl_bpv),
                decimal_scale_factor: dec_override.unwrap_or(tpl_dec),
                spatial_diff_order,
                boustrophedonic,
                drt,
            })
        }
        50000 => {
            if s5.len() < 29 {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 5.50000 too short ({} bytes)", s5.len()),
                });
            }
            let tpl_prec = s5[28];
            if !matches!(tpl_prec, 1 | 2) {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!(
                        "template Section 5.50000 has invalid unpackedSubsetPrecision {tpl_prec}"
                    ),
                });
            }
            let precision = match bpv_override {
                Some(32) => 1,
                Some(64) => 2,
                Some(other) => {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!(
                            "spectral_ieee packing requires bits_per_value 32 or 64, got {other}"
                        ),
                    });
                }
                None => tpl_prec,
            };
            Ok(PackingSpec::SpectralIeee { precision })
        }
        other => Err(EncodeError::UnsupportedPacking {
            msg: format!(
                "template uses unsupported packing template 5.{other}; pass an explicit packing= override"
            ),
        }),
    }
}

#[inline]
fn opt_laplacian_bits(bytes: &[u8]) -> Option<u64> {
    signed4_opt(bytes).map(|v| ((v as f64) / 1_000_000.0).to_bits())
}

pub(crate) fn parse_data_time_hms_i64(dt: i64) -> Result<(u8, u8, u8), EncodeError> {
    let dt_u32 = u32::try_from(dt).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("invalid dataTime {dt} (expected HHMM or HHMMSS)"),
    })?;
    parse_data_time_hms(dt_u32)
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

#[expect(
    clippy::too_many_arguments,
    reason = "writes GRIB2 PDT statistical time-range octets from explicit calendar components and WMO code table fields"
)]
fn write_statistical_block(
    dst: &mut [u8],
    eff_year: i64,
    eff_month: i64,
    eff_day: i64,
    eff_hour: i64,
    eff_min: i64,
    eff_sec: i64,
    end_offset_sec: i128,
    stat_unit: u8,
    range_len: u32,
    stat_proc: u8,
    type_of_time_increment: u8,
) -> Result<(), EncodeError> {
    let (ey_i64, emonth, eday, ehour, eminute, esecond) = add_seconds_to_datetime(
        eff_year,
        eff_month,
        eff_day,
        eff_hour,
        eff_min,
        eff_sec,
        end_offset_sec,
    );
    let eyear = u16::try_from(ey_i64).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("endOfOverallTimeInterval year {ey_i64} out of u16 range"),
    })?;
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
    dst[14] = stat_unit;
    dst[15..19].copy_from_slice(&range_len.to_be_bytes());
    dst[19] = 0xff; // indicatorOfUnitForTimeIncrement (missing)
    dst[20..24].copy_from_slice(&0u32.to_be_bytes());
    Ok(())
}

#[inline]
fn isobaric_surface_is_pa(s4: &[u8], pos: usize) -> bool {
    let sf = signed1_opt(s4[pos + 1]);
    let sv = u32_be(&s4[pos + 2..pos + 6]);
    if sv == u32::MAX {
        return false;
    }
    let sf_val = sf.unwrap_or(0);
    if sf_val > 0 {
        return true;
    }
    if sf_val == 0 {
        return sv < 100 || sv % 100 != 0;
    }
    if sf_val == -1 {
        let pa = (sv as u64) * 10;
        return pa < 100 || pa % 100 != 0;
    }
    false
}

#[inline]
fn surface_supports_nv(surface_type: u8) -> bool {
    matches!(surface_type, 104 | 105 | 118 | 150 | 160)
}

/// Return `true` when transitioning from `orig_t1` (`old_nv`) to `new_t1` requires
/// appending or stripping the Section 4 vertical coordinate tail (`patch_sec4_vertical_tail`).
#[inline]
pub(crate) fn sec4_vertical_tail_needs_resize(orig_t1: u8, new_t1: u8, old_nv: usize) -> bool {
    if new_t1 == 150 {
        !(orig_t1 == 150 && old_nv == 6)
    } else {
        old_nv > 0 && orig_t1 != new_t1 && (orig_t1 == 150 || !surface_supports_nv(new_t1))
    }
}

/// Patch GRIB2 Section 4 fixed-surface octets (`s4[surf_pos..surf_pos + 12]`) for a
/// classified `typeOfLevel` transition, returning `(orig_t1, new_t1, old_nv)`.
pub(crate) fn patch_sec4_fixed_surface_for_type_of_level(
    s4: &mut [u8],
    surf_pos: usize,
    kind: Grib2LevelSurfaceKind,
) -> (u8, u8, usize) {
    let orig_t1 = s4[surf_pos];
    let old_nv = u16_be(&s4[5..7]) as usize;
    match kind {
        Grib2LevelSurfaceKind::DualValueless { first, second } => {
            s4[surf_pos] = first;
            s4[surf_pos + 1..surf_pos + 6].fill(0xff);
            s4[surf_pos + 6] = second;
            s4[surf_pos + 7..surf_pos + 12].fill(0xff);
        }
        Grib2LevelSurfaceKind::Single { surface, .. }
        | Grib2LevelSurfaceKind::Layer { surface, .. } => {
            let is_layer = matches!(kind, Grib2LevelSurfaceKind::Layer { .. });
            s4[surf_pos] = surface;
            if is_valueless_grib2_surface(surface) || (surface == 150 && orig_t1 != 150) {
                s4[surf_pos + 1] = 0xff;
                s4[surf_pos + 2..surf_pos + 6].fill(0xff);
            }
            if is_layer {
                let prev_t2 = s4[surf_pos + 6];
                s4[surf_pos + 6] = surface;
                if prev_t2 != surface {
                    s4[surf_pos + 7..surf_pos + 12].fill(0xff);
                }
            } else {
                // Switching to a single-surface level clears the second fixed surface.
                s4[surf_pos + 6..surf_pos + 12].fill(0xff);
            }
        }
    }
    (orig_t1, s4[surf_pos], old_nv)
}

fn strip_sec4_vertical_tail(
    s4: &mut Vec<u8>,
    old_nv: usize,
    min_body_len: usize,
    pdt: u16,
) -> Result<(), EncodeError> {
    if old_nv == 0 {
        return Ok(());
    }
    let tail_bytes = old_nv.saturating_mul(4);
    if s4.len() < min_body_len.saturating_add(tail_bytes) {
        return Err(EncodeError::InvalidTemplate {
            msg: format!(
                "template Section 4.{pdt} truncated before NV={old_nv} vertical coordinates"
            ),
        });
    }
    s4.truncate(s4.len() - tail_bytes);
    Ok(())
}

pub(crate) fn patch_sec4_vertical_tail(
    s4: &mut Vec<u8>,
    orig_t1: u8,
    new_t1: u8,
    old_nv: usize,
    min_body_len: usize,
    pdt: u16,
    overrides: &TemplateOverrides,
) -> Result<(), EncodeError> {
    let has_gv_override = overrides.nlev.is_some()
        || overrides.number_of_vgrid_used.is_some()
        || overrides.uuid_of_vgrid.is_some();

    if new_t1 == 150 {
        if orig_t1 == 150 && old_nv == 6 && !has_gv_override {
            return Ok(());
        }
        let existing = if orig_t1 == 150 {
            parse_grib2_gen_vert_height_coords_with_surface(s4, Some(150))
        } else {
            None
        };
        strip_sec4_vertical_tail(s4, old_nv, min_body_len, pdt)?;
        let nlev = overrides
            .nlev
            .or_else(|| existing.map(|e| e.nlev))
            .unwrap_or(0.0);
        let vgrid_used = overrides
            .number_of_vgrid_used
            .or_else(|| existing.map(|e| e.number_of_vgrid_used))
            .unwrap_or(0.0);
        let uuid = overrides
            .uuid_of_vgrid
            .or_else(|| existing.map(|e| e.uuid_of_vgrid))
            .unwrap_or([0u8; 16]);
        s4[5..7].copy_from_slice(&6u16.to_be_bytes());
        s4.extend_from_slice(&(nlev as f32).to_be_bytes());
        s4.extend_from_slice(&(vgrid_used as f32).to_be_bytes());
        s4.extend_from_slice(&uuid);
        let new_len = (s4.len() as u32).to_be_bytes();
        s4[0..4].copy_from_slice(&new_len);
        return Ok(());
    }

    if has_gv_override {
        return Err(EncodeError::InvalidParameter {
            msg: "nlev/numberOfVGridUsed/uuidOfVGrid require typeOfFirstFixedSurface == 150"
                .to_string(),
        });
    }

    if old_nv > 0 && orig_t1 != new_t1 && (orig_t1 == 150 || !surface_supports_nv(new_t1)) {
        strip_sec4_vertical_tail(s4, old_nv, min_body_len, pdt)?;
        s4[5..7].copy_from_slice(&0u16.to_be_bytes());
        let new_len = (s4.len() as u32).to_be_bytes();
        s4[0..4].copy_from_slice(&new_len);
    }

    Ok(())
}

fn patch_section1(s1: &mut [u8], overrides: &TemplateOverrides) -> Result<(), EncodeError> {
    if !overrides.has_sec1_overrides() {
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
    if (overrides.production_status.is_some() || overrides.type_of_processed_data.is_some())
        && s1.len() < 21
    {
        return Err(EncodeError::InvalidTemplate {
            msg: format!(
                "GRIB2 template Section 1 too short ({} bytes) for productionStatus/typeOfProcessedData override",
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
    if let Some(tv) = overrides.tables_version {
        s1[9] = tv;
    }
    if let Some(ltv) = overrides.local_tables_version {
        s1[10] = ltv;
    }
    if let Some(srt) = overrides.significance_of_reference_time {
        s1[11] = srt;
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
    if let Some(ps) = overrides.production_status {
        s1[19] = ps;
    }
    if let Some(topd) = overrides.type_of_processed_data {
        s1[20] = topd;
    }
    Ok(())
}

pub(crate) fn patch_section2(
    s2: &mut Vec<u8>,
    s1: &[u8],
    overrides: &TemplateOverrides,
) -> Result<(), EncodeError> {
    if !overrides.has_sec2_overrides() {
        return Ok(());
    }
    if s1.len() < 9 {
        return Err(EncodeError::InvalidTemplate {
            msg: format!(
                "GRIB2 template Section 1 too short ({} bytes) for Section 2 override",
                s1.len()
            ),
        });
    }
    if s2.len() <= 5 {
        return Err(EncodeError::InvalidTemplate {
            msg: format!(
                "GRIB2 template Section 2 too short ({} bytes) for local override",
                s2.len()
            ),
        });
    }

    let centre = u16_be(&s1[5..7]);
    let sub_centre = u16_be(&s1[7..9]);
    let production_status = if s1.len() > 19 { s1[19] } else { 0 };

    let mut pos = 5usize;
    match production_status {
        4 | 5 => {
            if pos + 4 > s2.len() {
                return Err(EncodeError::InvalidTemplate {
                    msg: "GRIB2 template Section 2 truncated in TIGGE-LAM prefix".to_string(),
                });
            }
            pos += 4;
        }
        8 | 9 => {
            if pos + 6 > s2.len() {
                return Err(EncodeError::InvalidTemplate {
                    msg: "GRIB2 template Section 2 truncated in UERRA prefix".to_string(),
                });
            }
            pos += 6;
        }
        10 | 11 => {
            if pos + 2 > s2.len() {
                return Err(EncodeError::InvalidTemplate {
                    msg: "GRIB2 template Section 2 truncated in CRRA version prefix".to_string(),
                });
            }
            let ver = u16_be(&s2[pos..pos + 2]);
            pos += 2;
            if pos + 2 > s2.len() {
                return Err(EncodeError::InvalidTemplate {
                    msg: "GRIB2 template Section 2 truncated in CRRA suiteName prefix".to_string(),
                });
            }
            pos += 2;
            if ver == 2 {
                if pos + 4 > s2.len() {
                    return Err(EncodeError::InvalidTemplate {
                        msg: "GRIB2 template Section 2 truncated in CRRA v2 expver prefix"
                            .to_string(),
                    });
                }
                pos += 4;
            } else if ver == 3 {
                if centre != 98 {
                    if pos + 2 > s2.len() {
                        return Err(EncodeError::InvalidTemplate {
                            msg: "GRIB2 template Section 2 truncated in CRRA v3 class prefix"
                                .to_string(),
                        });
                    }
                    pos += 2;
                }
                if pos + 4 > s2.len() {
                    return Err(EncodeError::InvalidTemplate {
                        msg: "GRIB2 template Section 2 truncated in CRRA v3 expver prefix"
                            .to_string(),
                    });
                }
                pos += 4;
            }
        }
        12 | 13 => {
            if pos + 4 > s2.len() {
                return Err(EncodeError::InvalidTemplate {
                    msg: "GRIB2 template Section 2 truncated in DestinE prefix".to_string(),
                });
            }
            let ver = u16_be(&s2[pos..pos + 2]);
            let dataset = u16_be(&s2[pos + 2..pos + 4]);
            pos += 4;
            if dataset == 1 || dataset == 3 {
                if pos + 10 > s2.len() {
                    return Err(EncodeError::InvalidTemplate {
                        msg: "GRIB2 template Section 2 truncated in DestinE climate-dt prefix"
                            .to_string(),
                    });
                }
                pos += 10;
            } else if dataset == 4 {
                if pos + 8 > s2.len() {
                    return Err(EncodeError::InvalidTemplate {
                        msg: "GRIB2 template Section 2 truncated in DestinE extremes-dt prefix"
                            .to_string(),
                    });
                }
                pos += 8;
            }
            if ver == 2 {
                if pos + 2 > s2.len() {
                    return Err(EncodeError::InvalidTemplate {
                        msg: "GRIB2 template Section 2 truncated in DestinE v2 prefix".to_string(),
                    });
                }
                pos += 2;
            }
        }
        14..=17 => {
            if pos + 2 > s2.len() {
                return Err(EncodeError::InvalidTemplate {
                    msg: "GRIB2 template Section 2 truncated in local version prefix".to_string(),
                });
            }
            pos += 2;
        }
        _ => {}
    }

    if pos + 2 > s2.len() {
        return Err(EncodeError::InvalidTemplate {
            msg: format!(
                "GRIB2 template Section 2 truncated before localDefinitionNumber at offset {pos}"
            ),
        });
    }
    if let Some(ldn) = overrides.local_definition_number {
        s2[pos..pos + 2].copy_from_slice(&ldn.to_be_bytes());
    }
    let eff_ldn = u16_be(&s2[pos..pos + 2]);
    pos += 2;

    let has_mars_overrides = overrides.mars_class.is_some()
        || overrides.mars_type.is_some()
        || overrides.mars_stream.is_some()
        || overrides.experiment_version_number.is_some();
    if !has_mars_overrides {
        return Ok(());
    }

    if eff_ldn == 0 {
        return Err(EncodeError::InvalidTemplate {
            msg: "cannot patch MARS fields on Section 2 with localDefinitionNumber=0".to_string(),
        });
    }

    let centre_for_local = if centre != 98 && sub_centre == 98 {
        98
    } else {
        centre
    };

    if centre_for_local == 98 {
        let needed = if overrides.experiment_version_number.is_some() {
            10
        } else {
            6
        };
        if pos + needed > s2.len() {
            return Err(EncodeError::InvalidTemplate {
                msg: format!(
                    "GRIB2 template Section 2 too short ({} bytes) for ECMWF MARS block at offset {pos}",
                    s2.len()
                ),
            });
        }
        if let Some(mc) = overrides.mars_class {
            s2[pos..pos + 2].copy_from_slice(&mc.to_be_bytes());
        }
        if let Some(mt) = overrides.mars_type {
            s2[pos + 2..pos + 4].copy_from_slice(&mt.to_be_bytes());
        }
        if let Some(ms) = overrides.mars_stream {
            s2[pos + 4..pos + 6].copy_from_slice(&ms.to_be_bytes());
        }
        if let Some(expver) = overrides.experiment_version_number {
            s2[pos + 6..pos + 10].copy_from_slice(&expver);
        }
    } else if centre_for_local == 82 {
        if pos + 8 > s2.len() {
            return Err(EncodeError::InvalidTemplate {
                msg: format!(
                    "GRIB2 template Section 2 too short ({} bytes) for centre 82 MARS block at offset {pos}",
                    s2.len()
                ),
            });
        }
        if let Some(mc) = overrides.mars_class {
            s2[pos] = u8::try_from(mc).map_err(|_| EncodeError::InvalidParameter {
                msg: format!("marsClass {mc} out of u8 range for centre 82"),
            })?;
        }
        if let Some(mt) = overrides.mars_type {
            s2[pos + 1] = u8::try_from(mt).map_err(|_| EncodeError::InvalidParameter {
                msg: format!("marsType {mt} out of u8 range for centre 82"),
            })?;
        }
        if let Some(ms) = overrides.mars_stream {
            s2[pos + 2..pos + 4].copy_from_slice(&ms.to_be_bytes());
        }
        if let Some(expver) = overrides.experiment_version_number {
            s2[pos + 4..pos + 8].copy_from_slice(&expver);
        }
    } else {
        return Err(EncodeError::InvalidTemplate {
            msg: format!(
                "Section 2 MARS overrides require centre/subCentre 98 or 82, got centre={centre}, subCentre={sub_centre}"
            ),
        });
    }

    Ok(())
}

fn patch_section4(
    s4: &mut Vec<u8>,
    s1: &[u8],
    overrides: &TemplateOverrides,
) -> Result<(), EncodeError> {
    if !overrides.has_sec4_overrides() {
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

    let layout = crate::pdt_ext::compute_grib2_pdt_layout(s4)
        .map_err(|msg| EncodeError::InvalidTemplate { msg })?;
    let mut pdt = u16::try_from(layout.pdt).unwrap_or(u16::MAX);

    let has_gen_proc = overrides.type_of_generating_process.is_some()
        || overrides.background_process.is_some()
        || overrides.generating_process_identifier.is_some();
    let has_cutoff = overrides.hours_after_data_cutoff.is_some()
        || overrides.minutes_after_data_cutoff.is_some();
    if has_gen_proc || has_cutoff {
        let ft_pos = layout.ft_pos.ok_or_else(|| EncodeError::InvalidParameter {
            msg: format!(
                "cannot override generating process or cutoff on template Section 4.{pdt} (no generating-process block)"
            ),
        })?;
        if has_cutoff && layout.ft_bytes < 6 {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "cannot override data cutoff on template Section 4.{pdt} (short generating-process block)"
                ),
            });
        }
        if let Some(tgp) = overrides.type_of_generating_process {
            if ft_pos + 1 > s4.len() {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!(
                        "template Section 4.{pdt} truncated before typeOfGeneratingProcess"
                    ),
                });
            }
            s4[ft_pos] = tgp;
        }
        if let Some(bp) = overrides.background_process {
            if ft_pos + 2 > s4.len() {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 4.{pdt} truncated before backgroundProcess"),
                });
            }
            s4[ft_pos + 1] = bp;
        }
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
        if let Some(hours) = overrides.hours_after_data_cutoff {
            if ft_pos + 5 > s4.len() {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 4.{pdt} truncated before hoursAfterDataCutoff"),
                });
            }
            s4[ft_pos + 3..ft_pos + 5].copy_from_slice(&hours.to_be_bytes());
        }
        if let Some(mins) = overrides.minutes_after_data_cutoff {
            if ft_pos + 6 > s4.len() {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!(
                        "template Section 4.{pdt} truncated before minutesAfterDataCutoff"
                    ),
                });
            }
            s4[ft_pos + 5] = mins;
        }
    }

    let production_status = if s1.len() > 19 { s1[19] } else { 0 };
    let has_first_surface = overrides.type_of_level.is_some() || overrides.level.is_some();
    let has_second_surface = overrides.type_of_second_fixed_surface.is_some()
        || overrides.scale_factor_of_second_fixed_surface.is_some()
        || overrides.scaled_value_of_second_fixed_surface.is_some()
        || overrides.second_level.is_some();
    let has_gen_vert = overrides.nlev.is_some()
        || overrides.number_of_vgrid_used.is_some()
        || overrides.uuid_of_vgrid.is_some();

    if has_first_surface || has_second_surface || has_gen_vert {
        let surf_pos = layout.surf_pos.ok_or_else(|| EncodeError::InvalidParameter {
            msg: format!(
                "cannot override fixed surface level on template Section 4.{pdt} (template has no fixed surfaces)"
            ),
        })?;
        if surf_pos + 12 > s4.len() {
            return Err(EncodeError::InvalidTemplate {
                msg: format!("template Section 4.{pdt} truncated before fixed surfaces"),
            });
        }

        let orig_t1 = s4[surf_pos];
        let orig_t2 = s4[surf_pos + 6];
        let old_nv = u16_be(&s4[5..7]) as usize;
        let first_was_pa = orig_t1 == 100 && isobaric_surface_is_pa(s4, surf_pos);
        let second_was_pa = orig_t2 == 100 && isobaric_surface_is_pa(s4, surf_pos + 6);

        if let Some(tol) = overrides.type_of_level.as_deref() {
            let kind =
                classify_grib2_type_of_level(tol).ok_or_else(|| EncodeError::InvalidParameter {
                    msg: format!("unsupported GRIB2 typeOfLevel '{tol}'"),
                })?;
            patch_sec4_fixed_surface_for_type_of_level(s4, surf_pos, kind);
            if let Some(lvl) = overrides.level {
                if let Grib2LevelSurfaceKind::Single {
                    surface,
                    multiplier,
                }
                | Grib2LevelSurfaceKind::Layer {
                    surface,
                    multiplier,
                } = kind
                {
                    let (sf, sv) =
                        encode_surface_level(lvl * multiplier, surface, production_status)?;
                    s4[surf_pos + 1] = match sf {
                        Some(v) => encode_signed1(v as i64)?,
                        None => 0xff,
                    };
                    s4[surf_pos + 2..surf_pos + 6]
                        .copy_from_slice(&sv.unwrap_or(0xffff_ffff).to_be_bytes());
                }
            }
        } else if let Some(lvl) = overrides.level {
            let surf_type = s4[surf_pos];
            let mult = if surf_type == 100 && !first_was_pa {
                100.0
            } else {
                1.0
            };
            let (sf, sv) = encode_surface_level(lvl * mult, surf_type, production_status)?;
            s4[surf_pos + 1] = match sf {
                Some(v) => encode_signed1(v as i64)?,
                None => 0xff,
            };
            s4[surf_pos + 2..surf_pos + 6]
                .copy_from_slice(&sv.unwrap_or(0xffff_ffff).to_be_bytes());
        }

        // Apply second-surface overrides AFTER any first-surface clearing.
        if let Some(t2) = overrides.type_of_second_fixed_surface {
            s4[surf_pos + 6] = t2;
            if t2 == 255
                && overrides.second_level.is_none()
                && overrides.scale_factor_of_second_fixed_surface.is_none()
                && overrides.scaled_value_of_second_fixed_surface.is_none()
            {
                s4[surf_pos + 7..surf_pos + 12].fill(0xff);
            }
        } else if overrides.second_level.is_some() && s4[surf_pos + 6] == 255 {
            s4[surf_pos + 6] = s4[surf_pos];
        }

        if let Some(lvl2) = overrides.second_level {
            let t2 = s4[surf_pos + 6];
            let mult2 = if t2 == 100 {
                if let Some(tol) = overrides.type_of_level.as_deref() {
                    if tol == "isobaricInPa" {
                        1.0
                    } else {
                        100.0
                    }
                } else {
                    let is_pa = if orig_t2 == 100 {
                        second_was_pa
                    } else {
                        first_was_pa
                    };
                    if is_pa {
                        1.0
                    } else {
                        100.0
                    }
                }
            } else {
                1.0
            };
            let (sf2, sv2) = encode_surface_level(lvl2 * mult2, t2, production_status)?;
            s4[surf_pos + 7] = match sf2 {
                Some(v) => encode_signed1(v as i64)?,
                None => 0xff,
            };
            s4[surf_pos + 8..surf_pos + 12]
                .copy_from_slice(&sv2.unwrap_or(0xffff_ffff).to_be_bytes());
        }

        if let Some(sf2_opt) = overrides.scale_factor_of_second_fixed_surface {
            s4[surf_pos + 7] = match sf2_opt {
                Some(v) => encode_signed1(v as i64)?,
                None => 0xff,
            };
        }
        if let Some(sv2_opt) = overrides.scaled_value_of_second_fixed_surface {
            s4[surf_pos + 8..surf_pos + 12]
                .copy_from_slice(&sv2_opt.unwrap_or(0xffff_ffff).to_be_bytes());
        }

        let new_t1 = s4[surf_pos];
        patch_sec4_vertical_tail(
            s4,
            orig_t1,
            new_t1,
            old_nv,
            layout.min_body_len,
            pdt,
            overrides,
        )?;
    }

    // Run ensemble promotion (0->1 / 8->11) BEFORE statistical block patching/promotion (0<->8 / 1<->11)
    // so `stat_pos` (34 vs 37) is always exact.
    let has_ens_override = overrides.type_of_ensemble_forecast.is_some()
        || overrides.perturbation_number.is_some()
        || overrides.number_of_forecasts_in_ensemble.is_some();
    if has_ens_override {
        match pdt {
            0 | 8 => {
                if s4.len() < 34 {
                    return Err(EncodeError::InvalidTemplate {
                        msg: format!("template Section 4.{pdt} shorter than 34 bytes"),
                    });
                }
                let pert = overrides.perturbation_number.unwrap_or(0);
                let ens_type =
                    overrides
                        .type_of_ensemble_forecast
                        .unwrap_or(if pert > 0 { 3 } else { 1 });
                let total = overrides.number_of_forecasts_in_ensemble.unwrap_or(0);
                s4.splice(34..34, [ens_type, pert, total]);
                let new_pdt: u16 = if pdt == 0 { 1 } else { 11 };
                s4[7..9].copy_from_slice(&new_pdt.to_be_bytes());
                let new_len = (s4.len() as u32).to_be_bytes();
                s4[0..4].copy_from_slice(&new_len);
                pdt = new_pdt;
            }
            _ => {
                let mut wrote_any = false;
                if let Some(t) = overrides.type_of_ensemble_forecast {
                    let Some(num_pos) = layout.number_pos else {
                        return Err(EncodeError::InvalidParameter {
                            msg: format!("typeOfEnsembleForecast is not supported on PDT 4.{pdt}"),
                        });
                    };
                    if matches!(pdt, 2 | 3 | 4 | 12 | 13 | 14 | 56 | 107) || num_pos == 0 {
                        return Err(EncodeError::InvalidParameter {
                            msg: format!("typeOfEnsembleForecast is not supported on PDT 4.{pdt}"),
                        });
                    }
                    if num_pos > s4.len() {
                        return Err(EncodeError::InvalidTemplate {
                            msg: format!("template Section 4.{pdt} shorter than {num_pos} bytes"),
                        });
                    }
                    s4[num_pos - 1] = t;
                    wrote_any = true;
                }
                if let Some(p) = overrides.perturbation_number {
                    let Some(num_pos) = layout.number_pos else {
                        return Err(EncodeError::InvalidParameter {
                            msg: format!("perturbationNumber is not supported on PDT 4.{pdt}"),
                        });
                    };
                    let width = usize::from(layout.number_bytes.max(1));
                    let need = num_pos + width;
                    if s4.len() < need {
                        return Err(EncodeError::InvalidTemplate {
                            msg: format!("template Section 4.{pdt} shorter than {need} bytes"),
                        });
                    }
                    if width == 4 {
                        s4[num_pos..need].copy_from_slice(&u32::from(p).to_be_bytes());
                    } else {
                        s4[num_pos] = p;
                    }
                    wrote_any = true;
                }
                if let Some(n) = overrides.number_of_forecasts_in_ensemble {
                    let Some(ens_tot_pos) = layout.ensemble_total_pos.or(layout.total_number_pos)
                    else {
                        return Err(EncodeError::InvalidParameter {
                            msg: format!(
                                "numberOfForecastsInEnsemble is not supported on PDT 4.{pdt}"
                            ),
                        });
                    };
                    let width = if layout.ensemble_total_pos.is_some()
                        && layout.total_number_pos != layout.ensemble_total_pos
                    {
                        1
                    } else {
                        usize::from(layout.total_number_bytes.max(1))
                    };
                    let need = ens_tot_pos + width;
                    if s4.len() < need {
                        return Err(EncodeError::InvalidTemplate {
                            msg: format!("template Section 4.{pdt} shorter than {need} bytes"),
                        });
                    }
                    if width == 4 {
                        s4[ens_tot_pos..need].copy_from_slice(&u32::from(n).to_be_bytes());
                    } else {
                        s4[ens_tot_pos] = n;
                    }
                    wrote_any = true;
                }
                if !wrote_any {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!(
                            "ensemble overrides are only supported for ensemble-capable PDTs (or 4.0/4.8 promotion), got PDT 4.{pdt}"
                        ),
                    });
                }
            }
        }
    }

    let layout = if has_ens_override {
        crate::pdt_ext::compute_grib2_pdt_layout(s4)
            .map_err(|msg| EncodeError::InvalidTemplate { msg })?
    } else {
        layout
    };

    let step_changed = overrides.step_units.is_some()
        || overrides.start_step.is_some()
        || overrides.end_step.is_some()
        || overrides.step_type.is_some();
    let time_changed = overrides.data_date.is_some() || overrides.data_time.is_some();

    if !step_changed && !time_changed {
        return Ok(());
    }

    let Some(ft_pos) = layout.ft_pos else {
        if step_changed {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "cannot override forecast step on template Section 4.{pdt} (no forecast-time block)"
                ),
            });
        }
        return Ok(());
    };
    if layout.ft_bytes < 9 {
        if step_changed {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "cannot override forecast step on template Section 4.{pdt} (short generating-process block without forecastTime)"
                ),
            });
        }
        return Ok(());
    }

    let is_short_ft = layout.ft_bytes == 9;
    let ft_end = ft_pos + layout.ft_bytes;
    if ft_end > s4.len() {
        return Err(EncodeError::InvalidTemplate {
            msg: format!("template Section 4.{pdt} truncated before forecast time"),
        });
    }

    let old_unit = s4[ft_pos + 6];
    let old_start: i32 = if is_short_ft {
        u16_be(&s4[ft_pos + 7..ft_pos + 9]) as i32
    } else {
        signed4(&s4[ft_pos + 7..ft_pos + 11]) as i32
    };

    if let Some(u) = overrides.step_units {
        s4[ft_pos + 6] = u;
    }
    let eff_unit = s4[ft_pos + 6];

    let write_start_step = |buf: &mut Vec<u8>, st: i32| -> Result<(), EncodeError> {
        if is_short_ft {
            let st_u16 = u16::try_from(st).map_err(|_| EncodeError::InvalidParameter {
                msg: format!("startStep {st} out of u16 range for PDT 4.{pdt}"),
            })?;
            buf[ft_pos + 7..ft_pos + 9].copy_from_slice(&st_u16.to_be_bytes());
        } else {
            let enc = encode_signed4(st as i64)?;
            buf[ft_pos + 7..ft_pos + 11].copy_from_slice(&enc);
        }
        Ok(())
    };

    let eff_start = if let Some(st) = overrides.start_step {
        write_start_step(s4, st)?;
        st
    } else if overrides.step_units.is_some() && old_unit != eff_unit {
        if old_start == 0 {
            0
        } else {
            let (ou, eu) = match (
                grib2_unit_to_seconds(old_unit as i64),
                grib2_unit_to_seconds(eff_unit as i64),
            ) {
                (Some(ou), Some(eu)) if eu > 0 => (ou, eu),
                _ => {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!(
                            "cannot convert forecastTime={old_start} from stepUnits={old_unit} to stepUnits={eff_unit}; pass startStep explicitly"
                        ),
                    });
                }
            };
            let num = i128::from(old_start) * i128::from(ou);
            let den = i128::from(eu);
            if num % den != 0 {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "cannot convert forecastTime={old_start} from stepUnits={old_unit} to stepUnits={eff_unit} without remainder; pass startStep explicitly"
                    ),
                });
            }
            let converted =
                i32::try_from(num / den).map_err(|_| EncodeError::InvalidParameter {
                    msg: format!("converted startStep from forecastTime={old_start} overflows i32"),
                })?;
            write_start_step(s4, converted)?;
            converted
        }
    } else {
        old_start
    };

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
    let eff_hour = s1[16] as i64;
    let eff_min = s1[17] as i64;
    let eff_sec = s1[18] as i64;

    if matches!(pdt, 0 | 1) {
        if let Some(stat_proc) = requested_stat_proc {
            let stat_pos = if pdt == 0 { 34 } else { 37 };
            if s4.len() < stat_pos {
                return Err(EncodeError::InvalidTemplate {
                    msg: format!("template Section 4.{pdt} shorter than {stat_pos} bytes"),
                });
            }
            let eff_end = overrides.end_step.unwrap_or(eff_start);
            let range_len = i64::from(eff_end)
                .checked_sub(i64::from(eff_start))
                .and_then(|d| u32::try_from(d).ok())
                .ok_or_else(|| EncodeError::InvalidParameter {
                    msg: format!(
                        "statistical time range endStep ({eff_end}) < startStep ({eff_start})"
                    ),
                })?;
            let eu = grib2_unit_to_seconds(eff_unit as i64).unwrap_or(3600);
            let end_offset_sec = i128::from(eff_end) * i128::from(eu);
            s4.splice(stat_pos..stat_pos, [0u8; 24]);
            let new_pdt: u16 = if pdt == 0 { 8 } else { 11 };
            s4[7..9].copy_from_slice(&new_pdt.to_be_bytes());
            let new_len = (s4.len() as u32).to_be_bytes();
            s4[0..4].copy_from_slice(&new_len);
            write_statistical_block(
                &mut s4[stat_pos..stat_pos + 24],
                eff_year,
                eff_month,
                eff_day,
                eff_hour,
                eff_min,
                eff_sec,
                end_offset_sec,
                eff_unit,
                range_len,
                stat_proc,
                2,
            )?;
        }
    } else if let Some(stat_pos) = layout.stat_pos {
        if s4.len() < stat_pos + 24 {
            return Err(EncodeError::InvalidTemplate {
                msg: format!(
                    "template Section 4.{pdt} shorter than {} bytes",
                    stat_pos + 24
                ),
            });
        }
        let n_tr = s4[stat_pos + 7] as usize;
        if n_tr == 0 {
            return Err(EncodeError::InvalidTemplate {
                msg: format!("template Section 4.{pdt} has numberOfTimeRanges=0"),
            });
        }
        let stat_len = 12usize + 12usize * n_tr;
        if s4.len() < stat_pos + stat_len {
            return Err(EncodeError::InvalidTemplate {
                msg: format!(
                    "template Section 4.{pdt} shorter than {} bytes for {n_tr} time ranges",
                    stat_pos + stat_len
                ),
            });
        }
        if is_instant_req {
            if matches!(pdt, 8 | 11) {
                s4.drain(stat_pos..stat_pos + stat_len);
                let new_pdt: u16 = if pdt == 8 { 0 } else { 1 };
                s4[7..9].copy_from_slice(&new_pdt.to_be_bytes());
                let new_len = (s4.len() as u32).to_be_bytes();
                s4[0..4].copy_from_slice(&new_len);
            } else {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "stepType promotion/demotion is only supported for PDT 4.0/4.1 <-> 4.8/4.11, got PDT 4.{pdt}"
                    ),
                });
            }
        } else if n_tr > 1 && overrides.end_step.is_none() && requested_stat_proc.is_none() {
            // Preserve multi-range descriptors when only startStep/dataDate/dataTime changed,
            // updating endOfOverallTimeInterval from the active time range.
            let mut chosen = 0usize;
            for i in 0..n_tr {
                if s4[stat_pos + 12 + i * 12 + 1] == 2 {
                    chosen = i;
                    break;
                }
            }
            let tr_off = stat_pos + 12 + chosen * 12;
            let tr_unit = s4[tr_off + 2];
            let tr_len = u32_be(&s4[tr_off + 3..tr_off + 7]);
            let start_u_sec = grib2_unit_to_seconds(eff_unit as i64).unwrap_or(3600);
            let tr_offset_sec = if tr_len == 0xffff_ffff {
                0
            } else {
                grib2_unit_to_seconds(tr_unit as i64)
                    .map_or(0, |tu| i128::from(tr_len) * i128::from(tu))
            };
            let end_offset_sec = i128::from(eff_start) * i128::from(start_u_sec) + tr_offset_sec;
            let (ey_i64, emonth, eday, ehour, eminute, esecond) = add_seconds_to_datetime(
                eff_year,
                eff_month,
                eff_day,
                eff_hour,
                eff_min,
                eff_sec,
                end_offset_sec,
            );
            let eyear = u16::try_from(ey_i64).map_err(|_| EncodeError::InvalidParameter {
                msg: format!("endOfOverallTimeInterval year {ey_i64} out of u16 range"),
            })?;
            s4[stat_pos..stat_pos + 2].copy_from_slice(&eyear.to_be_bytes());
            s4[stat_pos + 2] = emonth;
            s4[stat_pos + 3] = eday;
            s4[stat_pos + 4] = ehour;
            s4[stat_pos + 5] = eminute;
            s4[stat_pos + 6] = esecond;
        } else {
            let stat_proc = requested_stat_proc.unwrap_or(s4[stat_pos + 12]);
            let time_inc_type = s4[stat_pos + 13];
            let old_stat_unit = s4[stat_pos + 14];
            let old_range_len = u32_be(&s4[stat_pos + 15..stat_pos + 19]);

            let (stat_unit, range_len, end_offset_sec) = if let Some(eff_end) = overrides.end_step {
                let range_len = i64::from(eff_end)
                    .checked_sub(i64::from(eff_start))
                    .and_then(|d| u32::try_from(d).ok())
                    .ok_or_else(|| EncodeError::InvalidParameter {
                        msg: format!(
                            "statistical time range endStep ({eff_end}) < startStep ({eff_start})"
                        ),
                    })?;
                let eu = grib2_unit_to_seconds(eff_unit as i64).unwrap_or(3600);
                (eff_unit, range_len, i128::from(eff_end) * i128::from(eu))
            } else {
                let (su, rl) = if old_stat_unit == eff_unit {
                    (eff_unit, old_range_len)
                } else if old_range_len == 0 {
                    (eff_unit, 0)
                } else if let (Some(os), Some(es)) = (
                    grib2_unit_to_seconds(old_stat_unit as i64),
                    grib2_unit_to_seconds(eff_unit as i64),
                ) {
                    let num = i128::from(old_range_len) * i128::from(os);
                    let den = i128::from(es);
                    if es > 0 && num % den == 0 {
                        match u32::try_from(num / den) {
                            Ok(conv) => (eff_unit, conv),
                            Err(_) => (old_stat_unit, old_range_len),
                        }
                    } else {
                        (old_stat_unit, old_range_len)
                    }
                } else {
                    (old_stat_unit, old_range_len)
                };
                let start_u_sec = grib2_unit_to_seconds(eff_unit as i64).unwrap_or(3600);
                let stat_u_sec = grib2_unit_to_seconds(su as i64).unwrap_or(3600);
                let offset = i128::from(eff_start) * i128::from(start_u_sec)
                    + i128::from(rl) * i128::from(stat_u_sec);
                (su, rl, offset)
            };

            if n_tr > 1 {
                s4.drain(stat_pos + 24..stat_pos + stat_len);
                let new_len = (s4.len() as u32).to_be_bytes();
                s4[0..4].copy_from_slice(&new_len);
            }
            write_statistical_block(
                &mut s4[stat_pos..stat_pos + 24],
                eff_year,
                eff_month,
                eff_day,
                eff_hour,
                eff_min,
                eff_sec,
                end_offset_sec,
                stat_unit,
                range_len,
                stat_proc,
                time_inc_type,
            )?;
        }
    } else if requested_stat_proc.is_some() {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "stepType promotion/demotion is only supported for PDT 4.0/4.1 <-> 4.8/4.11, got PDT 4.{pdt}"
            ),
        });
    }

    Ok(())
}

/// Clone Sections 1, 2 (optional), 3, and 4 from `template` (GRIB2 message bytes)
/// and re-encode Sections 5, 6, 7 for `values` using `packing`.
#[inline]
pub fn encode_from_template<'a>(
    template: &[u8],
    values: impl Into<InputValues<'a>>,
    packing: PackingSpec,
) -> Result<Vec<u8>, EncodeError> {
    let (bytes, _) = encode_from_template_with_full_options_inner(
        template,
        values.into(),
        &TemplateOverrides::default(),
        TemplatePacking::Explicit(packing),
        0,
        crate::encode::packing::EncodeOptions::default(),
        false,
    )?;
    Ok(bytes)
}

/// Clone Sections 1, 2 (optional), 3, and 4 from sub-message `sub_index` of `template`,
/// apply optional Section 0/1/4 `overrides`, resolve `packing` (explicit or inherited from
/// template Section 5), and re-encode Sections 5, 6, and 7 for `values`.
///
/// Section 2 (if present) and Section 3 are preserved bit-for-bit verbatim.
#[inline]
pub fn encode_from_template_with_options<'a>(
    template: &[u8],
    values: impl Into<InputValues<'a>>,
    overrides: &TemplateOverrides,
    packing: TemplatePacking,
    sub_index: usize,
) -> Result<Vec<u8>, EncodeError> {
    let (bytes, _) = encode_from_template_with_full_options_inner(
        template,
        values.into(),
        overrides,
        packing,
        sub_index,
        crate::encode::packing::EncodeOptions::default(),
        false,
    )?;
    Ok(bytes)
}

/// Clone `template` with overrides and optionally capture [`crate::decode::JumpInfo`] in one pass.
#[inline]
pub fn encode_from_template_with_options_and_jump_info<'a>(
    template: &[u8],
    values: impl Into<InputValues<'a>>,
    overrides: &TemplateOverrides,
    packing: TemplatePacking,
    sub_index: usize,
    capture_jump_info: bool,
) -> Result<(Vec<u8>, Option<crate::decode::JumpInfo>), EncodeError> {
    encode_from_template_with_full_options_inner(
        template,
        values.into(),
        overrides,
        packing,
        sub_index,
        crate::encode::packing::EncodeOptions::default(),
        capture_jump_info,
    )
}

/// Clone `template` with overrides, explicit [`crate::encode::packing::EncodeOptions`]
/// (including optional `quantize_bits` pre-filtering), and optional [`crate::decode::JumpInfo`] capture.
#[inline]
pub fn encode_from_template_with_full_options<'a>(
    template: &[u8],
    values: impl Into<InputValues<'a>>,
    overrides: &TemplateOverrides,
    packing: TemplatePacking,
    sub_index: usize,
    options: crate::encode::packing::EncodeOptions,
    capture_jump_info: bool,
) -> Result<(Vec<u8>, Option<crate::decode::JumpInfo>), EncodeError> {
    encode_from_template_with_full_options_inner(
        template,
        values.into(),
        overrides,
        packing,
        sub_index,
        options,
        capture_jump_info,
    )
}

fn encode_from_template_with_full_options_inner(
    template: &[u8],
    values: InputValues<'_>,
    overrides: &TemplateOverrides,
    packing: TemplatePacking,
    sub_index: usize,
    options: crate::encode::packing::EncodeOptions,
    capture_jump_info: bool,
) -> Result<(Vec<u8>, Option<crate::decode::JumpInfo>), EncodeError> {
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
    let mut patched_s2: Option<Vec<u8>> = None;
    let mut patched_s4: Option<Vec<u8>> = None;

    if overrides.has_sec1_overrides() {
        let mut v = tpl.sec1.to_vec();
        patch_section1(&mut v, overrides)?;
        patched_s1 = Some(v);
    }
    let s1_ref: &[u8] = patched_s1.as_deref().unwrap_or(tpl.sec1);

    if overrides.has_sec2_overrides() {
        let s2 = tpl.sec2.ok_or_else(|| EncodeError::InvalidTemplate {
            msg: "GRIB2 template has no Section 2 for local/MARS override".to_string(),
        })?;
        let mut v = s2.to_vec();
        patch_section2(&mut v, s1_ref, overrides)?;
        patched_s2 = Some(v);
    }
    let s2_ref: Option<&[u8]> = patched_s2.as_deref().or(tpl.sec2);

    if overrides.has_sec4_overrides() {
        let mut v = tpl.sec4.to_vec();
        patch_section4(&mut v, s1_ref, overrides)?;
        patched_s4 = Some(v);
    }
    let s4_ref: &[u8] = patched_s4.as_deref().unwrap_or(tpl.sec4);

    let cap = 16
        + s1_ref.len()
        + s2_ref.map_or(0, |s| s.len())
        + tpl.sec3.len()
        + s4_ref.len()
        + estimate_sections_5_6_7_len(values.len(), resolved_packing)
        + 4;
    let mut out = Vec::with_capacity(cap);
    out.resize(16, 0);
    out.extend_from_slice(s1_ref);
    if let Some(s2) = s2_ref {
        out.extend_from_slice(s2);
    }
    out.extend_from_slice(tpl.sec3);
    out.extend_from_slice(s4_ref);
    let mut jump_info = None;
    crate::encode::packing::append_grib2_sections_5_6_7_full_with_options(
        &mut out,
        values,
        resolved_packing,
        options,
        grid.ni,
        grid.nj,
        grid.pl.as_deref(),
        grid.j_points_are_consecutive,
        spectral_trunc,
        bifourier_trunc,
        capture_jump_info.then_some(&mut jump_info),
    )?;
    out.extend_from_slice(b"7777");
    let total_out_len = out.len() as u64;
    out[0..16].copy_from_slice(&build_section0(discipline, total_out_len));
    if let Some(ref mut ji) = jump_info {
        ji.msg_len = total_out_len;
    }
    Ok((out, jump_info))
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

    fn inject_sec2(raw_msg: &[u8], s2: &[u8]) -> Vec<u8> {
        let subs = scan_bytes(raw_msg);
        let s1 = subs[0].sections[1].unwrap().slice(raw_msg);
        let s3 = subs[0].sections[3].unwrap().slice(raw_msg);
        let s4 = subs[0].sections[4].unwrap().slice(raw_msg);
        let s5 = subs[0].sections[5].unwrap().slice(raw_msg);
        let s6 = subs[0].sections[6].unwrap().slice(raw_msg);
        let s7 = subs[0].sections[7].unwrap().slice(raw_msg);
        let mut out = Vec::new();
        out.resize(16, 0);
        out.extend_from_slice(s1);
        out.extend_from_slice(s2);
        out.extend_from_slice(s3);
        out.extend_from_slice(s4);
        out.extend_from_slice(s5);
        out.extend_from_slice(s6);
        out.extend_from_slice(s7);
        out.extend_from_slice(b"7777");
        let total = out.len() as u64;
        out[0..16].copy_from_slice(&build_section0(raw_msg[6], total));
        out
    }

    #[test]
    fn template_override_key_registry_and_flags() {
        assert!(is_supported_template_override_key("discipline"));
        assert!(is_supported_template_override_key("tablesVersion"));
        assert!(is_supported_template_override_key("marsClass"));
        assert!(is_supported_template_override_key("expver"));
        assert!(is_supported_template_override_key("hoursAfterDataCutoff"));
        assert!(is_supported_template_override_key("secondLevel"));
        assert!(is_supported_template_override_key("bottomLevel"));
        assert!(is_supported_template_override_key("perturbationNumber"));
        assert!(!is_supported_template_override_key("unknownNonExistentKey"));

        let empty = TemplateOverrides::default();
        assert!(empty.is_empty());
        assert!(!empty.has_sec1_overrides());
        assert!(!empty.has_sec2_overrides());
        assert!(!empty.has_sec4_overrides());

        let sec1_only = TemplateOverrides {
            tables_version: Some(33),
            ..Default::default()
        };
        assert!(!sec1_only.is_empty());
        assert!(sec1_only.has_sec1_overrides());
        assert!(!sec1_only.has_sec2_overrides());
        assert!(!sec1_only.has_sec4_overrides());

        let sec2_only = TemplateOverrides {
            mars_class: Some(23),
            ..Default::default()
        };
        assert!(!sec2_only.is_empty());
        assert!(!sec2_only.has_sec1_overrides());
        assert!(sec2_only.has_sec2_overrides());
        assert!(!sec2_only.has_sec4_overrides());
    }

    #[test]
    fn template_extended_section1_overrides_and_length_validation() {
        let spec = base_spec();
        let vals: Vec<f64> = (0..12).map(|i| 250.0 + i as f64).collect();
        let tpl = encode_grib2_message(
            &vals,
            &spec,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();

        let ov = TemplateOverrides {
            tables_version: Some(34),
            local_tables_version: Some(2),
            significance_of_reference_time: Some(3),
            production_status: Some(2),
            type_of_processed_data: Some(4),
            ..Default::default()
        };
        let cloned =
            encode_from_template_with_options(&tpl, &vals, &ov, TemplatePacking::default(), 0)
                .unwrap();
        let subs = scan_bytes(&cloned);
        let s1 = subs[0].sections[1].unwrap().slice(&cloned);
        assert_eq!(s1[9], 34);
        assert_eq!(s1[10], 2);
        assert_eq!(s1[11], 3);
        assert_eq!(s1[19], 2);
        assert_eq!(s1[20], 4);

        let mut short_s1 = vec![0u8; 19];
        short_s1[0..4].copy_from_slice(&19u32.to_be_bytes());
        short_s1[4] = 1;
        let err = patch_section1(&mut short_s1, &ov).unwrap_err();
        assert!(matches!(err, EncodeError::InvalidTemplate { .. }));
    }

    #[test]
    fn template_section2_mars_patching_centres_and_prefixes() {
        let vals: Vec<f64> = (0..12).map(|i| 250.0 + i as f64).collect();
        let mut spec98 = base_spec();
        spec98.centre = 98;
        let raw98 = encode_grib2_message(
            &vals,
            &spec98,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();

        // Missing Section 2 fails cleanly when Section 2 override is requested.
        let ov_missing = TemplateOverrides {
            mars_class: Some(23),
            ..Default::default()
        };
        let err_missing = encode_from_template_with_options(
            &raw98,
            &vals,
            &ov_missing,
            TemplatePacking::default(),
            0,
        )
        .unwrap_err();
        assert!(matches!(err_missing, EncodeError::InvalidTemplate { .. }));

        // Centre 98 standard ECMWF Section 2 with trailing custom payload preserved verbatim.
        let mut s2_98 = vec![
            0, 0, 0, 21, 2, // header (len=21)
            0, 1, // ldn = 1
            0, 1, // class = od (1)
            0, 9, // type = fc (9)
            4, 1, // stream = oper (1025)
            b'0', b'0', b'0', b'1', // expver = "0001"
            0xaa, 0xbb, 0xcc, 0xdd, // trailing local bytes
        ];
        let tpl98 = inject_sec2(&raw98, &s2_98);
        let ov98 = TemplateOverrides {
            local_definition_number: Some(15),
            mars_class: Some(23),    // ea
            mars_type: Some(2),      // an
            mars_stream: Some(1030), // enda
            experiment_version_number: Some(*b"0042"),
            ..Default::default()
        };
        let out98 =
            encode_from_template_with_options(&tpl98, &vals, &ov98, TemplatePacking::default(), 0)
                .unwrap();
        let subs98 = scan_bytes(&out98);
        let patched_s2_98 = subs98[0].sections[2].unwrap().slice(&out98);
        assert_eq!(patched_s2_98.len(), 21);
        assert_eq!(&patched_s2_98[5..7], &15u16.to_be_bytes());
        assert_eq!(&patched_s2_98[7..9], &23u16.to_be_bytes());
        assert_eq!(&patched_s2_98[9..11], &2u16.to_be_bytes());
        assert_eq!(&patched_s2_98[11..13], &1030u16.to_be_bytes());
        assert_eq!(&patched_s2_98[13..17], b"0042");
        assert_eq!(&patched_s2_98[17..21], &[0xaa, 0xbb, 0xcc, 0xdd]);
        let meta98 = extract_submessage_meta(&out98, &subs98[0], Registry::global(), false, true);
        let loc98 = meta98.local.as_ref().unwrap();
        assert_eq!(loc98.local_definition_number, Some(15));
        assert_eq!(loc98.mars_class.as_deref(), Some("ea"));
        assert_eq!(loc98.mars_type.as_deref(), Some("an"));
        assert_eq!(loc98.mars_stream.as_deref(), Some("enda"));
        assert_eq!(loc98.experiment_version_number.as_deref(), Some("0042"));

        // DestinE prefix (production_status=12, dataset=1, ver=1) + trailing bytes preserved.
        let mut spec_destine = base_spec();
        spec_destine.centre = 98;
        spec_destine.production_status = 12;
        let raw_destine = encode_grib2_message(
            &vals,
            &spec_destine,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        // DestinE Sec2: len(4)+2(1) + ver(2=1)+dataset(2=1) + 10B climate-dt + ldn(2=1) + class(2)+type(2)+stream(2)+expver(4)
        let s2_destine = vec![
            0, 0, 0, 31, 2, // 5 bytes
            0, 1, 0, 1, // ver=1, dataset=1 (4 bytes)
            0, 0, 0, 0, 2, 0, 0, 0xff, 0, 0, // climate-dt 10 bytes (prefix bytes)
            0, 1, // ldn = 1 at offset 19..21
            0, 1, // class = 1
            0, 9, // type = 9
            4, 1, // stream = 1025
            b'0', b'0', b'0', b'1', // expver
        ];
        let tpl_destine = inject_sec2(&raw_destine, &s2_destine);
        let ov_destine = TemplateOverrides {
            mars_class: Some(23),
            experiment_version_number: Some(*b"0009"),
            ..Default::default()
        };
        let out_destine = encode_from_template_with_options(
            &tpl_destine,
            &vals,
            &ov_destine,
            TemplatePacking::default(),
            0,
        )
        .unwrap();
        let subs_destine = scan_bytes(&out_destine);
        let ps2_d = subs_destine[0].sections[2].unwrap().slice(&out_destine);
        assert_eq!(&ps2_d[5..19], &s2_destine[5..19]);
        assert_eq!(&ps2_d[21..23], &23u16.to_be_bytes());
        assert_eq!(&ps2_d[27..31], b"0009");

        // Centre 82 (u8 class/type, u16 stream, 4B expver) + subCentre=98 delegation check.
        let mut spec82 = base_spec();
        spec82.centre = 82;
        let raw82 = encode_grib2_message(
            &vals,
            &spec82,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let s2_82 = vec![
            0, 0, 0, 16, 2, // 5 bytes
            0, 1, // ldn = 1
            1, // class (u8)
            9, // type (u8)
            4, 1, // stream (u16)
            b'0', b'0', b'0', b'1', // expver (4B)
            0x7f, // trailing byte
        ];
        let tpl82 = inject_sec2(&raw82, &s2_82);
        let ov82 = TemplateOverrides {
            mars_class: Some(23),
            mars_type: Some(2),
            mars_stream: Some(1030),
            experiment_version_number: Some(*b"8201"),
            ..Default::default()
        };
        let out82 =
            encode_from_template_with_options(&tpl82, &vals, &ov82, TemplatePacking::default(), 0)
                .unwrap();
        let subs82 = scan_bytes(&out82);
        let ps2_82 = subs82[0].sections[2].unwrap().slice(&out82);
        assert_eq!(ps2_82[7], 23);
        assert_eq!(ps2_82[8], 2);
        assert_eq!(&ps2_82[9..11], &1030u16.to_be_bytes());
        assert_eq!(&ps2_82[11..15], b"8201");
        assert_eq!(ps2_82[15], 0x7f);

        // Centre 82 u8 overflow returns InvalidParameter.
        let ov82_overflow = TemplateOverrides {
            mars_class: Some(300),
            ..Default::default()
        };
        let err_ov = encode_from_template_with_options(
            &tpl82,
            &vals,
            &ov82_overflow,
            TemplatePacking::default(),
            0,
        )
        .unwrap_err();
        assert!(matches!(err_ov, EncodeError::InvalidParameter { .. }));

        // ldn == 0 rejects MARS override.
        s2_98[5..7].copy_from_slice(&0u16.to_be_bytes());
        let tpl_ldn0 = inject_sec2(&raw98, &s2_98);
        let err_ldn0 = encode_from_template_with_options(
            &tpl_ldn0,
            &vals,
            &ov_missing,
            TemplatePacking::default(),
            0,
        )
        .unwrap_err();
        assert!(matches!(err_ldn0, EncodeError::InvalidTemplate { .. }));
    }

    #[test]
    fn template_sec4_process_cutoff_and_second_surface_layers() {
        let spec = base_spec();
        let vals: Vec<f64> = (0..12).map(|i| 250.0 + i as f64).collect();
        let tpl = encode_grib2_message(
            &vals,
            &spec,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();

        // 1. Process/cutoff + typeOfLevel="surface" WITH explicit second surface overrides
        //    (must NOT be wiped out by single-surface clearing).
        let ov1 = TemplateOverrides {
            type_of_generating_process: Some(4),
            background_process: Some(12),
            generating_process_identifier: Some(99),
            hours_after_data_cutoff: Some(3),
            minutes_after_data_cutoff: Some(45),
            type_of_level: Some("surface".to_string()),
            type_of_second_fixed_surface: Some(100),
            second_level: Some(850.0),
            ..Default::default()
        };
        let out1 =
            encode_from_template_with_options(&tpl, &vals, &ov1, TemplatePacking::default(), 0)
                .unwrap();
        let subs1 = scan_bytes(&out1);
        let s4_1 = subs1[0].sections[4].unwrap().slice(&out1);
        assert_eq!(u32_be(&s4_1[0..4]) as usize, s4_1.len());
        assert_eq!(s4_1[11], 4);
        assert_eq!(s4_1[12], 12);
        assert_eq!(s4_1[13], 99);
        assert_eq!(u16_be(&s4_1[14..16]), 3);
        assert_eq!(s4_1[16], 45);
        assert_eq!(s4_1[22], 1);
        assert_eq!(s4_1[28], 100);
        assert_eq!(s4_1[29], 0);
        assert_eq!(u32_be(&s4_1[30..34]), 85_000);

        // 2. Layer override: depthBelowLandLayer with level=0.07, second_level=0.28.
        let ov2 = TemplateOverrides {
            type_of_level: Some("depthBelowLandLayer".to_string()),
            level: Some(0.07),
            second_level: Some(0.28),
            ..Default::default()
        };
        let out2 =
            encode_from_template_with_options(&tpl, &vals, &ov2, TemplatePacking::default(), 0)
                .unwrap();
        let subs2 = scan_bytes(&out2);
        let meta2 = extract_submessage_meta(&out2, &subs2[0], Registry::global(), false, true);
        assert_eq!(meta2.resolved.type_of_level, "depthBelowLandLayer");

        // 3. isobaricInhPa + second_level=1000.0 without explicit type_of_second_fixed_surface -> isobaricLayer.
        let ov3 = TemplateOverrides {
            type_of_level: Some("isobaricInhPa".to_string()),
            level: Some(500.0),
            second_level: Some(1000.0),
            ..Default::default()
        };
        let out3 =
            encode_from_template_with_options(&tpl, &vals, &ov3, TemplatePacking::default(), 0)
                .unwrap();
        let subs3 = scan_bytes(&out3);
        let meta3 = extract_submessage_meta(&out3, &subs3[0], Registry::global(), false, true);
        assert_eq!(meta3.resolved.type_of_level, "isobaricLayer");

        // 4. Explicit scaleFactorOfSecondFixedSurface / scaledValueOfSecondFixedSurface (Some(None) & Some(Some(_))).
        let ov4 = TemplateOverrides {
            scale_factor_of_second_fixed_surface: Some(Some(-2)),
            scaled_value_of_second_fixed_surface: Some(Some(42)),
            ..Default::default()
        };
        let out4 =
            encode_from_template_with_options(&out3, &vals, &ov4, TemplatePacking::default(), 0)
                .unwrap();
        let subs4 = scan_bytes(&out4);
        let s4_4 = subs4[0].sections[4].unwrap().slice(&out4);
        assert_eq!(s4_4[29], encode_signed1(-2).unwrap());
        assert_eq!(u32_be(&s4_4[30..34]), 42);

        let ov5 = TemplateOverrides {
            scale_factor_of_second_fixed_surface: Some(None),
            scaled_value_of_second_fixed_surface: Some(None),
            ..Default::default()
        };
        let out5 =
            encode_from_template_with_options(&out4, &vals, &ov5, TemplatePacking::default(), 0)
                .unwrap();
        let subs5 = scan_bytes(&out5);
        let s4_5 = subs5[0].sections[4].unwrap().slice(&out5);
        assert_eq!(s4_5[29], 0xff);
        assert_eq!(u32_be(&s4_5[30..34]), 0xffff_ffff);
    }

    #[test]
    fn template_ensemble_promotion_and_pv_preservation() {
        let vals: Vec<f64> = (0..12).map(|i| 250.0 + i as f64).collect();

        // Start with PDT 4.0 + pv coordinates.
        let mut spec0 = base_spec();
        spec0.pv = vec![1.0, 2.0, 3.0, 4.0];
        let tpl0 = encode_grib2_message(
            &vals,
            &spec0,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();

        // Promote 4.0 -> 4.1 via perturbation_number + totalNumber (auto typeOfEnsembleForecast = 3).
        let ov_0_to_1 = TemplateOverrides {
            perturbation_number: Some(7),
            number_of_forecasts_in_ensemble: Some(50),
            ..Default::default()
        };
        let out1 = encode_from_template_with_options(
            &tpl0,
            &vals,
            &ov_0_to_1,
            TemplatePacking::default(),
            0,
        )
        .unwrap();
        let subs1 = scan_bytes(&out1);
        let s4_1 = subs1[0].sections[4].unwrap().slice(&out1);
        assert_eq!(u32_be(&s4_1[0..4]) as usize, s4_1.len());
        assert_eq!(u16_be(&s4_1[7..9]), 1);
        assert_eq!(s4_1[34], 3);
        assert_eq!(s4_1[35], 7);
        assert_eq!(s4_1[36], 50);
        let meta1 = extract_submessage_meta(&out1, &subs1[0], Registry::global(), false, true);
        assert_eq!(meta1.pv.as_deref(), Some(&[1.0, 2.0, 3.0, 4.0][..]));

        // Promote 4.0 -> 4.11 in one shot (ensemble + statistical) preserving pv.
        let ov_0_to_11 = TemplateOverrides {
            type_of_ensemble_forecast: Some(2),
            perturbation_number: Some(0),
            number_of_forecasts_in_ensemble: Some(51),
            step_type: Some("accum".to_string()),
            start_step: Some(0),
            end_step: Some(6),
            ..Default::default()
        };
        let out11 = encode_from_template_with_options(
            &tpl0,
            &vals,
            &ov_0_to_11,
            TemplatePacking::default(),
            0,
        )
        .unwrap();
        let subs11 = scan_bytes(&out11);
        let s4_11 = subs11[0].sections[4].unwrap().slice(&out11);
        assert_eq!(u32_be(&s4_11[0..4]) as usize, s4_11.len());
        assert_eq!(u16_be(&s4_11[7..9]), 11);
        assert_eq!(s4_11[34], 2);
        assert_eq!(s4_11[35], 0);
        assert_eq!(s4_11[36], 51);
        let meta11 = extract_submessage_meta(&out11, &subs11[0], Registry::global(), false, true);
        assert_eq!(meta11.resolved.step_type, "accum");
        assert_eq!(meta11.resolved.end_step, gribx_registry::StepValue::Int(6));
        assert_eq!(meta11.pv.as_deref(), Some(&[1.0, 2.0, 3.0, 4.0][..]));

        // Start with PDT 4.8 + pv coordinates and promote 4.8 -> 4.11 (preserving statistical block + pv).
        let mut spec8 = base_spec();
        spec8.pv = vec![10.0, 20.0];
        spec8.statistical = Some(StatisticalSpec {
            type_of_statistical_processing: 1,
            end_step: 12,
            type_of_time_increment: 2,
        });
        let tpl8 = encode_grib2_message(
            &vals,
            &spec8,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();

        let ov_8_to_11 = TemplateOverrides {
            perturbation_number: Some(0),
            number_of_forecasts_in_ensemble: Some(25),
            ..Default::default()
        };
        let out_8_to_11 = encode_from_template_with_options(
            &tpl8,
            &vals,
            &ov_8_to_11,
            TemplatePacking::default(),
            0,
        )
        .unwrap();
        let subs_8_11 = scan_bytes(&out_8_to_11);
        let s4_8_11 = subs_8_11[0].sections[4].unwrap().slice(&out_8_to_11);
        assert_eq!(u32_be(&s4_8_11[0..4]) as usize, s4_8_11.len());
        assert_eq!(u16_be(&s4_8_11[7..9]), 11);
        assert_eq!(s4_8_11[34], 1); // pert == 0 -> type 1
        assert_eq!(s4_8_11[35], 0);
        assert_eq!(s4_8_11[36], 25);
        let meta_8_11 =
            extract_submessage_meta(&out_8_to_11, &subs_8_11[0], Registry::global(), false, true);
        assert_eq!(meta_8_11.resolved.step_type, "accum");
        assert_eq!(
            meta_8_11.resolved.end_step,
            gribx_registry::StepValue::Int(12)
        );
        assert_eq!(meta_8_11.pv.as_deref(), Some(&[10.0, 20.0][..]));

        // In-place patch on PDT 4.11.
        let ov_inplace = TemplateOverrides {
            perturbation_number: Some(9),
            ..Default::default()
        };
        let out_inplace = encode_from_template_with_options(
            &out_8_to_11,
            &vals,
            &ov_inplace,
            TemplatePacking::default(),
            0,
        )
        .unwrap();
        let subs_ip = scan_bytes(&out_inplace);
        let s4_ip = subs_ip[0].sections[4].unwrap().slice(&out_inplace);
        assert_eq!(u16_be(&s4_ip[7..9]), 11);
        assert_eq!(s4_ip[34], 1);
        assert_eq!(s4_ip[35], 9);
        assert_eq!(s4_ip[36], 25);
    }

    #[test]
    fn statistical_interval_overrides_work_beyond_pdt_8_and_11_and_53_missing_laplacian() {
        use crate::encode::encode_grib2_message;
        use crate::encode::sections::{EnsembleSpec, Grib2EncodeSpec, GridSpec, StatisticalSpec};
        use crate::pdt_ext::{build_extended_section4, ExtendedPdtSpec};

        let vals = [1.0_f64, 2.0, 3.0, 4.0];
        let mut base = Grib2EncodeSpec {
            year: 2026,
            month: 4,
            day: 1,
            hour: 0,
            forecast_time: 0,
            statistical: Some(StatisticalSpec {
                type_of_statistical_processing: 1,
                end_step: 6,
                type_of_time_increment: 2,
            }),
            grid: GridSpec::RegularLl {
                ni: 2,
                nj: 2,
                lat_first: 10.0,
                lat_last: 0.0,
                lon_first: 0.0,
                lon_last: 10.0,
                di: Some(10.0),
                dj: Some(10.0),
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Default::default()
        };

        for ext in [
            ExtendedPdtSpec::DerivedEnsemble {
                derived_forecast: 0,
                number_of_forecasts_in_ensemble: 20,
                statistical: base.statistical,
            },
            ExtendedPdtSpec::Probability {
                forecast_probability_number: 1,
                total_number_of_forecast_probabilities: 2,
                probability_type: 1,
                lower_limit: Some(0.0),
                upper_limit: Some(10.0),
                statistical: base.statistical,
            },
            ExtendedPdtSpec::Percentile {
                percentile_value: 90,
                statistical: base.statistical,
            },
            ExtendedPdtSpec::Chemical {
                constituent_type: 5,
                ensemble: Some(EnsembleSpec {
                    type_of_ensemble_forecast: 3,
                    perturbation_number: 2,
                    number_of_forecasts_in_ensemble: 10,
                }),
                statistical: base.statistical,
            },
        ] {
            let s4_ext = build_extended_section4(&base, &ext).unwrap();
            let mut tpl = Vec::new();
            let s1 = crate::encode::sections::build_section1(&base);
            let s3 = crate::encode::sections::build_section3(&base).unwrap();
            tpl.extend_from_slice(&[0u8; 16]);
            tpl.extend_from_slice(&s1);
            tpl.extend_from_slice(&s3);
            tpl.extend_from_slice(&s4_ext);
            crate::encode::packing::append_grib2_sections_5_6_7(
                &mut tpl,
                InputValues::F64(&vals[..]),
                PackingSpec::Simple {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                },
                None,
                None,
            )
            .unwrap();
            tpl.extend_from_slice(b"7777");
            let total_len = tpl.len() as u64;
            tpl[0..16].copy_from_slice(&build_section0(base.discipline, total_len));

            let ov = TemplateOverrides {
                start_step: Some(6),
                end_step: Some(18),
                step_type: Some("avg".to_string()),
                ..Default::default()
            };
            let out = encode_from_template_with_options(
                &tpl,
                &vals[..],
                &ov,
                TemplatePacking::default(),
                0,
            )
            .unwrap();
            let subs = scan_bytes(&out);
            let meta = extract_submessage_meta(&out, &subs[0], Registry::global(), false, true);
            assert_eq!(meta.resolved.step_type, "avg");
            assert_eq!(meta.resolved.start_step, gribx_registry::StepValue::Int(6));
            assert_eq!(meta.resolved.end_step, gribx_registry::StepValue::Int(18));
            assert_eq!(meta.resolved.validity_date, 20260401);
            assert_eq!(meta.resolved.validity_time, 1800);
        }

        // Verify DRT 5.53 missing laplacianScalingFactor ([0xff; 4]) resolves to None.
        let mut s5_53 = vec![0u8; 35];
        s5_53[9..11].copy_from_slice(&53u16.to_be_bytes());
        s5_53[19] = 16;
        s5_53[22..26].copy_from_slice(&[0xff; 4]);
        s5_53[34] = 1;
        let packing =
            resolve_template_packing(Some(&s5_53), None, None, InputValues::F64(&vals[..]))
                .unwrap();
        match packing {
            PackingSpec::BifourierComplex { laplacian_bits, .. } => {
                assert_eq!(laplacian_bits, None);
            }
            other => panic!("expected BifourierComplex, got {other:?}"),
        }
        let _ = encode_grib2_message(
            &vals[..],
            &base,
            PackingSpec::Simple {
                bits_per_value: 8,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        base.forecast_time = 0;
    }

    #[test]
    fn template_generalized_vertical_and_surface_nv_stripping() {
        use crate::encode::encode_grib2_message;
        use crate::grid::GenVertHeightCoords;

        let vals = [270.0_f64, 271.0, 272.0, 273.0];
        let mut sfc_spec = base_spec();
        sfc_spec.grid = GridSpec::RegularLl {
            ni: 2,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: Some(10.0),
            dj: Some(10.0),
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let packing = PackingSpec::Simple {
            bits_per_value: 16,
            decimal_scale_factor: 0,
        };
        let sfc_tpl = encode_grib2_message(&vals[..], &sfc_spec, packing).unwrap();

        // 1. Patch surface template -> generalVertical (150) with NV=6 tail
        let uuid = [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba,
            0xdc, 0xfe,
        ];
        let to_gv = TemplateOverrides {
            type_of_level: Some("generalVertical".to_string()),
            level: Some(15.0),
            nlev: Some(90.0),
            number_of_vgrid_used: Some(2.0),
            uuid_of_vgrid: Some(uuid),
            ..Default::default()
        };
        let gv_msg = encode_from_template_with_options(
            &sfc_tpl,
            &vals[..],
            &to_gv,
            TemplatePacking::default(),
            0,
        )
        .unwrap();
        let gv_subs = scan_bytes(&gv_msg);
        let gv_s4 = gv_subs[0].sections[4].unwrap().slice(&gv_msg);
        assert_eq!(gv_s4.len(), 58);
        assert_eq!(u16_be(&gv_s4[5..7]), 6);
        assert_eq!(gv_s4[22], 150);
        let gv_meta =
            extract_submessage_meta(&gv_msg, &gv_subs[0], Registry::global(), false, true);
        assert_eq!(gv_meta.resolved.type_of_level, "generalVertical");
        assert_eq!(gv_meta.resolved.level, 15.0);
        assert!(!gv_meta.pv_present());
        assert!(gv_meta.pv.is_none());
        assert_eq!(
            gv_meta.gen_vert_height_coords,
            Some(GenVertHeightCoords {
                nlev: 90.0,
                number_of_vgrid_used: 2.0,
                uuid_of_vgrid: uuid,
            })
        );

        // 2. Patch generalVertical -> generalVertical updating only nlev preserves uuidOfVGrid & numberOfVGridUsed
        let update_nlev = TemplateOverrides {
            nlev: Some(120.0),
            ..Default::default()
        };
        let gv_updated = encode_from_template_with_options(
            &gv_msg,
            &vals[..],
            &update_nlev,
            TemplatePacking::default(),
            0,
        )
        .unwrap();
        let gv_upd_subs = scan_bytes(&gv_updated);
        let gv_upd_meta = extract_submessage_meta(
            &gv_updated,
            &gv_upd_subs[0],
            Registry::global(),
            false,
            true,
        );
        assert_eq!(
            gv_upd_meta.gen_vert_height_coords,
            Some(GenVertHeightCoords {
                nlev: 120.0,
                number_of_vgrid_used: 2.0,
                uuid_of_vgrid: uuid,
            })
        );

        // 3. Patch Level 150 -> surface clears NV=0 and strips trailing 24 bytes
        let to_surface = TemplateOverrides {
            type_of_level: Some("surface".to_string()),
            ..Default::default()
        };
        let sfc_from_gv = encode_from_template_with_options(
            &gv_msg,
            &vals[..],
            &to_surface,
            TemplatePacking::default(),
            0,
        )
        .unwrap();
        let sfg_subs = scan_bytes(&sfc_from_gv);
        let sfg_s4 = sfg_subs[0].sections[4].unwrap().slice(&sfc_from_gv);
        assert_eq!(sfg_s4.len(), 34);
        assert_eq!(u16_be(&sfg_s4[5..7]), 0);
        assert_eq!(sfg_s4[22], 1);
        let sfg_meta =
            extract_submessage_meta(&sfc_from_gv, &sfg_subs[0], Registry::global(), false, true);
        assert_eq!(sfg_meta.resolved.type_of_level, "surface");
        assert!(!sfg_meta.pv_present());
        assert!(sfg_meta.pv.is_none());
        assert!(sfg_meta.gen_vert_height_coords.is_none());

        // 4. Patch hybrid (NV=6) -> surface clears NV=0 and strips trailing 24 bytes
        let mut hyb_spec = sfc_spec.clone();
        hyb_spec.type_of_first_fixed_surface = 105;
        hyb_spec.scale_factor_of_first_fixed_surface = Some(0);
        hyb_spec.scaled_value_of_first_fixed_surface = Some(2);
        hyb_spec.pv = vec![0.0, 5000.0, 10000.0, 0.0, 0.25, 1.0];
        let hyb_tpl = encode_grib2_message(&vals[..], &hyb_spec, packing).unwrap();
        let sfc_from_hyb = encode_from_template_with_options(
            &hyb_tpl,
            &vals[..],
            &to_surface,
            TemplatePacking::default(),
            0,
        )
        .unwrap();
        let sfh_subs = scan_bytes(&sfc_from_hyb);
        let sfh_s4 = sfh_subs[0].sections[4].unwrap().slice(&sfc_from_hyb);
        assert_eq!(sfh_s4.len(), 34);
        assert_eq!(u16_be(&sfh_s4[5..7]), 0);
        assert_eq!(sfh_s4[22], 1);
        let sfh_meta =
            extract_submessage_meta(&sfc_from_hyb, &sfh_subs[0], Registry::global(), false, true);
        assert_eq!(sfh_meta.resolved.type_of_level, "surface");
        assert!(!sfh_meta.pv_present());
        assert!(sfh_meta.pv.is_none());

        // 5. Reject malformed short Section 4 missing its NV=6 trailing 24 bytes
        let mut short_pdt0 = sfc_tpl.clone();
        let p0_subs = scan_bytes(&short_pdt0);
        let p0_s4_off = p0_subs[0].sections[4].unwrap().offset;
        short_pdt0[p0_s4_off + 5..p0_s4_off + 7].copy_from_slice(&6u16.to_be_bytes());
        short_pdt0[p0_s4_off + 22] = 150;
        assert!(matches!(
            encode_from_template_with_options(
                &short_pdt0,
                &vals[..],
                &to_surface,
                TemplatePacking::default(),
                0,
            ),
            Err(EncodeError::InvalidTemplate { .. })
        ));
        assert!(matches!(
            encode_from_template_with_options(
                &short_pdt0,
                &vals[..],
                &to_gv,
                TemplatePacking::default(),
                0,
            ),
            Err(EncodeError::InvalidTemplate { .. })
        ));

        let mut pdt8_spec = sfc_spec;
        pdt8_spec.statistical = Some(crate::encode::sections::StatisticalSpec {
            type_of_statistical_processing: 1,
            end_step: 6,
            type_of_time_increment: 2,
        });
        let mut short_pdt8 = encode_grib2_message(&vals[..], &pdt8_spec, packing).unwrap();
        let p8_subs = scan_bytes(&short_pdt8);
        let p8_s4_off = p8_subs[0].sections[4].unwrap().offset;
        short_pdt8[p8_s4_off + 5..p8_s4_off + 7].copy_from_slice(&6u16.to_be_bytes());
        short_pdt8[p8_s4_off + 22] = 150;
        assert!(matches!(
            encode_from_template_with_options(
                &short_pdt8,
                &vals[..],
                &to_surface,
                TemplatePacking::default(),
                0,
            ),
            Err(EncodeError::InvalidTemplate { .. })
        ));
    }

    #[test]
    fn template_override_entire_atmosphere_and_atmosphere() {
        use crate::encode::encode_grib2_message;

        let vals = [270.0_f64, 271.0, 272.0, 273.0];
        let mut pl_spec = base_spec();
        pl_spec.grid = GridSpec::RegularLl {
            ni: 2,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: Some(10.0),
            dj: Some(10.0),
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        pl_spec.type_of_first_fixed_surface = 100;
        pl_spec.scale_factor_of_first_fixed_surface = Some(0);
        pl_spec.scaled_value_of_first_fixed_surface = Some(50000);
        let packing = PackingSpec::Simple {
            bits_per_value: 16,
            decimal_scale_factor: 0,
        };
        let pl_tpl = encode_grib2_message(&vals[..], &pl_spec, packing).unwrap();

        let to_entire = TemplateOverrides {
            type_of_level: Some("entireAtmosphere".to_string()),
            level: Some(0.0),
            ..Default::default()
        };
        let entire_msg = encode_from_template_with_options(
            &pl_tpl,
            &vals[..],
            &to_entire,
            TemplatePacking::default(),
            0,
        )
        .unwrap();
        let e_subs = scan_bytes(&entire_msg);
        let e_s4 = e_subs[0].sections[4].unwrap().slice(&entire_msg);
        assert_eq!(e_s4[22], 1);
        assert_eq!(&e_s4[23..28], &[0xff; 5]);
        assert_eq!(e_s4[28], 8);
        assert_eq!(&e_s4[29..34], &[0xff; 5]);
        let e_meta =
            extract_submessage_meta(&entire_msg, &e_subs[0], Registry::global(), false, true);
        assert_eq!(e_meta.resolved.type_of_level, "entireAtmosphere");
        assert_eq!(e_meta.resolved.level, 0.0);
        let hints = inspect_template_hints(&entire_msg, 0).unwrap();
        assert_eq!(hints.type_of_first_fixed_surface, Some(1));
        assert_eq!(hints.type_of_second_fixed_surface, Some(8));

        let to_atmo = TemplateOverrides {
            type_of_level: Some("atmosphere".to_string()),
            ..Default::default()
        };
        let atmo_msg = encode_from_template_with_options(
            &entire_msg,
            &vals[..],
            &to_atmo,
            TemplatePacking::default(),
            0,
        )
        .unwrap();
        let a_subs = scan_bytes(&atmo_msg);
        let a_s4 = a_subs[0].sections[4].unwrap().slice(&atmo_msg);
        assert_eq!(a_s4[22], 10);
        assert_eq!(&a_s4[23..28], &[0xff; 5]);
        assert_eq!(a_s4[28], 255);
        assert_eq!(&a_s4[29..34], &[0xff; 5]);
        let a_meta =
            extract_submessage_meta(&atmo_msg, &a_subs[0], Registry::global(), false, true);
        assert_eq!(a_meta.resolved.type_of_level, "atmosphere");
        assert_eq!(a_meta.resolved.level, 0.0);
    }

    #[test]
    fn inspect_template_hints_handles_extended_stat_proc_codes() {
        use crate::encode::{encode_grib2_message, Grib2EncodeSpec, PackingSpec, StatisticalSpec};

        let vals = [1.0_f64];
        let packing = PackingSpec::Simple {
            bits_per_value: 16,
            decimal_scale_factor: 0,
        };
        for (code, expected) in [
            (100u8, Some("severity")),
            (101u8, Some("mode")),
            (102u8, Some("index")),
            (255u8, Some("instant")),
        ] {
            let mut spec = Grib2EncodeSpec::default();
            spec.statistical = Some(StatisticalSpec {
                type_of_statistical_processing: code,
                end_step: 6,
                type_of_time_increment: 2,
            });
            let msg = encode_grib2_message(&vals[..], &spec, packing).unwrap();
            let hints = inspect_template_hints(&msg, 0).unwrap();
            assert_eq!(hints.step_type, expected, "code={code}");
        }
    }
}
