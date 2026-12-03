//! Extended GRIB2 Section 4 Product Definition Templates (read & write) for Issue #10.
//!
//! - Read: PDT `4.32`, `4.33`, `4.34` (Simulated / Synthetic Satellite Products)
//! - Write: PDT `4.2`/`4.12` (Derived ensemble), `4.5`/`4.9` (Probability),
//!   `4.6`/`4.10` (Percentile), `4.40`..=`4.43` (Atmospheric chemical constituents),
//!   and `4.44`/`4.48` (Aerosols)
//! - Dual-surface layer encoder: `depthBelowLandLayer`, `isobaricLayer`,
//!   `sigmaLayer`, `hybridLayer`

use gribx_registry::time::compute_validity_datetime;

use crate::bitstream::{codes_pow10, signed1_opt, signed4, u16_be, u32_opt};
use crate::encode::packing::{encode_signed1, encode_signed4};
use crate::encode::sections::{
    encode_surface_level, EnsembleSpec, Grib2EncodeSpec, StatisticalSpec,
};
use crate::error::EncodeError;

/// One spectral band entry inside GRIB2 PDT `4.32`, `4.33`, or `4.34`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralBandInfo {
    pub satellite_series: u16,
    pub satellite_number: u16,
    pub instrument_type: u16,
    pub scale_factor_of_central_wave_number: Option<i8>,
    pub scaled_value_of_central_wave_number: Option<u32>,
    /// Central wave number in `m^-1` (`scaled_value * 10^(-scale_factor)`).
    pub central_wavenumber_per_m: Option<f64>,
    /// Central wavelength in metres (`1.0 / central_wavenumber_per_m`).
    pub central_wavelength_metres: Option<f64>,
    /// Central wavelength in micrometres (`1e6 / central_wavenumber_per_m`).
    pub central_wavelength_um: Option<f64>,
}

/// Parsed metadata for GRIB2 PDT `4.32`, `4.33`, and `4.34` (Simulated Satellite Products).
#[derive(Debug, Clone, PartialEq)]
pub struct SatellitePdtInfo {
    pub pdt: u16,
    pub parameter_category: u8,
    pub parameter_number: u8,
    pub type_of_generating_process: u8,
    pub background_process: u8,
    pub generating_process_identifier: u8,
    pub indicator_of_unit_of_time_range: u8,
    pub forecast_time: i32,
    pub nb: u8,
    pub bands: Vec<SpectralBandInfo>,
    /// First band convenience fields (`None` if `nb == 0`).
    pub satellite_series: Option<u16>,
    pub satellite_number: Option<u16>,
    pub instrument_type: Option<u16>,
    pub scale_factor_of_central_wave_number: Option<i8>,
    pub scaled_value_of_central_wave_number: Option<u32>,
    pub central_wavenumber_per_m: Option<f64>,
    pub central_wavelength_metres: Option<f64>,
    pub central_wavelength_um: Option<f64>,
    /// Ensemble metadata present in PDT `4.33` and `4.34`.
    pub type_of_ensemble_forecast: Option<u8>,
    pub perturbation_number: Option<u8>,
    pub number_of_forecasts_in_ensemble: Option<u8>,
}

impl SatellitePdtInfo {
    /// Return the spectral band at `index`, if present.
    #[inline]
    pub fn band(&self, index: usize) -> Option<&SpectralBandInfo> {
        self.bands.get(index)
    }

    /// Find the first spectral band matching `(satellite_series, satellite_number, instrument_type)`.
    pub fn find_band(
        &self,
        satellite_series: u16,
        satellite_number: u16,
        instrument_type: u16,
    ) -> Option<&SpectralBandInfo> {
        self.bands.iter().find(|b| {
            b.satellite_series == satellite_series
                && b.satellite_number == satellite_number
                && b.instrument_type == instrument_type
        })
    }
}

/// Parse GRIB2 Section 4 template body (`&sec4[9..]`) for PDT `4.32`, `4.33`, or `4.34`.
pub fn parse_grib2_satellite_pdt(pdt: i64, body: &[u8]) -> Option<SatellitePdtInfo> {
    if !matches!(pdt, 32..=34) || body.len() < 14 {
        return None;
    }
    let nb = body[13];
    let bands_end = 14usize.checked_add((nb as usize) * 11)?;
    if body.len() < bands_end {
        return None;
    }

    let mut bands = Vec::with_capacity(nb as usize);
    for idx in 0..(nb as usize) {
        let off = 14 + idx * 11;
        let b = &body[off..off + 11];
        let satellite_series = u16_be(&b[0..2]);
        let satellite_number = u16_be(&b[2..4]);
        let instrument_type = u16_be(&b[4..6]);
        let scale_factor = signed1_opt(b[6]).map(|v| v as i8);
        let scaled_value = u32_opt(&b[7..11]).map(|v| v as u32);
        let central_wavenumber_per_m = match (scale_factor, scaled_value) {
            (Some(sf), Some(sv)) => Some((sv as f64) * codes_pow10(-(sf as i64))),
            _ => None,
        };
        let (central_wavelength_metres, central_wavelength_um) = match central_wavenumber_per_m {
            Some(wn) if wn > 0.0 => (Some(1.0 / wn), Some(1_000_000.0 / wn)),
            _ => (None, None),
        };
        bands.push(SpectralBandInfo {
            satellite_series,
            satellite_number,
            instrument_type,
            scale_factor_of_central_wave_number: scale_factor,
            scaled_value_of_central_wave_number: scaled_value,
            central_wavenumber_per_m,
            central_wavelength_metres,
            central_wavelength_um,
        });
    }

    let (type_of_ensemble_forecast, perturbation_number, number_of_forecasts_in_ensemble) =
        if matches!(pdt, 33 | 34) && body.len() >= bands_end + 3 {
            (
                Some(body[bands_end]),
                Some(body[bands_end + 1]),
                Some(body[bands_end + 2]),
            )
        } else {
            (None, None, None)
        };

    let first = bands.first();
    Some(SatellitePdtInfo {
        pdt: pdt as u16,
        parameter_category: body[0],
        parameter_number: body[1],
        type_of_generating_process: body[2],
        background_process: body[3],
        generating_process_identifier: body[4],
        indicator_of_unit_of_time_range: body[8],
        forecast_time: signed4(&body[9..13]) as i32,
        nb,
        satellite_series: first.map(|b| b.satellite_series),
        satellite_number: first.map(|b| b.satellite_number),
        instrument_type: first.map(|b| b.instrument_type),
        scale_factor_of_central_wave_number: first
            .and_then(|b| b.scale_factor_of_central_wave_number),
        scaled_value_of_central_wave_number: first
            .and_then(|b| b.scaled_value_of_central_wave_number),
        central_wavenumber_per_m: first.and_then(|b| b.central_wavenumber_per_m),
        central_wavelength_metres: first.and_then(|b| b.central_wavelength_metres),
        central_wavelength_um: first.and_then(|b| b.central_wavelength_um),
        bands,
        type_of_ensemble_forecast,
        perturbation_number,
        number_of_forecasts_in_ensemble,
    })
}

/// Wavelength interval specification for aerosol optical properties (PDT `4.48`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WavelengthIntervalSpec {
    pub type_of_wavelength_interval: u8,
    pub first_wavelength: Option<f64>,
    pub second_wavelength: Option<f64>,
}

/// Extended GRIB2 Section 4 Product Definition Template specification for encoding.
#[derive(Debug, Clone)]
pub enum ExtendedPdtSpec {
    /// PDT `4.2` (instant) or `4.12` (statistical interval): Derived forecasts based on all ensemble members.
    DerivedEnsemble {
        derived_forecast: u8,
        number_of_forecasts_in_ensemble: u8,
        statistical: Option<StatisticalSpec>,
    },
    /// PDT `4.5` (instant) or `4.9` (statistical interval): Probability forecasts.
    Probability {
        forecast_probability_number: u8,
        total_number_of_forecast_probabilities: u8,
        probability_type: u8,
        lower_limit: Option<f64>,
        upper_limit: Option<f64>,
        statistical: Option<StatisticalSpec>,
    },
    /// PDT `4.6` (instant) or `4.10` (statistical interval): Percentile forecasts.
    Percentile {
        percentile_value: u8,
        statistical: Option<StatisticalSpec>,
    },
    /// PDT `4.40` / `4.41` / `4.42` / `4.43`: Atmospheric chemical constituents.
    Chemical {
        constituent_type: u16,
        ensemble: Option<EnsembleSpec>,
        statistical: Option<StatisticalSpec>,
    },
    /// PDT `4.44` (size interval) or `4.48` (size + wavelength interval): Aerosols.
    Aerosol {
        aerosol_type: u16,
        type_of_size_interval: u8,
        first_size: Option<f64>,
        second_size: Option<f64>,
        wavelength_interval: Option<WavelengthIntervalSpec>,
    },
}

/// Encode a finite floating-point quantity into WMO `(scaleFactor, scaledValue)` with signed `i32` magnitude.
pub fn encode_scaled_i32(val: f64) -> Result<(i8, i32), EncodeError> {
    if !val.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!("scaled value {val} must be finite"),
        });
    }
    if val == 0.0 {
        return Ok((0, 0));
    }

    let max_mag = i32::MAX as f64;
    let mut best_sf: Option<i8> = None;

    for sf in 0..=30i8 {
        let scaled = val * 10.0_f64.powi(sf as i32);
        if scaled.abs() > max_mag {
            break;
        }
        if scaled.round() != 0.0 {
            best_sf = Some(sf);
            if (scaled - scaled.round()).abs() <= 1e-6 * scaled.abs() {
                break;
            }
        }
    }

    if best_sf.is_none() {
        for sf in (-30..0i8).rev() {
            let scaled = val * 10.0_f64.powi(sf as i32);
            if scaled.abs() <= max_mag && scaled.round() != 0.0 {
                best_sf = Some(sf);
                break;
            }
        }
    }

    let sf = best_sf.ok_or_else(|| EncodeError::InvalidParameter {
        msg: format!("value {val} overflows WMO 4-byte scaled integer"),
    })?;
    let rounded = (val * 10.0_f64.powi(sf as i32)).round();
    if rounded.abs() > max_mag {
        return Err(EncodeError::InvalidParameter {
            msg: format!("value {val} overflows WMO 4-byte signed integer"),
        });
    }
    Ok((sf, rounded as i32))
}

/// Encode dual-surface layer coordinates (`type1, sf1, sv1, type2, sf2, sv2`).
///
/// Supports:
/// - `"depthBelowLandLayer"` -> WMO surface `106` (metres, matching ecCodes `typeOfLevel=depthBelowLandLayer`)
/// - `"isobaricLayer"` -> WMO surface `100` (`hPa -> Pa`, multiplied by `100.0`)
/// - `"sigmaLayer"` -> WMO surface `104`
/// - `"hybridLayer"` -> WMO surface `105`
pub fn encode_dual_surface_layer(
    level_type: &str,
    top: f64,
    bottom: f64,
) -> Option<(u8, Option<i8>, Option<u32>, u8, Option<i8>, Option<u32>)> {
    let (surface_type, multiplier) = match level_type {
        "depthBelowLandLayer" => (106u8, 1.0_f64),
        "isobaricLayer" => (100u8, 100.0_f64),
        "sigmaLayer" => (104u8, 1.0_f64),
        "hybridLayer" => (105u8, 1.0_f64),
        _ => return None,
    };
    let (sf1, sv1) = encode_surface_level(top * multiplier, surface_type, 0).ok()?;
    let (sf2, sv2) = encode_surface_level(bottom * multiplier, surface_type, 0).ok()?;
    Some((surface_type, sf1, sv1, surface_type, sf2, sv2))
}

fn write_opt_scaled_i32(dst: &mut [u8], val: Option<f64>) -> Result<(), EncodeError> {
    match val {
        None => {
            dst[0] = 0xff;
            dst[1..5].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
        }
        Some(v) => {
            let (sf, sv) = encode_scaled_i32(v)?;
            dst[0] = encode_signed1(sf as i64)?;
            dst[1..5].copy_from_slice(&encode_signed4(sv as i64)?);
        }
    }
    Ok(())
}

fn write_fixed_surfaces(dst: &mut [u8], spec: &Grib2EncodeSpec) -> Result<(), EncodeError> {
    dst[0] = spec.type_of_first_fixed_surface;
    dst[1] = match spec.scale_factor_of_first_fixed_surface {
        Some(sf) => encode_signed1(sf as i64)?,
        None => 0xff,
    };
    dst[2..6].copy_from_slice(
        &spec
            .scaled_value_of_first_fixed_surface
            .unwrap_or(0xffff_ffff)
            .to_be_bytes(),
    );

    dst[6] = spec.type_of_second_fixed_surface;
    dst[7] = match spec.scale_factor_of_second_fixed_surface {
        Some(sf) => encode_signed1(sf as i64)?,
        None => 0xff,
    };
    dst[8..12].copy_from_slice(
        &spec
            .scaled_value_of_second_fixed_surface
            .unwrap_or(0xffff_ffff)
            .to_be_bytes(),
    );
    Ok(())
}

fn write_gen_proc_and_time(
    dst: &mut [u8],
    spec: &Grib2EncodeSpec,
    forecast_time_u16: bool,
) -> Result<usize, EncodeError> {
    dst[0] = spec.type_of_generating_process;
    dst[1] = spec.background_process;
    dst[2] = spec.generating_process_identifier;
    dst[3..5].copy_from_slice(&0xffffu16.to_be_bytes());
    dst[5] = 0xff;
    dst[6] = spec.indicator_of_unit_of_time_range;
    if forecast_time_u16 {
        let ft = u16::try_from(spec.forecast_time).map_err(|_| EncodeError::InvalidParameter {
            msg: format!(
                "PDT 4.44 forecastTime {} must fit in unsigned 16-bit integer (0..=65535)",
                spec.forecast_time
            ),
        })?;
        dst[7..9].copy_from_slice(&ft.to_be_bytes());
        Ok(9)
    } else {
        dst[7..11].copy_from_slice(&encode_signed4(spec.forecast_time)?);
        Ok(11)
    }
}

fn write_statistical_block(
    dst: &mut [u8],
    spec: &Grib2EncodeSpec,
    stat: StatisticalSpec,
) -> Result<(), EncodeError> {
    let data_date = (spec.year as i64) * 10_000 + (spec.month as i64) * 100 + (spec.day as i64);
    let data_time = (spec.hour as i64) * 100 + (spec.minute as i64);
    let (eyyyymmdd, ehhmm) = compute_validity_datetime(
        data_date,
        data_time,
        stat.end_step,
        spec.indicator_of_unit_of_time_range as i64,
    );
    let eyear = (eyyyymmdd / 10_000) as u16;
    let emonth = ((eyyyymmdd / 100) % 100) as u8;
    let eday = (eyyyymmdd % 100) as u8;
    let ehour = (ehhmm / 100) as u8;
    let eminute = (ehhmm % 100) as u8;

    dst[0..2].copy_from_slice(&eyear.to_be_bytes());
    dst[2] = emonth;
    dst[3] = eday;
    dst[4] = ehour;
    dst[5] = eminute;
    dst[6] = spec.second;
    dst[7] = 1; // numberOfTimeRange
    dst[8..12].copy_from_slice(&0u32.to_be_bytes());
    dst[12] = stat.type_of_statistical_processing;
    dst[13] = stat.type_of_time_increment;
    dst[14] = spec.indicator_of_unit_of_time_range;
    let range_len = u32::try_from(stat.end_step - spec.forecast_time).map_err(|_| {
        EncodeError::InvalidParameter {
            msg: format!(
                "statistical time range endStep ({}) < startStep ({})",
                stat.end_step, spec.forecast_time
            ),
        }
    })?;
    dst[15..19].copy_from_slice(&range_len.to_be_bytes());
    dst[19] = 0xff;
    dst[20..24].copy_from_slice(&0u32.to_be_bytes());
    Ok(())
}

/// Build an extended GRIB2 Section 4 matching WMO/ecCodes byte layout for PDTs
/// `4.2`, `4.12`, `4.5`, `4.9`, `4.6`, `4.10`, `4.40..=4.43`, `4.44`, and `4.48`.
pub fn build_extended_section4(
    spec: &Grib2EncodeSpec,
    ext: &ExtendedPdtSpec,
) -> Result<Vec<u8>, EncodeError> {
    let (pdt, base_len): (u16, usize) = match ext {
        ExtendedPdtSpec::DerivedEnsemble { statistical, .. } => {
            if statistical.or(spec.statistical).is_some() {
                (12, 60)
            } else {
                (2, 36)
            }
        }
        ExtendedPdtSpec::Probability { statistical, .. } => {
            if statistical.or(spec.statistical).is_some() {
                (9, 71)
            } else {
                (5, 47)
            }
        }
        ExtendedPdtSpec::Percentile {
            percentile_value,
            statistical,
        } => {
            if *percentile_value > 100 {
                return Err(EncodeError::InvalidParameter {
                    msg: format!("percentileValue {percentile_value} must be in 0..=100"),
                });
            }
            if statistical.or(spec.statistical).is_some() {
                (10, 59)
            } else {
                (6, 35)
            }
        }
        ExtendedPdtSpec::Chemical {
            ensemble,
            statistical,
            ..
        } => match (
            ensemble.or(spec.ensemble).is_some(),
            statistical.or(spec.statistical).is_some(),
        ) {
            (false, false) => (40, 36),
            (true, false) => (41, 39),
            (false, true) => (42, 60),
            (true, true) => (43, 63),
        },
        ExtendedPdtSpec::Aerosol {
            wavelength_interval,
            ..
        } => {
            if wavelength_interval.is_some() {
                (48, 58)
            } else {
                (44, 45)
            }
        }
    };

    let nv = u16::try_from(spec.pv.len()).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("pv length {} exceeds u16::MAX", spec.pv.len()),
    })?;
    let sec_len = base_len + spec.pv.len() * 4;
    let mut s4 = vec![0u8; sec_len];
    s4[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
    s4[4] = 4;
    s4[5..7].copy_from_slice(&nv.to_be_bytes());
    s4[7..9].copy_from_slice(&pdt.to_be_bytes());
    s4[9] = spec.parameter_category;
    s4[10] = spec.parameter_number;

    let mut pos = 11usize;
    match ext {
        ExtendedPdtSpec::DerivedEnsemble {
            derived_forecast,
            number_of_forecasts_in_ensemble,
            statistical,
        } => {
            pos += write_gen_proc_and_time(&mut s4[pos..], spec, false)?;
            write_fixed_surfaces(&mut s4[pos..], spec)?;
            pos += 12;
            s4[pos] = *derived_forecast;
            s4[pos + 1] = *number_of_forecasts_in_ensemble;
            pos += 2;
            if let Some(stat) = statistical.or(spec.statistical) {
                write_statistical_block(&mut s4[pos..], spec, stat)?;
                pos += 24;
            }
        }
        ExtendedPdtSpec::Probability {
            forecast_probability_number,
            total_number_of_forecast_probabilities,
            probability_type,
            lower_limit,
            upper_limit,
            statistical,
        } => {
            pos += write_gen_proc_and_time(&mut s4[pos..], spec, false)?;
            write_fixed_surfaces(&mut s4[pos..], spec)?;
            pos += 12;
            s4[pos] = *forecast_probability_number;
            s4[pos + 1] = *total_number_of_forecast_probabilities;
            s4[pos + 2] = *probability_type;
            write_opt_scaled_i32(&mut s4[pos + 3..pos + 8], *lower_limit)?;
            write_opt_scaled_i32(&mut s4[pos + 8..pos + 13], *upper_limit)?;
            pos += 13;
            if let Some(stat) = statistical.or(spec.statistical) {
                write_statistical_block(&mut s4[pos..], spec, stat)?;
                pos += 24;
            }
        }
        ExtendedPdtSpec::Percentile {
            percentile_value,
            statistical,
        } => {
            pos += write_gen_proc_and_time(&mut s4[pos..], spec, false)?;
            write_fixed_surfaces(&mut s4[pos..], spec)?;
            pos += 12;
            s4[pos] = *percentile_value;
            pos += 1;
            if let Some(stat) = statistical.or(spec.statistical) {
                write_statistical_block(&mut s4[pos..], spec, stat)?;
                pos += 24;
            }
        }
        ExtendedPdtSpec::Chemical {
            constituent_type,
            ensemble,
            statistical,
        } => {
            s4[pos..pos + 2].copy_from_slice(&constituent_type.to_be_bytes());
            pos += 2;
            pos += write_gen_proc_and_time(&mut s4[pos..], spec, false)?;
            write_fixed_surfaces(&mut s4[pos..], spec)?;
            pos += 12;
            if let Some(ens) = ensemble.or(spec.ensemble) {
                s4[pos] = ens.type_of_ensemble_forecast;
                s4[pos + 1] = ens.perturbation_number;
                s4[pos + 2] = ens.number_of_forecasts_in_ensemble;
                pos += 3;
            }
            if let Some(stat) = statistical.or(spec.statistical) {
                write_statistical_block(&mut s4[pos..], spec, stat)?;
                pos += 24;
            }
        }
        ExtendedPdtSpec::Aerosol {
            aerosol_type,
            type_of_size_interval,
            first_size,
            second_size,
            wavelength_interval,
        } => {
            s4[pos..pos + 2].copy_from_slice(&aerosol_type.to_be_bytes());
            s4[pos + 2] = *type_of_size_interval;
            write_opt_scaled_i32(&mut s4[pos + 3..pos + 8], *first_size)?;
            write_opt_scaled_i32(&mut s4[pos + 8..pos + 13], *second_size)?;
            pos += 13;
            if let Some(wl) = wavelength_interval {
                s4[pos] = wl.type_of_wavelength_interval;
                write_opt_scaled_i32(&mut s4[pos + 1..pos + 6], wl.first_wavelength)?;
                write_opt_scaled_i32(&mut s4[pos + 6..pos + 11], wl.second_wavelength)?;
                pos += 11;
                pos += write_gen_proc_and_time(&mut s4[pos..], spec, false)?;
            } else {
                // WMO Template 4.44 uses a 2-octet unsigned forecastTime.
                pos += write_gen_proc_and_time(&mut s4[pos..], spec, true)?;
            }
            write_fixed_surfaces(&mut s4[pos..], spec)?;
            pos += 12;
        }
    }

    debug_assert_eq!(pos, base_len);
    for &pv_val in &spec.pv {
        s4[pos..pos + 4].copy_from_slice(&pv_val.to_be_bytes());
        pos += 4;
    }
    Ok(s4)
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::process::{Command, Stdio};

    use super::*;
    use crate::bitstream::OutputSlice;
    use crate::decode::{decode_submessage, DecodeOptions};
    use crate::encode::{
        append_grib2_sections_5_6_7, build_section0, build_section1, build_section3, GridSpec,
        PackingSpec,
    };
    use crate::header::{extract_submessage_meta, GribFile};
    use gribx_registry::Registry;

    fn assemble_message_with_sec4(spec: &Grib2EncodeSpec, s4: Vec<u8>) -> Vec<u8> {
        let (expected_points, ni, nj) = spec.grid.expected_points().unwrap();
        let vals: Vec<f64> = (0..expected_points).map(|i| 250.0 + i as f64).collect();
        let s1 = build_section1(spec);
        let s3 = build_section3(spec).unwrap();
        let mut out = Vec::new();
        out.resize(16, 0);
        out.extend_from_slice(&s1);
        out.extend_from_slice(&s3);
        out.extend_from_slice(&s4);
        append_grib2_sections_5_6_7(&mut out, &vals, PackingSpec::Ieee { precision: 1 }, ni, nj)
            .unwrap();
        out.extend_from_slice(b"7777");
        let total = out.len() as u64;
        out[0..16].copy_from_slice(&build_section0(spec.discipline, total));
        out
    }

    fn base_spec() -> Grib2EncodeSpec {
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 3,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        spec.forecast_time = 6;
        spec
    }

    #[test]
    fn satellite_pdt_32_33_34_parsing() {
        // Construct PDT 4.32, 4.33, 4.34 Section 4 bodies matching WMO/ecCodes layout.
        for pdt in [32i64, 33, 34] {
            let mut body = vec![0u8; 14];
            body[0] = 3; // parameterCategory: Space products
            body[1] = 14; // parameterNumber: Cloudy brightness temperature
            body[2] = 0; // typeOfGeneratingProcess
            body[3] = 255; // backgroundProcess
            body[4] = 128; // generatingProcessIdentifier
            body[5..7].copy_from_slice(&0xffffu16.to_be_bytes());
            body[7] = 0xff;
            body[8] = 1; // hours
            body[9..13].copy_from_slice(&encode_signed4(12).unwrap());
            body[13] = 2; // NB = 2 spectral bands

            // Band 0: 92593 * 10^-0 m^-1 -> ~10.8 um
            body.extend_from_slice(&270u16.to_be_bytes());
            body.extend_from_slice(&78u16.to_be_bytes());
            body.extend_from_slice(&207u16.to_be_bytes());
            body.push(0); // sf = 0
            body.extend_from_slice(&92_593u32.to_be_bytes());

            // Band 1: 150000 * 10^-2 = 1500.0 m^-1
            body.extend_from_slice(&271u16.to_be_bytes());
            body.extend_from_slice(&79u16.to_be_bytes());
            body.extend_from_slice(&208u16.to_be_bytes());
            body.push(2); // sf = 2
            body.extend_from_slice(&150_000u32.to_be_bytes());

            if pdt >= 33 {
                body.extend_from_slice(&[3, 7, 50]);
            }
            if pdt == 34 {
                body.extend_from_slice(&[0u8; 24]);
            }

            let info = parse_grib2_satellite_pdt(pdt, &body).expect("satellite parse failed");
            assert_eq!(info.pdt, pdt as u16);
            assert_eq!(info.nb, 2);
            assert_eq!(info.bands.len(), 2);
            assert_eq!(info.forecast_time, 12);
            assert_eq!(info.satellite_series, Some(270));
            assert_eq!(info.satellite_number, Some(78));
            assert_eq!(info.instrument_type, Some(207));
            assert_eq!(info.scale_factor_of_central_wave_number, Some(0));
            assert_eq!(info.scaled_value_of_central_wave_number, Some(92_593));
            assert!((info.central_wavenumber_per_m.unwrap() - 92_593.0).abs() < 1e-9);
            assert!((info.central_wavelength_um.unwrap() - 10.79995248).abs() < 1e-6);

            let b1 = info.find_band(271, 79, 208).unwrap();
            assert!((b1.central_wavenumber_per_m.unwrap() - 1500.0).abs() < 1e-9);
            assert!((b1.central_wavelength_metres.unwrap() - (1.0 / 1500.0)).abs() < 1e-12);

            if pdt >= 33 {
                assert_eq!(info.type_of_ensemble_forecast, Some(3));
                assert_eq!(info.perturbation_number, Some(7));
                assert_eq!(info.number_of_forecasts_in_ensemble, Some(50));
            } else {
                assert_eq!(info.type_of_ensemble_forecast, None);
            }
        }

        // Unsupported PDT or truncated body returns None
        assert!(parse_grib2_satellite_pdt(0, &[0u8; 32]).is_none());
        assert!(parse_grib2_satellite_pdt(32, &[0u8; 10]).is_none());
        let mut trunc = vec![0u8; 14];
        trunc[13] = 1;
        assert!(parse_grib2_satellite_pdt(32, &trunc).is_none());
    }

    #[test]
    fn dual_surface_layer_encoding() {
        let soil = encode_dual_surface_layer("depthBelowLandLayer", 0.07, 0.28).unwrap();
        assert_eq!(soil, (106, Some(2), Some(7), 106, Some(2), Some(28)));

        let soil_zero = encode_dual_surface_layer("depthBelowLandLayer", 0.0, 0.07).unwrap();
        assert_eq!(soil_zero, (106, Some(0), Some(0), 106, Some(2), Some(7)));

        let p_layer = encode_dual_surface_layer("isobaricLayer", 500.0, 1000.0).unwrap();
        assert_eq!(
            p_layer,
            (100, Some(0), Some(50_000), 100, Some(0), Some(100_000))
        );

        let sigma = encode_dual_surface_layer("sigmaLayer", 0.995, 1.0).unwrap();
        assert_eq!(sigma, (104, Some(3), Some(995), 104, Some(0), Some(1)));

        let hybrid = encode_dual_surface_layer("hybridLayer", 1.0, 2.0).unwrap();
        assert_eq!(hybrid, (105, Some(0), Some(1), 105, Some(0), Some(2)));

        assert!(encode_dual_surface_layer("unknownLayer", 1.0, 2.0).is_none());
        assert!(encode_dual_surface_layer("isobaricLayer", -10.0, 500.0).is_none());
    }

    #[test]
    fn extended_pdt_roundtrip_via_gribx_core() {
        let stat = StatisticalSpec {
            type_of_statistical_processing: 1,
            end_step: 12,
            type_of_time_increment: 2,
        };
        let ens = EnsembleSpec {
            type_of_ensemble_forecast: 3,
            perturbation_number: 7,
            number_of_forecasts_in_ensemble: 50,
        };

        // 4.2 & 4.12
        for s_opt in [None, Some(stat)] {
            let mut spec = base_spec();
            let (t1, sf1, sv1, t2, sf2, sv2) =
                encode_dual_surface_layer("isobaricLayer", 500.0, 1000.0).unwrap();
            spec.type_of_first_fixed_surface = t1;
            spec.scale_factor_of_first_fixed_surface = sf1;
            spec.scaled_value_of_first_fixed_surface = sv1;
            spec.type_of_second_fixed_surface = t2;
            spec.scale_factor_of_second_fixed_surface = sf2;
            spec.scaled_value_of_second_fixed_surface = sv2;

            let s4 = build_extended_section4(
                &spec,
                &ExtendedPdtSpec::DerivedEnsemble {
                    derived_forecast: 4,
                    number_of_forecasts_in_ensemble: 50,
                    statistical: s_opt,
                },
            )
            .unwrap();
            let msg = assemble_message_with_sec4(&spec, s4);
            let gf = GribFile::from_bytes(msg);
            let meta = extract_submessage_meta(
                gf.as_bytes(),
                &gf.submessages()[0],
                Registry::global(),
                false,
                false,
            );
            assert_eq!(meta.total_number, Some(50));
            assert_eq!(meta.resolved.short_name, "t");
            assert_eq!(meta.resolved.type_of_level, "isobaricLayer");
            if s_opt.is_some() {
                assert_eq!(meta.resolved.step_type, "accum");
            } else {
                assert_eq!(meta.resolved.step_type, "instant");
            }
        }

        // 4.5 & 4.9
        for s_opt in [None, Some(stat)] {
            let spec = base_spec();
            let s4 = build_extended_section4(
                &spec,
                &ExtendedPdtSpec::Probability {
                    forecast_probability_number: 2,
                    total_number_of_forecast_probabilities: 5,
                    probability_type: 2,
                    lower_limit: Some(-1.5),
                    upper_limit: Some(2.5),
                    statistical: s_opt,
                },
            )
            .unwrap();
            let msg = assemble_message_with_sec4(&spec, s4);
            let gf = GribFile::from_bytes(msg);
            let meta = extract_submessage_meta(
                gf.as_bytes(),
                &gf.submessages()[0],
                Registry::global(),
                false,
                false,
            );
            assert_eq!(meta.resolved.short_name, "t");
            if s_opt.is_some() {
                assert_eq!(meta.resolved.step_type, "accum");
            }
        }

        // 4.6 & 4.10
        for s_opt in [None, Some(stat)] {
            let spec = base_spec();
            let s4 = build_extended_section4(
                &spec,
                &ExtendedPdtSpec::Percentile {
                    percentile_value: 90,
                    statistical: s_opt,
                },
            )
            .unwrap();
            let msg = assemble_message_with_sec4(&spec, s4);
            let gf = GribFile::from_bytes(msg);
            let meta = extract_submessage_meta(
                gf.as_bytes(),
                &gf.submessages()[0],
                Registry::global(),
                false,
                false,
            );
            assert_eq!(meta.resolved.short_name, "t");
        }

        // 4.40..=4.43
        for (e_opt, s_opt) in [
            (None, None),
            (Some(ens), None),
            (None, Some(stat)),
            (Some(ens), Some(stat)),
        ] {
            let mut spec = base_spec();
            spec.parameter_category = 20;
            spec.parameter_number = 2; // no2
            let s4 = build_extended_section4(
                &spec,
                &ExtendedPdtSpec::Chemical {
                    constituent_type: 5,
                    ensemble: e_opt,
                    statistical: s_opt,
                },
            )
            .unwrap();
            let msg = assemble_message_with_sec4(&spec, s4);
            let gf = GribFile::from_bytes(msg);
            let meta = extract_submessage_meta(
                gf.as_bytes(),
                &gf.submessages()[0],
                Registry::global(),
                false,
                false,
            );
            assert_eq!(meta.resolved.short_name, "no2");
            assert_eq!(meta.number, e_opt.map(|e| e.perturbation_number as i64));
            assert_eq!(
                meta.total_number,
                e_opt.map(|e| e.number_of_forecasts_in_ensemble as i64)
            );
        }

        // 4.44 & 4.48
        for wl_opt in [
            None,
            Some(WavelengthIntervalSpec {
                type_of_wavelength_interval: 2,
                first_wavelength: Some(550e-9),
                second_wavelength: None,
            }),
        ] {
            let mut spec = base_spec();
            spec.parameter_category = 20;
            spec.parameter_number = if wl_opt.is_some() { 102 } else { 0 };
            let s4 = build_extended_section4(
                &spec,
                &ExtendedPdtSpec::Aerosol {
                    aerosol_type: 62001,
                    type_of_size_interval: 3,
                    first_size: Some(0.5e-6),
                    second_size: Some(1.0e-6),
                    wavelength_interval: wl_opt,
                },
            )
            .unwrap();
            let msg = assemble_message_with_sec4(&spec, s4);
            let gf = GribFile::from_bytes(msg);
            let meta = extract_submessage_meta(
                gf.as_bytes(),
                &gf.submessages()[0],
                Registry::global(),
                false,
                false,
            );
            assert_eq!(meta.grid.number_of_points, 6);
            let mut decoded = vec![0.0_f64; 6];
            let mut os = OutputSlice::F64(&mut decoded);
            decode_submessage(
                gf.as_bytes(),
                &gf.submessages()[0],
                &meta.grid,
                DecodeOptions::default(),
                &mut os,
            )
            .unwrap();
            assert_eq!(decoded, vec![250.0, 251.0, 252.0, 253.0, 254.0, 255.0]);
        }

        // Validation errors
        let mut bad_spec = base_spec();
        assert!(build_extended_section4(
            &bad_spec,
            &ExtendedPdtSpec::Percentile {
                percentile_value: 101,
                statistical: None,
            },
        )
        .is_err());

        bad_spec.forecast_time = -1;
        assert!(build_extended_section4(
            &bad_spec,
            &ExtendedPdtSpec::Aerosol {
                aerosol_type: 62001,
                type_of_size_interval: 3,
                first_size: None,
                second_size: None,
                wavelength_interval: None,
            },
        )
        .is_err());

        assert!(build_extended_section4(
            &base_spec(),
            &ExtendedPdtSpec::Probability {
                forecast_probability_number: 1,
                total_number_of_forecast_probabilities: 1,
                probability_type: 0,
                lower_limit: Some(f64::NAN),
                upper_limit: None,
                statistical: None,
            },
        )
        .is_err());
    }

    #[test]
    fn eccodes_250_live_cross_check() {
        let probe = Command::new("python3")
            .args(["-B", "-c", "import eccodes; print(eccodes.__version__)"])
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .output();
        let Ok(probe_out) = probe else {
            return;
        };
        if !probe_out.status.success() {
            return;
        }

        let stat = StatisticalSpec {
            type_of_statistical_processing: 1,
            end_step: 12,
            type_of_time_increment: 2,
        };
        let ens = EnsembleSpec {
            type_of_ensemble_forecast: 3,
            perturbation_number: 7,
            number_of_forecasts_in_ensemble: 50,
        };

        let mut cases: Vec<(&str, Grib2EncodeSpec, ExtendedPdtSpec)> = Vec::new();

        // 4.2 & 4.12 + isobaricLayer
        let mut s_iso = base_spec();
        let (t1, sf1, sv1, t2, sf2, sv2) =
            encode_dual_surface_layer("isobaricLayer", 500.0, 1000.0).unwrap();
        s_iso.type_of_first_fixed_surface = t1;
        s_iso.scale_factor_of_first_fixed_surface = sf1;
        s_iso.scaled_value_of_first_fixed_surface = sv1;
        s_iso.type_of_second_fixed_surface = t2;
        s_iso.scale_factor_of_second_fixed_surface = sf2;
        s_iso.scaled_value_of_second_fixed_surface = sv2;
        cases.push((
            "pdt2",
            s_iso.clone(),
            ExtendedPdtSpec::DerivedEnsemble {
                derived_forecast: 4,
                number_of_forecasts_in_ensemble: 50,
                statistical: None,
            },
        ));
        cases.push((
            "pdt12",
            s_iso,
            ExtendedPdtSpec::DerivedEnsemble {
                derived_forecast: 4,
                number_of_forecasts_in_ensemble: 50,
                statistical: Some(stat),
            },
        ));

        // 4.5 & 4.9 + depthBelowLandLayer
        let mut s_soil = base_spec();
        let (t1, sf1, sv1, t2, sf2, sv2) =
            encode_dual_surface_layer("depthBelowLandLayer", 0.07, 0.28).unwrap();
        s_soil.type_of_first_fixed_surface = t1;
        s_soil.scale_factor_of_first_fixed_surface = sf1;
        s_soil.scaled_value_of_first_fixed_surface = sv1;
        s_soil.type_of_second_fixed_surface = t2;
        s_soil.scale_factor_of_second_fixed_surface = sf2;
        s_soil.scaled_value_of_second_fixed_surface = sv2;
        cases.push((
            "pdt5",
            s_soil.clone(),
            ExtendedPdtSpec::Probability {
                forecast_probability_number: 2,
                total_number_of_forecast_probabilities: 5,
                probability_type: 2,
                lower_limit: Some(-1.5),
                upper_limit: Some(2.5),
                statistical: None,
            },
        ));
        cases.push((
            "pdt9",
            s_soil,
            ExtendedPdtSpec::Probability {
                forecast_probability_number: 2,
                total_number_of_forecast_probabilities: 5,
                probability_type: 2,
                lower_limit: Some(-1.5),
                upper_limit: Some(2.5),
                statistical: Some(stat),
            },
        ));

        // 4.6 & 4.10 + sigmaLayer
        let mut s_sig = base_spec();
        let (t1, sf1, sv1, t2, sf2, sv2) =
            encode_dual_surface_layer("sigmaLayer", 0.995, 1.0).unwrap();
        s_sig.type_of_first_fixed_surface = t1;
        s_sig.scale_factor_of_first_fixed_surface = sf1;
        s_sig.scaled_value_of_first_fixed_surface = sv1;
        s_sig.type_of_second_fixed_surface = t2;
        s_sig.scale_factor_of_second_fixed_surface = sf2;
        s_sig.scaled_value_of_second_fixed_surface = sv2;
        cases.push((
            "pdt6",
            s_sig.clone(),
            ExtendedPdtSpec::Percentile {
                percentile_value: 90,
                statistical: None,
            },
        ));
        cases.push((
            "pdt10",
            s_sig,
            ExtendedPdtSpec::Percentile {
                percentile_value: 90,
                statistical: Some(stat),
            },
        ));

        // 4.40..=4.43 + hybridLayer
        let mut s_chem = base_spec();
        s_chem.parameter_category = 20;
        s_chem.parameter_number = 2;
        let (t1, sf1, sv1, t2, sf2, sv2) =
            encode_dual_surface_layer("hybridLayer", 1.0, 2.0).unwrap();
        s_chem.type_of_first_fixed_surface = t1;
        s_chem.scale_factor_of_first_fixed_surface = sf1;
        s_chem.scaled_value_of_first_fixed_surface = sv1;
        s_chem.type_of_second_fixed_surface = t2;
        s_chem.scale_factor_of_second_fixed_surface = sf2;
        s_chem.scaled_value_of_second_fixed_surface = sv2;
        for (tag, e_opt, s_opt) in [
            ("pdt40", None, None),
            ("pdt41", Some(ens), None),
            ("pdt42", None, Some(stat)),
            ("pdt43", Some(ens), Some(stat)),
        ] {
            cases.push((
                tag,
                s_chem.clone(),
                ExtendedPdtSpec::Chemical {
                    constituent_type: 5,
                    ensemble: e_opt,
                    statistical: s_opt,
                },
            ));
        }

        // 4.44 & 4.48
        let mut s_aero44 = base_spec();
        s_aero44.parameter_category = 20;
        s_aero44.parameter_number = 0;
        cases.push((
            "pdt44",
            s_aero44,
            ExtendedPdtSpec::Aerosol {
                aerosol_type: 62001,
                type_of_size_interval: 3,
                first_size: Some(0.5e-6),
                second_size: Some(1.0e-6),
                wavelength_interval: None,
            },
        ));
        let mut s_aero48 = base_spec();
        s_aero48.parameter_category = 20;
        s_aero48.parameter_number = 102;
        cases.push((
            "pdt48",
            s_aero48,
            ExtendedPdtSpec::Aerosol {
                aerosol_type: 62001,
                type_of_size_interval: 3,
                first_size: Some(0.5e-6),
                second_size: Some(1.0e-6),
                wavelength_interval: Some(WavelengthIntervalSpec {
                    type_of_wavelength_interval: 2,
                    first_wavelength: Some(550e-9),
                    second_wavelength: None,
                }),
            },
        ));

        let mut payload = String::new();
        for (tag, spec, ext) in &cases {
            let s4 = build_extended_section4(spec, ext).unwrap();
            let msg = assemble_message_with_sec4(spec, s4);
            payload.push_str(tag);
            payload.push(':');
            for b in msg {
                payload.push_str(&format!("{b:02x}"));
            }
            payload.push('\n');
        }

        let py = r#"
import sys, eccodes

def check(tag, raw):
    gid = eccodes.codes_new_from_message(raw)
    try:
        pdt = eccodes.codes_get_long(gid, 'productDefinitionTemplateNumber')
        vals = eccodes.codes_get_values(gid)
        assert list(vals) == [250.0, 251.0, 252.0, 253.0, 254.0, 255.0], (tag, vals)
        if tag in ('pdt2', 'pdt12'):
            assert pdt == (2 if tag == 'pdt2' else 12)
            assert eccodes.codes_get_long(gid, 'derivedForecast') == 4
            assert eccodes.codes_get_long(gid, 'numberOfForecastsInEnsemble') == 50
            assert eccodes.codes_get(gid, 'typeOfLevel') == 'isobaricLayer'
            assert eccodes.codes_get_double(gid, 'topLevel') == 500.0
            assert eccodes.codes_get_double(gid, 'bottomLevel') == 1000.0
        elif tag in ('pdt5', 'pdt9'):
            assert pdt == (5 if tag == 'pdt5' else 9)
            assert eccodes.codes_get_long(gid, 'forecastProbabilityNumber') == 2
            assert eccodes.codes_get_long(gid, 'totalNumberOfForecastProbabilities') == 5
            assert eccodes.codes_get_long(gid, 'probabilityType') == 2
            assert eccodes.codes_get_long(gid, 'scaleFactorOfLowerLimit') == 1
            assert eccodes.codes_get_long(gid, 'scaledValueOfLowerLimit') == -15
            assert eccodes.codes_get_long(gid, 'scaleFactorOfUpperLimit') == 1
            assert eccodes.codes_get_long(gid, 'scaledValueOfUpperLimit') == 25
            assert eccodes.codes_get(gid, 'typeOfLevel') == 'depthBelowLandLayer'
            assert abs(eccodes.codes_get_double(gid, 'topLevel') - 0.07) < 1e-9
            assert abs(eccodes.codes_get_double(gid, 'bottomLevel') - 0.28) < 1e-9
        elif tag in ('pdt6', 'pdt10'):
            assert pdt == (6 if tag == 'pdt6' else 10)
            assert eccodes.codes_get_long(gid, 'percentileValue') == 90
            assert eccodes.codes_get(gid, 'typeOfLevel') == 'sigmaLayer'
            assert abs(eccodes.codes_get_double(gid, 'topLevel') - 0.995) < 1e-9
            assert abs(eccodes.codes_get_double(gid, 'bottomLevel') - 1.0) < 1e-9
        elif tag in ('pdt40', 'pdt41', 'pdt42', 'pdt43'):
            expected_pdt = int(tag[3:])
            assert pdt == expected_pdt
            assert eccodes.codes_get_long(gid, 'constituentType') == 5
            assert eccodes.codes_get(gid, 'shortName') == 'no2'
            assert eccodes.codes_get(gid, 'typeOfLevel') == 'hybridLayer'
            assert eccodes.codes_get_double(gid, 'topLevel') == 1.0
            assert eccodes.codes_get_double(gid, 'bottomLevel') == 2.0
            if expected_pdt in (41, 43):
                assert eccodes.codes_get_long(gid, 'typeOfEnsembleForecast') == 3
                assert eccodes.codes_get_long(gid, 'perturbationNumber') == 7
                assert eccodes.codes_get_long(gid, 'numberOfForecastsInEnsemble') == 50
        elif tag == 'pdt44':
            assert pdt == 44
            assert eccodes.codes_get_long(gid, 'aerosolType') == 62001
            assert eccodes.codes_get_long(gid, 'typeOfSizeInterval') == 3
            assert eccodes.codes_get_long(gid, 'forecastTime') == 6
            assert eccodes.codes_get_long(gid, 'scaleFactorOfFirstSize') == 7
            assert eccodes.codes_get_long(gid, 'scaledValueOfFirstSize') == 5
            assert eccodes.codes_get_long(gid, 'scaleFactorOfSecondSize') == 6
            assert eccodes.codes_get_long(gid, 'scaledValueOfSecondSize') == 1
        elif tag == 'pdt48':
            assert pdt == 48
            assert eccodes.codes_get_long(gid, 'aerosolType') == 62001
            assert eccodes.codes_get_long(gid, 'typeOfSizeInterval') == 3
            assert eccodes.codes_get_long(gid, 'typeOfWavelengthInterval') == 2
            assert eccodes.codes_get_long(gid, 'scaleFactorOfFirstWavelength') == 8
            assert eccodes.codes_get_long(gid, 'scaledValueOfFirstWavelength') == 55
        if tag in ('pdt9', 'pdt10', 'pdt12', 'pdt42', 'pdt43'):
            assert eccodes.codes_get(gid, 'stepType') == 'accum'
            assert eccodes.codes_get_long(gid, 'endStep') == 12
    finally:
        eccodes.codes_release(gid)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    tag, hx = line.split(':', 1)
    check(tag, bytes.fromhex(hx))

# Also emit ecCodes-generated PDT 32, 33, 34 Section 4 payloads for Rust to parse
for pdt in (32, 33, 34):
    gid = eccodes.codes_grib_new_from_samples('GRIB2')
    eccodes.codes_set(gid, 'productDefinitionTemplateNumber', pdt)
    eccodes.codes_set(gid, 'NB', 2)
    eccodes.codes_set_array(gid, 'satelliteSeries', [270, 271])
    eccodes.codes_set_array(gid, 'satelliteNumber', [78, 79])
    eccodes.codes_set_array(gid, 'instrumentType', [207, 208])
    eccodes.codes_set_array(gid, 'scaleFactorOfCentralWaveNumber', [0, 2])
    eccodes.codes_set_array(gid, 'scaledValueOfCentralWaveNumber', [92593, 150000])
    if pdt in (33, 34):
        eccodes.codes_set(gid, 'typeOfEnsembleForecast', 3)
        eccodes.codes_set(gid, 'perturbationNumber', 7)
        eccodes.codes_set(gid, 'numberOfForecastsInEnsemble', 50)
    msg = eccodes.codes_get_message(gid)
    eccodes.codes_release(gid)
    pos = 16
    while pos < len(msg) - 4:
        slen = int.from_bytes(msg[pos:pos+4], 'big')
        if msg[pos+4] == 4:
            print(f'sat{pdt}:{msg[pos+9:pos+slen].hex()}')
            break
        pos += slen
"#;

        let mut child = Command::new("python3")
            .args(["-B", "-c", py])
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn python3");
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(payload.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "ecCodes verification failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );

        let stdout = String::from_utf8(out.stdout).unwrap();
        let mut parsed_sat = 0usize;
        for line in stdout.lines() {
            let Some((tag, hex_str)) = line.split_once(':') else {
                continue;
            };
            let pdt: i64 = tag.strip_prefix("sat").unwrap().parse().unwrap();
            let body: Vec<u8> = (0..hex_str.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex_str[i..i + 2], 16).unwrap())
                .collect();
            let info = parse_grib2_satellite_pdt(pdt, &body).unwrap();
            assert_eq!(info.nb, 2);
            assert_eq!(info.satellite_series, Some(270));
            assert_eq!(info.satellite_number, Some(78));
            assert_eq!(info.instrument_type, Some(207));
            assert_eq!(info.scaled_value_of_central_wave_number, Some(92_593));
            assert!((info.central_wavenumber_per_m.unwrap() - 92_593.0).abs() < 1e-9);
            assert_eq!(
                info.bands[1].scaled_value_of_central_wave_number,
                Some(150_000)
            );
            assert!((info.bands[1].central_wavenumber_per_m.unwrap() - 1500.0).abs() < 1e-9);
            if pdt >= 33 {
                assert_eq!(info.type_of_ensemble_forecast, Some(3));
                assert_eq!(info.perturbation_number, Some(7));
                assert_eq!(info.number_of_forecasts_in_ensemble, Some(50));
            }
            parsed_sat += 1;
        }
        assert_eq!(parsed_sat, 3);
    }
}
