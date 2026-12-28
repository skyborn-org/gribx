//! Extended GRIB2 Section 4 Product Definition Templates (read & write) for Issue #10.
//!
//! - Read: PDT `4.32`, `4.33`, `4.34` (Simulated / Synthetic Satellite Products)
//! - Write: PDT `4.2`/`4.12` (Derived ensemble), `4.5`/`4.9` (Probability),
//!   `4.6`/`4.10` (Percentile), `4.40`..=`4.43` (Atmospheric chemical constituents),
//!   and `4.44`/`4.48` (Aerosols)
//! - Dual-surface layer encoder: `depthBelowLandLayer`, `isobaricLayer`,
//!   `sigmaLayer`, `hybridLayer`

use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use gribx_registry::dispatch::{Grib2Fields, Grib2TimeRangeSpec};
use gribx_registry::time::{add_seconds_to_datetime, grib2_unit_to_seconds};

use crate::bitstream::{
    codes_pow10, signed1, signed1_opt, signed4, signed4_opt, u16_be, u32_be, u32_opt,
};
use crate::encode::packing::{encode_signed1, encode_signed4};
use crate::encode::sections::{
    encode_surface_level, EnsembleSpec, Grib2EncodeSpec, StatisticalSpec,
};
use crate::error::EncodeError;

/// One spectral band entry inside GRIB2 PDT `4.31`..=`4.35`, `4.40033`, or `4.40034`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralBandInfo {
    pub satellite_series: u16,
    pub satellite_number: u16,
    pub instrument_type: u16,
    pub scale_factor_of_central_wave_number: Option<u8>,
    pub scaled_value_of_central_wave_number: Option<u32>,
    /// Central wave number in `m^-1` (`scaled_value * 10^(-scale_factor)`).
    pub central_wavenumber_per_m: Option<f64>,
    /// Central wavelength in metres (`1.0 / central_wavenumber_per_m`).
    pub central_wavelength_metres: Option<f64>,
    /// Central wavelength in micrometres (`1e6 / central_wavenumber_per_m`).
    pub central_wavelength_um: Option<f64>,
}

/// Parsed metadata for GRIB2 PDT `4.31`..=`4.35`, `4.40033`, and `4.40034` (Satellite Products).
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
    /// Present on PDT `4.35` (`codetable 4.16`).
    pub quality_value_associated_with_parameter: Option<u8>,
    pub nb: u8,
    pub bands: Vec<SpectralBandInfo>,
    /// First band convenience fields (`None` if `nb == 0`).
    pub satellite_series: Option<u16>,
    pub satellite_number: Option<u16>,
    pub instrument_type: Option<u16>,
    pub scale_factor_of_central_wave_number: Option<u8>,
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

/// Parse GRIB2 Section 4 template body (`&sec4[9..]`) for satellite PDTs
/// `4.30`, `4.31`..=`4.35`, `4.203`..=`4.207`, `4.311`, `4.40033`, and `4.40034`.
pub fn parse_grib2_satellite_pdt(pdt: i64, body: &[u8]) -> Option<SatellitePdtInfo> {
    let (nb_off, bands_start, stride, has_ft, has_eps, is_leps) = match pdt {
        30 => (4usize, 5usize, 10usize, false, false, false),
        31 => (4usize, 5usize, 11usize, false, false, false),
        35 => (5usize, 6usize, 11usize, false, false, false),
        32 => (13usize, 14usize, 11usize, true, false, false),
        33 | 40033 | 34 | 40034 => (13usize, 14usize, 11usize, true, true, false),
        203 => (4usize, 5usize, 19usize, false, false, false),
        207 => (5usize, 6usize, 19usize, false, false, false),
        204 => (13usize, 14usize, 19usize, true, false, false),
        205 | 206 => (13usize, 14usize, 19usize, true, true, true),
        311 => (4usize, 6usize, 11usize, false, false, false),
        _ => return None,
    };
    if body.len() < nb_off + 1 || body.len() < bands_start {
        return None;
    }
    let nb = body[nb_off];
    let bands_end = bands_start.checked_add((nb as usize) * stride)?;
    if body.len() < bands_end {
        return None;
    }
    let mut bands = Vec::with_capacity(nb as usize);
    for idx in 0..(nb as usize) {
        let off = bands_start + idx * stride;
        let b = &body[off..off + stride];
        let satellite_series = u16_be(&b[0..2]);
        let satellite_number = u16_be(&b[2..4]);
        let (instrument_type, sf_off, sv_off) = if stride == 10 {
            (u16::from(b[4]), 5usize, 6usize)
        } else if stride == 19 {
            (u16_be(&b[4..6]), 8usize, 9usize)
        } else {
            (u16_be(&b[4..6]), 6usize, 7usize)
        };
        let scale_factor = u8_opt(b[sf_off]);
        let scaled_value = u32_opt(&b[sv_off..sv_off + 4]).map(|v| v as u32);
        let central_wavenumber_per_m =
            decode_scaled_u32_opt(scale_factor.map(i64::from), scaled_value.map(i64::from));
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
        if !has_eps {
            (None, None, None)
        } else if is_leps && body.len() >= bands_end + 9 {
            (
                Some(body[bands_end]),
                u8::try_from(u32_be(&body[bands_end + 1..bands_end + 5])).ok(),
                u8::try_from(u32_be(&body[bands_end + 5..bands_end + 9])).ok(),
            )
        } else if !is_leps && body.len() >= bands_end + 3 {
            (
                Some(body[bands_end]),
                Some(body[bands_end + 1]),
                Some(body[bands_end + 2]),
            )
        } else {
            (None, None, None)
        };

    let quality_value_associated_with_parameter = if matches!(pdt, 35 | 207) {
        Some(body[4])
    } else {
        None
    };
    let (bg_proc, gen_proc_id, unit_tr, forecast_time) = if has_ft {
        (body[3], body[4], body[8], signed4(&body[9..13]) as i32)
    } else {
        (255, body[3], 1, 0)
    };

    let first = bands.first();
    Some(SatellitePdtInfo {
        pdt: pdt as u16,
        parameter_category: body[0],
        parameter_number: body[1],
        type_of_generating_process: body[2],
        background_process: bg_proc,
        generating_process_identifier: gen_proc_id,
        indicator_of_unit_of_time_range: unit_tr,
        forecast_time,
        quality_value_associated_with_parameter,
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
/// - `"depthBelowSeaLayer"` -> WMO surface `160` (metres)
/// - `"isobaricLayer"` -> WMO surface `100` (`hPa -> Pa`, multiplied by `100.0`)
/// - `"sigmaLayer"` -> WMO surface `104`
/// - `"hybridLayer"` -> WMO surface `105`
/// - `"generalVerticalLayer"` -> WMO surface `150`
/// - `"heightAboveSeaLayer"` -> WMO surface `102` (metres)
/// - `"heightAboveGroundLayer"` -> WMO surface `103` (metres)
/// - `"thetaLayer"` -> WMO surface `107` (K)
/// - `"snowLayer"` -> WMO surface `114`
/// - `"soilLayer"` -> WMO surface `151`
/// - `"seaIceLayer"` -> WMO surface `152`
/// - `"oceanModelLayer"` -> WMO surface `168`
#[inline]
pub fn layer_type_of_level_to_grib2_surface(level_type: &str) -> Option<(u8, f64)> {
    match level_type {
        "depthBelowLandLayer" => Some((106u8, 1.0_f64)),
        "depthBelowSeaLayer" => Some((160u8, 1.0_f64)),
        "isobaricLayer" => Some((100u8, 100.0_f64)),
        "sigmaLayer" => Some((104u8, 1.0_f64)),
        "hybridLayer" => Some((105u8, 1.0_f64)),
        "generalVerticalLayer" => Some((150u8, 1.0_f64)),
        "heightAboveSeaLayer" => Some((102u8, 1.0_f64)),
        "heightAboveGroundLayer" => Some((103u8, 1.0_f64)),
        "thetaLayer" => Some((107u8, 1.0_f64)),
        "snowLayer" => Some((114u8, 1.0_f64)),
        "soilLayer" => Some((151u8, 1.0_f64)),
        "seaIceLayer" => Some((152u8, 1.0_f64)),
        "oceanModelLayer" => Some((168u8, 1.0_f64)),
        _ => None,
    }
}

pub fn encode_dual_surface_layer(
    level_type: &str,
    top: f64,
    bottom: f64,
) -> Option<(u8, Option<i8>, Option<u32>, u8, Option<i8>, Option<u32>)> {
    let (surface_type, multiplier) = layer_type_of_level_to_grib2_surface(level_type)?;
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
    let u_sec = grib2_unit_to_seconds(spec.indicator_of_unit_of_time_range as i64).unwrap_or(3600);
    let offset_sec = (stat.end_step as i128) * (u_sec as i128);
    let (ey_i64, emonth, eday, ehour, eminute, esec) = add_seconds_to_datetime(
        spec.year as i64,
        spec.month as i64,
        spec.day as i64,
        spec.hour as i64,
        spec.minute as i64,
        spec.second as i64,
        offset_sec,
    );
    let eyear = u16::try_from(ey_i64).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("endOfOverallTimeInterval year {ey_i64} out of u16 range"),
    })?;

    dst[0..2].copy_from_slice(&eyear.to_be_bytes());
    dst[2] = emonth;
    dst[3] = eday;
    dst[4] = ehour;
    dst[5] = eminute;
    dst[6] = esec;
    dst[7] = 1; // numberOfTimeRange
    dst[8..12].copy_from_slice(&0u32.to_be_bytes());
    dst[12] = stat.type_of_statistical_processing;
    dst[13] = stat.type_of_time_increment;
    dst[14] = spec.indicator_of_unit_of_time_range;
    let range_len = stat
        .end_step
        .checked_sub(spec.forecast_time)
        .and_then(|d| u32::try_from(d).ok())
        .ok_or_else(|| EncodeError::InvalidParameter {
            msg: format!(
                "statistical time range endStep ({}) < startStep ({})",
                stat.end_step, spec.forecast_time
            ),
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

    let nv = crate::encode::sections::sec4_vertical_tail_nv(spec)?;
    let sec_len = base_len + (nv as usize) * 4;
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
    crate::encode::sections::write_sec4_vertical_tail(&mut s4[pos..], spec);
    Ok(s4)
}

// ============================================================================
// Specialized GRIB2 Section 4 PDT Metadata Parsing (Issue #26: 4.51..=4.91, etc.)
// ============================================================================

#[inline]
fn decode_scaled_u32_opt(sf: Option<i64>, sv: Option<i64>) -> Option<f64> {
    match (sf, sv) {
        (Some(s), Some(v)) => Some((v as f64) * codes_pow10(-s)),
        _ => None,
    }
}

#[inline]
fn decode_u8_opt_missing(b: u8) -> Option<i64> {
    if b == 0xff {
        None
    } else {
        Some(b as i64)
    }
}

/// One category entry in GRIB2 PDT `4.51` / `4.91` (`template.4.categorical.def`).
#[derive(Debug, Clone, PartialEq)]
pub struct CategoryLimitSpec {
    pub code_figure: u8,
    pub category_type: u8,
    pub scale_factor_of_lower_limit: Option<i64>,
    pub scaled_value_of_lower_limit: Option<i64>,
    pub lower_limit: Option<f64>,
    pub scale_factor_of_upper_limit: Option<i64>,
    pub scaled_value_of_upper_limit: Option<i64>,
    pub upper_limit: Option<f64>,
}

/// Parsed metadata for categorical forecast PDTs (`4.51`, `4.91`).
#[derive(Debug, Clone, PartialEq)]
pub struct CategoricalPdtInfo {
    pub pdt: u16,
    pub number_of_categories: u8,
    pub categories: Vec<CategoryLimitSpec>,
}

/// Parsed metadata for partitioned parameter PDTs (`4.53`, `4.54`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionedPdtInfo {
    pub pdt: u16,
    pub partition_table: u8,
    pub number_of_partitions: u8,
    pub partition_items: Vec<u16>,
    pub partition_number: u16,
}

/// Parsed metadata for spatio-temporal changing tile PDTs (`4.55`, `4.56`, `4.59`, `4.62`, `4.63`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TilePdtInfo {
    pub pdt: u16,
    pub tile_classification: u8,
    pub total_number_of_tile_attribute_pairs: u8,
    pub number_of_used_spatial_tiles: u8,
    pub tile_index: u8,
    pub number_of_used_tile_attributes: u8,
    pub attribute_of_tile: u8,
}

/// Parsed metadata for chemical distribution-function PDTs (`4.57`, `4.58`, `4.67`, `4.68`).
#[derive(Debug, Clone, PartialEq)]
pub struct ChemicalDistributionPdtInfo {
    pub pdt: u16,
    pub constituent_type: u16,
    pub number_of_mode_of_distribution: u16,
    pub mode_number: u16,
    pub type_of_distribution_function: u16,
    pub number_of_distribution_function_parameters: u8,
    pub distribution_parameters: Vec<Option<f64>>,
}

/// Parsed metadata for ensemble re-forecast PDTs (`4.60`, `4.61`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReforecastPdtInfo {
    pub pdt: u16,
    pub year_of_model_version: u16,
    pub month_of_model_version: u8,
    pub day_of_model_version: u8,
    pub hour_of_model_version: u8,
    pub minute_of_model_version: u8,
    pub second_of_model_version: u8,
    /// `YYYYMMDD` model version date.
    pub model_version_date: i64,
    /// `HHMM` model version time.
    pub model_version_time: i64,
}

/// Parsed metadata for post-processed forecast PDTs (`4.70`..=`4.73`, `4.89`, `4.90`, `4.208`..=`4.212`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostProcessedPdtInfo {
    pub pdt: u16,
    pub input_process_identifier: u16,
    pub input_originating_centre: u16,
    pub type_of_post_processing: u8,
    /// Present for post-processed quantile templates `4.89` and `4.90`.
    pub total_number_of_quantiles: Option<u16>,
    /// Present for post-processed quantile templates `4.89` and `4.90`.
    pub quantile_value: Option<u16>,
    /// Present for post-processed atmospheric chemical templates `4.210`..=`4.212`.
    pub constituent_type: Option<u16>,
    /// Present for post-processed ensemble re-forecast templates `4.208` and `4.209`.
    pub reforecast: Option<ReforecastPdtInfo>,
}

/// Parsed metadata for chemical constituent with source/sink PDTs (`4.76`..=`4.79`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChemicalSourceSinkPdtInfo {
    pub pdt: u16,
    pub constituent_type: u16,
    pub source_sink_chemical_physical_process: u8,
}

/// Parsed metadata for aerosol & optical property PDTs (`4.44`..=`4.50`, `4.80`..=`4.85`).
#[derive(Debug, Clone, PartialEq)]
pub struct AerosolOpticalPdtInfo {
    pub pdt: u16,
    pub aerosol_type: u16,
    pub source_sink_chemical_physical_process: Option<u8>,
    pub type_of_size_interval: u8,
    pub first_size: Option<f64>,
    pub second_size: Option<f64>,
    pub type_of_wavelength_interval: Option<u8>,
    pub first_wavelength: Option<f64>,
    pub second_wavelength: Option<f64>,
}

/// Parsed metadata for quantile forecast PDTs (`4.86`, `4.87`, `4.89`, `4.90`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantilePdtInfo {
    pub pdt: u16,
    pub total_number_of_quantiles: u16,
    pub quantile_value: u16,
}

/// One forecast entry in GRIB2 PDT `4.88` (`template.4.localtime.def`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalTimeForecastEntry {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub indicator_of_unit_for_forecast_time: u8,
    pub forecast_time: u32,
    pub number_of_time_increments: u8,
    pub indicator_of_unit_for_time_increment: u8,
    pub time_increment: u32,
}

/// Parsed metadata for local-time forecast PDTs (`4.88`, `4.92`..=`4.98`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalTimePdtInfo {
    pub pdt: u16,
    pub local_time_method: u8,
    pub number_of_forecasts_used_in_local_time: u8,
    pub forecasts: Vec<LocalTimeForecastEntry>,
    pub input_process_identifier: Option<u16>,
    pub input_originating_centre: Option<u16>,
    pub type_of_post_processing: Option<u8>,
    pub type_of_statistical_processing: Option<u8>,
    pub indicator_of_unit_for_time_range: Option<u8>,
    pub length_of_time_range: Option<u32>,
    pub number_of_statistically_processed_fields_for_local_time: Option<u8>,
}

/// Cluster spatial domain geometry for PDT `4.3`/`4.13` (rectangular) or `4.4`/`4.14` (circular).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClusterDomain {
    Rectangular {
        northern_latitude: u32,
        southern_latitude: u32,
        eastern_longitude: u32,
        western_longitude: u32,
    },
    Circular {
        central_latitude: u32,
        central_longitude: u32,
        radius: u32,
    },
}

/// Parsed metadata for ensemble cluster PDTs (`4.3`, `4.4`, `4.13`, `4.14`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterPdtInfo {
    pub pdt: u16,
    pub derived_forecast: u8,
    pub number_of_forecasts_in_ensemble: u8,
    pub cluster_identifier: u8,
    pub cluster_high_resolution: u8,
    pub cluster_low_resolution: u8,
    pub total_number_of_clusters: u8,
    pub clustering_method: u8,
    pub domain: ClusterDomain,
    pub number_of_forecasts_in_cluster: u8,
    pub scale_factor_of_standard_deviation: Option<u8>,
    pub scaled_value_of_standard_deviation: Option<u32>,
    pub scale_factor_of_distance_from_ensemble_mean: Option<u8>,
    pub scaled_value_of_distance_from_ensemble_mean: Option<u32>,
    pub ensemble_forecast_numbers: Vec<u8>,
}

/// Parsed metadata for 2D wave spectra PDTs (`4.99`..=`4.102`).
#[derive(Debug, Clone, PartialEq)]
pub struct WaveSpectraPdtInfo {
    pub pdt: u16,
    pub direction_number: u16,
    pub number_of_directions: u16,
    pub frequency_number: u16,
    pub number_of_frequencies: u16,
    pub scale_factor_of_directions: Option<i8>,
    pub scaled_directions: Vec<u32>,
    pub directions: Vec<f64>,
    pub scale_factor_of_frequencies: Option<i8>,
    pub scaled_frequencies: Vec<u32>,
    pub frequencies: Vec<f64>,
    pub type_of_direction_sequence: Option<u8>,
    pub direction_sequence_params: Vec<(i8, i32)>,
    pub type_of_frequency_sequence: Option<u8>,
    pub frequency_sequence_params: Vec<(i8, i32)>,
}

/// Parsed metadata for wave period-range PDTs (`4.103`, `4.104`).
#[derive(Debug, Clone, PartialEq)]
pub struct WavePeriodRangePdtInfo {
    pub pdt: u16,
    pub type_of_wave_period_interval: u8,
    pub lower_wave_period_limit: Option<f64>,
    pub upper_wave_period_limit: Option<f64>,
}

/// Parsed metadata for generalised tile PDTs (`4.113`..=`4.116`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneralisedTilePdtInfo {
    pub pdt: u16,
    pub tile_classification: u8,
    pub type_of_tile: u16,
    pub number_of_used_spatial_tiles: u8,
    pub number_of_used_tile_attribute_combinations_for_type_of_tile: u8,
    pub number_of_used_tile_attributes: u8,
    pub attributes_of_tile: Vec<u8>,
    pub total_number_of_tile_attribute_combinations: u8,
    pub tile_index: u8,
    pub combination_of_attributes_of_tile: String,
    pub uuid_of_data_group: String,
}

/// One reference-period time-range entry in `template.4.referenceperiod.def`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReferencePeriodTimeRangeSpec {
    pub type_of_statistical_processing: u8,
    pub indicator_of_unit_for_time_range: u8,
    pub length_of_time_range: u32,
}

/// Parsed metadata for reference-period / climate-anomaly PDTs (`4.105`..=`4.107`, `4.112`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferencePeriodPdtInfo {
    pub pdt: u16,
    pub type_of_reference_dataset: u8,
    pub type_of_relation_to_reference_dataset: u8,
    pub number_of_additional_parameters: u8,
    pub additional_parameters: Vec<(i8, i32)>,
    pub year_of_start: Option<u16>,
    pub month_of_start: Option<u8>,
    pub day_of_start: Option<u8>,
    pub hour_of_start: Option<u8>,
    pub minute_of_start: Option<u8>,
    pub second_of_start: Option<u8>,
    pub start_date: Option<i64>,
    pub sample_size_of_reference_period: u32,
    pub number_of_reference_period_time_ranges: u8,
    pub time_ranges: Vec<ReferencePeriodTimeRangeSpec>,
}

/// Structured metadata for specialized GRIB2 Section 4 Product Definition Templates.
#[derive(Debug, Clone, PartialEq)]
pub enum SpecializedPdtInfo {
    Categorical(CategoricalPdtInfo),
    Partitioned(PartitionedPdtInfo),
    Tile(TilePdtInfo),
    GeneralisedTile(GeneralisedTilePdtInfo),
    ChemicalDistribution(ChemicalDistributionPdtInfo),
    Reforecast(ReforecastPdtInfo),
    PostProcessed(PostProcessedPdtInfo),
    ChemicalSourceSink(ChemicalSourceSinkPdtInfo),
    AerosolOptical(AerosolOpticalPdtInfo),
    Quantile(QuantilePdtInfo),
    LocalTime(LocalTimePdtInfo),
    Cluster(ClusterPdtInfo),
    WaveSpectra(WaveSpectraPdtInfo),
    WavePeriodRange(WavePeriodRangePdtInfo),
    ReferencePeriod(ReferencePeriodPdtInfo),
}

/// Zero-allocation Tier-1 extract of Section 4 PDT fields needed by [`FilterPredicate`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PdtTier1Fields {
    pub parameter_category: i64,
    pub parameter_number: i64,
    pub type_of_first_fixed_surface: Option<i64>,
    pub scale_factor_of_first_fixed_surface: Option<i64>,
    pub scaled_value_of_first_fixed_surface: Option<i64>,
    pub type_of_second_fixed_surface: Option<i64>,
    pub scale_factor_of_second_fixed_surface: Option<i64>,
    pub scaled_value_of_second_fixed_surface: Option<i64>,
    pub number: Option<i64>,
    pub total_number: Option<i64>,
    pub constituent_type: Option<i64>,
    pub aerosol_type: Option<i64>,
    pub direction_number: Option<i64>,
    pub frequency_number: Option<i64>,
    pub number_of_directions: Option<i64>,
    pub number_of_frequencies: Option<i64>,
    pub satellite_series: Option<i64>,
    pub satellite_number: Option<i64>,
    pub instrument_type: Option<i64>,
    pub nb: Option<i64>,
}

static UNSUPPORTED_PDT_COUNT: AtomicU64 = AtomicU64::new(0);
static LAST_UNSUPPORTED_PDT: AtomicI64 = AtomicI64::new(-1);

#[inline]
fn record_unsupported_pdt(pdt: i64) {
    UNSUPPORTED_PDT_COUNT.fetch_add(1, Ordering::Relaxed);
    LAST_UNSUPPORTED_PDT.store(pdt, Ordering::Relaxed);
    if std::env::var_os("GRIBX_WARN_UNSUPPORTED_PDT").is_some_and(|v| !v.is_empty() && v != "0") {
        eprintln!(
            "gribx warning: unsupported GRIB2 Product Definition Template 4.{pdt}; metadata falls back to unknown"
        );
    }
}

/// Return `true` when `pdt` is supported by `gribx` Section 4 layout and metadata decoders.
#[inline]
pub fn is_supported_pdt(pdt: i64) -> bool {
    is_known_pdt_layout(pdt)
}

/// Number of unsupported GRIB2 Section 4 PDT fallbacks observed in this process.
#[inline]
pub fn unsupported_pdt_fallback_count() -> u64 {
    UNSUPPORTED_PDT_COUNT.load(Ordering::Relaxed)
}

/// Reset the unsupported GRIB2 Section 4 PDT diagnostic counter and last-seen PDT.
#[inline]
pub fn reset_unsupported_pdt_fallback_count() {
    UNSUPPORTED_PDT_COUNT.store(0, Ordering::Relaxed);
    LAST_UNSUPPORTED_PDT.store(-1, Ordering::Relaxed);
}

/// Return the most recent unsupported GRIB2 PDT number encountered, if any.
#[inline]
pub fn last_unsupported_pdt() -> Option<i64> {
    let v = LAST_UNSUPPORTED_PDT.load(Ordering::Relaxed);
    (v >= 0).then_some(v)
}

const PRE_CHEM: u16 = 1 << 0;
const PRE_AERO: u16 = 1 << 1;
const PRE_SOURCE: u16 = 1 << 2;
const PRE_RADIONUCLIDES: u16 = 1 << 3;
const PRE_SIZE: u16 = 1 << 4;
const PRE_OPTICAL: u16 = 1 << 5;
const PRE_WPR: u16 = 1 << 6;
const PRE_POSTPROC: u16 = 1 << 7;
const PRE_CHEM_DIST: u16 = 1 << 8;
const PRE_PARTITION: u16 = 1 << 9;
const PRE_TILE: u16 = 1 << 10;
const PRE_GEN_TILE: u16 = 1 << 11;
const PRE_RANDOM: u16 = 1 << 12;

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum EnsKind {
    None = 0,
    Eps3 = 1,
    Leps9 = 2,
    Derived2 = 3,
    LDerived5 = 4,
    Prob13 = 5,
    ProbLarge18 = 6,
    Quantile4 = 7,
    Percentile1 = 8,
    ClusterRect = 9,
    ClusterCirc = 10,
    Tile56 = 11,
    Categorical = 12,
}

const TAIL_REFORECAST: u32 = 1 << 4;
const TAIL_STAT: u32 = 1 << 5;
const TAIL_STAT_BEFORE_ENS: u32 = 1 << 6;
const TAIL_REFPERIOD: u32 = 1 << 7;
const TAIL_FOCAL: u32 = 1 << 8;
const TAIL_VERIF: u32 = 1 << 9;
const TAIL_LOCALTIME: u32 = 1 << 10;
const TAIL_LOC_STAT: u32 = 1 << 11;
const TAIL_HOV_STAT: u32 = 1 << 12;

#[derive(Clone, Copy)]
struct PdtDesc {
    pre: u16,
    tail: u32,
}

impl PdtDesc {
    #[inline]
    const fn new(pre: u16, ens: EnsKind, flags: u32) -> Self {
        Self {
            pre,
            tail: (ens as u32) | flags,
        }
    }

    #[inline]
    const fn ens(self) -> EnsKind {
        match self.tail & 0x0f {
            1 => EnsKind::Eps3,
            2 => EnsKind::Leps9,
            3 => EnsKind::Derived2,
            4 => EnsKind::LDerived5,
            5 => EnsKind::Prob13,
            6 => EnsKind::ProbLarge18,
            7 => EnsKind::Quantile4,
            8 => EnsKind::Percentile1,
            9 => EnsKind::ClusterRect,
            10 => EnsKind::ClusterCirc,
            11 => EnsKind::Tile56,
            12 => EnsKind::Categorical,
            _ => EnsKind::None,
        }
    }
}

const fn pdt_desc(pdt: i64) -> Option<PdtDesc> {
    let d = match pdt {
        0 | 7 | 15 | 1100 => PdtDesc::new(0, EnsKind::None, 0),
        1 => PdtDesc::new(0, EnsKind::Eps3, 0),
        2 => PdtDesc::new(0, EnsKind::Derived2, 0),
        3 => PdtDesc::new(0, EnsKind::ClusterRect, 0),
        4 => PdtDesc::new(0, EnsKind::ClusterCirc, 0),
        5 => PdtDesc::new(0, EnsKind::Prob13, 0),
        6 => PdtDesc::new(0, EnsKind::Percentile1, 0),
        8 => PdtDesc::new(0, EnsKind::None, TAIL_STAT),
        9 => PdtDesc::new(0, EnsKind::Prob13, TAIL_STAT),
        10 => PdtDesc::new(0, EnsKind::Percentile1, TAIL_STAT),
        11 => PdtDesc::new(0, EnsKind::Eps3, TAIL_STAT),
        12 => PdtDesc::new(0, EnsKind::Derived2, TAIL_STAT),
        13 => PdtDesc::new(0, EnsKind::ClusterRect, TAIL_STAT),
        14 => PdtDesc::new(0, EnsKind::ClusterCirc, TAIL_STAT),
        40 => PdtDesc::new(PRE_CHEM, EnsKind::None, 0),
        41 => PdtDesc::new(PRE_CHEM, EnsKind::Eps3, 0),
        42 => PdtDesc::new(PRE_CHEM, EnsKind::None, TAIL_STAT),
        43 => PdtDesc::new(PRE_CHEM, EnsKind::Eps3, TAIL_STAT),
        44 | 50 => PdtDesc::new(PRE_AERO | PRE_SIZE, EnsKind::None, 0),
        45 => PdtDesc::new(PRE_AERO | PRE_SIZE, EnsKind::Eps3, 0),
        46 => PdtDesc::new(PRE_AERO | PRE_SIZE, EnsKind::None, TAIL_STAT),
        47 => PdtDesc::new(PRE_AERO | PRE_SIZE, EnsKind::Eps3, TAIL_STAT),
        48 => PdtDesc::new(PRE_AERO | PRE_SIZE | PRE_OPTICAL, EnsKind::None, 0),
        49 => PdtDesc::new(PRE_AERO | PRE_SIZE | PRE_OPTICAL, EnsKind::Eps3, 0),
        51 => PdtDesc::new(0, EnsKind::Categorical, 0),
        53 => PdtDesc::new(PRE_PARTITION, EnsKind::None, 0),
        54 => PdtDesc::new(PRE_PARTITION, EnsKind::Eps3, 0),
        55 => PdtDesc::new(PRE_TILE, EnsKind::None, 0),
        56 => PdtDesc::new(PRE_TILE, EnsKind::Tile56, 0),
        57 => PdtDesc::new(PRE_CHEM_DIST, EnsKind::None, 0),
        58 => PdtDesc::new(PRE_CHEM_DIST, EnsKind::Eps3, 0),
        59 => PdtDesc::new(PRE_TILE, EnsKind::Eps3, 0),
        60 => PdtDesc::new(0, EnsKind::Eps3, TAIL_REFORECAST),
        61 => PdtDesc::new(0, EnsKind::Eps3, TAIL_REFORECAST | TAIL_STAT),
        62 => PdtDesc::new(PRE_TILE, EnsKind::None, TAIL_STAT),
        63 => PdtDesc::new(PRE_TILE, EnsKind::Eps3, TAIL_STAT),
        67 => PdtDesc::new(PRE_CHEM_DIST, EnsKind::None, TAIL_STAT),
        68 => PdtDesc::new(PRE_CHEM_DIST, EnsKind::Eps3, TAIL_STAT),
        70 => PdtDesc::new(PRE_POSTPROC, EnsKind::None, 0),
        71 => PdtDesc::new(PRE_POSTPROC, EnsKind::Eps3, 0),
        72 => PdtDesc::new(PRE_POSTPROC, EnsKind::None, TAIL_STAT),
        73 => PdtDesc::new(PRE_POSTPROC, EnsKind::Eps3, TAIL_STAT),
        76 => PdtDesc::new(PRE_CHEM | PRE_SOURCE, EnsKind::None, 0),
        77 => PdtDesc::new(PRE_CHEM | PRE_SOURCE, EnsKind::Eps3, 0),
        78 => PdtDesc::new(PRE_CHEM | PRE_SOURCE, EnsKind::None, TAIL_STAT),
        79 => PdtDesc::new(PRE_CHEM | PRE_SOURCE, EnsKind::Eps3, TAIL_STAT),
        80 => PdtDesc::new(
            PRE_AERO | PRE_SOURCE | PRE_SIZE | PRE_OPTICAL,
            EnsKind::None,
            0,
        ),
        81 => PdtDesc::new(
            PRE_AERO | PRE_SOURCE | PRE_SIZE | PRE_OPTICAL,
            EnsKind::Eps3,
            0,
        ),
        82 => PdtDesc::new(PRE_AERO | PRE_SOURCE | PRE_SIZE, EnsKind::None, TAIL_STAT),
        83 | 84 => PdtDesc::new(PRE_AERO | PRE_SOURCE | PRE_SIZE, EnsKind::Eps3, TAIL_STAT),
        85 => PdtDesc::new(PRE_AERO | PRE_SIZE, EnsKind::Eps3, TAIL_STAT),
        86 => PdtDesc::new(0, EnsKind::Quantile4, 0),
        87 => PdtDesc::new(0, EnsKind::Quantile4, TAIL_STAT),
        88 => PdtDesc::new(0, EnsKind::None, TAIL_LOCALTIME),
        89 => PdtDesc::new(PRE_POSTPROC, EnsKind::Quantile4, 0),
        90 => PdtDesc::new(PRE_POSTPROC, EnsKind::Quantile4, TAIL_STAT),
        91 => PdtDesc::new(0, EnsKind::Categorical, TAIL_STAT),
        92 => PdtDesc::new(0, EnsKind::Eps3, TAIL_LOCALTIME),
        93 => PdtDesc::new(PRE_POSTPROC, EnsKind::None, TAIL_LOCALTIME),
        94 => PdtDesc::new(PRE_POSTPROC, EnsKind::Eps3, TAIL_LOCALTIME),
        95 => PdtDesc::new(0, EnsKind::None, TAIL_LOCALTIME | TAIL_LOC_STAT),
        96 => PdtDesc::new(0, EnsKind::Eps3, TAIL_LOCALTIME | TAIL_LOC_STAT),
        97 => PdtDesc::new(PRE_POSTPROC, EnsKind::None, TAIL_LOCALTIME | TAIL_LOC_STAT),
        98 => PdtDesc::new(PRE_POSTPROC, EnsKind::Eps3, TAIL_LOCALTIME | TAIL_LOC_STAT),
        103 => PdtDesc::new(PRE_WPR, EnsKind::None, 0),
        104 => PdtDesc::new(PRE_WPR, EnsKind::Eps3, 0),
        105 => PdtDesc::new(
            0,
            EnsKind::None,
            TAIL_STAT | TAIL_STAT_BEFORE_ENS | TAIL_REFPERIOD,
        ),
        106 => PdtDesc::new(
            0,
            EnsKind::Eps3,
            TAIL_STAT | TAIL_STAT_BEFORE_ENS | TAIL_REFPERIOD,
        ),
        107 => PdtDesc::new(
            0,
            EnsKind::Derived2,
            TAIL_STAT | TAIL_STAT_BEFORE_ENS | TAIL_REFPERIOD,
        ),
        108 => PdtDesc::new(PRE_OPTICAL, EnsKind::None, 0),
        109 => PdtDesc::new(PRE_OPTICAL, EnsKind::Eps3, 0),
        110 => PdtDesc::new(PRE_OPTICAL, EnsKind::None, TAIL_STAT),
        111 => PdtDesc::new(PRE_OPTICAL, EnsKind::Eps3, TAIL_STAT),
        112 => PdtDesc::new(
            0,
            EnsKind::Prob13,
            TAIL_STAT | TAIL_STAT_BEFORE_ENS | TAIL_REFPERIOD,
        ),
        113 => PdtDesc::new(PRE_GEN_TILE, EnsKind::None, 0),
        114 => PdtDesc::new(PRE_GEN_TILE, EnsKind::None, TAIL_STAT),
        115 => PdtDesc::new(PRE_GEN_TILE, EnsKind::Leps9, 0),
        116 => PdtDesc::new(PRE_GEN_TILE, EnsKind::Leps9, TAIL_STAT),
        117 => PdtDesc::new(0, EnsKind::Leps9, 0),
        118 => PdtDesc::new(0, EnsKind::Leps9, TAIL_STAT),
        119 => PdtDesc::new(0, EnsKind::ProbLarge18, 0),
        120 => PdtDesc::new(0, EnsKind::ProbLarge18, TAIL_STAT),
        121 => PdtDesc::new(0, EnsKind::ProbLarge18, TAIL_FOCAL),
        122 => PdtDesc::new(0, EnsKind::ProbLarge18, TAIL_STAT | TAIL_FOCAL),
        123 => PdtDesc::new(
            0,
            EnsKind::ProbLarge18,
            TAIL_STAT | TAIL_STAT_BEFORE_ENS | TAIL_REFPERIOD | TAIL_FOCAL,
        ),
        124 => PdtDesc::new(PRE_CHEM | PRE_SOURCE | PRE_RADIONUCLIDES, EnsKind::None, 0),
        125 => PdtDesc::new(PRE_CHEM | PRE_SOURCE | PRE_RADIONUCLIDES, EnsKind::Eps3, 0),
        126 => PdtDesc::new(
            PRE_CHEM | PRE_SOURCE | PRE_RADIONUCLIDES,
            EnsKind::None,
            TAIL_STAT,
        ),
        127 => PdtDesc::new(
            PRE_CHEM | PRE_SOURCE | PRE_RADIONUCLIDES,
            EnsKind::Eps3,
            TAIL_STAT,
        ),
        128 => PdtDesc::new(0, EnsKind::None, TAIL_REFPERIOD),
        129 => PdtDesc::new(0, EnsKind::Eps3, TAIL_REFPERIOD),
        130 => PdtDesc::new(0, EnsKind::Derived2, TAIL_REFPERIOD),
        131 => PdtDesc::new(0, EnsKind::Prob13, TAIL_REFPERIOD),
        132 => PdtDesc::new(0, EnsKind::Quantile4, TAIL_REFPERIOD),
        133 => PdtDesc::new(PRE_POSTPROC, EnsKind::Quantile4, TAIL_REFPERIOD),
        134 => PdtDesc::new(0, EnsKind::Quantile4, TAIL_STAT | TAIL_REFPERIOD),
        135 => PdtDesc::new(PRE_POSTPROC, EnsKind::Quantile4, TAIL_STAT | TAIL_REFPERIOD),
        136 => PdtDesc::new(0, EnsKind::ProbLarge18, TAIL_REFPERIOD | TAIL_FOCAL),
        137 => PdtDesc::new(0, EnsKind::LDerived5, TAIL_REFORECAST),
        138 => PdtDesc::new(0, EnsKind::LDerived5, TAIL_REFORECAST | TAIL_STAT),
        139 => PdtDesc::new(PRE_WPR, EnsKind::None, TAIL_REFORECAST),
        140 => PdtDesc::new(PRE_WPR, EnsKind::Leps9, TAIL_REFORECAST),
        143 => PdtDesc::new(PRE_RANDOM, EnsKind::Leps9, 0),
        144 => PdtDesc::new(PRE_WPR, EnsKind::None, TAIL_STAT),
        145 => PdtDesc::new(PRE_WPR, EnsKind::Leps9, TAIL_STAT),
        146 => PdtDesc::new(0, EnsKind::None, TAIL_VERIF),
        147 => PdtDesc::new(0, EnsKind::None, TAIL_STAT | TAIL_VERIF),
        148 => PdtDesc::new(0, EnsKind::Leps9, TAIL_VERIF),
        149 => PdtDesc::new(0, EnsKind::Leps9, TAIL_STAT | TAIL_VERIF),
        150 => PdtDesc::new(0, EnsKind::LDerived5, TAIL_VERIF),
        151 => PdtDesc::new(0, EnsKind::LDerived5, TAIL_STAT | TAIL_VERIF),
        152 => PdtDesc::new(PRE_CHEM, EnsKind::Leps9, TAIL_REFORECAST),
        153 => PdtDesc::new(PRE_CHEM, EnsKind::Leps9, TAIL_REFORECAST | TAIL_STAT),
        154 => PdtDesc::new(0, EnsKind::Leps9, TAIL_REFORECAST),
        155 => PdtDesc::new(0, EnsKind::Leps9, TAIL_REFORECAST | TAIL_STAT),
        156 => PdtDesc::new(PRE_AERO | PRE_SIZE | PRE_OPTICAL, EnsKind::None, TAIL_STAT),
        157 => PdtDesc::new(PRE_AERO | PRE_SIZE | PRE_OPTICAL, EnsKind::Leps9, TAIL_STAT),
        158 => PdtDesc::new(
            PRE_AERO | PRE_SOURCE | PRE_SIZE | PRE_OPTICAL,
            EnsKind::None,
            TAIL_STAT,
        ),
        159 => PdtDesc::new(
            PRE_AERO | PRE_SOURCE | PRE_SIZE | PRE_OPTICAL,
            EnsKind::Leps9,
            TAIL_STAT,
        ),
        160 => PdtDesc::new(PRE_WPR, EnsKind::LDerived5, 0),
        161 => PdtDesc::new(PRE_WPR, EnsKind::LDerived5, TAIL_STAT),
        162 => PdtDesc::new(PRE_WPR, EnsKind::ProbLarge18, 0),
        163 => PdtDesc::new(PRE_WPR, EnsKind::ProbLarge18, TAIL_STAT),
        164 => PdtDesc::new(PRE_WPR, EnsKind::Quantile4, 0),
        165 => PdtDesc::new(PRE_WPR, EnsKind::Quantile4, TAIL_STAT),
        166 => PdtDesc::new(PRE_CHEM, EnsKind::LDerived5, 0),
        167 => PdtDesc::new(PRE_CHEM, EnsKind::LDerived5, TAIL_STAT),
        168 => PdtDesc::new(PRE_AERO | PRE_SIZE, EnsKind::LDerived5, 0),
        169 => PdtDesc::new(PRE_AERO | PRE_SIZE | PRE_OPTICAL, EnsKind::LDerived5, 0),
        170 => PdtDesc::new(PRE_CHEM | PRE_SOURCE, EnsKind::LDerived5, 0),
        171 => PdtDesc::new(PRE_CHEM | PRE_SOURCE, EnsKind::LDerived5, TAIL_STAT),
        172 => PdtDesc::new(
            PRE_AERO | PRE_SOURCE | PRE_SIZE | PRE_OPTICAL,
            EnsKind::LDerived5,
            0,
        ),
        173 => PdtDesc::new(
            PRE_AERO | PRE_SOURCE | PRE_SIZE,
            EnsKind::LDerived5,
            TAIL_STAT,
        ),
        174 => PdtDesc::new(PRE_AERO | PRE_SIZE, EnsKind::LDerived5, TAIL_STAT),
        175 => PdtDesc::new(
            PRE_AERO | PRE_SIZE | PRE_OPTICAL,
            EnsKind::LDerived5,
            TAIL_STAT,
        ),
        176 => PdtDesc::new(
            PRE_AERO | PRE_SOURCE | PRE_SIZE | PRE_OPTICAL,
            EnsKind::LDerived5,
            TAIL_STAT,
        ),
        177 => PdtDesc::new(PRE_CHEM, EnsKind::Quantile4, 0),
        178 => PdtDesc::new(PRE_CHEM, EnsKind::Quantile4, TAIL_STAT),
        179 => PdtDesc::new(PRE_AERO | PRE_SIZE, EnsKind::Quantile4, 0),
        180 => PdtDesc::new(PRE_AERO | PRE_SIZE | PRE_OPTICAL, EnsKind::Quantile4, 0),
        181 => PdtDesc::new(PRE_CHEM | PRE_SOURCE, EnsKind::Quantile4, 0),
        182 => PdtDesc::new(PRE_CHEM | PRE_SOURCE, EnsKind::Quantile4, TAIL_STAT),
        183 => PdtDesc::new(
            PRE_AERO | PRE_SOURCE | PRE_SIZE | PRE_OPTICAL,
            EnsKind::Quantile4,
            0,
        ),
        184 => PdtDesc::new(
            PRE_AERO | PRE_SOURCE | PRE_SIZE,
            EnsKind::Quantile4,
            TAIL_STAT,
        ),
        185 => PdtDesc::new(PRE_AERO | PRE_SIZE, EnsKind::Quantile4, TAIL_STAT),
        186 => PdtDesc::new(
            PRE_AERO | PRE_SIZE | PRE_OPTICAL,
            EnsKind::Quantile4,
            TAIL_STAT,
        ),
        187 => PdtDesc::new(
            PRE_AERO | PRE_SOURCE | PRE_SIZE | PRE_OPTICAL,
            EnsKind::Quantile4,
            TAIL_STAT,
        ),
        188 => PdtDesc::new(PRE_CHEM, EnsKind::ProbLarge18, 0),
        189 => PdtDesc::new(PRE_CHEM, EnsKind::ProbLarge18, TAIL_STAT),
        190 => PdtDesc::new(PRE_AERO | PRE_SIZE, EnsKind::ProbLarge18, 0),
        191 => PdtDesc::new(PRE_AERO | PRE_SIZE | PRE_OPTICAL, EnsKind::ProbLarge18, 0),
        192 => PdtDesc::new(PRE_CHEM | PRE_SOURCE, EnsKind::ProbLarge18, 0),
        193 => PdtDesc::new(PRE_CHEM | PRE_SOURCE, EnsKind::ProbLarge18, TAIL_STAT),
        194 => PdtDesc::new(
            PRE_AERO | PRE_SOURCE | PRE_SIZE | PRE_OPTICAL,
            EnsKind::ProbLarge18,
            0,
        ),
        195 => PdtDesc::new(
            PRE_AERO | PRE_SOURCE | PRE_SIZE,
            EnsKind::ProbLarge18,
            TAIL_STAT,
        ),
        196 => PdtDesc::new(PRE_AERO | PRE_SIZE, EnsKind::ProbLarge18, TAIL_STAT),
        197 => PdtDesc::new(
            PRE_AERO | PRE_SIZE | PRE_OPTICAL,
            EnsKind::ProbLarge18,
            TAIL_STAT,
        ),
        198 => PdtDesc::new(
            PRE_AERO | PRE_SOURCE | PRE_SIZE | PRE_OPTICAL,
            EnsKind::ProbLarge18,
            TAIL_STAT,
        ),
        199 => PdtDesc::new(PRE_POSTPROC, EnsKind::LDerived5, 0),
        200 => PdtDesc::new(PRE_POSTPROC, EnsKind::LDerived5, TAIL_STAT),
        201 => PdtDesc::new(PRE_POSTPROC, EnsKind::ProbLarge18, 0),
        202 => PdtDesc::new(PRE_POSTPROC, EnsKind::ProbLarge18, TAIL_STAT),
        208 => PdtDesc::new(PRE_POSTPROC, EnsKind::Leps9, TAIL_REFORECAST),
        209 => PdtDesc::new(PRE_POSTPROC, EnsKind::Leps9, TAIL_REFORECAST | TAIL_STAT),
        210 => PdtDesc::new(PRE_CHEM | PRE_POSTPROC, EnsKind::None, 0),
        211 => PdtDesc::new(PRE_CHEM | PRE_POSTPROC, EnsKind::Leps9, 0),
        212 => PdtDesc::new(PRE_CHEM | PRE_POSTPROC, EnsKind::None, TAIL_STAT),
        213 => PdtDesc::new(PRE_CHEM | PRE_POSTPROC, EnsKind::Leps9, TAIL_STAT),
        214 => PdtDesc::new(PRE_AERO | PRE_SIZE | PRE_POSTPROC, EnsKind::None, 0),
        215 => PdtDesc::new(PRE_AERO | PRE_SIZE | PRE_POSTPROC, EnsKind::Leps9, 0),
        216 => PdtDesc::new(PRE_AERO | PRE_SIZE | PRE_POSTPROC, EnsKind::None, TAIL_STAT),
        217 => PdtDesc::new(
            PRE_AERO | PRE_SIZE | PRE_POSTPROC,
            EnsKind::Leps9,
            TAIL_STAT,
        ),
        218 => PdtDesc::new(PRE_CHEM | PRE_POSTPROC, EnsKind::LDerived5, 0),
        219 => PdtDesc::new(PRE_CHEM | PRE_POSTPROC, EnsKind::LDerived5, TAIL_STAT),
        220 => PdtDesc::new(PRE_AERO | PRE_SIZE | PRE_POSTPROC, EnsKind::LDerived5, 0),
        221 => PdtDesc::new(
            PRE_AERO | PRE_SIZE | PRE_POSTPROC,
            EnsKind::LDerived5,
            TAIL_STAT,
        ),
        222 => PdtDesc::new(0, EnsKind::Leps9, TAIL_FOCAL),
        223 => PdtDesc::new(0, EnsKind::Leps9, TAIL_STAT | TAIL_FOCAL),
        224 => PdtDesc::new(PRE_AERO | PRE_SOURCE | PRE_SIZE, EnsKind::None, 0),
        225 => PdtDesc::new(PRE_AERO | PRE_SOURCE | PRE_SIZE, EnsKind::Leps9, 0),
        226 => PdtDesc::new(PRE_AERO | PRE_SOURCE | PRE_SIZE, EnsKind::LDerived5, 0),
        227 => PdtDesc::new(PRE_AERO | PRE_SOURCE | PRE_SIZE, EnsKind::Quantile4, 0),
        228 => PdtDesc::new(PRE_AERO | PRE_SOURCE | PRE_SIZE, EnsKind::ProbLarge18, 0),
        1101 => PdtDesc::new(0, EnsKind::None, TAIL_HOV_STAT),
        _ => return None,
    };
    Some(d)
}

#[inline]
fn is_known_pdt_layout(pdt: i64) -> bool {
    matches!(
        pdt,
        20 | 30..=35 | 99..=102 | 141 | 142 | 203..=207 | 254 | 311 | 1000..=1002 | 40033 | 40034
    ) || pdt_desc(pdt).is_some()
}

#[inline]
pub(crate) fn ft_len_for_pdt(pdt: i64, sec4_len: usize, nv: usize) -> usize {
    if matches!(pdt, 88 | 92..=98) {
        3
    } else if pdt == 44 && sec4_len.saturating_sub(4 * nv) == 45 {
        9
    } else {
        11
    }
}

/// Shared Section 4 field layout derived directly from the WMO/ecCodes PDT table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Grib2PdtLayout {
    pub pdt: i64,
    pub ft_pos: Option<usize>,
    pub ft_bytes: usize,
    pub surf_pos: Option<usize>,
    pub number_pos: Option<usize>,
    pub number_bytes: u8,
    pub total_number_pos: Option<usize>,
    pub total_number_bytes: u8,
    pub ensemble_total_pos: Option<usize>,
    pub stat_pos: Option<usize>,
    pub min_body_len: usize,
}

/// Prefix byte count inside `&sec4[11..]` before the generating-process/forecast-time block.
#[inline]
fn pdt_prefix_len_from_body(desc: PdtDesc, b: &[u8]) -> Option<usize> {
    let pre = desc.pre;
    if (pre & PRE_CHEM_DIST) != 0 {
        return (b.len() >= 11).then(|| 9 + 5 * (b[10] as usize));
    }
    if (pre & PRE_PARTITION) != 0 {
        return (b.len() >= 4).then(|| 4 + 2 * (b[3] as usize));
    }
    if (pre & PRE_TILE) != 0 {
        return Some(6);
    }
    if (pre & PRE_GEN_TILE) != 0 {
        return (b.len() >= 8).then(|| 24 + (b[7] as usize));
    }
    let mut len = 0usize;
    if (pre & (PRE_CHEM | PRE_AERO)) != 0 {
        len += 2;
    }
    if (pre & PRE_SOURCE) != 0 {
        len += 1;
    }
    if (pre & PRE_RADIONUCLIDES) != 0 {
        len += 22;
    }
    if (pre & PRE_SIZE) != 0 {
        len += 11;
    }
    if (pre & (PRE_OPTICAL | PRE_WPR)) != 0 {
        len += 11;
    }
    if (pre & PRE_POSTPROC) != 0 {
        len += 5;
    }
    Some(len)
}

#[inline]
fn sat_layout_params(pdt: i64) -> Option<(usize, usize, usize, bool, bool, bool, bool)> {
    // (nb_off, bands_start, stride, has_ft, has_eps, is_leps, has_stat)
    match pdt {
        30 => Some((4, 5, 10, false, false, false, false)),
        31 => Some((4, 5, 11, false, false, false, false)),
        35 => Some((5, 6, 11, false, false, false, false)),
        32 => Some((13, 14, 11, true, false, false, false)),
        33 | 40033 => Some((13, 14, 11, true, true, false, false)),
        34 | 40034 => Some((13, 14, 11, true, true, false, true)),
        203 => Some((4, 5, 19, false, false, false, false)),
        207 => Some((5, 6, 19, false, false, false, false)),
        204 => Some((13, 14, 19, true, false, false, false)),
        205 => Some((13, 14, 19, true, true, true, false)),
        206 => Some((13, 14, 19, true, true, true, true)),
        311 => Some((4, 6, 11, false, false, false, false)),
        _ => None,
    }
}

#[inline]
fn stat_block_end(sec4: &[u8], stat_start: usize) -> usize {
    let nr = sec4
        .get(stat_start + 7)
        .copied()
        .filter(|&n| n > 0)
        .unwrap_or(1) as usize;
    stat_start + 12 + nr * 12
}

#[inline]
fn refperiod_block_end(sec4: &[u8], start: usize) -> usize {
    let Some(nadd) = sec4.get(start + 2).copied() else {
        return start + 21;
    };
    let nref_off = start + 3 + (nadd as usize) * 5 + 11;
    let nref = sec4.get(nref_off).copied().filter(|&n| n > 0).unwrap_or(1) as usize;
    nref_off + 1 + nref * 6
}

#[inline]
fn focal_block_end(sec4: &[u8], start: usize) -> usize {
    let nspat = sec4.get(start + 1).copied().filter(|&n| n > 0).unwrap_or(1) as usize;
    start + 18 + nspat * 4
}

#[inline]
fn verif_block_end(sec4: &[u8], start: usize) -> usize {
    let Some(nadd) = sec4.get(start + 6).copied() else {
        return start + 28;
    };
    let nverif_off = start + 7 + (nadd as usize) * 5 + 7;
    let nverif = sec4.get(nverif_off).copied().unwrap_or(1) as usize;
    nverif_off + 1 + nverif * 11 + 2
}

/// Compute exact Section 4 byte offsets for mutation/inspection, rejecting unsupported PDTs.
pub(crate) fn compute_grib2_pdt_layout(sec4: &[u8]) -> Result<Grib2PdtLayout, String> {
    if sec4.len() < 11 {
        return Err(format!(
            "GRIB2 Section 4 too short ({} bytes < 11)",
            sec4.len()
        ));
    }
    let sec4_len = sec4.len();
    let nv = u16_be(&sec4[5..7]) as usize;
    let pdt = u16_be(&sec4[7..9]) as i64;
    let b = &sec4[9..];

    if pdt == 20 {
        return Ok(Grib2PdtLayout {
            pdt,
            ft_pos: None,
            ft_bytes: 0,
            surf_pos: None,
            number_pos: None,
            number_bytes: 0,
            total_number_pos: None,
            total_number_bytes: 0,
            ensemble_total_pos: None,
            stat_pos: None,
            min_body_len: 43,
        });
    }
    if pdt == 254 {
        return Ok(Grib2PdtLayout {
            pdt,
            ft_pos: None,
            ft_bytes: 0,
            surf_pos: None,
            number_pos: None,
            number_bytes: 0,
            total_number_pos: None,
            total_number_bytes: 0,
            ensemble_total_pos: None,
            stat_pos: None,
            min_body_len: 15,
        });
    }

    if let Some((nb_off, bands_start, stride, has_ft, has_eps, is_leps, has_stat)) =
        sat_layout_params(pdt)
    {
        if b.len() <= nb_off {
            return Err(format!(
                "truncated GRIB2 Section 4 for PDT 4.{pdt} ({sec4_len} bytes)"
            ));
        }
        let nb = b[nb_off] as usize;
        let bands_end = 9 + bands_start + nb * stride;
        let eps_len = if !has_eps {
            0
        } else if is_leps {
            9
        } else {
            3
        };
        let (number_pos, number_bytes, total_number_pos, total_number_bytes) =
            if has_eps && bands_end + eps_len <= sec4_len {
                if is_leps {
                    (Some(bands_end + 1), 4, Some(bands_end + 5), 4)
                } else {
                    (Some(bands_end + 1), 1, Some(bands_end + 2), 1)
                }
            } else {
                (None, 0, None, 0)
            };
        let stat_pos = if has_stat && bands_end + eps_len + 12 <= sec4_len {
            Some(bands_end + eps_len)
        } else {
            None
        };
        let (ft_pos, ft_bytes) = if has_ft && sec4_len >= 22 {
            (Some(11), 11)
        } else {
            (None, 0)
        };
        let min_body_len = if has_stat {
            stat_block_end(sec4, bands_end + eps_len)
        } else {
            bands_end + eps_len
        };
        return Ok(Grib2PdtLayout {
            pdt,
            ft_pos,
            ft_bytes,
            surf_pos: None,
            number_pos,
            number_bytes,
            total_number_pos,
            total_number_bytes,
            ensemble_total_pos: total_number_pos,
            stat_pos,
            min_body_len,
        });
    }

    if matches!(pdt, 99..=102 | 141 | 142) {
        let mut pos = 19usize;
        let ft_bytes = 11usize;
        if pos + ft_bytes > sec4_len {
            return Err(format!(
                "truncated GRIB2 Section 4 for PDT 4.{pdt} at offset {pos}"
            ));
        }
        let ft_pos = Some(pos);
        pos += ft_bytes;
        let (number_pos, number_bytes, total_number_pos, total_number_bytes) =
            if matches!(pdt, 100 | 102) && pos + 3 <= sec4_len {
                (Some(pos + 1), 1, Some(pos + 2), 1)
            } else if pdt == 142 && pos + 9 <= sec4_len {
                (Some(pos + 1), 4, Some(pos + 5), 4)
            } else {
                (None, 0, None, 0)
            };
        let nd = u16_be(&sec4[13..15]) as usize;
        let nf = u16_be(&sec4[17..19]) as usize;
        let wave_list = 2usize.saturating_add(4usize.saturating_mul(nd.saturating_add(nf)));
        let min_body_len = pos
            + match pdt {
                100 | 102 => 3,
                141 => 7 + wave_list,
                142 => 9 + 7 + wave_list,
                _ => 0,
            };
        return Ok(Grib2PdtLayout {
            pdt,
            ft_pos,
            ft_bytes,
            surf_pos: None,
            number_pos,
            number_bytes,
            total_number_pos,
            total_number_bytes,
            ensemble_total_pos: total_number_pos,
            stat_pos: None,
            min_body_len,
        });
    }

    if matches!(pdt, 1000..=1002) {
        if sec4_len < 22 {
            return Err(format!(
                "truncated GRIB2 Section 4 for PDT 4.{pdt} ({sec4_len} bytes)"
            ));
        }
        let stat_pos = (pdt == 1001).then_some(22);
        let min_body_len = match pdt {
            1000 => 22,
            1001 => stat_block_end(sec4, 22),
            _ => 35,
        };
        return Ok(Grib2PdtLayout {
            pdt,
            ft_pos: Some(11),
            ft_bytes: 11,
            surf_pos: None,
            number_pos: None,
            number_bytes: 0,
            total_number_pos: None,
            total_number_bytes: 0,
            ensemble_total_pos: None,
            stat_pos,
            min_body_len,
        });
    }

    let desc = pdt_desc(pdt).ok_or_else(|| {
        format!("unsupported GRIB2 Product Definition Template 4.{pdt} for Section 4 mutation")
    })?;
    let prefix = pdt_prefix_len_from_body(desc, b)
        .ok_or_else(|| format!("truncated GRIB2 Section 4 prefix for PDT 4.{pdt}"))?;
    let mut pos = 11usize + prefix;
    let ft_bytes = ft_len_for_pdt(pdt, sec4_len, nv);
    if pos + ft_bytes > sec4_len {
        return Err(format!(
            "truncated GRIB2 Section 4 for PDT 4.{pdt} at offset {pos}"
        ));
    }
    let ft_pos = Some(pos);
    pos += ft_bytes;
    if (desc.pre & PRE_RANDOM) != 0 {
        pos += 18;
    }

    if pos + 12 > sec4_len {
        return Err(format!(
            "truncated GRIB2 Section 4 fixed surfaces for PDT 4.{pdt} at offset {pos}"
        ));
    }
    let surf_pos = Some(pos);
    pos += 12;

    let mut number_pos = None;
    let mut number_bytes = 0u8;
    let mut total_number_pos = None;
    let mut total_number_bytes = 0u8;
    let mut ensemble_total_pos = None;
    let mut stat_pos = None;

    let has_stat = (desc.tail & TAIL_STAT) != 0;
    if has_stat && (desc.tail & TAIL_STAT_BEFORE_ENS) != 0 {
        if pos + 12 <= sec4_len {
            stat_pos = Some(pos);
        }
        pos = stat_block_end(sec4, pos);
    }

    match desc.ens() {
        EnsKind::None => {}
        EnsKind::Eps3 => {
            if pos + 3 <= sec4_len {
                number_pos = Some(pos + 1);
                number_bytes = 1;
                total_number_pos = Some(pos + 2);
                total_number_bytes = 1;
                ensemble_total_pos = Some(pos + 2);
            }
            pos += 3;
        }
        EnsKind::Leps9 => {
            if pos + 9 <= sec4_len {
                number_pos = Some(pos + 1);
                number_bytes = 4;
                total_number_pos = Some(pos + 5);
                total_number_bytes = 4;
                ensemble_total_pos = Some(pos + 5);
            }
            pos += 9;
        }
        EnsKind::Derived2 => {
            if pos + 2 <= sec4_len {
                total_number_pos = Some(pos + 1);
                total_number_bytes = 1;
                ensemble_total_pos = Some(pos + 1);
            }
            pos += 2;
        }
        EnsKind::LDerived5 => {
            if pos + 5 <= sec4_len {
                total_number_pos = Some(pos + 1);
                total_number_bytes = 4;
                ensemble_total_pos = Some(pos + 1);
            }
            pos += 5;
        }
        EnsKind::Tile56 => {
            if pos + 2 <= sec4_len {
                number_pos = Some(pos);
                number_bytes = 1;
                total_number_pos = Some(pos + 1);
                total_number_bytes = 1;
                ensemble_total_pos = Some(pos + 1);
            }
            pos += 2;
        }
        EnsKind::ClusterRect => {
            if pos + 34 <= sec4_len {
                ensemble_total_pos = Some(pos + 1);
                number_pos = Some(pos + 2);
                number_bytes = 1;
                total_number_pos = Some(pos + 5);
                total_number_bytes = 1;
            }
            pos += 34;
        }
        EnsKind::ClusterCirc => {
            if pos + 30 <= sec4_len {
                ensemble_total_pos = Some(pos + 1);
                number_pos = Some(pos + 2);
                number_bytes = 1;
                total_number_pos = Some(pos + 5);
                total_number_bytes = 1;
            }
            pos += 30;
        }
        EnsKind::Prob13 => {
            pos += 13;
        }
        EnsKind::ProbLarge18 => {
            if pos + 18 <= sec4_len {
                total_number_pos = Some(pos + 1);
                total_number_bytes = 4;
                ensemble_total_pos = Some(pos + 1);
            }
            pos += 18;
        }
        EnsKind::Quantile4 => {
            pos += 4;
        }
        EnsKind::Percentile1 => {
            pos += 1;
        }
        EnsKind::Categorical => {
            let ncat = sec4.get(pos).copied().unwrap_or(0) as usize;
            pos += 1 + ncat * 12;
        }
    }

    if (desc.tail & TAIL_REFORECAST) != 0 {
        pos += 7;
    }
    if has_stat && (desc.tail & TAIL_STAT_BEFORE_ENS) == 0 {
        if pos + 12 <= sec4_len {
            stat_pos = Some(pos);
        }
        pos = stat_block_end(sec4, pos);
    }
    if (desc.tail & TAIL_REFPERIOD) != 0 {
        pos = refperiod_block_end(sec4, pos);
    }
    if (desc.tail & TAIL_FOCAL) != 0 {
        pos = focal_block_end(sec4, pos);
    }
    if (desc.tail & TAIL_VERIF) != 0 {
        pos = verif_block_end(sec4, pos);
    }
    if (desc.tail & TAIL_LOC_STAT) != 0 {
        pos += 7;
    }
    if (desc.tail & TAIL_LOCALTIME) != 0 {
        pos += 2;
    }
    if (desc.tail & TAIL_HOV_STAT) != 0 {
        pos += 16;
    }

    Ok(Grib2PdtLayout {
        pdt,
        ft_pos,
        ft_bytes,
        surf_pos,
        number_pos,
        number_bytes,
        total_number_pos,
        total_number_bytes,
        ensemble_total_pos,
        stat_pos,
        min_body_len: pos,
    })
}

/// Zero-allocation Tier-1 byte extractor for Section 4 (`b = &sec4[9..]`).
pub(crate) fn extract_grib2_pdt_tier1(
    pdt: i64,
    b: &[u8],
    sec4_len: usize,
    nv: usize,
) -> PdtTier1Fields {
    let mut out = PdtTier1Fields::default();
    if b.len() < 2 {
        return out;
    }
    out.parameter_category = b[0] as i64;
    out.parameter_number = b[1] as i64;

    if !is_known_pdt_layout(pdt) {
        return out;
    }

    if let Some((nb_off, bands_start, stride, _, has_eps, is_leps, _)) = sat_layout_params(pdt) {
        if let Some(sat) = parse_grib2_satellite_pdt(pdt, b) {
            out.nb = Some(i64::from(sat.nb));
            out.satellite_series = sat.satellite_series.map(i64::from);
            out.satellite_number = sat.satellite_number.map(i64::from);
            out.instrument_type = sat.instrument_type.map(i64::from);
            if has_eps {
                let bands_end = bands_start + (sat.nb as usize) * stride;
                if is_leps && bands_end + 9 <= b.len() {
                    out.number = Some(u32_be(&b[bands_end + 1..bands_end + 5]) as i64);
                    out.total_number = Some(u32_be(&b[bands_end + 5..bands_end + 9]) as i64);
                } else {
                    out.number = sat.perturbation_number.map(i64::from);
                    out.total_number = sat.number_of_forecasts_in_ensemble.map(i64::from);
                }
            }
        }
        let _ = nb_off;
        return out;
    }

    if matches!(pdt, 20 | 254 | 1000..=1002) {
        return out;
    }

    if matches!(pdt, 99..=102 | 141 | 142) {
        let mut pos = 2usize;
        if pos + 8 > b.len() {
            return out;
        }
        out.direction_number = Some(u16_be(&b[pos..pos + 2]) as i64);
        out.number_of_directions = Some(u16_be(&b[pos + 2..pos + 4]) as i64);
        out.frequency_number = Some(u16_be(&b[pos + 4..pos + 6]) as i64);
        out.number_of_frequencies = Some(u16_be(&b[pos + 6..pos + 8]) as i64);
        pos += 19;
        if matches!(pdt, 100 | 102) && pos + 3 <= b.len() {
            out.number = Some(b[pos + 1] as i64);
            out.total_number = Some(b[pos + 2] as i64);
        } else if pdt == 142 && pos + 9 <= b.len() {
            out.number = Some(u32_be(&b[pos + 1..pos + 5]) as i64);
            out.total_number = Some(u32_be(&b[pos + 5..pos + 9]) as i64);
        }
        return out;
    }

    let Some(desc) = pdt_desc(pdt) else {
        return out;
    };
    let Some(prefix) = pdt_prefix_len_from_body(desc, b) else {
        return out;
    };
    if 2 + prefix > b.len() {
        return out;
    }
    if (desc.pre & PRE_CHEM) != 0 {
        out.constituent_type = Some(u16_be(&b[2..4]) as i64);
    } else if (desc.pre & PRE_AERO) != 0 {
        let at = u16_be(&b[2..4]) as i64;
        out.aerosol_type = Some(at);
        out.constituent_type = Some(at);
    } else if (desc.pre & PRE_CHEM_DIST) != 0 {
        out.constituent_type = Some(u16_be(&b[2..4]) as i64);
    }

    let mut pos = 2 + prefix;
    let ft_bytes = ft_len_for_pdt(pdt, sec4_len, nv);
    if pos + ft_bytes > b.len() {
        return out;
    }
    pos += ft_bytes;
    if (desc.pre & PRE_RANDOM) != 0 {
        pos += 18;
    }
    if pos + 12 > b.len() {
        return out;
    }
    let t1 = b[pos] as i64;
    out.type_of_first_fixed_surface = if t1 == 255 { None } else { Some(t1) };
    out.scale_factor_of_first_fixed_surface = signed1_opt(b[pos + 1]);
    out.scaled_value_of_first_fixed_surface = u32_opt(&b[pos + 2..pos + 6]);
    out.type_of_second_fixed_surface = Some(b[pos + 6] as i64);
    out.scale_factor_of_second_fixed_surface = signed1_opt(b[pos + 7]);
    out.scaled_value_of_second_fixed_surface = u32_opt(&b[pos + 8..pos + 12]);
    pos += 12;

    if (desc.tail & TAIL_STAT_BEFORE_ENS) != 0 {
        if pos + 12 > b.len() {
            return out;
        }
        let nr = b[pos + 7] as usize;
        pos += 12 + nr * 12;
    }

    match desc.ens() {
        EnsKind::Eps3 if pos + 3 <= b.len() => {
            out.number = Some(b[pos + 1] as i64);
            out.total_number = Some(b[pos + 2] as i64);
        }
        EnsKind::Leps9 if pos + 9 <= b.len() => {
            out.number = Some(u32_be(&b[pos + 1..pos + 5]) as i64);
            out.total_number = Some(u32_be(&b[pos + 5..pos + 9]) as i64);
        }
        EnsKind::Tile56 if pos + 2 <= b.len() => {
            out.number = Some(b[pos] as i64);
            out.total_number = Some(b[pos + 1] as i64);
        }
        EnsKind::Derived2 if pos + 2 <= b.len() => {
            out.total_number = Some(b[pos + 1] as i64);
        }
        EnsKind::LDerived5 if pos + 5 <= b.len() => {
            out.total_number = Some(u32_be(&b[pos + 1..pos + 5]) as i64);
        }
        EnsKind::ProbLarge18 if pos + 5 <= b.len() => {
            out.total_number = Some(u32_be(&b[pos + 1..pos + 5]) as i64);
        }
        EnsKind::ClusterRect | EnsKind::ClusterCirc if pos + 6 <= b.len() => {
            out.number = Some(b[pos + 2] as i64);
            out.total_number = Some(b[pos + 5] as i64);
        }
        _ => {}
    }

    out
}

#[inline]
fn push_opt_or_missing(
    extra_ints: &mut Vec<(String, i64)>,
    extra_missing: &mut Vec<String>,
    name: &str,
    val: Option<i64>,
) {
    match val {
        Some(v) => extra_ints.push((name.to_string(), v)),
        None => extra_missing.push(name.to_string()),
    }
}

fn parse_optical_block(slice: &[u8], f: &mut Grib2Fields) -> (u8, Option<f64>, Option<f64>) {
    let tow = slice[0];
    let sf1_wl = signed1_opt(slice[1]);
    let sv1_wl = signed4_opt(&slice[2..6]);
    let sf2_wl = signed1_opt(slice[6]);
    let sv2_wl = signed4_opt(&slice[7..11]);
    f.extra_ints
        .push(("typeOfWavelengthInterval".into(), tow as i64));
    push_opt_or_missing(
        &mut f.extra_ints,
        &mut f.extra_missing,
        "scaleFactorOfFirstWavelength",
        sf1_wl,
    );
    push_opt_or_missing(
        &mut f.extra_ints,
        &mut f.extra_missing,
        "scaledValueOfFirstWavelength",
        sv1_wl,
    );
    push_opt_or_missing(
        &mut f.extra_ints,
        &mut f.extra_missing,
        "scaleFactorOfSecondWavelength",
        sf2_wl,
    );
    push_opt_or_missing(
        &mut f.extra_ints,
        &mut f.extra_missing,
        "scaledValueOfSecondWavelength",
        sv2_wl,
    );
    (
        tow,
        decode_scaled_u32_opt(sf1_wl, sv1_wl),
        decode_scaled_u32_opt(sf2_wl, sv2_wl),
    )
}

#[derive(Clone, Copy)]
struct LocalTimeStatFields {
    type_of_statistical_processing: u8,
    indicator_of_unit_for_time_range: u8,
    length_of_time_range: u32,
    number_of_statistically_processed_fields_for_local_time: u8,
}

fn parse_localtime_statistical_block(
    b: &[u8],
    pos: usize,
    f: &mut Grib2Fields,
) -> Option<(usize, LocalTimeStatFields)> {
    if pos + 7 > b.len() {
        return None;
    }
    let tsp = b[pos];
    let unit = b[pos + 1];
    let len_tr = u32_be(&b[pos + 2..pos + 6]);
    let n_stat = b[pos + 6];
    f.time_ranges.push(Grib2TimeRangeSpec {
        type_of_statistical_processing: tsp as i64,
        type_of_time_increment: 255,
        indicator_of_unit_for_time_range: unit as i64,
        length_of_time_range: len_tr as i64,
        indicator_of_unit_for_time_increment: 255,
        time_increment: 0,
    });
    f.extra_ints.push((
        "numberOfStatisticallyProcessedFieldsForLocalTime".into(),
        n_stat as i64,
    ));
    Some((
        pos + 7,
        LocalTimeStatFields {
            type_of_statistical_processing: tsp,
            indicator_of_unit_for_time_range: unit,
            length_of_time_range: len_tr,
            number_of_statistically_processed_fields_for_local_time: n_stat,
        },
    ))
}

fn parse_local_time_block(
    b: &[u8],
    mut pos: usize,
    pdt: i64,
    pdt_u16: u16,
    postproc_pending: Option<(u16, u16, u8)>,
    f: &mut Grib2Fields,
) -> Option<SpecializedPdtInfo> {
    let stat = if matches!(pdt, 95..=98) {
        // Require the 7-byte localtime_statistical block plus the 2-byte localtime header
        // before mutating `f.time_ranges` or `f.extra_ints`.
        if pos + 9 > b.len() {
            return None;
        }
        let (next_pos, st) = parse_localtime_statistical_block(b, pos, f)?;
        pos = next_pos;
        Some(st)
    } else {
        if pos + 2 > b.len() {
            return None;
        }
        None
    };
    let method = b[pos];
    let n_fc = b[pos + 1];
    pos += 2;
    f.extra_ints.push(("localTimeMethod".into(), method as i64));
    f.extra_ints
        .push(("numberOfForecastsUsedInLocalTime".into(), n_fc as i64));
    let mut entries = Vec::with_capacity(n_fc as usize);
    for _ in 0..(n_fc as usize) {
        if pos + 18 > b.len() {
            break;
        }
        entries.push(LocalTimeForecastEntry {
            year: u16_be(&b[pos..pos + 2]),
            month: b[pos + 2],
            day: b[pos + 3],
            hour: b[pos + 4],
            minute: b[pos + 5],
            second: b[pos + 6],
            indicator_of_unit_for_forecast_time: b[pos + 7],
            forecast_time: u32_be(&b[pos + 8..pos + 12]),
            number_of_time_increments: b[pos + 12],
            indicator_of_unit_for_time_increment: b[pos + 13],
            time_increment: u32_be(&b[pos + 14..pos + 18]),
        });
        pos += 18;
    }
    Some(SpecializedPdtInfo::LocalTime(LocalTimePdtInfo {
        pdt: pdt_u16,
        local_time_method: method,
        number_of_forecasts_used_in_local_time: n_fc,
        forecasts: entries,
        input_process_identifier: postproc_pending.map(|p| p.0),
        input_originating_centre: postproc_pending.map(|p| p.1),
        type_of_post_processing: postproc_pending.map(|p| p.2),
        type_of_statistical_processing: stat.map(|s| s.type_of_statistical_processing),
        indicator_of_unit_for_time_range: stat.map(|s| s.indicator_of_unit_for_time_range),
        length_of_time_range: stat.map(|s| s.length_of_time_range),
        number_of_statistically_processed_fields_for_local_time: stat
            .map(|s| s.number_of_statistically_processed_fields_for_local_time),
    }))
}

fn parse_stat_block(b: &[u8], mut pos: usize, f: &mut Grib2Fields) -> usize {
    if pos + 12 > b.len() {
        return pos;
    }
    let ey = u16_be(&b[pos..pos + 2]) as i64;
    let em = b[pos + 2] as i64;
    let ed = b[pos + 3] as i64;
    let eh = b[pos + 4] as i64;
    let emin = b[pos + 5] as i64;
    let esec = b[pos + 6] as i64;
    f.end_of_overall_time_interval = Some((ey, em, ed, eh, emin, esec));
    let nr = b[pos + 7] as usize;
    pos += 12;
    for _ in 0..nr {
        if pos + 12 > b.len() {
            break;
        }
        f.time_ranges.push(Grib2TimeRangeSpec {
            type_of_statistical_processing: b[pos] as i64,
            type_of_time_increment: b[pos + 1] as i64,
            indicator_of_unit_for_time_range: b[pos + 2] as i64,
            length_of_time_range: u32_be(&b[pos + 3..pos + 7]) as i64,
            indicator_of_unit_for_time_increment: b[pos + 7] as i64,
            time_increment: u32_be(&b[pos + 8..pos + 12]) as i64,
        });
        pos += 12;
    }
    pos
}

fn parse_postproc_prefix(slice: &[u8], f: &mut Grib2Fields) -> (u16, u16, u8) {
    let iproc = u16_be(&slice[0..2]);
    let icentre = u16_be(&slice[2..4]);
    let topp = slice[4];
    f.extra_ints
        .push(("inputProcessIdentifier".into(), iproc as i64));
    f.extra_ints
        .push(("inputOriginatingCentre".into(), icentre as i64));
    f.extra_ints
        .push(("typeOfPostProcessing".into(), topp as i64));
    (iproc, icentre, topp)
}

fn parse_reforecast_block(slice: &[u8], pdt_u16: u16, f: &mut Grib2Fields) -> ReforecastPdtInfo {
    let ym = u16_be(&slice[0..2]);
    let mm = slice[2];
    let dm = slice[3];
    let hm = slice[4];
    let minm = slice[5];
    let sm = slice[6];
    let mdate = (ym as i64) * 10_000 + (mm as i64) * 100 + (dm as i64);
    let mtime = (hm as i64) * 100 + (minm as i64);
    f.extra_ints.push(("YearOfModelVersion".into(), ym as i64));
    f.extra_ints.push(("MonthOfModelVersion".into(), mm as i64));
    f.extra_ints.push(("DayOfModelVersion".into(), dm as i64));
    f.extra_ints.push(("modelVersionDate".into(), mdate));
    ReforecastPdtInfo {
        pdt: pdt_u16,
        year_of_model_version: ym,
        month_of_model_version: mm,
        day_of_model_version: dm,
        hour_of_model_version: hm,
        minute_of_model_version: minm,
        second_of_model_version: sm,
        model_version_date: mdate,
        model_version_time: mtime,
    }
}

#[inline]
fn u8_opt(b: u8) -> Option<u8> {
    (b != 0xff).then_some(b)
}

#[inline]
pub(crate) fn scale_u32_axis(sf: i8, scaled: &[u32]) -> Vec<f64> {
    let factor = codes_pow10(-(sf as i64));
    scaled.iter().map(|&sv| (sv as f64) * factor).collect()
}

fn parse_scaled_u32_axis(bytes: &[u8], count: usize) -> Option<(i8, Vec<u32>, Vec<f64>, usize)> {
    let need = 1usize.checked_add(count.checked_mul(4)?)?;
    if bytes.len() < need {
        return None;
    }
    let sf = signed1(bytes[0]);
    let mut scaled = Vec::with_capacity(count);
    let mut off = 1usize;
    for _ in 0..count {
        scaled.push(u32_be(&bytes[off..off + 4]));
        off += 4;
    }
    let phys = scale_u32_axis(sf, &scaled);
    Some((sf, scaled, phys, off))
}

fn parse_scaled_i32_pairs(bytes: &[u8], count: usize) -> Option<(Vec<(i8, i32)>, usize)> {
    let need = count.checked_mul(5)?;
    if bytes.len() < need {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    let mut off = 0usize;
    for _ in 0..count {
        out.push((
            signed1(bytes[off]),
            signed4(&bytes[off + 1..off + 5]) as i32,
        ));
        off += 5;
    }
    Some((out, off))
}

fn parse_cluster_pdt(
    pdt: i64,
    b: &[u8],
    pos: &mut usize,
    f: &mut Grib2Fields,
) -> Option<(i64, i64, ClusterPdtInfo)> {
    let is_rect = matches!(pdt, 3 | 13);
    let hdr_len = if is_rect { 34usize } else { 30usize };
    if *pos + hdr_len > b.len() {
        return None;
    }
    let p = *pos;
    let df = b[p];
    let n_ens = b[p + 1];
    let cid = b[p + 2];
    let nh = b[p + 3];
    let nl = b[p + 4];
    let tot_c = b[p + 5];
    let method = b[p + 6];
    let (domain, tail_off) = if is_rect {
        (
            ClusterDomain::Rectangular {
                northern_latitude: u32_be(&b[p + 7..p + 11]),
                southern_latitude: u32_be(&b[p + 11..p + 15]),
                eastern_longitude: u32_be(&b[p + 15..p + 19]),
                western_longitude: u32_be(&b[p + 19..p + 23]),
            },
            p + 23,
        )
    } else {
        (
            ClusterDomain::Circular {
                central_latitude: u32_be(&b[p + 7..p + 11]),
                central_longitude: u32_be(&b[p + 11..p + 15]),
                radius: u32_be(&b[p + 15..p + 19]),
            },
            p + 19,
        )
    };
    let tail = &b[tail_off..tail_off + 11];
    let nc = tail[0];
    // `template.4.rectangular_cluster.def` marks dispersion fields `can_be_missing`,
    // whereas `template.4.circular_cluster.def` leaves them non-missing `unsigned`.
    let (sf_sd, sv_sd, sf_dist, sv_dist) = if is_rect {
        (
            u8_opt(tail[1]),
            u32_opt(&tail[2..6]).map(|v| v as u32),
            u8_opt(tail[6]),
            u32_opt(&tail[7..11]).map(|v| v as u32),
        )
    } else {
        (
            Some(tail[1]),
            Some(u32_be(&tail[2..6])),
            Some(tail[6]),
            Some(u32_be(&tail[7..11])),
        )
    };
    *pos += hdr_len;
    f.derived_forecast = Some(df as i64);
    f.extra_ints
        .push(("numberOfForecastsInEnsemble".into(), n_ens as i64));
    if matches!(pdt, 13 | 14) {
        *pos = parse_stat_block(b, *pos, f);
    }
    let members = b.get(*pos..*pos + (nc as usize)).unwrap_or(&[]).to_vec();
    Some((
        cid as i64,
        tot_c as i64,
        ClusterPdtInfo {
            pdt: pdt as u16,
            derived_forecast: df,
            number_of_forecasts_in_ensemble: n_ens,
            cluster_identifier: cid,
            cluster_high_resolution: nh,
            cluster_low_resolution: nl,
            total_number_of_clusters: tot_c,
            clustering_method: method,
            domain,
            number_of_forecasts_in_cluster: nc,
            scale_factor_of_standard_deviation: sf_sd,
            scaled_value_of_standard_deviation: sv_sd,
            scale_factor_of_distance_from_ensemble_mean: sf_dist,
            scaled_value_of_distance_from_ensemble_mean: sv_dist,
            ensemble_forecast_numbers: members,
        },
    ))
}

fn parse_reference_period_block(
    b: &[u8],
    mut pos: usize,
    pdt_u16: u16,
    f: &mut Grib2Fields,
) -> Option<(usize, SpecializedPdtInfo)> {
    if pos + 3 > b.len() {
        return None;
    }
    let type_of_ref_dataset = b[pos];
    let type_of_rel = b[pos + 1];
    let nadd = b[pos + 2];
    pos += 3;
    let (additional_parameters, add_used) = parse_scaled_i32_pairs(&b[pos..], nadd as usize)?;
    pos += add_used;
    if pos + 12 > b.len() {
        return None;
    }
    let raw_y = u16_be(&b[pos..pos + 2]);
    let year_of_start = (raw_y != 0xffff).then_some(raw_y);
    let month_of_start = u8_opt(b[pos + 2]);
    let day_of_start = u8_opt(b[pos + 3]);
    let hour_of_start = u8_opt(b[pos + 4]);
    let minute_of_start = u8_opt(b[pos + 5]);
    let second_of_start = u8_opt(b[pos + 6]);
    let start_date = match (year_of_start, month_of_start, day_of_start) {
        (Some(y), Some(m), Some(d)) => Some((y as i64) * 10_000 + (m as i64) * 100 + (d as i64)),
        _ => None,
    };
    let sample_size = u32_be(&b[pos + 7..pos + 11]);
    let nref = b[pos + 11];
    pos += 12;
    let mut time_ranges = Vec::with_capacity(nref as usize);
    for _ in 0..(nref as usize) {
        if pos + 6 > b.len() {
            break;
        }
        time_ranges.push(ReferencePeriodTimeRangeSpec {
            type_of_statistical_processing: b[pos],
            indicator_of_unit_for_time_range: b[pos + 1],
            length_of_time_range: u32_be(&b[pos + 2..pos + 6]),
        });
        pos += 6;
    }
    f.extra_ints
        .push(("typeOfReferenceDataset".into(), type_of_ref_dataset as i64));
    f.extra_ints.push((
        "typeOfRelationToReferenceDataset".into(),
        type_of_rel as i64,
    ));
    f.extra_ints.push((
        "numberOfAdditionalParametersForReferencePeriod".into(),
        nadd as i64,
    ));
    Some((
        pos,
        SpecializedPdtInfo::ReferencePeriod(ReferencePeriodPdtInfo {
            pdt: pdt_u16,
            type_of_reference_dataset: type_of_ref_dataset,
            type_of_relation_to_reference_dataset: type_of_rel,
            number_of_additional_parameters: nadd,
            additional_parameters,
            year_of_start,
            month_of_start,
            day_of_start,
            hour_of_start,
            minute_of_start,
            second_of_start,
            start_date,
            sample_size_of_reference_period: sample_size,
            number_of_reference_period_time_ranges: nref,
            time_ranges,
        }),
    ))
}

fn parse_spectra_tail(pdt: i64, tail: &[u8], info: &mut WaveSpectraPdtInfo) {
    if matches!(pdt, 99 | 100) {
        let Some((sf_dir, scaled_directions, directions, dir_used)) =
            parse_scaled_u32_axis(tail, info.number_of_directions as usize)
        else {
            return;
        };
        let Some((sf_freq, scaled_frequencies, frequencies, _)) =
            parse_scaled_u32_axis(&tail[dir_used..], info.number_of_frequencies as usize)
        else {
            return;
        };
        info.scale_factor_of_directions = Some(sf_dir);
        info.scaled_directions = scaled_directions;
        info.directions = directions;
        info.scale_factor_of_frequencies = Some(sf_freq);
        info.scaled_frequencies = scaled_frequencies;
        info.frequencies = frequencies;
    } else if matches!(pdt, 101 | 102) {
        if tail.len() < 2 {
            return;
        }
        let type_dir = tail[0];
        let ndsp = tail[1] as usize;
        let Some((dir_params, dir_used)) = parse_scaled_i32_pairs(&tail[2..], ndsp) else {
            return;
        };
        let p = 2 + dir_used;
        if p + 2 > tail.len() {
            return;
        }
        let type_freq = tail[p];
        let nfsp = tail[p + 1] as usize;
        let Some((freq_params, _)) = parse_scaled_i32_pairs(&tail[p + 2..], nfsp) else {
            return;
        };
        info.type_of_direction_sequence = Some(type_dir);
        info.direction_sequence_params = dir_params;
        info.type_of_frequency_sequence = Some(type_freq);
        info.frequency_sequence_params = freq_params;
    }
}

fn combination_of_attributes_of_tile(attrs: &[u8]) -> String {
    match attrs {
        [0] => "undef".to_string(),
        [1] => "unmod".to_string(),
        [7] => "agg".to_string(),
        [] => "unknown".to_string(),
        _ => {
            const NAMES: [&str; 5] = ["snow", "flood", "ice", "itcw", "itcs"];
            let mut prev = 0u8;
            let mut parts = Vec::with_capacity(attrs.len());
            for &a in attrs {
                if !(2..=6).contains(&a) || a <= prev {
                    return "unknown".to_string();
                }
                prev = a;
                parts.push(NAMES[(a - 2) as usize]);
            }
            parts.join("_")
        }
    }
}

/// Output of full Section 4 PDT parsing used by `header.rs`.
pub(crate) struct ParsedPdtData {
    pub number: Option<i64>,
    pub total_number: Option<i64>,
    pub direction_number: Option<i64>,
    pub frequency_number: Option<i64>,
    pub number_of_directions: Option<i64>,
    pub number_of_frequencies: Option<i64>,
    pub specialized: Option<SpecializedPdtInfo>,
}

/// Unified GRIB2 Section 4 parser populating `Grib2Fields` and [`SpecializedPdtInfo`].
/// `b` is `&sec4[9..]`.
pub(crate) fn parse_grib2_pdt_full(
    pdt: i64,
    b: &[u8],
    sec4_len: usize,
    nv: usize,
    f: &mut Grib2Fields,
) -> ParsedPdtData {
    let mut out = ParsedPdtData {
        number: None,
        total_number: None,
        direction_number: None,
        frequency_number: None,
        number_of_directions: None,
        number_of_frequencies: None,
        specialized: None,
    };
    let body_end = b.len().saturating_sub(nv.saturating_mul(4));
    let b = &b[..body_end];
    if b.len() < 2 {
        return out;
    }
    f.parameter_category = b[0] as i64;
    f.parameter_number = b[1] as i64;
    if !is_known_pdt_layout(pdt) {
        record_unsupported_pdt(pdt);
        return out;
    }

    if let Some((_, bands_start, stride, _, has_eps, is_leps, has_stat)) = sat_layout_params(pdt) {
        if let Some(sat) = parse_grib2_satellite_pdt(pdt, b) {
            f.type_of_generating_process = i64::from(sat.type_of_generating_process);
            f.background_process = i64::from(sat.background_process);
            f.generating_process_identifier = i64::from(sat.generating_process_identifier);
            f.indicator_of_unit_of_time_range = i64::from(sat.indicator_of_unit_of_time_range);
            f.forecast_time = i64::from(sat.forecast_time);
            if let Some(qv) = sat.quality_value_associated_with_parameter {
                f.extra_ints
                    .push(("qualityValueAssociatedWithParameter".into(), i64::from(qv)));
            }
            f.extra_ints.push(("NB".into(), i64::from(sat.nb)));
            if let Some(band0) = sat.bands.first() {
                f.extra_ints
                    .push(("satelliteSeries".into(), i64::from(band0.satellite_series)));
                f.extra_ints
                    .push(("satelliteNumber".into(), i64::from(band0.satellite_number)));
                f.extra_ints
                    .push(("instrumentType".into(), i64::from(band0.instrument_type)));
                push_opt_or_missing(
                    &mut f.extra_ints,
                    &mut f.extra_missing,
                    "scaleFactorOfCentralWaveNumber",
                    band0.scale_factor_of_central_wave_number.map(i64::from),
                );
                push_opt_or_missing(
                    &mut f.extra_ints,
                    &mut f.extra_missing,
                    "scaledValueOfCentralWaveNumber",
                    band0.scaled_value_of_central_wave_number.map(i64::from),
                );
            }
            let bands_end = bands_start + (sat.nb as usize) * stride;
            let eps_len = if !has_eps {
                0
            } else if is_leps {
                9
            } else {
                3
            };
            if has_eps {
                if is_leps && bands_end + 9 <= b.len() {
                    out.number = Some(u32_be(&b[bands_end + 1..bands_end + 5]) as i64);
                    out.total_number = Some(u32_be(&b[bands_end + 5..bands_end + 9]) as i64);
                } else {
                    out.number = sat.perturbation_number.map(i64::from);
                    out.total_number = sat.number_of_forecasts_in_ensemble.map(i64::from);
                }
            }
            if has_stat && bands_end + eps_len + 12 <= b.len() {
                parse_stat_block(b, bands_end + eps_len, f);
            }
        }
        return out;
    }

    if matches!(pdt, 20 | 254) {
        return out;
    }

    if matches!(pdt, 1000..=1002) {
        if b.len() >= 13 {
            f.type_of_generating_process = b[2] as i64;
            f.background_process = b[3] as i64;
            f.generating_process_identifier = b[4] as i64;
            f.indicator_of_unit_of_time_range = b[8] as i64;
            f.forecast_time = signed4(&b[9..13]);
            if pdt == 1001 {
                parse_stat_block(b, 13, f);
            }
        }
        return out;
    }

    let mut pos = 2usize;
    let pdt_u16 = pdt as u16;
    let mut postproc_pending: Option<(u16, u16, u8)> = None;

    if matches!(pdt, 99..=102 | 141 | 142) {
        if pos + 8 > b.len() {
            return out;
        }
        let dn = u16_be(&b[pos..pos + 2]);
        let nd = u16_be(&b[pos + 2..pos + 4]);
        let fn_ = u16_be(&b[pos + 4..pos + 6]);
        let nf = u16_be(&b[pos + 6..pos + 8]);
        out.direction_number = Some(dn as i64);
        out.number_of_directions = Some(nd as i64);
        out.frequency_number = Some(fn_ as i64);
        out.number_of_frequencies = Some(nf as i64);
        pos += 8;
        if pos + 11 > b.len() {
            return out;
        }
        f.type_of_generating_process = b[pos] as i64;
        f.background_process = b[pos + 1] as i64;
        f.generating_process_identifier = b[pos + 2] as i64;
        f.indicator_of_unit_of_time_range = b[pos + 6] as i64;
        f.forecast_time = signed4(&b[pos + 7..pos + 11]);
        pos += 11;
        let mut eps_truncated = false;
        if matches!(pdt, 100 | 102) {
            if pos + 3 <= b.len() {
                out.number = Some(b[pos + 1] as i64);
                out.total_number = Some(b[pos + 2] as i64);
                pos += 3;
            } else {
                eps_truncated = true;
            }
        } else if pdt == 142 {
            if pos + 9 <= b.len() {
                out.number = Some(u32_be(&b[pos + 1..pos + 5]) as i64);
                out.total_number = Some(u32_be(&b[pos + 5..pos + 9]) as i64);
                pos += 9;
            } else {
                eps_truncated = true;
            }
        }
        if matches!(pdt, 99..=102) {
            let mut info = WaveSpectraPdtInfo {
                pdt: pdt_u16,
                direction_number: dn,
                number_of_directions: nd,
                frequency_number: fn_,
                number_of_frequencies: nf,
                scale_factor_of_directions: None,
                scaled_directions: Vec::new(),
                directions: Vec::new(),
                scale_factor_of_frequencies: None,
                scaled_frequencies: Vec::new(),
                frequencies: Vec::new(),
                type_of_direction_sequence: None,
                direction_sequence_params: Vec::new(),
                type_of_frequency_sequence: None,
                frequency_sequence_params: Vec::new(),
            };
            if !eps_truncated {
                parse_spectra_tail(pdt, &b[pos..], &mut info);
            }
            out.specialized = Some(SpecializedPdtInfo::WaveSpectra(info));
        } else if !eps_truncated && pos + 7 <= b.len() {
            let rf = parse_reforecast_block(&b[pos..pos + 7], pdt_u16, f);
            out.specialized = Some(SpecializedPdtInfo::Reforecast(rf));
        }
        return out;
    }

    let Some(desc) = pdt_desc(pdt) else {
        return out;
    };

    if (desc.pre & PRE_CHEM) != 0 {
        if pos + 2 > b.len() {
            return out;
        }
        let ct = u16_be(&b[pos..pos + 2]);
        f.constituent_type = Some(ct as i64);
        pos += 2;
        if (desc.pre & PRE_SOURCE) != 0 {
            if pos >= b.len() {
                return out;
            }
            let ss = b[pos];
            f.extra_ints
                .push(("sourceSinkChemicalPhysicalProcess".into(), ss as i64));
            pos += 1;
            if (desc.pre & PRE_RADIONUCLIDES) != 0 {
                if pos + 22 > b.len() {
                    return out;
                }
                pos += 22;
            } else if (desc.pre & PRE_POSTPROC) == 0 && desc.ens() == EnsKind::None
                || matches!(pdt, 76..=79)
            {
                out.specialized = Some(SpecializedPdtInfo::ChemicalSourceSink(
                    ChemicalSourceSinkPdtInfo {
                        pdt: pdt_u16,
                        constituent_type: ct,
                        source_sink_chemical_physical_process: ss,
                    },
                ));
            }
        }
    } else if (desc.pre & PRE_AERO) != 0 {
        let has_source = (desc.pre & PRE_SOURCE) != 0;
        let has_optical = (desc.pre & PRE_OPTICAL) != 0;
        let need = 2 + usize::from(has_source) + 11 + if has_optical { 11 } else { 0 };
        if pos + need > b.len() {
            return out;
        }
        let aerosol_type = u16_be(&b[pos..pos + 2]);
        f.aerosol_type = Some(aerosol_type as i64);
        f.constituent_type = Some(aerosol_type as i64);
        pos += 2;
        let source_sink = if has_source {
            let ss = b[pos];
            f.extra_ints
                .push(("sourceSinkChemicalPhysicalProcess".into(), ss as i64));
            pos += 1;
            Some(ss)
        } else {
            None
        };
        let type_of_size = b[pos];
        let sf1_size = signed1_opt(b[pos + 1]);
        let sv1_size = signed4_opt(&b[pos + 2..pos + 6]);
        let sf2_size = signed1_opt(b[pos + 6]);
        let sv2_size = signed4_opt(&b[pos + 7..pos + 11]);
        f.extra_ints
            .push(("typeOfSizeInterval".into(), type_of_size as i64));
        push_opt_or_missing(
            &mut f.extra_ints,
            &mut f.extra_missing,
            "scaleFactorOfFirstSize",
            sf1_size,
        );
        push_opt_or_missing(
            &mut f.extra_ints,
            &mut f.extra_missing,
            "scaledValueOfFirstSize",
            sv1_size,
        );
        push_opt_or_missing(
            &mut f.extra_ints,
            &mut f.extra_missing,
            "scaleFactorOfSecondSize",
            sf2_size,
        );
        push_opt_or_missing(
            &mut f.extra_ints,
            &mut f.extra_missing,
            "scaledValueOfSecondSize",
            sv2_size,
        );
        pos += 11;
        let (type_of_wl, first_wl, second_wl) = if has_optical {
            let (tow, w1, w2) = parse_optical_block(&b[pos..pos + 11], f);
            pos += 11;
            (Some(tow), w1, w2)
        } else {
            (None, None, None)
        };
        if (desc.pre & PRE_POSTPROC) == 0 {
            out.specialized = Some(SpecializedPdtInfo::AerosolOptical(AerosolOpticalPdtInfo {
                pdt: pdt_u16,
                aerosol_type,
                source_sink_chemical_physical_process: source_sink,
                type_of_size_interval: type_of_size,
                first_size: decode_scaled_u32_opt(sf1_size, sv1_size),
                second_size: decode_scaled_u32_opt(sf2_size, sv2_size),
                type_of_wavelength_interval: type_of_wl,
                first_wavelength: first_wl,
                second_wavelength: second_wl,
            }));
        }
    } else if (desc.pre & PRE_OPTICAL) != 0 {
        if pos + 11 > b.len() {
            return out;
        }
        let _ = parse_optical_block(&b[pos..pos + 11], f);
        pos += 11;
    } else if (desc.pre & PRE_WPR) != 0 {
        if pos + 11 > b.len() {
            return out;
        }
        let towp = b[pos];
        let sf_low = signed1_opt(b[pos + 1]);
        let sv_low = u32_opt(&b[pos + 2..pos + 6]);
        let sf_high = signed1_opt(b[pos + 6]);
        let sv_high = u32_opt(&b[pos + 7..pos + 11]);
        f.extra_ints
            .push(("typeOfWavePeriodInterval".into(), towp as i64));
        push_opt_or_missing(
            &mut f.extra_ints,
            &mut f.extra_missing,
            "scaleFactorOfLowerWavePeriodLimit",
            sf_low,
        );
        push_opt_or_missing(
            &mut f.extra_ints,
            &mut f.extra_missing,
            "scaledValueOfLowerWavePeriodLimit",
            sv_low,
        );
        push_opt_or_missing(
            &mut f.extra_ints,
            &mut f.extra_missing,
            "scaleFactorOfUpperWavePeriodLimit",
            sf_high,
        );
        push_opt_or_missing(
            &mut f.extra_ints,
            &mut f.extra_missing,
            "scaledValueOfUpperWavePeriodLimit",
            sv_high,
        );
        pos += 11;
        out.specialized = Some(SpecializedPdtInfo::WavePeriodRange(
            WavePeriodRangePdtInfo {
                pdt: pdt_u16,
                type_of_wave_period_interval: towp,
                lower_wave_period_limit: decode_scaled_u32_opt(sf_low, sv_low),
                upper_wave_period_limit: decode_scaled_u32_opt(sf_high, sv_high),
            },
        ));
    } else if (desc.pre & PRE_CHEM_DIST) != 0 {
        if pos + 9 > b.len() {
            return out;
        }
        let ct = u16_be(&b[pos..pos + 2]);
        let num_modes = u16_be(&b[pos + 2..pos + 4]);
        let mode_num = u16_be(&b[pos + 4..pos + 6]);
        let dist_fn = u16_be(&b[pos + 6..pos + 8]);
        let np = b[pos + 8];
        f.constituent_type = Some(ct as i64);
        f.extra_ints
            .push(("numberOfModeOfDistribution".into(), num_modes as i64));
        f.extra_ints.push(("modeNumber".into(), mode_num as i64));
        f.extra_ints
            .push(("typeOfDistributionFunction".into(), dist_fn as i64));
        pos += 9;
        let mut dist_params = Vec::with_capacity(np as usize);
        for _ in 0..(np as usize) {
            if pos + 5 > b.len() {
                return out;
            }
            let sf = signed1_opt(b[pos]);
            let sv = u32_opt(&b[pos + 1..pos + 5]);
            dist_params.push(decode_scaled_u32_opt(sf, sv));
            pos += 5;
        }
        out.specialized = Some(SpecializedPdtInfo::ChemicalDistribution(
            ChemicalDistributionPdtInfo {
                pdt: pdt_u16,
                constituent_type: ct,
                number_of_mode_of_distribution: num_modes,
                mode_number: mode_num,
                type_of_distribution_function: dist_fn,
                number_of_distribution_function_parameters: np,
                distribution_parameters: dist_params,
            },
        ));
    } else if (desc.pre & PRE_PARTITION) != 0 {
        if pos + 2 > b.len() {
            return out;
        }
        let part_table = b[pos];
        let np = b[pos + 1];
        let need = 4 + (np as usize) * 2;
        if pos + need > b.len() {
            return out;
        }
        let mut items = Vec::with_capacity(np as usize);
        for i in 0..(np as usize) {
            items.push(u16_be(&b[pos + 2 + i * 2..pos + 4 + i * 2]));
        }
        let part_num = u16_be(&b[pos + 2 + (np as usize) * 2..pos + 4 + (np as usize) * 2]);
        f.extra_ints
            .push(("partitionTable".into(), part_table as i64));
        f.extra_ints.push(("numberOfPartitions".into(), np as i64));
        f.extra_ints
            .push(("partitionNumber".into(), part_num as i64));
        pos += need;
        out.specialized = Some(SpecializedPdtInfo::Partitioned(PartitionedPdtInfo {
            pdt: pdt_u16,
            partition_table: part_table,
            number_of_partitions: np,
            partition_items: items,
            partition_number: part_num,
        }));
    } else if (desc.pre & PRE_TILE) != 0 {
        if pos + 6 > b.len() {
            return out;
        }
        let tile_class = b[pos];
        let total_pairs = b[pos + 1];
        let used_spatial = b[pos + 2];
        let tile_idx = b[pos + 3];
        let used_attrs = b[pos + 4];
        let attr_of_tile = b[pos + 5];
        f.extra_ints
            .push(("tileClassification".into(), tile_class as i64));
        f.extra_ints.push(("tileIndex".into(), tile_idx as i64));
        f.extra_ints
            .push(("attributeOfTile".into(), attr_of_tile as i64));
        pos += 6;
        out.specialized = Some(SpecializedPdtInfo::Tile(TilePdtInfo {
            pdt: pdt_u16,
            tile_classification: tile_class,
            total_number_of_tile_attribute_pairs: total_pairs,
            number_of_used_spatial_tiles: used_spatial,
            tile_index: tile_idx,
            number_of_used_tile_attributes: used_attrs,
            attribute_of_tile: attr_of_tile,
        }));
    } else if (desc.pre & PRE_GEN_TILE) != 0 {
        if pos + 6 > b.len() {
            return out;
        }
        let tile_class = b[pos];
        let type_of_tile = u16_be(&b[pos + 1..pos + 3]);
        let num_spatial_tiles = b[pos + 3];
        let num_attr_combos = b[pos + 4];
        let na = b[pos + 5] as usize;
        let need = 24 + na;
        if pos + need > b.len() {
            return out;
        }
        let attributes_of_tile = b[pos + 6..pos + 6 + na].to_vec();
        let total_combos = b[pos + 6 + na];
        let tile_idx = b[pos + 7 + na];
        let mut uuid_bytes = [0u8; 16];
        uuid_bytes.copy_from_slice(&b[pos + 8 + na..pos + 24 + na]);
        let uuid_of_data_group = crate::header::hex_lower_16(&uuid_bytes);
        let combination = combination_of_attributes_of_tile(&attributes_of_tile);
        f.extra_ints
            .push(("tileClassification".into(), tile_class as i64));
        f.extra_ints
            .push(("typeOfTile".into(), type_of_tile as i64));
        f.extra_ints.push(("tileIndex".into(), tile_idx as i64));
        if let Some(&first_attr) = attributes_of_tile.first() {
            f.extra_ints
                .push(("attributeOfTile".into(), first_attr as i64));
        }
        pos += need;
        out.specialized = Some(SpecializedPdtInfo::GeneralisedTile(
            GeneralisedTilePdtInfo {
                pdt: pdt_u16,
                tile_classification: tile_class,
                type_of_tile,
                number_of_used_spatial_tiles: num_spatial_tiles,
                number_of_used_tile_attribute_combinations_for_type_of_tile: num_attr_combos,
                number_of_used_tile_attributes: na as u8,
                attributes_of_tile,
                total_number_of_tile_attribute_combinations: total_combos,
                tile_index: tile_idx,
                combination_of_attributes_of_tile: combination,
                uuid_of_data_group,
            },
        ));
    }

    if (desc.pre & PRE_POSTPROC) != 0 {
        if pos + 5 > b.len() {
            return out;
        }
        let (iproc, icentre, topp) = parse_postproc_prefix(&b[pos..pos + 5], f);
        pos += 5;
        postproc_pending = Some((iproc, icentre, topp));
        if out.specialized.is_none()
            && desc.ens() != EnsKind::Quantile4
            && (desc.tail & TAIL_LOCALTIME) == 0
        {
            out.specialized = Some(SpecializedPdtInfo::PostProcessed(PostProcessedPdtInfo {
                pdt: pdt_u16,
                input_process_identifier: iproc,
                input_originating_centre: icentre,
                type_of_post_processing: topp,
                total_number_of_quantiles: None,
                quantile_value: None,
                constituent_type: f.constituent_type.and_then(|v| u16::try_from(v).ok()),
                reforecast: None,
            }));
        }
    }

    let ft_bytes = ft_len_for_pdt(pdt, sec4_len, nv);
    if pos + ft_bytes > b.len() {
        return out;
    }
    f.type_of_generating_process = b[pos] as i64;
    f.background_process = b[pos + 1] as i64;
    f.generating_process_identifier = b[pos + 2] as i64;
    if ft_bytes > 3 {
        f.indicator_of_unit_of_time_range = b[pos + 6] as i64;
        f.forecast_time = if ft_bytes == 9 {
            u16_be(&b[pos + 7..pos + 9]) as i64
        } else {
            signed4(&b[pos + 7..pos + 11])
        };
    } else {
        f.indicator_of_unit_of_time_range = 1;
        f.forecast_time = 0;
    }
    pos += ft_bytes;

    if (desc.pre & PRE_RANDOM) != 0 {
        if pos + 18 > b.len() {
            return out;
        }
        f.extra_ints
            .push(("randomFieldNumber".into(), u16_be(&b[pos..pos + 2]) as i64));
        f.extra_ints.push((
            "totalNumberOfRandomFields".into(),
            u16_be(&b[pos + 2..pos + 4]) as i64,
        ));
        pos += 18;
    }

    if pos + 12 > b.len() {
        return out;
    }
    let t1 = b[pos] as i64;
    f.type_of_first_fixed_surface = if t1 == 255 { None } else { Some(t1) };
    f.scale_factor_of_first_fixed_surface = signed1_opt(b[pos + 1]);
    f.scaled_value_of_first_fixed_surface = u32_opt(&b[pos + 2..pos + 6]);

    let t2 = b[pos + 6] as i64;
    f.type_of_second_fixed_surface = Some(t2);
    f.scale_factor_of_second_fixed_surface = signed1_opt(b[pos + 7]);
    f.scaled_value_of_second_fixed_surface = u32_opt(&b[pos + 8..pos + 12]);
    pos += 12;

    let has_stat = (desc.tail & TAIL_STAT) != 0;
    if has_stat && (desc.tail & TAIL_STAT_BEFORE_ENS) != 0 {
        pos = parse_stat_block(b, pos, f);
    }

    match desc.ens() {
        EnsKind::None => {}
        EnsKind::Eps3 => {
            if pos + 3 > b.len() {
                return out;
            }
            out.number = Some(b[pos + 1] as i64);
            out.total_number = Some(b[pos + 2] as i64);
            pos += 3;
        }
        EnsKind::Leps9 => {
            if pos + 9 > b.len() {
                return out;
            }
            out.number = Some(u32_be(&b[pos + 1..pos + 5]) as i64);
            out.total_number = Some(u32_be(&b[pos + 5..pos + 9]) as i64);
            pos += 9;
        }
        EnsKind::Tile56 => {
            if pos + 2 > b.len() {
                return out;
            }
            out.number = Some(b[pos] as i64);
            out.total_number = Some(b[pos + 1] as i64);
            pos += 2;
        }
        EnsKind::Derived2 => {
            if pos + 2 > b.len() {
                return out;
            }
            f.derived_forecast = Some(b[pos] as i64);
            out.total_number = Some(b[pos + 1] as i64);
            pos += 2;
        }
        EnsKind::LDerived5 => {
            if pos + 5 > b.len() {
                return out;
            }
            f.derived_forecast = Some(b[pos] as i64);
            out.total_number = Some(u32_be(&b[pos + 1..pos + 5]) as i64);
            pos += 5;
        }
        EnsKind::ClusterRect | EnsKind::ClusterCirc => {
            if let Some((cid, tot_c, cluster)) = parse_cluster_pdt(pdt, b, &mut pos, f) {
                out.number = Some(cid);
                out.total_number = Some(tot_c);
                out.specialized = Some(SpecializedPdtInfo::Cluster(cluster));
            }
            return out;
        }
        EnsKind::Prob13 => {
            if pos + 13 > b.len() {
                return out;
            }
            f.probability_type = Some(b[pos + 2] as i64);
            f.scale_factor_of_lower_limit = signed1_opt(b[pos + 3]);
            f.scaled_value_of_lower_limit = signed4_opt(&b[pos + 4..pos + 8]);
            f.scale_factor_of_upper_limit = signed1_opt(b[pos + 8]);
            f.scaled_value_of_upper_limit = signed4_opt(&b[pos + 9..pos + 13]);
            pos += 13;
        }
        EnsKind::ProbLarge18 => {
            if pos + 18 > b.len() {
                return out;
            }
            out.total_number = Some(u32_be(&b[pos + 1..pos + 5]) as i64);
            f.probability_type = Some(b[pos + 7] as i64);
            f.scale_factor_of_lower_limit = signed1_opt(b[pos + 8]);
            f.scaled_value_of_lower_limit = signed4_opt(&b[pos + 9..pos + 13]);
            f.scale_factor_of_upper_limit = signed1_opt(b[pos + 13]);
            f.scaled_value_of_upper_limit = signed4_opt(&b[pos + 14..pos + 18]);
            pos += 18;
        }
        EnsKind::Percentile1 => {
            if pos >= b.len() {
                return out;
            }
            f.percentile_value = Some(b[pos] as i64);
            pos += 1;
        }
        EnsKind::Categorical => {
            if pos < b.len() {
                let ncat = b[pos];
                pos += 1;
                f.extra_ints
                    .push(("numberOfCategories".into(), ncat as i64));
                let mut cats = Vec::with_capacity(ncat as usize);
                for _ in 0..(ncat as usize) {
                    if pos + 12 > b.len() {
                        break;
                    }
                    let cf = b[pos];
                    let ct = b[pos + 1];
                    let sf_lo = decode_u8_opt_missing(b[pos + 2]);
                    let sv_lo = u32_opt(&b[pos + 3..pos + 7]);
                    let sf_hi = decode_u8_opt_missing(b[pos + 7]);
                    let sv_hi = u32_opt(&b[pos + 8..pos + 12]);
                    cats.push(CategoryLimitSpec {
                        code_figure: cf,
                        category_type: ct,
                        scale_factor_of_lower_limit: sf_lo,
                        scaled_value_of_lower_limit: sv_lo,
                        lower_limit: decode_scaled_u32_opt(sf_lo, sv_lo),
                        scale_factor_of_upper_limit: sf_hi,
                        scaled_value_of_upper_limit: sv_hi,
                        upper_limit: decode_scaled_u32_opt(sf_hi, sv_hi),
                    });
                    pos += 12;
                }
                out.specialized = Some(SpecializedPdtInfo::Categorical(CategoricalPdtInfo {
                    pdt: pdt_u16,
                    number_of_categories: ncat,
                    categories: cats,
                }));
            }
        }
        EnsKind::Quantile4 => {
            if pos + 4 <= b.len() {
                let total_q = u16_be(&b[pos..pos + 2]);
                let q_val = u16_be(&b[pos + 2..pos + 4]);
                f.extra_ints
                    .push(("totalNumberOfQuantiles".into(), total_q as i64));
                f.extra_ints.push(("quantileValue".into(), q_val as i64));
                pos += 4;
                if let Some((iproc, icentre, topp)) = postproc_pending {
                    out.specialized =
                        Some(SpecializedPdtInfo::PostProcessed(PostProcessedPdtInfo {
                            pdt: pdt_u16,
                            input_process_identifier: iproc,
                            input_originating_centre: icentre,
                            type_of_post_processing: topp,
                            total_number_of_quantiles: Some(total_q),
                            quantile_value: Some(q_val),
                            constituent_type: None,
                            reforecast: None,
                        }));
                } else {
                    out.specialized = Some(SpecializedPdtInfo::Quantile(QuantilePdtInfo {
                        pdt: pdt_u16,
                        total_number_of_quantiles: total_q,
                        quantile_value: q_val,
                    }));
                }
            }
        }
    }

    if (desc.tail & TAIL_REFORECAST) != 0 && pos + 7 <= b.len() {
        let rf = parse_reforecast_block(&b[pos..pos + 7], pdt_u16, f);
        pos += 7;
        if let Some(SpecializedPdtInfo::PostProcessed(ref mut pp)) = out.specialized {
            pp.reforecast = Some(rf);
        } else if out.specialized.is_none() {
            out.specialized = Some(SpecializedPdtInfo::Reforecast(rf));
        }
    }

    if has_stat && (desc.tail & TAIL_STAT_BEFORE_ENS) == 0 {
        pos = parse_stat_block(b, pos, f);
    }

    if (desc.tail & TAIL_REFPERIOD) != 0 {
        if let Some((_next_pos, info)) = parse_reference_period_block(b, pos, pdt_u16, f) {
            out.specialized = Some(info);
        }
        return out;
    }

    if (desc.tail & TAIL_LOCALTIME) != 0 {
        out.specialized = parse_local_time_block(b, pos, pdt, pdt_u16, postproc_pending, f);
        return out;
    }

    let _ = pos;
    out
}

/// Parse specialized GRIB2 Section 4 template body (`&sec4[9..]`) into [`SpecializedPdtInfo`].
pub fn parse_specialized_pdt(pdt: i64, body: &[u8]) -> Option<SpecializedPdtInfo> {
    let mut fields = Grib2Fields::default();
    fields.product_definition_template_number = pdt;
    parse_grib2_pdt_full(pdt, body, 9 + body.len(), 0, &mut fields).specialized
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

        let depth_sea = encode_dual_surface_layer("depthBelowSeaLayer", 5.0, 25.0).unwrap();
        assert_eq!(depth_sea, (160, Some(0), Some(5), 160, Some(0), Some(25)));

        let theta = encode_dual_surface_layer("thetaLayer", 300.0, 315.0).unwrap();
        assert_eq!(theta, (107, Some(0), Some(300), 107, Some(0), Some(315)));

        let alt = encode_dual_surface_layer("heightAboveSeaLayer", 100.0, 500.0).unwrap();
        assert_eq!(alt, (102, Some(0), Some(100), 102, Some(0), Some(500)));

        let h_gnd = encode_dual_surface_layer("heightAboveGroundLayer", 2.0, 10.0).unwrap();
        assert_eq!(h_gnd, (103, Some(0), Some(2), 103, Some(0), Some(10)));

        let ocean = encode_dual_surface_layer("oceanModelLayer", 1.0, 2.0).unwrap();
        assert_eq!(ocean, (168, Some(0), Some(1), 168, Some(0), Some(2)));

        let gv = encode_dual_surface_layer("generalVerticalLayer", 10.0, 11.0).unwrap();
        assert_eq!(gv, (150, Some(0), Some(10), 150, Some(0), Some(11)));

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

    #[test]
    fn specialized_pdts_51_to_91_and_wave_cluster_eccodes_parity() {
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

        let py = r#"
import eccodes

cases = [
    (3, {'derivedForecast': 2, 'clusterIdentifier': 3, 'totalNumberOfClusters': 6, 'numberOfForecastsInTheCluster': 2, 'ensembleForecastNumbers': [1, 4]}),
    (4, {'derivedForecast': 1, 'clusterIdentifier': 2, 'totalNumberOfClusters': 5, 'numberOfForecastsInTheCluster': 3, 'ensembleForecastNumbers': [2, 3, 5]}),
    (13, {'derivedForecast': 0, 'clusterIdentifier': 1, 'totalNumberOfClusters': 4, 'typeOfStatisticalProcessing': 1}),
    (14, {'derivedForecast': 4, 'clusterIdentifier': 2, 'totalNumberOfClusters': 3, 'typeOfStatisticalProcessing': 0}),
    (51, {'numberOfCategories': 2, 'codeFigure': [1, 2], 'categoryType': [3, 4]}),
    (53, {'partitionTable': 1, 'numberOfPartitions': 2, 'partitionItems': [10, 20], 'partitionNumber': 2}),
    (54, {'partitionTable': 1, 'numberOfPartitions': 2, 'partitionItems': [11, 22], 'partitionNumber': 1, 'perturbationNumber': 4, 'numberOfForecastsInEnsemble': 50}),
    (55, {'tileClassification': 1, 'tileIndex': 3, 'attributeOfTile': 2}),
    (56, {'tileClassification': 1, 'tileIndex': 2, 'perturbationNumber': 5, 'numberOfForecastsInEnsemble': 20}),
    (57, {'constituentType': 5, 'numberOfModeOfDistribution': 3, 'modeNumber': 2, 'typeOfDistributionFunction': 1, 'numberOfDistributionFunctionParameters': 1}),
    (58, {'constituentType': 5, 'numberOfModeOfDistribution': 2, 'modeNumber': 1, 'typeOfDistributionFunction': 1, 'perturbationNumber': 6, 'numberOfForecastsInEnsemble': 30}),
    (59, {'tileClassification': 1, 'tileIndex': 4, 'perturbationNumber': 7, 'numberOfForecastsInEnsemble': 40}),
    (60, {'perturbationNumber': 2, 'numberOfForecastsInEnsemble': 10, 'YearOfModelVersion': 2024, 'MonthOfModelVersion': 5, 'DayOfModelVersion': 15}),
    (61, {'perturbationNumber': 3, 'numberOfForecastsInEnsemble': 12, 'YearOfModelVersion': 2023, 'MonthOfModelVersion': 11, 'DayOfModelVersion': 1, 'typeOfStatisticalProcessing': 1}),
    (62, {'tileClassification': 2, 'tileIndex': 1, 'typeOfStatisticalProcessing': 0}),
    (63, {'tileClassification': 2, 'tileIndex': 2, 'perturbationNumber': 8, 'numberOfForecastsInEnsemble': 25, 'typeOfStatisticalProcessing': 2}),
    (67, {'constituentType': 19, 'modeNumber': 2, 'typeOfDistributionFunction': 1, 'typeOfStatisticalProcessing': 0}),
    (68, {'constituentType': 19, 'modeNumber': 3, 'typeOfDistributionFunction': 1, 'perturbationNumber': 9, 'numberOfForecastsInEnsemble': 50, 'typeOfStatisticalProcessing': 1}),
    (70, {'inputProcessIdentifier': 123, 'inputOriginatingCentre': 98, 'typeOfPostProcessing': 7}),
    (71, {'inputProcessIdentifier': 124, 'inputOriginatingCentre': 98, 'typeOfPostProcessing': 8, 'perturbationNumber': 4, 'numberOfForecastsInEnsemble': 20}),
    (72, {'inputProcessIdentifier': 125, 'inputOriginatingCentre': 98, 'typeOfPostProcessing': 9, 'typeOfStatisticalProcessing': 0}),
    (73, {'inputProcessIdentifier': 126, 'inputOriginatingCentre': 98, 'typeOfPostProcessing': 10, 'perturbationNumber': 5, 'numberOfForecastsInEnsemble': 21, 'typeOfStatisticalProcessing': 1}),
    (76, {'constituentType': 5, 'sourceSinkChemicalPhysicalProcess': 3}),
    (77, {'constituentType': 5, 'sourceSinkChemicalPhysicalProcess': 4, 'perturbationNumber': 1, 'numberOfForecastsInEnsemble': 10}),
    (78, {'constituentType': 5, 'sourceSinkChemicalPhysicalProcess': 5, 'typeOfStatisticalProcessing': 1}),
    (79, {'constituentType': 5, 'sourceSinkChemicalPhysicalProcess': 6, 'perturbationNumber': 2, 'numberOfForecastsInEnsemble': 15, 'typeOfStatisticalProcessing': 1}),
    (80, {'aerosolType': 62001, 'sourceSinkChemicalPhysicalProcess': 2, 'typeOfSizeInterval': 3, 'typeOfWavelengthInterval': 11}),
    (81, {'aerosolType': 62001, 'sourceSinkChemicalPhysicalProcess': 2, 'typeOfSizeInterval': 3, 'typeOfWavelengthInterval': 11, 'perturbationNumber': 3, 'numberOfForecastsInEnsemble': 20}),
    (82, {'aerosolType': 62001, 'sourceSinkChemicalPhysicalProcess': 4, 'typeOfSizeInterval': 3, 'typeOfStatisticalProcessing': 1}),
    (83, {'aerosolType': 62001, 'sourceSinkChemicalPhysicalProcess': 4, 'typeOfSizeInterval': 3, 'perturbationNumber': 4, 'numberOfForecastsInEnsemble': 20, 'typeOfStatisticalProcessing': 1}),
    (84, {'aerosolType': 62001, 'sourceSinkChemicalPhysicalProcess': 4, 'typeOfSizeInterval': 3, 'perturbationNumber': 5, 'numberOfForecastsInEnsemble': 20, 'typeOfStatisticalProcessing': 1}),
    (85, {'aerosolType': 62001, 'typeOfSizeInterval': 3, 'perturbationNumber': 6, 'numberOfForecastsInEnsemble': 20, 'typeOfStatisticalProcessing': 1}),
    (86, {'totalNumberOfQuantiles': 100, 'quantileValue': 95}),
    (87, {'totalNumberOfQuantiles': 100, 'quantileValue': 90, 'typeOfStatisticalProcessing': 1}),
    (88, {'localTimeMethod': 1, 'numberOfForecastsUsedInLocalTime': 2}),
    (89, {'inputProcessIdentifier': 200, 'inputOriginatingCentre': 98, 'typeOfPostProcessing': 5, 'totalNumberOfQuantiles': 10, 'quantileValue': 3}),
    (90, {'inputProcessIdentifier': 201, 'inputOriginatingCentre': 98, 'typeOfPostProcessing': 6, 'totalNumberOfQuantiles': 10, 'quantileValue': 7, 'typeOfStatisticalProcessing': 0}),
    (91, {'numberOfCategories': 2, 'codeFigure': [0, 1], 'categoryType': [1, 2], 'typeOfStatisticalProcessing': 1}),
    (99, {'waveDirectionNumber': 3, 'numberOfWaveDirections': 24, 'waveFrequencyNumber': 5, 'numberOfWaveFrequencies': 30}),
    (100, {'waveDirectionNumber': 4, 'numberOfWaveDirections': 24, 'waveFrequencyNumber': 6, 'numberOfWaveFrequencies': 30, 'perturbationNumber': 7, 'numberOfForecastsInEnsemble': 50}),
    (101, {'waveDirectionNumber': 1, 'numberOfWaveDirections': 12, 'waveFrequencyNumber': 2, 'numberOfWaveFrequencies': 25}),
    (102, {'waveDirectionNumber': 2, 'numberOfWaveDirections': 12, 'waveFrequencyNumber': 3, 'numberOfWaveFrequencies': 25, 'perturbationNumber': 8, 'numberOfForecastsInEnsemble': 50}),
    (103, {'typeOfWavePeriodInterval': 3}),
    (104, {'typeOfWavePeriodInterval': 3, 'perturbationNumber': 9, 'numberOfForecastsInEnsemble': 50}),
    (105, {'typeOfStatisticalProcessing': 0}),
    (106, {'typeOfStatisticalProcessing': 0, 'perturbationNumber': 11, 'numberOfForecastsInEnsemble': 51}),
    (107, {'typeOfStatisticalProcessing': 0, 'derivedForecast': 4, 'numberOfForecastsInEnsemble': 51}),
]

for pdt, kvs in cases:
    gid = eccodes.codes_grib_new_from_samples('GRIB2')
    try:
        eccodes.codes_set(gid, 'productDefinitionTemplateNumber', pdt)
        if pdt not in (99, 100, 101, 102):
            eccodes.codes_set(gid, 'typeOfFirstFixedSurface', 100)
            eccodes.codes_set(gid, 'scaleFactorOfFirstFixedSurface', 0)
            eccodes.codes_set(gid, 'scaledValueOfFirstFixedSurface', 50000)
        for k, v in kvs.items():
            if isinstance(v, list):
                eccodes.codes_set_array(gid, k, v)
            else:
                eccodes.codes_set(gid, k, v)
        msg = eccodes.codes_get_message(gid)
        print(f'{pdt}:{msg.hex()}')
    finally:
        eccodes.codes_release(gid)
"#;

        let out = Command::new("python3")
            .args(["-B", "-c", py])
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .output()
            .expect("spawn python3");
        assert!(
            out.status.success(),
            "ecCodes synthesis failed:\nstderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        let reg = Registry::global();
        let stdout = String::from_utf8(out.stdout).unwrap();
        let mut count = 0usize;
        for line in stdout.lines() {
            let Some((pdt_str, hex_str)) = line.split_once(':') else {
                continue;
            };
            let pdt: i64 = pdt_str.parse().unwrap();
            let raw: Vec<u8> = (0..hex_str.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex_str[i..i + 2], 16).unwrap())
                .collect();
            let gf = GribFile::from_bytes(raw);
            let metas = gf.resolve_all_meta(reg, false, false);
            assert_eq!(metas.len(), 1);
            let m = &metas[0];

            if !matches!(pdt, 99..=102) {
                assert_eq!(
                    m.resolved.type_of_level, "isobaricInhPa",
                    "PDT {pdt} type_of_level mismatch"
                );
                assert_eq!(m.resolved.level, 500.0, "PDT {pdt} level mismatch");
            }

            match pdt {
                3 | 4 | 13 | 14 => {
                    assert!(matches!(
                        m.specialized_pdt,
                        Some(SpecializedPdtInfo::Cluster(_))
                    ));
                }
                51 | 91 => {
                    let Some(SpecializedPdtInfo::Categorical(ref c)) = m.specialized_pdt else {
                        panic!("PDT {pdt} expected Categorical");
                    };
                    assert_eq!(c.number_of_categories, 2);
                    assert_eq!(c.categories.len(), 2);
                }
                53 | 54 => {
                    let Some(SpecializedPdtInfo::Partitioned(ref p)) = m.specialized_pdt else {
                        panic!("PDT {pdt} expected Partitioned");
                    };
                    assert_eq!(p.partition_table, 1);
                    assert_eq!(p.number_of_partitions, 2);
                    if pdt == 54 {
                        assert_eq!(m.number, Some(4));
                        assert_eq!(m.total_number, Some(50));
                        assert_eq!(p.partition_number, 1);
                    } else {
                        assert_eq!(p.partition_number, 2);
                    }
                }
                55 | 56 | 59 | 62 | 63 => {
                    let Some(SpecializedPdtInfo::Tile(ref t)) = m.specialized_pdt else {
                        panic!("PDT {pdt} expected Tile");
                    };
                    assert!(t.tile_classification >= 1);
                    if pdt == 56 {
                        assert_eq!(m.number, Some(5));
                        assert_eq!(m.total_number, Some(20));
                    } else if pdt == 59 {
                        assert_eq!(m.number, Some(7));
                        assert_eq!(m.total_number, Some(40));
                    } else if pdt == 63 {
                        assert_eq!(m.number, Some(8));
                        assert_eq!(m.total_number, Some(25));
                        assert_eq!(m.resolved.step_type, "max");
                    }
                }
                57 | 58 | 67 | 68 => {
                    let Some(SpecializedPdtInfo::ChemicalDistribution(ref cd)) = m.specialized_pdt
                    else {
                        panic!("PDT {pdt} expected ChemicalDistribution");
                    };
                    assert_eq!(cd.type_of_distribution_function, 1);
                    if pdt == 58 {
                        assert_eq!(m.number, Some(6));
                    } else if pdt == 68 {
                        assert_eq!(m.number, Some(9));
                        assert_eq!(m.resolved.step_type, "accum");
                    }
                }
                60 | 61 => {
                    let Some(SpecializedPdtInfo::Reforecast(ref rf)) = m.specialized_pdt else {
                        panic!("PDT {pdt} expected Reforecast");
                    };
                    assert!(rf.model_version_date >= 20231101);
                    if pdt == 61 {
                        assert_eq!(m.number, Some(3));
                        assert_eq!(m.resolved.step_type, "accum");
                    } else {
                        assert_eq!(m.number, Some(2));
                    }
                }
                70..=73 | 89 | 90 => {
                    let Some(SpecializedPdtInfo::PostProcessed(ref pp)) = m.specialized_pdt else {
                        panic!("PDT {pdt} expected PostProcessed");
                    };
                    assert!(pp.input_process_identifier >= 123);
                    assert_eq!(pp.input_originating_centre, 98);
                    if pdt == 89 {
                        assert_eq!(pp.total_number_of_quantiles, Some(10));
                        assert_eq!(pp.quantile_value, Some(3));
                    } else if pdt == 90 {
                        assert_eq!(pp.total_number_of_quantiles, Some(10));
                        assert_eq!(pp.quantile_value, Some(7));
                        assert_eq!(m.resolved.step_type, "avg");
                    }
                }
                76..=79 => {
                    let Some(SpecializedPdtInfo::ChemicalSourceSink(ref cs)) = m.specialized_pdt
                    else {
                        panic!("PDT {pdt} expected ChemicalSourceSink");
                    };
                    assert_eq!(cs.constituent_type, 5);
                    assert!(cs.source_sink_chemical_physical_process >= 3);
                }
                80..=85 => {
                    let Some(SpecializedPdtInfo::AerosolOptical(ref ao)) = m.specialized_pdt else {
                        panic!("PDT {pdt} expected AerosolOptical");
                    };
                    assert_eq!(ao.aerosol_type, 62001);
                    assert_eq!(ao.type_of_size_interval, 3);
                    if matches!(pdt, 80 | 81) {
                        assert_eq!(ao.type_of_wavelength_interval, Some(11));
                    }
                }
                86 | 87 => {
                    let Some(SpecializedPdtInfo::Quantile(ref q)) = m.specialized_pdt else {
                        panic!("PDT {pdt} expected Quantile");
                    };
                    assert_eq!(q.total_number_of_quantiles, 100);
                }
                88 => {
                    let Some(SpecializedPdtInfo::LocalTime(ref lt)) = m.specialized_pdt else {
                        panic!("PDT {pdt} expected LocalTime");
                    };
                    assert_eq!(lt.local_time_method, 1);
                    assert_eq!(lt.number_of_forecasts_used_in_local_time, 2);
                    assert_eq!(lt.forecasts.len(), 2);
                }
                99..=102 => {
                    assert!(matches!(
                        m.specialized_pdt,
                        Some(SpecializedPdtInfo::WaveSpectra(_))
                    ));
                    assert!(m.direction_number.is_some());
                    assert!(m.frequency_number.is_some());
                    assert!(m.number_of_directions.is_some());
                    assert!(m.number_of_frequencies.is_some());
                }
                103 | 104 => {
                    let Some(SpecializedPdtInfo::WavePeriodRange(ref w)) = m.specialized_pdt else {
                        panic!("PDT {pdt} expected WavePeriodRange");
                    };
                    assert_eq!(w.type_of_wave_period_interval, 3);
                }
                105..=107 => {
                    assert_eq!(m.resolved.step_type, "avg");
                    if pdt == 106 {
                        assert_eq!(m.number, Some(11));
                        assert_eq!(m.total_number, Some(51));
                    } else if pdt == 107 {
                        assert_eq!(m.total_number, Some(51));
                    }
                }
                _ => panic!("unexpected PDT {pdt}"),
            }
            count += 1;
        }
        assert_eq!(count, 47);
    }

    #[test]
    fn test_write_statistical_block_year_decade_century_units() {
        let mut spec = base_spec();
        spec.year = 2024;
        spec.month = 1;
        spec.day = 1;
        spec.hour = 0;
        spec.minute = 0;
        spec.second = 0;
        spec.forecast_time = 0;
        let expected = [
            (4u8, 2024u16, 12u8, 31u8),
            (5u8, 2033u16, 12u8, 29u8),
            (6u8, 2053u16, 12u8, 24u8),
            (7u8, 2123u16, 12u8, 8u8),
        ];
        for (unit, ey, em, ed) in expected {
            spec.indicator_of_unit_of_time_range = unit;
            let stat = StatisticalSpec {
                end_step: 1,
                type_of_statistical_processing: 1,
                type_of_time_increment: 2,
            };
            let mut buf = [0u8; 24];
            write_statistical_block(&mut buf, &spec, stat).unwrap();
            assert_eq!(u16_be(&buf[0..2]), ey, "unit {unit}");
            assert_eq!(buf[2], em, "unit {unit}");
            assert_eq!(buf[3], ed, "unit {unit}");
            assert_eq!(buf[4], 0, "unit {unit}");
            assert_eq!(buf[5], 0, "unit {unit}");
        }
    }

    #[test]
    fn test_compute_grib2_pdt_layout_offsets_and_rejection() {
        // PDT 4.71: prefix=5, ft=11, surf=12 -> surf_pos=27, number=40, total=41
        let mut s4_71 = vec![0u8; 42];
        s4_71[7..9].copy_from_slice(&71u16.to_be_bytes());
        let l71 = compute_grib2_pdt_layout(&s4_71).unwrap();
        assert_eq!(l71.ft_pos, Some(16));
        assert_eq!(l71.surf_pos, Some(27));
        assert_eq!(l71.number_pos, Some(40));
        assert_eq!(l71.total_number_pos, Some(41));

        // PDT 4.54 with np=1: prefix=6, ft=11, surf=12 -> surf_pos=28, number=41, total=42
        let mut s4_54 = vec![0u8; 43];
        s4_54[7..9].copy_from_slice(&54u16.to_be_bytes());
        s4_54[12] = 1; // np=1
        let l54 = compute_grib2_pdt_layout(&s4_54).unwrap();
        assert_eq!(l54.ft_pos, Some(17));
        assert_eq!(l54.surf_pos, Some(28));
        assert_eq!(l54.number_pos, Some(41));
        assert_eq!(l54.total_number_pos, Some(42));

        // PDT 4.44: 2-byte (len=45) vs 4-byte (len=47)
        let mut s4_44_short = vec![0u8; 45];
        s4_44_short[7..9].copy_from_slice(&44u16.to_be_bytes());
        let l44_s = compute_grib2_pdt_layout(&s4_44_short).unwrap();
        assert_eq!(l44_s.ft_bytes, 9);
        assert_eq!(l44_s.surf_pos, Some(33));

        let mut s4_44_long = vec![0u8; 47];
        s4_44_long[7..9].copy_from_slice(&44u16.to_be_bytes());
        let l44_l = compute_grib2_pdt_layout(&s4_44_long).unwrap();
        assert_eq!(l44_l.ft_bytes, 11);
        assert_eq!(l44_l.surf_pos, Some(35));

        // PDT 4.100: no fixed surfaces, ensemble immediately after forecast_time
        let mut s4_100 = vec![0u8; 35];
        s4_100[7..9].copy_from_slice(&100u16.to_be_bytes());
        let l100 = compute_grib2_pdt_layout(&s4_100).unwrap();
        assert_eq!(l100.surf_pos, None);
        assert_eq!(l100.number_pos, Some(31));
        assert_eq!(l100.total_number_pos, Some(32));

        // PDT 4.51 categorical forecast: prefix=0, ft=11, surf=12 -> ft_pos=11, surf_pos=22
        let mut s4_51 = vec![0u8; 35];
        s4_51[7..9].copy_from_slice(&51u16.to_be_bytes());
        let l51 = compute_grib2_pdt_layout(&s4_51).unwrap();
        assert_eq!(l51.ft_pos, Some(11));
        assert_eq!(l51.ft_bytes, 11);
        assert_eq!(l51.surf_pos, Some(22));
        assert_eq!(l51.number_pos, None);
        assert_eq!(l51.total_number_pos, None);
        assert_eq!(l51.stat_pos, None);

        // PDT 4.92..=4.98 local-time templates (3B generating_process, optional 5B postproc, optional 3B eps)
        for pdt in 92i64..=98 {
            let has_postproc = matches!(pdt, 93 | 94 | 97 | 98);
            let has_eps = matches!(pdt, 92 | 94 | 96 | 98);
            let has_loc_stat = matches!(pdt, 95..=98);
            let prefix = if has_postproc { 5 } else { 0 };
            let min_len =
                11 + prefix + 3 + 12 + usize::from(has_eps) * 3 + usize::from(has_loc_stat) * 7 + 2;
            let mut s4_loc = vec![0u8; min_len];
            s4_loc[7..9].copy_from_slice(&(pdt as u16).to_be_bytes());
            let l_loc = compute_grib2_pdt_layout(&s4_loc).unwrap();
            assert_eq!(l_loc.ft_pos, Some(11 + prefix), "PDT 4.{pdt} ft_pos");
            assert_eq!(l_loc.ft_bytes, 3, "PDT 4.{pdt} ft_bytes");
            assert_eq!(
                l_loc.surf_pos,
                Some(11 + prefix + 3),
                "PDT 4.{pdt} surf_pos"
            );
            if has_eps {
                let eps_base = 11 + prefix + 3 + 12;
                assert_eq!(
                    l_loc.number_pos,
                    Some(eps_base + 1),
                    "PDT 4.{pdt} number_pos"
                );
                assert_eq!(
                    l_loc.total_number_pos,
                    Some(eps_base + 2),
                    "PDT 4.{pdt} total_number_pos"
                );
            } else {
                assert_eq!(l_loc.number_pos, None, "PDT 4.{pdt} number_pos");
                assert_eq!(l_loc.total_number_pos, None, "PDT 4.{pdt} total_number_pos");
            }
            assert_eq!(l_loc.stat_pos, None, "PDT 4.{pdt} stat_pos");
        }

        // Unsupported PDT 4.999 must return Err for Section 4 mutation
        let mut s4_999 = vec![0u8; 40];
        s4_999[7..9].copy_from_slice(&999u16.to_be_bytes());
        assert!(compute_grib2_pdt_layout(&s4_999).is_err());
    }

    #[test]
    fn localtime_statistical_pdt_92_to_98_parsing_and_dispatch() {
        let reg = gribx_registry::Registry::global();
        for pdt in 92i64..=98 {
            let has_postproc = matches!(pdt, 93 | 94 | 97 | 98);
            let has_eps = matches!(pdt, 92 | 94 | 96 | 98);
            let has_loc_stat = matches!(pdt, 95..=98);
            for tsp in if has_loc_stat {
                vec![0u8, 1, 2, 3]
            } else {
                vec![255u8]
            } {
                let mut body = Vec::new();
                body.push(0); // parameterCategory (Temperature)
                body.push(0); // parameterNumber (Temperature)
                if has_postproc {
                    body.extend_from_slice(&123u16.to_be_bytes());
                    body.extend_from_slice(&98u16.to_be_bytes());
                    body.push(7);
                }
                body.extend_from_slice(&[2, 255, 10]); // generating_process (3B)
                                                       // 2m above ground (surface 103, scale 0, value 2)
                body.extend_from_slice(&[103, 0]);
                body.extend_from_slice(&2u32.to_be_bytes());
                body.extend_from_slice(&[255, 0xff, 0xff, 0xff, 0xff, 0xff]);
                if has_eps {
                    body.extend_from_slice(&[3, 4, 20]);
                }
                if has_loc_stat {
                    body.push(tsp); // typeOfStatisticalProcessing
                    body.push(1); // indicatorOfUnitForTimeRange (hour)
                    body.extend_from_slice(&6u32.to_be_bytes()); // lengthOfTimeRange
                    body.push(3); // numberOfStatisticallyProcessedFieldsForLocalTime
                }
                body.extend_from_slice(&[1, 0]); // localTimeMethod=1, n_fc=0

                let mut f = Grib2Fields {
                    centre: 98,
                    tables_version: 34,
                    product_definition_template_number: pdt,
                    ..Default::default()
                };
                let parsed = parse_grib2_pdt_full(pdt, &body, 9 + body.len(), 0, &mut f);

                if has_eps {
                    assert_eq!(parsed.number, Some(4));
                    assert_eq!(parsed.total_number, Some(20));
                } else {
                    assert_eq!(parsed.number, None);
                    assert_eq!(parsed.total_number, None);
                }

                let Some(SpecializedPdtInfo::LocalTime(ref lt)) = parsed.specialized else {
                    panic!("PDT 4.{pdt} expected LocalTime");
                };
                assert_eq!(lt.local_time_method, 1);
                assert_eq!(lt.number_of_forecasts_used_in_local_time, 0);
                if has_postproc {
                    assert_eq!(lt.input_process_identifier, Some(123));
                    assert_eq!(lt.input_originating_centre, Some(98));
                    assert_eq!(lt.type_of_post_processing, Some(7));
                } else {
                    assert_eq!(lt.input_process_identifier, None);
                    assert_eq!(lt.type_of_post_processing, None);
                }

                if has_loc_stat {
                    assert_eq!(f.time_ranges.len(), 1);
                    assert_eq!(
                        f.time_ranges[0].type_of_statistical_processing,
                        i64::from(tsp)
                    );
                    assert_eq!(f.time_ranges[0].indicator_of_unit_for_time_range, 1);
                    assert_eq!(f.time_ranges[0].length_of_time_range, 6);
                    assert_eq!(lt.type_of_statistical_processing, Some(tsp));
                    assert_eq!(lt.indicator_of_unit_for_time_range, Some(1));
                    assert_eq!(lt.length_of_time_range, Some(6));
                    assert_eq!(
                        lt.number_of_statistically_processed_fields_for_local_time,
                        Some(3)
                    );
                } else {
                    assert!(f.time_ranges.is_empty());
                    assert_eq!(lt.type_of_statistical_processing, None);
                    assert_eq!(lt.length_of_time_range, None);
                }

                let resolved = gribx_registry::dispatch::resolve_grib2(reg, &f);
                assert_eq!(resolved.step_type, "instant", "PDT 4.{pdt} tsp={tsp}");
                let expected_short = match (has_loc_stat, tsp) {
                    (true, 0) => "avg_2t",
                    (true, 2) => "max_2t",
                    (true, 3) => "min_2t",
                    _ => "2t",
                };
                assert_eq!(resolved.short_name, expected_short, "PDT 4.{pdt} tsp={tsp}");
            }
        }

        // Truncated PDT 4.95 before or right after the 7-byte localtime_statistical block
        // must not panic or leave partial statistical time ranges populated.
        for trunc_len in [2 + 3 + 12 + 4, 2 + 3 + 12 + 7] {
            let mut trunc = vec![0u8; trunc_len];
            trunc[5] = 103;
            let mut f_trunc = Grib2Fields {
                product_definition_template_number: 95,
                ..Default::default()
            };
            let parsed_trunc = parse_grib2_pdt_full(95, &trunc, 9 + trunc.len(), 0, &mut f_trunc);
            assert!(parsed_trunc.specialized.is_none());
            assert!(f_trunc.time_ranges.is_empty());
            assert!(f_trunc.extra_ints.is_empty());
        }

        // Truncated EPS block on 4.92 / 4.94 (2 bytes into 3-byte EPS) must not fall through
        // into parse_local_time_block and misread EPS bytes as localTimeMethod / n_fc.
        for (pdt, extra_prefix) in [(92i64, 0usize), (94, 5)] {
            let mut trunc_eps = vec![0u8; 2 + extra_prefix + 3 + 12 + 2];
            let eps_off = 2 + extra_prefix + 3 + 12;
            trunc_eps[eps_off] = 3;
            trunc_eps[eps_off + 1] = 7;
            let mut f_eps = Grib2Fields {
                product_definition_template_number: pdt,
                ..Default::default()
            };
            let parsed_eps =
                parse_grib2_pdt_full(pdt, &trunc_eps, 9 + trunc_eps.len(), 0, &mut f_eps);
            assert!(parsed_eps.number.is_none(), "PDT 4.{pdt}");
            assert!(parsed_eps.total_number.is_none(), "PDT 4.{pdt}");
            assert!(parsed_eps.specialized.is_none(), "PDT 4.{pdt}");
            assert!(
                !f_eps.extra_ints.iter().any(|(k, _)| k == "localTimeMethod"),
                "PDT 4.{pdt}"
            );
        }

        // Missingness values (0xFF / u32::MAX) in template.4.localtime_statistical.def
        let mut body_max = vec![0u8; 2 + 3 + 12 + 7 + 2];
        body_max[5] = 103;
        body_max[17..24].copy_from_slice(&[255, 255, 255, 255, 255, 255, 255]);
        body_max[24..26].copy_from_slice(&[255, 0]);
        let mut f_max = Grib2Fields {
            centre: 98,
            tables_version: 34,
            product_definition_template_number: 95,
            ..Default::default()
        };
        let p_max = parse_grib2_pdt_full(95, &body_max, 9 + body_max.len(), 0, &mut f_max);
        let Some(SpecializedPdtInfo::LocalTime(ref lt_max)) = p_max.specialized else {
            panic!("expected LocalTime");
        };
        assert_eq!(lt_max.type_of_statistical_processing, Some(255));
        assert_eq!(lt_max.indicator_of_unit_for_time_range, Some(255));
        assert_eq!(lt_max.length_of_time_range, Some(u32::MAX));
        assert_eq!(
            lt_max.number_of_statistically_processed_fields_for_local_time,
            Some(255)
        );
        assert_eq!(
            gribx_registry::dispatch::resolve_grib2(reg, &f_max).step_type,
            "instant"
        );

        // PDT 4.96 with n_fc == 2 localTimeForecastList entries
        let mut body_nfc = vec![0u8; 2 + 3 + 12 + 3 + 7 + 2 + 2 * 18];
        body_nfc[5] = 103;
        body_nfc[17..20].copy_from_slice(&[3, 4, 20]); // eps
        body_nfc[20..27].copy_from_slice(&[1, 1, 0, 0, 0, 6, 3]); // localtime_statistical
        body_nfc[27] = 1; // localTimeMethod
        body_nfc[28] = 2; // n_fc = 2
        for (idx, (hr, ft)) in [(0u8, 12u32), (6u8, 18u32)].into_iter().enumerate() {
            let off = 29 + idx * 18;
            body_nfc[off..off + 2].copy_from_slice(&2024u16.to_be_bytes());
            body_nfc[off + 2] = 6;
            body_nfc[off + 3] = 1;
            body_nfc[off + 4] = hr;
            body_nfc[off + 7] = 1;
            body_nfc[off + 8..off + 12].copy_from_slice(&ft.to_be_bytes());
            body_nfc[off + 12] = 1;
            body_nfc[off + 13] = 1;
            body_nfc[off + 14..off + 18].copy_from_slice(&6u32.to_be_bytes());
        }
        let mut f_nfc = Grib2Fields {
            centre: 98,
            tables_version: 34,
            product_definition_template_number: 96,
            ..Default::default()
        };
        let p_nfc = parse_grib2_pdt_full(96, &body_nfc, 9 + body_nfc.len(), 0, &mut f_nfc);
        let Some(SpecializedPdtInfo::LocalTime(ref lt_nfc)) = p_nfc.specialized else {
            panic!("expected LocalTime");
        };
        assert_eq!(lt_nfc.type_of_statistical_processing, Some(1));
        assert_eq!(lt_nfc.length_of_time_range, Some(6));
        assert_eq!(lt_nfc.number_of_forecasts_used_in_local_time, 2);
        assert_eq!(lt_nfc.forecasts.len(), 2);
        assert_eq!(lt_nfc.forecasts[0].year, 2024);
        assert_eq!(lt_nfc.forecasts[0].hour, 0);
        assert_eq!(lt_nfc.forecasts[0].forecast_time, 12);
        assert_eq!(lt_nfc.forecasts[1].hour, 6);
        assert_eq!(lt_nfc.forecasts[1].forecast_time, 18);
        assert_eq!(lt_nfc.forecasts[1].time_increment, 6);
    }

    #[test]
    fn extended_pdts_and_unknown_pdt_guard() {
        // 1. Unknown future PDT 4.250 must not read shifted bytes as level/forecastTime
        let mut body_unknown = vec![0u8; 32];
        body_unknown[0] = 0;
        body_unknown[1] = 0;
        // Put plausible-looking surface=100, val=50000 at standard offsets 13..19
        body_unknown[13] = 100;
        body_unknown[15..19].copy_from_slice(&50_000u32.to_be_bytes());
        let mut f_unk = Grib2Fields::default();
        f_unk.product_definition_template_number = 250;
        let parsed_unk = parse_grib2_pdt_full(250, &body_unknown, 9 + 32, 0, &mut f_unk);
        assert!(parsed_unk.number.is_none());
        assert!(f_unk.type_of_first_fixed_surface.is_none());
        assert_eq!(f_unk.forecast_time, 0);
        let t1_unk = extract_grib2_pdt_tier1(250, &body_unknown, 9 + 32, 0);
        assert!(t1_unk.type_of_first_fixed_surface.is_none());

        // 2. PDT 4.115/4.116 4-byte LEPS ensemble numbers & generalised_tile
        for pdt in [115i64, 116] {
            let na = 1usize;
            let body_len = 2 + (24 + na) + 11 + 12 + 9 + if pdt == 116 { 24 } else { 0 };
            let mut b = vec![0u8; body_len];
            b[7] = na as u8;
            let ft_off = 2 + 24 + na;
            b[ft_off + 6] = 1; // hours
            b[ft_off + 7..ft_off + 11].copy_from_slice(&3i32.to_be_bytes());
            let surf_off = ft_off + 11;
            b[surf_off] = 100;
            b[surf_off + 2..surf_off + 6].copy_from_slice(&50_000u32.to_be_bytes());
            let leps_off = surf_off + 12;
            b[leps_off + 1..leps_off + 5].copy_from_slice(&4u32.to_be_bytes());
            b[leps_off + 5..leps_off + 9].copy_from_slice(&20u32.to_be_bytes());
            if pdt == 116 {
                let st_off = leps_off + 9;
                b[st_off + 7] = 1; // nr = 1
                b[st_off + 12] = 1; // accum
                b[st_off + 13] = 2; // tti
                b[st_off + 14] = 1; // hours
                b[st_off + 15..st_off + 19].copy_from_slice(&6u32.to_be_bytes());
            }
            let mut f = Grib2Fields::default();
            f.product_definition_template_number = pdt;
            let parsed = parse_grib2_pdt_full(pdt, &b, 9 + b.len(), 0, &mut f);
            assert_eq!(parsed.number, Some(4));
            assert_eq!(parsed.total_number, Some(20));
            assert_eq!(f.type_of_first_fixed_surface, Some(100));
            assert_eq!(f.scaled_value_of_first_fixed_surface, Some(50_000));
            if pdt == 116 {
                assert_eq!(f.time_ranges.len(), 1);
                assert_eq!(f.time_ranges[0].length_of_time_range, 6);
            }
            let t1 = extract_grib2_pdt_tier1(pdt, &b, 9 + b.len(), 0);
            assert_eq!(t1.number, Some(4));
            assert_eq!(t1.total_number, Some(20));
        }

        // 3. PDT 4.40034 satellite + ens + statistical
        let mut b40034 = vec![0u8; 14 + 3 + 24];
        b40034[8] = 1; // hours
        b40034[9..13].copy_from_slice(&3i32.to_be_bytes());
        b40034[13] = 0; // nb = 0
        b40034[15] = 4; // pert
        b40034[16] = 20; // tot
        b40034[17 + 7] = 1; // nr = 1
        b40034[17 + 12] = 1; // accum
        b40034[17 + 13] = 2; // tti
        b40034[17 + 14] = 1; // hours
        b40034[17 + 15..17 + 19].copy_from_slice(&6u32.to_be_bytes());
        let mut f40034 = Grib2Fields::default();
        f40034.product_definition_template_number = 40034;
        let p40034 = parse_grib2_pdt_full(40034, &b40034, 9 + b40034.len(), 0, &mut f40034);
        assert_eq!(p40034.number, Some(4));
        assert_eq!(p40034.total_number, Some(20));
        assert_eq!(f40034.time_ranges.len(), 1);
        assert_eq!(f40034.time_ranges[0].length_of_time_range, 6);

        // 4. ecCodes 2.51.0 PDT 4.208..=4.212 layouts, offsets, leps, reforecast, chemical, statistical
        for pdt in [208i64, 209, 210, 211, 212] {
            let is_chem = matches!(pdt, 210..=212);
            let is_leps = matches!(pdt, 208 | 209 | 211);
            let is_refc = matches!(pdt, 208 | 209);
            let is_stat = matches!(pdt, 209 | 212);
            let prefix = if is_chem { 7usize } else { 5usize };
            let body_len = 2
                + prefix
                + 11
                + 12
                + if is_leps { 9 } else { 0 }
                + if is_refc { 7 } else { 0 }
                + if is_stat { 24 } else { 0 };
            let mut s4 = vec![0u8; 9 + body_len];
            let s4_len = s4.len() as u32;
            s4[0..4].copy_from_slice(&s4_len.to_be_bytes());
            s4[4] = 4;
            s4[7..9].copy_from_slice(&(pdt as u16).to_be_bytes());
            let b = &mut s4[9..];
            b[0] = if is_chem { 20 } else { 0 };
            b[1] = if is_chem { 2 } else { 0 };
            let mut p = 2usize;
            if is_chem {
                b[p..p + 2].copy_from_slice(&5u16.to_be_bytes()); // constituentType = 5 (NO2)
                p += 2;
            }
            b[p..p + 2].copy_from_slice(&140u16.to_be_bytes()); // inputProcessIdentifier
            b[p + 2..p + 4].copy_from_slice(&98u16.to_be_bytes()); // inputOriginatingCentre
            b[p + 4] = 7; // typeOfPostProcessing
            p += 5;
            b[p + 6] = 1; // hours
            b[p + 7..p + 11].copy_from_slice(&6i32.to_be_bytes());
            p += 11;
            b[p] = 100; // isobaricInhPa
            b[p + 2..p + 6].copy_from_slice(&50_000u32.to_be_bytes());
            p += 12;
            if is_leps {
                b[p] = 3;
                b[p + 1..p + 5].copy_from_slice(&12u32.to_be_bytes());
                b[p + 5..p + 9].copy_from_slice(&51u32.to_be_bytes());
                p += 9;
            }
            if is_refc {
                b[p..p + 2].copy_from_slice(&2025u16.to_be_bytes());
                b[p + 2] = 11;
                b[p + 3] = 15;
                b[p + 4] = 12;
                b[p + 5] = 30;
                b[p + 6] = 0;
                p += 7;
            }
            if is_stat {
                b[p + 7] = 1;
                b[p + 12] = 1; // accum
                b[p + 13] = 2;
                b[p + 14] = 1;
                b[p + 15..p + 19].copy_from_slice(&6u32.to_be_bytes());
            }

            let layout = compute_grib2_pdt_layout(&s4).unwrap();
            assert_eq!(layout.ft_pos, Some(11 + prefix));
            assert_eq!(layout.surf_pos, Some(11 + prefix + 11));
            assert_eq!(layout.stat_pos.is_some(), is_stat);

            let mut f = Grib2Fields::default();
            f.product_definition_template_number = pdt;
            let parsed = parse_grib2_pdt_full(pdt, &s4[9..], s4.len(), 0, &mut f);
            let t1 = extract_grib2_pdt_tier1(pdt, &s4[9..], s4.len(), 0);
            assert_eq!(f.type_of_first_fixed_surface, Some(100));
            assert_eq!(t1.type_of_first_fixed_surface, Some(100));
            assert_eq!(f.forecast_time, 6);
            if is_leps {
                assert_eq!(parsed.number, Some(12));
                assert_eq!(parsed.total_number, Some(51));
                assert_eq!(t1.number, Some(12));
                assert_eq!(t1.total_number, Some(51));
            } else {
                assert_eq!(parsed.number, None);
                assert_eq!(parsed.total_number, None);
            }
            let Some(SpecializedPdtInfo::PostProcessed(ref pp)) = parsed.specialized else {
                panic!("PDT 4.{pdt} expected PostProcessed");
            };
            assert_eq!(pp.input_process_identifier, 140);
            assert_eq!(pp.input_originating_centre, 98);
            assert_eq!(pp.type_of_post_processing, 7);
            if is_chem {
                assert_eq!(pp.constituent_type, Some(5));
                assert_eq!(f.constituent_type, Some(5));
                assert_eq!(t1.constituent_type, Some(5));
            }
            if is_refc {
                let rf = pp.reforecast.as_ref().expect("expected reforecast");
                assert_eq!(rf.model_version_date, 20251115);
                assert_eq!(rf.model_version_time, 1230);
            } else {
                assert!(pp.reforecast.is_none());
            }
            if is_stat {
                assert_eq!(f.time_ranges.len(), 1);
                assert_eq!(f.time_ranges[0].length_of_time_range, 6);
            }
        }
    }

    #[test]
    fn cluster_satellite_refperiod_and_tile_pdt_contracts() {
        // 1. Cluster PDTs 4.3, 4.4, 4.13, 4.14: layout + dispersion + ensemble count
        for pdt in [3i64, 4, 13, 14] {
            let is_rect = matches!(pdt, 3 | 13);
            let is_stat = matches!(pdt, 13 | 14);
            let cluster_len = if is_rect { 34usize } else { 30usize };
            let nc = 2usize;
            let body_len = 2 + 11 + 12 + cluster_len + if is_stat { 24 } else { 0 } + nc;
            let mut s4 = vec![0u8; 9 + body_len];
            let s4_len = s4.len() as u32;
            s4[0..4].copy_from_slice(&s4_len.to_be_bytes());
            s4[4] = 4;
            s4[7..9].copy_from_slice(&(pdt as u16).to_be_bytes());
            let b = &mut s4[9..];
            b[8] = 1; // hours
            b[13] = 100; // isobaricInhPa
            b[15..19].copy_from_slice(&50_000u32.to_be_bytes());
            let cpos = 25usize;
            b[cpos] = 2; // derivedForecast
            b[cpos + 1] = 50; // numberOfForecastsInEnsemble
            b[cpos + 2] = 3; // clusterIdentifier (number)
            b[cpos + 3] = 1; // NH
            b[cpos + 4] = 2; // NL
            b[cpos + 5] = 5; // totalNumberOfClusters (totalNumber)
            b[cpos + 6] = 1; // clusteringMethod
            if is_rect {
                b[cpos + 23] = nc as u8;
                b[cpos + 24] = 2;
                b[cpos + 25..cpos + 29].copy_from_slice(&1234u32.to_be_bytes());
                b[cpos + 29] = 3;
                b[cpos + 30..cpos + 34].copy_from_slice(&5678u32.to_be_bytes());
            } else {
                b[cpos + 19] = nc as u8;
                b[cpos + 20] = 2;
                b[cpos + 21..cpos + 25].copy_from_slice(&1234u32.to_be_bytes());
                b[cpos + 25] = 3;
                b[cpos + 26..cpos + 30].copy_from_slice(&5678u32.to_be_bytes());
            }
            let stat_off = cpos + cluster_len;
            if is_stat {
                b[stat_off + 7] = 1; // numberOfTimeRange = 1
            }
            let tail = stat_off + if is_stat { 24 } else { 0 };
            b[tail] = 11;
            b[tail + 1] = 22;

            let layout = compute_grib2_pdt_layout(&s4).unwrap();
            assert_eq!(layout.number_pos, Some(9 + cpos + 2));
            assert_eq!(layout.total_number_pos, Some(9 + cpos + 5));
            assert_eq!(layout.ensemble_total_pos, Some(9 + cpos + 1));
            assert_eq!(layout.stat_pos.is_some(), is_stat);

            let mut f = Grib2Fields::default();
            f.product_definition_template_number = pdt;
            let parsed = parse_grib2_pdt_full(pdt, &s4[9..], s4.len(), 0, &mut f);
            assert_eq!(parsed.number, Some(3));
            assert_eq!(parsed.total_number, Some(5));
            let Some(SpecializedPdtInfo::Cluster(ref cl)) = parsed.specialized else {
                panic!("expected Cluster for PDT 4.{pdt}");
            };
            assert_eq!(cl.number_of_forecasts_in_ensemble, 50);
            assert_eq!(cl.total_number_of_clusters, 5);
            assert_eq!(cl.scale_factor_of_standard_deviation, Some(2));
            assert_eq!(cl.scaled_value_of_standard_deviation, Some(1234));
            assert_eq!(cl.scale_factor_of_distance_from_ensemble_mean, Some(3));
            assert_eq!(cl.scaled_value_of_distance_from_ensemble_mean, Some(5678));
            assert_eq!(cl.ensemble_forecast_numbers, vec![11, 22]);
        }

        // 2. Satellite PDT 4.35: unsigned scaleFactorOfCentralWaveNumber >= 128 + qualityValue
        let mut sat35 = vec![0u8; 6 + 11];
        sat35[0] = 3; // parameterCategory
        sat35[1] = 1; // parameterNumber
        sat35[2] = 6; // typeOfGeneratingProcess
        sat35[3] = 42; // observationGeneratingProcessIdentifier
        sat35[4] = 2; // qualityValueAssociatedWithParameter
        sat35[5] = 1; // NB = 1
        sat35[6..8].copy_from_slice(&270u16.to_be_bytes());
        sat35[8..10].copy_from_slice(&78u16.to_be_bytes());
        sat35[10..12].copy_from_slice(&207u16.to_be_bytes());
        sat35[12] = 200; // unsigned[1] >= 128
        sat35[13..17].copy_from_slice(&92_593u32.to_be_bytes());
        let sat_info = parse_grib2_satellite_pdt(35, &sat35).unwrap();
        assert_eq!(sat_info.quality_value_associated_with_parameter, Some(2));
        assert_eq!(sat_info.scale_factor_of_central_wave_number, Some(200));

        // 3. Reference-period PDTs 4.105..=4.107, 4.112 + registry shortName resolution
        let reg = Registry::global();
        for pdt in [105i64, 106, 107, 112] {
            let extra_mid = match pdt {
                106 => 3usize,
                107 => 2usize,
                112 => 13usize,
                _ => 0usize,
            };
            let mut b = vec![0u8; 2 + 11 + 12 + 24 + extra_mid + 21];
            b[0] = 0; // temperature
            b[1] = 0;
            b[2 + 6] = 1;
            b[13] = 100; // isobaricInhPa
            b[15..19].copy_from_slice(&50_000u32.to_be_bytes());
            let stat = 25usize;
            b[stat + 7] = 1;
            b[stat + 12] = 0; // avg
            b[stat + 13] = 2;
            b[stat + 14] = 1;
            b[stat + 15..stat + 19].copy_from_slice(&6u32.to_be_bytes());
            let rp_off = stat + 24 + extra_mid;
            b[rp_off] = 1; // typeOfReferenceDataset
            b[rp_off + 1] = 0; // typeOfRelationToReferenceDataset
            b[rp_off + 2] = 0; // numberOfAdditionalParametersForReferencePeriod
            b[rp_off + 3..rp_off + 5].copy_from_slice(&1991u16.to_be_bytes());
            b[rp_off + 5] = 1;
            b[rp_off + 6] = 1;
            b[rp_off + 10..rp_off + 14].copy_from_slice(&30u32.to_be_bytes());
            b[rp_off + 14] = 1; // nref
            b[rp_off + 15] = 0;
            b[rp_off + 16] = 4;
            b[rp_off + 17..rp_off + 21].copy_from_slice(&30u32.to_be_bytes());

            let mut f = Grib2Fields::default();
            f.tables_version = 34;
            f.product_definition_template_number = pdt;
            let parsed = parse_grib2_pdt_full(pdt, &b, 9 + b.len(), 0, &mut f);
            let Some(SpecializedPdtInfo::ReferencePeriod(ref rp)) = parsed.specialized else {
                panic!("expected ReferencePeriod for PDT 4.{pdt}");
            };
            assert_eq!(rp.type_of_reference_dataset, 1);
            assert_eq!(rp.type_of_relation_to_reference_dataset, 0);
            assert_eq!(rp.start_date, Some(19910101));
            assert_eq!(rp.sample_size_of_reference_period, 30);
            let resolved = gribx_registry::resolve_grib2(reg, &f);
            assert_eq!(resolved.short_name, "ta", "PDT 4.{pdt} shortName mismatch");
        }

        // 4. Generalised tile PDT 4.113: multi-attribute list, concept name, and lowercase UUID hex
        let mut b113 = vec![0u8; 2 + (24 + 2) + 11 + 12];
        b113[2] = 1; // tileClassification
        b113[3..5].copy_from_slice(&10u16.to_be_bytes()); // typeOfTile
        b113[5] = 3; // numberOfUsedSpatialTiles
        b113[6] = 2; // numberOfUsedTileAttributeCombinationsForTypeOfTile
        b113[7] = 2; // na = 2
        b113[8] = 2; // snow
        b113[9] = 4; // ice
        b113[10] = 4; // totalNumberOfTileAttributeCombinations
        b113[11] = 1; // tileIndex
        let uuid_bytes: [u8; 16] = [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab,
            0xcd, 0xef,
        ];
        b113[12..28].copy_from_slice(&uuid_bytes);
        let ft = 2 + 26;
        b113[ft + 6] = 1;
        b113[ft + 11] = 1;
        let mut f113 = Grib2Fields::default();
        f113.product_definition_template_number = 113;
        let p113 = parse_grib2_pdt_full(113, &b113, 9 + b113.len(), 0, &mut f113);
        let Some(SpecializedPdtInfo::GeneralisedTile(ref gt)) = p113.specialized else {
            panic!("expected GeneralisedTile for PDT 4.113");
        };
        assert_eq!(gt.attributes_of_tile, vec![2, 4]);
        assert_eq!(gt.combination_of_attributes_of_tile, "snow_ice");
        assert_eq!(gt.uuid_of_data_group, "0123456789abcdef0123456789abcdef");

        // 5. Truncated PDT 4.100 (nd=0, nf=0, b.len() == pos + 2) must not fall through into parse_spectra_tail.
        let mut b100_trunc = vec![0u8; 23];
        b100_trunc[21] = 3;
        b100_trunc[22] = 7;
        let mut f100_trunc = Grib2Fields::default();
        f100_trunc.product_definition_template_number = 100;
        let p100_trunc =
            parse_grib2_pdt_full(100, &b100_trunc, 9 + b100_trunc.len(), 0, &mut f100_trunc);
        assert_eq!(p100_trunc.number, None);
        assert_eq!(p100_trunc.total_number, None);
        let Some(SpecializedPdtInfo::WaveSpectra(ref ws_trunc)) = p100_trunc.specialized else {
            panic!("expected WaveSpectra for truncated PDT 4.100");
        };
        assert_eq!(ws_trunc.scale_factor_of_directions, None);
        assert_eq!(ws_trunc.scale_factor_of_frequencies, None);
    }

    #[test]
    fn table38_pdts_leps_4byte_and_unsupported_observability() {
        for pdt in [
            20, 30, 117, 118, 119, 120, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,
            140, 141, 142, 143, 144, 145, 203, 204, 205, 206, 207, 213, 214, 215, 216, 217, 218,
            219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 254, 311, 1000, 1001, 1002, 1100,
            1101,
        ] {
            assert!(is_supported_pdt(pdt), "expected PDT 4.{pdt} supported");
        }
        assert!(!is_supported_pdt(9999));

        // PDT 4.117 (large ensemble): 2 + 11 (ft) + 12 (surf) + 9 (leps) = 34 body bytes
        let mut s4_117 = vec![0u8; 9 + 34];
        let s4_len_117 = s4_117.len() as u32;
        s4_117[0..4].copy_from_slice(&s4_len_117.to_be_bytes());
        s4_117[4] = 4;
        s4_117[7..9].copy_from_slice(&117u16.to_be_bytes());
        s4_117[9] = 0; // parameterCategory
        s4_117[10] = 0; // parameterNumber
        s4_117[22] = 100; // isobaric
        s4_117[34] = 3; // typeOfEnsembleForecast
        s4_117[35..39].copy_from_slice(&312u32.to_be_bytes());
        s4_117[39..43].copy_from_slice(&600u32.to_be_bytes());
        let layout_117 = compute_grib2_pdt_layout(&s4_117).unwrap();
        assert_eq!(layout_117.number_pos, Some(35));
        assert_eq!(layout_117.number_bytes, 4);
        assert_eq!(layout_117.total_number_pos, Some(39));
        assert_eq!(layout_117.total_number_bytes, 4);
        let mut f117 = Grib2Fields::default();
        let parsed_117 = parse_grib2_pdt_full(117, &s4_117[9..], s4_117.len(), 0, &mut f117);
        assert_eq!(parsed_117.number, Some(312));
        assert_eq!(parsed_117.total_number, Some(600));

        // PDT 4.143 (random field + large ensemble): 2 + 11 (ft) + 18 (random) + 12 (surf) + 9 (leps)
        let mut s4_143 = vec![0u8; 9 + 52];
        let s4_len_143 = s4_143.len() as u32;
        s4_143[0..4].copy_from_slice(&s4_len_143.to_be_bytes());
        s4_143[4] = 4;
        s4_143[7..9].copy_from_slice(&143u16.to_be_bytes());
        s4_143[22..24].copy_from_slice(&42u16.to_be_bytes());
        s4_143[24..26].copy_from_slice(&99u16.to_be_bytes());
        s4_143[40] = 1;
        s4_143[53..57].copy_from_slice(&512u32.to_be_bytes());
        s4_143[57..61].copy_from_slice(&1024u32.to_be_bytes());
        let mut f143 = Grib2Fields::default();
        let parsed_143 = parse_grib2_pdt_full(143, &s4_143[9..], s4_143.len(), 0, &mut f143);
        assert_eq!(parsed_143.number, Some(512));
        assert_eq!(parsed_143.total_number, Some(1024));
        assert!(f143.extra_ints.contains(&("randomFieldNumber".into(), 42)));

        // Unsupported PDT fallback diagnostic counter
        reset_unsupported_pdt_fallback_count();
        let mut f_unk = Grib2Fields::default();
        let _ = parse_grib2_pdt_full(9999, &[0u8; 16], 25, 0, &mut f_unk);
        assert!(unsupported_pdt_fallback_count() >= 1);
        assert_eq!(last_unsupported_pdt(), Some(9999));

        // PDT 4.141 / 4.142 minimum body length includes 2 mandatory wave_spectra_list bytes
        let mut s4_141_trunc = vec![0u8; 37];
        s4_141_trunc[0..4].copy_from_slice(&37u32.to_be_bytes());
        s4_141_trunc[4] = 4;
        s4_141_trunc[7..9].copy_from_slice(&141u16.to_be_bytes());
        assert_eq!(
            compute_grib2_pdt_layout(&s4_141_trunc)
                .unwrap()
                .min_body_len,
            39
        );
        let mut s4_141_full = vec![0u8; 39];
        s4_141_full[0..4].copy_from_slice(&39u32.to_be_bytes());
        s4_141_full[4] = 4;
        s4_141_full[7..9].copy_from_slice(&141u16.to_be_bytes());
        s4_141_full[30..32].copy_from_slice(&2025u16.to_be_bytes());
        s4_141_full[32] = 6;
        s4_141_full[33] = 15;
        let mut f141 = Grib2Fields::default();
        let p141 = parse_grib2_pdt_full(141, &s4_141_full[9..], s4_141_full.len(), 0, &mut f141);
        assert!(matches!(
            p141.specialized,
            Some(SpecializedPdtInfo::Reforecast(ref rf)) if rf.year_of_model_version == 2025
        ));
    }
}
