//! GRIB2 Section 0, 1, 3, 4, and 8 builders.

use gribx_registry::time::{add_seconds_to_datetime, grib2_unit_to_seconds};

use crate::encode::common::{compute_latlon_increments, default_gaussian_lon_last};
use crate::encode::packing::{encode_signed1, encode_signed4};
use crate::error::EncodeError;
use crate::grid::gaussian_latitudes;
pub use crate::grids_ext::{
    build_cross_section_section3, build_extended_section3, build_hovmoller_section3,
    build_time_section_section3, CrossSectionGrid, ExtendedGridSpec, HovmollerGrid,
    TimeSectionGrid,
};
use crate::pdt_ext::{ExtendedPdtSpec, WavePeriodRangePdtInfo, WaveSpectraPdtInfo};
pub use crate::projections::{
    build_projection_section3, AlbersGrid, EarthShape, LambertAzimuthalEqualAreaGrid,
    ProjectionGrid, ScanningMode, SpaceViewGrid, TransverseMercatorGrid,
};

#[derive(Debug, Clone)]
pub enum GridSpec {
    RegularLl {
        ni: u32,
        nj: u32,
        lat_first: f64,
        lat_last: f64,
        lon_first: f64,
        lon_last: f64,
        di: Option<f64>,
        dj: Option<f64>,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    RotatedLl {
        ni: u32,
        nj: u32,
        lat_first: f64,
        lat_last: f64,
        lon_first: f64,
        lon_last: f64,
        di: Option<f64>,
        dj: Option<f64>,
        lat_south_pole: f64,
        lon_south_pole: f64,
        angle_of_rotation: f64,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    RegularGg {
        ni: u32,
        nj: u32,
        n: u32,
        lat_first: Option<f64>,
        lat_last: Option<f64>,
        lon_first: f64,
        lon_last: Option<f64>,
        di: Option<f64>,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    ReducedGg {
        n: u32,
        pl: Vec<u16>,
        lat_first: Option<f64>,
        lat_last: Option<f64>,
        lon_first: f64,
        lon_last: Option<f64>,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    Mercator {
        ni: u32,
        nj: u32,
        lat_first: f64,
        lon_first: f64,
        lat_last: f64,
        lon_last: f64,
        lad: f64,
        orientation_of_grid: f64,
        dx_metres: f64,
        dy_metres: f64,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    PolarStereographic {
        nx: u32,
        ny: u32,
        lat_first: f64,
        lon_first: f64,
        lad: f64,
        lov: f64,
        dx_metres: f64,
        dy_metres: f64,
        south_pole_on_plane: bool,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    Lambert {
        nx: u32,
        ny: u32,
        lat_first: f64,
        lon_first: f64,
        lad: f64,
        lov: f64,
        dx_metres: f64,
        dy_metres: f64,
        latin1: f64,
        latin2: f64,
        lat_south_pole: f64,
        lon_south_pole: f64,
        south_pole_on_plane: bool,
        i_scans_negatively: bool,
        j_scans_positively: bool,
        j_points_are_consecutive: bool,
        alternative_row_scanning: bool,
        uv_relative_to_grid: bool,
    },
    SphericalHarmonics {
        j: u32,
        k: u32,
        m: u32,
    },
    Healpix {
        nside: u32,
        ordering_convention: u8,
        lon_first: f64,
        grid_point_position: u8,
        scanning_mode: u8,
        uv_relative_to_grid: bool,
    },
    Projection(Box<ProjectionGrid>),
}

impl GridSpec {
    /// Construct a template-free GDT `3.140` (`lambert_azimuthal_equal_area`) [`GridSpec`].
    pub fn laea(grid: LambertAzimuthalEqualAreaGrid) -> Self {
        Self::Projection(Box::new(ProjectionGrid::Laea(grid)))
    }

    /// Construct a template-free GDT `3.31` (`albers`) [`GridSpec`].
    pub fn albers(grid: AlbersGrid) -> Self {
        Self::Projection(Box::new(ProjectionGrid::Albers(grid)))
    }

    /// Construct a template-free GDT `3.90` (`space_view`) [`GridSpec`].
    pub fn space_view(grid: SpaceViewGrid) -> Self {
        Self::Projection(Box::new(ProjectionGrid::SpaceView(grid)))
    }

    /// Construct a template-free GDT `3.12` (`transverse_mercator`) [`GridSpec`].
    pub fn transverse_mercator(grid: TransverseMercatorGrid) -> Self {
        Self::Projection(Box::new(ProjectionGrid::TransverseMercator(grid)))
    }

    pub fn expected_points(&self) -> Result<(usize, Option<u32>, Option<u32>), EncodeError> {
        let checked_mul = |a: u32, b: u32| -> Result<usize, EncodeError> {
            (a as usize)
                .checked_mul(b as usize)
                .ok_or_else(|| EncodeError::InvalidParameter {
                    msg: format!("grid dimensions {a}x{b} overflow usize"),
                })
        };
        match self {
            Self::RegularLl { ni, nj, .. } | Self::RotatedLl { ni, nj, .. } => {
                Ok((checked_mul(*ni, *nj)?, Some(*ni), Some(*nj)))
            }
            Self::RegularGg { ni, nj, .. } => Ok((checked_mul(*ni, *nj)?, Some(*ni), Some(*nj))),
            Self::ReducedGg { pl, .. } => {
                let total: usize = pl.iter().map(|&v| v as usize).sum();
                Ok((total, None, Some(pl.len() as u32)))
            }
            Self::Mercator { ni, nj, .. } => Ok((checked_mul(*ni, *nj)?, Some(*ni), Some(*nj))),
            Self::PolarStereographic { nx, ny, .. } | Self::Lambert { nx, ny, .. } => {
                Ok((checked_mul(*nx, *ny)?, Some(*nx), Some(*ny)))
            }
            Self::SphericalHarmonics { j, k, m } => {
                let total = spectral_point_count(*j, *k, *m);
                Ok((total, None, None))
            }
            Self::Healpix { nside, .. } => {
                let total = (*nside as usize)
                    .checked_mul(*nside as usize)
                    .and_then(|v| v.checked_mul(12))
                    .ok_or_else(|| EncodeError::InvalidParameter {
                        msg: format!("HEALPix nside={nside} overflows usize"),
                    })?;
                Ok((total, None, None))
            }
            Self::Projection(proj) => match proj.as_ref() {
                ProjectionGrid::Laea(g) => Ok((checked_mul(g.nx, g.ny)?, Some(g.nx), Some(g.ny))),
                ProjectionGrid::Albers(g) => Ok((checked_mul(g.nx, g.ny)?, Some(g.nx), Some(g.ny))),
                ProjectionGrid::SpaceView(g) => {
                    Ok((checked_mul(g.nx, g.ny)?, Some(g.nx), Some(g.ny)))
                }
                ProjectionGrid::TransverseMercator(g) => {
                    Ok((checked_mul(g.ni, g.nj)?, Some(g.ni), Some(g.nj)))
                }
                ProjectionGrid::Unstructured(g) => Ok((g.number_of_points as usize, None, None)),
                ProjectionGrid::StretchedRotated(g) => {
                    if let Some(ref pl) = g.pl {
                        let total: usize = pl.iter().map(|&v| v as usize).sum();
                        Ok((total, None, Some(g.nj)))
                    } else {
                        let ni = g.ni.ok_or_else(|| EncodeError::InvalidParameter {
                            msg: "regular stretched/rotated grid requires ni".to_string(),
                        })?;
                        Ok((checked_mul(ni, g.nj)?, Some(ni), Some(g.nj)))
                    }
                }
            },
        }
    }
}

#[inline]
fn spectral_point_count(j: u32, k: u32, m: u32) -> usize {
    if j == k && j == m {
        ((j as usize) + 1) * ((j as usize) + 2)
    } else {
        let mut pairs = 0usize;
        for mm in 0..=(m as usize) {
            let n_max = (k as usize).min((j as usize) + mm);
            if n_max >= mm {
                pairs += n_max - mm + 1;
            }
        }
        pairs * 2
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnsembleSpec {
    pub type_of_ensemble_forecast: u8,
    pub perturbation_number: u8,
    pub number_of_forecasts_in_ensemble: u8,
}

#[derive(Debug, Clone, Copy)]
pub struct StatisticalSpec {
    pub type_of_statistical_processing: u8,
    pub end_step: i64,
    pub type_of_time_increment: u8,
}

/// Explicit validation bounds for 2D ocean wave spectra templates (`4.99`..=`4.102`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaveSpectraLimits {
    pub min_direction_count: u16,
    pub max_direction_count: u16,
    pub min_frequency_count: u16,
    pub max_frequency_count: u16,
    pub min_scale_factor: i8,
    pub max_scale_factor: i8,
    pub max_sequence_params: u8,
    pub require_one_based_indices: bool,
}

impl Default for WaveSpectraLimits {
    fn default() -> Self {
        Self {
            min_direction_count: 1,
            max_direction_count: u16::MAX,
            min_frequency_count: 1,
            max_frequency_count: u16::MAX,
            min_scale_factor: -126,
            max_scale_factor: 127,
            max_sequence_params: u8::MAX,
            require_one_based_indices: true,
        }
    }
}

/// Explicit scaling parameters for encoding floating-point wave direction/frequency bins
/// into GRIB2 `(scaleFactor, scaledValues)` lists (`4.99` / `4.100`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaveBinEncodingConfig {
    pub direction_scale_factor: Option<i8>,
    pub frequency_scale_factor: Option<i8>,
    pub max_auto_scale_factor: i8,
    pub precision_tol: f64,
}

impl Default for WaveBinEncodingConfig {
    fn default() -> Self {
        Self {
            direction_scale_factor: None,
            frequency_scale_factor: None,
            max_auto_scale_factor: 6,
            precision_tol: 1e-6,
        }
    }
}

/// Definition of direction & frequency bins in 2D wave spectra PDTs (`4.99`..=`4.102`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WaveSpectraMode {
    /// PDT `4.99` (deterministic) / `4.100` (ensemble): explicit scaled direction/frequency arrays.
    ExplicitList {
        scale_factor_of_directions: i8,
        scaled_directions: Vec<u32>,
        scale_factor_of_frequencies: i8,
        scaled_frequencies: Vec<u32>,
    },
    /// PDT `4.101` (deterministic) / `4.102` (ensemble): formula-defined direction/frequency sequences.
    Formula {
        type_of_direction_sequence: u8,
        direction_sequence_params: Vec<(i8, i32)>,
        type_of_frequency_sequence: u8,
        frequency_sequence_params: Vec<(i8, i32)>,
    },
}

/// Typed Section 4 specification for 2D ocean wave spectra PDTs (`4.99`..=`4.102`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveSpectraSpec {
    pub direction_number: u16,
    pub number_of_directions: u16,
    pub frequency_number: u16,
    pub number_of_frequencies: u16,
    pub mode: WaveSpectraMode,
    pub ensemble: Option<EnsembleSpec>,
}

/// Reject WMO-reserved PDT `4.52` cleanly with an actionable diagnostic pointing to `4.99`..=`4.104`.
pub fn reject_reserved_pdt(pdt: u16) -> Result<(), EncodeError> {
    if pdt == 52 {
        return Err(EncodeError::InvalidParameter {
            msg: "GRIB2 PDT 4.52 is Reserved in WMO Code Table 4.0 and has no ecCodes template; use PDT 4.99 (explicit list), 4.100 (explicit list + ensemble), 4.101 (formula), 4.102 (formula + ensemble), or 4.103/4.104 (wave period range)".to_string(),
        });
    }
    Ok(())
}

fn encode_u32_bin_slice(
    values: &[f64],
    explicit_sf: Option<i8>,
    max_auto_sf: i8,
    precision_tol: f64,
    label: &str,
) -> Result<(i8, Vec<u32>), EncodeError> {
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() || v < 0.0 {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "{label}[{idx}]={v} must be finite and non-negative for unsigned GRIB2 scaling"
                ),
            });
        }
    }
    if values.is_empty() {
        let sf = explicit_sf.unwrap_or(0);
        let _ = encode_signed1(sf as i64)?;
        return Ok((sf, Vec::new()));
    }
    if let Some(sf) = explicit_sf {
        let _ = encode_signed1(sf as i64)?;
        let factor = 10.0_f64.powi(sf as i32);
        let mut out = Vec::with_capacity(values.len());
        for (idx, &v) in values.iter().enumerate() {
            let scaled = (v * factor).round();
            if !scaled.is_finite() || scaled < 0.0 || scaled > (u32::MAX as f64) {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "{label}[{idx}]={v} with scaleFactor={sf} overflows unsigned 32-bit GRIB2 integer"
                    ),
                });
            }
            out.push(scaled as u32);
        }
        return Ok((sf, out));
    }

    let max_sf = max_auto_sf.max(0);
    let mut best_sf: Option<i8> = None;
    for sf in 0..=max_sf {
        let factor = 10.0_f64.powi(sf as i32);
        let mut all_fit = true;
        let mut all_exact = true;
        for &v in values {
            let s = v * factor;
            if !s.is_finite() || s > (u32::MAX as f64) {
                all_fit = false;
                break;
            }
            if (s - s.round()).abs() > precision_tol * s.abs().max(1.0) {
                all_exact = false;
            }
        }
        if !all_fit {
            break;
        }
        best_sf = Some(sf);
        if all_exact {
            break;
        }
    }
    let sf = best_sf.ok_or_else(|| EncodeError::InvalidParameter {
        msg: format!("{label} values overflow unsigned 32-bit GRIB2 scaling"),
    })?;
    encode_u32_bin_slice(values, Some(sf), max_auto_sf, precision_tol, label)
}

impl WaveSpectraSpec {
    /// Construct an explicit-list wave spectra spec (`4.99`/`4.100`) from floating-point
    /// direction (degrees) and frequency (Hz) bin definitions.
    pub fn from_float_bins(
        direction_number: u16,
        directions_deg: &[f64],
        frequency_number: u16,
        frequencies_hz: &[f64],
        ensemble: Option<EnsembleSpec>,
        bin_cfg: WaveBinEncodingConfig,
        limits: &WaveSpectraLimits,
    ) -> Result<Self, EncodeError> {
        let number_of_directions =
            u16::try_from(directions_deg.len()).map_err(|_| EncodeError::InvalidParameter {
                msg: format!(
                    "directions length {} exceeds u16::MAX",
                    directions_deg.len()
                ),
            })?;
        let number_of_frequencies =
            u16::try_from(frequencies_hz.len()).map_err(|_| EncodeError::InvalidParameter {
                msg: format!(
                    "frequencies length {} exceeds u16::MAX",
                    frequencies_hz.len()
                ),
            })?;
        let (sf_dir, scaled_directions) = encode_u32_bin_slice(
            directions_deg,
            bin_cfg.direction_scale_factor,
            bin_cfg.max_auto_scale_factor,
            bin_cfg.precision_tol,
            "waveDirections",
        )?;
        let (sf_freq, scaled_frequencies) = encode_u32_bin_slice(
            frequencies_hz,
            bin_cfg.frequency_scale_factor,
            bin_cfg.max_auto_scale_factor,
            bin_cfg.precision_tol,
            "waveFrequencies",
        )?;
        let spec = Self {
            direction_number,
            number_of_directions,
            frequency_number,
            number_of_frequencies,
            mode: WaveSpectraMode::ExplicitList {
                scale_factor_of_directions: sf_dir,
                scaled_directions,
                scale_factor_of_frequencies: sf_freq,
                scaled_frequencies,
            },
            ensemble,
        };
        spec.validate(limits)?;
        Ok(spec)
    }

    /// Project this spec into the symmetric parser struct [`WaveSpectraPdtInfo`].
    pub fn to_pdt_info(&self, has_spec_ensemble: bool) -> WaveSpectraPdtInfo {
        let is_ens = self.ensemble.is_some() || has_spec_ensemble;
        let pdt = match (&self.mode, is_ens) {
            (WaveSpectraMode::ExplicitList { .. }, false) => 99,
            (WaveSpectraMode::ExplicitList { .. }, true) => 100,
            (WaveSpectraMode::Formula { .. }, false) => 101,
            (WaveSpectraMode::Formula { .. }, true) => 102,
        };
        match &self.mode {
            WaveSpectraMode::ExplicitList {
                scale_factor_of_directions,
                scaled_directions,
                scale_factor_of_frequencies,
                scaled_frequencies,
            } => WaveSpectraPdtInfo {
                pdt,
                direction_number: self.direction_number,
                number_of_directions: self.number_of_directions,
                frequency_number: self.frequency_number,
                number_of_frequencies: self.number_of_frequencies,
                scale_factor_of_directions: Some(*scale_factor_of_directions),
                scaled_directions: scaled_directions.clone(),
                directions: crate::pdt_ext::scale_u32_axis(
                    *scale_factor_of_directions,
                    scaled_directions,
                ),
                scale_factor_of_frequencies: Some(*scale_factor_of_frequencies),
                scaled_frequencies: scaled_frequencies.clone(),
                frequencies: crate::pdt_ext::scale_u32_axis(
                    *scale_factor_of_frequencies,
                    scaled_frequencies,
                ),
                type_of_direction_sequence: None,
                direction_sequence_params: Vec::new(),
                type_of_frequency_sequence: None,
                frequency_sequence_params: Vec::new(),
            },
            WaveSpectraMode::Formula {
                type_of_direction_sequence,
                direction_sequence_params,
                type_of_frequency_sequence,
                frequency_sequence_params,
            } => WaveSpectraPdtInfo {
                pdt,
                direction_number: self.direction_number,
                number_of_directions: self.number_of_directions,
                frequency_number: self.frequency_number,
                number_of_frequencies: self.number_of_frequencies,
                scale_factor_of_directions: None,
                scaled_directions: Vec::new(),
                directions: Vec::new(),
                scale_factor_of_frequencies: None,
                scaled_frequencies: Vec::new(),
                frequencies: Vec::new(),
                type_of_direction_sequence: Some(*type_of_direction_sequence),
                direction_sequence_params: direction_sequence_params.clone(),
                type_of_frequency_sequence: Some(*type_of_frequency_sequence),
                frequency_sequence_params: frequency_sequence_params.clone(),
            },
        }
    }

    /// Validate direction/frequency counts, 1-based bin indices, scale factors, and list bounds.
    pub fn validate(&self, limits: &WaveSpectraLimits) -> Result<(), EncodeError> {
        if self.number_of_directions < limits.min_direction_count
            || self.number_of_directions > limits.max_direction_count
        {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "numberOfWaveDirections={} out of bounds {}..={}",
                    self.number_of_directions,
                    limits.min_direction_count,
                    limits.max_direction_count
                ),
            });
        }
        if self.number_of_frequencies < limits.min_frequency_count
            || self.number_of_frequencies > limits.max_frequency_count
        {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "numberOfWaveFrequencies={} out of bounds {}..={}",
                    self.number_of_frequencies,
                    limits.min_frequency_count,
                    limits.max_frequency_count
                ),
            });
        }
        if limits.require_one_based_indices {
            if self.number_of_directions > 0
                && (self.direction_number == 0 || self.direction_number > self.number_of_directions)
            {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "waveDirectionNumber={} out of 1..={} range",
                        self.direction_number, self.number_of_directions
                    ),
                });
            }
            if self.number_of_frequencies > 0
                && (self.frequency_number == 0
                    || self.frequency_number > self.number_of_frequencies)
            {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "waveFrequencyNumber={} out of 1..={} range",
                        self.frequency_number, self.number_of_frequencies
                    ),
                });
            }
        }
        match &self.mode {
            WaveSpectraMode::ExplicitList {
                scale_factor_of_directions,
                scaled_directions,
                scale_factor_of_frequencies,
                scaled_frequencies,
            } => {
                if *scale_factor_of_directions < limits.min_scale_factor
                    || *scale_factor_of_directions > limits.max_scale_factor
                {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!(
                            "scaleFactorOfWaveDirections={} out of {}..={}",
                            scale_factor_of_directions,
                            limits.min_scale_factor,
                            limits.max_scale_factor
                        ),
                    });
                }
                if *scale_factor_of_frequencies < limits.min_scale_factor
                    || *scale_factor_of_frequencies > limits.max_scale_factor
                {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!(
                            "scaleFactorOfWaveFrequencies={} out of {}..={}",
                            scale_factor_of_frequencies,
                            limits.min_scale_factor,
                            limits.max_scale_factor
                        ),
                    });
                }
                let _ = encode_signed1(*scale_factor_of_directions as i64)?;
                let _ = encode_signed1(*scale_factor_of_frequencies as i64)?;
                if scaled_directions.len() != self.number_of_directions as usize {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!(
                            "scaledValuesOfWaveDirections length {} != numberOfWaveDirections {}; refusing to silently truncate or pad",
                            scaled_directions.len(),
                            self.number_of_directions
                        ),
                    });
                }
                if scaled_frequencies.len() != self.number_of_frequencies as usize {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!(
                            "scaledValuesOfWaveFrequencies length {} != numberOfWaveFrequencies {}; refusing to silently truncate or pad",
                            scaled_frequencies.len(),
                            self.number_of_frequencies
                        ),
                    });
                }
            }
            WaveSpectraMode::Formula {
                direction_sequence_params,
                frequency_sequence_params,
                ..
            } => {
                if direction_sequence_params.len() > limits.max_sequence_params as usize {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!(
                            "direction sequence parameters length {} exceeds max {}",
                            direction_sequence_params.len(),
                            limits.max_sequence_params
                        ),
                    });
                }
                if frequency_sequence_params.len() > limits.max_sequence_params as usize {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!(
                            "frequency sequence parameters length {} exceeds max {}",
                            frequency_sequence_params.len(),
                            limits.max_sequence_params
                        ),
                    });
                }
                for &(sf, sv) in direction_sequence_params
                    .iter()
                    .chain(frequency_sequence_params.iter())
                {
                    if sf < limits.min_scale_factor || sf > limits.max_scale_factor {
                        return Err(EncodeError::InvalidParameter {
                            msg: format!(
                                "wave sequence scale factor {} out of {}..={}",
                                sf, limits.min_scale_factor, limits.max_scale_factor
                            ),
                        });
                    }
                    let _ = encode_signed1(sf as i64)?;
                    let _ = encode_signed4(sv as i64)?;
                }
            }
        }
        Ok(())
    }
}

/// Typed Section 4 specification for wave period-range PDTs (`4.103`, `4.104`).
#[derive(Debug, Clone, PartialEq)]
pub struct WavePeriodRangeSpec {
    pub type_of_wave_period_interval: u8,
    pub lower_wave_period_limit: Option<f64>,
    pub upper_wave_period_limit: Option<f64>,
    pub max_auto_scale_factor: i8,
    pub precision_tol: f64,
    pub ensemble: Option<EnsembleSpec>,
}

impl Default for WavePeriodRangeSpec {
    fn default() -> Self {
        Self {
            type_of_wave_period_interval: 2,
            lower_wave_period_limit: None,
            upper_wave_period_limit: None,
            max_auto_scale_factor: 6,
            precision_tol: 1e-6,
            ensemble: None,
        }
    }
}

impl WavePeriodRangeSpec {
    /// Project this spec into the symmetric parser struct [`WavePeriodRangePdtInfo`].
    pub fn to_pdt_info(&self, has_spec_ensemble: bool) -> WavePeriodRangePdtInfo {
        let pdt = if self.ensemble.is_some() || has_spec_ensemble {
            104
        } else {
            103
        };
        WavePeriodRangePdtInfo {
            pdt,
            type_of_wave_period_interval: self.type_of_wave_period_interval,
            lower_wave_period_limit: self.lower_wave_period_limit,
            upper_wave_period_limit: self.upper_wave_period_limit,
        }
    }
}

/// Explicit validation policy for Section `3.1000`..`3.1200` cross-section / Hovmoller / time-section grids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionGridValidationConfig {
    pub require_nonzero_dims: bool,
    pub validate_lat_bounds: bool,
    pub validate_calendar: bool,
}

impl Default for SectionGridValidationConfig {
    fn default() -> Self {
        Self {
            require_nonzero_dims: true,
            validate_lat_bounds: true,
            validate_calendar: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Grib2EncodeSpec {
    pub discipline: u8,
    pub centre: u16,
    pub sub_centre: u16,
    pub tables_version: u8,
    pub local_tables_version: u8,
    pub significance_of_reference_time: u8,
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub production_status: u8,
    pub type_of_processed_data: u8,
    pub shape_of_the_earth: u8,
    pub earth_radius_metres: Option<f64>,
    pub earth_major_axis_metres: Option<f64>,
    pub earth_minor_axis_metres: Option<f64>,
    pub grid: GridSpec,
    pub parameter_category: u8,
    pub parameter_number: u8,
    pub type_of_generating_process: u8,
    pub background_process: u8,
    pub generating_process_identifier: u8,
    pub indicator_of_unit_of_time_range: u8,
    pub forecast_time: i64,
    pub type_of_first_fixed_surface: u8,
    pub scale_factor_of_first_fixed_surface: Option<i8>,
    pub scaled_value_of_first_fixed_surface: Option<u32>,
    pub type_of_second_fixed_surface: u8,
    pub scale_factor_of_second_fixed_surface: Option<i8>,
    pub scaled_value_of_second_fixed_surface: Option<u32>,
    pub ensemble: Option<EnsembleSpec>,
    pub statistical: Option<StatisticalSpec>,
    pub extended_pdt: Option<ExtendedPdtSpec>,
    pub extended_grid: Option<ExtendedGridSpec>,
    pub wave_spectra: Option<WaveSpectraSpec>,
    pub wave_period_range: Option<WavePeriodRangeSpec>,
    pub pv: Vec<f32>,
    pub gen_vert_height_coords: Option<crate::grid::GenVertHeightCoords>,
}

impl Default for Grib2EncodeSpec {
    fn default() -> Self {
        Self {
            discipline: 0,
            centre: 98,
            sub_centre: 0,
            tables_version: 31,
            local_tables_version: 0,
            significance_of_reference_time: 1,
            year: 2024,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
            production_status: 0,
            type_of_processed_data: 1,
            shape_of_the_earth: 6,
            earth_radius_metres: None,
            earth_major_axis_metres: None,
            earth_minor_axis_metres: None,
            grid: GridSpec::RegularLl {
                ni: 1,
                nj: 1,
                lat_first: 0.0,
                lat_last: 0.0,
                lon_first: 0.0,
                lon_last: 0.0,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            parameter_category: 0,
            parameter_number: 0,
            type_of_generating_process: 2,
            background_process: 255,
            generating_process_identifier: 0,
            indicator_of_unit_of_time_range: 1,
            forecast_time: 0,
            type_of_first_fixed_surface: 1,
            scale_factor_of_first_fixed_surface: None,
            scaled_value_of_first_fixed_surface: None,
            type_of_second_fixed_surface: 255,
            scale_factor_of_second_fixed_surface: None,
            scaled_value_of_second_fixed_surface: None,
            ensemble: None,
            statistical: None,
            extended_pdt: None,
            extended_grid: None,
            wave_spectra: None,
            wave_period_range: None,
            pv: Vec::new(),
            gen_vert_height_coords: None,
        }
    }
}

impl Grib2EncodeSpec {
    /// Byte length of the trailing vertical coordinate block (`4 * NV` bytes).
    #[inline]
    pub fn vertical_tail_len_bytes(&self) -> usize {
        if self.type_of_first_fixed_surface == 150 {
            24
        } else {
            self.pv.len() * 4
        }
    }
}

/// Resolve Section 4 `NV` count for either generalized vertical height coordinates (`surface == 150`)
/// or standard `pv` coefficient arrays.
pub(crate) fn sec4_vertical_tail_nv(spec: &Grib2EncodeSpec) -> Result<u16, EncodeError> {
    if spec.type_of_first_fixed_surface == 150 {
        if !spec.pv.is_empty() {
            return Err(EncodeError::InvalidParameter {
                msg: "pv cannot be combined with typeOfFirstFixedSurface == 150 (PVPresent=0)"
                    .to_string(),
            });
        }
        return Ok(6);
    }
    if spec.gen_vert_height_coords.is_some() {
        return Err(EncodeError::InvalidParameter {
            msg: "gen_vert_height_coords requires typeOfFirstFixedSurface == 150".to_string(),
        });
    }
    u16::try_from(spec.pv.len()).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("pv length {} exceeds u16::MAX", spec.pv.len()),
    })
}

/// Write the `4 * NV` Section 4 vertical tail bytes (`nlev`/`numberOfVGridUsed`/`uuidOfVGrid`
/// for `typeOfFirstFixedSurface == 150`, or `pv` `f32` coefficients otherwise).
pub(crate) fn write_sec4_vertical_tail(dst: &mut [u8], spec: &Grib2EncodeSpec) {
    if spec.type_of_first_fixed_surface == 150 {
        let gv = spec
            .gen_vert_height_coords
            .unwrap_or(crate::grid::GenVertHeightCoords {
                nlev: 0.0,
                number_of_vgrid_used: 0.0,
                uuid_of_vgrid: [0u8; 16],
            });
        dst[0..4].copy_from_slice(&(gv.nlev as f32).to_be_bytes());
        dst[4..8].copy_from_slice(&(gv.number_of_vgrid_used as f32).to_be_bytes());
        dst[8..24].copy_from_slice(&gv.uuid_of_vgrid);
        return;
    }
    for (idx, &pv_val) in spec.pv.iter().enumerate() {
        let off = idx * 4;
        dst[off..off + 4].copy_from_slice(&pv_val.to_be_bytes());
    }
}

/// Map `stepType` string (`"accum"`, `"avg"`, `"max"`, `"min"`, etc.) to WMO Code Table 4.10.
pub fn step_type_to_stat_proc(step_type: &str) -> Option<u8> {
    match step_type {
        "avg" => Some(0),
        "accum" => Some(1),
        "max" => Some(2),
        "min" => Some(3),
        "diff" => Some(4),
        "rms" => Some(5),
        "sd" => Some(6),
        "cov" => Some(7),
        "sdiff" => Some(8),
        "ratio" => Some(9),
        "stdanom" => Some(10),
        "sum" => Some(11),
        _ => None,
    }
}

/// Return `true` when a GRIB2 fixed surface type carries no numeric level value
/// (e.g. `surface`, `cloudBase`, `cloudTop`, `isothermZero`, `maxWind`, `tropopause`,
/// `nominalTop`, `atmosphere`, `meanSea`, `missing`).
#[inline]
pub fn is_valueless_grib2_surface(surface_type: u8) -> bool {
    matches!(surface_type, 1 | 2 | 3 | 4 | 6 | 7 | 8 | 10 | 101 | 255)
}

/// Classification of a GRIB2 `typeOfLevel` string for fixed-surface encoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Grib2LevelSurfaceKind {
    /// Single fixed surface (`typeOfSecondFixedSurface = 255`).
    Single { surface: u8, multiplier: f64 },
    /// Dual fixed-surface layer (`type1 == type2 == surface`) with `topLevel`/`bottomLevel`.
    Layer { surface: u8, multiplier: f64 },
    /// Dual valueless fixed surfaces (`first`, `second`) with missing scale factors/values.
    DualValueless { first: u8, second: u8 },
}

/// Classify a GRIB2 `typeOfLevel` string for single-surface, layer, or dual-valueless encoding.
#[inline]
pub fn classify_grib2_type_of_level(type_of_level: &str) -> Option<Grib2LevelSurfaceKind> {
    if let Some((surface, multiplier)) =
        gribx_registry::loader::type_of_level_to_grib2_surface(type_of_level)
    {
        return Some(Grib2LevelSurfaceKind::Single {
            surface,
            multiplier,
        });
    }
    if let Some((surface, multiplier)) =
        crate::pdt_ext::layer_type_of_level_to_grib2_surface(type_of_level)
    {
        return Some(Grib2LevelSurfaceKind::Layer {
            surface,
            multiplier,
        });
    }
    if let Some((first, second)) =
        gribx_registry::loader::dual_valueless_grib2_surfaces(type_of_level)
    {
        return Some(Grib2LevelSurfaceKind::DualValueless { first, second });
    }
    None
}

/// Encode a floating-point level value into WMO `(scaleFactor, scaledValue)`.
pub fn encode_surface_level(
    level_si: f64,
    surface_type: u8,
    production_status: u8,
) -> Result<(Option<i8>, Option<u32>), EncodeError> {
    if !level_si.is_finite() || level_si < 0.0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("level value {level_si} must be finite and non-negative"),
        });
    }
    if level_si == 0.0 && is_valueless_grib2_surface(surface_type) {
        return Ok((None, None));
    }
    let pv_shift: i8 = if surface_type == 109 {
        if production_status == 4 || production_status == 5 {
            6
        } else {
            9
        }
    } else {
        0
    };
    if level_si == 0.0 {
        return Ok((Some(pv_shift), Some(0)));
    }
    let mut best_sf: i8 = 0;
    for sf in 0..=6i8 {
        let scaled = level_si * 10.0_f64.powi(sf as i32);
        if scaled > (u32::MAX as f64) {
            break;
        }
        best_sf = sf;
        if (scaled - scaled.round()).abs() <= 1e-6 * scaled.max(1.0) {
            break;
        }
    }
    let scaled_val = (level_si * 10.0_f64.powi(best_sf as i32)).round();
    if scaled_val > (u32::MAX as f64) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("level value {level_si} overflows GRIB2 u32 scaledValue"),
        });
    }
    Ok((Some(best_sf + pv_shift), Some(scaled_val as u32)))
}

#[inline]
fn pack_scan_flags(i_neg: bool, j_pos: bool, j_consec: bool, alt_row: bool) -> u8 {
    (u8::from(i_neg) << 7)
        | (u8::from(j_pos) << 6)
        | (u8::from(j_consec) << 5)
        | (u8::from(alt_row) << 4)
}

#[inline]
fn lat_micro_i64(deg: f64) -> Result<i64, EncodeError> {
    if !deg.is_finite() || !(-90.0..=90.0).contains(&deg) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("latitude {deg} out of [-90, 90] degrees"),
        });
    }
    Ok((deg * 1_000_000.0).round() as i64)
}

fn write_earth_shape(sec3: &mut [u8], spec: &Grib2EncodeSpec) -> Result<(), EncodeError> {
    let earth = EarthShape::from_parts(
        spec.shape_of_the_earth,
        spec.earth_radius_metres,
        spec.earth_major_axis_metres,
        spec.earth_minor_axis_metres,
    )?;
    crate::projections::write_earth_shape(sec3, &earth)
}

pub fn build_section0(discipline: u8, total_len: u64) -> [u8; 16] {
    let mut s0 = [0u8; 16];
    s0[0..4].copy_from_slice(b"GRIB");
    s0[6] = discipline;
    s0[7] = 2;
    s0[8..16].copy_from_slice(&total_len.to_be_bytes());
    s0
}

pub fn build_section1(spec: &Grib2EncodeSpec) -> Vec<u8> {
    let mut s1 = vec![0u8; 21];
    s1[0..4].copy_from_slice(&21u32.to_be_bytes());
    s1[4] = 1;
    s1[5..7].copy_from_slice(&spec.centre.to_be_bytes());
    s1[7..9].copy_from_slice(&spec.sub_centre.to_be_bytes());
    s1[9] = spec.tables_version;
    s1[10] = spec.local_tables_version;
    s1[11] = spec.significance_of_reference_time;
    s1[12..14].copy_from_slice(&spec.year.to_be_bytes());
    s1[14] = spec.month;
    s1[15] = spec.day;
    s1[16] = spec.hour;
    s1[17] = spec.minute;
    s1[18] = spec.second;
    s1[19] = spec.production_status;
    s1[20] = spec.type_of_processed_data;
    s1
}

#[expect(
    clippy::too_many_arguments,
    reason = "constructs GRIB2 Section 3 lat/lon header directly from WMO GDT geometry, bounds, increments, and scan flags"
)]
fn build_latlon_section3_base(
    sec_len: usize,
    gdt: u16,
    n_pts_u32: u32,
    spec: &Grib2EncodeSpec,
    ni: u32,
    nj: u32,
    lat_first: f64,
    lat_last: f64,
    lon_first: f64,
    lon_last: f64,
    di: Option<f64>,
    dj: Option<f64>,
    i_scans_negatively: bool,
    j_scans_positively: bool,
    j_points_are_consecutive: bool,
    alternative_row_scanning: bool,
    uv_relative_to_grid: bool,
) -> Result<Vec<u8>, EncodeError> {
    let mut s3 = vec![0u8; sec_len];
    s3[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
    s3[4] = 3;
    s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
    s3[12..14].copy_from_slice(&gdt.to_be_bytes());
    write_earth_shape(&mut s3, spec)?;
    let (di_v, dj_v) = compute_latlon_increments(
        ni,
        nj,
        lat_first,
        lat_last,
        lon_first,
        lon_last,
        di,
        dj,
        i_scans_negatively,
    );
    let res_flags = 0x30 | (u8::from(uv_relative_to_grid) << 3);
    let scan = pack_scan_flags(
        i_scans_negatively,
        j_scans_positively,
        j_points_are_consecutive,
        alternative_row_scanning,
    );
    write_latlon_common(
        &mut s3,
        ni,
        nj,
        lat_first,
        lon_first,
        lat_last,
        lon_last,
        res_flags,
        (di_v * 1_000_000.0).round() as u32,
        (dj_v * 1_000_000.0).round() as u32,
        scan,
    )?;
    Ok(s3)
}

#[expect(
    clippy::too_many_arguments,
    reason = "writes common GRIB2 Section 3 lat/lon octets from grid dimensions, corner coordinates, increments, and flags"
)]
fn write_latlon_common(
    sec3: &mut [u8],
    ni_raw: u32,
    nj_raw: u32,
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    res_flags: u8,
    di_raw: u32,
    dj_or_n_raw: u32,
    scan_flags: u8,
) -> Result<(), EncodeError> {
    sec3[30..34].copy_from_slice(&ni_raw.to_be_bytes());
    sec3[34..38].copy_from_slice(&nj_raw.to_be_bytes());
    sec3[38..42].copy_from_slice(&0u32.to_be_bytes());
    sec3[42..46].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
    sec3[46..50].copy_from_slice(&encode_signed4(lat_micro_i64(lat1)?)?);
    sec3[50..54]
        .copy_from_slice(&crate::projections::lon_micro_u32(lon1, "longitude")?.to_be_bytes());
    sec3[54] = res_flags;
    sec3[55..59].copy_from_slice(&encode_signed4(lat_micro_i64(lat2)?)?);
    sec3[59..63]
        .copy_from_slice(&crate::projections::lon_micro_u32(lon2, "longitude")?.to_be_bytes());
    sec3[63..67].copy_from_slice(&di_raw.to_be_bytes());
    sec3[67..71].copy_from_slice(&dj_or_n_raw.to_be_bytes());
    sec3[71] = scan_flags;
    Ok(())
}

fn validate_section_calendar(
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
    label: &str,
) -> Result<(), EncodeError> {
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 59
    {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "{label} invalid calendar timestamp month={month} day={day} {hour:02}:{minute:02}:{second:02}"
            ),
        });
    }
    Ok(())
}

fn validate_vertical_coefficients(
    nv: u16,
    vertical_coordinate_mode: u8,
    coefficients: &[f32],
    label: &str,
) -> Result<(), EncodeError> {
    if !coefficients.is_empty()
        && vertical_coordinate_mode == 0
        && coefficients.len() != nv as usize
    {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "{label} vertical_coordinate_mode=0 requires {nv} coefficients, got {}",
                coefficients.len()
            ),
        });
    }
    if matches!(vertical_coordinate_mode, 1 | 11) && coefficients.len() < 2 {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "{label} vertical_coordinate_mode={vertical_coordinate_mode} requires at least 2 coefficients, got {}",
                coefficients.len()
            ),
        });
    }
    for (idx, &c) in coefficients.iter().enumerate() {
        if !c.is_finite() {
            return Err(EncodeError::InvalidParameter {
                msg: format!("{label} vertical coefficient[{idx}]={c} must be finite"),
            });
        }
    }
    Ok(())
}

/// Validate bounds of Section `3.1000` (`cross_section`), `3.1100` (`Hovmoller`), and
/// `3.1200` (`time_section`) grids explicitly prior to serialization.
pub fn validate_extended_grid_for_encode(
    ext: &ExtendedGridSpec,
    cfg: &SectionGridValidationConfig,
) -> Result<(), EncodeError> {
    match ext {
        ExtendedGridSpec::CrossSection(g) => {
            if cfg.require_nonzero_dims && (g.nh == 0 || g.nv == 0) {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "GDT 3.1000 cross_section requires nh > 0 and nv > 0 (got nh={}, nv={})",
                        g.nh, g.nv
                    ),
                });
            }
            if cfg.validate_lat_bounds {
                let _ = lat_micro_i64(g.lat_first)?;
                let _ = lat_micro_i64(g.lat_last)?;
                if !g.lon_first.is_finite() || !g.lon_last.is_finite() {
                    return Err(EncodeError::InvalidParameter {
                        msg: "GDT 3.1000 cross_section longitudes must be finite".to_string(),
                    });
                }
            }
            validate_vertical_coefficients(
                g.nv,
                g.vertical_coordinate_mode,
                &g.coefficients,
                "GDT 3.1000 cross_section",
            )?;
        }
        ExtendedGridSpec::Hovmoller(g) => {
            if cfg.require_nonzero_dims && (g.nh == 0 || g.nt == 0) {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "GDT 3.1100 Hovmoller requires nh > 0 and nt > 0 (got nh={}, nt={})",
                        g.nh, g.nt
                    ),
                });
            }
            if cfg.validate_lat_bounds {
                let _ = lat_micro_i64(g.lat_first)?;
                let _ = lat_micro_i64(g.lat_last)?;
                if !g.lon_first.is_finite() || !g.lon_last.is_finite() {
                    return Err(EncodeError::InvalidParameter {
                        msg: "GDT 3.1100 Hovmoller longitudes must be finite".to_string(),
                    });
                }
            }
            if cfg.validate_calendar {
                validate_section_calendar(
                    g.month,
                    g.day,
                    g.hour,
                    g.minute,
                    g.second,
                    "GDT 3.1100 Hovmoller",
                )?;
            }
        }
        ExtendedGridSpec::TimeSection(g) => {
            if cfg.require_nonzero_dims && (g.nt == 0 || g.nv == 0) {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "GDT 3.1200 time_section requires nt > 0 and nv > 0 (got nt={}, nv={})",
                        g.nt, g.nv
                    ),
                });
            }
            if cfg.validate_calendar {
                validate_section_calendar(
                    g.month,
                    g.day,
                    g.hour,
                    g.minute,
                    g.second,
                    "GDT 3.1200 time_section",
                )?;
            }
            validate_vertical_coefficients(
                g.nv,
                g.vertical_coordinate_mode,
                &g.coefficients,
                "GDT 3.1200 time_section",
            )?;
        }
        _ => {}
    }
    Ok(())
}

pub fn build_section3(spec: &Grib2EncodeSpec) -> Result<Vec<u8>, EncodeError> {
    if let Some(ref ext) = spec.extended_grid {
        validate_extended_grid_for_encode(ext, &SectionGridValidationConfig::default())?;
        return build_extended_section3(spec, ext);
    }
    let (n_points, _, _) = spec.grid.expected_points()?;
    let n_pts_u32 = u32::try_from(n_points).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("numberOfPoints {n_points} overflows u32"),
    })?;

    match &spec.grid {
        GridSpec::RegularLl {
            ni,
            nj,
            lat_first,
            lat_last,
            lon_first,
            lon_last,
            di,
            dj,
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => build_latlon_section3_base(
            72,
            0,
            n_pts_u32,
            spec,
            *ni,
            *nj,
            *lat_first,
            *lat_last,
            *lon_first,
            *lon_last,
            *di,
            *dj,
            *i_scans_negatively,
            *j_scans_positively,
            *j_points_are_consecutive,
            *alternative_row_scanning,
            *uv_relative_to_grid,
        ),
        GridSpec::RotatedLl {
            ni,
            nj,
            lat_first,
            lat_last,
            lon_first,
            lon_last,
            di,
            dj,
            lat_south_pole,
            lon_south_pole,
            angle_of_rotation,
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            let mut s3 = build_latlon_section3_base(
                84,
                1,
                n_pts_u32,
                spec,
                *ni,
                *nj,
                *lat_first,
                *lat_last,
                *lon_first,
                *lon_last,
                *di,
                *dj,
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
                *uv_relative_to_grid,
            )?;
            s3[72..76].copy_from_slice(&encode_signed4(lat_micro_i64(*lat_south_pole)?)?);
            s3[76..80].copy_from_slice(
                &crate::projections::lon_micro_u32(*lon_south_pole, "longitude")?.to_be_bytes(),
            );
            s3[80..84].copy_from_slice(&(*angle_of_rotation as f32).to_be_bytes());
            Ok(s3)
        }
        GridSpec::RegularGg {
            ni,
            nj,
            n,
            lat_first,
            lat_last,
            lon_first,
            lon_last,
            di,
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            let (def_lat1, def_lat2) = if lat_first.is_none() || lat_last.is_none() {
                let glats = gaussian_latitudes(*n as usize)
                    .map_err(|e| EncodeError::InvalidParameter { msg: e.to_string() })?;
                if *j_scans_positively {
                    (glats[glats.len() - 1], glats[0])
                } else {
                    (glats[0], glats[glats.len() - 1])
                }
            } else {
                (0.0, 0.0)
            };
            let lat1 = lat_first.unwrap_or(def_lat1);
            let lat2 = lat_last.unwrap_or(def_lat2);
            let lon2 = lon_last
                .unwrap_or_else(|| default_gaussian_lon_last(*lon_first, *ni, *i_scans_negatively));
            let (di_v, _) = compute_latlon_increments(
                *ni,
                *nj,
                lat1,
                lat2,
                *lon_first,
                lon2,
                *di,
                None,
                *i_scans_negatively,
            );

            let mut s3 = vec![0u8; 72];
            s3[0..4].copy_from_slice(&72u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[12..14].copy_from_slice(&40u16.to_be_bytes());
            write_earth_shape(&mut s3, spec)?;
            let res_flags = 0x20 | (u8::from(*uv_relative_to_grid) << 3);
            let scan = pack_scan_flags(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            );
            write_latlon_common(
                &mut s3,
                *ni,
                *nj,
                lat1,
                *lon_first,
                lat2,
                lon2,
                res_flags,
                (di_v * 1_000_000.0).round() as u32,
                *n,
                scan,
            )?;
            Ok(s3)
        }
        GridSpec::ReducedGg {
            n,
            pl,
            lat_first,
            lat_last,
            lon_first,
            lon_last,
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            if pl.is_empty() {
                return Err(EncodeError::InvalidParameter {
                    msg: "reduced_gg requires non-empty pl array".to_string(),
                });
            }
            let (def_lat1, def_lat2) = if lat_first.is_none() || lat_last.is_none() {
                let glats = gaussian_latitudes(*n as usize)
                    .map_err(|e| EncodeError::InvalidParameter { msg: e.to_string() })?;
                if *j_scans_positively {
                    (glats[glats.len() - 1], glats[0])
                } else {
                    (glats[0], glats[glats.len() - 1])
                }
            } else {
                (0.0, 0.0)
            };
            let lat1 = lat_first.unwrap_or(def_lat1);
            let lat2 = lat_last.unwrap_or(def_lat2);
            let max_pl = (*pl.iter().max().unwrap_or(&1)).max(1) as u32;
            let lon2 = lon_last.unwrap_or_else(|| {
                default_gaussian_lon_last(*lon_first, max_pl, *i_scans_negatively)
            });
            let nj = pl.len() as u32;

            let sec_len = 72 + pl.len() * 2;
            let mut s3 = vec![0u8; sec_len];
            s3[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[10] = 2; // 2 octets (u16) per pl entry
            s3[11] = 1; // interpretation: full coordinate circles
            s3[12..14].copy_from_slice(&40u16.to_be_bytes());
            write_earth_shape(&mut s3, spec)?;
            let res_flags = u8::from(*uv_relative_to_grid) << 3;
            let scan = pack_scan_flags(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            );
            write_latlon_common(
                &mut s3,
                0xffff_ffff,
                nj,
                lat1,
                *lon_first,
                lat2,
                lon2,
                res_flags,
                0xffff_ffff,
                *n,
                scan,
            )?;
            for (idx, &count) in pl.iter().enumerate() {
                let off = 72 + idx * 2;
                s3[off..off + 2].copy_from_slice(&count.to_be_bytes());
            }
            Ok(s3)
        }
        GridSpec::Mercator {
            ni,
            nj,
            lat_first,
            lon_first,
            lat_last,
            lon_last,
            lad,
            orientation_of_grid,
            dx_metres,
            dy_metres,
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            let mut s3 = vec![0u8; 72];
            s3[0..4].copy_from_slice(&72u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[12..14].copy_from_slice(&10u16.to_be_bytes());
            write_earth_shape(&mut s3, spec)?;
            s3[30..34].copy_from_slice(&ni.to_be_bytes());
            s3[34..38].copy_from_slice(&nj.to_be_bytes());
            s3[38..42].copy_from_slice(&encode_signed4(lat_micro_i64(*lat_first)?)?);
            s3[42..46].copy_from_slice(
                &crate::projections::lon_micro_u32(*lon_first, "longitude")?.to_be_bytes(),
            );
            s3[46] = 0x30 | (u8::from(*uv_relative_to_grid) << 3);
            s3[47..51].copy_from_slice(&encode_signed4(lat_micro_i64(*lad)?)?);
            s3[51..55].copy_from_slice(&encode_signed4(lat_micro_i64(*lat_last)?)?);
            s3[55..59].copy_from_slice(
                &crate::projections::lon_micro_u32(*lon_last, "longitude")?.to_be_bytes(),
            );
            s3[59] = pack_scan_flags(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            );
            s3[60..64].copy_from_slice(
                &crate::projections::lon_micro_u32(*orientation_of_grid, "longitude")?
                    .to_be_bytes(),
            );
            s3[64..68].copy_from_slice(
                &crate::projections::metres_to_mm_u32(*dx_metres, "grid spacing")?.to_be_bytes(),
            );
            s3[68..72].copy_from_slice(
                &crate::projections::metres_to_mm_u32(*dy_metres, "grid spacing")?.to_be_bytes(),
            );
            Ok(s3)
        }
        GridSpec::PolarStereographic {
            nx,
            ny,
            lat_first,
            lon_first,
            lad,
            lov,
            dx_metres,
            dy_metres,
            south_pole_on_plane,
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            let mut s3 = vec![0u8; 65];
            s3[0..4].copy_from_slice(&65u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[12..14].copy_from_slice(&20u16.to_be_bytes());
            write_earth_shape(&mut s3, spec)?;
            s3[30..34].copy_from_slice(&nx.to_be_bytes());
            s3[34..38].copy_from_slice(&ny.to_be_bytes());
            s3[38..42].copy_from_slice(&encode_signed4(lat_micro_i64(*lat_first)?)?);
            s3[42..46].copy_from_slice(
                &crate::projections::lon_micro_u32(*lon_first, "longitude")?.to_be_bytes(),
            );
            s3[46] = 0x30 | (u8::from(*uv_relative_to_grid) << 3);
            s3[47..51].copy_from_slice(&encode_signed4(lat_micro_i64(*lad)?)?);
            s3[51..55].copy_from_slice(
                &crate::projections::lon_micro_u32(*lov, "longitude")?.to_be_bytes(),
            );
            s3[55..59].copy_from_slice(
                &crate::projections::metres_to_mm_u32(*dx_metres, "grid spacing")?.to_be_bytes(),
            );
            s3[59..63].copy_from_slice(
                &crate::projections::metres_to_mm_u32(*dy_metres, "grid spacing")?.to_be_bytes(),
            );
            s3[63] = if *south_pole_on_plane { 0x80 } else { 0 };
            s3[64] = pack_scan_flags(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            );
            Ok(s3)
        }
        GridSpec::Lambert {
            nx,
            ny,
            lat_first,
            lon_first,
            lad,
            lov,
            dx_metres,
            dy_metres,
            latin1,
            latin2,
            lat_south_pole,
            lon_south_pole,
            south_pole_on_plane,
            i_scans_negatively,
            j_scans_positively,
            j_points_are_consecutive,
            alternative_row_scanning,
            uv_relative_to_grid,
        } => {
            let mut s3 = vec![0u8; 81];
            s3[0..4].copy_from_slice(&81u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[12..14].copy_from_slice(&30u16.to_be_bytes());
            write_earth_shape(&mut s3, spec)?;
            s3[30..34].copy_from_slice(&nx.to_be_bytes());
            s3[34..38].copy_from_slice(&ny.to_be_bytes());
            s3[38..42].copy_from_slice(&encode_signed4(lat_micro_i64(*lat_first)?)?);
            s3[42..46].copy_from_slice(
                &crate::projections::lon_micro_u32(*lon_first, "longitude")?.to_be_bytes(),
            );
            s3[46] = 0x30 | (u8::from(*uv_relative_to_grid) << 3);
            s3[47..51].copy_from_slice(&encode_signed4(lat_micro_i64(*lad)?)?);
            s3[51..55].copy_from_slice(
                &crate::projections::lon_micro_u32(*lov, "longitude")?.to_be_bytes(),
            );
            s3[55..59].copy_from_slice(
                &crate::projections::metres_to_mm_u32(*dx_metres, "grid spacing")?.to_be_bytes(),
            );
            s3[59..63].copy_from_slice(
                &crate::projections::metres_to_mm_u32(*dy_metres, "grid spacing")?.to_be_bytes(),
            );
            s3[63] = if *south_pole_on_plane { 0x80 } else { 0 };
            s3[64] = pack_scan_flags(
                *i_scans_negatively,
                *j_scans_positively,
                *j_points_are_consecutive,
                *alternative_row_scanning,
            );
            s3[65..69].copy_from_slice(&encode_signed4(lat_micro_i64(*latin1)?)?);
            s3[69..73].copy_from_slice(&encode_signed4(lat_micro_i64(*latin2)?)?);
            s3[73..77].copy_from_slice(&encode_signed4(lat_micro_i64(*lat_south_pole)?)?);
            s3[77..81].copy_from_slice(
                &crate::projections::lon_micro_u32(*lon_south_pole, "longitude")?.to_be_bytes(),
            );
            Ok(s3)
        }
        GridSpec::SphericalHarmonics { j, k, m } => {
            let mut s3 = vec![0u8; 28];
            s3[0..4].copy_from_slice(&28u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&n_pts_u32.to_be_bytes());
            s3[12..14].copy_from_slice(&50u16.to_be_bytes());
            s3[14..18].copy_from_slice(&j.to_be_bytes());
            s3[18..22].copy_from_slice(&k.to_be_bytes());
            s3[22..26].copy_from_slice(&m.to_be_bytes());
            s3[26] = 1;
            s3[27] = 1;
            Ok(s3)
        }
        GridSpec::Healpix {
            nside,
            ordering_convention,
            lon_first,
            grid_point_position,
            scanning_mode,
            uv_relative_to_grid,
        } => {
            let mut s3 =
                crate::healpix::build_grib2_healpix_section3(&crate::healpix::HealpixParams {
                    nside: *nside,
                    lon_first_deg: *lon_first,
                    grid_point_position: *grid_point_position,
                    ordering_convention: *ordering_convention,
                    scanning_mode: *scanning_mode,
                    uv_relative_to_grid: *uv_relative_to_grid,
                })?;
            write_earth_shape(&mut s3, spec)?;
            Ok(s3)
        }
        GridSpec::Projection(proj) => build_projection_section3(proj.as_ref()),
    }
}

fn write_sec4_header_and_gen_time(
    s4: &mut [u8],
    sec_len: usize,
    nv: u16,
    pdt: u16,
    spec: &Grib2EncodeSpec,
    gen_proc_offset: usize,
) -> Result<(), EncodeError> {
    s4[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
    s4[4] = 4;
    s4[5..7].copy_from_slice(&nv.to_be_bytes());
    s4[7..9].copy_from_slice(&pdt.to_be_bytes());
    s4[9] = spec.parameter_category;
    s4[10] = spec.parameter_number;
    s4[gen_proc_offset] = spec.type_of_generating_process;
    s4[gen_proc_offset + 1] = spec.background_process;
    s4[gen_proc_offset + 2] = spec.generating_process_identifier;
    s4[gen_proc_offset + 3..gen_proc_offset + 5].copy_from_slice(&0xffffu16.to_be_bytes());
    s4[gen_proc_offset + 5] = 0xff;
    s4[gen_proc_offset + 6] = spec.indicator_of_unit_of_time_range;
    s4[gen_proc_offset + 7..gen_proc_offset + 11]
        .copy_from_slice(&encode_signed4(spec.forecast_time)?);
    Ok(())
}

/// Build GRIB2 Section 4 bytes for 2D ocean wave spectra PDTs (`4.99`..=`4.102`).
pub fn build_wave_spectra_section4(
    spec: &Grib2EncodeSpec,
    ws: &WaveSpectraSpec,
    limits: &WaveSpectraLimits,
) -> Result<Vec<u8>, EncodeError> {
    if spec.statistical.is_some() {
        return Err(EncodeError::InvalidParameter {
            msg: "GRIB2 wave spectra PDTs 4.99..=4.102 are point-in-time templates and do not support statistical time intervals".to_string(),
        });
    }
    ws.validate(limits)?;
    let ens = ws.ensemble.or(spec.ensemble);
    let pdt = ws.to_pdt_info(ens.is_some()).pdt;
    let nv = sec4_vertical_tail_nv(spec)?;
    let ens_len = if ens.is_some() { 3usize } else { 0usize };
    let tail_len = match &ws.mode {
        WaveSpectraMode::ExplicitList {
            scaled_directions,
            scaled_frequencies,
            ..
        } => 2 + (scaled_directions.len() + scaled_frequencies.len()) * 4,
        WaveSpectraMode::Formula {
            direction_sequence_params,
            frequency_sequence_params,
            ..
        } => 4 + (direction_sequence_params.len() + frequency_sequence_params.len()) * 5,
    };
    let base_len = 30 + ens_len + tail_len;
    let sec_len = base_len + (nv as usize) * 4;
    let mut s4 = vec![0u8; sec_len];
    write_sec4_header_and_gen_time(&mut s4, sec_len, nv, pdt, spec, 19)?;

    s4[11..13].copy_from_slice(&ws.direction_number.to_be_bytes());
    s4[13..15].copy_from_slice(&ws.number_of_directions.to_be_bytes());
    s4[15..17].copy_from_slice(&ws.frequency_number.to_be_bytes());
    s4[17..19].copy_from_slice(&ws.number_of_frequencies.to_be_bytes());

    let mut pos = 30usize;
    if let Some(e) = ens {
        s4[pos] = e.type_of_ensemble_forecast;
        s4[pos + 1] = e.perturbation_number;
        s4[pos + 2] = e.number_of_forecasts_in_ensemble;
        pos += 3;
    }

    match &ws.mode {
        WaveSpectraMode::ExplicitList {
            scale_factor_of_directions,
            scaled_directions,
            scale_factor_of_frequencies,
            scaled_frequencies,
        } => {
            s4[pos] = encode_signed1(*scale_factor_of_directions as i64)?;
            pos += 1;
            for &d in scaled_directions {
                s4[pos..pos + 4].copy_from_slice(&d.to_be_bytes());
                pos += 4;
            }
            s4[pos] = encode_signed1(*scale_factor_of_frequencies as i64)?;
            pos += 1;
            for &f in scaled_frequencies {
                s4[pos..pos + 4].copy_from_slice(&f.to_be_bytes());
                pos += 4;
            }
        }
        WaveSpectraMode::Formula {
            type_of_direction_sequence,
            direction_sequence_params,
            type_of_frequency_sequence,
            frequency_sequence_params,
        } => {
            s4[pos] = *type_of_direction_sequence;
            s4[pos + 1] = u8::try_from(direction_sequence_params.len()).map_err(|_| {
                EncodeError::InvalidParameter {
                    msg: "direction sequence parameters overflow u8".to_string(),
                }
            })?;
            pos += 2;
            for &(sf, sv) in direction_sequence_params {
                s4[pos] = encode_signed1(sf as i64)?;
                s4[pos + 1..pos + 5].copy_from_slice(&encode_signed4(sv as i64)?);
                pos += 5;
            }
            s4[pos] = *type_of_frequency_sequence;
            s4[pos + 1] = u8::try_from(frequency_sequence_params.len()).map_err(|_| {
                EncodeError::InvalidParameter {
                    msg: "frequency sequence parameters overflow u8".to_string(),
                }
            })?;
            pos += 2;
            for &(sf, sv) in frequency_sequence_params {
                s4[pos] = encode_signed1(sf as i64)?;
                s4[pos + 1..pos + 5].copy_from_slice(&encode_signed4(sv as i64)?);
                pos += 5;
            }
        }
    }

    write_sec4_vertical_tail(&mut s4[pos..], spec);
    Ok(s4)
}

/// Build GRIB2 Section 4 bytes for wave period-range PDTs (`4.103` and `4.104`).
pub fn build_wave_period_range_section4(
    spec: &Grib2EncodeSpec,
    wpr: &WavePeriodRangeSpec,
) -> Result<Vec<u8>, EncodeError> {
    if spec.statistical.is_some() {
        return Err(EncodeError::InvalidParameter {
            msg: "GRIB2 wave period-range PDTs 4.103/4.104 are point-in-time templates and do not support statistical time intervals".to_string(),
        });
    }
    if let (Some(lo), Some(hi)) = (wpr.lower_wave_period_limit, wpr.upper_wave_period_limit) {
        if lo > hi {
            return Err(EncodeError::InvalidParameter {
                msg: format!("lowerWavePeriodLimit ({lo}) must be <= upperWavePeriodLimit ({hi})"),
            });
        }
    }
    let ens = wpr.ensemble.or(spec.ensemble);
    let pdt = wpr.to_pdt_info(ens.is_some()).pdt;
    let nv = sec4_vertical_tail_nv(spec)?;
    let base_len = if ens.is_some() { 48usize } else { 45usize };
    let sec_len = base_len + (nv as usize) * 4;
    let mut s4 = vec![0u8; sec_len];
    write_sec4_header_and_gen_time(&mut s4, sec_len, nv, pdt, spec, 22)?;

    s4[11] = wpr.type_of_wave_period_interval;
    let write_opt_u32 =
        |dst: &mut [u8], opt: Option<f64>, label: &str| -> Result<(), EncodeError> {
            match opt {
                None => {
                    dst[0] = 0xff;
                    dst[1..5].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
                }
                Some(v) => {
                    let (sf, sv) = encode_u32_bin_slice(
                        &[v],
                        None,
                        wpr.max_auto_scale_factor,
                        wpr.precision_tol,
                        label,
                    )?;
                    dst[0] = encode_signed1(sf as i64)?;
                    dst[1..5].copy_from_slice(&sv[0].to_be_bytes());
                }
            }
            Ok(())
        };
    write_opt_u32(
        &mut s4[12..17],
        wpr.lower_wave_period_limit,
        "lowerWavePeriodLimit",
    )?;
    write_opt_u32(
        &mut s4[17..22],
        wpr.upper_wave_period_limit,
        "upperWavePeriodLimit",
    )?;

    s4[33] = spec.type_of_first_fixed_surface;
    s4[34] = match spec.scale_factor_of_first_fixed_surface {
        Some(sf) => encode_signed1(sf as i64)?,
        None => 0xff,
    };
    s4[35..39].copy_from_slice(
        &spec
            .scaled_value_of_first_fixed_surface
            .unwrap_or(0xffff_ffff)
            .to_be_bytes(),
    );
    s4[39] = spec.type_of_second_fixed_surface;
    s4[40] = match spec.scale_factor_of_second_fixed_surface {
        Some(sf) => encode_signed1(sf as i64)?,
        None => 0xff,
    };
    s4[41..45].copy_from_slice(
        &spec
            .scaled_value_of_second_fixed_surface
            .unwrap_or(0xffff_ffff)
            .to_be_bytes(),
    );

    let mut pos = 45usize;
    if let Some(e) = ens {
        s4[pos] = e.type_of_ensemble_forecast;
        s4[pos + 1] = e.perturbation_number;
        s4[pos + 2] = e.number_of_forecasts_in_ensemble;
        pos += 3;
    }
    write_sec4_vertical_tail(&mut s4[pos..], spec);
    Ok(s4)
}

pub fn build_section4(spec: &Grib2EncodeSpec) -> Result<Vec<u8>, EncodeError> {
    if spec.extended_pdt.is_some()
        && (spec.wave_spectra.is_some() || spec.wave_period_range.is_some())
    {
        return Err(EncodeError::InvalidParameter {
            msg: "extended_pdt cannot be combined with wave_spectra or wave_period_range"
                .to_string(),
        });
    }
    if spec.wave_spectra.is_some() && spec.wave_period_range.is_some() {
        return Err(EncodeError::InvalidParameter {
            msg: "wave_spectra and wave_period_range are mutually exclusive".to_string(),
        });
    }
    if let Some(ref ws) = spec.wave_spectra {
        return build_wave_spectra_section4(spec, ws, &WaveSpectraLimits::default());
    }
    if let Some(ref wpr) = spec.wave_period_range {
        return build_wave_period_range_section4(spec, wpr);
    }
    if let Some(ref ext) = spec.extended_pdt {
        return crate::pdt_ext::build_extended_section4(spec, ext);
    }
    let pdt: u16 = match (spec.ensemble.is_some(), spec.statistical.is_some()) {
        (false, false) => 0,
        (true, false) => 1,
        (false, true) => 8,
        (true, true) => 11,
    };

    let base_len = match pdt {
        0 => 34usize,
        1 => 37usize,
        8 => 58usize,
        11 => 61usize,
        _ => unreachable!(),
    };

    let nv = sec4_vertical_tail_nv(spec)?;
    let sec_len = base_len + (nv as usize) * 4;
    let mut s4 = vec![0u8; sec_len];
    s4[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
    s4[4] = 4;
    s4[5..7].copy_from_slice(&nv.to_be_bytes());
    s4[7..9].copy_from_slice(&pdt.to_be_bytes());

    s4[9] = spec.parameter_category;
    s4[10] = spec.parameter_number;
    s4[11] = spec.type_of_generating_process;
    s4[12] = spec.background_process;
    s4[13] = spec.generating_process_identifier;
    s4[14..16].copy_from_slice(&0xffffu16.to_be_bytes());
    s4[16] = 0xff;
    s4[17] = spec.indicator_of_unit_of_time_range;
    s4[18..22].copy_from_slice(&encode_signed4(spec.forecast_time)?);

    s4[22] = spec.type_of_first_fixed_surface;
    s4[23] = match spec.scale_factor_of_first_fixed_surface {
        Some(sf) => encode_signed1(sf as i64)?,
        None => 0xff,
    };
    s4[24..28].copy_from_slice(
        &spec
            .scaled_value_of_first_fixed_surface
            .unwrap_or(0xffff_ffff)
            .to_be_bytes(),
    );

    s4[28] = spec.type_of_second_fixed_surface;
    s4[29] = match spec.scale_factor_of_second_fixed_surface {
        Some(sf) => encode_signed1(sf as i64)?,
        None => 0xff,
    };
    s4[30..34].copy_from_slice(
        &spec
            .scaled_value_of_second_fixed_surface
            .unwrap_or(0xffff_ffff)
            .to_be_bytes(),
    );

    let mut pos = 34usize;
    if let Some(ens) = spec.ensemble {
        s4[pos] = ens.type_of_ensemble_forecast;
        s4[pos + 1] = ens.perturbation_number;
        s4[pos + 2] = ens.number_of_forecasts_in_ensemble;
        pos += 3;
    }

    if let Some(stat) = spec.statistical {
        let u_sec =
            grib2_unit_to_seconds(spec.indicator_of_unit_of_time_range as i64).unwrap_or(3600);
        let offset_sec = (stat.end_step as i128) * (u_sec as i128);
        let (ey_i64, emonth, eday, ehour, eminute, esecond) = add_seconds_to_datetime(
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

        s4[pos..pos + 2].copy_from_slice(&eyear.to_be_bytes());
        s4[pos + 2] = emonth;
        s4[pos + 3] = eday;
        s4[pos + 4] = ehour;
        s4[pos + 5] = eminute;
        s4[pos + 6] = esecond;
        s4[pos + 7] = 1; // numberOfTimeRange
        s4[pos + 8..pos + 12].copy_from_slice(&0u32.to_be_bytes());
        s4[pos + 12] = stat.type_of_statistical_processing;
        s4[pos + 13] = stat.type_of_time_increment;
        s4[pos + 14] = spec.indicator_of_unit_of_time_range;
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
        s4[pos + 15..pos + 19].copy_from_slice(&range_len.to_be_bytes());
        s4[pos + 19] = 0xff;
        s4[pos + 20..pos + 24].copy_from_slice(&0u32.to_be_bytes());
        pos += 24;
    }

    write_sec4_vertical_tail(&mut s4[pos..], spec);

    Ok(s4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::parse_grib2_grid;
    use crate::pdt_ext::{parse_grib2_pdt_full, SpecializedPdtInfo};
    use gribx_registry::dispatch::Grib2Fields;

    #[test]
    fn reject_reserved_pdt_52_gives_actionable_error() {
        let err = reject_reserved_pdt(52).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("4.52"), "got: {msg}");
        assert!(msg.contains("4.99"), "got: {msg}");
        assert!(reject_reserved_pdt(99).is_ok());
    }

    #[test]
    fn wave_spectra_explicit_and_formula_pdt_99_to_102_roundtrip() {
        let dirs = [0.0, 90.0, 180.0, 270.0];
        let freqs = [0.05, 0.10, 0.25];
        let ws_99 = WaveSpectraSpec::from_float_bins(
            2,
            &dirs,
            1,
            &freqs,
            None,
            WaveBinEncodingConfig {
                direction_scale_factor: Some(1),
                frequency_scale_factor: Some(3),
                ..WaveBinEncodingConfig::default()
            },
            &WaveSpectraLimits::default(),
        )
        .unwrap();
        let spec_99 = Grib2EncodeSpec {
            parameter_category: 10,
            parameter_number: 0,
            forecast_time: 6,
            wave_spectra: Some(ws_99),
            ..Default::default()
        };
        let sec4_99 = build_section4(&spec_99).unwrap();
        let pdt_99 = i64::from(u16::from_be_bytes([sec4_99[7], sec4_99[8]]));
        assert_eq!(pdt_99, 99);
        let mut fields = Grib2Fields::default();
        let parsed = parse_grib2_pdt_full(pdt_99, &sec4_99[9..], sec4_99.len(), 0, &mut fields);
        assert_eq!(parsed.direction_number, Some(2));
        assert_eq!(parsed.number_of_directions, Some(4));
        assert_eq!(parsed.frequency_number, Some(1));
        assert_eq!(parsed.number_of_frequencies, Some(3));
        match parsed.specialized {
            Some(SpecializedPdtInfo::WaveSpectra(info)) => {
                assert_eq!(info.pdt, 99);
                assert_eq!(info.direction_number, 2);
                assert_eq!(info.number_of_directions, 4);
                assert_eq!(info.frequency_number, 1);
                assert_eq!(info.number_of_frequencies, 3);
                assert_eq!(info.scale_factor_of_directions, Some(1));
                assert_eq!(info.scaled_directions, vec![0, 900, 1800, 2700]);
                assert_eq!(info.directions, vec![0.0, 90.0, 180.0, 270.0]);
                assert_eq!(info.scale_factor_of_frequencies, Some(3));
                assert_eq!(info.scaled_frequencies, vec![50, 100, 250]);
                for (got, exp) in info.frequencies.iter().zip(freqs.iter()) {
                    assert!((got - exp).abs() < 1e-12);
                }
            }
            other => panic!("expected WaveSpectra, got {other:?}"),
        }
        assert_eq!(sec4_99[30], 1);
        assert_eq!(
            u32::from_be_bytes([sec4_99[31], sec4_99[32], sec4_99[33], sec4_99[34]]),
            0
        );
        assert_eq!(
            u32::from_be_bytes([sec4_99[35], sec4_99[36], sec4_99[37], sec4_99[38]]),
            900
        );
        assert_eq!(sec4_99[47], 3);
        assert_eq!(
            u32::from_be_bytes([sec4_99[48], sec4_99[49], sec4_99[50], sec4_99[51]]),
            50
        );

        let mut spec_100 = spec_99.clone();
        spec_100.ensemble = Some(EnsembleSpec {
            type_of_ensemble_forecast: 3,
            perturbation_number: 5,
            number_of_forecasts_in_ensemble: 50,
        });
        let sec4_100 = build_section4(&spec_100).unwrap();
        assert_eq!(u16::from_be_bytes([sec4_100[7], sec4_100[8]]), 100);
        let mut f100 = Grib2Fields::default();
        let p100 = parse_grib2_pdt_full(100, &sec4_100[9..], sec4_100.len(), 0, &mut f100);
        assert_eq!(p100.number, Some(5));
        assert_eq!(p100.total_number, Some(50));

        let ws_formula = WaveSpectraSpec {
            direction_number: 1,
            number_of_directions: 24,
            frequency_number: 3,
            number_of_frequencies: 30,
            mode: WaveSpectraMode::Formula {
                type_of_direction_sequence: 1,
                direction_sequence_params: vec![(0, 15)],
                type_of_frequency_sequence: 2,
                frequency_sequence_params: vec![(3, 40), (1, 11)],
            },
            ensemble: None,
        };
        let spec_101 = Grib2EncodeSpec {
            parameter_category: 10,
            parameter_number: 0,
            wave_spectra: Some(ws_formula.clone()),
            ..Default::default()
        };
        let sec4_101 = build_section4(&spec_101).unwrap();
        assert_eq!(u16::from_be_bytes([sec4_101[7], sec4_101[8]]), 101);
        let mut f101 = Grib2Fields::default();
        let p101 = parse_grib2_pdt_full(101, &sec4_101[9..], sec4_101.len(), 0, &mut f101);
        match p101.specialized {
            Some(SpecializedPdtInfo::WaveSpectra(info)) => {
                assert_eq!(info.pdt, 101);
                assert_eq!(info.number_of_directions, 24);
                assert_eq!(info.frequency_number, 3);
                assert_eq!(info.number_of_frequencies, 30);
                assert_eq!(info.type_of_direction_sequence, Some(1));
                assert_eq!(info.direction_sequence_params, vec![(0, 15)]);
                assert_eq!(info.type_of_frequency_sequence, Some(2));
                assert_eq!(info.frequency_sequence_params, vec![(3, 40), (1, 11)]);
            }
            other => panic!("expected WaveSpectra 101, got {other:?}"),
        }

        let spec_102 = Grib2EncodeSpec {
            ensemble: spec_100.ensemble,
            wave_spectra: Some(ws_formula),
            ..Default::default()
        };
        let sec4_102 = build_section4(&spec_102).unwrap();
        assert_eq!(u16::from_be_bytes([sec4_102[7], sec4_102[8]]), 102);
    }

    #[test]
    fn wave_spectra_rejects_mismatched_bins_and_negative_frequencies() {
        let err = WaveSpectraSpec::from_float_bins(
            1,
            &[0.0, 90.0],
            1,
            &[-0.1],
            None,
            WaveBinEncodingConfig::default(),
            &WaveSpectraLimits::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("non-negative"), "got: {err}");

        let ws_bad = WaveSpectraSpec {
            direction_number: 2,
            number_of_directions: 1,
            frequency_number: 1,
            number_of_frequencies: 1,
            mode: WaveSpectraMode::ExplicitList {
                scale_factor_of_directions: 0,
                scaled_directions: vec![0],
                scale_factor_of_frequencies: 2,
                scaled_frequencies: vec![10],
            },
            ensemble: None,
        };
        assert!(ws_bad.validate(&WaveSpectraLimits::default()).is_err());

        let ws_len_mismatch = WaveSpectraSpec {
            direction_number: 1,
            number_of_directions: 4,
            frequency_number: 1,
            number_of_frequencies: 1,
            mode: WaveSpectraMode::ExplicitList {
                scale_factor_of_directions: 0,
                scaled_directions: vec![0, 90],
                scale_factor_of_frequencies: 2,
                scaled_frequencies: vec![10],
            },
            ensemble: None,
        };
        let msg = ws_len_mismatch
            .validate(&WaveSpectraLimits::default())
            .unwrap_err()
            .to_string();
        assert!(msg.contains("numberOfWaveDirections"), "got: {msg}");
    }

    #[test]
    fn wave_period_range_4_103_and_4_104_roundtrip() {
        let spec_103 = Grib2EncodeSpec {
            parameter_category: 10,
            parameter_number: 3,
            type_of_first_fixed_surface: 1,
            wave_period_range: Some(WavePeriodRangeSpec {
                type_of_wave_period_interval: 2,
                lower_wave_period_limit: Some(8.0),
                upper_wave_period_limit: Some(12.5),
                ..Default::default()
            }),
            ..Default::default()
        };
        let sec4_103 = build_section4(&spec_103).unwrap();
        assert_eq!(u16::from_be_bytes([sec4_103[7], sec4_103[8]]), 103);
        let mut f103 = Grib2Fields::default();
        let p103 = parse_grib2_pdt_full(103, &sec4_103[9..], sec4_103.len(), 0, &mut f103);
        match p103.specialized {
            Some(SpecializedPdtInfo::WavePeriodRange(info)) => {
                assert_eq!(info.type_of_wave_period_interval, 2);
                assert!((info.lower_wave_period_limit.unwrap() - 8.0).abs() < 1e-9);
                assert!((info.upper_wave_period_limit.unwrap() - 12.5).abs() < 1e-9);
            }
            other => panic!("expected WavePeriodRange, got {other:?}"),
        }

        let mut spec_104 = spec_103;
        spec_104.ensemble = Some(EnsembleSpec {
            type_of_ensemble_forecast: 3,
            perturbation_number: 2,
            number_of_forecasts_in_ensemble: 20,
        });
        let sec4_104 = build_section4(&spec_104).unwrap();
        assert_eq!(u16::from_be_bytes([sec4_104[7], sec4_104[8]]), 104);
    }

    #[test]
    fn extended_section3_cross_section_hovmoller_time_section_validate_and_roundtrip() {
        use crate::projections::{EarthShape, ScanningMode};

        let earth = EarthShape::Sphere {
            shape_code: 6,
            radius_m: 6_371_229.0,
        };
        let scanning = ScanningMode::from_bytes(0, 0);
        let cs = CrossSectionGrid {
            nh: 5,
            nv: 4,
            lat_first: 10.0,
            lon_first: 100.0,
            lat_last: 30.0,
            lon_last: 140.0,
            type_of_horizontal_line: 0,
            meaning_of_vertical_coordinate: 100,
            vertical_coordinate_mode: 0,
            coefficients: vec![1000.0, 850.0, 500.0, 200.0],
            earth,
            scanning,
        };
        let cs_spec = Grib2EncodeSpec {
            extended_grid: Some(ExtendedGridSpec::CrossSection(cs)),
            ..Default::default()
        };
        let sec3 = build_section3(&cs_spec).unwrap();
        let parsed = parse_grib2_grid(&sec3, 0);
        assert_eq!(parsed.grid_type, "cross_section");
        assert_eq!(parsed.ni, Some(5));
        assert_eq!(parsed.nj, Some(4));

        let cs_bad = CrossSectionGrid {
            nh: 5,
            nv: 3,
            lat_first: 10.0,
            lon_first: 100.0,
            lat_last: 30.0,
            lon_last: 140.0,
            type_of_horizontal_line: 0,
            meaning_of_vertical_coordinate: 100,
            vertical_coordinate_mode: 0,
            coefficients: vec![1000.0, 500.0],
            earth,
            scanning,
        };
        let err = validate_extended_grid_for_encode(
            &ExtendedGridSpec::CrossSection(cs_bad),
            &SectionGridValidationConfig::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("coefficients"), "got: {err}");

        let hm = HovmollerGrid {
            nh: 4,
            lat_first: 0.0,
            lon_first: 100.0,
            lat_last: 0.0,
            lon_last: 130.0,
            type_of_horizontal_line: 0,
            nt: 3,
            unit_of_offset_from_ref_time: 1,
            offset_from_ref_first_time: 0,
            type_of_time_increment: 2,
            unit_of_time_increment: 1,
            time_increment: 6,
            year: 2026,
            month: 3,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
            earth,
            scanning,
        };
        let hm_spec = Grib2EncodeSpec {
            extended_grid: Some(ExtendedGridSpec::Hovmoller(hm)),
            ..Default::default()
        };
        let sec3_hm = build_section3(&hm_spec).unwrap();
        assert_eq!(parse_grib2_grid(&sec3_hm, 0).grid_type, "Hovmoller");

        let ts = TimeSectionGrid {
            nt: 3,
            unit_of_offset_from_ref_time: 1,
            offset_from_ref_first_time: 0,
            type_of_time_increment: 2,
            unit_of_time_increment: 1,
            time_increment: 6,
            year: 2026,
            month: 3,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
            nv: 2,
            physical_meaning_of_vertical_coordinate: 100,
            vertical_coordinate_mode: 1,
            coefficients: vec![1000.0, -150.0],
        };
        let ts_spec = Grib2EncodeSpec {
            extended_grid: Some(ExtendedGridSpec::TimeSection(ts)),
            ..Default::default()
        };
        let sec3_ts = build_section3(&ts_spec).unwrap();
        assert_eq!(parse_grib2_grid(&sec3_ts, 0).grid_type, "time_section");
    }

    #[test]
    fn healpix_section3_encodes_custom_earth_shape() {
        let spec = Grib2EncodeSpec {
            shape_of_the_earth: 1,
            earth_radius_metres: Some(6_371_000.0),
            grid: GridSpec::Healpix {
                nside: 2,
                ordering_convention: 0,
                lon_first: 45.0,
                grid_point_position: 4,
                scanning_mode: 0,
                uv_relative_to_grid: false,
            },
            ..Default::default()
        };
        let sec3 = build_section3(&spec).unwrap();
        assert_eq!(sec3[14], 1);
        assert_eq!(sec3[15], 0);
        assert_eq!(
            u32::from_be_bytes([sec3[16], sec3[17], sec3[18], sec3[19]]),
            6_371_000
        );
        let parsed = parse_grib2_grid(&sec3, 0);
        assert_eq!(parsed.grid_type, "healpix");
        assert!(!parsed.earth_is_oblate);
        assert_eq!(parsed.earth_radius_metres, Some(6_371_000.0));
    }

    #[test]
    fn template_free_projection_gridspec_roundtrip() {
        use crate::decode::decode_submessage;
        use crate::encode::{encode_grib2_message, InputValues, PackingSpec};
        use crate::grid::{build_grid_coordinates, GridCoordinates};
        use crate::header::{extract_submessage_grid, scan_bytes};

        let earth = EarthShape::Sphere {
            shape_code: 6,
            radius_m: 6_371_229.0,
        };
        let scanning = ScanningMode::from_bytes(0x30, 0x00);

        let cases: Vec<(&str, GridSpec)> = vec![
            (
                "lambert_azimuthal_equal_area",
                GridSpec::laea(LambertAzimuthalEqualAreaGrid {
                    nx: 3,
                    ny: 2,
                    lat_first: 45.0,
                    lon_first: 5.0,
                    standard_parallel: 52.0,
                    central_longitude: 10.0,
                    dx_metres: 25_000.0,
                    dy_metres: 25_000.0,
                    earth,
                    scanning,
                    res_flags: 0x30,
                }),
            ),
            (
                "albers",
                GridSpec::albers(AlbersGrid {
                    nx: 3,
                    ny: 2,
                    lat_first: 30.0,
                    lon_first: 250.0,
                    lad: 35.0,
                    lov: 265.0,
                    dx_metres: 30_000.0,
                    dy_metres: 30_000.0,
                    projection_centre_flag: 0,
                    latin1: 29.5,
                    latin2: 45.5,
                    lat_south_pole: -90.0,
                    lon_south_pole: 0.0,
                    earth,
                    scanning,
                    res_flags: 0x30,
                }),
            ),
            (
                "space_view",
                GridSpec::space_view(SpaceViewGrid {
                    nx: 3,
                    ny: 2,
                    lap: 0.0,
                    lop: 0.0,
                    dx: 3600,
                    dy: 3600,
                    xp: 1.0,
                    yp: 0.5,
                    orientation: 0.0,
                    nr: 6.610839,
                    xo: 0,
                    yo: 0,
                    earth,
                    scanning,
                    res_flags: 0x30,
                }),
            ),
            (
                "transverse_mercator",
                GridSpec::transverse_mercator(TransverseMercatorGrid {
                    ni: 3,
                    nj: 2,
                    lat0: 0.0,
                    lon0: 9.0,
                    scale_factor: 0.9996,
                    false_easting: 500_000.0,
                    false_northing: 0.0,
                    di_metres: 10_000.0,
                    dj_metres: 10_000.0,
                    x1: 480_000.0,
                    y1: 5_200_000.0,
                    x2: 500_000.0,
                    y2: 5_210_000.0,
                    earth,
                    scanning,
                    res_flags: 0x30,
                }),
            ),
        ];

        let vals = [270.0_f64, 272.0, 274.0, 276.0, 278.0, 280.0];
        for (expected_type, grid_spec) in cases {
            let enc = Grib2EncodeSpec {
                grid: grid_spec,
                ..Default::default()
            };
            let msg = encode_grib2_message(
                InputValues::F64(&vals),
                &enc,
                PackingSpec::Simple {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                },
            )
            .unwrap();
            let subs = scan_bytes(&msg);
            assert_eq!(subs.len(), 1);
            let parsed = extract_submessage_grid(&msg, &subs[0]);
            assert_eq!(parsed.grid_type, expected_type);
            let coords = build_grid_coordinates(&parsed).unwrap();
            assert!(matches!(
                coords,
                GridCoordinates::Regular2D { ny: 2, nx: 3, .. }
            ));
            let mut decoded = [0.0_f64; 6];
            let mut out_slice = crate::bitstream::OutputSlice::F64(&mut decoded);
            decode_submessage(
                &msg,
                &subs[0],
                &parsed,
                crate::decode::DecodeOptions::default(),
                &mut out_slice,
            )
            .unwrap();
            for (got, want) in decoded.iter().zip(vals.iter()) {
                assert!(
                    (got - want).abs() < 1e-2,
                    "{expected_type}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn generalized_vertical_height_section4_roundtrip_and_validation() {
        use crate::grid::{parse_grib2_gen_vert_height_coords, read_grib2_pv, GenVertHeightCoords};

        let uuid = [
            0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
            0x88, 0x99,
        ];
        let spec = Grib2EncodeSpec {
            type_of_first_fixed_surface: 150,
            scale_factor_of_first_fixed_surface: Some(0),
            scaled_value_of_first_fixed_surface: Some(45),
            gen_vert_height_coords: Some(GenVertHeightCoords {
                nlev: 90.0,
                number_of_vgrid_used: 1.0,
                uuid_of_vgrid: uuid,
            }),
            ..Default::default()
        };
        let s4 = build_section4(&spec).unwrap();
        assert_eq!(s4.len(), 58);
        assert_eq!(u16::from_be_bytes([s4[5], s4[6]]), 6);
        assert_eq!(s4[22], 150);
        assert!(read_grib2_pv(&s4).is_empty());
        let gv = parse_grib2_gen_vert_height_coords(&s4).unwrap();
        assert_eq!(gv.nlev, 90.0);
        assert_eq!(gv.number_of_vgrid_used, 1.0);
        assert_eq!(gv.uuid_of_vgrid, uuid);

        // Reject pv combined with surface 150
        let mut bad_pv = spec.clone();
        bad_pv.pv = vec![1.0, 2.0];
        assert!(build_section4(&bad_pv).is_err());

        // Reject gen_vert_height_coords on non-150 surface
        let mut bad_gv = spec;
        bad_gv.type_of_first_fixed_surface = 105;
        assert!(build_section4(&bad_gv).is_err());
    }
}
