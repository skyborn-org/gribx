//! Pure-Rust MARS query syntax parser, calendar-aware YYYYMMDD range matcher,
//! and MARS key alias normalization.

use crate::header::FilterScalarValue;

/// Returns `true` if `y` is a proleptic Gregorian leap year.
#[inline]
pub const fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

/// Number of days in month `m` (1..=12) of year `y`.
#[inline]
pub const fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Convert `(year, month, day)` to days since 1970-01-01 (Howard Hinnant's algorithm).
#[inline]
pub const fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Convert days since 1970-01-01 back to `(year, month, day)`.
#[inline]
pub const fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    (y, m, d)
}

/// Parse an 8-digit `YYYYMMDD` string into days since 1970-01-01, validating the calendar date.
#[inline]
pub fn parse_yyyymmdd_days(s: &str) -> Option<i64> {
    let t = s.trim();
    if t.len() != 8 || !t.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let y = t[0..4].parse::<i64>().ok()?;
    let m = t[4..6].parse::<i64>().ok()?;
    let d = t[6..8].parse::<i64>().ok()?;
    if y < 1 || !(1..=12).contains(&m) || !(1..=days_in_month(y, m)).contains(&d) {
        return None;
    }
    Some(days_from_civil(y, m, d))
}

/// Convert a `YYYYMMDD` integer into days since 1970-01-01, validating the calendar date.
#[inline]
pub fn yyyymmdd_i64_to_days(date_int: i64) -> Option<i64> {
    if date_int <= 0 {
        return None;
    }
    let y = date_int / 10000;
    let m = (date_int / 100) % 100;
    let d = date_int % 100;
    if !(1..=9999).contains(&y) || !(1..=12).contains(&m) || !(1..=days_in_month(y, m)).contains(&d)
    {
        return None;
    }
    Some(days_from_civil(y, m, d))
}

/// Expand a `YYYYMMDD` date range with `step_days` stride into `YYYYMMDD` integers.
pub fn expand_mars_date_range(start: &str, end: &str, step_days: i64) -> Result<Vec<i64>, String> {
    if step_days == 0 {
        return Err("MARS date range stride '/by/0' cannot be zero".to_string());
    }
    let s_days = parse_yyyymmdd_days(start)
        .ok_or_else(|| format!("invalid calendar YYYYMMDD date '{start}'"))?;
    let e_days = parse_yyyymmdd_days(end)
        .ok_or_else(|| format!("invalid calendar YYYYMMDD date '{end}'"))?;
    let mut out = Vec::new();
    let mut cur = s_days;
    if step_days > 0 {
        while cur <= e_days {
            let (y, m, d) = civil_from_days(cur);
            out.push(y * 10000 + m * 100 + d);
            cur += step_days;
        }
    } else {
        while cur >= e_days {
            let (y, m, d) = civil_from_days(cur);
            out.push(y * 10000 + m * 100 + d);
            cur += step_days;
        }
    }
    Ok(out)
}

/// Split `raw_key` into `(base_key, cast_suffix)`.
#[inline]
pub fn split_key_cast(raw_key: &str) -> (&str, &str) {
    match raw_key.split_once(':') {
        Some((k, c)) => (k, c),
        None => (raw_key, ""),
    }
}

/// Returns `true` if `base_key` represents a `YYYYMMDD` calendar date key.
#[inline]
pub fn is_mars_date_key(base_key: &str) -> bool {
    matches!(
        base_key,
        "date" | "dataDate" | "validityDate" | "indexingDate" | "monthlyVerificationDate"
    )
}

/// Returns `true` if `base_key` is a numeric GRIB metadata key.
#[inline]
pub fn is_mars_numeric_key(base_key: &str) -> bool {
    matches!(
        base_key,
        "level"
            | "levelist"
            | "topLevel"
            | "bottomLevel"
            | "step"
            | "startStep"
            | "endStep"
            | "dataTime"
            | "validityTime"
            | "edition"
            | "editionNumber"
            | "paramId"
            | "number"
            | "totalNumber"
            | "subCentre"
            | "discipline"
            | "parameterCategory"
            | "parameterNumber"
            | "table2Version"
            | "gribTablesVersionNo"
            | "tablesVersion"
            | "localTablesVersion"
            | "significanceOfReferenceTime"
            | "productionStatusOfProcessedData"
            | "productDefinitionTemplateNumber"
            | "typeOfFirstFixedSurface"
            | "typeOfSecondFixedSurface"
            | "bitsPerValue"
            | "stepUnits"
            | "numberOfPoints"
            | "numberOfMissing"
            | "numberOfCodedValues"
            | "localDefinitionNumber"
            | "nlev"
            | "numberOfVGridUsed"
    )
}

/// Expand standard MARS `levtype` short codes to ecCodes `typeOfLevel` strings.
#[inline]
pub fn expand_levtype_abbrev(val: &str) -> Option<&'static str> {
    match val {
        "pl" => Some("isobaricInhPa"),
        "sfc" => Some("surface"),
        "ml" => Some("hybrid"),
        "pt" => Some("theta"),
        "pv" => Some("potentialVorticity"),
        _ => None,
    }
}

/// Returns `true` if `base_key` supports MARS `/`-delimited lists and `/to/`..`/by/` ranges.
#[inline]
pub fn is_mars_list_key(base_key: &str) -> bool {
    is_mars_date_key(base_key)
        || is_mars_numeric_key(base_key)
        || matches!(
            base_key,
            "param"
                | "shortName"
                | "time"
                | "stepRange"
                | "levtype"
                | "typeOfLevel"
                | "class"
                | "marsClass"
                | "type"
                | "marsType"
                | "dataType"
                | "stream"
                | "marsStream"
                | "domain"
                | "marsDomain"
                | "expver"
                | "experimentVersionNumber"
                | "centre"
                | "gridType"
                | "packingType"
                | "stepType"
        )
}

/// Parse one string query value (including MARS `/to/`..`/by/` ranges, `/`-lists,
/// calendar-aware dates, and `param`/`levtype` coercion) into [`FilterScalarValue`] choices.
pub fn parse_mars_value(raw_key: &str, raw_val: &str) -> Result<Vec<FilterScalarValue>, String> {
    let (base_key, cast) = split_key_cast(raw_key);
    if raw_val.contains('/') && is_mars_list_key(base_key) {
        let parts: Vec<&str> = raw_val.split('/').map(str::trim).collect();
        if parts.iter().any(|p| p.is_empty()) {
            return Err(format!(
                "invalid empty segment in MARS list/range '{raw_val}' for key '{raw_key}'"
            ));
        }

        let is_range = (parts.len() == 3 && parts[1].eq_ignore_ascii_case("to"))
            || (parts.len() == 5
                && parts[1].eq_ignore_ascii_case("to")
                && parts[3].eq_ignore_ascii_case("by"));

        if is_range {
            let start_s = parts[0];
            let end_s = parts[2];
            let by_s = parts.get(4).copied();

            let is_date_range = is_mars_date_key(base_key)
                || (start_s.len() == 8
                    && end_s.len() == 8
                    && start_s.bytes().all(|b| b.is_ascii_digit())
                    && end_s.bytes().all(|b| b.is_ascii_digit())
                    && !is_mars_numeric_key(base_key));

            if is_date_range {
                let start_days = parse_yyyymmdd_days(start_s).ok_or_else(|| {
                    format!("invalid calendar YYYYMMDD start date '{start_s}' in '{raw_val}'")
                })?;
                let end_days = parse_yyyymmdd_days(end_s).ok_or_else(|| {
                    format!("invalid calendar YYYYMMDD end date '{end_s}' in '{raw_val}'")
                })?;
                let step_days = match by_s {
                    Some(b) => b.parse::<i64>().map_err(|_| {
                        format!("invalid integer '/by/' stride '{b}' in '{raw_val}'")
                    })?,
                    None => 1,
                };
                if step_days == 0 {
                    return Err(format!(
                        "MARS range stride '/by/0' cannot be zero in '{raw_val}'"
                    ));
                }
                return Ok(vec![FilterScalarValue::DateRange {
                    start_days,
                    end_days,
                    step_days,
                }]);
            }

            if let (Ok(start), Ok(end)) = (start_s.parse::<i64>(), end_s.parse::<i64>()) {
                let step = match by_s {
                    Some(b) => match b.parse::<i64>() {
                        Ok(v) => v,
                        Err(_) => {
                            let step_f = b.parse::<f64>().map_err(|_| {
                                format!("invalid numeric '/by/' stride '{b}' in '{raw_val}'")
                            })?;
                            if !step_f.is_finite() || step_f == 0.0 {
                                return Err(format!(
                                    "invalid MARS range stride '{b}' in '{raw_val}'"
                                ));
                            }
                            return Ok(vec![FilterScalarValue::FloatRange {
                                start: start as f64,
                                end: end as f64,
                                step: step_f,
                            }]);
                        }
                    },
                    None => 1,
                };
                if step == 0 {
                    return Err(format!(
                        "MARS range stride '/by/0' cannot be zero in '{raw_val}'"
                    ));
                }
                return Ok(vec![FilterScalarValue::IntRange { start, end, step }]);
            }

            if let (Ok(start), Ok(end)) = (start_s.parse::<f64>(), end_s.parse::<f64>()) {
                if !start.is_finite() || !end.is_finite() {
                    return Err(format!("non-finite MARS range bounds in '{raw_val}'"));
                }
                let step = match by_s {
                    Some(b) => b.parse::<f64>().map_err(|_| {
                        format!("invalid numeric '/by/' stride '{b}' in '{raw_val}'")
                    })?,
                    None => 1.0,
                };
                if !step.is_finite() || step == 0.0 {
                    return Err(format!("invalid MARS range stride in '{raw_val}'"));
                }
                return Ok(vec![FilterScalarValue::FloatRange { start, end, step }]);
            }

            return Err(format!(
                "invalid MARS range expression '{raw_val}' for key '{raw_key}'"
            ));
        }

        // `/`-delimited list
        let mut out = Vec::with_capacity(parts.len());
        for seg in parts {
            push_single_mars_token(base_key, cast, seg, &mut out)?;
        }
        return Ok(out);
    }

    let mut out = Vec::with_capacity(1);
    push_single_mars_token(base_key, cast, raw_val, &mut out)?;
    Ok(out)
}

fn push_single_mars_token(
    base_key: &str,
    cast: &str,
    raw_val: &str,
    out: &mut Vec<FilterScalarValue>,
) -> Result<(), String> {
    let trimmed = raw_val.trim();
    if base_key == "param" {
        if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(pid) = trimmed.parse::<i64>() {
                out.push(FilterScalarValue::Int(pid));
                return Ok(());
            }
        }
        out.push(FilterScalarValue::Str(raw_val.to_string()));
        return Ok(());
    }

    if base_key == "levtype" {
        out.push(FilterScalarValue::Str(raw_val.to_string()));
        if let Some(canon) = expand_levtype_abbrev(trimmed) {
            if canon != raw_val {
                out.push(FilterScalarValue::Str(canon.to_string()));
            }
        }
        return Ok(());
    }

    if cast != "str" && is_mars_date_key(base_key) {
        if trimmed.len() == 8 && trimmed.bytes().all(|b| b.is_ascii_digit()) {
            if parse_yyyymmdd_days(trimmed).is_none() {
                return Err(format!(
                    "invalid calendar YYYYMMDD date '{trimmed}' for key '{base_key}'"
                ));
            }
            if let Ok(d) = trimmed.parse::<i64>() {
                out.push(FilterScalarValue::Int(d));
                return Ok(());
            }
        }
        if let Ok(i) = trimmed.parse::<i64>() {
            out.push(FilterScalarValue::Int(i));
            return Ok(());
        }
    }

    if cast != "str" && is_mars_numeric_key(base_key) {
        if let Ok(i) = trimmed.parse::<i64>() {
            out.push(FilterScalarValue::Int(i));
            return Ok(());
        }
        if let Ok(f) = trimmed.parse::<f64>() {
            if f.is_finite() {
                out.push(FilterScalarValue::Float(f));
                return Ok(());
            }
        }
    }

    out.push(FilterScalarValue::Str(raw_val.to_string()));
    Ok(())
}

/// Exact equality comparison between an `i64` integer and an `f64` float without precision loss.
#[inline]
pub fn eq_int_float(i: i64, f: f64) -> bool {
    if !f.is_finite() || f.fract() != 0.0 {
        return false;
    }
    if f < -9223372036854775808.0_f64 || f >= 9223372036854775808.0_f64 {
        return false;
    }
    (f as i64) == i
}

#[inline]
fn days_in_range(days: i64, start_days: i64, end_days: i64, step_days: i64) -> bool {
    int_in_range(days, start_days, end_days, step_days)
}

#[inline]
fn int_in_range(v: i64, start: i64, end: i64, step: i64) -> bool {
    if step > 0 {
        v >= start && v <= end && v.abs_diff(start) % step.unsigned_abs() == 0
    } else if step < 0 {
        v <= start && v >= end && start.abs_diff(v) % step.unsigned_abs() == 0
    } else {
        false
    }
}

#[inline]
fn float_in_range(v: f64, start: f64, end: f64, step: f64) -> bool {
    if !v.is_finite() {
        return false;
    }
    let tol = 1e-9 * (1.0 + v.abs().max(start.abs()).max(end.abs()));
    let in_bounds = if step > 0.0 {
        v >= start - tol && v <= end + tol
    } else {
        v <= start + tol && v >= end - tol
    };
    if !in_bounds {
        return false;
    }
    let k = ((v - start) / step).round();
    (v - (start + k * step)).abs() <= tol
}

/// Match a scalar value (`Int`, `Float`, or `Str`) against a [`FilterScalarValue`] (including MARS ranges).
#[inline]
pub fn match_scalar_parts(
    int_v: Option<i64>,
    float_v: Option<f64>,
    str_v: Option<&str>,
    choice: &FilterScalarValue,
) -> bool {
    match choice {
        FilterScalarValue::Int(b) => {
            if let Some(a) = int_v {
                a == *b
            } else if let Some(f) = float_v {
                eq_int_float(*b, f)
            } else {
                false
            }
        }
        FilterScalarValue::Float(b) => {
            if let Some(a) = float_v {
                a == *b
            } else if let Some(i) = int_v {
                eq_int_float(i, *b)
            } else {
                false
            }
        }
        FilterScalarValue::Str(b) => str_v.is_some_and(|a| a == b.as_str()),
        FilterScalarValue::DateRange {
            start_days,
            end_days,
            step_days,
        } => {
            let days = if let Some(d) = int_v {
                yyyymmdd_i64_to_days(d)
            } else if let Some(s) = str_v {
                parse_yyyymmdd_days(s)
            } else {
                None
            };
            days.is_some_and(|d| days_in_range(d, *start_days, *end_days, *step_days))
        }
        FilterScalarValue::IntRange { start, end, step } => {
            if let Some(v) = int_v {
                int_in_range(v, *start, *end, *step)
            } else if let Some(f) = float_v {
                if !f.is_finite()
                    || f.fract() != 0.0
                    || f < -9223372036854775808.0_f64
                    || f >= 9223372036854775808.0_f64
                {
                    false
                } else {
                    int_in_range(f as i64, *start, *end, *step)
                }
            } else if let Some(s) = str_v {
                s.trim()
                    .parse::<i64>()
                    .is_ok_and(|v| int_in_range(v, *start, *end, *step))
            } else {
                false
            }
        }
        FilterScalarValue::FloatRange { start, end, step } => {
            if let Some(f) = float_v {
                float_in_range(f, *start, *end, *step)
            } else if let Some(i) = int_v {
                float_in_range(i as f64, *start, *end, *step)
            } else if let Some(s) = str_v {
                s.trim()
                    .parse::<f64>()
                    .is_ok_and(|f| float_in_range(f, *start, *end, *step))
            } else {
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar_date_ranges_respect_leap_years_and_strides() {
        let leap = expand_mars_date_range("20240228", "20240301", 1).unwrap();
        assert_eq!(leap, vec![20240228, 20240229, 20240301]);

        let nonleap = expand_mars_date_range("20230228", "20230301", 1).unwrap();
        assert_eq!(nonleap, vec![20230228, 20230301]);

        let leap_by2 = parse_mars_value("date", "20240228/to/20240302/by/2").unwrap();
        assert!(match_scalar_parts(Some(20240228), None, None, &leap_by2[0]));
        assert!(!match_scalar_parts(
            Some(20240229),
            None,
            None,
            &leap_by2[0]
        ));
        assert!(match_scalar_parts(Some(20240301), None, None, &leap_by2[0]));
        assert!(!match_scalar_parts(
            Some(20240302),
            None,
            None,
            &leap_by2[0]
        ));

        assert!(parse_mars_value("date", "20230229/to/20230301").is_err());
        assert!(parse_mars_value("step", "0/to/12/by/0").is_err());
    }

    #[test]
    fn numeric_ranges_lists_and_aliases_parse_and_match() {
        let lvl = parse_mars_value("levelist", "500/to/1000/by/250").unwrap();
        assert!(match_scalar_parts(None, Some(500.0), None, &lvl[0]));
        assert!(match_scalar_parts(None, Some(750.0), None, &lvl[0]));
        assert!(!match_scalar_parts(None, Some(850.0), None, &lvl[0]));
        assert!(match_scalar_parts(None, Some(1000.0), None, &lvl[0]));

        let lst = parse_mars_value("level", "500/700/850").unwrap();
        assert_eq!(
            lst,
            vec![
                FilterScalarValue::Int(500),
                FilterScalarValue::Int(700),
                FilterScalarValue::Int(850),
            ]
        );

        let lt = parse_mars_value("levtype", "pl").unwrap();
        assert!(lt
            .iter()
            .any(|c| match_scalar_parts(None, None, Some("isobaricInhPa"), c)));

        let prm = parse_mars_value("param", "t/131").unwrap();
        assert!(prm
            .iter()
            .any(|c| match_scalar_parts(None, None, Some("t"), c)));
        assert!(prm
            .iter()
            .any(|c| match_scalar_parts(Some(131), None, None, c)));
    }

    #[test]
    fn non_mars_keys_preserve_literal_slashes_and_extreme_ranges_do_not_overflow() {
        assert_eq!(
            parse_mars_value("gridDefinitionDescription", "Latitude/longitude").unwrap(),
            vec![FilterScalarValue::Str("Latitude/longitude".to_string())]
        );
        assert_eq!(
            parse_mars_value("units", "m/s").unwrap(),
            vec![FilterScalarValue::Str("m/s".to_string())]
        );
        assert_eq!(
            parse_mars_value("centreDescription", "/leading//trailing/").unwrap(),
            vec![FilterScalarValue::Str("/leading//trailing/".to_string())]
        );

        let extreme_step = FilterScalarValue::IntRange {
            start: i64::MAX,
            end: i64::MIN,
            step: i64::MIN,
        };
        assert!(match_scalar_parts(
            Some(i64::MAX),
            None,
            None,
            &extreme_step
        ));
        assert!(!match_scalar_parts(Some(0), None, None, &extreme_step));

        let full_span = FilterScalarValue::IntRange {
            start: i64::MIN,
            end: i64::MAX,
            step: i64::MAX,
        };
        assert!(match_scalar_parts(Some(i64::MIN), None, None, &full_span));
        assert!(match_scalar_parts(Some(-1), None, None, &full_span));
        assert!(!match_scalar_parts(Some(0), None, None, &full_span));
        assert!(days_in_range(i64::MAX, i64::MAX, i64::MIN, i64::MIN));
    }
}
