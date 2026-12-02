//! WMO & ECMWF time, step, and validity date/time semantics (`G1Date`, `G1StepRange`, `G2EndStep`, `ValidityDate`).

/// Convert proleptic Gregorian `(year, month, day)` to days since 1970-01-01 (Howard Hinnant algorithm).
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Convert days since 1970-01-01 back to `(year, month, day)`.
pub fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    (y + if m <= 2 { 1 } else { 0 }, m, d)
}

pub fn yyyymmdd_to_days(date: i64) -> i64 {
    let y = date / 10_000;
    let m = (date / 100) % 100;
    let d = date % 100;
    days_from_civil(y, m, d)
}

pub fn days_to_yyyymmdd(days: i64) -> i64 {
    let (y, m, d) = civil_from_days(days);
    y * 10_000 + m * 100 + d
}

/// Exact port of `ecCodes` `G1Date.cc:49-57`.
pub fn grib1_date(century: i64, year_of_century: i64, month: i64, day: i64) -> i64 {
    if year_of_century == 255 && day == 255 && (1..=12).contains(&month) {
        return month;
    }
    if year_of_century == 255 && day != 255 && (1..=12).contains(&month) {
        return month * 100 + day;
    }
    ((century - 1) * 100 + year_of_century) * 10_000 + month * 100 + day
}

/// GRIB1 `unitOfTimeRange` (`4.table`) seconds table (`G1StepRange.cc:46-63`).
pub fn grib1_unit_to_seconds(unit: i64) -> Option<i64> {
    let u = if unit == 254 { 15 } else { unit }; // ECC-316
    match u {
        0 => Some(60),
        1 => Some(3600),
        2 => Some(86400),
        3 => Some(2_592_000),
        10 => Some(10800),
        11 => Some(21600),
        12 => Some(43200),
        13 => Some(900),
        14 => Some(1800),
        15 => Some(1),
        _ => None,
    }
}

pub fn step_unit_abbrev(step_unit: i64) -> &'static str {
    match step_unit {
        0 => "m",
        1 => "h",
        2 => "D",
        3 => "M",
        4 => "Y",
        5 => "10Y",
        6 => "30Y",
        7 => "C",
        10 => "3h",
        11 => "6h",
        12 => "12h",
        13 => "s",
        14 => "15m",
        15 => "30m",
        _ => "",
    }
}

fn selected_unit_rank(unit: i64) -> Option<usize> {
    // Mirrors `Unit::grib_selected_units` order in `step_unit.cc`: [SECOND(13), MINUTE(0), HOUR(1)]
    match unit {
        13 => Some(0),
        0 => Some(1),
        1 => Some(2),
        _ => None,
    }
}

fn optimize_one_step_unit(val: i64, unit: i64) -> i64 {
    if val == 0 {
        if unit == 255 {
            return 1;
        }
        return match selected_unit_rank(unit) {
            Some(_) => unit,
            None => 1, // Unit > HOUR resets to HOUR in `Step::optimize_unit`
        };
    }
    let Some(unit_sec) = grib2_unit_to_seconds(unit) else {
        return 1;
    };
    let abs_sec = val.saturating_mul(unit_sec).saturating_abs();
    if abs_sec % 3600 == 0 {
        1
    } else if abs_sec % 60 == 0 {
        0
    } else if unit_sec >= 1 {
        13
    } else {
        unit
    }
}

/// Exact port of `OptimalStepUnits::unpack_long` (`OptimalStepUnits.cc:154-170`) & `find_common_units`.
pub fn optimal_grib2_step_unit(
    forecast_time: i64,
    forecast_unit: i64,
    time_range: Option<(i64, i64)>,
) -> i64 {
    let opt_start = optimize_one_step_unit(forecast_time, forecast_unit);
    let Some((tr_val, tr_unit)) = time_range else {
        return opt_start;
    };
    let end_val = if tr_val == 0 {
        forecast_time
    } else if forecast_unit == tr_unit {
        forecast_time + tr_val
    } else {
        // Compute end in seconds if possible
        if let (Some(fs), Some(ts)) = (
            grib2_unit_to_seconds(forecast_unit),
            grib2_unit_to_seconds(tr_unit),
        ) {
            let total_sec = forecast_time * fs + tr_val * ts;
            let opt_end = optimize_one_step_unit(total_sec, 13);
            if forecast_time == 0 && total_sec == 0 {
                return if selected_unit_rank(opt_start).unwrap_or(2)
                    >= selected_unit_rank(opt_end).unwrap_or(2)
                {
                    opt_start
                } else {
                    opt_end
                };
            }
            if forecast_time == 0 {
                return opt_end;
            }
            if total_sec == 0 {
                return opt_start;
            }
            return match (selected_unit_rank(opt_start), selected_unit_rank(opt_end)) {
                (Some(ra), Some(rb)) => {
                    if ra <= rb {
                        opt_start
                    } else {
                        opt_end
                    }
                }
                _ => 1,
            };
        }
        return opt_start;
    };
    let opt_end = optimize_one_step_unit(end_val, forecast_unit);
    if forecast_time == 0 && end_val == 0 {
        return if selected_unit_rank(opt_start).unwrap_or(2)
            >= selected_unit_rank(opt_end).unwrap_or(2)
        {
            opt_start
        } else {
            opt_end
        };
    }
    if forecast_time == 0 {
        return opt_end;
    }
    if end_val == 0 {
        return opt_start;
    }
    match (selected_unit_rank(opt_start), selected_unit_rank(opt_end)) {
        (Some(ra), Some(rb)) => {
            if ra <= rb {
                opt_start
            } else {
                opt_end
            }
        }
        _ => 1,
    }
}

/// `stepUnits.table` (`u2s` in `G1StepRange.cc:69-86` and `step_utilities.h`).
pub fn step_unit_to_seconds(step_unit: i64) -> Option<i64> {
    match step_unit {
        0 => Some(60),        // m
        1 => Some(3600),      // h
        2 => Some(86400),     // D
        3 => Some(2_592_000), // M (30 days convention in ecCodes linear step conversion)
        10 => Some(10800),    // 3h
        11 => Some(21600),    // 6h
        12 => Some(43200),    // 12h
        13 => Some(1),        // s
        14 => Some(900),      // 15m
        15 => Some(1800),     // 30m
        _ => None,
    }
}

pub fn grib2_unit_to_seconds(unit: i64) -> Option<i64> {
    match unit {
        0 => Some(60),
        1 => Some(3600),
        2 => Some(86400),
        3 => Some(2_592_000),
        4 => Some(31_536_000),
        5 => Some(315_360_000),
        6 => Some(946_080_000),
        7 => Some(3_153_600_000),
        10 => Some(10800),
        11 => Some(21600),
        12 => Some(43200),
        13 => Some(1),
        _ => None,
    }
}

/// Exact port of `G1StepRange::grib_g1_step_get_steps` (`G1StepRange.cc:88-181`).
pub fn grib1_steps(
    p1: i64,
    p2: i64,
    tri: i64,
    unit_of_time_range: i64,
    step_unit: i64,
    step_type: &str,
) -> Option<(i64, i64)> {
    let mut start = p1;
    let mut end = p2;
    if tri == 10 {
        start = (p1 << 8) | p2;
        end = start;
    } else if step_type == "instant" {
        end = p1;
        start = p1;
    } else if step_type == "accum" && tri == 0 {
        start = 0;
        end = p1;
    }

    if start == 0 && end == 0 {
        return Some((0, 0));
    }

    let u_sec = grib1_unit_to_seconds(unit_of_time_range)?;
    let su_sec = step_unit_to_seconds(step_unit)?;
    if u_sec == su_sec {
        return Some((start, end));
    }
    let ns = start.checked_mul(u_sec)?;
    let ne = end.checked_mul(u_sec)?;
    if ns % su_sec == 0 && ne % su_sec == 0 {
        Some((ns / su_sec, ne / su_sec))
    } else {
        None
    }
}

pub fn convert_step_units(value: i64, from_g2_unit: i64, to_step_unit: i64) -> Option<i64> {
    if value == 0 {
        return Some(0);
    }
    let from_sec = grib2_unit_to_seconds(from_g2_unit)?;
    let to_sec = step_unit_to_seconds(to_step_unit)?;
    if from_sec == to_sec {
        return Some(value);
    }
    let total = value.checked_mul(from_sec)?;
    if total % to_sec == 0 {
        Some(total / to_sec)
    } else {
        None
    }
}

/// Exact port of `ValidityDate.cc:69-94` and `ValidityTime.cc:66-90`.
pub fn compute_validity_datetime(
    data_date: i64,
    data_time: i64,
    step: i64,
    step_unit: i64,
) -> (i64, i64) {
    let step_mins = match step_unit_to_seconds(step_unit) {
        Some(sec) => (step * sec) / 60,
        None => step * 60,
    };
    let minutes = data_time % 100;
    let mut hours = data_time / 100;
    let tmp = minutes + step_mins;
    let tmp_hrs = tmp.div_euclid(60);
    let tmp_mins = tmp.rem_euclid(60);
    hours += tmp_hrs;

    let mut jday = yyyymmdd_to_days(data_date);
    while hours >= 24 {
        jday += 1;
        hours -= 24;
    }
    while hours < 0 {
        jday -= 1;
        hours += 24;
    }
    (days_to_yyyymmdd(jday), hours * 100 + tmp_mins)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_grib1_century_and_tri10() {
        // Year 2000 in GRIB1: century=20, yearOfCentury=100
        assert_eq!(grib1_date(20, 100, 1, 15), 20000115);
        // Year 2001: century=21, yearOfCentury=1
        assert_eq!(grib1_date(21, 1, 1, 15), 20010115);
        // TRI == 10 merges P1 and P2 into 16-bit forecast step
        assert_eq!(grib1_steps(1, 20, 10, 1, 1, "instant"), Some((276, 276)));
        // Minutes -> hours
        assert_eq!(grib1_steps(180, 0, 0, 0, 1, "instant"), Some((3, 3)));
        // Validity across day rollover
        assert_eq!(
            compute_validity_datetime(20240131, 1800, 12, 1),
            (20240201, 600)
        );
    }
}
