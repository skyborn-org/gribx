//! Template cloning encoder: preserves Sections 1/2/3/4 from an existing GRIB2 message
//! and re-encodes Sections 5/6/7 with updated values and packing.

use crate::bitstream::{u32_be, u64_be};
use crate::encode::packing::{
    append_grib2_sections_5_6_7, estimate_sections_5_6_7_len, InputValues, PackingSpec,
};
use crate::encode::sections::build_section0;
use crate::error::EncodeError;
use crate::grid::parse_grib2_grid;

/// Clone Sections 1, 2 (optional), 3, and 4 from `template` (GRIB2 message bytes)
/// and re-encode Sections 5, 6, 7 for `values` using `packing`.
pub fn encode_from_template<'a>(
    template: &[u8],
    values: impl Into<InputValues<'a>>,
    packing: PackingSpec,
) -> Result<Vec<u8>, EncodeError> {
    let values = values.into();
    if template.len() < 20 || &template[0..4] != b"GRIB" {
        return Err(EncodeError::InvalidTemplate {
            msg: "template must start with GRIB magic and be >= 20 bytes".to_string(),
        });
    }
    if template[7] != 2 {
        return Err(EncodeError::InvalidTemplate {
            msg: format!("template must be GRIB edition 2, got {}", template[7]),
        });
    }
    let total_len = u64_be(&template[8..16]) as usize;
    if total_len < 20
        || total_len > template.len()
        || &template[total_len - 4..total_len] != b"7777"
    {
        return Err(EncodeError::InvalidTemplate {
            msg: "template has invalid GRIB2 totalLength or missing 7777 trailer".to_string(),
        });
    }

    let discipline = template[6];
    let body_end = total_len - 4;
    let mut cursor = 16usize;

    let mut sec1: Option<&[u8]> = None;
    let mut sec2: Option<&[u8]> = None;
    let mut sec3: Option<&[u8]> = None;
    let mut sec4: Option<&[u8]> = None;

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
            1 if sec1.is_none() => sec1 = Some(sec_slice),
            2 if sec2.is_none() => sec2 = Some(sec_slice),
            3 if sec3.is_none() => sec3 = Some(sec_slice),
            4 if sec4.is_none() => sec4 = Some(sec_slice),
            5 | 6 | 7 if sec4.is_some() => break,
            _ => {}
        }
    }

    let s1 = sec1.ok_or_else(|| EncodeError::InvalidTemplate {
        msg: "GRIB2 template missing Section 1".to_string(),
    })?;
    let s3 = sec3.ok_or_else(|| EncodeError::InvalidTemplate {
        msg: "GRIB2 template missing Section 3".to_string(),
    })?;
    let s4 = sec4.ok_or_else(|| EncodeError::InvalidTemplate {
        msg: "GRIB2 template missing Section 4".to_string(),
    })?;

    let grid = parse_grib2_grid(s3, 0);
    if values.len() != grid.number_of_points {
        return Err(EncodeError::GridSizeMismatch {
            expected: grid.number_of_points,
            actual: values.len(),
        });
    }

    let cap = 16
        + s1.len()
        + sec2.map_or(0, |s| s.len())
        + s3.len()
        + s4.len()
        + estimate_sections_5_6_7_len(values.len(), packing)
        + 4;
    let mut out = Vec::with_capacity(cap);
    out.resize(16, 0);
    out.extend_from_slice(s1);
    if let Some(s2) = sec2 {
        out.extend_from_slice(s2);
    }
    out.extend_from_slice(s3);
    out.extend_from_slice(s4);
    append_grib2_sections_5_6_7(&mut out, values, packing, grid.ni, grid.nj)?;
    out.extend_from_slice(b"7777");
    let total_out_len = out.len() as u64;
    out[0..16].copy_from_slice(&build_section0(discipline, total_out_len));
    Ok(out)
}
