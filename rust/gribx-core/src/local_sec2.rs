//! GRIB2 Section 2 and GRIB1 ECMWF / originating-centre local-use & MARS block parser.
//!
//! Covers:
//! - ECMWF (`centreForLocal == 98`) MARS labeling (`marsClass`, `marsType`, `marsStream`,
//!   `experimentVersionNumber`) and `local.98.<N>.def` extensions (`1, 7, 11, 14, 15, 16,
//!   18, 25, 26, 30, 36, 38, 39, 42, 52, 60, 192, 300`).
//! - Production-status prefix sections for TIGGE (`4/5`), UERRA (`8/9`), CRRA (`10/11`),
//!   DestinE (`12/13`), LC-GCR (`14/15`), and WPMIP (`16/17`).
//! - Originating-centre local sections for ESWI/SMHI (`82`) and LFPW/Météo-France (`85`),
//!   plus GRIB1 ECMWF (`centre == 98 || sub_centre == 98`) Section 1 local blocks (`bytes 40..`).

use gribx_registry::Registry;

use crate::bitstream::{u16_be, u32_be, u64_be};

/// Parsed local-use & MARS metadata from GRIB2 Section 2 or GRIB1 Section 1 (`[40..]`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LocalSectionInfo {
    /// Local definition number (`grib2LocalSectionNumber` / GRIB1 `localDefinitionNumber`).
    pub local_definition_number: Option<i64>,
    /// Numeric `marsClass` code.
    pub mars_class_code: Option<i64>,
    /// Resolved `marsClass` abbreviation (e.g. `"od"`, `"ea"`, `"ei"`).
    pub mars_class: Option<String>,
    /// Numeric `marsType` code.
    pub mars_type_code: Option<i64>,
    /// Resolved `marsType` abbreviation (e.g. `"an"`, `"fc"`, `"pf"`).
    pub mars_type: Option<String>,
    /// Numeric `marsStream` code.
    pub mars_stream_code: Option<i64>,
    /// Resolved `marsStream` abbreviation (e.g. `"oper"`, `"enda"`, `"enfo"`).
    pub mars_stream: Option<String>,
    /// 4-character `experimentVersionNumber` (e.g. `"0001"`).
    pub experiment_version_number: Option<String>,
    /// Originating centre governing local section dispatch (`subCentre == 98` -> `98`, else `centre`).
    pub centre_for_local: i64,
    /// Production-status prefix suite code (TIGGE / CRRA).
    pub suite_name: Option<i64>,
    /// DestinE dataset code (`productionStatusOfProcessedData == 12 | 13`).
    pub destine_dataset: Option<i64>,
    /// DestinE ClimateDT generation (`dataset == 1 | 3`).
    pub generation: Option<i64>,
    /// DestinE ClimateDT fields.
    pub destine_activity: Option<i64>,
    pub destine_experiment: Option<i64>,
    pub destine_model: Option<i64>,
    pub destine_realization: Option<i64>,
    pub destine_resolution: Option<i64>,
    /// DestinE On-Demand ExtremesDT 8-char georef (`dataset == 4`).
    pub georef: Option<String>,
    /// Integer local extensions (e.g. `systemNumber`, `methodNumber`, `channelNumber`,
    /// `referenceDate`, `offsetToEndOf4DvarWindow`, `marsModel`, `INGRIB`).
    pub extensions: Vec<(String, i64)>,
    /// String local extensions (e.g. `modelIdentifier`, `CLNOMA`).
    pub string_extensions: Vec<(String, String)>,
    /// Raw Section 2 bytes (GRIB2) or GRIB1 Section 1 local bytes (`&sec1[40..]`).
    pub raw_bytes: Vec<u8>,
}

impl LocalSectionInfo {
    /// Borrow raw local section bytes as a slice.
    #[inline]
    pub fn raw_slice(&self) -> &[u8] {
        &self.raw_bytes
    }

    /// Look up an integer local extension by ecCodes key name.
    #[inline]
    pub fn extension_int(&self, key: &str) -> Option<i64> {
        self.extensions
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| *v)
    }

    /// Look up a string local extension by ecCodes key name.
    #[inline]
    pub fn extension_str(&self, key: &str) -> Option<&str> {
        self.string_extensions
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

/// Lightweight zero-allocation view of the core GRIB2 Section 2 fields needed by
/// `resolve_grib2` and Tier-1/Tier-2 predicate evaluation.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Grib2Sec2Header {
    pub local_definition_number: Option<i64>,
    pub mars_class_code: Option<i64>,
    pub mars_type_code: Option<i64>,
    pub mars_stream_code: Option<i64>,
    pub expver_bytes: Option<[u8; 4]>,
    pub destine_dataset: Option<i64>,
    pub generation: Option<i64>,
}

/// Lightweight zero-allocation view of GRIB1 Section 1 local bytes (`sec1[40..]`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Grib1LocalHeader {
    pub local_definition_number: Option<i64>,
    pub mars_class_code: Option<i64>,
    pub mars_type_code: Option<i64>,
    pub mars_stream_code: Option<i64>,
    pub expver_bytes: Option<[u8; 4]>,
    pub number: Option<i64>,
    pub total_number: Option<i64>,
}

#[inline]
pub(crate) fn parse_expver_bytes(b: &[u8]) -> Option<String> {
    if b.len() < 4 {
        return None;
    }
    let slice = &b[..4];
    let end = slice.iter().position(|&c| c == 0).unwrap_or(4);
    let trimmed = &slice[..end];
    if trimmed.is_empty()
        || !trimmed
            .iter()
            .all(|&c| c.is_ascii() && !c.is_ascii_control())
    {
        return None;
    }
    Some(String::from_utf8_lossy(trimmed).into_owned())
}

#[inline]
fn parse_ascii_trimmed(b: &[u8]) -> Option<String> {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    let s = std::str::from_utf8(&b[..end]).ok()?.trim_end();
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

/// Fast zero-alloc extraction of core GRIB2 Section 2 fields.
pub(crate) fn scan_grib2_sec2_header(
    sec2: &[u8],
    centre: i64,
    sub_centre: i64,
    production_status: i64,
) -> Grib2Sec2Header {
    let mut out = Grib2Sec2Header::default();
    if sec2.len() <= 5 {
        return out;
    }
    let mut pos = 5usize;

    match production_status {
        4 | 5 => {
            // TIGGE-LAM: tiggeLocalVersion (2) + suiteName (2)
            if pos + 4 <= sec2.len() {
                pos += 4;
            } else {
                return out;
            }
        }
        8 | 9 => {
            // UERRA: uerraLocalVersion (2) + experimentVersionNumber (4)
            if pos + 2 > sec2.len() {
                return out;
            }
            pos += 2;
            if pos + 4 <= sec2.len() {
                out.expver_bytes = Some([sec2[pos], sec2[pos + 1], sec2[pos + 2], sec2[pos + 3]]);
                pos += 4;
            }
        }
        10 | 11 => {
            // CRRA: crraLocalVersion (2) + suiteName (2) [+ expver(4) for v2/v3]
            if pos + 2 > sec2.len() {
                return out;
            }
            let ver = u16_be(&sec2[pos..pos + 2]);
            pos += 2;
            if pos + 2 <= sec2.len() {
                pos += 2;
            }
            if ver == 2 && pos + 4 <= sec2.len() {
                out.expver_bytes = Some([sec2[pos], sec2[pos + 1], sec2[pos + 2], sec2[pos + 3]]);
                pos += 4;
            } else if ver == 3 {
                if centre != 98 && pos + 2 <= sec2.len() {
                    out.mars_class_code = Some(u16_be(&sec2[pos..pos + 2]) as i64);
                    pos += 2;
                }
                if pos + 4 <= sec2.len() {
                    out.expver_bytes =
                        Some([sec2[pos], sec2[pos + 1], sec2[pos + 2], sec2[pos + 3]]);
                    pos += 4;
                }
            }
        }
        12 | 13 => {
            if pos + 4 > sec2.len() {
                return out;
            }
            let ver = u16_be(&sec2[pos..pos + 2]);
            let dataset = u16_be(&sec2[pos + 2..pos + 4]);
            out.destine_dataset = Some(dataset as i64);
            pos += 4;
            if dataset == 1 || dataset == 3 {
                if pos + 10 <= sec2.len() {
                    out.generation = Some(sec2[pos + 4] as i64);
                    pos += 10;
                }
            } else if dataset == 4 && pos + 8 <= sec2.len() {
                pos += 8;
            }
            if ver == 2 && pos + 2 <= sec2.len() {
                pos += 2;
            }
        }
        14..=17 => {
            if pos + 2 > sec2.len() {
                return out;
            }
            pos += 2;
        }
        _ => {}
    }

    if pos + 2 > sec2.len() {
        return out;
    }
    let ldn = u16_be(&sec2[pos..pos + 2]) as i64;
    out.local_definition_number = Some(ldn);
    pos += 2;
    if ldn == 0 {
        return out;
    }

    let centre_for_local = if centre != 98 && sub_centre == 98 {
        98
    } else {
        centre
    };
    if centre_for_local == 98 && pos + 6 <= sec2.len() {
        out.mars_class_code = Some(u16_be(&sec2[pos..pos + 2]) as i64);
        out.mars_type_code = Some(u16_be(&sec2[pos + 2..pos + 4]) as i64);
        out.mars_stream_code = Some(u16_be(&sec2[pos + 4..pos + 6]) as i64);
        if pos + 10 <= sec2.len() {
            let ev = [sec2[pos + 6], sec2[pos + 7], sec2[pos + 8], sec2[pos + 9]];
            if parse_expver_bytes(&ev).is_some() {
                out.expver_bytes = Some(ev);
            }
        }
    } else if centre_for_local == 82 && pos + 8 <= sec2.len() {
        out.mars_class_code = Some(sec2[pos] as i64);
        out.mars_type_code = Some(sec2[pos + 1] as i64);
        out.mars_stream_code = Some(u16_be(&sec2[pos + 2..pos + 4]) as i64);
        let ev = [sec2[pos + 4], sec2[pos + 5], sec2[pos + 6], sec2[pos + 7]];
        if parse_expver_bytes(&ev).is_some() {
            out.expver_bytes = Some(ev);
        }
    }
    out
}

/// Fast zero-alloc extraction of GRIB1 Section 1 local bytes (`sec1[40..]`).
pub(crate) fn scan_grib1_local_header(sec1: &[u8]) -> Grib1LocalHeader {
    let mut out = Grib1LocalHeader::default();
    if sec1.len() <= 40 {
        return out;
    }
    let centre = sec1[4] as i64;
    let sub_centre = sec1[25] as i64;
    if centre != 98 && sub_centre != 98 {
        return out;
    }

    let ldn = sec1[40] as i64;
    out.local_definition_number = Some(ldn);
    if sec1.len() >= 45 {
        out.mars_class_code = Some(sec1[41] as i64);
        out.mars_type_code = Some(sec1[42] as i64);
        out.mars_stream_code = Some(u16_be(&sec1[43..45]) as i64);
        if sec1.len() >= 49 {
            out.expver_bytes = Some([sec1[45], sec1[46], sec1[47], sec1[48]]);
        }
    }

    match ldn {
        // ECMWF GRIB1 local definitions verified against ecCodes 2.50.0:
        // ldn 17 (SST/sea-ice) defines `number` (1 byte @ 49) but leaves `totalNumber` undefined.
        1 | 2 | 14 | 18 | 26 | 30 | 32 | 36 if sec1.len() >= 51 => {
            out.number = Some(sec1[49] as i64);
            out.total_number = Some(sec1[50] as i64);
        }
        17 if sec1.len() >= 50 => {
            out.number = Some(sec1[49] as i64);
        }
        12 | 16 if sec1.len() >= 64 => {
            out.number = Some(u16_be(&sec1[49..51]) as i64);
            out.total_number = Some(u16_be(&sec1[62..64]) as i64);
        }
        15 if sec1.len() >= 57 => {
            out.number = Some(u16_be(&sec1[49..51]) as i64);
            out.total_number = Some(u16_be(&sec1[55..57]) as i64);
        }
        23 if sec1.len() >= 51 => {
            out.number = Some(u16_be(&sec1[49..51]) as i64);
            if sec1.len() >= 82 {
                out.total_number = Some(u16_be(&sec1[80..82]) as i64);
            }
        }
        _ => {}
    }
    out
}

/// Parse GRIB2 Section 2 into a full [`LocalSectionInfo`] including MARS code-table
/// resolution, originating-centre extensions, and raw Section 2 slice bytes.
pub fn parse_grib2_section2(
    sec2: &[u8],
    centre: i64,
    sub_centre: i64,
    production_status: i64,
    reg: &Registry,
) -> Option<LocalSectionInfo> {
    if sec2.len() <= 5 {
        return None;
    }
    let centre_for_local = if centre != 98 && sub_centre == 98 {
        98
    } else {
        centre
    };
    let mut info = LocalSectionInfo {
        centre_for_local,
        raw_bytes: sec2.to_vec(),
        ..Default::default()
    };

    let mut pos = 5usize;
    match production_status {
        4 | 5 => {
            if pos + 2 > sec2.len() {
                return Some(info);
            }
            info.extensions.push((
                "tiggeLocalVersion".into(),
                u16_be(&sec2[pos..pos + 2]) as i64,
            ));
            pos += 2;
            if pos + 2 <= sec2.len() {
                let suite = u16_be(&sec2[pos..pos + 2]) as i64;
                info.suite_name = Some(suite);
                info.extensions.push(("suiteName".into(), suite));
                pos += 2;
            }
        }
        8 | 9 => {
            if pos + 2 > sec2.len() {
                return Some(info);
            }
            info.extensions.push((
                "uerraLocalVersion".into(),
                u16_be(&sec2[pos..pos + 2]) as i64,
            ));
            pos += 2;
            if pos + 4 <= sec2.len() {
                info.experiment_version_number = parse_expver_bytes(&sec2[pos..pos + 4]);
                pos += 4;
            }
        }
        10 | 11 => {
            if pos + 2 > sec2.len() {
                return Some(info);
            }
            let ver = u16_be(&sec2[pos..pos + 2]);
            info.extensions
                .push(("crraLocalVersion".into(), ver as i64));
            pos += 2;
            if pos + 2 <= sec2.len() {
                let suite = u16_be(&sec2[pos..pos + 2]) as i64;
                info.suite_name = Some(suite);
                info.extensions.push(("suiteName".into(), suite));
                pos += 2;
            }
            if ver == 2 && pos + 4 <= sec2.len() {
                info.experiment_version_number = parse_expver_bytes(&sec2[pos..pos + 4]);
                pos += 4;
            } else if ver == 3 {
                if centre != 98 && pos + 2 <= sec2.len() {
                    let mc = u16_be(&sec2[pos..pos + 2]) as i64;
                    info.mars_class_code = Some(mc);
                    info.mars_class = reg.mars_class(mc).map(str::to_string);
                    pos += 2;
                }
                if pos + 4 <= sec2.len() {
                    info.experiment_version_number = parse_expver_bytes(&sec2[pos..pos + 4]);
                    pos += 4;
                }
            }
        }
        12 | 13 => {
            if pos + 4 > sec2.len() {
                return Some(info);
            }
            let ver = u16_be(&sec2[pos..pos + 2]);
            let dataset = u16_be(&sec2[pos + 2..pos + 4]);
            info.extensions
                .push(("destineLocalVersion".into(), ver as i64));
            info.destine_dataset = Some(dataset as i64);
            pos += 4;
            if (dataset == 1 || dataset == 3) && pos + 10 <= sec2.len() {
                info.destine_activity = Some(u16_be(&sec2[pos..pos + 2]) as i64);
                info.destine_experiment = Some(u16_be(&sec2[pos + 2..pos + 4]) as i64);
                info.generation = Some(sec2[pos + 4] as i64);
                info.destine_model = Some(u16_be(&sec2[pos + 5..pos + 7]) as i64);
                info.destine_realization = Some(sec2[pos + 7] as i64);
                info.destine_resolution = Some(u16_be(&sec2[pos + 8..pos + 10]) as i64);
                pos += 10;
            } else if dataset == 4 && pos + 8 <= sec2.len() {
                info.georef = parse_ascii_trimmed(&sec2[pos..pos + 8]);
                pos += 8;
            }
            if ver == 2 && pos + 2 <= sec2.len() {
                info.extensions
                    .push(("tilescheme".into(), u16_be(&sec2[pos..pos + 2]) as i64));
                pos += 2;
            }
        }
        14 | 15 => {
            if pos + 2 > sec2.len() {
                return Some(info);
            }
            info.extensions.push((
                "lcgcrLocalVersion".into(),
                u16_be(&sec2[pos..pos + 2]) as i64,
            ));
            pos += 2;
        }
        16 | 17 => {
            if pos + 2 > sec2.len() {
                return Some(info);
            }
            info.extensions.push((
                "wpmipLocalVersion".into(),
                u16_be(&sec2[pos..pos + 2]) as i64,
            ));
            pos += 2;
        }
        _ => {}
    }

    if pos + 2 > sec2.len() {
        return Some(info);
    }
    let ldn = u16_be(&sec2[pos..pos + 2]) as i64;
    info.local_definition_number = Some(ldn);
    pos += 2;
    if ldn == 0 {
        return Some(info);
    }

    match centre_for_local {
        98 => {
            if pos + 6 <= sec2.len() {
                let mc = u16_be(&sec2[pos..pos + 2]) as i64;
                let mt = u16_be(&sec2[pos + 2..pos + 4]) as i64;
                let ms = u16_be(&sec2[pos + 4..pos + 6]) as i64;
                info.mars_class_code = Some(mc);
                info.mars_type_code = Some(mt);
                info.mars_stream_code = Some(ms);
                info.mars_class = reg.mars_class(mc).map(str::to_string);
                info.mars_type = reg.mars_type(mt).map(str::to_string);
                info.mars_stream = reg.mars_stream(ms).map(str::to_string);
                pos += 6;
                if pos + 4 <= sec2.len() {
                    if let Some(ev) = parse_expver_bytes(&sec2[pos..pos + 4]) {
                        info.experiment_version_number = Some(ev);
                    }
                    pos += 4;
                }
            }
            parse_ecmwf_grib2_local_ext(ldn, &sec2[pos..], &mut info);
        }
        82 => {
            if pos + 11 <= sec2.len() {
                let mc = sec2[pos] as i64;
                let mt = sec2[pos + 1] as i64;
                let ms = u16_be(&sec2[pos + 2..pos + 4]) as i64;
                info.mars_class_code = Some(mc);
                info.mars_type_code = Some(mt);
                info.mars_stream_code = Some(ms);
                info.mars_class = reg.mars_class(mc).map(str::to_string);
                info.mars_type = reg.mars_type(mt).map(str::to_string);
                info.mars_stream = reg.mars_stream(ms).map(str::to_string);
                if let Some(ev) = parse_expver_bytes(&sec2[pos + 4..pos + 8]) {
                    info.experiment_version_number = Some(ev);
                }
                info.extensions
                    .push(("marsModel".into(), sec2[pos + 10] as i64));
                pos += 11;
                if ldn == 82 && pos < sec2.len() {
                    info.extensions
                        .push(("marsExperimentOffset".into(), sec2[pos] as i64));
                } else if ldn == 83 && pos + 7 <= sec2.len() {
                    info.extensions.push(("matchSort".into(), sec2[pos] as i64));
                    info.extensions
                        .push(("matchTimeRepres".into(), sec2[pos + 1] as i64));
                    info.extensions
                        .push(("matchLandType".into(), sec2[pos + 2] as i64));
                    info.extensions.push((
                        "matchAerosolBinNumber".into(),
                        u16_be(&sec2[pos + 3..pos + 5]) as i64,
                    ));
                    info.extensions
                        .push(("meanSize".into(), u16_be(&sec2[pos + 5..pos + 7]) as i64));
                }
            }
        }
        85 => {
            if matches!(ldn, 1 | 2) && pos + 56 <= sec2.len() {
                if let Some(clnoma) = parse_ascii_trimmed(&sec2[pos..pos + 16]) {
                    info.string_extensions.push(("CLNOMA".into(), clnoma));
                }
                info.extensions
                    .push(("INGRIB".into(), u64_be(&sec2[pos + 16..pos + 24]) as i64));
                info.extensions
                    .push(("LLCOSP".into(), u64_be(&sec2[pos + 24..pos + 32]) as i64));
                info.extensions
                    .push(("INBITS".into(), u64_be(&sec2[pos + 32..pos + 40]) as i64));
                let decode_signed8_wmo = |bytes: &[u8]| -> i64 {
                    let raw = u64_be(bytes);
                    if (raw & (1u64 << 63)) != 0 {
                        -((raw & !(1u64 << 63)) as i64)
                    } else {
                        raw as i64
                    }
                };
                info.extensions.push((
                    "FMULTM".into(),
                    decode_signed8_wmo(&sec2[pos + 40..pos + 48]),
                ));
                info.extensions.push((
                    "FMULTE".into(),
                    decode_signed8_wmo(&sec2[pos + 48..pos + 56]),
                ));
                if ldn == 2 && pos + 64 <= sec2.len() {
                    info.extensions
                        .push(("ICPLSIZE".into(), u64_be(&sec2[pos + 56..pos + 64]) as i64));
                }
            }
        }
        _ => {}
    }

    Some(info)
}

fn parse_ecmwf_grib2_local_ext(ldn: i64, tail: &[u8], info: &mut LocalSectionInfo) {
    match ldn {
        7 if tail.len() >= 4 => {
            info.extensions
                .push(("iterationNumber".into(), tail[0] as i64));
            info.extensions
                .push(("numberOfForecastsInEnsemble".into(), tail[1] as i64));
            info.extensions
                .push(("sensitiveAreaDomain".into(), tail[2] as i64));
            info.extensions
                .push(("diagnosticNumber".into(), tail[3] as i64));
        }
        11 if tail.len() >= 10 => {
            info.extensions
                .push(("yearOfAnalysis".into(), u16_be(&tail[0..2]) as i64));
            info.extensions
                .push(("monthOfAnalysis".into(), tail[2] as i64));
            info.extensions
                .push(("dayOfAnalysis".into(), tail[3] as i64));
            info.extensions
                .push(("hourOfAnalysis".into(), tail[4] as i64));
            info.extensions
                .push(("minuteOfAnalysis".into(), tail[5] as i64));
            info.extensions.push((
                "originatingCentreOfAnalysis".into(),
                u16_be(&tail[6..8]) as i64,
            ));
            info.extensions
                .push(("subcentreOfAnalysis".into(), u16_be(&tail[8..10]) as i64));
        }
        14 if tail.len() >= 4 => {
            info.extensions
                .push(("channelNumber".into(), u32_be(&tail[0..4]) as i64));
        }
        15 | 16 if tail.len() >= 4 => {
            info.extensions
                .push(("systemNumber".into(), u16_be(&tail[0..2]) as i64));
            info.extensions
                .push(("methodNumber".into(), u16_be(&tail[2..4]) as i64));
        }
        18 if tail.len() >= 6 => {
            info.extensions.push(("dataOrigin".into(), tail[0] as i64));
            if let Some(m) = parse_ascii_trimmed(&tail[1..5]) {
                info.string_extensions.push(("modelIdentifier".into(), m));
            }
            info.extensions
                .push(("consensusCount".into(), tail[5] as i64));
        }
        25 | 39 if tail.len() >= 3 => {
            info.extensions
                .push(("componentIndex".into(), tail[0] as i64));
            info.extensions
                .push(("numberOfComponents".into(), tail[1] as i64));
            info.extensions
                .push(("modelErrorType".into(), tail[2] as i64));
            if ldn == 39 && tail.len() >= 7 {
                info.extensions.push((
                    "offsetToEndOf4DvarWindow".into(),
                    u16_be(&tail[3..5]) as i64,
                ));
                info.extensions
                    .push(("lengthOf4DvarWindow".into(), u16_be(&tail[5..7]) as i64));
            }
        }
        26 if tail.len() >= 12 => {
            info.extensions
                .push(("referenceDate".into(), u32_be(&tail[0..4]) as i64));
            info.extensions
                .push(("climateDateFrom".into(), u32_be(&tail[4..8]) as i64));
            info.extensions
                .push(("climateDateTo".into(), u32_be(&tail[8..12]) as i64));
        }
        30 if tail.len() >= 20 => {
            info.extensions
                .push(("oceanAtmosphereCoupling".into(), tail[0] as i64));
            info.extensions
                .push(("legBaseDate".into(), u32_be(&tail[1..5]) as i64));
            info.extensions
                .push(("legBaseTime".into(), u16_be(&tail[5..7]) as i64));
            info.extensions.push(("legNumber".into(), tail[7] as i64));
            info.extensions
                .push(("referenceDate".into(), u32_be(&tail[8..12]) as i64));
            info.extensions
                .push(("climateDateFrom".into(), u32_be(&tail[12..16]) as i64));
            info.extensions
                .push(("climateDateTo".into(), u32_be(&tail[16..20]) as i64));
        }
        36 if tail.len() >= 4 => {
            info.extensions.push((
                "offsetToEndOf4DvarWindow".into(),
                u16_be(&tail[0..2]) as i64,
            ));
            info.extensions
                .push(("lengthOf4DvarWindow".into(), u16_be(&tail[2..4]) as i64));
        }
        38 if tail.len() >= 6 => {
            info.extensions
                .push(("iterationNumber".into(), tail[0] as i64));
            info.extensions
                .push(("totalNumberOfIterations".into(), tail[1] as i64));
            info.extensions.push((
                "offsetToEndOf4DvarWindow".into(),
                u16_be(&tail[2..4]) as i64,
            ));
            info.extensions
                .push(("lengthOf4DvarWindow".into(), u16_be(&tail[4..6]) as i64));
        }
        42 if tail.len() >= 2 => {
            info.extensions
                .push(("lcwfvSuiteName".into(), u16_be(&tail[0..2]) as i64));
        }
        52 if tail.len() >= 6 => {
            info.extensions
                .push(("targetFcstSystem".into(), u16_be(&tail[0..2]) as i64));
            info.extensions.push((
                "offsetToEndOf4DvarWindow".into(),
                u16_be(&tail[2..4]) as i64,
            ));
            info.extensions
                .push(("lengthOf4DvarWindow".into(), u16_be(&tail[4..6]) as i64));
        }
        60 if tail.len() >= 6 => {
            info.extensions
                .push(("yearOfAnalysis".into(), u16_be(&tail[0..2]) as i64));
            info.extensions
                .push(("monthOfAnalysis".into(), tail[2] as i64));
            info.extensions
                .push(("dayOfAnalysis".into(), tail[3] as i64));
            info.extensions
                .push(("hourOfAnalysis".into(), tail[4] as i64));
            info.extensions
                .push(("minuteOfAnalysis".into(), tail[5] as i64));
        }
        192 if !tail.is_empty() => {
            let n_sub = tail[0] as i64;
            info.extensions
                .push(("numberOfLocalDefinitions".into(), n_sub));
            if n_sub == 2 && tail.len() >= 2 {
                info.extensions
                    .push(("subLocalDefinitionNumber1".into(), tail[1] as i64));
            }
        }
        300 if tail.len() >= 5 => {
            info.extensions
                .push(("dimensionType".into(), tail[0] as i64));
            info.extensions
                .push(("dimensionNumber".into(), u16_be(&tail[1..3]) as i64));
            info.extensions
                .push(("totalNumberOfdimensions".into(), u16_be(&tail[3..5]) as i64));
        }
        _ => {}
    }
}

/// Parse GRIB1 Section 1 local bytes (`&sec1[40..]`) into [`LocalSectionInfo`].
pub fn parse_grib1_local(sec1: &[u8], reg: &Registry) -> Option<LocalSectionInfo> {
    if sec1.len() <= 40 {
        return None;
    }
    let centre = sec1[4] as i64;
    let sub_centre = sec1[25] as i64;
    let centre_for_local = if centre != 98 && sub_centre == 98 {
        98
    } else {
        centre
    };

    let mut info = LocalSectionInfo {
        centre_for_local,
        raw_bytes: sec1[40..].to_vec(),
        ..Default::default()
    };

    if centre_for_local != 98 {
        return Some(info);
    }

    let ldn = sec1[40] as i64;
    info.local_definition_number = Some(ldn);
    if sec1.len() >= 45 {
        let mc = sec1[41] as i64;
        let mt = sec1[42] as i64;
        let ms = u16_be(&sec1[43..45]) as i64;
        info.mars_class_code = Some(mc);
        info.mars_type_code = Some(mt);
        info.mars_stream_code = Some(ms);
        info.mars_class = reg.mars_class(mc).map(str::to_string);
        info.mars_type = reg.mars_type(mt).map(str::to_string);
        info.mars_stream = reg.mars_stream(ms).map(str::to_string);
        if sec1.len() >= 49 {
            info.experiment_version_number = parse_expver_bytes(&sec1[45..49]);
        }
    }

    match ldn {
        14 if sec1.len() >= 52 => {
            info.extensions
                .push(("channelNumber".into(), sec1[51] as i64));
        }
        15 if sec1.len() >= 57 => {
            info.extensions
                .push(("systemNumber".into(), u16_be(&sec1[51..53]) as i64));
            info.extensions
                .push(("methodNumber".into(), u16_be(&sec1[53..55]) as i64));
        }
        16 if sec1.len() >= 64 => {
            info.extensions
                .push(("systemNumber".into(), u16_be(&sec1[51..53]) as i64));
            info.extensions
                .push(("methodNumber".into(), u16_be(&sec1[53..55]) as i64));
            info.extensions
                .push(("verifyingMonth".into(), u32_be(&sec1[55..59]) as i64));
            info.extensions
                .push(("averagingPeriod".into(), sec1[59] as i64));
            info.extensions
                .push(("forecastMonth".into(), u16_be(&sec1[60..62]) as i64));
        }
        26 if sec1.len() >= 63 => {
            info.extensions
                .push(("referenceDate".into(), u32_be(&sec1[51..55]) as i64));
            info.extensions
                .push(("climateDateFrom".into(), u32_be(&sec1[55..59]) as i64));
            info.extensions
                .push(("climateDateTo".into(), u32_be(&sec1[59..63]) as i64));
        }
        30 if sec1.len() >= 74 => {
            info.extensions
                .push(("oceanAtmosphereCoupling".into(), sec1[51] as i64));
            info.extensions
                .push(("legBaseDate".into(), u32_be(&sec1[55..59]) as i64));
            info.extensions
                .push(("legBaseTime".into(), u16_be(&sec1[59..61]) as i64));
            info.extensions.push(("legNumber".into(), sec1[61] as i64));
            info.extensions
                .push(("referenceDate".into(), u32_be(&sec1[62..66]) as i64));
            info.extensions
                .push(("climateDateFrom".into(), u32_be(&sec1[66..70]) as i64));
            info.extensions
                .push(("climateDateTo".into(), u32_be(&sec1[70..74]) as i64));
        }
        36 if sec1.len() >= 55 => {
            info.extensions.push((
                "offsetToEndOf4DvarWindow".into(),
                u16_be(&sec1[51..53]) as i64,
            ));
            info.extensions
                .push(("lengthOf4DvarWindow".into(), u16_be(&sec1[53..55]) as i64));
        }
        192 if sec1.len() >= 52 => {
            info.extensions
                .push(("numberOfLocalDefinitions".into(), sec1[51] as i64));
            if sec1[51] == 2 && sec1.len() >= 55 {
                info.extensions
                    .push(("subLocalDefinitionNumber1".into(), sec1[54] as i64));
            }
        }
        _ => {}
    }

    Some(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grib2_sec2_ecmwf_and_destine_parsing() {
        let reg = Registry::global();

        // Standard ECMWF Section 2: ldn=1, class=ea(23), type=an(2), stream=enda(1030), expver="0005"
        let sec2 = hex_to_bytes("0000001102000100170002040630303035");
        let parsed = parse_grib2_section2(&sec2, 98, 0, 0, reg).unwrap();
        assert_eq!(parsed.local_definition_number, Some(1));
        assert_eq!(parsed.mars_class_code, Some(23));
        assert_eq!(parsed.mars_class.as_deref(), Some("ea"));
        assert_eq!(parsed.mars_type_code, Some(2));
        assert_eq!(parsed.mars_type.as_deref(), Some("an"));
        assert_eq!(parsed.mars_stream_code, Some(1030));
        assert_eq!(parsed.mars_stream.as_deref(), Some("enda"));
        assert_eq!(parsed.experiment_version_number.as_deref(), Some("0005"));
        assert_eq!(parsed.raw_slice(), sec2.as_slice());

        // DestinE climate-dt (ps=12, dataset=1, generation=2, ldn=1, class=ea, type=an, stream=oper, expver="0009")
        let destine =
            hex_to_bytes("0000001f020001000100000000020000ff0000000100170002040130303039");
        let dp = parse_grib2_section2(&destine, 98, 0, 12, reg).unwrap();
        assert_eq!(dp.destine_dataset, Some(1));
        assert_eq!(dp.generation, Some(2));
        assert_eq!(dp.local_definition_number, Some(1));
        assert_eq!(dp.mars_class.as_deref(), Some("ea"));
        assert_eq!(dp.experiment_version_number.as_deref(), Some("0009"));

        // UERRA (ps=8, uerraLocalVersion=1, expver="0002", ldn=1, class=29, type=2, stream=1025, expver="0001")
        let uerra = hex_to_bytes("00000017020001303030320001001d0002040130303031");
        let up = parse_grib2_section2(&uerra, 98, 0, 8, reg).unwrap();
        assert_eq!(up.local_definition_number, Some(1));
        assert_eq!(up.mars_class_code, Some(29));
        assert_eq!(up.experiment_version_number.as_deref(), Some("0001"));
    }

    #[test]
    fn grib1_local_parsing() {
        let reg = Registry::global();
        let mut s1 = vec![0u8; 60];
        s1[4] = 98; // centre
        s1[40] = 15; // ldn = 15 (seasonal)
        s1[41] = 23; // ea
        s1[42] = 2; // an
        s1[43..45].copy_from_slice(&1030u16.to_be_bytes()); // enda
        s1[45..49].copy_from_slice(b"0007");
        s1[49..51].copy_from_slice(&3u16.to_be_bytes()); // number
        s1[51..53].copy_from_slice(&5u16.to_be_bytes()); // systemNumber
        s1[53..55].copy_from_slice(&1u16.to_be_bytes()); // methodNumber
        s1[55..57].copy_from_slice(&51u16.to_be_bytes()); // totalNumber

        let parsed = parse_grib1_local(&s1, reg).unwrap();
        assert_eq!(parsed.local_definition_number, Some(15));
        assert_eq!(parsed.mars_class.as_deref(), Some("ea"));
        assert_eq!(parsed.mars_type.as_deref(), Some("an"));
        assert_eq!(parsed.mars_stream.as_deref(), Some("enda"));
        assert_eq!(parsed.experiment_version_number.as_deref(), Some("0007"));
        assert_eq!(parsed.extension_int("systemNumber"), Some(5));
        assert_eq!(parsed.extension_int("methodNumber"), Some(1));
        assert_eq!(parsed.raw_slice(), &s1[40..]);

        // ldn=17 (SST/sea-ice): number is defined at byte 49, totalNumber is undefined
        // even when byte 50 is non-zero.
        let mut s1_17 = vec![0u8; 96];
        s1_17[4] = 98;
        s1_17[40] = 17;
        s1_17[41] = 23;
        s1_17[42] = 2;
        s1_17[43..45].copy_from_slice(&1025u16.to_be_bytes());
        s1_17[45..49].copy_from_slice(b"0001");
        s1_17[49] = 0;
        s1_17[50] = 51;
        let hdr_17 = scan_grib1_local_header(&s1_17);
        assert_eq!(hdr_17.local_definition_number, Some(17));
        assert_eq!(hdr_17.number, Some(0));
        assert_eq!(hdr_17.total_number, None);

        // ldn=23 (coupled means): 2-byte number at [49..51], 2-byte totalNumber at [80..82]
        let mut s1_23 = vec![0u8; 84];
        s1_23[4] = 98;
        s1_23[40] = 23;
        s1_23[49..51].copy_from_slice(&300u16.to_be_bytes());
        s1_23[80..82].copy_from_slice(&400u16.to_be_bytes());
        let hdr_23 = scan_grib1_local_header(&s1_23);
        assert_eq!(hdr_23.local_definition_number, Some(23));
        assert_eq!(hdr_23.number, Some(300));
        assert_eq!(hdr_23.total_number, Some(400));
    }

    fn hex_to_bytes(hex: &str) -> Vec<u8> {
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn eccodes_250_live_sec2_and_grib1_local_cross_check() {
        use crate::header::GribFile;
        use std::process::Command;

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

# GRIB2 ECMWF local definitions
for ldn, extra in [
    (1, {}),
    (15, {'systemNumber': 5, 'methodNumber': 2}),
    (26, {'referenceDate': 20200101, 'climateDateFrom': 19900101, 'climateDateTo': 20101231}),
    (36, {'offsetToEndOf4DvarWindow': 12, 'lengthOf4DvarWindow': 24}),
]:
    gid = eccodes.codes_grib_new_from_samples('GRIB2')
    eccodes.codes_set(gid, 'centre', 98)
    eccodes.codes_set(gid, 'grib2LocalSectionPresent', 1)
    eccodes.codes_set(gid, 'grib2LocalSectionNumber', ldn)
    eccodes.codes_set(gid, 'marsClass', 'ea')
    eccodes.codes_set(gid, 'marsType', 'fc')
    eccodes.codes_set(gid, 'marsStream', 'enfo')
    eccodes.codes_set(gid, 'experimentVersionNumber', '0042')
    for k, v in extra.items():
        eccodes.codes_set(gid, k, v)
    msg = eccodes.codes_get_message(gid)
    eccodes.codes_release(gid)
    print(f'g2_{ldn}:{msg.hex()}')

# GRIB1 ECMWF local definitions audited for number / totalNumber parity
for ldn in [1, 2, 12, 14, 15, 16, 17, 18, 23, 26, 30, 32, 36]:
    gid = eccodes.codes_grib_new_from_samples('GRIB1')
    eccodes.codes_set(gid, 'centre', 98)
    eccodes.codes_set(gid, 'setLocalDefinition', 1)
    eccodes.codes_set(gid, 'localDefinitionNumber', ldn)
    num_key = 'clusterNumber' if ldn in (2, 32) else 'perturbationNumber'
    tot_key = 'totalNumberOfClusters' if ldn in (2, 32) else 'numberOfForecastsInEnsemble'
    eccodes.codes_set(gid, num_key, 0 if ldn == 17 else 7)
    eccodes.codes_set(gid, tot_key, 51)
    exp_num = eccodes.codes_get(gid, 'number') if eccodes.codes_is_defined(gid, 'number') else -1
    exp_tot = eccodes.codes_get(gid, 'totalNumber') if eccodes.codes_is_defined(gid, 'totalNumber') else -1
    msg = eccodes.codes_get_message(gid)
    eccodes.codes_release(gid)
    print(f'g1_audit_{ldn}:{exp_num}:{exp_tot}:{msg.hex()}')

# GRIB1 ECMWF local definition 15
gid = eccodes.codes_grib_new_from_samples('GRIB1')
eccodes.codes_set(gid, 'centre', 98)
eccodes.codes_set(gid, 'setLocalDefinition', 1)
eccodes.codes_set(gid, 'localDefinitionNumber', 15)
eccodes.codes_set(gid, 'marsClass', 'ea')
eccodes.codes_set(gid, 'marsType', 'pf')
eccodes.codes_set(gid, 'marsStream', 'enda')
eccodes.codes_set(gid, 'experimentVersionNumber', '0009')
eccodes.codes_set(gid, 'perturbationNumber', 7)
eccodes.codes_set(gid, 'systemNumber', 3)
eccodes.codes_set(gid, 'methodNumber', 4)
eccodes.codes_set(gid, 'numberOfForecastsInEnsemble', 51)
msg = eccodes.codes_get_message(gid)
eccodes.codes_release(gid)
print(f'g1_15:{msg.hex()}')
"#;

        let out = Command::new("python3")
            .args(["-B", "-c", py])
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .output()
            .expect("spawn python3");
        assert!(out.status.success());

        let reg = Registry::global();
        let stdout = String::from_utf8(out.stdout).unwrap();
        let mut seen = 0usize;
        for line in stdout.lines() {
            if let Some(rest) = line.strip_prefix("g1_audit_") {
                let parts: Vec<&str> = rest.splitn(4, ':').collect();
                assert_eq!(parts.len(), 4);
                let ldn: i64 = parts[0].parse().unwrap();
                let exp_num: i64 = parts[1].parse().unwrap();
                let exp_tot: i64 = parts[2].parse().unwrap();
                let raw = hex_to_bytes(parts[3]);
                let gf = GribFile::from_bytes(raw);
                let metas = gf.resolve_all_meta(reg, false, false);
                assert_eq!(metas.len(), 1);
                assert_eq!(
                    metas[0].number,
                    (exp_num >= 0).then_some(exp_num),
                    "number mismatch for GRIB1 ldn={ldn}"
                );
                assert_eq!(
                    metas[0].total_number,
                    (exp_tot >= 0).then_some(exp_tot),
                    "total_number mismatch for GRIB1 ldn={ldn}"
                );
                if ldn == 17 {
                    assert_eq!(metas[0].number, Some(0));
                    assert_eq!(metas[0].total_number, None);
                }
                seen += 1;
                continue;
            }
            let Some((tag, hx)) = line.split_once(':') else {
                continue;
            };
            let raw = hex_to_bytes(hx);
            let gf = GribFile::from_bytes(raw);
            let metas = gf.resolve_all_meta(reg, false, false);
            assert_eq!(metas.len(), 1);
            let loc = metas[0].local.as_ref().expect("local should be parsed");

            if let Some(ldn_str) = tag.strip_prefix("g2_") {
                let ldn: i64 = ldn_str.parse().unwrap();
                assert_eq!(loc.local_definition_number, Some(ldn));
                assert_eq!(loc.mars_class.as_deref(), Some("ea"));
                assert_eq!(loc.mars_type.as_deref(), Some("fc"));
                assert_eq!(loc.mars_stream.as_deref(), Some("enfo"));
                assert_eq!(loc.experiment_version_number.as_deref(), Some("0042"));
                assert!(gf.submessage_section2_bytes(0).is_some());
                assert_eq!(gf.submessage_section2_bytes(0).unwrap(), loc.raw_slice());
                if ldn == 15 {
                    assert_eq!(loc.extension_int("systemNumber"), Some(5));
                    assert_eq!(loc.extension_int("methodNumber"), Some(2));
                } else if ldn == 26 {
                    assert_eq!(loc.extension_int("referenceDate"), Some(20200101));
                    assert_eq!(loc.extension_int("climateDateFrom"), Some(19900101));
                    assert_eq!(loc.extension_int("climateDateTo"), Some(20101231));
                } else if ldn == 36 {
                    assert_eq!(loc.extension_int("offsetToEndOf4DvarWindow"), Some(12));
                    assert_eq!(loc.extension_int("lengthOf4DvarWindow"), Some(24));
                }
            } else if tag == "g1_15" {
                assert_eq!(loc.local_definition_number, Some(15));
                assert_eq!(loc.mars_class.as_deref(), Some("ea"));
                assert_eq!(loc.mars_type.as_deref(), Some("pf"));
                assert_eq!(loc.mars_stream.as_deref(), Some("enda"));
                assert_eq!(loc.experiment_version_number.as_deref(), Some("0009"));
                assert_eq!(metas[0].number, Some(7));
                assert_eq!(metas[0].total_number, Some(51));
                assert_eq!(loc.extension_int("systemNumber"), Some(3));
                assert_eq!(loc.extension_int("methodNumber"), Some(4));
                assert!(gf.submessage_section2_bytes(0).is_none());
                assert_eq!(gf.submessage_local_bytes(0).unwrap(), loc.raw_slice());
            }
            seen += 1;
        }
        assert_eq!(seen, 18);
    }

    #[test]
    fn smhi_82_and_lfpw_85_sec2_extensions() {
        let reg = Registry::global();

        // Centre 82 (SMHI), ldn=83
        let mut s2_82 = vec![0u8; 5 + 2 + 11 + 7];
        let l82 = s2_82.len() as u32;
        s2_82[0..4].copy_from_slice(&l82.to_be_bytes());
        s2_82[4] = 2;
        s2_82[5..7].copy_from_slice(&83u16.to_be_bytes());
        s2_82[7] = 23; // marsClass
        s2_82[8] = 2; // marsType
        s2_82[9..11].copy_from_slice(&1025u16.to_be_bytes()); // marsStream
        s2_82[11..15].copy_from_slice(b"0003");
        s2_82[17] = 9; // marsModel
        s2_82[18] = 1; // matchSort
        s2_82[19] = 2; // matchTimeRepres
        s2_82[20] = 3; // matchLandType
        s2_82[21..23].copy_from_slice(&4u16.to_be_bytes()); // matchAerosolBinNumber
        s2_82[23..25].copy_from_slice(&500u16.to_be_bytes()); // meanSize

        let p82 = parse_grib2_section2(&s2_82, 82, 0, 0, reg).unwrap();
        assert_eq!(p82.centre_for_local, 82);
        assert_eq!(p82.local_definition_number, Some(83));
        assert_eq!(p82.experiment_version_number.as_deref(), Some("0003"));
        assert_eq!(p82.extension_int("marsModel"), Some(9));
        assert_eq!(p82.extension_int("matchAerosolBinNumber"), Some(4));
        assert_eq!(p82.extension_int("meanSize"), Some(500));

        // Centre 85 (LFPW), ldn=2
        let mut s2_85 = vec![0u8; 5 + 2 + 64];
        let l85 = s2_85.len() as u32;
        s2_85[0..4].copy_from_slice(&l85.to_be_bytes());
        s2_85[4] = 2;
        s2_85[5..7].copy_from_slice(&2u16.to_be_bytes());
        s2_85[7..23].copy_from_slice(b"SURFTEMPERATURE ");
        s2_85[23..31].copy_from_slice(&2u64.to_be_bytes()); // INGRIB
        s2_85[31..39].copy_from_slice(&0u64.to_be_bytes()); // LLCOSP
        s2_85[39..47].copy_from_slice(&16u64.to_be_bytes()); // INBITS
        s2_85[47..55].copy_from_slice(&1i64.to_be_bytes()); // FMULTM
        s2_85[55..63].copy_from_slice(&0i64.to_be_bytes()); // FMULTE
        s2_85[63..71].copy_from_slice(&4096u64.to_be_bytes()); // ICPLSIZE

        let p85 = parse_grib2_section2(&s2_85, 85, 0, 0, reg).unwrap();
        assert_eq!(p85.centre_for_local, 85);
        assert_eq!(p85.extension_str("CLNOMA"), Some("SURFTEMPERATURE"));
        assert_eq!(p85.extension_int("INBITS"), Some(16));
        assert_eq!(p85.extension_int("ICPLSIZE"), Some(4096));
    }

    #[test]
    fn mf_sign_magnitude_grib1_ldn30_and_uerra_expver_guard() {
        let reg = Registry::global();

        // 1. Meteo-France (centre=85, ldn=1) FMULTM=-42, FMULTE=-3 in sign-magnitude
        let mut s2_85 = vec![0u8; 5 + 2 + 56];
        let l85 = s2_85.len() as u32;
        s2_85[0..4].copy_from_slice(&l85.to_be_bytes());
        s2_85[4] = 2;
        s2_85[5..7].copy_from_slice(&1u16.to_be_bytes());
        s2_85[47..55].copy_from_slice(&(0x8000_0000_0000_0000u64 | 42).to_be_bytes());
        s2_85[55..63].copy_from_slice(&(0x8000_0000_0000_0000u64 | 3).to_be_bytes());
        let p85 = parse_grib2_section2(&s2_85, 85, 0, 0, reg).unwrap();
        assert_eq!(p85.extension_int("FMULTM"), Some(-42));
        assert_eq!(p85.extension_int("FMULTE"), Some(-3));

        // Zero and positive values
        s2_85[47..55].copy_from_slice(&0x8000_0000_0000_0000u64.to_be_bytes());
        s2_85[55..63].copy_from_slice(&42u64.to_be_bytes());
        let p85_pos = parse_grib2_section2(&s2_85, 85, 0, 0, reg).unwrap();
        assert_eq!(p85_pos.extension_int("FMULTM"), Some(0));
        assert_eq!(p85_pos.extension_int("FMULTE"), Some(42));

        // 2. GRIB1 ECMWF ldn=30 offsets (sec1[55..74])
        let mut sec1 = vec![0u8; 74];
        sec1[4] = 98;
        sec1[40] = 30;
        sec1[45..49].copy_from_slice(b"0001");
        sec1[49] = 1; // number
        sec1[50] = 5; // totalNumber
        sec1[51] = 1; // oceanAtmosphereCoupling
        sec1[55..59].copy_from_slice(&20200101u32.to_be_bytes());
        sec1[59..61].copy_from_slice(&1200u16.to_be_bytes());
        sec1[61] = 2;
        sec1[62..66].copy_from_slice(&20200101u32.to_be_bytes());
        sec1[66..70].copy_from_slice(&19900101u32.to_be_bytes());
        sec1[70..74].copy_from_slice(&20101231u32.to_be_bytes());
        let l30 = parse_grib1_local(&sec1, reg).unwrap();
        assert_eq!(l30.extension_int("oceanAtmosphereCoupling"), Some(1));
        assert_eq!(l30.extension_int("legBaseDate"), Some(20200101));
        assert_eq!(l30.extension_int("legBaseTime"), Some(1200));
        assert_eq!(l30.extension_int("legNumber"), Some(2));
        assert_eq!(l30.extension_int("referenceDate"), Some(20200101));
        assert_eq!(l30.extension_int("climateDateFrom"), Some(19900101));
        assert_eq!(l30.extension_int("climateDateTo"), Some(20101231));

        // 3. UERRA prefix expver must not be clobbered by trailing null ECMWF expver bytes
        let mut s2_uerra = vec![0u8; 5 + 6 + 2 + 10];
        let lu = s2_uerra.len() as u32;
        s2_uerra[0..4].copy_from_slice(&lu.to_be_bytes());
        s2_uerra[4] = 2;
        s2_uerra[5..7].copy_from_slice(&1u16.to_be_bytes()); // uerraLocalVersion
        s2_uerra[7..11].copy_from_slice(b"uera"); // prefix expver
        s2_uerra[11..13].copy_from_slice(&1u16.to_be_bytes()); // ldn = 1
                                                               // trailing ECMWF expver bytes [19..23] remain all-zero
        let hdr = scan_grib2_sec2_header(&s2_uerra, 98, 0, 8);
        assert_eq!(hdr.expver_bytes, Some(*b"uera"));
    }
}
