//! Deterministic compact binary format (`GXRG` v1) for compiled `ecCodes` registries.

use std::io::{Cursor, Read, Write};
use thiserror::Error;

pub const MAGIC: [u8; 4] = *b"GXRG";
pub const FORMAT_VERSION: u32 = 1;

pub const EDITION_GRIB1: u8 = 1;
pub const EDITION_GRIB2: u8 = 2;

pub type ModeMask = u8;
pub const MODE_MAIN: ModeMask = 1 << 0;
pub const MODE_LTE33: ModeMask = 1 << 1;
pub const MODE_CHEMSPLIT: ModeMask = 1 << 2;
pub const MODE_LEGACY: ModeMask = 1 << 3;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ConceptKind {
    ParamId = 0,
    ShortName = 1,
    Name = 2,
    Units = 3,
    CfName = 4,
    CfVarName = 5,
    TypeOfLevel = 6,
    StepType = 7,
    Mtg2Switch = 8,
    Mtg2SwitchViaTv = 9,
    UnstructuredGridType = 10,
    UnstructuredGridSubtype = 11,
}

impl ConceptKind {
    pub fn from_u8(v: u8) -> Result<Self, FormatError> {
        match v {
            0 => Ok(Self::ParamId),
            1 => Ok(Self::ShortName),
            2 => Ok(Self::Name),
            3 => Ok(Self::Units),
            4 => Ok(Self::CfName),
            5 => Ok(Self::CfVarName),
            6 => Ok(Self::TypeOfLevel),
            7 => Ok(Self::StepType),
            8 => Ok(Self::Mtg2Switch),
            9 => Ok(Self::Mtg2SwitchViaTv),
            10 => Ok(Self::UnstructuredGridType),
            11 => Ok(Self::UnstructuredGridSubtype),
            _ => Err(FormatError::InvalidTag("ConceptKind", v)),
        }
    }

    pub fn filename_stem(self) -> &'static str {
        match self {
            Self::ParamId => "paramId",
            Self::ShortName => "shortName",
            Self::Name => "name",
            Self::Units => "units",
            Self::CfName => "cfName",
            Self::CfVarName => "cfVarName",
            Self::TypeOfLevel => "typeOfLevel",
            Self::StepType => "stepType",
            Self::Mtg2Switch => "MTG2SwitchConcept",
            Self::Mtg2SwitchViaTv => "MTG2SwitchViaTablesVersionConcept",
            Self::UnstructuredGridType => "unstructuredGridType",
            Self::UnstructuredGridSubtype => "unstructuredGridSubtype",
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CodeTableKind {
    Centre = 0,
    Grib1LevelType = 1,
    Grib1TimeUnit = 2,
    Grib1TimeRangeIndicator = 3,
    Grib1GridDef = 4,
    Grib1ParamTable = 5,
    Grib2DataType = 6,
    Grib2GridDef = 7,
    Grib2TimeUnit = 8,
    Grib2StatProc = 9,
    MarsClass = 10,
    MarsType = 11,
    MarsStream = 12,
    Grib2LocalSectionNumber = 13,
}

impl CodeTableKind {
    pub fn from_u8(v: u8) -> Result<Self, FormatError> {
        match v {
            0 => Ok(Self::Centre),
            1 => Ok(Self::Grib1LevelType),
            2 => Ok(Self::Grib1TimeUnit),
            3 => Ok(Self::Grib1TimeRangeIndicator),
            4 => Ok(Self::Grib1GridDef),
            5 => Ok(Self::Grib1ParamTable),
            6 => Ok(Self::Grib2DataType),
            7 => Ok(Self::Grib2GridDef),
            8 => Ok(Self::Grib2TimeUnit),
            9 => Ok(Self::Grib2StatProc),
            10 => Ok(Self::MarsClass),
            11 => Ok(Self::MarsType),
            12 => Ok(Self::MarsStream),
            13 => Ok(Self::Grib2LocalSectionNumber),
            _ => Err(FormatError::InvalidTag("CodeTableKind", v)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CondValueBin {
    Int(i64),
    FloatBits(u64),
    Str(u32),
    Missing,
    IntArray(Vec<i64>),
    OneOfInt(Vec<i64>),
    OneOfStr(Vec<u32>),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PredicateDef {
    pub conditions: Vec<(u16, CondValueBin)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeDef {
    pub edition: u8,
    pub name: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuleEntry {
    pub pred_id: u32,
    pub value: u32,
    pub mode_mask: ModeMask,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConceptList {
    pub edition: u8,
    pub scope_id: u16,
    pub kind: ConceptKind,
    pub rules: Vec<RuleEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeTableEntryBin {
    pub code: i64,
    pub abbrev: u32,
    pub title: u32,
    pub units: u32, // u32::MAX if None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeTableDef {
    pub edition: u8,
    pub kind: CodeTableKind,
    pub sub_id1: i64,
    pub sub_id2: i64,
    pub entries: Vec<CodeTableEntryBin>,
}

#[derive(Debug, Clone)]
pub struct EncodedRegistry {
    pub eccodes_version: u32,
    pub strings: Vec<String>,
    pub keys: Vec<u32>,
    pub predicates: Vec<PredicateDef>,
    pub scopes: Vec<ScopeDef>,
    pub concept_lists: Vec<ConceptList>,
    pub code_tables: Vec<CodeTableDef>,
}

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("invalid registry magic header")]
    BadMagic,
    #[error("unsupported registry version {0}")]
    UnsupportedVersion(u32),
    #[error("invalid tag for {0}: {1}")]
    InvalidTag(&'static str, u8),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("UTF-8 error: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
}

fn write_var_u64(w: &mut impl Write, mut v: u64) -> std::io::Result<()> {
    while v >= 0x80 {
        w.write_all(&[((v as u8) & 0x7f) | 0x80])?;
        v >>= 7;
    }
    w.write_all(&[v as u8])
}

fn read_var_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut res = 0u64;
    let mut shift = 0u32;
    loop {
        let mut b = [0u8; 1];
        r.read_exact(&mut b)?;
        let byte = b[0];
        res |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(res);
        }
        shift += 7;
        if shift >= 64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "varint overflow",
            ));
        }
    }
}

fn zigzag_enc(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

fn zigzag_dec(v: u64) -> i64 {
    ((v >> 1) as i64) ^ (-((v & 1) as i64))
}

impl EncodedRegistry {
    pub fn to_bytes(&self) -> Result<Vec<u8>, FormatError> {
        let mut out = Vec::with_capacity(256 * 1024);
        out.write_all(&MAGIC)?;
        out.write_all(&FORMAT_VERSION.to_le_bytes())?;
        write_var_u64(&mut out, self.eccodes_version as u64)?;

        write_var_u64(&mut out, self.strings.len() as u64)?;
        for s in &self.strings {
            let b = s.as_bytes();
            write_var_u64(&mut out, b.len() as u64)?;
            out.write_all(b)?;
        }

        write_var_u64(&mut out, self.keys.len() as u64)?;
        for &k in &self.keys {
            write_var_u64(&mut out, k as u64)?;
        }

        write_var_u64(&mut out, self.predicates.len() as u64)?;
        for p in &self.predicates {
            write_var_u64(&mut out, p.conditions.len() as u64)?;
            for (kid, val) in &p.conditions {
                write_var_u64(&mut out, *kid as u64)?;
                match val {
                    CondValueBin::Int(v) => {
                        out.write_all(&[0])?;
                        write_var_u64(&mut out, zigzag_enc(*v))?;
                    }
                    CondValueBin::FloatBits(bits) => {
                        out.write_all(&[1])?;
                        out.write_all(&bits.to_le_bytes())?;
                    }
                    CondValueBin::Str(sid) => {
                        out.write_all(&[2])?;
                        write_var_u64(&mut out, *sid as u64)?;
                    }
                    CondValueBin::Missing => {
                        out.write_all(&[3])?;
                    }
                    CondValueBin::IntArray(arr) => {
                        out.write_all(&[4])?;
                        write_var_u64(&mut out, arr.len() as u64)?;
                        for &item in arr {
                            write_var_u64(&mut out, zigzag_enc(item))?;
                        }
                    }
                    CondValueBin::OneOfInt(arr) => {
                        out.write_all(&[5])?;
                        write_var_u64(&mut out, arr.len() as u64)?;
                        for &item in arr {
                            write_var_u64(&mut out, zigzag_enc(item))?;
                        }
                    }
                    CondValueBin::OneOfStr(arr) => {
                        out.write_all(&[6])?;
                        write_var_u64(&mut out, arr.len() as u64)?;
                        for &sid in arr {
                            write_var_u64(&mut out, sid as u64)?;
                        }
                    }
                }
            }
        }

        write_var_u64(&mut out, self.scopes.len() as u64)?;
        for sc in &self.scopes {
            out.write_all(&[sc.edition])?;
            write_var_u64(&mut out, sc.name as u64)?;
        }

        write_var_u64(&mut out, self.concept_lists.len() as u64)?;
        for cl in &self.concept_lists {
            out.write_all(&[cl.edition])?;
            write_var_u64(&mut out, cl.scope_id as u64)?;
            out.write_all(&[cl.kind as u8])?;
            write_var_u64(&mut out, cl.rules.len() as u64)?;
            let mut prev_pred: i64 = 0;
            for r in &cl.rules {
                let pid = r.pred_id as i64;
                write_var_u64(&mut out, zigzag_enc(pid - prev_pred))?;
                prev_pred = pid;
            }
            for r in &cl.rules {
                write_var_u64(&mut out, r.value as u64)?;
            }
            for r in &cl.rules {
                out.write_all(&[r.mode_mask])?;
            }
        }

        write_var_u64(&mut out, self.code_tables.len() as u64)?;
        for ct in &self.code_tables {
            out.write_all(&[ct.edition, ct.kind as u8])?;
            write_var_u64(&mut out, zigzag_enc(ct.sub_id1))?;
            write_var_u64(&mut out, zigzag_enc(ct.sub_id2))?;
            write_var_u64(&mut out, ct.entries.len() as u64)?;
            for e in &ct.entries {
                write_var_u64(&mut out, zigzag_enc(e.code))?;
                write_var_u64(&mut out, e.abbrev as u64)?;
                write_var_u64(&mut out, e.title as u64)?;
                let units_enc = if e.units == u32::MAX {
                    0
                } else {
                    e.units as u64 + 1
                };
                write_var_u64(&mut out, units_enc)?;
            }
        }

        Ok(out)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, FormatError> {
        let mut r = Cursor::new(data);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if magic != MAGIC {
            return Err(FormatError::BadMagic);
        }
        let mut ver_bytes = [0u8; 4];
        r.read_exact(&mut ver_bytes)?;
        let version = u32::from_le_bytes(ver_bytes);
        if version != FORMAT_VERSION {
            return Err(FormatError::UnsupportedVersion(version));
        }
        let eccodes_version = read_var_u64(&mut r)? as u32;

        let str_len = read_var_u64(&mut r)? as usize;
        let mut strings = Vec::with_capacity(str_len);
        for _ in 0..str_len {
            let n = read_var_u64(&mut r)? as usize;
            let mut buf = vec![0u8; n];
            r.read_exact(&mut buf)?;
            strings.push(String::from_utf8(buf)?);
        }

        let keys_len = read_var_u64(&mut r)? as usize;
        let mut keys = Vec::with_capacity(keys_len);
        for _ in 0..keys_len {
            keys.push(read_var_u64(&mut r)? as u32);
        }

        let preds_len = read_var_u64(&mut r)? as usize;
        let mut predicates = Vec::with_capacity(preds_len);
        for _ in 0..preds_len {
            let clen = read_var_u64(&mut r)? as usize;
            let mut conditions = Vec::with_capacity(clen);
            for _ in 0..clen {
                let kid = read_var_u64(&mut r)? as u16;
                let mut tag = [0u8; 1];
                r.read_exact(&mut tag)?;
                let val = match tag[0] {
                    0 => CondValueBin::Int(zigzag_dec(read_var_u64(&mut r)?)),
                    1 => {
                        let mut b = [0u8; 8];
                        r.read_exact(&mut b)?;
                        CondValueBin::FloatBits(u64::from_le_bytes(b))
                    }
                    2 => CondValueBin::Str(read_var_u64(&mut r)? as u32),
                    3 => CondValueBin::Missing,
                    4 => {
                        let alen = read_var_u64(&mut r)? as usize;
                        let mut arr = Vec::with_capacity(alen);
                        for _ in 0..alen {
                            arr.push(zigzag_dec(read_var_u64(&mut r)?));
                        }
                        CondValueBin::IntArray(arr)
                    }
                    5 => {
                        let alen = read_var_u64(&mut r)? as usize;
                        let mut arr = Vec::with_capacity(alen);
                        for _ in 0..alen {
                            arr.push(zigzag_dec(read_var_u64(&mut r)?));
                        }
                        CondValueBin::OneOfInt(arr)
                    }
                    6 => {
                        let alen = read_var_u64(&mut r)? as usize;
                        let mut arr = Vec::with_capacity(alen);
                        for _ in 0..alen {
                            arr.push(read_var_u64(&mut r)? as u32);
                        }
                        CondValueBin::OneOfStr(arr)
                    }
                    other => return Err(FormatError::InvalidTag("CondValueBin", other)),
                };
                conditions.push((kid, val));
            }
            predicates.push(PredicateDef { conditions });
        }

        let scopes_len = read_var_u64(&mut r)? as usize;
        let mut scopes = Vec::with_capacity(scopes_len);
        for _ in 0..scopes_len {
            let mut ed = [0u8; 1];
            r.read_exact(&mut ed)?;
            let name = read_var_u64(&mut r)? as u32;
            scopes.push(ScopeDef {
                edition: ed[0],
                name,
            });
        }

        let cl_len = read_var_u64(&mut r)? as usize;
        let mut concept_lists = Vec::with_capacity(cl_len);
        for _ in 0..cl_len {
            let mut ed = [0u8; 1];
            r.read_exact(&mut ed)?;
            let scope_id = read_var_u64(&mut r)? as u16;
            let mut kind_b = [0u8; 1];
            r.read_exact(&mut kind_b)?;
            let kind = ConceptKind::from_u8(kind_b[0])?;
            let rlen = read_var_u64(&mut r)? as usize;
            let mut pred_ids = Vec::with_capacity(rlen);
            let mut prev_pred: i64 = 0;
            for _ in 0..rlen {
                let pid = prev_pred + zigzag_dec(read_var_u64(&mut r)?);
                prev_pred = pid;
                pred_ids.push(pid as u32);
            }
            let mut values = Vec::with_capacity(rlen);
            for _ in 0..rlen {
                values.push(read_var_u64(&mut r)? as u32);
            }
            let mut masks = vec![0u8; rlen];
            r.read_exact(&mut masks)?;
            let mut rules = Vec::with_capacity(rlen);
            for i in 0..rlen {
                rules.push(RuleEntry {
                    pred_id: pred_ids[i],
                    value: values[i],
                    mode_mask: masks[i],
                });
            }
            concept_lists.push(ConceptList {
                edition: ed[0],
                scope_id,
                kind,
                rules,
            });
        }

        let ct_len = read_var_u64(&mut r)? as usize;
        let mut code_tables = Vec::with_capacity(ct_len);
        for _ in 0..ct_len {
            let mut hdr = [0u8; 2];
            r.read_exact(&mut hdr)?;
            let kind = CodeTableKind::from_u8(hdr[1])?;
            let sub_id1 = zigzag_dec(read_var_u64(&mut r)?);
            let sub_id2 = zigzag_dec(read_var_u64(&mut r)?);
            let elen = read_var_u64(&mut r)? as usize;
            let mut entries = Vec::with_capacity(elen);
            for _ in 0..elen {
                let code = zigzag_dec(read_var_u64(&mut r)?);
                let abbrev = read_var_u64(&mut r)? as u32;
                let title = read_var_u64(&mut r)? as u32;
                let units_enc = read_var_u64(&mut r)?;
                let units = if units_enc == 0 {
                    u32::MAX
                } else {
                    (units_enc - 1) as u32
                };
                entries.push(CodeTableEntryBin {
                    code,
                    abbrev,
                    title,
                    units,
                });
            }
            code_tables.push(CodeTableDef {
                edition: hdr[0],
                kind,
                sub_id1,
                sub_id2,
                entries,
            });
        }

        Ok(Self {
            eccodes_version,
            strings,
            keys,
            predicates,
            scopes,
            concept_lists,
            code_tables,
        })
    }

    pub fn to_zstd(&self, level: i32) -> Result<Vec<u8>, FormatError> {
        let raw = self.to_bytes()?;
        Ok(zstd::bulk::compress(&raw, level)?)
    }

    pub fn from_zstd(compressed: &[u8]) -> Result<Self, FormatError> {
        let raw = zstd::stream::decode_all(compressed)?;
        Self::from_bytes(&raw)
    }
}
