//! Offline compiler turning `ecCodes` `definitions/` into a deduplicated `GXRG` binary registry.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use thiserror::Error;

use crate::format::{
    CodeTableDef, CodeTableEntryBin, CodeTableKind, ConceptKind, ConceptList, CondValueBin,
    EncodedRegistry, ModeMask, PredicateDef, RuleEntry, ScopeDef, EDITION_GRIB1, EDITION_GRIB2,
    MODE_CHEMSPLIT, MODE_LEGACY, MODE_LTE33, MODE_MAIN,
};
use crate::parser::{
    parse_code_table_with_units, parse_concept_def, ConceptRule, CondValue, ParseError,
};

#[derive(Debug, Error)]
pub enum CompileError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("parse error in {path}: {source}")]
    Parse {
        path: String,
        #[source]
        source: ParseError,
    },
    #[error("missing required definitions directory or file: {0}")]
    MissingRequired(String),
    #[error("format error: {0}")]
    Format(#[from] crate::format::FormatError),
}

#[derive(Debug, Clone)]
pub struct CompileStats {
    pub raw_concept_bytes: usize,
    pub raw_table_bytes: usize,
    pub uncompressed_bytes: usize,
    pub compressed_bytes: usize,
    pub string_count: usize,
    pub key_count: usize,
    pub unique_predicates: usize,
    pub total_rule_entries: usize,
    pub scope_count: usize,
    pub code_table_count: usize,
    pub latest_grib2_tables_ver: u32,
}

struct Builder {
    str_map: HashMap<String, u32>,
    strings: Vec<String>,
    key_map: HashMap<u32, u16>,
    keys: Vec<u32>,
    pred_map: HashMap<PredicateDef, u32>,
    predicates: Vec<PredicateDef>,
    scopes: Vec<ScopeDef>,
    concept_lists: Vec<ConceptList>,
    code_tables: Vec<CodeTableDef>,
    raw_concept_bytes: usize,
    raw_table_bytes: usize,
}

impl Builder {
    fn new() -> Self {
        Self {
            str_map: HashMap::new(),
            strings: Vec::new(),
            key_map: HashMap::new(),
            keys: Vec::new(),
            pred_map: HashMap::new(),
            predicates: Vec::new(),
            scopes: Vec::new(),
            concept_lists: Vec::new(),
            code_tables: Vec::new(),
            raw_concept_bytes: 0,
            raw_table_bytes: 0,
        }
    }

    fn intern_str(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.str_map.get(s) {
            return id;
        }
        let id = self.strings.len() as u32;
        self.strings.push(s.to_string());
        self.str_map.insert(s.to_string(), id);
        id
    }

    fn intern_key(&mut self, k: &str) -> u16 {
        let sid = self.intern_str(k);
        if let Some(&kid) = self.key_map.get(&sid) {
            return kid;
        }
        let kid = self.keys.len() as u16;
        self.keys.push(sid);
        self.key_map.insert(sid, kid);
        kid
    }

    fn intern_predicate(&mut self, conds: &[(String, CondValue)]) -> u32 {
        let mut norm: Vec<(u16, CondValueBin)> = Vec::with_capacity(conds.len());
        for (k, v) in conds {
            let (kid, bv) = match v {
                CondValue::Int(x) => (self.intern_key(k), CondValueBin::Int(*x)),
                CondValue::Float(f) => (self.intern_key(k), CondValueBin::FloatBits(f.to_bits())),
                CondValue::Str(s) => (self.intern_key(k), CondValueBin::Str(self.intern_str(s))),
                CondValue::Missing => (self.intern_key(k), CondValueBin::Missing),
                CondValue::IntArray(arr) => {
                    (self.intern_key(k), CondValueBin::IntArray(arr.clone()))
                }
                CondValue::OneOfInt { target, values } => (
                    self.intern_key(target),
                    CondValueBin::OneOfInt(values.clone()),
                ),
                CondValue::OneOfStr { target, values } => {
                    let sids = values.iter().map(|s| self.intern_str(s)).collect();
                    (self.intern_key(target), CondValueBin::OneOfStr(sids))
                }
            };
            norm.push((kid, bv));
        }
        // Sort condition pairs canonically so identical predicates share one PredId regardless of key order.
        norm.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let pred = PredicateDef { conditions: norm };
        if let Some(&pid) = self.pred_map.get(&pred) {
            return pid;
        }
        let pid = self.predicates.len() as u32;
        self.predicates.push(pred.clone());
        self.pred_map.insert(pred, pid);
        pid
    }

    fn add_scope(&mut self, edition: u8, name: &str) -> u16 {
        let sid = self.intern_str(name);
        let id = self.scopes.len() as u16;
        self.scopes.push(ScopeDef { edition, name: sid });
        id
    }

    fn read_concept_file(&mut self, path: &Path) -> Result<Option<Vec<(u32, u32)>>, CompileError> {
        if !path.is_file() {
            return Ok(None);
        }
        let text = fs::read_to_string(path).map_err(|source| CompileError::Io {
            path: path.display().to_string(),
            source,
        })?;
        self.raw_concept_bytes += text.len();
        let parsed: Vec<ConceptRule> =
            parse_concept_def(&text).map_err(|source| CompileError::Parse {
                path: path.display().to_string(),
                source,
            })?;
        let mut pairs = Vec::with_capacity(parsed.len());
        for rule in parsed {
            let pid = self.intern_predicate(&rule.conditions);
            let val = self.intern_str(&rule.value);
            pairs.push((pid, val));
        }
        Ok(Some(pairs))
    }

    /// Merge `(main, lte33, chemsplit, legacy)` variants into one rule list preserving exact
    /// source-file relative order for every single mode.
    fn add_concept_variants(
        &mut self,
        edition: u8,
        scope_id: u16,
        kind: ConceptKind,
        variants: &[(ModeMask, Option<Vec<(u32, u32)>>)],
    ) {
        let mut merged: Vec<RuleEntry> = Vec::new();
        for &(mode, ref maybe_rules) in variants {
            let Some(rules) = maybe_rules else {
                continue;
            };
            if merged.is_empty() {
                merged.extend(rules.iter().map(|&(pred_id, value)| RuleEntry {
                    pred_id,
                    value,
                    mode_mask: mode,
                }));
                continue;
            }
            // Subsequence-preserving merge: walk merged cursor forward so existing order is strictly kept.
            let mut cursor = 0usize;
            for &(pred_id, value) in rules {
                if let Some(rel) = merged[cursor..]
                    .iter()
                    .position(|r| r.pred_id == pred_id && r.value == value)
                {
                    let idx = cursor + rel;
                    merged[idx].mode_mask |= mode;
                    cursor = idx + 1;
                } else {
                    merged.push(RuleEntry {
                        pred_id,
                        value,
                        mode_mask: mode,
                    });
                    cursor = merged.len();
                }
            }
        }
        if !merged.is_empty() {
            self.concept_lists.push(ConceptList {
                edition,
                scope_id,
                kind,
                rules: merged,
            });
        }
    }

    fn add_code_table_file(
        &mut self,
        path: &Path,
        edition: u8,
        kind: CodeTableKind,
        sub_id1: i64,
        sub_id2: i64,
    ) -> Result<(), CompileError> {
        if !path.is_file() {
            return Ok(());
        }
        let text = fs::read_to_string(path).map_err(|source| CompileError::Io {
            path: path.display().to_string(),
            source,
        })?;
        self.raw_table_bytes += text.len();
        let entries =
            parse_code_table_with_units(&text, true).map_err(|source| CompileError::Parse {
                path: path.display().to_string(),
                source,
            })?;
        let mut bin_entries = Vec::with_capacity(entries.len());
        for e in entries {
            let abbrev = self.intern_str(&e.abbrev);
            let title = self.intern_str(&e.title);
            let units = match e.units {
                Some(ref u) => self.intern_str(u),
                None => u32::MAX,
            };
            bin_entries.push(CodeTableEntryBin {
                code: e.code,
                abbrev,
                title,
                units,
            });
        }
        self.code_tables.push(CodeTableDef {
            edition,
            kind,
            sub_id1,
            sub_id2,
            entries: bin_entries,
        });
        Ok(())
    }
}

fn sorted_subdirs(dir: &Path) -> Result<Vec<(String, PathBuf)>, CompileError> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let entries = fs::read_dir(dir).map_err(|source| CompileError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| CompileError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let path = entry.path();
        if path.is_dir() {
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                out.push((name.to_string(), path));
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

fn find_latest_grib2_table_version(tables_dir: &Path) -> Result<(u32, PathBuf), CompileError> {
    let mut best: Option<(u32, PathBuf)> = None;
    for (name, path) in sorted_subdirs(tables_dir)? {
        if let Ok(ver) = name.parse::<u32>() {
            if best.as_ref().map_or(true, |(b, _)| ver > *b) {
                best = Some((ver, path));
            }
        }
    }
    best.ok_or_else(|| {
        CompileError::MissingRequired(format!(
            "no numeric version dir in {}",
            tables_dir.display()
        ))
    })
}

fn compile_grib1_scope(b: &mut Builder, scope_name: &str, dir: &Path) -> Result<(), CompileError> {
    let scope_id = b.add_scope(EDITION_GRIB1, scope_name);
    let kinds = [
        (ConceptKind::ParamId, "paramId.def"),
        (ConceptKind::ShortName, "shortName.def"),
        (ConceptKind::Name, "name.def"),
        (ConceptKind::Units, "units.def"),
        (ConceptKind::CfName, "cfName.def"),
        (ConceptKind::CfVarName, "cfVarName.def"),
        (ConceptKind::TypeOfLevel, "typeOfLevel.def"),
        (ConceptKind::StepType, "stepType.def"),
    ];
    for (kind, fname) in kinds {
        let rules = b.read_concept_file(&dir.join(fname))?;
        b.add_concept_variants(EDITION_GRIB1, scope_id, kind, &[(MODE_MAIN, rules)]);
    }
    Ok(())
}

fn compile_grib2_scope(b: &mut Builder, scope_name: &str, dir: &Path) -> Result<(), CompileError> {
    let scope_id = b.add_scope(EDITION_GRIB2, scope_name);

    // Parameter concepts support MTG2 variants (main, lte33, chemsplit, legacy).
    let param_kinds = [
        (ConceptKind::ParamId, "paramId", true),
        (ConceptKind::ShortName, "shortName", true),
        (ConceptKind::Name, "name", true),
        (ConceptKind::Units, "units", true),
        (ConceptKind::CfName, "cfName", false),
        (ConceptKind::CfVarName, "cfVarName", false),
    ];
    for (kind, stem, has_mtg2) in param_kinds {
        let main = b.read_concept_file(&dir.join(format!("{stem}.def")))?;
        let lte33 = if has_mtg2 {
            b.read_concept_file(&dir.join(format!("{stem}.lte33.def")))?
        } else {
            None
        };
        let chemsplit = if has_mtg2 {
            b.read_concept_file(&dir.join(format!("{stem}.chemsplit.def")))?
        } else {
            None
        };
        let legacy = b.read_concept_file(&dir.join(format!("{stem}.legacy.def")))?;
        b.add_concept_variants(
            EDITION_GRIB2,
            scope_id,
            kind,
            &[
                (MODE_MAIN, main),
                (MODE_LTE33, lte33),
                (MODE_CHEMSPLIT, chemsplit),
                (MODE_LEGACY, legacy),
            ],
        );
    }

    let other_kinds = [
        (ConceptKind::TypeOfLevel, "typeOfLevelConcept.def"),
        (ConceptKind::Mtg2Switch, "MTG2SwitchConcept.def"),
        (
            ConceptKind::Mtg2SwitchViaTv,
            "MTG2SwitchViaTablesVersionConcept.def",
        ),
    ];
    for (kind, fname) in other_kinds {
        let rules = b.read_concept_file(&dir.join(fname))?;
        b.add_concept_variants(EDITION_GRIB2, scope_id, kind, &[(MODE_MAIN, rules)]);
    }
    if dir.join("unstructuredGrid.def").is_file() {
        for (kind, fname) in [
            (
                ConceptKind::UnstructuredGridType,
                "unstructuredGridType.def",
            ),
            (
                ConceptKind::UnstructuredGridSubtype,
                "unstructuredGridSubtype.def",
            ),
        ] {
            let rules = b.read_concept_file(&dir.join(fname))?;
            b.add_concept_variants(EDITION_GRIB2, scope_id, kind, &[(MODE_MAIN, rules)]);
        }
    }
    Ok(())
}

/// Compile an extracted `ecCodes` `definitions/` directory into an `EncodedRegistry`.
pub fn compile_definitions_dir(
    defs_dir: &Path,
    eccodes_version: &str,
) -> Result<(EncodedRegistry, CompileStats), CompileError> {
    let grib1_dir = defs_dir.join("grib1");
    let grib2_dir = defs_dir.join("grib2");
    if !grib1_dir.is_dir() || !grib2_dir.is_dir() {
        return Err(CompileError::MissingRequired(format!(
            "{} must contain grib1/ and grib2/",
            defs_dir.display()
        )));
    }

    let mut b = Builder::new();
    let ver_id = b.intern_str(eccodes_version);

    // 1. GRIB1 master + localConcepts/*
    compile_grib1_scope(&mut b, "master", &grib1_dir)?;
    for (centre, path) in sorted_subdirs(&grib1_dir.join("localConcepts"))? {
        compile_grib1_scope(&mut b, &centre, &path)?;
    }

    // 2. GRIB2 master + localConcepts/*
    compile_grib2_scope(&mut b, "master", &grib2_dir)?;
    for (centre, path) in sorted_subdirs(&grib2_dir.join("localConcepts"))? {
        compile_grib2_scope(&mut b, &centre, &path)?;
    }

    // 3. Common, GRIB1, MARS, and latest GRIB2 code tables
    b.add_code_table_file(
        &defs_dir.join("common/c-1.table"),
        EDITION_GRIB1,
        CodeTableKind::Centre,
        0,
        0,
    )?;
    b.add_code_table_file(
        &defs_dir.join("common/c-11.table"),
        EDITION_GRIB2,
        CodeTableKind::Centre,
        0,
        0,
    )?;

    b.add_code_table_file(
        &grib1_dir.join("3.table"),
        EDITION_GRIB1,
        CodeTableKind::Grib1LevelType,
        0,
        0,
    )?;
    b.add_code_table_file(
        &grib1_dir.join("4.table"),
        EDITION_GRIB1,
        CodeTableKind::Grib1TimeUnit,
        0,
        0,
    )?;
    b.add_code_table_file(
        &grib1_dir.join("5.table"),
        EDITION_GRIB1,
        CodeTableKind::Grib1TimeRangeIndicator,
        0,
        0,
    )?;
    b.add_code_table_file(
        &grib1_dir.join("6.table"),
        EDITION_GRIB1,
        CodeTableKind::Grib1GridDef,
        0,
        0,
    )?;

    // GRIB1 parameter tables: 2.<centre>.<ver>.table (and 2.<ver>.table -> centre=-1)
    let mut g1_entries: Vec<PathBuf> = fs::read_dir(&grib1_dir)
        .map_err(|source| CompileError::Io {
            path: grib1_dir.display().to_string(),
            source,
        })?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    g1_entries.sort();
    for path in g1_entries {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(stem) = fname
            .strip_prefix("2.")
            .and_then(|s| s.strip_suffix(".table"))
        else {
            continue;
        };
        let parts: Vec<&str> = stem.split('.').collect();
        match parts.as_slice() {
            [c_str, v_str] => {
                if let (Ok(c), Ok(v)) = (c_str.parse::<i64>(), v_str.parse::<i64>()) {
                    b.add_code_table_file(
                        &path,
                        EDITION_GRIB1,
                        CodeTableKind::Grib1ParamTable,
                        c,
                        v,
                    )?;
                }
            }
            [v_str] => {
                if let Ok(v) = v_str.parse::<i64>() {
                    b.add_code_table_file(
                        &path,
                        EDITION_GRIB1,
                        CodeTableKind::Grib1ParamTable,
                        -1,
                        v,
                    )?;
                }
            }
            _ => {}
        }
    }

    let (latest_ver, latest_g2_dir) = find_latest_grib2_table_version(&grib2_dir.join("tables"))?;
    for (ver_name, ver_dir) in sorted_subdirs(&grib2_dir.join("tables"))? {
        if let Ok(ver_num) = ver_name.parse::<i64>() {
            b.add_code_table_file(
                &ver_dir.join("3.1.table"),
                EDITION_GRIB2,
                CodeTableKind::Grib2GridDef,
                ver_num,
                0,
            )?;
        }
    }
    b.add_code_table_file(
        &latest_g2_dir.join("1.4.table"),
        EDITION_GRIB2,
        CodeTableKind::Grib2DataType,
        0,
        0,
    )?;
    b.add_code_table_file(
        &latest_g2_dir.join("3.1.table"),
        EDITION_GRIB2,
        CodeTableKind::Grib2GridDef,
        0,
        0,
    )?;
    b.add_code_table_file(
        &latest_g2_dir.join("4.4.table"),
        EDITION_GRIB2,
        CodeTableKind::Grib2TimeUnit,
        0,
        0,
    )?;
    b.add_code_table_file(
        &latest_g2_dir.join("4.10.table"),
        EDITION_GRIB2,
        CodeTableKind::Grib2StatProc,
        0,
        0,
    )?;

    // MARS tables (shared across editions)
    b.add_code_table_file(
        &defs_dir.join("mars/class.table"),
        EDITION_GRIB2,
        CodeTableKind::MarsClass,
        0,
        0,
    )?;
    b.add_code_table_file(
        &defs_dir.join("mars/type.table"),
        EDITION_GRIB2,
        CodeTableKind::MarsType,
        0,
        0,
    )?;
    b.add_code_table_file(
        &defs_dir.join("mars/stream.table"),
        EDITION_GRIB2,
        CodeTableKind::MarsStream,
        0,
        0,
    )?;

    let reg = EncodedRegistry {
        eccodes_version: ver_id,
        strings: b.strings,
        keys: b.keys,
        predicates: b.predicates,
        scopes: b.scopes,
        concept_lists: b.concept_lists,
        code_tables: b.code_tables,
    };

    let raw_bytes = reg.to_bytes()?;
    let zstd_bytes = reg.to_zstd(19)?;
    let total_rule_entries: usize = reg.concept_lists.iter().map(|c| c.rules.len()).sum();

    let stats = CompileStats {
        raw_concept_bytes: b.raw_concept_bytes,
        raw_table_bytes: b.raw_table_bytes,
        uncompressed_bytes: raw_bytes.len(),
        compressed_bytes: zstd_bytes.len(),
        string_count: reg.strings.len(),
        key_count: reg.keys.len(),
        unique_predicates: reg.predicates.len(),
        total_rule_entries,
        scope_count: reg.scopes.len(),
        code_table_count: reg.code_tables.len(),
        latest_grib2_tables_ver: latest_ver,
    };

    Ok((reg, stats))
}
