//! Exact port of `ecCodes` `Concept.cc` predicate evaluation & tie-breaking engine.

use std::borrow::Cow;
use std::collections::HashMap;

use gribx_defc::{CondValueBin, RuleEntry};

/// Field value supplied to concept condition evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum FieldVal<'a> {
    Int(i64),
    Float(f64),
    Missing,
    Str(Cow<'a, str>),
    /// Codetable key that behaves as both an integer code and an abbreviated string.
    Code {
        int: i64,
        abbrev: Cow<'a, str>,
    },
    IntArray(Cow<'a, [i64]>),
}

impl<'a> FieldVal<'a> {
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(v) | Self::Code { int: v, .. } => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) | Self::Code { abbrev: s, .. } => Some(s.as_ref()),
            _ => None,
        }
    }
}

/// Read-only field lookup interface matching `ecCodes` `grib_handle` queries.
pub trait FieldLookup {
    fn get(&self, key: &str) -> Option<FieldVal<'_>>;
}

/// Concrete `HashMap`-backed field context with built-in `boot.def` constants.
#[derive(Debug, Clone, Default)]
pub struct FieldMap {
    map: HashMap<String, FieldVal<'static>>,
}

impl FieldMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key: impl Into<String>, val: FieldVal<'static>) {
        self.map.insert(key.into(), val);
    }

    pub fn insert_int(&mut self, key: impl Into<String>, val: i64) {
        self.map.insert(key.into(), FieldVal::Int(val));
    }

    pub fn insert_str(&mut self, key: impl Into<String>, val: impl Into<String>) {
        self.map
            .insert(key.into(), FieldVal::Str(Cow::Owned(val.into())));
    }

    pub fn insert_code(&mut self, key: impl Into<String>, int: i64, abbrev: impl Into<String>) {
        self.map.insert(
            key.into(),
            FieldVal::Code {
                int,
                abbrev: Cow::Owned(abbrev.into()),
            },
        );
    }

    pub fn insert_missing(&mut self, key: impl Into<String>) {
        self.map.insert(key.into(), FieldVal::Missing);
    }

    pub fn insert_int_array(&mut self, key: impl Into<String>, arr: Vec<i64>) {
        self.map
            .insert(key.into(), FieldVal::IntArray(Cow::Owned(arr)));
    }
}

impl FieldLookup for FieldMap {
    fn get(&self, key: &str) -> Option<FieldVal<'_>> {
        if let Some(v) = self.map.get(key) {
            return Some(v.clone());
        }
        // Built-in `boot.def` virtual constants.
        match key {
            "true" | "one" | "dummy" => Some(FieldVal::Int(1)),
            "zero" => Some(FieldVal::Int(0)),
            _ => None,
        }
    }
}

/// Flat string pool trait / slice helper for zero-overhead lookup.
pub trait StringPool {
    fn get_str(&self, id: u32) -> Option<&str>;
}

/// Compact 12-byte encoded predicate condition for minimal RSS.
#[derive(Debug, Clone, Copy)]
pub struct CompactCond {
    pub key_id: u16,
    pub tag: u8,
    /// Tag-specific payload:
    /// - 0 (SmallInt): `val_hi` / `payload` packed or index into `extra_ints`?
    ///   Use `payload: u32` + `extra_ints: &[i64]` / `extra_strs: &[u32]` / `extra_floats: &[f64]`.
    pub aux: u8,
    pub payload: u32,
}

impl CompactCond {
    pub const TAG_INLINE_INT: u8 = 0; // payload as i32
    pub const TAG_BIG_INT: u8 = 1; // extra_ints[payload]
    pub const TAG_FLOAT: u8 = 2; // extra_floats[payload]
    pub const TAG_STR: u8 = 3; // strings[payload]
    pub const TAG_MISSING: u8 = 4;
    pub const TAG_INT_ARRAY: u8 = 5; // extra_ints[payload .. payload + aux]
    pub const TAG_ONE_OF_INT: u8 = 6; // extra_ints[payload .. payload + aux]
    pub const TAG_ONE_OF_STR: u8 = 7; // extra_strs[payload .. payload + aux]
}

#[derive(Debug, Default)]
pub struct CondAux {
    pub ints: Vec<i64>,
    pub floats: Vec<f64>,
    pub strs: Vec<u32>,
}

/// Evaluate a single compiled predicate slice against `ctx`, returning its `ecCodes` match weight
/// (`ECC-1992`: 1 per scalar condition, `arr.len()` per integer-array condition).
pub fn eval_compact_conditions(
    conditions: &[CompactCond],
    aux: &CondAux,
    keys: &[String],
    strings: &dyn StringPool,
    ctx: &dyn FieldLookup,
) -> Option<usize> {
    let mut weight = 0usize;
    for c in conditions {
        let key_name = keys.get(c.key_id as usize)?.as_str();
        let actual = ctx.get(key_name)?;
        match c.tag {
            CompactCond::TAG_INLINE_INT => {
                let expected = (c.payload as i32) as i64;
                match actual {
                    FieldVal::Int(v) | FieldVal::Code { int: v, .. } if v == expected => {
                        weight += 1
                    }
                    _ => return None,
                }
            }
            CompactCond::TAG_BIG_INT => {
                let expected = aux.ints[c.payload as usize];
                match actual {
                    FieldVal::Int(v) | FieldVal::Code { int: v, .. } if v == expected => {
                        weight += 1
                    }
                    _ => return None,
                }
            }
            CompactCond::TAG_FLOAT => {
                let expected = aux.floats[c.payload as usize];
                match actual {
                    FieldVal::Float(v) if v == expected => weight += 1,
                    FieldVal::Int(v) | FieldVal::Code { int: v, .. } if (v as f64) == expected => {
                        weight += 1
                    }
                    _ => return None,
                }
            }
            CompactCond::TAG_STR => {
                let expected = strings.get_str(c.payload)?;
                match actual {
                    FieldVal::Str(ref s) | FieldVal::Code { abbrev: ref s, .. }
                        if s.as_ref() == expected =>
                    {
                        weight += 1
                    }
                    _ => return None,
                }
            }
            CompactCond::TAG_MISSING => match actual {
                FieldVal::Missing => weight += 1,
                _ => return None,
            },
            CompactCond::TAG_INT_ARRAY => {
                let expected = &aux.ints[c.payload as usize..c.payload as usize + c.aux as usize];
                match actual {
                    FieldVal::IntArray(ref actual_arr) if actual_arr.as_ref() == expected => {
                        weight += expected.len();
                    }
                    _ => return None,
                }
            }
            CompactCond::TAG_ONE_OF_INT => {
                let allowed = &aux.ints[c.payload as usize..c.payload as usize + c.aux as usize];
                match actual {
                    FieldVal::Int(v) | FieldVal::Code { int: v, .. } if allowed.contains(&v) => {
                        weight += 1
                    }
                    _ => return None,
                }
            }
            CompactCond::TAG_ONE_OF_STR => {
                let allowed_sids =
                    &aux.strs[c.payload as usize..c.payload as usize + c.aux as usize];
                match actual {
                    FieldVal::Str(ref s) | FieldVal::Code { abbrev: ref s, .. } => {
                        let matched = allowed_sids
                            .iter()
                            .any(|sid| strings.get_str(*sid) == Some(s.as_ref()));
                        if matched {
                            weight += 1;
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
    Some(weight)
}

/// Evaluate a single compiled predicate slice against `ctx`, returning its `ecCodes` match weight.
pub fn eval_conditions(
    conditions: &[(u16, CondValueBin)],
    keys: &[String],
    strings: &dyn StringPool,
    ctx: &dyn FieldLookup,
) -> Option<usize> {
    let mut weight = 0usize;
    for (kid, cond) in conditions {
        let key_name = keys.get(*kid as usize)?.as_str();
        let actual = ctx.get(key_name)?;
        match cond {
            CondValueBin::Int(expected) => match actual {
                FieldVal::Int(v) | FieldVal::Code { int: v, .. } if v == *expected => weight += 1,
                _ => return None,
            },
            CondValueBin::FloatBits(bits) => {
                let expected = f64::from_bits(*bits);
                match actual {
                    FieldVal::Float(v) if v == expected => weight += 1,
                    FieldVal::Int(v) | FieldVal::Code { int: v, .. } if (v as f64) == expected => {
                        weight += 1
                    }
                    _ => return None,
                }
            }
            CondValueBin::Str(sid) => {
                let expected = strings.get_str(*sid)?;
                match actual {
                    FieldVal::Str(ref s) | FieldVal::Code { abbrev: ref s, .. }
                        if s.as_ref() == expected =>
                    {
                        weight += 1
                    }
                    _ => return None,
                }
            }
            CondValueBin::Missing => match actual {
                FieldVal::Missing => weight += 1,
                _ => return None,
            },
            CondValueBin::IntArray(expected) => match actual {
                FieldVal::IntArray(ref actual_arr)
                    if actual_arr.as_ref() == expected.as_slice() =>
                {
                    weight += expected.len();
                }
                _ => return None,
            },
            CondValueBin::OneOfInt(allowed) => match actual {
                FieldVal::Int(v) | FieldVal::Code { int: v, .. } if allowed.contains(&v) => {
                    weight += 1
                }
                _ => return None,
            },
            CondValueBin::OneOfStr(allowed_sids) => match actual {
                FieldVal::Str(ref s) | FieldVal::Code { abbrev: ref s, .. } => {
                    let matched = allowed_sids
                        .iter()
                        .any(|sid| strings.get_str(*sid) == Some(s.as_ref()));
                    if matched {
                        weight += 1;
                    } else {
                        return None;
                    }
                }
                _ => return None,
            },
        }
    }
    Some(weight)
}

/// Evaluate rule candidates across ordered layers (e.g. `[dir1, dir2]` where `dir2` overrides `dir1`
/// on identical specificity) using exact `ecCodes` `cnt >= match` tie-breaking.
#[derive(Debug, Default, Clone, Copy)]
pub struct BestMatch {
    pub cnt: usize,
    pub layer_idx: usize,
    pub orig_idx: u32,
    pub value_id: u32,
    pub found: bool,
}

impl BestMatch {
    pub fn consider(&mut self, cnt: usize, layer_idx: usize, orig_idx: u32, value_id: u32) {
        if !self.found
            || cnt > self.cnt
            || (cnt == self.cnt && (layer_idx, orig_idx) >= (self.layer_idx, self.orig_idx))
        {
            self.cnt = cnt;
            self.layer_idx = layer_idx;
            self.orig_idx = orig_idx;
            self.value_id = value_id;
            self.found = true;
        }
    }
}

pub fn eval_compact_rule_slice<'a, F>(
    rules: &[RuleEntry],
    mode_mask: u8,
    layer_idx: usize,
    pred_conds: F,
    aux: &CondAux,
    keys: &[String],
    strings: &dyn StringPool,
    ctx: &dyn FieldLookup,
    best: &mut BestMatch,
) where
    F: Fn(u32) -> &'a [CompactCond],
{
    for (idx, rule) in rules.iter().enumerate() {
        if (rule.mode_mask & mode_mask) == 0 {
            continue;
        }
        let conds = pred_conds(rule.pred_id);
        if let Some(cnt) = eval_compact_conditions(conds, aux, keys, strings, ctx) {
            best.consider(cnt, layer_idx, idx as u32, rule.value);
        }
    }
}
