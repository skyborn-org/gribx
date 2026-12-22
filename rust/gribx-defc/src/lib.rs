//! Pure-Rust parser and offline binary compiler for ECMWF `ecCodes` `.def` and `.table` files.

#![forbid(unsafe_code)]

pub mod compiler;
pub mod format;
pub mod parser;

pub use compiler::{compile_definitions_dir, CompileStats};
pub use format::{
    CodeTableDef, CodeTableEntryBin, CodeTableKind, ConceptKind, ConceptList, CondValueBin,
    EncodedRegistry, ModeMask, PredicateDef, RuleEntry, ScopeDef, EDITION_GRIB1, EDITION_GRIB2,
    MAGIC, MODE_CHEMSPLIT, MODE_LEGACY, MODE_LTE33, MODE_MAIN,
};
pub use parser::{
    parse_code_table, parse_code_table_with_units, parse_concept_def, CodeTableEntry, ConceptRule,
    CondValue, ParseError,
};
