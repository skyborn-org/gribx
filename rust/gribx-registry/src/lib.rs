//! Runtime `ecCodes` binary registry, concept evaluation engine, metadata dispatch, and WMO time semantics.

pub mod dispatch;
pub mod eval;
pub mod loader;
pub mod time;

pub use dispatch::{
    resolve_grib1, resolve_grib2, Grib1Fields, Grib2Fields, Grib2TimeRangeSpec, ResolvedMetadata,
    StepValue,
};
pub use eval::{FieldLookup, FieldMap, FieldVal};
pub use loader::{Registry, RegistryError, RegistryInfo};
