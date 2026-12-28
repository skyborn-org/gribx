//! Runtime `ecCodes` binary registry, concept evaluation engine, metadata dispatch, and WMO time semantics.

#![forbid(unsafe_code)]

pub mod dispatch;
pub mod eval;
pub mod loader;
pub mod time;

pub use dispatch::{
    compute_g2_surface_level, resolve_grib1, resolve_grib2, Grib1Fields, Grib2Fields,
    Grib2TimeRangeSpec, ResolvedMetadata, StepValue,
};
pub use eval::{FieldLookup, FieldMap, FieldVal};
pub use loader::{
    grib2_surface_to_type_of_level, type_of_level_to_grib2_surface, Grib2ParamSpec, Registry,
    RegistryError, RegistryInfo,
};
