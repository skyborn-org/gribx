//! Runtime `ecCodes` binary registry, concept evaluation engine, metadata dispatch, and WMO time semantics.

#![forbid(unsafe_code)]

pub mod dispatch;
pub mod eval;
pub mod loader;
pub mod time;

pub use dispatch::{
    compute_dataset_for_local, compute_g2_level_from_surfaces, compute_g2_surface_level,
    is_g2_bottom_aliased_layer, resolve_grib1, resolve_grib2, stat_proc_code_to_step_type,
    ConceptCache, Grib1Fields, Grib2Fields, Grib2TimeRangeSpec, ResolvedMetadata, StepValue,
};
pub use eval::{FieldLookup, FieldMap, FieldVal};
pub use loader::{
    dual_valueless_grib2_surfaces, grib2_surface_to_type_of_level, grib2_surfaces_to_type_of_level,
    type_of_level_to_grib2_surface, Grib2ParamSpec, Grib2PinnedSurface, Registry, RegistryError,
    RegistryInfo,
};
