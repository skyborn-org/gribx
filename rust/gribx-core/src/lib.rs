//! Pure-Rust zero-copy GRIB1/GRIB2 scanner, 73-key metadata extractor,
//! Gaussian/latlon grid coordinate generators, and bit-exact data decoders.

pub mod archive;
pub mod bitstream;
pub mod decode;
pub mod encode;
pub mod error;
pub mod filter;
pub mod grid;
pub mod grids_ext;
pub mod header;
pub mod healpix;
pub mod j2k;
pub mod local_sec2;
pub mod mars;
pub mod nearest;
pub(crate) mod parallel;
pub mod pdt_ext;
pub mod planner;
pub mod polytope;
pub mod progress;
pub mod projections;
pub mod range_source;
pub mod remote_index;
pub mod storage_medium;
pub mod validate;

pub mod catalog;

pub use archive::{
    probe_zip_central_directory_from_source, probe_zip_central_directory_from_source_with_options,
    read_zip_entry_from_source, resolve_zip_entry_data_offset, ZipCentralDirEntry, ZipProbeOptions,
};
pub use bitstream::OutputSlice;
pub use decode::{
    build_jump_plan, decode_batch_f32, decode_batch_f32_file, decode_batch_f32_files,
    decode_batch_f32_managed, decode_batch_f64, decode_batch_f64_file, decode_batch_f64_files,
    decode_batch_f64_managed, decode_batch_narrow_u16_file, decode_complex_ranges,
    decode_grib_ranges, decode_grib_ranges_arrow, decode_grib_ranges_arrow_batch,
    decode_grib_ranges_compact, decode_ranges_batch, decode_submessage, decode_submessage_arrow,
    decode_submessage_arrow_batch, decode_submessage_compact, decode_submessage_narrow_u16,
    decode_submessage_sliced_payload, decode_submessage_sliced_payload_with_bitmap,
    f32_to_bf16_bits, f32_to_f16_bits, f64_to_bf16_bits, f64_to_f16_bits, get_or_build_jump_plan,
    index_jump_info_entries, jump_decode_from_source, logical_to_physical_ranges,
    msb_bitmap_to_lsb, plan_submessage_byte_ranges, plan_submessage_byte_ranges_with_options,
    ArrowDecodeResult, BitmapJumpIndex, CcsdsRsiIndex, CompactDecodeResult, CompactDtype,
    CompactValues, ComplexGroupIndex, DecodeOptions, JumpInfo, JumpInfoKind, JumpPlan,
    NarrowFloatKind, RangeSpec, SubmessageByteRange,
};
pub use encode::{
    append_ccsds_sections_5_6_7, append_ccsds_sections_5_6_7_with_jump_info,
    append_complex_sections_5_6_7, append_complex_sections_5_6_7_with_jump_info,
    append_log_simple_sections_5_6_7, append_run_length_sections_5_6_7,
    append_spectral_complex_sections_5_6_7, append_spectral_simple_sections_5_6_7,
    bundle_grib2_messages, bundle_grib2_messages_slices, bundle_grib2_messages_to_writer,
    classify_grib2_type_of_level, encode_and_write_grib1_wavefront,
    encode_and_write_grib2_wavefront, encode_and_write_grib2_wavefront_with_jump_info,
    encode_ccsds_aec, encode_from_template, encode_from_template_with_options_and_jump_info,
    encode_grib1_message, encode_grib2_batch, encode_grib2_message,
    encode_grib2_message_with_jump_info, encode_ibm_f32, encode_signed1, encode_signed2,
    encode_signed4, encode_surface_level, step_type_to_stat_proc, BitWriter, EncodeJob,
    EnsembleSpec, Grib1EncodeJob, Grib1EncodeSpec, Grib2EncodeSpec, Grib2LevelSurfaceKind,
    GridSpec, InputValues, PackingSpec, StatisticalSpec, CCSDS_FLAG_DATA_3BYTE,
    CCSDS_FLAG_DATA_PREPROCESS, CCSDS_FLAG_DATA_SIGNED, CCSDS_FLAG_MSB, CCSDS_FLAG_PAD_RSI,
    CCSDS_FLAG_RESTRICTED, DEFAULT_CCSDS_BLOCK_SIZE, DEFAULT_CCSDS_FLAGS, DEFAULT_CCSDS_RSI,
    DEFAULT_WRITE_WAVEFRONT_BYTES,
};
pub use error::{DecodeError, EncodeError, HeaderError};
pub use filter::{
    compare_grib_files, compare_grib_files_with_progress, compile_filter_config,
    compile_filter_rules, filter_grib_file, filter_grib_files, inspect_grib_headers,
    parse_filter_expr, parse_filter_rules, parse_packing_spec, render_key_template,
    repack_grib_file, repack_grib_files, scan_file_filter_headers, scan_files_filter_headers,
    CmpOp, CompareConfig, CompareReport, CompiledRules, CompiledStmt, Expr, FilterConfig,
    FilterError, FilterKeys, FilterReport, FilterValue, InspectOptions, InspectRecord,
    InspectReport, KeyInterner, Literal, MessageDiff, RepackConfig, ResolvedKeyId, ScanResult,
    ScannedMessage, SetValue, StepKey, Stmt, SwitchVal, SymId, WhereClause,
};
pub use grid::{
    build_grid_coordinates, gaussian_latitudes, grid_family_and_name, is_octahedral_pl,
    parse_grib2_gen_vert_height_coords, read_grib2_pv, read_grib2_pv_with_surface,
    vertical_coordinate_system_and_units, GenVertHeightCoords, GridCoordinates, GridInfo,
};
pub use header::{
    compute_grid_section_md5, extract_submessage_grid, extract_submessage_meta,
    grib2_type_of_processed_data_abbrev, is_usable_grid_md5_str, open_and_resolve_files_parallel,
    probe_bytes, probe_file, scan_bytes, scan_bytes_with_mode, FilterClause, FilterKeyCast,
    FilterPredicate, FilterScalarValue, FilteredSubmessageMeta, GribFile, SectionSpan, SharedBytes,
    SubmessageMeta, SubmessageRef,
};
pub use healpix::{
    build_grib2_healpix_section3, healpix_latlons, parse_grib2_healpix_section3, HealpixParams,
};
pub use local_sec2::{parse_grib1_local, parse_grib2_section2, LocalSectionInfo};
pub use mars::{eq_int_float, expand_mars_date_range, match_scalar_parts, parse_mars_value};
pub use nearest::{
    find_nearest_candidates, haversine_distance_km, initial_bearing_deg, nearest_points,
    nearest_points_with_stats, wrap_dlon_deg, LsmConstraint, NearestCandidate, NearestDecodeStats,
    NearestPoint, WMO_EARTH_RADIUS_KM,
};
pub use pdt_ext::{
    build_extended_section4, encode_dual_surface_layer, encode_scaled_i32,
    layer_type_of_level_to_grib2_surface, parse_grib2_satellite_pdt, parse_specialized_pdt,
    AerosolOpticalPdtInfo, CategoricalPdtInfo, CategoryLimitSpec, ChemicalDistributionPdtInfo,
    ChemicalSourceSinkPdtInfo, ClusterDomain, ClusterPdtInfo, ExtendedPdtSpec,
    GeneralisedTilePdtInfo, LocalTimeForecastEntry, LocalTimePdtInfo, PartitionedPdtInfo,
    PostProcessedPdtInfo, QuantilePdtInfo, ReferencePeriodPdtInfo, ReferencePeriodTimeRangeSpec,
    ReforecastPdtInfo, SatellitePdtInfo, SpecializedPdtInfo, SpectralBandInfo, TilePdtInfo,
    WavePeriodRangePdtInfo, WaveSpectraPdtInfo, WavelengthIntervalSpec,
};
pub use planner::{
    acquire_host_lease, active_host_leased_bytes, adjust_io_wavefront, current_scoped_budget,
    default_lease_dir, effective_workers, effective_write_wavefront_bytes,
    has_active_scoped_budget, plan_io_budget, plan_io_budget_with_path, plan_worker_pool,
    pop_scoped_budget, probe_allocation_parallelism, probe_process_rss_bytes, probe_system_memory,
    push_scoped_budget, run_with_scoped_threads, run_with_thread_cap, scoped_thread_cap,
    ActiveResourceBudget, AdjustedWavefront, HostLease, IoBudgetPlan, PlannerError,
    ScopedBudgetGuard, SystemMemoryInfo, WorkerPoolPlan,
};
pub use polytope::{
    coalesce_point_indices, coalesce_range_specs, decode_grouped_ranges_f32,
    decode_grouped_ranges_f64, nearest_point_index, plan_bbox_ranges, plan_polygon_ranges,
    validate_grid_hash, GeoPolygon, PoleMode, PolygonPlan,
};
pub use projections::{
    build_projection_section3, format_uuid_hex, parse_projection_section3, parse_uuid_hex,
    projection_latlons, uuid_hex_eq, AlbersGrid, EarthShape, LambertAzimuthalEqualAreaGrid,
    ProjectionGrid, ScanningMode, SpaceViewGrid, StretchedRotatedGrid, StretchedRotatedKind,
    TransverseMercatorGrid, UnstructuredGrid,
};
pub use range_source::{
    scan_headers_from_source, ByteRangeSource, ChunkedRangeSource, CountingRangeSource, JumpStats,
    PositionedFileSource, RemoteRangeSource, DEFAULT_SOURCE_MAX_CHUNK_BYTES,
    DEFAULT_SOURCE_MAX_GAP_BYTES,
};
pub use remote_index::{
    build_virtual_dataset_references_json, build_virtual_dataset_references_json_with_jump_info,
    build_virtual_references_json, coalesce_byte_ranges, parse_ecmwf_index, parse_noaa_idx,
    parse_remote_index, scan_files_metadata_parallel, scan_files_metadata_parallel_with_options,
    ByteSpan, CoalescedRange, CoalescedSlice, RemoteIndexEntry, VirtualChunkRef, VirtualVarSpec,
};
pub use storage_medium::{
    advise_file_sequential, probe_open_file_storage, probe_storage_medium,
    probe_storage_medium_with_config, recommend_io_concurrency_for_medium, resolve_read_strategy,
    FilesystemKind, ReadStrategy, StorageIoPolicy, StorageMedium, StorageMediumConfig,
    StoragePolicyError, StorageProbeResult,
};
pub use validate::{
    validate_grib_bytes, validate_grib_file, validate_grib_files,
    validate_grib_files_with_progress, ValidateFileReport, ValidationIssue,
};

#[cfg(test)]
pub(crate) mod test_support {
    use std::io::Write;
    use std::path::Path;
    use std::process::{Command, Stdio};

    pub(crate) fn remove_dir_recursive(path: &Path) {
        let Ok(entries) = std::fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            let entry_path = entry.path();
            if entry_path.is_dir() {
                remove_dir_recursive(&entry_path);
            } else {
                let _ = std::fs::remove_file(&entry_path);
            }
        }
        let _ = std::fs::remove_dir(path);
    }

    pub(crate) fn run_eccodes_python(script: &str, stdin_bytes: &[u8]) -> Option<Vec<u8>> {
        let mut child = Command::new("python3")
            .arg("-B")
            .arg("-c")
            .arg(script)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .ok()?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(stdin_bytes).ok()?;
        }
        let output = child.wait_with_output().ok()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            if stderr.contains("No module named 'eccodes'")
                || (stderr.contains("eccodes") && stderr.contains("ModuleNotFoundError"))
                || stderr.contains("Unable to load ecCodes")
                || stderr.contains("Cannot find the ecCodes library")
            {
                return None;
            }
            panic!(
                "ecCodes Python cross-check failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                stderr
            );
        }
        Some(output.stdout)
    }

    pub(crate) fn build_grib1_matrix_message(vals: &[u8], nr: u16, nc: u16) -> Vec<u8> {
        let spec = crate::encode::Grib1EncodeSpec {
            grid: crate::encode::GridSpec::RegularLl {
                ni: 2,
                nj: 2,
                lat_first: 1.0,
                lat_last: 0.0,
                lon_first: 0.0,
                lon_last: 1.0,
                di: Some(1.0),
                dj: Some(1.0),
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            indicator_of_parameter: 11,
            indicator_of_type_of_level: 100,
            level: 500,
            year: 2024,
            month: 6,
            day: 1,
            hour: 0,
            minute: 0,
            ..Default::default()
        };
        let base = [0.0_f64, 1.0, 2.0, 3.0];
        let base_msg = crate::encode::encode_grib1_message(
            crate::encode::InputValues::F64(&base),
            &spec,
            8,
            0,
        )
        .expect("encode base grib1");
        let subs = crate::header::scan_bytes(&base_msg);
        let sec4_off = subs[0].sections[4].expect("sec4").offset;

        let sec4_len = 24 + vals.len();
        let mut out = Vec::with_capacity(sec4_off + sec4_len + 4);
        out.extend_from_slice(&base_msg[..sec4_off]);
        let sec4_start = out.len();
        out.resize(sec4_start + sec4_len, 0);
        let sec4 = &mut out[sec4_start..];
        let len_be = (sec4_len as u32).to_be_bytes();
        sec4[0..3].copy_from_slice(&len_be[1..4]);
        sec4[3] = 0x10;
        sec4[10] = 8;
        sec4[14..16].copy_from_slice(&nr.to_be_bytes());
        sec4[16..18].copy_from_slice(&nc.to_be_bytes());
        sec4[24..].copy_from_slice(vals);
        out.extend_from_slice(b"7777");
        let total_be = (out.len() as u32).to_be_bytes();
        out[4..7].copy_from_slice(&total_be[1..4]);
        out
    }
}
