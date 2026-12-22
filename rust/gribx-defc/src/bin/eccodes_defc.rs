//! Offline compiler CLI: `eccodes-defc --defs <definitions/> --out <registry.bin.zst>`.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use gribx_defc::compile_definitions_dir;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut defs: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut eccodes_version = String::from("2.50.0");
    let mut show_stats = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--defs" => {
                i += 1;
                defs = args.get(i).map(PathBuf::from);
            }
            "--out" => {
                i += 1;
                out = args.get(i).map(PathBuf::from);
            }
            "--eccodes-version" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    eccodes_version = v.clone();
                }
            }
            "--stats" => {
                show_stats = true;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let Some(defs_dir) = defs else {
        eprintln!("Usage: eccodes-defc --defs <dir> --out <file.bin.zst> [--eccodes-version 2.50.0] [--stats]");
        return ExitCode::from(2);
    };
    let Some(out_path) = out else {
        eprintln!("Missing --out");
        return ExitCode::from(2);
    };

    let (reg, stats) = match compile_definitions_dir(&defs_dir, &eccodes_version) {
        Ok(res) => res,
        Err(e) => {
            eprintln!("eccodes-defc failed: {e}");
            return ExitCode::from(1);
        }
    };

    let zstd_bytes = match reg.to_zstd(19) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("zstd compression failed: {e}");
            return ExitCode::from(1);
        }
    };

    if let Some(parent) = out_path.parent() {
        if let Err(e) = fs::create_dir_all(parent) {
            eprintln!("Failed to create parent dir: {e}");
            return ExitCode::from(1);
        }
    }

    // Atomic write via sibling temp file.
    let tmp_path = out_path.with_extension("bin.zst.tmp");
    let write_res = (|| -> std::io::Result<()> {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(&zstd_bytes)?;
        f.sync_all().ok();
        fs::rename(&tmp_path, &out_path)
    })();
    if let Err(e) = write_res {
        eprintln!("Failed to write {}: {e}", out_path.display());
        let _ = fs::remove_file(&tmp_path);
        return ExitCode::from(1);
    }

    if show_stats {
        println!(
            "eccodes-defc stats (ecCodes {} / WMO tables/{}):",
            eccodes_version, stats.latest_grib2_tables_ver
        );
        println!(
            "  raw concepts     : {:.1} KiB",
            stats.raw_concept_bytes as f64 / 1024.0
        );
        println!(
            "  raw code tables  : {:.1} KiB",
            stats.raw_table_bytes as f64 / 1024.0
        );
        println!(
            "  uncompressed bin : {:.1} KiB",
            stats.uncompressed_bytes as f64 / 1024.0
        );
        println!(
            "  zstd-19 asset    : {:.1} KiB ({} bytes)",
            stats.compressed_bytes as f64 / 1024.0,
            stats.compressed_bytes
        );
        println!(
            "  dedup pool       : {} strings, {} keys, {} unique predicates, {} rule entries",
            stats.string_count, stats.key_count, stats.unique_predicates, stats.total_rule_entries
        );
        println!(
            "  scopes & tables  : {} scopes, {} code tables",
            stats.scope_count, stats.code_table_count
        );
    }

    if stats.compressed_bytes > 500 * 1024 {
        eprintln!(
            "ERROR: compiled registry {} bytes exceeds 500 KiB budget!",
            stats.compressed_bytes
        );
        return ExitCode::from(3);
    }
    ExitCode::SUCCESS
}
