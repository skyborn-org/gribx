//! PyO3 bindings for streaming [`GribStreamWriter`] and zero-copy mmap
//! multi-message template file cloning (`write_grib_from_template_file`).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyIOError, PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyBytesMethods, PyDict, PyList, PyTuple};

use gribx_core::encode::template::{
    encode_from_template_with_full_options, TemplateOverrides, TemplatePacking,
};
use gribx_core::encode::{
    encode_grib1_from_template, encode_grib1_message_with_packing,
    encode_grib2_message_with_options, reject_reserved_pdt, EncodeOptions, EncodePoolConfig,
    Grib1EncodeSpec, Grib1Packing, Grib1StreamJob, Grib1TemplateOverrides, Grib1TemplatePacking,
    GribStreamWriter, OutputCompression, QuantizeConfig, QuantizeMode, TemplateFile,
    WaveBinEncodingConfig, WavePeriodRangeSpec, WaveSpectraLimits, WaveSpectraMode,
    WaveSpectraSpec, DEFAULT_WRITE_WAVEFRONT_BYTES,
};
use gribx_core::grids_ext::ExtendedGridSpec;
use gribx_core::progress::{ProgressReporter, WriteProgress};
use gribx_core::{
    EncodeError, EncodeJob, EnsembleSpec, Grib2EncodeSpec, GridSpec, InputValues, JumpInfo,
    PackingSpec,
};
use gribx_registry::Registry;

use super::{
    call_py_progress_detached, detect_py_child_worker, encode_err_to_py, extract_bytes_slice,
    extract_input_values, ko_then_meta_item, load_registry_with_opt_overlay, make_stderr_reporter,
    merge_pydicts, parse_grib1_encode_spec, parse_grib1_packing, parse_grib1_template_overrides,
    parse_grib2_encode_spec, parse_packing_spec, parse_progress_arg, parse_template_overrides,
    path_target_name, write_progress_to_pydict, PyJumpInfo, PyProgressArg, SendBytes, SendValues,
};
use crate::ffi::{detach_scoped, detach_serial};

#[inline]
unsafe fn slice_send_values<'a>(sv: &'a SendValues, offset: usize, len: usize) -> InputValues<'a> {
    // SAFETY: Caller ensures `sv` outlives `'a`, remains immutable while GIL is detached, and `offset..offset+len` is in bounds.
    match unsafe { sv.as_input_values() } {
        InputValues::F32(s) => InputValues::F32(&s[offset..offset + len]),
        InputValues::F64(s) => InputValues::F64(&s[offset..offset + len]),
    }
}

pub(crate) enum DetachedBatch<'a> {
    Grib2(Vec<EncodeJob<'a>>),
    Grib2WithPool {
        jobs: Vec<EncodeJob<'a>>,
        pool: EncodePoolConfig,
    },
    Grib1(Vec<Grib1StreamJob<'a>>),
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_batches_to_file_py<'py>(
    py: Python<'py>,
    path: &PathBuf,
    append: bool,
    return_jump_info: bool,
    out_comp: OutputCompression,
    progress_arg: &PyProgressArg,
    total_expected_msgs: usize,
    bundle_submessages: bool,
    batches: Vec<DetachedBatch<'_>>,
) -> PyResult<Py<PyAny>> {
    let is_child_worker = detect_py_child_worker(py);
    let target_name = path_target_name(path);
    let mut cb_py_err: Option<PyErr> = None;
    let res = detach_scoped(py, || -> Result<(usize, Vec<JumpInfo>), EncodeError> {
        let mut sw = GribStreamWriter::open_with_compression(
            path,
            append,
            !append,
            return_jump_info,
            out_comp,
        )?;
        let start = Instant::now();
        let mut stderr_rep = make_stderr_reporter(
            progress_arg,
            out_comp.name(),
            Some(total_expected_msgs),
            target_name,
            is_child_worker,
        );
        let use_cb = stderr_rep.is_some() || matches!(progress_arg, PyProgressArg::Callback(_));
        let cb_ref = match progress_arg {
            PyProgressArg::Callback(cb) => Some(cb),
            _ => None,
        };
        let mut on_wave = |done: usize, raw_b: u64, comp_b: u64| -> Result<(), EncodeError> {
            if let Some(ref mut rep) = stderr_rep {
                rep.update(done, raw_b, comp_b);
            } else if let Some(cb) = cb_ref {
                call_py_progress_detached(
                    cb,
                    WriteProgress {
                        messages_done: done,
                        messages_total: Some(total_expected_msgs),
                        raw_bytes: raw_b,
                        compressed_bytes: comp_b,
                        elapsed_s: start.elapsed().as_secs_f64(),
                        done: false,
                    },
                    &mut cb_py_err,
                )
                .map_err(|msg| EncodeError::InvalidParameter { msg })?;
            }
            Ok(())
        };

        for batch in &batches {
            match batch {
                DetachedBatch::Grib2(g2_jobs) => {
                    sw.write_jobs_grib2_with_progress(
                        g2_jobs,
                        DEFAULT_WRITE_WAVEFRONT_BYTES,
                        bundle_submessages,
                        use_cb.then_some(&mut on_wave),
                    )?;
                }
                DetachedBatch::Grib2WithPool { jobs, pool } => {
                    sw.write_jobs_grib2_with_pool(
                        jobs,
                        pool,
                        bundle_submessages,
                        use_cb.then_some(&mut on_wave),
                    )?;
                }
                DetachedBatch::Grib1(g1_jobs) => {
                    sw.write_jobs_grib1_with_progress(g1_jobs, 64, use_cb.then_some(&mut on_wave))?;
                }
            }
        }
        let written = sw.bytes_written() as usize;
        let jis = sw.jump_infos().to_vec();
        let msgs_done = sw.message_count();
        sw.close()?;
        let final_raw = sw.raw_bytes_written();
        let final_comp = sw.compressed_bytes_written();
        if let Some(ref mut rep) = stderr_rep {
            rep.finish(msgs_done, final_raw, final_comp);
        } else if let Some(cb) = cb_ref {
            call_py_progress_detached(
                cb,
                WriteProgress {
                    messages_done: msgs_done,
                    messages_total: Some(total_expected_msgs),
                    raw_bytes: final_raw,
                    compressed_bytes: final_comp,
                    elapsed_s: start.elapsed().as_secs_f64(),
                    done: true,
                },
                &mut cb_py_err,
            )
            .map_err(|msg| EncodeError::InvalidParameter { msg })?;
        }
        Ok((written, jis))
    });
    if let Some(py_err) = cb_py_err {
        return Err(py_err);
    }
    let (total_bytes, captured_jump_infos) = res.map_err(encode_err_to_py)?;
    if return_jump_info {
        let list = PyList::empty(py);
        for inner in captured_jump_infos {
            list.append(Py::new(py, PyJumpInfo { inner })?)?;
        }
        Ok(PyTuple::new(
            py,
            [total_bytes.into_pyobject(py)?.into_any(), list.into_any()],
        )?
        .into())
    } else {
        Ok(total_bytes.into_pyobject(py)?.into_any().unbind())
    }
}

fn run_detached_batches(
    writer: &PyGribWriter,
    py: Python<'_>,
    bundle_submessages: bool,
    batches: Vec<DetachedBatch<'_>>,
) -> PyResult<usize> {
    let inner_arc = Arc::clone(&writer.inner);
    let prog_arc = Arc::clone(&writer.progress_stderr);
    let cb_opt = writer.progress_cb.as_ref().map(|c| c.clone_ref(py));
    let start_t = writer.start_time;
    let mut cb_py_err: Option<PyErr> = None;
    let res = detach_scoped(py, || -> Result<usize, EncodeError> {
        let mut guard = inner_arc.lock().map_err(|_| EncodeError::EncodingFailed {
            msg: "GribWriter mutex poisoned".to_string(),
        })?;
        let sw = guard
            .as_mut()
            .ok_or_else(|| EncodeError::InvalidParameter {
                msg: "I/O operation on closed GribWriter".to_string(),
            })?;
        if batches.is_empty() {
            return Ok(0);
        }
        let mut prog_guard = prog_arc.lock().map_err(|_| EncodeError::EncodingFailed {
            msg: "GribWriter progress mutex poisoned".to_string(),
        })?;
        let has_prog = prog_guard.is_some() || cb_opt.is_some();
        let mut on_wave = |done: usize, raw_b: u64, comp_b: u64| -> Result<(), EncodeError> {
            emit_writer_progress(
                &mut prog_guard,
                cb_opt.as_ref(),
                start_t,
                done,
                raw_b,
                comp_b,
                &mut cb_py_err,
            )
        };
        let mut total = 0usize;
        for batch in &batches {
            match batch {
                DetachedBatch::Grib2(g2_jobs) => {
                    total += sw.write_jobs_grib2_with_progress(
                        g2_jobs,
                        DEFAULT_WRITE_WAVEFRONT_BYTES,
                        bundle_submessages,
                        has_prog.then_some(&mut on_wave),
                    )?;
                }
                DetachedBatch::Grib2WithPool { jobs, pool } => {
                    total += sw.write_jobs_grib2_with_pool(
                        jobs,
                        pool,
                        bundle_submessages,
                        has_prog.then_some(&mut on_wave),
                    )?;
                }
                DetachedBatch::Grib1(g1_jobs) => {
                    if bundle_submessages {
                        return Err(EncodeError::InvalidParameter {
                            msg: "bundle_submessages=True is only supported for GRIB edition 2"
                                .to_string(),
                        });
                    }
                    total += sw.write_jobs_grib1_with_progress(
                        g1_jobs,
                        64,
                        has_prog.then_some(&mut on_wave),
                    )?;
                }
            }
        }
        Ok(total)
    });
    if let Some(py_err) = cb_py_err {
        return Err(py_err);
    }
    res.map_err(encode_err_to_py)
}

fn emit_writer_progress(
    prog_guard: &mut Option<ProgressReporter>,
    cb_opt: Option<&Py<PyAny>>,
    start_t: Instant,
    done: usize,
    raw_b: u64,
    comp_b: u64,
    cb_py_err: &mut Option<PyErr>,
) -> Result<(), EncodeError> {
    if let Some(ref mut rep) = *prog_guard {
        rep.update(done, raw_b, comp_b);
    } else if let Some(cb) = cb_opt {
        call_py_progress_detached(
            cb,
            WriteProgress {
                messages_done: done,
                messages_total: None,
                raw_bytes: raw_b,
                compressed_bytes: comp_b,
                elapsed_s: start_t.elapsed().as_secs_f64(),
                done: false,
            },
            cb_py_err,
        )
        .map_err(|msg| EncodeError::InvalidParameter { msg })?;
    }
    Ok(())
}

fn extract_bytes_like<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    owners: &mut Vec<Py<PyAny>>,
) -> PyResult<SendBytes> {
    if let Ok(py_bytes) = obj.cast::<PyBytes>() {
        let sl = py_bytes.as_bytes();
        let ptr = sl.as_ptr();
        let len = sl.len();
        owners.push(obj.clone().unbind());
        return Ok(SendBytes::Borrowed { ptr, len });
    }
    if let Ok(buf) = PyBuffer::<u8>::get(obj) {
        let vec = buf.to_vec(py)?;
        drop(buf);
        return Ok(SendBytes::Owned(vec));
    }
    extract_bytes_slice(obj, owners)
}

enum PreparedTplJob {
    Grib2 {
        var_idx: usize,
        offset: usize,
        len: usize,
        entry_idx: usize,
        overrides: TemplateOverrides,
        packing: TemplatePacking,
    },
    Grib1 {
        var_idx: usize,
        offset: usize,
        len: usize,
        entry_idx: usize,
        overrides: Grib1TemplateOverrides,
        packing: Grib1TemplatePacking,
    },
}

fn build_tpl_grib2_packing(
    packing_opt: Option<&str>,
    bpv_opt: Option<u8>,
    dec_opt: Option<i16>,
    precision: u8,
    eff_meta: Option<&Bound<'_, PyDict>>,
) -> PyResult<TemplatePacking> {
    match packing_opt {
        None | Some("template") => Ok(TemplatePacking::Inherit {
            bits_per_value: bpv_opt,
            decimal_scale_factor: dec_opt,
        }),
        Some(pack_name) => Ok(TemplatePacking::Explicit(parse_packing_spec(
            pack_name,
            bpv_opt.unwrap_or(16),
            dec_opt.unwrap_or(0),
            precision,
            eff_meta,
        )?)),
    }
}

fn build_tpl_grib1_packing(
    packing_opt: Option<&str>,
    bpv_opt: Option<u8>,
    dec_opt: Option<i16>,
    precision: u8,
    eff_meta: Option<&Bound<'_, PyDict>>,
) -> PyResult<Grib1TemplatePacking> {
    match packing_opt {
        None | Some("template") => Ok(Grib1TemplatePacking::Inherit {
            bits_per_value: bpv_opt,
            decimal_scale_factor: dec_opt,
        }),
        Some(pack_name) => Ok(Grib1TemplatePacking::Explicit {
            packing: parse_grib1_packing(pack_name, precision, bpv_opt, eff_meta)?,
            bits_per_value: bpv_opt.unwrap_or(16),
            decimal_scale_factor: dec_opt.unwrap_or(0),
        }),
    }
}

/// Write an xarray Dataset/DataArray by cloning matched sub-messages from a memory-mapped
/// multi-message GRIB template file directly in Rust without Python per-message template copying.
#[pyfunction]
#[pyo3(signature = (
    path,
    template_path,
    var_entries,
    mode="wb",
    strict=true,
    definitions_path=None,
    bundle_submessages=false,
    edition=None,
    key_overrides=None,
    return_jump_info=false,
    compression="auto",
    compression_level=None,
    progress=None,
))]
#[allow(clippy::too_many_arguments)]
fn write_grib_from_template_file<'py>(
    py: Python<'py>,
    path: PathBuf,
    template_path: PathBuf,
    var_entries: &Bound<'py, PyAny>,
    mode: &str,
    strict: bool,
    definitions_path: Option<Vec<String>>,
    bundle_submessages: bool,
    edition: Option<u8>,
    key_overrides: Option<Bound<'py, PyDict>>,
    return_jump_info: bool,
    compression: Option<&str>,
    compression_level: Option<i32>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let out_comp = OutputCompression::resolve(compression, compression_level, &path)
        .map_err(encode_err_to_py)?;
    if return_jump_info && out_comp.is_compressed() {
        return Err(PyValueError::new_err(
            "return_jump_info=True is not supported when output compression is active (compressed stream byte offsets are not GRIB message offsets)",
        ));
    }
    let progress_arg = parse_progress_arg(progress)?;
    if let Some(ed) = edition {
        if !matches!(ed, 1 | 2) {
            return Err(PyValueError::new_err(format!(
                "unsupported GRIB edition {ed}, expected 1 or 2"
            )));
        }
        if ed == 1 && bundle_submessages {
            return Err(PyValueError::new_err(
                "bundle_submessages=True is only supported for GRIB edition 2",
            ));
        }
    }
    let append = match mode {
        "wb" | "w" => false,
        "ab" | "a" => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported file mode '{other}', expected 'wb' or 'ab'"
            )));
        }
    };

    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let reg_arc = overlay_reg.map(Arc::new);
    let tpl_path_clone = template_path.clone();
    let tpl_reg = reg_arc.clone();
    let tpl_file = detach_serial(py, move || {
        let reg = tpl_reg.as_deref().unwrap_or_else(|| Registry::global());
        TemplateFile::open(&tpl_path_clone, reg)
    })
    .map_err(encode_err_to_py)?;
    let reg = reg_arc.as_deref().unwrap_or_else(|| Registry::global());

    let mut owners: Vec<Py<PyAny>> = Vec::new();
    let mut var_values: Vec<SendValues> = Vec::new();
    let mut jobs: Vec<PreparedTplJob> = Vec::new();

    for item_res in var_entries.try_iter()? {
        let item = item_res?;
        let tup = item
            .cast::<PyTuple>()
            .map_err(|_| PyValueError::new_err("each var_entry must be a 13-tuple"))?;
        if tup.len() != 13 {
            return Err(PyValueError::new_err(format!(
                "var_entry must have 13 items, got {}",
                tup.len()
            )));
        }
        let var_name: String = tup.get_item(0)?.extract()?;
        let match_sn: Option<String> = tup.get_item(1)?.extract()?;
        let match_cf: Option<String> = tup.get_item(2)?.extract()?;
        let match_pid: Option<i64> = tup.get_item(3)?.extract()?;
        let fb_sn: Option<String> = tup.get_item(4)?.extract()?;
        let fb_pid: Option<i64> = tup.get_item(5)?.extract()?;
        let send_vals = extract_input_values(&tup.get_item(6)?, &mut owners)?;
        let field_metas_obj = tup.get_item(7)?;
        let field_metas: Vec<Option<Bound<'_, PyDict>>> = field_metas_obj.extract()?;
        let n_fields = field_metas.len();
        if n_fields == 0 {
            return Err(PyValueError::new_err(format!(
                "variable '{var_name}' has 0 fields to write"
            )));
        }
        let total_vals = send_vals.len();
        if total_vals % n_fields != 0 {
            return Err(PyValueError::new_err(format!(
                "variable '{var_name}' buffer length {total_vals} is not divisible by {n_fields} fields"
            )));
        }
        let n_pts = total_vals / n_fields;

        let packing_opt: Option<String> = tup.get_item(8)?.extract()?;
        let bpv_opt: Option<u8> = tup.get_item(9)?.extract()?;
        let dec_opt: Option<i16> = tup.get_item(10)?.extract()?;
        let precision: u8 = tup.get_item(11)?.extract()?;
        let row_ko_obj = tup.get_item(12)?;
        let row_ko: Option<Bound<'_, PyDict>> = if row_ko_obj.is_none() {
            None
        } else {
            Some(row_ko_obj.extract()?)
        };
        let merged_ko = merge_pydicts(py, key_overrides.as_ref(), row_ko.as_ref())?;

        let mut matched =
            tpl_file.match_entries(match_sn.as_deref(), match_cf.as_deref(), match_pid);
        if matched.is_empty() && (fb_sn.is_some() || fb_pid.is_some()) {
            matched = tpl_file.match_entries(fb_sn.as_deref(), None, fb_pid);
        }
        if matched.is_empty() {
            return Err(PyValueError::new_err(format!(
                "no template messages matched variable '{var_name}' (shortName={match_sn:?}, paramId={match_pid:?}) in '{}'",
                template_path.display()
            )));
        }
        if strict && matched.len() != n_fields {
            return Err(PyValueError::new_err(format!(
                "strict=True: variable '{var_name}' has {n_fields} field(s), but template '{}' has {} matching message(s)",
                template_path.display(),
                matched.len()
            )));
        }
        if !strict && n_fields > matched.len() {
            return Err(PyValueError::new_err(format!(
                "variable '{var_name}' has {n_fields} field(s), exceeding the {} matching message(s) in template '{}'",
                matched.len(),
                template_path.display()
            )));
        }

        let var_idx = var_values.len();
        var_values.push(send_vals);

        for (field_i, &entry_idx) in matched[..n_fields].iter().enumerate() {
            let (tpl_slice, tpl_sub_idx, tpl_ed) = tpl_file
                .submessage_slice(entry_idx)
                .ok_or_else(|| PyIndexError::new_err("template entry index out of range"))?;
            if let Some(req_ed) = edition {
                if req_ed != tpl_ed {
                    return Err(PyValueError::new_err(format!(
                        "template submessage edition {tpl_ed} does not match requested edition={req_ed}"
                    )));
                }
            }
            if bundle_submessages && tpl_ed == 1 {
                return Err(PyValueError::new_err(
                    "bundle_submessages=True is only supported for GRIB edition 2",
                ));
            }

            let meta_ref = field_metas[field_i].as_ref();
            let eff_meta = merge_pydicts(py, meta_ref, merged_ko.as_ref())?;
            let offset = field_i * n_pts;

            if tpl_ed == 1 {
                let packing = build_tpl_grib1_packing(
                    packing_opt.as_deref(),
                    bpv_opt,
                    dec_opt,
                    precision,
                    eff_meta.as_ref(),
                )?;
                let overrides = parse_grib1_template_overrides(meta_ref, merged_ko.as_ref(), reg)?;
                jobs.push(PreparedTplJob::Grib1 {
                    var_idx,
                    offset,
                    len: n_pts,
                    entry_idx,
                    overrides,
                    packing,
                });
            } else {
                let packing = build_tpl_grib2_packing(
                    packing_opt.as_deref(),
                    bpv_opt,
                    dec_opt,
                    precision,
                    eff_meta.as_ref(),
                )?;
                let overrides = parse_template_overrides(
                    meta_ref,
                    merged_ko.as_ref(),
                    tpl_slice,
                    tpl_sub_idx,
                    reg,
                )?;
                jobs.push(PreparedTplJob::Grib2 {
                    var_idx,
                    offset,
                    len: n_pts,
                    entry_idx,
                    overrides,
                    packing,
                });
            }
        }
    }

    let total_expected_msgs = if bundle_submessages {
        usize::from(!jobs.is_empty())
    } else {
        jobs.len()
    };
    let mut batches: Vec<DetachedBatch<'_>> = Vec::new();
    let mut idx = 0usize;
    while idx < jobs.len() {
        match &jobs[idx] {
            PreparedTplJob::Grib2 { .. } => {
                let start = idx;
                while idx < jobs.len() && matches!(jobs[idx], PreparedTplJob::Grib2 { .. }) {
                    idx += 1;
                }
                let mut batch = Vec::with_capacity(idx - start);
                for j in &jobs[start..idx] {
                    if let PreparedTplJob::Grib2 {
                        var_idx,
                        offset,
                        len,
                        entry_idx,
                        overrides,
                        packing,
                    } = j
                    {
                        let (tpl_slice, tpl_sub_idx, _) =
                            tpl_file.submessage_slice(*entry_idx).ok_or_else(|| {
                                PyValueError::new_err(format!(
                                    "template submessage index {entry_idx} out of range"
                                ))
                            })?;
                        batch.push(EncodeJob::FromTemplateWithOptions {
                            template: tpl_slice,
                            // SAFETY: `var_values` is pinned by Python owners held across the detached block.
                            values: unsafe {
                                slice_send_values(&var_values[*var_idx], *offset, *len)
                            },
                            overrides,
                            packing: *packing,
                            sub_index: tpl_sub_idx,
                        });
                    }
                }
                batches.push(DetachedBatch::Grib2(batch));
            }
            PreparedTplJob::Grib1 { .. } => {
                let start = idx;
                while idx < jobs.len() && matches!(jobs[idx], PreparedTplJob::Grib1 { .. }) {
                    idx += 1;
                }
                let mut batch = Vec::with_capacity(idx - start);
                for j in &jobs[start..idx] {
                    if let PreparedTplJob::Grib1 {
                        var_idx,
                        offset,
                        len,
                        entry_idx,
                        overrides,
                        packing,
                    } = j
                    {
                        let (tpl_slice, _, _) =
                            tpl_file.submessage_slice(*entry_idx).ok_or_else(|| {
                                PyValueError::new_err(format!(
                                    "template submessage index {entry_idx} out of range"
                                ))
                            })?;
                        batch.push(Grib1StreamJob::FromTemplate {
                            template: tpl_slice,
                            // SAFETY: `var_values` is pinned by Python owners held across the detached block.
                            values: unsafe {
                                slice_send_values(&var_values[*var_idx], *offset, *len)
                            },
                            overrides,
                            packing: *packing,
                        });
                    }
                }
                batches.push(DetachedBatch::Grib1(batch));
            }
        }
    }

    let out = stream_batches_to_file_py(
        py,
        &path,
        append,
        return_jump_info,
        out_comp,
        &progress_arg,
        total_expected_msgs,
        bundle_submessages,
        batches,
    )?;
    drop(owners);
    Ok(out)
}

fn dict_opt_item_local<'py>(
    d: &Bound<'py, PyDict>,
    keys: &[&str],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    for &k in keys {
        if let Some(v) = d.get_item(k)? {
            if !v.is_none() {
                return Ok(Some(v));
            }
        }
    }
    Ok(None)
}

fn dict_opt_val<'py, T>(d: &Bound<'py, PyDict>, keys: &[&str]) -> PyResult<Option<T>>
where
    T: for<'a> pyo3::FromPyObject<'a, 'py>,
    for<'a> <T as pyo3::FromPyObject<'a, 'py>>::Error: Into<PyErr>,
{
    match dict_opt_item_local(d, keys)? {
        Some(v) => v.extract::<T>().map(Some).map_err(Into::into),
        None => Ok(None),
    }
}

fn dict_opt_int_checked(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<i64>> {
    let Some(v) = dict_opt_item_local(d, keys)? else {
        return Ok(None);
    };
    if v.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyValueError::new_err(format!(
            "boolean value is not valid for integer key {}",
            keys[0]
        )));
    }
    v.extract::<i64>().map(Some)
}

fn dict_opt_pos_usize(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<usize>> {
    let Some(raw) = dict_opt_int_checked(d, keys)? else {
        return Ok(None);
    };
    if raw <= 0 {
        return Err(PyValueError::new_err(format!(
            "{} must be >= 1, got {raw}",
            keys[0]
        )));
    }
    usize::try_from(raw)
        .map(Some)
        .map_err(|_| PyValueError::new_err(format!("{} value {raw} out of usize range", keys[0])))
}

fn ws_opt_item<'py>(
    primary: Option<&Bound<'py, PyDict>>,
    fallback: &Bound<'py, PyDict>,
    keys: &[&str],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if let Some(p) = primary {
        if let Some(v) = dict_opt_item_local(p, keys)? {
            return Ok(Some(v));
        }
    }
    dict_opt_item_local(fallback, keys)
}

fn ws_opt_val<'py, T>(
    primary: Option<&Bound<'py, PyDict>>,
    fallback: &Bound<'py, PyDict>,
    keys: &[&str],
) -> PyResult<Option<T>>
where
    T: for<'a> pyo3::FromPyObject<'a, 'py>,
    for<'a> <T as pyo3::FromPyObject<'a, 'py>>::Error: Into<PyErr>,
{
    match ws_opt_item(primary, fallback, keys)? {
        Some(v) => v.extract::<T>().map(Some).map_err(Into::into),
        None => Ok(None),
    }
}

fn parse_quantize_mode(raw: &str) -> PyResult<QuantizeMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "round" | "round_nearest_even" | "round-nearest-even" | "nearest" => {
            Ok(QuantizeMode::RoundNearestEven)
        }
        "truncate" | "trunc" => Ok(QuantizeMode::Truncate),
        _ => Err(PyValueError::new_err(format!(
            "unsupported quantizeMode '{raw}'; expected 'round' or 'truncate'"
        ))),
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct ParsedPoolArgs {
    num_threads: Option<usize>,
    wavefront_bytes: Option<usize>,
}

impl ParsedPoolArgs {
    fn is_custom(self) -> bool {
        self.num_threads.is_some() || self.wavefront_bytes.is_some()
    }

    fn to_pool_config(self) -> EncodePoolConfig {
        EncodePoolConfig {
            num_threads: self.num_threads,
            wavefront_bytes: self
                .wavefront_bytes
                .unwrap_or(DEFAULT_WRITE_WAVEFRONT_BYTES),
            default_options: EncodeOptions::default(),
        }
    }
}

fn parse_quantize_and_pool_options(
    eff_meta: Option<&Bound<'_, PyDict>>,
) -> PyResult<(EncodeOptions, ParsedPoolArgs)> {
    let Some(d) = eff_meta else {
        return Ok((EncodeOptions::default(), ParsedPoolArgs::default()));
    };
    let quantize_bits = match dict_opt_int_checked(d, &["quantizeBits", "quantize_bits"])? {
        Some(raw) => {
            if raw <= 0 {
                return Err(PyValueError::new_err(format!(
                    "quantizeBits must be >= 1 when enabled (got {raw}; use None for lossless bypass)"
                )));
            }
            let bits = u8::try_from(raw).map_err(|_| {
                PyValueError::new_err(format!(
                    "quantizeBits {raw} exceeds maximum representable precision (1..=23 for float32, 1..=52 for float64)"
                ))
            })?;
            Some(bits)
        }
        None => None,
    };
    let mode = match dict_opt_val::<String>(d, &["quantizeMode", "quantize_mode"])? {
        Some(s) => parse_quantize_mode(&s)?,
        None => QuantizeMode::RoundNearestEven,
    };
    let num_threads = dict_opt_pos_usize(d, &["numThreads", "num_threads"])?;
    let wavefront_bytes = dict_opt_pos_usize(d, &["wavefrontBytes", "wavefront_bytes"])?;
    Ok((
        EncodeOptions {
            quantize: QuantizeConfig {
                quantize_bits,
                mode,
                ..QuantizeConfig::default()
            },
        },
        ParsedPoolArgs {
            num_threads,
            wavefront_bytes,
        },
    ))
}

fn merge_pool_config(acc: &mut ParsedPoolArgs, next: ParsedPoolArgs) -> PyResult<()> {
    if let Some(nt) = next.num_threads {
        if let Some(prev) = acc.num_threads {
            if prev != nt {
                return Err(PyValueError::new_err(format!(
                    "conflicting numThreads in batch: {prev} vs {nt}"
                )));
            }
        }
        acc.num_threads = Some(nt);
    }
    if let Some(wb) = next.wavefront_bytes {
        if let Some(prev) = acc.wavefront_bytes {
            if prev != wb {
                return Err(PyValueError::new_err(format!(
                    "conflicting wavefrontBytes in batch: {prev} vs {wb}"
                )));
            }
        }
        acc.wavefront_bytes = Some(wb);
    }
    Ok(())
}

fn parse_pdt_num_checked(d: &Bound<'_, PyDict>) -> PyResult<Option<u16>> {
    let Some(v) = dict_opt_item_local(d, &["productDefinitionTemplateNumber", "pdt"])? else {
        return Ok(None);
    };
    let pdt_u16 = if v.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyValueError::new_err(
            "boolean value is not valid for productDefinitionTemplateNumber",
        ));
    } else if let Ok(raw_int) = v.extract::<i64>() {
        u16::try_from(raw_int).map_err(|_| {
            PyValueError::new_err(format!(
                "productDefinitionTemplateNumber {raw_int} out of u16 range"
            ))
        })?
    } else if let Ok(raw_str) = v.extract::<String>() {
        let trimmed = raw_str.trim();
        let norm = trimmed.strip_prefix("4.").unwrap_or(trimmed);
        norm.parse::<u16>().map_err(|_| {
            PyValueError::new_err(format!(
                "invalid productDefinitionTemplateNumber '{raw_str}'"
            ))
        })?
    } else if let Ok(raw_f) = v.extract::<f64>() {
        const KNOWN_FLOAT_PDTS: &[(f64, u16)] = &[
            (4.52, 52),
            (4.99, 99),
            (4.101, 101),
            (4.102, 102),
            (4.103, 103),
            (4.104, 104),
        ];
        KNOWN_FLOAT_PDTS
            .iter()
            .find_map(|&(known_f, pdt_val)| {
                (raw_f.is_finite() && (raw_f - known_f).abs() < 1e-9).then_some(pdt_val)
            })
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "ambiguous or unsupported float pdt={raw_f}; pass an integer (e.g. 99, 100) or string (e.g. '4.99', '4.100')"
                ))
            })?
    } else {
        return Err(PyValueError::new_err(
            "productDefinitionTemplateNumber must be an integer or string",
        ));
    };
    reject_reserved_pdt(pdt_u16).map_err(encode_err_to_py)?;
    Ok(Some(pdt_u16))
}

fn parse_seq_params(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(i8, i32)>> {
    if let Ok(pairs) = obj.extract::<Vec<(i8, i32)>>() {
        return Ok(pairs);
    }
    let items: Vec<Bound<'_, PyAny>> = obj.extract()?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if let Ok((sf, sv)) = item.extract::<(i8, i32)>() {
            out.push((sf, sv));
        } else if let Ok([sf_raw, sv_raw]) = item.extract::<[i64; 2]>() {
            let sf = i8::try_from(sf_raw).map_err(|_| {
                PyValueError::new_err(format!("sequence scaleFactor {sf_raw} out of i8 range"))
            })?;
            let sv = i32::try_from(sv_raw).map_err(|_| {
                PyValueError::new_err(format!("sequence scaledValue {sv_raw} out of i32 range"))
            })?;
            out.push((sf, sv));
        } else if let Ok(d) = item.cast::<PyDict>() {
            let sf = dict_opt_val::<i8>(d, &["scaleFactor", "scale_factor"])?.ok_or_else(|| {
                PyValueError::new_err("sequence parameter dict requires scaleFactor")
            })?;
            let sv =
                dict_opt_val::<i32>(d, &["scaledValue", "scaled_value"])?.ok_or_else(|| {
                    PyValueError::new_err("sequence parameter dict requires scaledValue")
                })?;
            out.push((sf, sv));
        } else {
            return Err(PyValueError::new_err(
                "sequence parameters must be (scaleFactor, scaledValue) pairs or dicts",
            ));
        }
    }
    Ok(out)
}

fn parse_wave_ensemble(
    primary: Option<&Bound<'_, PyDict>>,
    fallback: &Bound<'_, PyDict>,
    existing: Option<EnsembleSpec>,
) -> PyResult<Option<EnsembleSpec>> {
    if let Some(ens) = existing {
        return Ok(Some(ens));
    }
    let pert = ws_opt_val::<u8>(primary, fallback, &["perturbationNumber", "number"])?;
    let total = ws_opt_val::<u8>(
        primary,
        fallback,
        &["numberOfForecastsInEnsemble", "totalNumber"],
    )?;
    let ens_type = ws_opt_val::<u8>(primary, fallback, &["typeOfEnsembleForecast"])?;
    match (pert, total, ens_type) {
        (None, None, None) => Ok(None),
        (Some(p), total_opt, type_opt) => Ok(Some(EnsembleSpec {
            type_of_ensemble_forecast: type_opt.unwrap_or(if p == 0 { 0 } else { 3 }),
            perturbation_number: p,
            number_of_forecasts_in_ensemble: total_opt.unwrap_or(0),
        })),
        (None, Some(t), type_opt) => Ok(Some(EnsembleSpec {
            type_of_ensemble_forecast: type_opt.unwrap_or(3),
            perturbation_number: 0,
            number_of_forecasts_in_ensemble: t,
        })),
        (None, None, Some(_)) => Err(PyValueError::new_err(
            "typeOfEnsembleForecast requires perturbationNumber (or number)",
        )),
    }
}

fn build_wave_spectra_spec_from_dicts(
    ws_dict: Option<&Bound<'_, PyDict>>,
    eff_meta: &Bound<'_, PyDict>,
    pdt: Option<u16>,
) -> PyResult<Option<WaveSpectraSpec>> {
    let has_formula_keys = ws_opt_item(
        ws_dict,
        eff_meta,
        &[
            "typeOfWaveDirectionSequence",
            "typeOfWaveFrequencySequence",
            "directionSequenceParameters",
            "frequencySequenceParameters",
        ],
    )?
    .is_some();
    let has_list_keys = ws_opt_item(
        ws_dict,
        eff_meta,
        &[
            "waveDirections",
            "directions",
            "waveFrequencies",
            "frequencies",
            "scaledValuesOfWaveDirections",
            "scaledDirections",
            "scaledValuesOfWaveFrequencies",
            "scaledFrequencies",
        ],
    )?
    .is_some();

    if ws_dict.is_none() && !matches!(pdt, Some(99..=102)) && !has_formula_keys && !has_list_keys {
        return Ok(None);
    }
    if matches!(pdt, Some(103 | 104)) {
        return Ok(None);
    }

    let wave_direction_number = ws_opt_val::<u16>(
        ws_dict,
        eff_meta,
        &["waveDirectionNumber", "directionNumber"],
    )?
    .unwrap_or(1);
    let wave_frequency_number = ws_opt_val::<u16>(
        ws_dict,
        eff_meta,
        &["waveFrequencyNumber", "frequencyNumber"],
    )?
    .unwrap_or(1);

    let wants_formula = matches!(pdt, Some(101 | 102)) || has_formula_keys;
    if matches!(pdt, Some(99 | 100)) && has_formula_keys {
        return Err(PyValueError::new_err(
            "PDT 4.99/4.100 require explicit direction/frequency bin lists, not formula sequence parameters (use 4.101/4.102)",
        ));
    }
    if matches!(pdt, Some(101 | 102)) && has_list_keys {
        return Err(PyValueError::new_err(
            "PDT 4.101/4.102 use formula sequence parameters, not explicit bin lists (use 4.99/4.100)",
        ));
    }

    let spec = if wants_formula {
        let type_dir = ws_opt_val::<u8>(
            ws_dict,
            eff_meta,
            &[
                "typeOfWaveDirectionSequence",
                "type_of_wave_direction_sequence",
            ],
        )?
        .ok_or_else(|| {
            PyValueError::new_err(
                "wave spectra formula PDT 4.101/4.102 requires typeOfWaveDirectionSequence",
            )
        })?;
        let type_freq = ws_opt_val::<u8>(
            ws_dict,
            eff_meta,
            &[
                "typeOfWaveFrequencySequence",
                "type_of_wave_frequency_sequence",
            ],
        )?
        .ok_or_else(|| {
            PyValueError::new_err(
                "wave spectra formula PDT 4.101/4.102 requires typeOfWaveFrequencySequence",
            )
        })?;
        let dir_params = match ws_opt_item(
            ws_dict,
            eff_meta,
            &[
                "directionSequenceParameters",
                "direction_sequence_parameters",
            ],
        )? {
            Some(obj) => parse_seq_params(&obj)?,
            None => Vec::new(),
        };
        let freq_params = match ws_opt_item(
            ws_dict,
            eff_meta,
            &[
                "frequencySequenceParameters",
                "frequency_sequence_parameters",
            ],
        )? {
            Some(obj) => parse_seq_params(&obj)?,
            None => Vec::new(),
        };
        let nd = ws_opt_val::<u16>(
            ws_dict,
            eff_meta,
            &["numberOfWaveDirections", "number_of_wave_directions"],
        )?
        .ok_or_else(|| {
            PyValueError::new_err(
                "wave spectra formula PDT 4.101/4.102 requires numberOfWaveDirections",
            )
        })?;
        let nf = ws_opt_val::<u16>(
            ws_dict,
            eff_meta,
            &["numberOfWaveFrequencies", "number_of_wave_frequencies"],
        )?
        .ok_or_else(|| {
            PyValueError::new_err(
                "wave spectra formula PDT 4.101/4.102 requires numberOfWaveFrequencies",
            )
        })?;
        WaveSpectraSpec {
            direction_number: wave_direction_number,
            number_of_directions: nd,
            frequency_number: wave_frequency_number,
            number_of_frequencies: nf,
            mode: WaveSpectraMode::Formula {
                type_of_direction_sequence: type_dir,
                direction_sequence_params: dir_params,
                type_of_frequency_sequence: type_freq,
                frequency_sequence_params: freq_params,
            },
            ensemble: None,
        }
    } else if let (Some(dirs_sv), Some(freqs_sv)) = (
        ws_opt_val::<Vec<u32>>(
            ws_dict,
            eff_meta,
            &["scaledValuesOfWaveDirections", "scaledDirections"],
        )?,
        ws_opt_val::<Vec<u32>>(
            ws_dict,
            eff_meta,
            &["scaledValuesOfWaveFrequencies", "scaledFrequencies"],
        )?,
    ) {
        let sf_dir = ws_opt_val::<i8>(
            ws_dict,
            eff_meta,
            &["scaleFactorOfWaveDirections", "directionScaleFactor"],
        )?
        .unwrap_or(0);
        let sf_freq = ws_opt_val::<i8>(
            ws_dict,
            eff_meta,
            &["scaleFactorOfWaveFrequencies", "frequencyScaleFactor"],
        )?
        .unwrap_or(0);
        let nd_default = u16::try_from(dirs_sv.len()).map_err(|_| {
            PyValueError::new_err("scaledValuesOfWaveDirections length exceeds u16::MAX")
        })?;
        let nf_default = u16::try_from(freqs_sv.len()).map_err(|_| {
            PyValueError::new_err("scaledValuesOfWaveFrequencies length exceeds u16::MAX")
        })?;
        let nd = ws_opt_val::<u16>(ws_dict, eff_meta, &["numberOfWaveDirections"])?
            .unwrap_or(nd_default);
        let nf = ws_opt_val::<u16>(ws_dict, eff_meta, &["numberOfWaveFrequencies"])?
            .unwrap_or(nf_default);
        WaveSpectraSpec {
            direction_number: wave_direction_number,
            number_of_directions: nd,
            frequency_number: wave_frequency_number,
            number_of_frequencies: nf,
            mode: WaveSpectraMode::ExplicitList {
                scale_factor_of_directions: sf_dir,
                scaled_directions: dirs_sv,
                scale_factor_of_frequencies: sf_freq,
                scaled_frequencies: freqs_sv,
            },
            ensemble: None,
        }
    } else {
        let dirs = ws_opt_val::<Vec<f64>>(ws_dict, eff_meta, &["waveDirections", "directions"])?
            .ok_or_else(|| {
                PyValueError::new_err(
                    "wave spectra PDT 4.99/4.100 requires waveDirections (or scaledValuesOfWaveDirections)",
                )
            })?;
        let freqs =
            ws_opt_val::<Vec<f64>>(ws_dict, eff_meta, &["waveFrequencies", "frequencies"])?
                .ok_or_else(|| {
                    PyValueError::new_err(
                        "wave spectra PDT 4.99/4.100 requires waveFrequencies (or scaledValuesOfWaveFrequencies)",
                    )
                })?;
        let mut cfg = WaveBinEncodingConfig {
            direction_scale_factor: ws_opt_val::<i8>(
                ws_dict,
                eff_meta,
                &["scaleFactorOfWaveDirections", "directionScaleFactor"],
            )?,
            frequency_scale_factor: ws_opt_val::<i8>(
                ws_dict,
                eff_meta,
                &["scaleFactorOfWaveFrequencies", "frequencyScaleFactor"],
            )?,
            ..WaveBinEncodingConfig::default()
        };
        if let Some(max_sf) = ws_opt_val::<i8>(
            ws_dict,
            eff_meta,
            &["maxAutoScaleFactor", "max_auto_scale_factor"],
        )? {
            cfg.max_auto_scale_factor = max_sf;
        }
        if let Some(tol) = ws_opt_val::<f64>(ws_dict, eff_meta, &["precisionTol", "precision_tol"])?
        {
            cfg.precision_tol = tol;
        }
        let mut ws = WaveSpectraSpec::from_float_bins(
            wave_direction_number,
            &dirs,
            wave_frequency_number,
            &freqs,
            None,
            cfg,
            &WaveSpectraLimits::default(),
        )
        .map_err(encode_err_to_py)?;
        if let Some(nd) = ws_opt_val::<u16>(ws_dict, eff_meta, &["numberOfWaveDirections"])? {
            ws.number_of_directions = nd;
        }
        if let Some(nf) = ws_opt_val::<u16>(ws_dict, eff_meta, &["numberOfWaveFrequencies"])? {
            ws.number_of_frequencies = nf;
        }
        ws
    };

    spec.validate(&WaveSpectraLimits::default())
        .map_err(encode_err_to_py)?;
    Ok(Some(spec))
}

fn build_wave_period_range_from_dicts(
    wpr_dict: Option<&Bound<'_, PyDict>>,
    eff_meta: &Bound<'_, PyDict>,
    pdt: Option<u16>,
) -> PyResult<Option<WavePeriodRangeSpec>> {
    let has_keys = ws_opt_item(
        wpr_dict,
        eff_meta,
        &[
            "typeOfWavePeriodInterval",
            "lowerWavePeriodLimit",
            "upperWavePeriodLimit",
        ],
    )?
    .is_some();
    if wpr_dict.is_none() && !matches!(pdt, Some(103 | 104)) && !has_keys {
        return Ok(None);
    }
    let mut spec = WavePeriodRangeSpec::default();
    if let Some(t) = ws_opt_val::<u8>(wpr_dict, eff_meta, &["typeOfWavePeriodInterval"])? {
        spec.type_of_wave_period_interval = t;
    }
    spec.lower_wave_period_limit =
        ws_opt_val::<f64>(wpr_dict, eff_meta, &["lowerWavePeriodLimit"])?;
    spec.upper_wave_period_limit =
        ws_opt_val::<f64>(wpr_dict, eff_meta, &["upperWavePeriodLimit"])?;
    if let Some(max_sf) = ws_opt_val::<i8>(
        wpr_dict,
        eff_meta,
        &["maxAutoScaleFactor", "max_auto_scale_factor"],
    )? {
        spec.max_auto_scale_factor = max_sf;
    }
    if let Some(tol) = ws_opt_val::<f64>(wpr_dict, eff_meta, &["precisionTol", "precision_tol"])? {
        spec.precision_tol = tol;
    }
    Ok(Some(spec))
}

fn sync_extended_grid_time(spec: &mut Grib2EncodeSpec, d: &Bound<'_, PyDict>) -> PyResult<()> {
    let has_explicit_year = dict_opt_item_local(d, &["year"])?.is_some();
    if has_explicit_year {
        return Ok(());
    }
    if let Some(ref mut ext_grid) = spec.extended_grid {
        match ext_grid {
            ExtendedGridSpec::Hovmoller(ref mut g) => {
                g.year = spec.year;
                g.month = spec.month;
                g.day = spec.day;
                g.hour = spec.hour;
                g.minute = spec.minute;
                g.second = spec.second;
            }
            ExtendedGridSpec::TimeSection(ref mut g) => {
                g.year = spec.year;
                g.month = spec.month;
                g.day = spec.day;
                g.hour = spec.hour;
                g.minute = spec.minute;
                g.second = spec.second;
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_grib2_spec_with_wave_extensions(
    eff_meta: Option<&Bound<'_, PyDict>>,
    n_values: usize,
    reg: &Registry,
) -> PyResult<Grib2EncodeSpec> {
    let Some(d) = eff_meta else {
        return parse_grib2_encode_spec(None, n_values, reg);
    };
    let pdt = parse_pdt_num_checked(d)?;
    let ws_obj = dict_opt_item_local(d, &["waveSpectra", "wave_spectra"])?;
    let ws_dict = match ws_obj.as_ref() {
        Some(obj) => Some(obj.cast::<PyDict>().map_err(|_| {
            PyValueError::new_err("waveSpectra must be a dict mapping wave bin specification keys")
        })?),
        None => None,
    };
    let wpr_obj = dict_opt_item_local(d, &["wavePeriodRange", "wave_period_range"])?;
    let wpr_dict = match wpr_obj.as_ref() {
        Some(obj) => Some(obj.cast::<PyDict>().map_err(|_| {
            PyValueError::new_err("wavePeriodRange must be a dict mapping period interval keys")
        })?),
        None => None,
    };

    let ws_spec = build_wave_spectra_spec_from_dicts(ws_dict, d, pdt)?;
    let wpr_spec = build_wave_period_range_from_dicts(wpr_dict, d, pdt)?;

    let mut spec = if matches!(pdt, Some(99..=104)) || ws_spec.is_some() || wpr_spec.is_some() {
        let d_clean = d.copy()?;
        if d_clean.contains("productDefinitionTemplateNumber")? {
            d_clean.del_item("productDefinitionTemplateNumber")?;
        }
        parse_grib2_encode_spec(Some(&d_clean), n_values, reg)?
    } else {
        parse_grib2_encode_spec(Some(d), n_values, reg)?
    };

    if ws_spec.is_some() && wpr_spec.is_some() {
        return Err(PyValueError::new_err(
            "waveSpectra and wavePeriodRange cannot be specified on the same message",
        ));
    }
    if ws_spec.is_some() || wpr_spec.is_some() {
        let primary_dict = ws_dict.or(wpr_dict);
        spec.ensemble = parse_wave_ensemble(primary_dict, d, spec.ensemble)?;
        if matches!(pdt, Some(100 | 102 | 104)) && spec.ensemble.is_none() {
            return Err(PyValueError::new_err(
                "ensemble wave PDT (4.100/4.102/4.104) requires perturbationNumber/number and numberOfForecastsInEnsemble/totalNumber",
            ));
        }
        if matches!(pdt, Some(99 | 101 | 103)) && spec.ensemble.is_some() {
            return Err(PyValueError::new_err(
                "deterministic wave PDT (4.99/4.101/4.103) cannot be combined with ensemble keys (use 4.100/4.102/4.104)",
            ));
        }
        spec.wave_spectra = ws_spec;
        spec.wave_period_range = wpr_spec;
    }

    sync_extended_grid_time(&mut spec, d)?;
    Ok(spec)
}

enum PreparedBatchKind {
    Grib2Spec {
        spec: Box<Grib2EncodeSpec>,
        packing: PackingSpec,
        options: EncodeOptions,
    },
    Grib2TemplateBytes {
        tpl_idx: usize,
        overrides: TemplateOverrides,
        packing: TemplatePacking,
        sub_index: usize,
        options: EncodeOptions,
    },
    Grib2TemplateFile {
        entry_idx: usize,
        overrides: TemplateOverrides,
        packing: TemplatePacking,
        options: EncodeOptions,
    },
    Grib1Spec {
        spec: Grib1EncodeSpec,
        packing: Grib1Packing,
        bits_per_value: u8,
        decimal_scale_factor: i16,
    },
    Grib1TemplateBytes {
        tpl_idx: usize,
        overrides: Grib1TemplateOverrides,
        packing: Grib1TemplatePacking,
    },
    Grib1TemplateFile {
        entry_idx: usize,
        overrides: Grib1TemplateOverrides,
        packing: Grib1TemplatePacking,
    },
}

struct PreparedBatchJob {
    val_idx: usize,
    offset: usize,
    len: usize,
    kind: PreparedBatchKind,
    pool: ParsedPoolArgs,
}

impl PreparedBatchKind {
    #[inline]
    fn is_grib2(&self) -> bool {
        matches!(
            self,
            Self::Grib2Spec { .. }
                | Self::Grib2TemplateBytes { .. }
                | Self::Grib2TemplateFile { .. }
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_template_bytes_batch_kind(
    tpl_idx: usize,
    tpl_slice: &[u8],
    edition: u8,
    sub_idx_opt: Option<usize>,
    packing: Option<&str>,
    bits_per_value: Option<u8>,
    decimal_scale_factor: Option<i16>,
    precision: u8,
    meta_ref: Option<&Bound<'_, PyDict>>,
    key_overrides: Option<&Bound<'_, PyDict>>,
    eff_meta: Option<&Bound<'_, PyDict>>,
    options: EncodeOptions,
    reg: &Registry,
) -> PyResult<PreparedBatchKind> {
    if edition == 1 {
        let pack = build_tpl_grib1_packing(
            packing,
            bits_per_value,
            decimal_scale_factor,
            precision,
            eff_meta,
        )?;
        let overrides = parse_grib1_template_overrides(meta_ref, key_overrides, reg)?;
        Ok(PreparedBatchKind::Grib1TemplateBytes {
            tpl_idx,
            overrides,
            packing: pack,
        })
    } else {
        let si = sub_idx_opt.unwrap_or(0);
        let pack = build_tpl_grib2_packing(
            packing,
            bits_per_value,
            decimal_scale_factor,
            precision,
            eff_meta,
        )?;
        let overrides = parse_template_overrides(meta_ref, key_overrides, tpl_slice, si, reg)?;
        Ok(PreparedBatchKind::Grib2TemplateBytes {
            tpl_idx,
            overrides,
            packing: pack,
            sub_index: si,
            options,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_template_file_batch_kind(
    tf: &TemplateFile,
    entry_idx: usize,
    requested_edition: Option<u8>,
    bundle_submessages: bool,
    packing: Option<&str>,
    bits_per_value: Option<u8>,
    decimal_scale_factor: Option<i16>,
    precision: u8,
    meta_ref: Option<&Bound<'_, PyDict>>,
    key_overrides: Option<&Bound<'_, PyDict>>,
    eff_meta: Option<&Bound<'_, PyDict>>,
    options: EncodeOptions,
    reg: &Registry,
) -> PyResult<PreparedBatchKind> {
    let (tpl_slice, tpl_sub_idx, tpl_ed) = tf
        .submessage_slice(entry_idx)
        .ok_or_else(|| PyIndexError::new_err("template entry index out of range"))?;
    if let Some(req_ed) = requested_edition {
        if req_ed != tpl_ed {
            return Err(PyValueError::new_err(format!(
                "template submessage edition {tpl_ed} does not match requested edition={req_ed}"
            )));
        }
    }
    if bundle_submessages && tpl_ed == 1 {
        return Err(PyValueError::new_err(
            "bundle_submessages=True is only supported for GRIB edition 2",
        ));
    }
    if tpl_ed == 1 {
        let pack = build_tpl_grib1_packing(
            packing,
            bits_per_value,
            decimal_scale_factor,
            precision,
            eff_meta,
        )?;
        let overrides = parse_grib1_template_overrides(meta_ref, key_overrides, reg)?;
        Ok(PreparedBatchKind::Grib1TemplateFile {
            entry_idx,
            overrides,
            packing: pack,
        })
    } else {
        let pack = build_tpl_grib2_packing(
            packing,
            bits_per_value,
            decimal_scale_factor,
            precision,
            eff_meta,
        )?;
        let overrides =
            parse_template_overrides(meta_ref, key_overrides, tpl_slice, tpl_sub_idx, reg)?;
        Ok(PreparedBatchKind::Grib2TemplateFile {
            entry_idx,
            overrides,
            packing: pack,
            options,
        })
    }
}

fn build_detached_batches<'a>(
    jobs: &'a [PreparedBatchJob],
    val_store: &'a [SendValues],
    tpl_store: &'a [SendBytes],
    tpl_file: Option<&'a TemplateFile>,
) -> PyResult<Vec<DetachedBatch<'a>>> {
    let mut batches: Vec<DetachedBatch<'a>> = Vec::new();
    let mut idx = 0usize;
    while idx < jobs.len() {
        let is_g2 = jobs[idx].kind.is_grib2();
        let start = idx;
        while idx < jobs.len() && jobs[idx].kind.is_grib2() == is_g2 {
            idx += 1;
        }
        if is_g2 {
            let mut g2_jobs = Vec::with_capacity(idx - start);
            let mut pool = ParsedPoolArgs::default();
            for j in &jobs[start..idx] {
                merge_pool_config(&mut pool, j.pool)?;
                // SAFETY: `val_store` entries are backed by pinned Python buffers alive for this detached block.
                let values = unsafe { slice_send_values(&val_store[j.val_idx], j.offset, j.len) };
                match &j.kind {
                    PreparedBatchKind::Grib2Spec {
                        spec,
                        packing,
                        options,
                    } => {
                        g2_jobs.push(EncodeJob::FromSpecWithOptions {
                            values,
                            spec: spec.as_ref(),
                            packing: *packing,
                            options: *options,
                        });
                    }
                    PreparedBatchKind::Grib2TemplateBytes {
                        tpl_idx,
                        overrides,
                        packing,
                        sub_index,
                        options,
                    } => {
                        g2_jobs.push(EncodeJob::FromTemplateWithEncodeOptions {
                            // SAFETY: `tpl_store` entries are backed by pinned read-only Python bytes alive for this call.
                            template: unsafe { tpl_store[*tpl_idx].as_slice() },
                            values,
                            overrides,
                            packing: *packing,
                            sub_index: *sub_index,
                            options: *options,
                        });
                    }
                    PreparedBatchKind::Grib2TemplateFile {
                        entry_idx,
                        overrides,
                        packing,
                        options,
                    } => {
                        let tf = tpl_file.ok_or_else(|| {
                            PyValueError::new_err("template_file required for template job")
                        })?;
                        let (tpl_slice, sub_idx, _) =
                            tf.submessage_slice(*entry_idx).ok_or_else(|| {
                                PyValueError::new_err(format!(
                                    "template submessage index {entry_idx} out of range"
                                ))
                            })?;
                        g2_jobs.push(EncodeJob::FromTemplateWithEncodeOptions {
                            template: tpl_slice,
                            values,
                            overrides,
                            packing: *packing,
                            sub_index: sub_idx,
                            options: *options,
                        });
                    }
                    _ => unreachable!(),
                }
            }
            if pool.is_custom() {
                batches.push(DetachedBatch::Grib2WithPool {
                    jobs: g2_jobs,
                    pool: pool.to_pool_config(),
                });
            } else {
                batches.push(DetachedBatch::Grib2(g2_jobs));
            }
        } else {
            let mut g1_jobs = Vec::with_capacity(idx - start);
            for j in &jobs[start..idx] {
                // SAFETY: `val_store` entries are backed by pinned Python buffers alive for this detached block.
                let values = unsafe { slice_send_values(&val_store[j.val_idx], j.offset, j.len) };
                match &j.kind {
                    PreparedBatchKind::Grib1Spec {
                        spec,
                        packing,
                        bits_per_value,
                        decimal_scale_factor,
                    } => {
                        g1_jobs.push(Grib1StreamJob::FromSpec {
                            values,
                            spec,
                            packing: *packing,
                            bits_per_value: *bits_per_value,
                            decimal_scale_factor: *decimal_scale_factor,
                        });
                    }
                    PreparedBatchKind::Grib1TemplateBytes {
                        tpl_idx,
                        overrides,
                        packing,
                    } => {
                        g1_jobs.push(Grib1StreamJob::FromTemplate {
                            // SAFETY: `tpl_store` entries are backed by pinned read-only Python bytes alive for this call.
                            template: unsafe { tpl_store[*tpl_idx].as_slice() },
                            values,
                            overrides,
                            packing: *packing,
                        });
                    }
                    PreparedBatchKind::Grib1TemplateFile {
                        entry_idx,
                        overrides,
                        packing,
                    } => {
                        let tf = tpl_file.ok_or_else(|| {
                            PyValueError::new_err("template_file required for template job")
                        })?;
                        let (tpl_slice, _, _) =
                            tf.submessage_slice(*entry_idx).ok_or_else(|| {
                                PyValueError::new_err(format!(
                                    "template submessage index {entry_idx} out of range"
                                ))
                            })?;
                        g1_jobs.push(Grib1StreamJob::FromTemplate {
                            template: tpl_slice,
                            values,
                            overrides,
                            packing: *packing,
                        });
                    }
                    _ => unreachable!(),
                }
            }
            batches.push(DetachedBatch::Grib1(g1_jobs));
        }
    }
    Ok(batches)
}

/// Rust-backed streaming GRIB writer wrapping a single persistent `BufWriter<File>`.
#[pyclass(name = "_RustGribWriter")]
pub(crate) struct PyGribWriter {
    inner: Arc<Mutex<Option<GribStreamWriter>>>,
    path: String,
    append: bool,
    atomic: bool,
    compression: &'static str,
    progress_stderr: Arc<Mutex<Option<ProgressReporter>>>,
    progress_cb: Option<Py<PyAny>>,
    start_time: Instant,
    template_file: Option<Arc<TemplateFile>>,
    template_bytes: Option<Arc<Vec<u8>>>,
    registry: Option<Arc<Registry>>,
}

impl PyGribWriter {
    fn select_template_file_entry(
        tf: &TemplateFile,
        meta: Option<&Bound<'_, PyDict>>,
        ko: Option<&Bound<'_, PyDict>>,
        sub_index: Option<usize>,
    ) -> PyResult<usize> {
        if let Some(si) = sub_index {
            if si >= tf.len() {
                return Err(PyIndexError::new_err(format!(
                    "template sub_index={si} out of range for template file with {} submessage(s)",
                    tf.len()
                )));
            }
            return Ok(si);
        }
        let sn = if let Some(v) = ko_then_meta_item(ko, meta, &["shortName"])? {
            v.extract::<String>().ok()
        } else {
            None
        };
        let pid = if let Some(v) = ko_then_meta_item(ko, meta, &["paramId"])? {
            v.extract::<i64>().ok()
        } else {
            None
        };
        if sn.is_some() || pid.is_some() {
            let matched = tf.match_entries(sn.as_deref(), None, pid);
            if let Some(&first) = matched.first() {
                return Ok(first);
            }
        }
        if tf.is_empty() {
            return Err(PyValueError::new_err("template file has no submessages"));
        }
        Ok(0)
    }

    fn effective_registry<'a>(&'a self, call_overlay: &'a Option<Registry>) -> &'a Registry {
        if let Some(ref r) = call_overlay {
            r
        } else if let Some(ref r) = self.registry {
            r.as_ref()
        } else {
            Registry::global()
        }
    }

    fn snapshot(&self) -> PyResult<(usize, u64, u64)> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyIOError::new_err("GribWriter mutex poisoned"))?;
        Ok(guard.as_ref().map_or((0, 0, 0), |sw| {
            (
                sw.message_count(),
                sw.raw_bytes_written(),
                sw.compressed_bytes_written(),
            )
        }))
    }

    fn emit_cb_outside_detach(
        &self,
        py: Python<'_>,
        messages_total: Option<usize>,
        done: bool,
    ) -> PyResult<()> {
        if let Some(ref cb) = self.progress_cb {
            let (msgs, raw_b, comp_b) = self.snapshot()?;
            let d = write_progress_to_pydict(
                py,
                WriteProgress {
                    messages_done: msgs,
                    messages_total,
                    raw_bytes: raw_b,
                    compressed_bytes: comp_b,
                    elapsed_s: self.start_time.elapsed().as_secs_f64(),
                    done,
                },
            )?;
            cb.call1(py, (d,))?;
        }
        Ok(())
    }

    fn with_open_writer<F, R>(&self, py: Python<'_>, f: F) -> PyResult<R>
    where
        F: FnOnce(&mut GribStreamWriter) -> Result<R, EncodeError> + Send,
        R: Send,
    {
        let arc = Arc::clone(&self.inner);
        detach_serial(py, move || {
            let mut guard = arc.lock().map_err(|_| EncodeError::EncodingFailed {
                msg: "GribWriter mutex poisoned".to_string(),
            })?;
            let sw = guard
                .as_mut()
                .ok_or_else(|| EncodeError::InvalidParameter {
                    msg: "I/O operation on closed GribWriter".to_string(),
                })?;
            f(sw)
        })
        .map_err(encode_err_to_py)
    }
}

#[pymethods]
impl PyGribWriter {
    #[new]
    #[pyo3(signature = (
        path,
        append=false,
        atomic=true,
        template_path=None,
        template_bytes=None,
        definitions_path=None,
        collect_jump_info=false,
        compression="auto",
        compression_level=None,
        progress=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        append: bool,
        atomic: bool,
        template_path: Option<PathBuf>,
        template_bytes: Option<Vec<u8>>,
        definitions_path: Option<Vec<String>>,
        collect_jump_info: bool,
        compression: Option<&str>,
        compression_level: Option<i32>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let out_comp = OutputCompression::resolve(compression, compression_level, &path)
            .map_err(encode_err_to_py)?;
        if collect_jump_info && out_comp.is_compressed() {
            return Err(PyValueError::new_err(
                "collect_jump_info=True is not supported when output compression is active (compressed stream byte offsets are not GRIB message offsets)",
            ));
        }
        let progress_arg = parse_progress_arg(progress)?;
        let is_child_worker = detect_py_child_worker(py);
        let target_name = path_target_name(&path);
        let (progress_stderr, progress_cb) = match &progress_arg {
            PyProgressArg::None => (None, None),
            PyProgressArg::Mode(_) => (
                make_stderr_reporter(
                    &progress_arg,
                    out_comp.name(),
                    None,
                    target_name,
                    is_child_worker,
                ),
                None,
            ),
            PyProgressArg::Callback(cb) => (None, Some(cb.clone_ref(py))),
        };
        let overlay_reg = load_registry_with_opt_overlay(definitions_path)?.map(Arc::new);
        let tpl_file = if let Some(tp) = template_path {
            let reg_clone = overlay_reg.clone();
            let tf = detach_serial(py, move || {
                let reg = reg_clone.as_deref().unwrap_or_else(|| Registry::global());
                TemplateFile::open(&tp, reg)
            })
            .map_err(encode_err_to_py)?;
            Some(Arc::new(tf))
        } else {
            None
        };
        let path_str = path.display().to_string();
        let sw = GribStreamWriter::open_with_compression(
            &path,
            append,
            atomic,
            collect_jump_info,
            out_comp,
        )
        .map_err(encode_err_to_py)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(Some(sw))),
            path: path_str,
            append,
            atomic,
            compression: out_comp.name(),
            progress_stderr: Arc::new(Mutex::new(progress_stderr)),
            progress_cb,
            start_time: Instant::now(),
            template_file: tpl_file,
            template_bytes: template_bytes.map(Arc::new),
            registry: overlay_reg,
        })
    }

    #[getter]
    fn compression(&self) -> &str {
        self.compression
    }

    #[getter]
    fn path(&self) -> &str {
        &self.path
    }

    #[getter]
    fn append(&self) -> bool {
        self.append
    }

    #[getter]
    fn atomic(&self) -> bool {
        self.atomic && !self.append
    }

    #[getter]
    fn closed(&self) -> PyResult<bool> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyIOError::new_err("GribWriter mutex poisoned"))?;
        Ok(guard.as_ref().map_or(true, |sw| sw.is_closed()))
    }

    #[getter]
    fn bytes_written(&self) -> PyResult<u64> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyIOError::new_err("GribWriter mutex poisoned"))?;
        Ok(guard.as_ref().map_or(0, |sw| sw.bytes_written()))
    }

    #[getter]
    fn raw_bytes_written(&self) -> PyResult<u64> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyIOError::new_err("GribWriter mutex poisoned"))?;
        Ok(guard.as_ref().map_or(0, |sw| sw.raw_bytes_written()))
    }

    #[getter]
    fn compressed_bytes_written(&self) -> PyResult<u64> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyIOError::new_err("GribWriter mutex poisoned"))?;
        Ok(guard.as_ref().map_or(0, |sw| sw.compressed_bytes_written()))
    }

    #[getter]
    fn message_count(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyIOError::new_err("GribWriter mutex poisoned"))?;
        Ok(guard.as_ref().map_or(0, |sw| sw.message_count()))
    }

    #[getter]
    fn jump_infos(&self, py: Python<'_>) -> PyResult<Vec<Py<PyJumpInfo>>> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyIOError::new_err("GribWriter mutex poisoned"))?;
        let Some(ref sw) = *guard else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(sw.jump_infos().len());
        for ji in sw.jump_infos() {
            out.push(Py::new(py, PyJumpInfo { inner: ji.clone() })?);
        }
        Ok(out)
    }

    #[getter]
    fn has_template_file(&self) -> bool {
        self.template_file.is_some()
    }

    #[getter]
    fn template_len(&self) -> Option<usize> {
        self.template_file.as_ref().map(|tf| tf.len())
    }

    #[pyo3(signature = (short_name=None, cf_var_name=None, param_id=None))]
    fn match_template_entries(
        &self,
        short_name: Option<&str>,
        cf_var_name: Option<&str>,
        param_id: Option<i64>,
    ) -> PyResult<Vec<usize>> {
        let Some(ref tf) = self.template_file else {
            return Err(PyValueError::new_err(
                "GribWriter was not initialized with a template file path",
            ));
        };
        Ok(tf.match_entries(short_name, cf_var_name, param_id))
    }

    #[pyo3(signature = (
        values,
        meta=None,
        packing=None,
        bits_per_value=None,
        decimal_scale_factor=None,
        precision=1,
        template=None,
        definitions_path=None,
        edition=None,
        sub_index=None,
        key_overrides=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn write_one<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyAny>,
        meta: Option<Bound<'py, PyDict>>,
        packing: Option<&str>,
        bits_per_value: Option<u8>,
        decimal_scale_factor: Option<i16>,
        precision: u8,
        template: Option<&Bound<'py, PyAny>>,
        definitions_path: Option<Vec<String>>,
        edition: Option<u8>,
        sub_index: Option<usize>,
        key_overrides: Option<Bound<'py, PyDict>>,
    ) -> PyResult<usize> {
        if let Some(ed) = edition {
            if !matches!(ed, 1 | 2) {
                return Err(PyValueError::new_err(format!(
                    "unsupported GRIB edition {ed}, expected 1 or 2"
                )));
            }
        }
        let default_ed = edition.unwrap_or(2);
        let mut owners: Vec<Py<PyAny>> = Vec::with_capacity(2);
        let send_vals = extract_input_values(values, &mut owners)?;
        let call_overlay = load_registry_with_opt_overlay(definitions_path)?;
        let reg = self.effective_registry(&call_overlay);

        enum OneJob {
            Grib2Spec {
                spec: Box<Grib2EncodeSpec>,
                packing: PackingSpec,
                options: EncodeOptions,
            },
            Grib2TplBytes {
                tpl: SendBytes,
                overrides: TemplateOverrides,
                packing: TemplatePacking,
                sub_index: usize,
                options: EncodeOptions,
            },
            Grib2TplOwned {
                tpl: Arc<Vec<u8>>,
                overrides: TemplateOverrides,
                packing: TemplatePacking,
                sub_index: usize,
                options: EncodeOptions,
            },
            Grib2TplFile {
                tf: Arc<TemplateFile>,
                entry_idx: usize,
                overrides: TemplateOverrides,
                packing: TemplatePacking,
                options: EncodeOptions,
            },
            Grib1Spec {
                spec: Grib1EncodeSpec,
                packing: Grib1Packing,
                bpv: u8,
                dec: i16,
            },
            Grib1TplBytes {
                tpl: SendBytes,
                overrides: Grib1TemplateOverrides,
                packing: Grib1TemplatePacking,
            },
            Grib1TplOwned {
                tpl: Arc<Vec<u8>>,
                overrides: Grib1TemplateOverrides,
                packing: Grib1TemplatePacking,
            },
            Grib1TplFile {
                tf: Arc<TemplateFile>,
                entry_idx: usize,
                overrides: Grib1TemplateOverrides,
                packing: Grib1TemplatePacking,
            },
        }

        let job = if let Some(tmpl_obj) = template {
            let send_tmpl = extract_bytes_like(py, tmpl_obj, &mut owners)?;
            let eff_meta = merge_pydicts(py, meta.as_ref(), key_overrides.as_ref())?;
            if default_ed == 1 {
                let tpl_packing = build_tpl_grib1_packing(
                    packing,
                    bits_per_value,
                    decimal_scale_factor,
                    precision,
                    eff_meta.as_ref(),
                )?;
                let overrides =
                    parse_grib1_template_overrides(meta.as_ref(), key_overrides.as_ref(), reg)?;
                OneJob::Grib1TplBytes {
                    tpl: send_tmpl,
                    overrides,
                    packing: tpl_packing,
                }
            } else {
                let si = sub_index.unwrap_or(0);
                let (encode_opts, _) = parse_quantize_and_pool_options(eff_meta.as_ref())?;
                let tpl_packing = build_tpl_grib2_packing(
                    packing,
                    bits_per_value,
                    decimal_scale_factor,
                    precision,
                    eff_meta.as_ref(),
                )?;
                let overrides = parse_template_overrides(
                    meta.as_ref(),
                    key_overrides.as_ref(),
                    // SAFETY: `send_tmpl` is backed by a pinned read-only Python bytes buffer alive for this call.
                    unsafe { send_tmpl.as_slice() },
                    si,
                    reg,
                )?;
                OneJob::Grib2TplBytes {
                    tpl: send_tmpl,
                    overrides,
                    packing: tpl_packing,
                    sub_index: si,
                    options: encode_opts,
                }
            }
        } else if let Some(ref tf) = self.template_file {
            let entry_idx = Self::select_template_file_entry(
                tf,
                meta.as_ref(),
                key_overrides.as_ref(),
                sub_index,
            )?;
            let (tpl_slice, tpl_sub_idx, tpl_ed) = tf
                .submessage_slice(entry_idx)
                .ok_or_else(|| PyIndexError::new_err("template entry index out of range"))?;
            if let Some(req_ed) = edition {
                if req_ed != tpl_ed {
                    return Err(PyValueError::new_err(format!(
                        "template submessage edition {tpl_ed} does not match requested edition={req_ed}"
                    )));
                }
            }
            let eff_meta = merge_pydicts(py, meta.as_ref(), key_overrides.as_ref())?;
            if tpl_ed == 1 {
                let tpl_packing = build_tpl_grib1_packing(
                    packing,
                    bits_per_value,
                    decimal_scale_factor,
                    precision,
                    eff_meta.as_ref(),
                )?;
                let overrides =
                    parse_grib1_template_overrides(meta.as_ref(), key_overrides.as_ref(), reg)?;
                OneJob::Grib1TplFile {
                    tf: Arc::clone(tf),
                    entry_idx,
                    overrides,
                    packing: tpl_packing,
                }
            } else {
                let (encode_opts, _) = parse_quantize_and_pool_options(eff_meta.as_ref())?;
                let tpl_packing = build_tpl_grib2_packing(
                    packing,
                    bits_per_value,
                    decimal_scale_factor,
                    precision,
                    eff_meta.as_ref(),
                )?;
                let overrides = parse_template_overrides(
                    meta.as_ref(),
                    key_overrides.as_ref(),
                    tpl_slice,
                    tpl_sub_idx,
                    reg,
                )?;
                OneJob::Grib2TplFile {
                    tf: Arc::clone(tf),
                    entry_idx,
                    overrides,
                    packing: tpl_packing,
                    options: encode_opts,
                }
            }
        } else if let Some(ref tb) = self.template_bytes {
            let eff_meta = merge_pydicts(py, meta.as_ref(), key_overrides.as_ref())?;
            if default_ed == 1 {
                let tpl_packing = build_tpl_grib1_packing(
                    packing,
                    bits_per_value,
                    decimal_scale_factor,
                    precision,
                    eff_meta.as_ref(),
                )?;
                let overrides =
                    parse_grib1_template_overrides(meta.as_ref(), key_overrides.as_ref(), reg)?;
                OneJob::Grib1TplOwned {
                    tpl: Arc::clone(tb),
                    overrides,
                    packing: tpl_packing,
                }
            } else {
                let si = sub_index.unwrap_or(0);
                let (encode_opts, _) = parse_quantize_and_pool_options(eff_meta.as_ref())?;
                let tpl_packing = build_tpl_grib2_packing(
                    packing,
                    bits_per_value,
                    decimal_scale_factor,
                    precision,
                    eff_meta.as_ref(),
                )?;
                let overrides = parse_template_overrides(
                    meta.as_ref(),
                    key_overrides.as_ref(),
                    tb.as_slice(),
                    si,
                    reg,
                )?;
                OneJob::Grib2TplOwned {
                    tpl: Arc::clone(tb),
                    overrides,
                    packing: tpl_packing,
                    sub_index: si,
                    options: encode_opts,
                }
            }
        } else {
            let eff_meta = merge_pydicts(py, meta.as_ref(), key_overrides.as_ref())?;
            if default_ed == 1 {
                let spec = parse_grib1_encode_spec(eff_meta.as_ref(), send_vals.len(), reg)?;
                let g1_packing = match packing {
                    Some(pack_name) => parse_grib1_packing(
                        pack_name,
                        precision,
                        bits_per_value,
                        eff_meta.as_ref(),
                    )?,
                    None => match &spec.grid {
                        GridSpec::SphericalHarmonics { .. } => Grib1Packing::SpectralSimple,
                        _ => Grib1Packing::Simple,
                    },
                };
                OneJob::Grib1Spec {
                    spec,
                    packing: g1_packing,
                    bpv: bits_per_value.unwrap_or(16),
                    dec: decimal_scale_factor.unwrap_or(0),
                }
            } else {
                let (encode_opts, _) = parse_quantize_and_pool_options(eff_meta.as_ref())?;
                let pack_name = packing.unwrap_or("simple");
                let pack_spec = parse_packing_spec(
                    pack_name,
                    bits_per_value.unwrap_or(16),
                    decimal_scale_factor.unwrap_or(0),
                    precision,
                    eff_meta.as_ref(),
                )?;
                let spec =
                    parse_grib2_spec_with_wave_extensions(eff_meta.as_ref(), send_vals.len(), reg)?;
                OneJob::Grib2Spec {
                    spec: Box::new(spec),
                    packing: pack_spec,
                    options: encode_opts,
                }
            }
        };

        let inner_arc = Arc::clone(&self.inner);
        let prog_arc = Arc::clone(&self.progress_stderr);
        let written = detach_scoped(py, move || -> Result<usize, EncodeError> {
            let mut guard = inner_arc.lock().map_err(|_| EncodeError::EncodingFailed {
                msg: "GribWriter mutex poisoned".to_string(),
            })?;
            let sw = guard
                .as_mut()
                .ok_or_else(|| EncodeError::InvalidParameter {
                    msg: "I/O operation on closed GribWriter".to_string(),
                })?;
            if sw.is_closed() {
                return Err(EncodeError::InvalidParameter {
                    msg: "I/O operation on closed GribWriter".to_string(),
                });
            }
            let collect_ji = sw.collects_jump_info();
            // SAFETY: `send_vals` is backed by a pinned read-only Python array alive across the detached closure.
            let vals = unsafe { send_vals.as_input_values() };
            let (bytes, ji_opt) = match job {
                OneJob::Grib2Spec {
                    spec,
                    packing,
                    options,
                } => encode_grib2_message_with_options(vals, &spec, packing, options, collect_ji)?,
                OneJob::Grib2TplBytes {
                    tpl,
                    overrides,
                    packing,
                    sub_index,
                    options,
                } => encode_from_template_with_full_options(
                    // SAFETY: `tpl` is backed by a pinned read-only Python bytes buffer alive across the detached closure.
                    unsafe { tpl.as_slice() },
                    vals,
                    &overrides,
                    packing,
                    sub_index,
                    options,
                    collect_ji,
                )?,
                OneJob::Grib2TplOwned {
                    tpl,
                    overrides,
                    packing,
                    sub_index,
                    options,
                } => encode_from_template_with_full_options(
                    tpl.as_slice(),
                    vals,
                    &overrides,
                    packing,
                    sub_index,
                    options,
                    collect_ji,
                )?,
                OneJob::Grib2TplFile {
                    tf,
                    entry_idx,
                    overrides,
                    packing,
                    options,
                } => {
                    let (tpl_slice, sub_idx, _) =
                        tf.submessage_slice(entry_idx).ok_or_else(|| {
                            EncodeError::InvalidParameter {
                                msg: format!("template submessage index {entry_idx} out of range"),
                            }
                        })?;
                    encode_from_template_with_full_options(
                        tpl_slice, vals, &overrides, packing, sub_idx, options, collect_ji,
                    )?
                }
                OneJob::Grib1Spec {
                    spec,
                    packing,
                    bpv,
                    dec,
                } => (
                    encode_grib1_message_with_packing(vals, &spec, packing, bpv, dec)?,
                    None,
                ),
                OneJob::Grib1TplBytes {
                    tpl,
                    overrides,
                    packing,
                } => (
                    encode_grib1_from_template(
                        // SAFETY: `tpl` is backed by a pinned read-only Python bytes buffer alive across the detached closure.
                        unsafe { tpl.as_slice() },
                        vals,
                        &overrides,
                        packing,
                    )?,
                    None,
                ),
                OneJob::Grib1TplOwned {
                    tpl,
                    overrides,
                    packing,
                } => (
                    encode_grib1_from_template(tpl.as_slice(), vals, &overrides, packing)?,
                    None,
                ),
                OneJob::Grib1TplFile {
                    tf,
                    entry_idx,
                    overrides,
                    packing,
                } => {
                    let (tpl_slice, _, _) = tf.submessage_slice(entry_idx).ok_or_else(|| {
                        EncodeError::InvalidParameter {
                            msg: format!("template submessage index {entry_idx} out of range"),
                        }
                    })?;
                    (
                        encode_grib1_from_template(tpl_slice, vals, &overrides, packing)?,
                        None,
                    )
                }
            };
            let w = sw.write_encoded_message(&bytes, ji_opt)?;
            if let Ok(mut pg) = prog_arc.lock() {
                if let Some(ref mut rep) = *pg {
                    rep.update(
                        sw.message_count(),
                        sw.raw_bytes_written(),
                        sw.compressed_bytes_written(),
                    );
                }
            }
            Ok(w)
        })
        .map_err(encode_err_to_py)?;

        drop(owners);
        self.emit_cb_outside_detach(py, None, false)?;
        Ok(written)
    }

    /// Encode a batch of `(values, meta, packing, bpv, dec, precision, template, sub_index, key_overrides)`
    /// tuples in parallel via Rayon inside `py.detach` and stream directly to the buffered writer.
    #[pyo3(signature = (
        items,
        definitions_path=None,
        edition=None,
        key_overrides=None,
        bundle_submessages=false,
        template_path=None,
    ))]
    fn write_batch<'py>(
        &self,
        py: Python<'py>,
        items: &Bound<'py, PyAny>,
        definitions_path: Option<Vec<String>>,
        edition: Option<u8>,
        key_overrides: Option<Bound<'py, PyDict>>,
        bundle_submessages: bool,
        template_path: Option<PathBuf>,
    ) -> PyResult<usize> {
        if let Some(ed) = edition {
            if !matches!(ed, 1 | 2) {
                return Err(PyValueError::new_err(format!(
                    "unsupported GRIB edition {ed}, expected 1 or 2"
                )));
            }
            if ed == 1 && bundle_submessages {
                return Err(PyValueError::new_err(
                    "bundle_submessages=True is only supported for GRIB edition 2",
                ));
            }
        }
        let default_ed = edition.unwrap_or(2);

        let call_overlay = load_registry_with_opt_overlay(definitions_path)?;
        let reg = self.effective_registry(&call_overlay);
        let call_tpl_file = if let Some(tp) = template_path {
            Some(Arc::new(
                TemplateFile::open(&tp, reg).map_err(encode_err_to_py)?,
            ))
        } else {
            None
        };
        let eff_tpl_file = call_tpl_file
            .as_ref()
            .or(self.template_file.as_ref())
            .cloned();
        let mut owners: Vec<Py<PyAny>> = Vec::new();
        let mut val_store: Vec<SendValues> = Vec::new();
        let mut tpl_store: Vec<SendBytes> = Vec::new();
        let self_tpl_idx = self.template_bytes.as_ref().map(|tb| {
            let idx = tpl_store.len();
            tpl_store.push(SendBytes::Owned(tb.as_ref().clone()));
            idx
        });
        let mut jobs: Vec<PreparedBatchJob> = Vec::new();

        for item_res in items.try_iter()? {
            let item = item_res?;
            let tup = item
                .cast::<PyTuple>()
                .map_err(|_| PyValueError::new_err("each batch item must be a 9-tuple"))?;
            if tup.len() != 9 {
                return Err(PyValueError::new_err(format!(
                    "each batch item must have 9 elements, got {}",
                    tup.len()
                )));
            }
            let values = extract_input_values(&tup.get_item(0)?, &mut owners)?;
            let val_len = values.len();
            let val_idx = val_store.len();
            val_store.push(values);
            let meta_obj = tup.get_item(1)?;
            let meta_dict: Option<Bound<'_, PyDict>> = if meta_obj.is_none() {
                None
            } else {
                Some(meta_obj.extract()?)
            };
            let packing_opt: Option<String> = tup.get_item(2)?.extract()?;
            let bpv_opt: Option<u8> = tup.get_item(3)?.extract()?;
            let dec_opt: Option<i16> = tup.get_item(4)?.extract()?;
            let precision: u8 = tup.get_item(5)?.extract()?;
            let tmpl_obj = tup.get_item(6)?;
            let row_tmpl: Option<SendBytes> = if tmpl_obj.is_none() {
                None
            } else {
                Some(extract_bytes_like(py, &tmpl_obj, &mut owners)?)
            };
            let sub_idx_opt: Option<usize> = tup.get_item(7)?.extract()?;
            let ko_obj = tup.get_item(8)?;
            let row_ko: Option<Bound<'_, PyDict>> = if ko_obj.is_none() {
                None
            } else {
                Some(ko_obj.extract()?)
            };
            let merged_ko = merge_pydicts(py, key_overrides.as_ref(), row_ko.as_ref())?;
            let eff_meta = merge_pydicts(py, meta_dict.as_ref(), merged_ko.as_ref())?;
            let (encode_opts, pool_cfg) = parse_quantize_and_pool_options(eff_meta.as_ref())?;

            let kind = if let Some(tpl) = row_tmpl {
                let tpl_idx = tpl_store.len();
                // SAFETY: `tpl` is backed by a pinned read-only Python bytes buffer alive on the caller frame.
                let tpl_slice = unsafe { tpl.as_slice() };
                let kind = prepare_template_bytes_batch_kind(
                    tpl_idx,
                    tpl_slice,
                    default_ed,
                    sub_idx_opt,
                    packing_opt.as_deref(),
                    bpv_opt,
                    dec_opt,
                    precision,
                    meta_dict.as_ref(),
                    merged_ko.as_ref(),
                    eff_meta.as_ref(),
                    encode_opts,
                    reg,
                )?;
                tpl_store.push(tpl);
                kind
            } else if let Some(ref tf) = eff_tpl_file {
                let entry_idx = Self::select_template_file_entry(
                    tf,
                    meta_dict.as_ref(),
                    merged_ko.as_ref(),
                    sub_idx_opt,
                )?;
                prepare_template_file_batch_kind(
                    tf,
                    entry_idx,
                    edition,
                    bundle_submessages,
                    packing_opt.as_deref(),
                    bpv_opt,
                    dec_opt,
                    precision,
                    meta_dict.as_ref(),
                    merged_ko.as_ref(),
                    eff_meta.as_ref(),
                    encode_opts,
                    reg,
                )?
            } else if let Some(tpl_idx) = self_tpl_idx {
                // SAFETY: `tpl_store[tpl_idx]` is backed by a pinned read-only Python bytes buffer alive on the caller frame.
                let tpl_slice = unsafe { tpl_store[tpl_idx].as_slice() };
                prepare_template_bytes_batch_kind(
                    tpl_idx,
                    tpl_slice,
                    default_ed,
                    sub_idx_opt,
                    packing_opt.as_deref(),
                    bpv_opt,
                    dec_opt,
                    precision,
                    meta_dict.as_ref(),
                    merged_ko.as_ref(),
                    eff_meta.as_ref(),
                    encode_opts,
                    reg,
                )?
            } else if default_ed == 1 {
                let spec = parse_grib1_encode_spec(eff_meta.as_ref(), val_len, reg)?;
                let g1_packing = match packing_opt.as_deref() {
                    Some(pack_name) => {
                        parse_grib1_packing(pack_name, precision, bpv_opt, eff_meta.as_ref())?
                    }
                    None => match &spec.grid {
                        GridSpec::SphericalHarmonics { .. } => Grib1Packing::SpectralSimple,
                        _ => Grib1Packing::Simple,
                    },
                };
                PreparedBatchKind::Grib1Spec {
                    spec,
                    packing: g1_packing,
                    bits_per_value: bpv_opt.unwrap_or(16),
                    decimal_scale_factor: dec_opt.unwrap_or(0),
                }
            } else {
                let pack_name = packing_opt.as_deref().unwrap_or("simple");
                let pack_spec = parse_packing_spec(
                    pack_name,
                    bpv_opt.unwrap_or(16),
                    dec_opt.unwrap_or(0),
                    precision,
                    eff_meta.as_ref(),
                )?;
                let spec = parse_grib2_spec_with_wave_extensions(eff_meta.as_ref(), val_len, reg)?;
                PreparedBatchKind::Grib2Spec {
                    spec: Box::new(spec),
                    packing: pack_spec,
                    options: encode_opts,
                }
            };
            jobs.push(PreparedBatchJob {
                val_idx,
                offset: 0,
                len: val_len,
                kind,
                pool: pool_cfg,
            });
        }

        let tpl_file_opt = eff_tpl_file;
        let batches =
            build_detached_batches(&jobs, &val_store, &tpl_store, tpl_file_opt.as_deref())?;
        let written = run_detached_batches(self, py, bundle_submessages, batches)?;

        drop(owners);
        Ok(written)
    }

    /// Encode and stream `N` fields from a single contiguous `(N, n_pts)` NumPy array
    /// (`PyReadonlyArray` zero-copy borrowing) in parallel via Rayon inside `py.detach`.
    #[pyo3(signature = (
        values_2d,
        metas,
        packing=None,
        bits_per_value=None,
        decimal_scale_factor=None,
        precision=1,
        definitions_path=None,
        edition=None,
        template_bytes=None,
        template_path=None,
        sub_indices=None,
        tpl_entry_indices=None,
        match_spec=None,
        key_overrides=None,
        bundle_submessages=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn write_batch_contiguous<'py>(
        &self,
        py: Python<'py>,
        values_2d: &Bound<'py, PyAny>,
        metas: Vec<Option<Bound<'py, PyDict>>>,
        packing: Option<&str>,
        bits_per_value: Option<u8>,
        decimal_scale_factor: Option<i16>,
        precision: u8,
        definitions_path: Option<Vec<String>>,
        edition: Option<u8>,
        template_bytes: Option<&Bound<'py, PyAny>>,
        template_path: Option<PathBuf>,
        sub_indices: Option<Vec<usize>>,
        tpl_entry_indices: Option<Vec<usize>>,
        match_spec: Option<(
            String,
            Option<String>,
            Option<String>,
            Option<i64>,
            Option<String>,
            Option<i64>,
            bool,
        )>,
        key_overrides: Option<Bound<'py, PyDict>>,
        bundle_submessages: bool,
    ) -> PyResult<usize> {
        let n_fields = metas.len();
        if n_fields == 0 {
            return Ok(0);
        }
        if let Some(ed) = edition {
            if !matches!(ed, 1 | 2) {
                return Err(PyValueError::new_err(format!(
                    "unsupported GRIB edition {ed}, expected 1 or 2"
                )));
            }
            if ed == 1 && bundle_submessages {
                return Err(PyValueError::new_err(
                    "bundle_submessages=True is only supported for GRIB edition 2",
                ));
            }
        }
        if let Some(ref sis) = sub_indices {
            if sis.len() != n_fields {
                return Err(PyValueError::new_err(format!(
                    "sub_indices len ({}) != metas len ({n_fields})",
                    sis.len()
                )));
            }
        }
        if let Some(ref eis) = tpl_entry_indices {
            if eis.len() != n_fields {
                return Err(PyValueError::new_err(format!(
                    "tpl_entry_indices len ({}) != metas len ({n_fields})",
                    eis.len()
                )));
            }
        }

        let mut owners: Vec<Py<PyAny>> = Vec::with_capacity(2);
        let send_vals = extract_input_values(values_2d, &mut owners)?;
        let total_vals = send_vals.len();
        if total_vals % n_fields != 0 {
            return Err(PyValueError::new_err(format!(
                "values_2d length {total_vals} is not divisible by {n_fields} fields"
            )));
        }
        let n_pts = total_vals / n_fields;

        let call_overlay = load_registry_with_opt_overlay(definitions_path)?;
        let reg = self.effective_registry(&call_overlay);

        let call_tpl_file = if let Some(ref tp) = template_path {
            let reg_ref = reg;
            Some(Arc::new(
                TemplateFile::open(tp, reg_ref).map_err(encode_err_to_py)?,
            ))
        } else {
            None
        };
        let eff_tpl_file = call_tpl_file
            .as_ref()
            .or(self.template_file.as_ref())
            .cloned();
        let resolved_tpl_indices: Option<Vec<usize>> = if tpl_entry_indices.is_some() {
            tpl_entry_indices
        } else if let Some((var_name, match_sn, match_cf, match_pid, fb_sn, fb_pid, strict)) =
            match_spec
        {
            let tf = eff_tpl_file
                .as_ref()
                .ok_or_else(|| PyValueError::new_err("match_spec requires a template file path"))?;
            let mut matched = tf.match_entries(match_sn.as_deref(), match_cf.as_deref(), match_pid);
            if matched.is_empty() && (fb_sn.is_some() || fb_pid.is_some()) {
                matched = tf.match_entries(fb_sn.as_deref(), None, fb_pid);
            }
            if matched.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "no template messages matched variable '{var_name}' (shortName={match_sn:?}, paramId={match_pid:?})"
                )));
            }
            if strict && matched.len() != n_fields {
                return Err(PyValueError::new_err(format!(
                    "strict=True: variable '{var_name}' has {n_fields} field(s), but template has {} matching message(s)",
                    matched.len()
                )));
            }
            if !strict && n_fields > matched.len() {
                return Err(PyValueError::new_err(format!(
                    "variable '{var_name}' has {n_fields} field(s), exceeding the {} matching message(s) in template",
                    matched.len()
                )));
            }
            Some(matched[..n_fields].to_vec())
        } else {
            None
        };
        let val_store = [send_vals];
        let mut tpl_store: Vec<SendBytes> = Vec::with_capacity(1);
        let tpl_idx_opt = if let Some(tb_obj) = template_bytes {
            tpl_store.push(extract_bytes_like(py, tb_obj, &mut owners)?);
            Some(0usize)
        } else {
            self.template_bytes.as_ref().map(|tb| {
                tpl_store.push(SendBytes::Owned(tb.as_ref().clone()));
                0usize
            })
        };

        let mut jobs: Vec<PreparedBatchJob> = Vec::with_capacity(n_fields);
        for field_i in 0..n_fields {
            let meta_ref = metas[field_i].as_ref();
            let eff_meta = merge_pydicts(py, meta_ref, key_overrides.as_ref())?;
            let (encode_opts, pool_cfg) = parse_quantize_and_pool_options(eff_meta.as_ref())?;
            let offset = field_i * n_pts;

            let kind = if let Some(tpl_idx) =
                tpl_idx_opt.filter(|_| eff_tpl_file.is_none() || template_bytes.is_some())
            {
                let si = sub_indices.as_ref().map_or(0, |v| v[field_i]);
                let ed = edition.unwrap_or(2);
                // SAFETY: `tpl_store[tpl_idx]` is backed by a pinned read-only Python bytes buffer alive on the caller frame.
                let tpl_slice = unsafe { tpl_store[tpl_idx].as_slice() };
                prepare_template_bytes_batch_kind(
                    tpl_idx,
                    tpl_slice,
                    ed,
                    Some(si),
                    packing,
                    bits_per_value,
                    decimal_scale_factor,
                    precision,
                    meta_ref,
                    key_overrides.as_ref(),
                    eff_meta.as_ref(),
                    encode_opts,
                    reg,
                )?
            } else if let Some(ref tf) = eff_tpl_file {
                let entry_idx = if let Some(ref eis) = resolved_tpl_indices {
                    eis[field_i]
                } else {
                    let si = sub_indices.as_ref().map(|v| v[field_i]);
                    Self::select_template_file_entry(tf, meta_ref, key_overrides.as_ref(), si)?
                };
                prepare_template_file_batch_kind(
                    tf,
                    entry_idx,
                    edition,
                    bundle_submessages,
                    packing,
                    bits_per_value,
                    decimal_scale_factor,
                    precision,
                    meta_ref,
                    key_overrides.as_ref(),
                    eff_meta.as_ref(),
                    encode_opts,
                    reg,
                )?
            } else {
                let ed = edition.unwrap_or(2);
                if ed == 1 {
                    let spec = parse_grib1_encode_spec(eff_meta.as_ref(), n_pts, reg)?;
                    let g1_packing = match packing {
                        Some(pack_name) => parse_grib1_packing(
                            pack_name,
                            precision,
                            bits_per_value,
                            eff_meta.as_ref(),
                        )?,
                        None => match &spec.grid {
                            GridSpec::SphericalHarmonics { .. } => Grib1Packing::SpectralSimple,
                            _ => Grib1Packing::Simple,
                        },
                    };
                    PreparedBatchKind::Grib1Spec {
                        spec,
                        packing: g1_packing,
                        bits_per_value: bits_per_value.unwrap_or(16),
                        decimal_scale_factor: decimal_scale_factor.unwrap_or(0),
                    }
                } else {
                    let pack_name = packing.unwrap_or("simple");
                    let pack_spec = parse_packing_spec(
                        pack_name,
                        bits_per_value.unwrap_or(16),
                        decimal_scale_factor.unwrap_or(0),
                        precision,
                        eff_meta.as_ref(),
                    )?;
                    let spec =
                        parse_grib2_spec_with_wave_extensions(eff_meta.as_ref(), n_pts, reg)?;
                    PreparedBatchKind::Grib2Spec {
                        spec: Box::new(spec),
                        packing: pack_spec,
                        options: encode_opts,
                    }
                }
            };
            jobs.push(PreparedBatchJob {
                val_idx: 0,
                offset,
                len: n_pts,
                kind,
                pool: pool_cfg,
            });
        }

        let batches =
            build_detached_batches(&jobs, &val_store, &tpl_store, eff_tpl_file.as_deref())?;
        let written = run_detached_batches(self, py, bundle_submessages, batches)?;

        drop(owners);
        Ok(written)
    }

    fn write_message<'py>(
        &self,
        py: Python<'py>,
        raw_bytes: &Bound<'py, PyAny>,
    ) -> PyResult<usize> {
        let mut owners: Vec<Py<PyAny>> = Vec::with_capacity(1);
        let send_bytes = extract_bytes_like(py, raw_bytes, &mut owners)?;
        let prog_arc = Arc::clone(&self.progress_stderr);
        let written = self.with_open_writer(py, |sw| {
            // SAFETY: `send_bytes` is backed by a pinned read-only Python bytes buffer alive across the detached closure.
            let w = sw.write_raw_bytes(unsafe { send_bytes.as_slice() })?;
            if let Ok(mut pg) = prog_arc.lock() {
                if let Some(ref mut rep) = *pg {
                    rep.update(
                        sw.message_count(),
                        sw.raw_bytes_written(),
                        sw.compressed_bytes_written(),
                    );
                }
            }
            Ok(w)
        })?;
        drop(owners);
        self.emit_cb_outside_detach(py, None, false)?;
        Ok(written)
    }

    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        self.with_open_writer(py, |sw| sw.flush())
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let arc = Arc::clone(&self.inner);
        let prog_arc = Arc::clone(&self.progress_stderr);
        let did_close = detach_serial(py, move || -> Result<bool, EncodeError> {
            let mut guard = arc.lock().map_err(|_| EncodeError::EncodingFailed {
                msg: "GribWriter mutex poisoned".to_string(),
            })?;
            if let Some(ref mut sw) = *guard {
                if sw.is_closed() {
                    return Ok(false);
                }
                sw.close()?;
                if let Ok(mut pg) = prog_arc.lock() {
                    if let Some(ref mut rep) = *pg {
                        rep.finish(
                            sw.message_count(),
                            sw.raw_bytes_written(),
                            sw.compressed_bytes_written(),
                        );
                    }
                }
                return Ok(true);
            }
            Ok(false)
        })
        .map_err(encode_err_to_py)?;
        if did_close {
            let (msgs, _, _) = self.snapshot()?;
            self.emit_cb_outside_detach(py, Some(msgs), true)?;
        }
        Ok(())
    }

    fn abort(&self, py: Python<'_>) -> PyResult<()> {
        let arc = Arc::clone(&self.inner);
        let prog_arc = Arc::clone(&self.progress_stderr);
        detach_serial(py, move || {
            if let Ok(mut guard) = arc.lock() {
                if let Some(ref mut sw) = *guard {
                    sw.abort();
                }
            }
            if let Ok(mut pg) = prog_arc.lock() {
                let _ = pg.take();
            }
        });
        Ok(())
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGribWriter>()?;
    m.add_function(wrap_pyfunction!(write_grib_from_template_file, m)?)?;
    Ok(())
}
