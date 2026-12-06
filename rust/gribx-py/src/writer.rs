//! PyO3 bindings for streaming [`GribStreamWriter`] and zero-copy mmap
//! multi-message template file cloning (`write_grib_from_template_file`).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyIOError, PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyBytesMethods, PyDict, PyList, PyTuple};

use gribx_core::encode::template::encode_from_template_with_options_and_jump_info;
use gribx_core::encode::template::{TemplateOverrides, TemplatePacking};
use gribx_core::encode::{
    encode_grib1_from_template, encode_grib1_message_with_packing,
    encode_grib2_message_with_jump_info, Grib1EncodeSpec, Grib1Packing, Grib1StreamJob,
    Grib1TemplateOverrides, Grib1TemplatePacking, GribStreamWriter, OutputCompression,
    TemplateFile, DEFAULT_WRITE_WAVEFRONT_BYTES,
};
use gribx_core::progress::{ProgressReporter, WriteProgress};
use gribx_core::{
    EncodeError, EncodeJob, Grib2EncodeSpec, GridSpec, InputValues, JumpInfo, PackingSpec,
};
use gribx_registry::Registry;

use super::{
    call_py_progress_detached, detect_py_child_worker, encode_err_to_py, extract_bytes_slice,
    extract_input_values, ko_then_meta_item, load_registry_with_opt_overlay, make_stderr_reporter,
    merge_pydicts, parse_grib1_encode_spec, parse_grib1_packing, parse_grib1_template_overrides,
    parse_grib2_encode_spec, parse_packing_spec, parse_progress_arg, parse_template_overrides,
    path_target_name, write_progress_to_pydict, PyJumpInfo, PyProgressArg, SendBytes, SendValues,
};

#[inline]
unsafe fn slice_send_values<'a>(sv: &'a SendValues, offset: usize, len: usize) -> InputValues<'a> {
    match unsafe { sv.as_input_values() } {
        InputValues::F32(s) => InputValues::F32(&s[offset..offset + len]),
        InputValues::F64(s) => InputValues::F64(&s[offset..offset + len]),
    }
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
    let is_child_worker = detect_py_child_worker(py);
    let target_name = path_target_name(&path);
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
    let tpl_file = py
        .detach(move || {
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
        let merged_ko = merge_pydicts(py, row_ko.as_ref(), key_overrides.as_ref())?;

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
    let mut cb_py_err: Option<PyErr> = None;
    let res = py.detach(|| -> Result<(usize, Vec<JumpInfo>), EncodeError> {
        let mut sw = GribStreamWriter::open_with_compression(
            &path,
            append,
            !append,
            return_jump_info,
            out_comp,
        )?;
        let start_t = Instant::now();
        let mut stderr_rep = make_stderr_reporter(
            &progress_arg,
            out_comp.name(),
            Some(total_expected_msgs),
            target_name,
            is_child_worker,
        );
        let use_cb = stderr_rep.is_some() || matches!(progress_arg, PyProgressArg::Callback(_));
        let cb_ref = match &progress_arg {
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
                        elapsed_s: start_t.elapsed().as_secs_f64(),
                        done: false,
                    },
                    &mut cb_py_err,
                )
                .map_err(|msg| EncodeError::InvalidParameter { msg })?;
            }
            Ok(())
        };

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
                            let (tpl_slice, tpl_sub_idx, _) = tpl_file
                                .submessage_slice(*entry_idx)
                                .expect("validated entry_idx");
                            batch.push(EncodeJob::FromTemplateWithOptions {
                                template: tpl_slice,
                                values: unsafe {
                                    slice_send_values(&var_values[*var_idx], *offset, *len)
                                },
                                overrides,
                                packing: *packing,
                                sub_index: tpl_sub_idx,
                            });
                        }
                    }
                    sw.write_jobs_grib2_with_progress(
                        &batch,
                        DEFAULT_WRITE_WAVEFRONT_BYTES,
                        bundle_submessages,
                        use_cb.then_some(&mut on_wave),
                    )?;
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
                            let (tpl_slice, _, _) = tpl_file
                                .submessage_slice(*entry_idx)
                                .expect("validated entry_idx");
                            batch.push(Grib1StreamJob::FromTemplate {
                                template: tpl_slice,
                                values: unsafe {
                                    slice_send_values(&var_values[*var_idx], *offset, *len)
                                },
                                overrides,
                                packing: *packing,
                            });
                        }
                    }
                    sw.write_jobs_grib1_with_progress(&batch, 64, use_cb.then_some(&mut on_wave))?;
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
                    elapsed_s: start_t.elapsed().as_secs_f64(),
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

    drop(owners);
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

enum OwnedWriterBatchJob {
    Grib2Spec {
        values: SendValues,
        spec: Grib2EncodeSpec,
        packing: PackingSpec,
    },
    Grib2TemplateBytes {
        template: SendBytes,
        values: SendValues,
        overrides: TemplateOverrides,
        packing: TemplatePacking,
        sub_index: usize,
    },
    Grib2TemplateFile {
        entry_idx: usize,
        values: SendValues,
        overrides: TemplateOverrides,
        packing: TemplatePacking,
    },
    Grib1Spec {
        values: SendValues,
        spec: Grib1EncodeSpec,
        packing: Grib1Packing,
        bits_per_value: u8,
        decimal_scale_factor: i16,
    },
    Grib1TemplateBytes {
        template: SendBytes,
        values: SendValues,
        overrides: Grib1TemplateOverrides,
        packing: Grib1TemplatePacking,
    },
    Grib1TemplateFile {
        entry_idx: usize,
        values: SendValues,
        overrides: Grib1TemplateOverrides,
        packing: Grib1TemplatePacking,
    },
}

enum OwnedContigJob {
    Grib2Spec {
        offset: usize,
        len: usize,
        spec: Grib2EncodeSpec,
        packing: PackingSpec,
    },
    Grib2TemplateBytes {
        offset: usize,
        len: usize,
        overrides: TemplateOverrides,
        packing: TemplatePacking,
        sub_index: usize,
    },
    Grib2TemplateFile {
        offset: usize,
        len: usize,
        entry_idx: usize,
        overrides: TemplateOverrides,
        packing: TemplatePacking,
    },
    Grib1Spec {
        offset: usize,
        len: usize,
        spec: Grib1EncodeSpec,
        packing: Grib1Packing,
        bits_per_value: u8,
        decimal_scale_factor: i16,
    },
    Grib1TemplateBytes {
        offset: usize,
        len: usize,
        overrides: Grib1TemplateOverrides,
        packing: Grib1TemplatePacking,
    },
    Grib1TemplateFile {
        offset: usize,
        len: usize,
        entry_idx: usize,
        overrides: Grib1TemplateOverrides,
        packing: Grib1TemplatePacking,
    },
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
        py.detach(move || {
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
            let tf = py
                .detach(move || {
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
        edition=2,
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
        edition: u8,
        sub_index: Option<usize>,
        key_overrides: Option<Bound<'py, PyDict>>,
    ) -> PyResult<usize> {
        if !matches!(edition, 1 | 2) {
            return Err(PyValueError::new_err(format!(
                "unsupported GRIB edition {edition}, expected 1 or 2"
            )));
        }
        let mut owners: Vec<Py<PyAny>> = Vec::with_capacity(2);
        let send_vals = extract_input_values(values, &mut owners)?;
        let call_overlay = load_registry_with_opt_overlay(definitions_path)?;
        let reg = self.effective_registry(&call_overlay);

        enum OneJob {
            Grib2Spec {
                spec: Grib2EncodeSpec,
                packing: PackingSpec,
            },
            Grib2TplBytes {
                tpl: SendBytes,
                overrides: TemplateOverrides,
                packing: TemplatePacking,
                sub_index: usize,
            },
            Grib2TplOwned {
                tpl: Arc<Vec<u8>>,
                overrides: TemplateOverrides,
                packing: TemplatePacking,
                sub_index: usize,
            },
            Grib2TplFile {
                tf: Arc<TemplateFile>,
                entry_idx: usize,
                overrides: TemplateOverrides,
                packing: TemplatePacking,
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
            if edition == 1 {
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
                    unsafe { send_tmpl.as_slice() },
                    si,
                    reg,
                )?;
                OneJob::Grib2TplBytes {
                    tpl: send_tmpl,
                    overrides,
                    packing: tpl_packing,
                    sub_index: si,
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
            let eff_meta = merge_pydicts(py, meta.as_ref(), key_overrides.as_ref())?;
            if tpl_ed == 1 || edition == 1 {
                if tpl_ed != 1 {
                    return Err(PyValueError::new_err(format!(
                        "template submessage edition {tpl_ed} does not match edition=1"
                    )));
                }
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
                }
            }
        } else if let Some(ref tb) = self.template_bytes {
            let eff_meta = merge_pydicts(py, meta.as_ref(), key_overrides.as_ref())?;
            if edition == 1 {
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
                }
            }
        } else {
            let eff_meta = merge_pydicts(py, meta.as_ref(), key_overrides.as_ref())?;
            if edition == 1 {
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
                let pack_name = packing.unwrap_or("simple");
                let pack_spec = parse_packing_spec(
                    pack_name,
                    bits_per_value.unwrap_or(16),
                    decimal_scale_factor.unwrap_or(0),
                    precision,
                    eff_meta.as_ref(),
                )?;
                let spec = parse_grib2_encode_spec(eff_meta.as_ref(), send_vals.len(), reg)?;
                OneJob::Grib2Spec {
                    spec,
                    packing: pack_spec,
                }
            }
        };

        let inner_arc = Arc::clone(&self.inner);
        let prog_arc = Arc::clone(&self.progress_stderr);
        let written = py
            .detach(move || -> Result<usize, EncodeError> {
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
                let vals = unsafe { send_vals.as_input_values() };
                let (bytes, ji_opt) = match job {
                    OneJob::Grib2Spec { spec, packing } => {
                        encode_grib2_message_with_jump_info(vals, &spec, packing, collect_ji)?
                    }
                    OneJob::Grib2TplBytes {
                        tpl,
                        overrides,
                        packing,
                        sub_index,
                    } => encode_from_template_with_options_and_jump_info(
                        unsafe { tpl.as_slice() },
                        vals,
                        &overrides,
                        packing,
                        sub_index,
                        collect_ji,
                    )?,
                    OneJob::Grib2TplOwned {
                        tpl,
                        overrides,
                        packing,
                        sub_index,
                    } => encode_from_template_with_options_and_jump_info(
                        tpl.as_slice(),
                        vals,
                        &overrides,
                        packing,
                        sub_index,
                        collect_ji,
                    )?,
                    OneJob::Grib2TplFile {
                        tf,
                        entry_idx,
                        overrides,
                        packing,
                    } => {
                        let (tpl_slice, sub_idx, _) =
                            tf.submessage_slice(entry_idx).expect("validated entry_idx");
                        encode_from_template_with_options_and_jump_info(
                            tpl_slice, vals, &overrides, packing, sub_idx, collect_ji,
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
                        let (tpl_slice, _, _) =
                            tf.submessage_slice(entry_idx).expect("validated entry_idx");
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
        edition=2,
        key_overrides=None,
        bundle_submessages=false,
        template_path=None,
    ))]
    fn write_batch<'py>(
        &self,
        py: Python<'py>,
        items: &Bound<'py, PyAny>,
        definitions_path: Option<Vec<String>>,
        edition: u8,
        key_overrides: Option<Bound<'py, PyDict>>,
        bundle_submessages: bool,
        template_path: Option<PathBuf>,
    ) -> PyResult<usize> {
        if !matches!(edition, 1 | 2) {
            return Err(PyValueError::new_err(format!(
                "unsupported GRIB edition {edition}, expected 1 or 2"
            )));
        }
        if edition == 1 && bundle_submessages {
            return Err(PyValueError::new_err(
                "bundle_submessages=True is only supported for GRIB edition 2",
            ));
        }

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
        let mut jobs: Vec<OwnedWriterBatchJob> = Vec::new();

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
            let merged_ko = merge_pydicts(py, row_ko.as_ref(), key_overrides.as_ref())?;
            let eff_meta = merge_pydicts(py, meta_dict.as_ref(), merged_ko.as_ref())?;

            if let Some(tpl) = row_tmpl {
                if edition == 1 {
                    let packing = build_tpl_grib1_packing(
                        packing_opt.as_deref(),
                        bpv_opt,
                        dec_opt,
                        precision,
                        eff_meta.as_ref(),
                    )?;
                    let overrides = parse_grib1_template_overrides(
                        meta_dict.as_ref(),
                        merged_ko.as_ref(),
                        reg,
                    )?;
                    jobs.push(OwnedWriterBatchJob::Grib1TemplateBytes {
                        template: tpl,
                        values,
                        overrides,
                        packing,
                    });
                } else {
                    let si = sub_idx_opt.unwrap_or(0);
                    let packing = build_tpl_grib2_packing(
                        packing_opt.as_deref(),
                        bpv_opt,
                        dec_opt,
                        precision,
                        eff_meta.as_ref(),
                    )?;
                    let overrides = parse_template_overrides(
                        meta_dict.as_ref(),
                        merged_ko.as_ref(),
                        unsafe { tpl.as_slice() },
                        si,
                        reg,
                    )?;
                    jobs.push(OwnedWriterBatchJob::Grib2TemplateBytes {
                        template: tpl,
                        values,
                        overrides,
                        packing,
                        sub_index: si,
                    });
                }
            } else if let Some(ref tf) = eff_tpl_file {
                let entry_idx = Self::select_template_file_entry(
                    tf,
                    meta_dict.as_ref(),
                    merged_ko.as_ref(),
                    sub_idx_opt,
                )?;
                let (tpl_slice, tpl_sub_idx, tpl_ed) = tf
                    .submessage_slice(entry_idx)
                    .ok_or_else(|| PyIndexError::new_err("template entry index out of range"))?;
                if tpl_ed == 1 || edition == 1 {
                    if tpl_ed != 1 {
                        return Err(PyValueError::new_err(format!(
                            "template submessage edition {tpl_ed} does not match edition=1"
                        )));
                    }
                    let packing = build_tpl_grib1_packing(
                        packing_opt.as_deref(),
                        bpv_opt,
                        dec_opt,
                        precision,
                        eff_meta.as_ref(),
                    )?;
                    let overrides = parse_grib1_template_overrides(
                        meta_dict.as_ref(),
                        merged_ko.as_ref(),
                        reg,
                    )?;
                    jobs.push(OwnedWriterBatchJob::Grib1TemplateFile {
                        entry_idx,
                        values,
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
                        meta_dict.as_ref(),
                        merged_ko.as_ref(),
                        tpl_slice,
                        tpl_sub_idx,
                        reg,
                    )?;
                    jobs.push(OwnedWriterBatchJob::Grib2TemplateFile {
                        entry_idx,
                        values,
                        overrides,
                        packing,
                    });
                }
            } else if let Some(ref tb) = self.template_bytes {
                if edition == 1 {
                    let packing = build_tpl_grib1_packing(
                        packing_opt.as_deref(),
                        bpv_opt,
                        dec_opt,
                        precision,
                        eff_meta.as_ref(),
                    )?;
                    let overrides = parse_grib1_template_overrides(
                        meta_dict.as_ref(),
                        merged_ko.as_ref(),
                        reg,
                    )?;
                    jobs.push(OwnedWriterBatchJob::Grib1TemplateBytes {
                        template: SendBytes::Owned(tb.as_ref().clone()),
                        values,
                        overrides,
                        packing,
                    });
                } else {
                    let si = sub_idx_opt.unwrap_or(0);
                    let packing = build_tpl_grib2_packing(
                        packing_opt.as_deref(),
                        bpv_opt,
                        dec_opt,
                        precision,
                        eff_meta.as_ref(),
                    )?;
                    let overrides = parse_template_overrides(
                        meta_dict.as_ref(),
                        merged_ko.as_ref(),
                        tb.as_slice(),
                        si,
                        reg,
                    )?;
                    jobs.push(OwnedWriterBatchJob::Grib2TemplateBytes {
                        template: SendBytes::Owned(tb.as_ref().clone()),
                        values,
                        overrides,
                        packing,
                        sub_index: si,
                    });
                }
            } else if edition == 1 {
                let spec = parse_grib1_encode_spec(eff_meta.as_ref(), values.len(), reg)?;
                let g1_packing = match packing_opt.as_deref() {
                    Some(pack_name) => {
                        parse_grib1_packing(pack_name, precision, bpv_opt, eff_meta.as_ref())?
                    }
                    None => match &spec.grid {
                        GridSpec::SphericalHarmonics { .. } => Grib1Packing::SpectralSimple,
                        _ => Grib1Packing::Simple,
                    },
                };
                jobs.push(OwnedWriterBatchJob::Grib1Spec {
                    values,
                    spec,
                    packing: g1_packing,
                    bits_per_value: bpv_opt.unwrap_or(16),
                    decimal_scale_factor: dec_opt.unwrap_or(0),
                });
            } else {
                let pack_name = packing_opt.as_deref().unwrap_or("simple");
                let pack_spec = parse_packing_spec(
                    pack_name,
                    bpv_opt.unwrap_or(16),
                    dec_opt.unwrap_or(0),
                    precision,
                    eff_meta.as_ref(),
                )?;
                let spec = parse_grib2_encode_spec(eff_meta.as_ref(), values.len(), reg)?;
                jobs.push(OwnedWriterBatchJob::Grib2Spec {
                    values,
                    spec,
                    packing: pack_spec,
                });
            }
        }

        let tpl_file_opt = eff_tpl_file;
        let inner_arc = Arc::clone(&self.inner);
        let prog_arc = Arc::clone(&self.progress_stderr);
        let cb_opt = self.progress_cb.as_ref().map(|c| c.clone_ref(py));
        let start_t = self.start_time;
        let mut cb_py_err: Option<PyErr> = None;
        let res = py.detach(|| -> Result<usize, EncodeError> {
            let mut guard = inner_arc.lock().map_err(|_| EncodeError::EncodingFailed {
                msg: "GribWriter mutex poisoned".to_string(),
            })?;
            let sw = guard
                .as_mut()
                .ok_or_else(|| EncodeError::InvalidParameter {
                    msg: "I/O operation on closed GribWriter".to_string(),
                })?;
            if jobs.is_empty() {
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
            let mut idx = 0usize;
            while idx < jobs.len() {
                let is_g2 = matches!(
                    jobs[idx],
                    OwnedWriterBatchJob::Grib2Spec { .. }
                        | OwnedWriterBatchJob::Grib2TemplateBytes { .. }
                        | OwnedWriterBatchJob::Grib2TemplateFile { .. }
                );
                let start = idx;
                while idx < jobs.len()
                    && matches!(
                        jobs[idx],
                        OwnedWriterBatchJob::Grib2Spec { .. }
                            | OwnedWriterBatchJob::Grib2TemplateBytes { .. }
                            | OwnedWriterBatchJob::Grib2TemplateFile { .. }
                    ) == is_g2
                {
                    idx += 1;
                }
                if is_g2 {
                    let mut g2_jobs = Vec::with_capacity(idx - start);
                    for j in &jobs[start..idx] {
                        match j {
                            OwnedWriterBatchJob::Grib2Spec {
                                values,
                                spec,
                                packing,
                            } => g2_jobs.push(EncodeJob::FromSpec {
                                values: unsafe { values.as_input_values() },
                                spec,
                                packing: *packing,
                            }),
                            OwnedWriterBatchJob::Grib2TemplateBytes {
                                template,
                                values,
                                overrides,
                                packing,
                                sub_index,
                            } => g2_jobs.push(EncodeJob::FromTemplateWithOptions {
                                template: unsafe { template.as_slice() },
                                values: unsafe { values.as_input_values() },
                                overrides,
                                packing: *packing,
                                sub_index: *sub_index,
                            }),
                            OwnedWriterBatchJob::Grib2TemplateFile {
                                entry_idx,
                                values,
                                overrides,
                                packing,
                            } => {
                                let tf = tpl_file_opt.as_ref().expect("template_file present");
                                let (tpl_slice, sub_idx, _) =
                                    tf.submessage_slice(*entry_idx).expect("valid entry");
                                g2_jobs.push(EncodeJob::FromTemplateWithOptions {
                                    template: tpl_slice,
                                    values: unsafe { values.as_input_values() },
                                    overrides,
                                    packing: *packing,
                                    sub_index: sub_idx,
                                });
                            }
                            _ => unreachable!(),
                        }
                    }
                    total += sw.write_jobs_grib2_with_progress(
                        &g2_jobs,
                        DEFAULT_WRITE_WAVEFRONT_BYTES,
                        bundle_submessages,
                        has_prog.then_some(&mut on_wave),
                    )?;
                } else {
                    let mut g1_jobs = Vec::with_capacity(idx - start);
                    for j in &jobs[start..idx] {
                        match j {
                            OwnedWriterBatchJob::Grib1Spec {
                                values,
                                spec,
                                packing,
                                bits_per_value,
                                decimal_scale_factor,
                            } => g1_jobs.push(Grib1StreamJob::FromSpec {
                                values: unsafe { values.as_input_values() },
                                spec,
                                packing: *packing,
                                bits_per_value: *bits_per_value,
                                decimal_scale_factor: *decimal_scale_factor,
                            }),
                            OwnedWriterBatchJob::Grib1TemplateBytes {
                                template,
                                values,
                                overrides,
                                packing,
                            } => g1_jobs.push(Grib1StreamJob::FromTemplate {
                                template: unsafe { template.as_slice() },
                                values: unsafe { values.as_input_values() },
                                overrides,
                                packing: *packing,
                            }),
                            OwnedWriterBatchJob::Grib1TemplateFile {
                                entry_idx,
                                values,
                                overrides,
                                packing,
                            } => {
                                let tf = tpl_file_opt.as_ref().expect("template_file present");
                                let (tpl_slice, _, _) =
                                    tf.submessage_slice(*entry_idx).expect("valid entry");
                                g1_jobs.push(Grib1StreamJob::FromTemplate {
                                    template: tpl_slice,
                                    values: unsafe { values.as_input_values() },
                                    overrides,
                                    packing: *packing,
                                });
                            }
                            _ => unreachable!(),
                        }
                    }
                    total += sw.write_jobs_grib1_with_progress(
                        &g1_jobs,
                        64,
                        has_prog.then_some(&mut on_wave),
                    )?;
                }
            }
            Ok(total)
        });
        if let Some(py_err) = cb_py_err {
            return Err(py_err);
        }
        let written = res.map_err(encode_err_to_py)?;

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
        let call_tpl_bytes = if let Some(tb_obj) = template_bytes {
            Some(extract_bytes_like(py, tb_obj, &mut owners)?)
        } else {
            None
        };

        let mut jobs = Vec::with_capacity(n_fields);
        for field_i in 0..n_fields {
            let meta_ref = metas[field_i].as_ref();
            let eff_meta = merge_pydicts(py, meta_ref, key_overrides.as_ref())?;
            let offset = field_i * n_pts;

            if let Some(ref tb) = call_tpl_bytes {
                let si = sub_indices.as_ref().map_or(0, |v| v[field_i]);
                let ed = edition.unwrap_or(2);
                if ed == 1 {
                    let pack = build_tpl_grib1_packing(
                        packing,
                        bits_per_value,
                        decimal_scale_factor,
                        precision,
                        eff_meta.as_ref(),
                    )?;
                    let overrides =
                        parse_grib1_template_overrides(meta_ref, key_overrides.as_ref(), reg)?;
                    jobs.push(OwnedContigJob::Grib1TemplateBytes {
                        offset,
                        len: n_pts,
                        overrides,
                        packing: pack,
                    });
                } else {
                    let pack = build_tpl_grib2_packing(
                        packing,
                        bits_per_value,
                        decimal_scale_factor,
                        precision,
                        eff_meta.as_ref(),
                    )?;
                    let overrides = parse_template_overrides(
                        meta_ref,
                        key_overrides.as_ref(),
                        unsafe { tb.as_slice() },
                        si,
                        reg,
                    )?;
                    jobs.push(OwnedContigJob::Grib2TemplateBytes {
                        offset,
                        len: n_pts,
                        overrides,
                        packing: pack,
                        sub_index: si,
                    });
                }
            } else if let Some(ref tf) = eff_tpl_file {
                let entry_idx = if let Some(ref eis) = resolved_tpl_indices {
                    eis[field_i]
                } else {
                    let si = sub_indices.as_ref().map(|v| v[field_i]);
                    Self::select_template_file_entry(tf, meta_ref, key_overrides.as_ref(), si)?
                };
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
                if tpl_ed == 1 {
                    let pack = build_tpl_grib1_packing(
                        packing,
                        bits_per_value,
                        decimal_scale_factor,
                        precision,
                        eff_meta.as_ref(),
                    )?;
                    let overrides =
                        parse_grib1_template_overrides(meta_ref, key_overrides.as_ref(), reg)?;
                    jobs.push(OwnedContigJob::Grib1TemplateFile {
                        offset,
                        len: n_pts,
                        entry_idx,
                        overrides,
                        packing: pack,
                    });
                } else {
                    let pack = build_tpl_grib2_packing(
                        packing,
                        bits_per_value,
                        decimal_scale_factor,
                        precision,
                        eff_meta.as_ref(),
                    )?;
                    let overrides = parse_template_overrides(
                        meta_ref,
                        key_overrides.as_ref(),
                        tpl_slice,
                        tpl_sub_idx,
                        reg,
                    )?;
                    jobs.push(OwnedContigJob::Grib2TemplateFile {
                        offset,
                        len: n_pts,
                        entry_idx,
                        overrides,
                        packing: pack,
                    });
                }
            } else if let Some(ref tb) = self.template_bytes {
                let si = sub_indices.as_ref().map_or(0, |v| v[field_i]);
                let ed = edition.unwrap_or(2);
                if ed == 1 {
                    let pack = build_tpl_grib1_packing(
                        packing,
                        bits_per_value,
                        decimal_scale_factor,
                        precision,
                        eff_meta.as_ref(),
                    )?;
                    let overrides =
                        parse_grib1_template_overrides(meta_ref, key_overrides.as_ref(), reg)?;
                    jobs.push(OwnedContigJob::Grib1TemplateBytes {
                        offset,
                        len: n_pts,
                        overrides,
                        packing: pack,
                    });
                } else {
                    let pack = build_tpl_grib2_packing(
                        packing,
                        bits_per_value,
                        decimal_scale_factor,
                        precision,
                        eff_meta.as_ref(),
                    )?;
                    let overrides = parse_template_overrides(
                        meta_ref,
                        key_overrides.as_ref(),
                        tb.as_slice(),
                        si,
                        reg,
                    )?;
                    jobs.push(OwnedContigJob::Grib2TemplateBytes {
                        offset,
                        len: n_pts,
                        overrides,
                        packing: pack,
                        sub_index: si,
                    });
                }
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
                    jobs.push(OwnedContigJob::Grib1Spec {
                        offset,
                        len: n_pts,
                        spec,
                        packing: g1_packing,
                        bits_per_value: bits_per_value.unwrap_or(16),
                        decimal_scale_factor: decimal_scale_factor.unwrap_or(0),
                    });
                } else {
                    let pack_name = packing.unwrap_or("simple");
                    let pack_spec = parse_packing_spec(
                        pack_name,
                        bits_per_value.unwrap_or(16),
                        decimal_scale_factor.unwrap_or(0),
                        precision,
                        eff_meta.as_ref(),
                    )?;
                    let spec = parse_grib2_encode_spec(eff_meta.as_ref(), n_pts, reg)?;
                    jobs.push(OwnedContigJob::Grib2Spec {
                        offset,
                        len: n_pts,
                        spec,
                        packing: pack_spec,
                    });
                }
            }
        }

        let self_tb = self.template_bytes.clone();
        let inner_arc = Arc::clone(&self.inner);
        let prog_arc = Arc::clone(&self.progress_stderr);
        let cb_opt = self.progress_cb.as_ref().map(|c| c.clone_ref(py));
        let start_t = self.start_time;
        let mut cb_py_err: Option<PyErr> = None;
        let res = py.detach(|| -> Result<usize, EncodeError> {
            let mut guard = inner_arc.lock().map_err(|_| EncodeError::EncodingFailed {
                msg: "GribWriter mutex poisoned".to_string(),
            })?;
            let sw = guard
                .as_mut()
                .ok_or_else(|| EncodeError::InvalidParameter {
                    msg: "I/O operation on closed GribWriter".to_string(),
                })?;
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
            let mut idx = 0usize;
            while idx < jobs.len() {
                let is_g2 = matches!(
                    jobs[idx],
                    OwnedContigJob::Grib2Spec { .. }
                        | OwnedContigJob::Grib2TemplateBytes { .. }
                        | OwnedContigJob::Grib2TemplateFile { .. }
                );
                let start = idx;
                while idx < jobs.len()
                    && matches!(
                        jobs[idx],
                        OwnedContigJob::Grib2Spec { .. }
                            | OwnedContigJob::Grib2TemplateBytes { .. }
                            | OwnedContigJob::Grib2TemplateFile { .. }
                    ) == is_g2
                {
                    idx += 1;
                }
                if is_g2 {
                    let mut g2_jobs = Vec::with_capacity(idx - start);
                    for j in &jobs[start..idx] {
                        match j {
                            OwnedContigJob::Grib2Spec {
                                offset,
                                len,
                                spec,
                                packing,
                            } => g2_jobs.push(EncodeJob::FromSpec {
                                values: unsafe { slice_send_values(&send_vals, *offset, *len) },
                                spec,
                                packing: *packing,
                            }),
                            OwnedContigJob::Grib2TemplateBytes {
                                offset,
                                len,
                                overrides,
                                packing,
                                sub_index,
                            } => {
                                let tpl_slice = if let Some(ref cb) = call_tpl_bytes {
                                    unsafe { cb.as_slice() }
                                } else {
                                    self_tb.as_ref().expect("template_bytes").as_slice()
                                };
                                g2_jobs.push(EncodeJob::FromTemplateWithOptions {
                                    template: tpl_slice,
                                    values: unsafe { slice_send_values(&send_vals, *offset, *len) },
                                    overrides,
                                    packing: *packing,
                                    sub_index: *sub_index,
                                });
                            }
                            OwnedContigJob::Grib2TemplateFile {
                                offset,
                                len,
                                entry_idx,
                                overrides,
                                packing,
                            } => {
                                let tf = eff_tpl_file.as_ref().expect("tpl_file");
                                let (tpl_slice, sub_idx, _) =
                                    tf.submessage_slice(*entry_idx).expect("valid entry");
                                g2_jobs.push(EncodeJob::FromTemplateWithOptions {
                                    template: tpl_slice,
                                    values: unsafe { slice_send_values(&send_vals, *offset, *len) },
                                    overrides,
                                    packing: *packing,
                                    sub_index: sub_idx,
                                });
                            }
                            _ => unreachable!(),
                        }
                    }
                    total += sw.write_jobs_grib2_with_progress(
                        &g2_jobs,
                        DEFAULT_WRITE_WAVEFRONT_BYTES,
                        bundle_submessages,
                        has_prog.then_some(&mut on_wave),
                    )?;
                } else {
                    let mut g1_jobs = Vec::with_capacity(idx - start);
                    for j in &jobs[start..idx] {
                        match j {
                            OwnedContigJob::Grib1Spec {
                                offset,
                                len,
                                spec,
                                packing,
                                bits_per_value,
                                decimal_scale_factor,
                            } => g1_jobs.push(Grib1StreamJob::FromSpec {
                                values: unsafe { slice_send_values(&send_vals, *offset, *len) },
                                spec,
                                packing: *packing,
                                bits_per_value: *bits_per_value,
                                decimal_scale_factor: *decimal_scale_factor,
                            }),
                            OwnedContigJob::Grib1TemplateBytes {
                                offset,
                                len,
                                overrides,
                                packing,
                            } => {
                                let tpl_slice = if let Some(ref cb) = call_tpl_bytes {
                                    unsafe { cb.as_slice() }
                                } else {
                                    self_tb.as_ref().expect("template_bytes").as_slice()
                                };
                                g1_jobs.push(Grib1StreamJob::FromTemplate {
                                    template: tpl_slice,
                                    values: unsafe { slice_send_values(&send_vals, *offset, *len) },
                                    overrides,
                                    packing: *packing,
                                });
                            }
                            OwnedContigJob::Grib1TemplateFile {
                                offset,
                                len,
                                entry_idx,
                                overrides,
                                packing,
                            } => {
                                let tf = eff_tpl_file.as_ref().expect("tpl_file");
                                let (tpl_slice, _, _) =
                                    tf.submessage_slice(*entry_idx).expect("valid entry");
                                g1_jobs.push(Grib1StreamJob::FromTemplate {
                                    template: tpl_slice,
                                    values: unsafe { slice_send_values(&send_vals, *offset, *len) },
                                    overrides,
                                    packing: *packing,
                                });
                            }
                            _ => unreachable!(),
                        }
                    }
                    total += sw.write_jobs_grib1_with_progress(
                        &g1_jobs,
                        64,
                        has_prog.then_some(&mut on_wave),
                    )?;
                }
            }
            Ok(total)
        });
        if let Some(py_err) = cb_py_err {
            return Err(py_err);
        }
        let written = res.map_err(encode_err_to_py)?;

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
        let did_close = py
            .detach(move || -> Result<bool, EncodeError> {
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
        py.detach(move || {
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
