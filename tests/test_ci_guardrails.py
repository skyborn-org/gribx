"""Offline unit tests for tools/check_ci_guardrails.py and tools/fast_verify.py."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_tool(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


guardrails = _load_tool("check_ci_guardrails", "tools/check_ci_guardrails.py")
fast_verify = _load_tool("fast_verify", "tools/fast_verify.py")


def test_lazy_imports_guard_enforces_optional_and_numpy_boundaries() -> None:
    assert guardrails.check_lazy_imports_source(
        "import xarray as xr\n",
        "src/gribx/catalog.py",
    )
    assert guardrails.check_lazy_imports_source(
        "from dask import array as da\n",
        "src/gribx/hypercube.py",
    )
    assert not guardrails.check_lazy_imports_source(
        "import xarray as xr\n",
        "src/gribx/xarray_plugin.py",
    )
    assert not guardrails.check_lazy_imports_source(
        "import xarray as xr\n",
        "src/gribx/mfdataset.py",
    )
    assert not guardrails.check_lazy_imports_source(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import xarray as xr\n",
        "src/gribx/remote.py",
    )
    assert not guardrails.check_lazy_imports_source(
        "def f():\n    import xarray as xr\n    return xr\n",
        "src/gribx/hypercube.py",
    )

    assert guardrails.check_lazy_imports_source(
        "import numpy as np\n",
        "src/gribx/info.py",
    )
    assert guardrails.check_lazy_imports_source(
        "import numpy as np\n",
        "src/gribx/_query_utils.py",
    )
    assert not guardrails.check_lazy_imports_source(
        "import numpy as np\n",
        "src/gribx/hypercube.py",
    )


def test_internal_lib_helper_name_guard() -> None:
    errs = guardrails.check_internal_lib_helper_names_source(
        "def _to_numpy_array(): pass\ndef _xr_helper(): pass\ndef _build_dask_graph(): pass\n",
        "src/gribx/sample.py",
    )
    assert len(errs) == 3

    clean = guardrails.check_internal_lib_helper_names_source(
        (
            "def _import_xarray(): pass\n"
            "def _loaded_xarray(): pass\n"
            "def _xarray_types(): pass\n"
            "def _has_dask_array(): pass\n"
            "def _as_dask_array(): pass\n"
            "def _extract_grid_values(): pass\n"
        ),
        "src/gribx/sample.py",
    )
    assert clean == []


def test_privacy_scan_and_ramdisk_exemption(tmp_path: pathlib.Path) -> None:
    (tmp_path / "src" / "gribx").mkdir(parents=True)
    (tmp_path / "tools").mkdir(parents=True)
    (tmp_path / "docs").mkdir(parents=True)

    leaked = "/" + "Users/alice/work"
    (tmp_path / "src" / "gribx" / "leak.py").write_text(f'PATH = "{leaked}"\n', encoding="utf-8")
    (tmp_path / "tools" / "with_ramdisk.sh").write_text(
        'VOLUME_PATH="' + "/" + 'Volumes/GribxRAM"\n', encoding="utf-8"
    )
    (tmp_path / "docs" / "logo.png").write_bytes(b"\x89PNG" + leaked.encode("utf-8"))

    errs = guardrails.scan_privacy_and_local_paths(tmp_path)
    assert len(errs) == 1
    assert "src/gribx/leak.py" in errs[0]


def test_filename_and_pr_diff_guards() -> None:
    assert guardrails.check_test_filename_issue_suffix("test_decode_42.py") is not None
    assert guardrails.check_test_filename_issue_suffix("test_ci_guardrails.py") is None

    assert guardrails.check_roadmap_stage_filename("phase2_codec.py") is not None
    assert guardrails.check_roadmap_stage_filename("test_stage_1a.py") is not None
    assert guardrails.check_roadmap_stage_filename("ci_guardrails.py") is None

    assert guardrails.check_diff_added_line("rust/gribx-core/src/lib.rs", "10", "#[allow(dead_code)]")
    assert guardrails.check_diff_added_line(
        "rust/gribx-core/src/bitstream.rs", "10", "#[allow(clippy::unwrap_used)]"
    )
    assert guardrails.check_diff_added_line(
        "rust/gribx-core/src/archive.rs", "10", "#[allow(clippy::arithmetic_side_effects)]"
    )
    assert (
        guardrails.check_diff_added_line(
            "rust/gribx-core/src/bitstream.rs",
            "10",
            '#[expect(clippy::arithmetic_side_effects, reason = "bounded by while guard")]',
        )
        is None
    )
    assert guardrails.check_diff_added_line("rust/gribx-py/src/lib.rs", "20", "py.detach(|| work())")
    assert guardrails.check_diff_added_line("rust/gribx-py/src/ffi.rs", "20", "py.detach(|| work())") is None
    assert (
        guardrails.check_diff_added_line("rust/gribx-py/src/lib.rs", "20", "// py.detach(|| work())") is None
    )
    assert guardrails.check_diff_added_line("tests/test_codec.py", "5", "def test_" + "phase2_roundtrip():")
    assert guardrails.check_diff_added_line(
        "rust/gribx-core/src/lib.rs", "5", "fn test_" + "audit_layout() {}"
    )

    assert guardrails.check_oversized_file_growth("src/gribx/remote.py", 3050, 3100) is not None
    assert guardrails.check_oversized_file_growth("src/gribx/remote.py", 3100, 3050) is None


def test_cpd_detects_clones_and_repo_python_is_zero(tmp_path: pathlib.Path) -> None:
    src_dir = tmp_path / "src" / "pkg"
    src_dir.mkdir(parents=True)
    block = "\n".join(f"    val_{i} = (alpha + beta * {i}) // 3 + len(items)" for i in range(34))
    (src_dir / "a.py").write_text(
        f"def compute_a(alpha, beta, items):\n{block}\n    return val_33\n",
        encoding="utf-8",
    )
    (src_dir / "b.py").write_text(
        f"def compute_b(alpha, beta, items):\n{block}\n    return val_33\n",
        encoding="utf-8",
    )
    ok, errs = guardrails.run_cpd(tmp_path, min_lines=30, min_tokens=120, threshold=2.0, workers=1)
    assert not ok
    assert errs

    py_targets = [t for t in guardrails._collect_cpd_targets(REPO_ROOT) if t[1].startswith("src/")]
    py_tfs = [guardrails._tokenize_and_hash_worker((str(p), rel, lang, 120)) for p, rel, lang in py_targets]
    py_matches = guardrails._find_language_clones(py_tfs, min_lines=30, min_tokens=120)
    assert py_matches == []


def test_fast_verify_docs_only_and_python_only_plans() -> None:
    docs_plan = fast_verify.build_verification_plan(
        [
            "docs/index.md",
            "README.md",
            "LICENSE",
            "NOTICE",
            ".github/PULL_REQUEST_TEMPLATE.md",
            ".readthedocs.yaml",
        ],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert docs_plan.tier == "docs"
    assert not docs_plan.rust_quality
    assert not docs_plan.rust_test
    assert not docs_plan.type_check
    assert not docs_plan.python_test
    assert not docs_plan.oracle_parity
    assert docs_plan.docs_build

    meta_plan = fast_verify.build_verification_plan(
        ["LICENSE", "NOTICE", ".github/ISSUE_TEMPLATE/bug_report.yml"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert meta_plan.tier == "docs"
    assert not meta_plan.docs_build

    build_docs_plan = fast_verify.build_verification_plan(
        ["tools/build_docs.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert build_docs_plan.docs_build

    py_plan = fast_verify.build_verification_plan(
        [
            "src/gribx/info.py",
            "tests/test_ci_guardrails.py",
            "tools/check_ci_guardrails.py",
            ".github/workflows/eccodes-sync.yml",
        ],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert py_plan.tier == "L1"
    assert not py_plan.rust_quality
    assert not py_plan.rust_test
    assert py_plan.type_check
    assert py_plan.python_test
    assert py_plan.oracle_parity
    assert py_plan.docs_build
    assert py_plan.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert py_plan.python_matrix == fast_verify.FAST_PYTHON_MATRIX


def test_fast_verify_rust_crate_dag_and_full_ci_triggers() -> None:
    core_plan = fast_verify.build_verification_plan(
        ["rust/gribx-core/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert core_plan.tier == "L2"
    assert core_plan.rust_quality
    assert core_plan.rust_test
    assert core_plan.rust_crates == ("gribx-core",)
    assert core_plan.rust_test_args == "-p gribx-core"
    assert core_plan.python_test
    assert core_plan.oracle_parity
    assert not core_plan.type_check
    assert not core_plan.docs_build

    defc_plan = fast_verify.build_verification_plan(
        ["rust/gribx-defc/src/main.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert defc_plan.rust_crates == ("gribx-core", "gribx-defc", "gribx-registry")
    assert defc_plan.rust_test_args == "--workspace --exclude gribx-py"

    py_ext_plan = fast_verify.build_verification_plan(
        ["rust/gribx-py/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert py_ext_plan.tier == "L2"
    assert py_ext_plan.rust_quality
    assert not py_ext_plan.rust_test
    assert py_ext_plan.rust_crates == ()
    assert py_ext_plan.clippy_targets == ("gribx-py",)
    assert py_ext_plan.type_check
    assert py_ext_plan.python_test
    assert py_ext_plan.oracle_parity

    labeled_plan = fast_verify.build_verification_plan(
        ["src/gribx/info.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=True,
    )
    assert labeled_plan.full_ci
    assert labeled_plan.rust_quality
    assert labeled_plan.rust_test
    assert labeled_plan.oracle_parity
    assert labeled_plan.docs_build
    assert labeled_plan.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert labeled_plan.python_matrix == fast_verify.FULL_PYTHON_MATRIX
    assert labeled_plan.rust_os_matrix == ("ubuntu-24.04", "ubuntu-24.04-arm", "windows-latest")
    assert "macos-15" not in labeled_plan.rust_os_matrix
    assert "macos-latest" not in labeled_plan.rust_os_matrix
    labeled_python_oses = {entry["os"] for entry in labeled_plan.python_matrix}
    assert labeled_python_oses == {"ubuntu-24.04", "ubuntu-24.04-arm", "windows-latest"}
    assert "macos-15" not in labeled_python_oses
    assert "macos-latest" not in labeled_python_oses

    sched_plan = fast_verify.build_verification_plan(
        [],
        event_name="schedule",
        repo_private=False,
        input_full_matrix=False,
    )
    assert sched_plan.full_ci
    assert sched_plan.rust_test
    assert sched_plan.oracle_parity
    assert sched_plan.docs_build

    push_rust_plan = fast_verify.build_verification_plan(
        ["rust/gribx-core/src/lib.rs"],
        event_name="push",
        repo_private=False,
        input_full_matrix=False,
    )
    assert push_rust_plan.docs_build

    dispatch_plan = fast_verify.build_verification_plan(
        ["rust/gribx-core/src/lib.rs"],
        event_name="workflow_dispatch",
        repo_private=False,
        input_full_matrix=False,
    )
    assert dispatch_plan.docs_build
    assert sched_plan.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert sched_plan.python_matrix == fast_verify.FULL_PYTHON_MATRIX
    assert sched_plan.rust_os_matrix == ("ubuntu-24.04", "ubuntu-24.04-arm", "windows-latest")
    assert "macos-15" not in sched_plan.rust_os_matrix
    assert "macos-latest" not in sched_plan.rust_os_matrix
    sched_python_oses = {entry["os"] for entry in sched_plan.python_matrix}
    assert sched_python_oses == {"ubuntu-24.04", "ubuntu-24.04-arm", "windows-latest"}
    assert "macos-15" not in sched_python_oses
    assert "macos-latest" not in sched_python_oses


def test_fast_verify_ci_plan_writes_github_outputs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_file = tmp_path / "github_output.txt"
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("REPO_PRIVATE", "false")
    monkeypatch.setenv("INPUT_FULL_MATRIX", "false")
    monkeypatch.setenv("PR_HAS_FULL_CI_LABEL", "false")

    rc = fast_verify.main(
        [
            "--ci-plan",
            "--github-output",
            str(out_file),
            "--files",
            "src/gribx/remote.py",
        ]
    )
    assert rc == 0
    raw = dict(line.split("=", 1) for line in out_file.read_text(encoding="utf-8").splitlines())
    assert set(raw) >= {
        "rust_quality",
        "rust_test",
        "rust_crates",
        "rust_test_args",
        "type_check",
        "python_test",
        "oracle_parity",
        "docs_build",
        "full_ci",
        "use_full_matrix",
        "rust_os_matrix",
        "python_matrix",
    }
    assert raw["rust_quality"] == "false"
    assert raw["python_test"] == "true"
    assert raw["oracle_parity"] == "true"
    assert raw["docs_build"] == "true"
    assert raw["use_full_matrix"] == "false"
    assert json.loads(raw["rust_os_matrix"]) == ["ubuntu-24.04"]


def test_fast_verify_hygiene_and_rust_quality_match_ci() -> None:
    hygiene_cmds = [
        spec.format_display()
        for spec in fast_verify.build_hygiene_commands(
            base_ref="",
            include_actionlint=True,
            require_actionlint=True,
        )
    ]
    assert any("ruff check --no-cache src tests tools .github/scripts" in cmd for cmd in hygiene_cmds)
    assert any(
        "ruff format --check --no-cache src tests tools .github/scripts" in cmd for cmd in hygiene_cmds
    )
    assert any("--python-version 3.10" in cmd and "src/gribx tools" in cmd for cmd in hygiene_cmds)
    assert any("--python-version 3.12" in cmd and "src/gribx tools" in cmd for cmd in hygiene_cmds)
    assert any(cmd == "actionlint" for cmd in hygiene_cmds)
    assert any(
        "tools/check_ci_guardrails.py" in cmd and "--cpd --cpd-threshold 0.3" in cmd for cmd in hygiene_cmds
    )
    assert all("--base-ref" not in cmd for cmd in hygiene_cmds)

    rust_cmds = [spec.format_display() for spec in fast_verify.build_rust_quality_commands()]
    assert any("cargo fmt --all -- --check" == cmd for cmd in rust_cmds)
    assert any("cd fuzz && cargo fmt --all -- --check" in cmd for cmd in rust_cmds)
    assert any(
        "RUSTDOCFLAGS='-D warnings'" in cmd
        and "cargo doc --workspace --exclude gribx-py --all-features --no-deps" in cmd
        for cmd in rust_cmds
    )
    assert any("--all-features --all-targets" in cmd for cmd in rust_cmds)
    assert any("--no-default-features --lib --bins" in cmd for cmd in rust_cmds)
    assert any("--manifest-path fuzz/Cargo.toml --bins" in cmd for cmd in rust_cmds)


def test_hygiene_base_ref_forwarding_and_ci_non_pr_fallback() -> None:
    def _guardrail_argv(base_ref: str) -> tuple[str, ...]:
        specs = fast_verify.build_hygiene_commands(base_ref=base_ref, include_actionlint=False)
        return next(spec.argv for spec in specs if "tools/check_ci_guardrails.py" in spec.argv)

    head_argv = _guardrail_argv("HEAD~1")
    assert head_argv[head_argv.index("--base-ref") + 1] == "HEAD~1"
    assert "--base-ref" not in _guardrail_argv("")
    assert "--base-ref" not in _guardrail_argv("refs/heads/nonexistent-base-ref-check")

    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    hygiene_block = ci_text.split("\n  hygiene-check:\n", 1)[1].split("\n  docs-build:\n", 1)[0]
    assert "BEFORE_SHA: ${{ github.event.before }}" in hygiene_block
    assert 'BASE="origin/${BASE_REF}"' in hygiene_block
    assert 'BASE="${BEFORE_SHA}"' in hygiene_block
    assert 'BASE="HEAD~1"' in hygiene_block
    assert 'git rev-parse --verify --quiet "${BASE}"' in hygiene_block
    assert 'ARGS+=(--base-ref "${BASE}")' in hygiene_block


def test_standalone_manifest_coverage_passes_on_repo() -> None:
    assert guardrails.scan_standalone_manifest_coverage(REPO_ROOT) == []


def test_standalone_manifest_coverage_flags_missing_entries(tmp_path: pathlib.Path) -> None:
    (tmp_path / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["rust/core"]\nexclude = ["fuzz", "rust/extra", "docs-only"]\n',
        encoding="utf-8",
    )
    (tmp_path / "fuzz").mkdir()
    (tmp_path / "fuzz" / "Cargo.toml").write_text('[package]\nname = "f"\n', encoding="utf-8")
    (tmp_path / "rust" / "extra").mkdir(parents=True)
    (tmp_path / "rust" / "extra" / "Cargo.toml").write_text('[package]\nname = "extra"\n', encoding="utf-8")
    (tmp_path / "docs-only").mkdir()

    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "security.yml").write_text(
        """name: Security
on:
  push:
    paths:
      - "Cargo.toml"
      - "rust/**/Cargo.toml"
  pull_request:
    paths:
      - "Cargo.toml"
      - "rust/**/Cargo.toml"
jobs:
  check:
    steps:
      - run: cargo deny --manifest-path rust/extra/Cargo.toml --config deny.toml check
""",
        encoding="utf-8",
    )
    (tmp_path / ".github" / "dependabot.yml").write_text(
        """version: 2
updates:
  - package-ecosystem: "cargo"
    directory: "/"
  - package-ecosystem: "cargo"
    directory: "/rust/extra"
""",
        encoding="utf-8",
    )

    errs = guardrails.scan_standalone_manifest_coverage(tmp_path)
    assert any("fuzz/Cargo.toml" in e and "on.push.paths" in e for e in errs)
    assert any("fuzz/Cargo.toml" in e and "on.pull_request.paths" in e for e in errs)
    assert any("fuzz/Cargo.toml" in e and "security.yml" in e and "not audited" in e for e in errs)
    assert any("/fuzz" in e and "dependabot.yml" in e for e in errs)
    assert not any("rust/extra" in e for e in errs)
    assert not any("docs-only" in e for e in errs)


def test_workflow_hardening_guardrails() -> None:
    assert guardrails.scan_workflow_pinning(REPO_ROOT) == []

    missing_timeout = guardrails.check_workflow_pinning_source(
        "jobs:\n  publish:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: echo ok\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("timeout-minutes" in e and "publish" in e for e in missing_timeout)

    step_only_timeout = guardrails.check_workflow_pinning_source(
        "jobs:\n"
        "  publish:\n"
        "    runs-on: ubuntu-24.04\n"
        "    steps:\n"
        "      - run: echo ok\n"
        "        timeout-minutes: 5\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("timeout-minutes" in e and "publish" in e for e in step_only_timeout)

    floating_ubuntu = guardrails.check_workflow_pinning_source(
        "jobs:\n  build:\n    runs-on: ubuntu-latest\n    timeout-minutes: 10\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("ubuntu-latest" in e for e in floating_ubuntu)

    bare_docker_pull = guardrails.check_workflow_pinning_source(
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - run: |\n"
        '          docker pull "$IMAGE"\n',
        ".github/workflows/build-wheels.yml",
    )
    assert any("docker pull" in e for e in bare_docker_pull)

    missing_labeled = guardrails.check_workflow_pinning_source(
        "on:\n"
        "  pull_request:\n"
        "    branches: [main]\n"
        "jobs:\n"
        "  build_macos:\n"
        "    if: contains(github.event.pull_request.labels.*.name, 'full-ci')\n"
        "    runs-on: macos-15\n"
        "    timeout-minutes: 45\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("labeled" in e for e in missing_labeled)

    valid_flow = (
        "on:\n"
        "  pull_request:\n"
        "    branches: [main]\n"
        "    types: [opened, synchronize, reopened, labeled]\n"
        "jobs:\n"
        "  build_linux:\n"
        "    if: contains(github.event.pull_request.labels.*.name, 'full-ci')\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 45\n"
        "    steps:\n"
        "      - run: |\n"
        "          for attempt in 1 2 3; do\n"
        '            if docker pull "$IMAGE"; then\n'
        "              break\n"
        "            fi\n"
        "            sleep $((attempt * 5))\n"
        "          done\n"
        "  build_windows:\n"
        "    runs-on: windows-latest\n"
        "    timeout-minutes: 45\n"
    )
    assert guardrails.check_workflow_pinning_source(valid_flow, ".github/workflows/build-wheels.yml") == []

    valid_block = (
        "on:\n"
        "  pull_request:\n"
        "    types:\n"
        "      - opened\n"
        "      - labeled\n"
        "jobs:\n"
        "  build_macos:\n"
        "    if: contains(github.event.pull_request.labels.*.name, 'full-ci')\n"
        "    runs-on: macos-15\n"
        "    timeout-minutes: 45\n"
    )
    assert guardrails.check_workflow_pinning_source(valid_block, ".github/workflows/build-wheels.yml") == []


def test_workflow_concurrency_passes_on_repo() -> None:
    assert guardrails.scan_workflow_concurrency(REPO_ROOT) == []


def test_workflow_concurrency_source_and_scan(tmp_path: pathlib.Path) -> None:
    assert (
        guardrails.check_workflow_concurrency_source(
            """name: Valid Mapping
on: [workflow_dispatch]
concurrency: # serialize runs
  group: ${{ github.workflow }} # comment
  cancel-in-progress: false
jobs: {}
""",
            ".github/workflows/valid-mapping.yml",
        )
        == []
    )
    assert (
        guardrails.check_workflow_concurrency_source(
            """name: Valid Shorthand
on: [workflow_dispatch]
concurrency: my-group # inline comment
jobs: {}
""",
            ".github/workflows/valid-shorthand.yml",
        )
        == []
    )
    assert (
        guardrails.check_workflow_concurrency_source(
            """name: Valid Flow
on: [workflow_dispatch]
concurrency: { group: "flow-group", cancel-in-progress: false }
jobs: {}
""",
            ".github/workflows/valid-flow.yml",
        )
        == []
    )

    for bad_label, bad_source in [
        (
            "missing.yml",
            "name: Missing\non: [workflow_dispatch]\njobs:\n  build:\n    runs-on: ubuntu-24.04\n",
        ),
        (
            "commented.yml",
            "name: Commented\non: [workflow_dispatch]\n# concurrency:\n#   group: test\njobs: {}\n",
        ),
        (
            "job-level-only.yml",
            (
                "name: JobOnly\non: [workflow_dispatch]\njobs:\n  build:\n"
                "    concurrency:\n      group: job-group\n"
            ),
        ),
        (
            "empty-group.yml",
            'name: EmptyGroup\non: [workflow_dispatch]\nconcurrency:\n  group: "" # empty\njobs: {}\n',
        ),
        (
            "no-group-key.yml",
            "name: NoGroup\non: [workflow_dispatch]\nconcurrency:\n  cancel-in-progress: false\njobs: {}\n",
        ),
        (
            "empty-flow.yml",
            "name: EmptyFlow\non: [workflow_dispatch]\nconcurrency: {}\njobs: {}\n",
        ),
    ]:
        errs = guardrails.check_workflow_concurrency_source(bad_source, f".github/workflows/{bad_label}")
        assert len(errs) == 1, f"expected error for {bad_label}, got {errs}"
        assert bad_label in errs[0]

    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "good.yml").write_text(
        "name: Good\non: [workflow_dispatch]\nconcurrency:\n  group: good-group\njobs: {}\n",
        encoding="utf-8",
    )
    (wf_dir / "bad.yaml").write_text(
        "name: Bad\non: [workflow_dispatch]\njobs: {}\n",
        encoding="utf-8",
    )
    scan_errs = guardrails.scan_workflow_concurrency(tmp_path)
    assert len(scan_errs) == 1
    assert ".github/workflows/bad.yaml" in scan_errs[0]
    assert not any("good.yml" in e for e in scan_errs)


def test_raw_rayon_dispatch_guardrails() -> None:
    assert guardrails.scan_raw_rayon_dispatch(REPO_ROOT) == []

    bad = guardrails.check_raw_rayon_source(
        "fn work(xs: &[u8]) -> usize {\n    xs.par_iter().count()\n}\n",
        "rust/gribx-core/src/sample.rs",
    )
    assert len(bad) == 1
    assert "rust/gribx-core/src/sample.rs:2" in bad[0]

    bad_pool = guardrails.check_raw_rayon_source(
        "fn run() {\n    let _ = rayon::ThreadPoolBuilder::new().build();\n}\n",
        "rust/gribx-core/src/sample.rs",
    )
    assert len(bad_pool) == 1

    allowed = guardrails.check_raw_rayon_source(
        "fn work(xs: &[u8]) -> usize {\n    xs.par_iter().count()\n}\n",
        "rust/gribx-core/src/parallel.rs",
    )
    assert allowed == []

    test_only = guardrails.check_raw_rayon_source(
        "fn ok() {}\n#[cfg(test)]\nmod tests {\n    use rayon::prelude::*;\n    fn t(xs: &[u8]) { let _ = xs.par_iter().count(); }\n}\n",
        "rust/gribx-core/src/sample.rs",
    )
    assert test_only == []

    comment_and_string = guardrails.check_raw_rayon_source(
        '// xs.par_iter()\nfn msg() -> &\'static str { "rayon::ThreadPoolBuilder" }\n',
        "rust/gribx-core/src/sample.rs",
    )
    assert comment_and_string == []


def test_elf_profile_parsers_and_wheel_cap_consistency(tmp_path: pathlib.Path) -> None:
    size_out = (
        "lib_gribx_rs.so  :\n"
        "section                 size      addr\n"
        ".text                4500000    159872\n"
        ".rodata               550000   4660000\n"
        ".eh_frame             320000   5210000\n"
        ".gcc_except_table     110000   5530000\n"
    )
    sections = guardrails.parse_size_sections(size_out)
    assert sections == {
        ".text": 4_500_000,
        ".rodata": 550_000,
        ".eh_frame": 320_000,
        ".gcc_except_table": 110_000,
    }

    nm_out = (
        "0000000000001000 0000000000001024 t gribx_core::parallel::par_run_workers\n"
        "0000000000002000 0000000000000512 t rayon_core::registry::Registry::new\n"
        "0000000000003000 0000000000000256 t rayon::iter::for_each\n"
    )
    total_syms, rayon_syms, top = guardrails.parse_nm_symbols(nm_out)
    assert total_syms == 3
    assert rayon_syms == 2
    assert top[0][0] == "gribx_core::parallel"

    big_whl = tmp_path / "gribx-test.whl"
    big_whl.write_bytes(b"\x00" * (guardrails.WHEEL_MAX_BYTES + 1))
    assert guardrails.main(["--wheel", str(big_whl)]) == 1

    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    bw_text = (REPO_ROOT / ".github" / "workflows" / "build-wheels.yml").read_text(encoding="utf-8")
    cap_str = str(guardrails.WHEEL_MAX_BYTES)
    assert cap_str in ci_text
    assert cap_str in bw_text


def test_pyproject_sdist_readme_exclusion_guardrail() -> None:
    assert guardrails.scan_pyproject_sdist(REPO_ROOT) == []

    wildcard_conflict = (
        '[project]\nname = "gribx"\nreadme = "README.md"\n[tool.maturin]\nexclude = ["docs/**", "*.md"]\n'
    )
    errs = guardrails.check_pyproject_sdist_source(wildcard_conflict)
    assert len(errs) == 1 and "*.md" in errs[0] and "README.md" in errs[0]

    direct_conflict = (
        '[project]\nname = "gribx"\nreadme = { file = "README.md", content-type = "text/markdown" }\n'
        '[tool.maturin]\nexclude = ["README.md", "**/*.md"]\n'
    )
    errs_direct = guardrails.check_pyproject_sdist_source(direct_conflict)
    assert len(errs_direct) == 2

    clean = (
        '[project]\nname = "gribx"\nreadme = "README.md"\n'
        '[tool.maturin]\nexclude = ["docs/**", "AGENTS.md", "CHANGELOG.md"]\n'
    )
    assert guardrails.check_pyproject_sdist_source(clean) == []


def test_build_wheels_sdist_workflow_guardrail() -> None:
    assert guardrails.scan_sdist_workflow(REPO_ROOT) == []

    missing_sdist = (
        "jobs:\n"
        "  publish:\n"
        "    needs: [preflight, build_linux]\n"
        "    steps:\n"
        "      - uses: actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8\n"
        "        with:\n"
        "          subject-path: |\n"
        "            artifacts/*.whl\n"
        "            SHA256SUMS.txt\n"
    )
    errs = guardrails.check_sdist_workflow_source(missing_sdist)
    assert any("missing required 'build_sdist' job" in e for e in errs)
    assert any("include 'build_sdist' in 'needs'" in e for e in errs)
    assert any("artifacts/*.tar.gz" in e for e in errs)

    valid_wf = (
        "jobs:\n"
        "  build_sdist:\n"
        "    needs: [preflight]\n"
        "    steps:\n"
        "      - run: maturin sdist --out dist\n"
        "      - uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9\n"
        "        with:\n"
        "          name: sdist\n"
        "          path: dist/*.tar.gz\n"
        "  publish:\n"
        "    needs: [preflight, build_linux, build_sdist]\n"
        "    steps:\n"
        "      - uses: actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8\n"
        "        with:\n"
        "          subject-path: |\n"
        "            artifacts/*.whl\n"
        "            artifacts/*.tar.gz\n"
        "            SHA256SUMS.txt\n"
    )
    assert guardrails.check_sdist_workflow_source(valid_wf) == []
