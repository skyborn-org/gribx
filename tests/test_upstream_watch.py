"""Offline tests for the monthly upstream-watch configuration and report logic."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / ".github" / "scripts" / "upstream_watch.py"
_BASELINE_PATH = _REPO_ROOT / ".github" / "upstream-baseline.json"


def _load_upstream_watch():
    spec = importlib.util.spec_from_file_location("gribx_upstream_watch", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_upstream_baseline_schema_and_anonymization() -> None:
    raw = _BASELINE_PATH.read_text(encoding="utf-8")
    data = json.loads(raw)

    assert data["schema_version"] == 1
    tracks = data["tracks"]
    assert tracks["downstream-postproc"]["scope"] == "private-anonymized"
    assert ("QianyeSu/" + "Full" + "Pos").lower() not in raw.lower()

    repos = {entry["repo"]: entry for entry in data["repositories"]}
    expected_track_b = {
        "ecmwf-ifs/openifs",
        "esmf-org/esmf",
        "pangeo-data/xESMF",
        "mpimet/cdo",
        "TEOS-10/GSW-Python",
        "TEOS-10/GSW-C",
        "xgcm/xgcm",
    }
    assert expected_track_b.issubset(set(repos))

    openifs = repos["ecmwf-ifs/openifs"]
    assert "openifs-unsupported/CY49R1" in openifs["watch_branches"]
    for kw in ("troplev", "sppgust", "callpar", "diag_clouds", "ppgeop", "fpcincape", "susta"):
        assert kw in openifs["keywords"]

    for entry in data["repositories"]:
        assert entry["track"] in tracks
        if entry.get("tag_pattern"):
            re.compile(entry["tag_pattern"])
        if entry.get("branch_pattern"):
            re.compile(entry["branch_pattern"])
        if entry.get("tarball_pattern"):
            re.compile(entry["tarball_pattern"])
        for pat in entry.get("noise_patterns") or []:
            re.compile(pat)


def test_version_parsing_and_comparison() -> None:
    uw = _load_upstream_watch()

    assert uw.is_newer_version("v3.06.16-1", "v3.06.16-0")
    assert not uw.is_newer_version("v3.06.16-0", "v3.06.16-0")
    assert uw.is_newer_version("2.6.7", "2.6.6")
    assert not uw.is_newer_version("2.6.5", "2.6.6")
    assert not uw.is_newer_version("v0.9", "v0.9.2")
    assert uw.is_newer_version("openifs-50r1.0_20270101", "openifs-48r1.1_20261116")


def test_html_tarball_check_and_source_drift_digest() -> None:
    uw = _load_upstream_watch()

    class FakeClient:
        def fetch_url_text(self, url: str) -> str:
            assert "mpimet.mpg.de" in url
            return (
                '<a href="cdo-2.6.5.tar.gz">cdo-2.6.5.tar.gz</a>'
                '<a href="cdo-2.6.7.tar.gz">cdo-2.6.7.tar.gz</a>'
            )

        def get_json(self, path: str, *, allow_404: bool = False):
            if path.endswith("/releases/latest") or "matching-refs" in path:
                return None
            if path.startswith("/repos/ecmwf-ifs/openifs/branches"):
                return [
                    {"name": "main"},
                    {"name": "openifs-unsupported/CY49R1"},
                    {"name": "openifs-unsupported/CY50R1"},
                ]
            if "/compare/" in path and "CY49R1" in path:
                return {
                    "ahead_by": 1,
                    "status": "ahead",
                    "files": [{"filename": "ifs-source/arpifs/fullpos/susta.F90"}],
                }
            if "/compare/" in path:
                return {"ahead_by": 0, "status": "identical", "files": []}
            if "/commits?" in path and "CY49R1" in path:
                return [
                    {
                        "sha": "1234567890abcdef",
                        "commit": {
                            "message": "Update susta stability parameter",
                            "committer": {"date": "2026-12-10T12:00:00Z"},
                            "author": {"name": "dev"},
                        },
                        "author": {"login": "dev"},
                    }
                ]
            return []

        def get_text(self, path: str, *, allow_404: bool = False):
            return None

    client = FakeClient()
    cdo_cfg = {
        "repo": "mpimet/cdo",
        "track": "downstream-postproc",
        "source_type": "html_tarball",
        "release_url": "https://code.mpimet.mpg.de/projects/cdo/files",
        "tarball_pattern": r"cdo-(\d+\.\d+\.\d+)\.tar\.gz",
        "baseline_release": "2.6.6",
        "baseline_tag": "2.6.6",
        "tag_pattern": r"^\d+\.\d+\.\d+$",
    }
    oifs_cfg = {
        "repo": "ecmwf-ifs/openifs",
        "track": "downstream-postproc",
        "default_branch": "main",
        "watch_branches": ["main", "openifs-unsupported/CY49R1"],
        "branch_baselines": {
            "main": {"baseline_sha": "aaa", "baseline_date": "2026-12-09T00:00:00Z"},
            "openifs-unsupported/CY49R1": {
                "baseline_sha": "bbb",
                "baseline_date": "2026-12-09T00:00:00Z",
            },
        },
        "branch_pattern": r"^openifs-.*/CY\d+R\d+",
        "baseline_branches": ["openifs-lts/CY48R1.1", "openifs-unsupported/CY49R1"],
        "watch_paths": ["ifs-source/arpifs/fullpos"],
        "keywords": ["susta"],
    }

    since = uw.parse_iso_utc("2026-12-01T00:00:00Z")
    assert since is not None
    res_cdo = uw.inspect_repo(client, cdo_cfg, since, [], [], set())
    res_oifs = uw.inspect_repo(client, oifs_cfg, since, [], [], set())

    assert res_cdo["releases"][0]["value"] == "2.6.7"
    assert any(
        s["kind"] == "branch" and s["value"] == "openifs-unsupported/CY50R1" for s in res_oifs["releases"]
    )
    assert res_oifs["source_drift"]["changed_source_files"] == ["ifs-source/arpifs/fullpos/susta.F90"]

    baseline = json.loads(_BASELINE_PATH.read_text(encoding="utf-8"))
    digest = uw.compute_digest([res_cdo, res_oifs])
    report = uw.render_report(baseline, [res_cdo, res_oifs], 35, digest)
    assert "Source-Drift Digest (Downstream Golden Fixtures)" in report
    assert "`ifs-source/arpifs/fullpos/susta.F90`" in report
    assert "2.6.7" in report
