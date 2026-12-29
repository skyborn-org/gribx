#!/usr/bin/env python3
"""Lightweight monthly ECMWF upstream release, algorithm commit, and bug watcher."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

sys.dont_write_bytecode = True

API_BASE = "https://api.github.com"
WATCH_LABEL = "upstream-watch"
WATCH_LABEL_COLOR = "1d76db"
WATCH_LABEL_DESC = "Automated monthly upstream ECMWF watch notifications"
MAX_DISPLAY_ITEMS = 20

BUG_LABEL_TOKENS = ("bug", "defect", "regression", "crash", "fix")
SEMVER_RE = re.compile(r"^v?(\d{1,3})\.(\d+)\.(\d+)(?:[.-](\d+))?$")
OPENIFS_TAG_RE = re.compile(r"^openifs-(\d+)r(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:_(\d{8}))?$")
SIMPLE_VER_RE = re.compile(r"^v?(\d+)(?:\.(\d+))?$")
DEFAULT_GOLDEN_EXTENSIONS = (".F90", ".f90", ".cc", ".cpp", ".c", ".h", ".hpp", ".py")


class GitHubAPIError(RuntimeError):
    """Raised when a GitHub REST API call fails unexpectedly."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class GitHubClient:
    """Minimal stdlib GitHub REST client with retries and zero proxy surprises."""

    def __init__(self, token: str | None) -> None:
        self.token = token.strip() if token else ""

    def request(
        self,
        method: str,
        path: str,
        *,
        accept: str = "application/vnd.github+json",
        payload: dict | None = None,
        allow_404: bool = False,
        raw_text: bool = False,
    ) -> object:
        url = path if path.startswith("http") else f"{API_BASE}{path}"
        headers = {
            "Accept": accept,
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "gribx-upstream-watch",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"

        last_err: Exception | None = None
        for attempt in range(3):
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    if raw_text:
                        return raw
                    return json.loads(raw) if raw else {}
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                if allow_404 and exc.code == 404:
                    return None
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    last_err = exc
                    continue
                raise GitHubAPIError(
                    f"HTTP {exc.code} on {method} {url}: {err_body[:300]}",
                    status_code=exc.code,
                ) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    last_err = exc
                    continue
                raise GitHubAPIError(f"Network error on {method} {url}: {exc}") from exc
        raise GitHubAPIError(f"Failed {method} {url}: {last_err}")

    def get_json(self, path: str, *, allow_404: bool = False) -> object:
        return self.request("GET", path, allow_404=allow_404)

    def get_text(self, path: str, *, allow_404: bool = False) -> str | None:
        res = self.request(
            "GET",
            path,
            accept="application/vnd.github.raw+json",
            allow_404=allow_404,
            raw_text=True,
        )
        return res if isinstance(res, str) else None

    def post_json(self, path: str, payload: dict) -> object:
        return self.request("POST", path, payload=payload)

    def fetch_url_text(self, url: str) -> str:
        """Fetch raw UTF-8 text from an external non-API URL with zero proxy env inheritance."""
        headers = {"User-Agent": "gribx-upstream-watch"}
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        last_err: Exception | None = None
        for attempt in range(3):
            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with opener.open(req, timeout=20) as resp:
                    return resp.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    last_err = exc
                    continue
                raise GitHubAPIError(
                    f"HTTP {exc.code} on GET {url}",
                    status_code=exc.code,
                ) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    last_err = exc
                    continue
                raise GitHubAPIError(f"Network error on GET {url}: {exc}") from exc
        raise GitHubAPIError(f"Failed GET {url}: {last_err}")


def parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_version_key(tag: str | None) -> tuple[str, tuple[int, ...]] | None:
    if not tag:
        return None
    t = tag.strip()
    m_sem = SEMVER_RE.match(t)
    if m_sem:
        nums = tuple(int(g) if g is not None else 0 for g in m_sem.groups())
        return ("ver", nums)
    m_oifs = OPENIFS_TAG_RE.match(t)
    if m_oifs:
        nums = tuple(int(g) if g is not None else 0 for g in m_oifs.groups())
        return ("openifs", nums)
    m_simple = SIMPLE_VER_RE.match(t)
    if m_simple:
        major = int(m_simple.group(1))
        minor = int(m_simple.group(2)) if m_simple.group(2) is not None else 0
        return ("ver", (major, minor, 0, 0))
    return None


def is_newer_version(candidate: str, baseline: str | None) -> bool:
    if not baseline:
        return True
    if candidate == baseline:
        return False
    ck = parse_version_key(candidate)
    bk = parse_version_key(baseline)
    if ck and bk and ck[0] == bk[0]:
        return ck[1] > bk[1]
    return candidate != baseline


def compile_patterns(patterns: list[str]) -> list[re.Pattern[str]]:
    return [re.compile(pat, re.IGNORECASE) for pat in patterns if pat]


def compile_keyword_patterns(keywords: list[str]) -> list[tuple[str, re.Pattern[str]]]:
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for kw in keywords:
        low = kw.lower()
        if low in ("bug", "fix"):
            pat = re.compile(
                rf"(?<![A-Za-z0-9_]){re.escape(kw)}(?:s|es|ed|ing)?(?![A-Za-z0-9_])", re.IGNORECASE
            )
        elif kw.endswith("-"):
            pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(kw)}", re.IGNORECASE)
        else:
            pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(kw)}(?![A-Za-z0-9_])", re.IGNORECASE)
        compiled.append((kw, pat))
    return compiled


def matches_any(text: str, patterns: list[re.Pattern[str]]) -> bool:
    return any(p.search(text) for p in patterns)


def match_keywords(title: str, keyword_pats: list[tuple[str, re.Pattern[str]]]) -> list[str]:
    return [kw for kw, pat in keyword_pats if pat.search(title)]


def is_noise(
    title: str,
    author: str | None,
    noise_pats: list[re.Pattern[str]],
    bot_authors: set[str],
) -> bool:
    if author and author.lower() in bot_authors:
        return True
    return matches_any(title, noise_pats)


def is_root_watch_path(wp: str) -> bool:
    return wp.strip() in ("", ".", "/")


def path_matches_watch(filename: str, watch_paths: list[str]) -> list[str]:
    matched: list[str] = []
    for wp in watch_paths:
        if is_root_watch_path(wp):
            if filename:
                matched.append(wp)
            continue
        norm = wp.rstrip("/")
        if filename == norm or filename.startswith(norm + "/"):
            matched.append(wp)
    return matched


def check_releases_and_tags(
    client: GitHubClient,
    cfg: dict,
    ignore_tag_pats: list[re.Pattern[str]],
) -> list[dict]:
    repo = cfg["repo"]
    branch = cfg["default_branch"]
    tag_pat = re.compile(cfg["tag_pattern"]) if cfg.get("tag_pattern") else None
    signals: list[dict] = []

    latest_rel = client.get_json(f"/repos/{repo}/releases/latest", allow_404=True)
    if isinstance(latest_rel, dict) and not latest_rel.get("draft") and not latest_rel.get("prerelease"):
        rel_tag = str(latest_rel.get("tag_name") or "").strip()
        if (
            rel_tag
            and not matches_any(rel_tag, ignore_tag_pats)
            and (tag_pat is None or tag_pat.match(rel_tag))
            and is_newer_version(rel_tag, cfg.get("baseline_release"))
            and is_newer_version(rel_tag, cfg.get("baseline_tag"))
        ):
            signals.append(
                {
                    "id": f"release:{rel_tag}",
                    "kind": "release",
                    "value": rel_tag,
                    "baseline": cfg.get("baseline_release"),
                    "url": latest_rel.get("html_url") or f"https://github.com/{repo}/releases/tag/{rel_tag}",
                    "date": (latest_rel.get("published_at") or "")[:10],
                }
            )

    refs = client.get_json(f"/repos/{repo}/git/matching-refs/tags", allow_404=True)
    if isinstance(refs, list):
        candidates: list[str] = []
        for entry in refs:
            ref_name = str(entry.get("ref") or "").removeprefix("refs/tags/")
            if not ref_name or matches_any(ref_name, ignore_tag_pats):
                continue
            if tag_pat is not None and not tag_pat.match(ref_name):
                continue
            if is_newer_version(ref_name, cfg.get("baseline_tag")):
                candidates.append(ref_name)
        if candidates:
            candidates.sort(
                key=lambda t: (parse_version_key(t)[1] if parse_version_key(t) else (0,), t),
                reverse=True,
            )
            best_tag = candidates[0]
            if not any(s["kind"] == "release" and s["value"] == best_tag for s in signals):
                signals.append(
                    {
                        "id": f"tag:{best_tag}",
                        "kind": "tag",
                        "value": best_tag,
                        "baseline": cfg.get("baseline_tag"),
                        "url": f"https://github.com/{repo}/releases/tag/{urllib.parse.quote(best_tag)}",
                        "date": "",
                    }
                )

    ver_file = cfg.get("version_file")
    if ver_file:
        encoded_path = urllib.parse.quote(str(ver_file))
        encoded_ref = urllib.parse.quote(branch)
        ver_raw = client.get_text(
            f"/repos/{repo}/contents/{encoded_path}?ref={encoded_ref}",
            allow_404=True,
        )
        if ver_raw is not None:
            current_ver = ver_raw.strip().splitlines()[0].strip() if ver_raw.strip() else ""
            base_ver = cfg.get("baseline_version_file")
            if current_ver and current_ver != base_ver:
                signals.append(
                    {
                        "id": f"version_file:{current_ver}",
                        "kind": "VERSION file",
                        "value": current_ver,
                        "baseline": base_ver,
                        "url": f"https://github.com/{repo}/blob/{encoded_ref}/{ver_file}",
                        "date": "",
                    }
                )

    branch_pattern = cfg.get("branch_pattern")
    if branch_pattern:
        branch_pat = re.compile(str(branch_pattern))
        baseline_branches = {str(b) for b in (cfg.get("baseline_branches") or [])}
        branches = client.get_json(f"/repos/{repo}/branches?per_page=100", allow_404=True)
        if isinstance(branches, list):
            new_branches = sorted(
                {
                    str(b.get("name") or "")
                    for b in branches
                    if isinstance(b, dict)
                    and str(b.get("name") or "")
                    and branch_pat.search(str(b.get("name") or ""))
                    and str(b.get("name") or "") not in baseline_branches
                }
            )
            for bname in new_branches:
                signals.append(
                    {
                        "id": f"branch:{bname}",
                        "kind": "branch",
                        "value": bname,
                        "baseline": ", ".join(sorted(baseline_branches)) if baseline_branches else None,
                        "url": f"https://github.com/{repo}/tree/{urllib.parse.quote(bname, safe='/')}",
                        "date": "",
                    }
                )

    return signals


def check_html_tarball_releases(
    client: GitHubClient,
    cfg: dict,
    ignore_tag_pats: list[re.Pattern[str]],
) -> list[dict]:
    release_url = str(cfg.get("release_url") or "")
    tarball_pattern = str(cfg.get("tarball_pattern") or "")
    if not release_url or not tarball_pattern:
        return []
    html = client.fetch_url_text(release_url)
    pat = re.compile(tarball_pattern)
    tag_pat = re.compile(cfg["tag_pattern"]) if cfg.get("tag_pattern") else None
    baseline_rel = cfg.get("baseline_release")
    baseline_tag = cfg.get("baseline_tag")

    candidates: list[str] = []
    for match in pat.finditer(html):
        ver = (match.group(1) if match.lastindex else match.group(0)).strip()
        if not ver or matches_any(ver, ignore_tag_pats):
            continue
        if tag_pat is not None and not tag_pat.match(ver):
            continue
        if is_newer_version(ver, baseline_rel) and is_newer_version(ver, baseline_tag):
            candidates.append(ver)

    if not candidates:
        return []
    unique_candidates = sorted(
        set(candidates),
        key=lambda t: (parse_version_key(t)[1] if parse_version_key(t) else (0,), t),
        reverse=True,
    )
    best = unique_candidates[0]
    return [
        {
            "id": f"release:{best}",
            "kind": "release",
            "value": best,
            "baseline": baseline_rel or baseline_tag,
            "url": release_url,
            "date": "",
        }
    ]


def check_key_path_commits(
    client: GitHubClient,
    cfg: dict,
    noise_pats: list[re.Pattern[str]],
    bot_authors: set[str],
) -> tuple[list[dict], dict]:
    repo = cfg["repo"]
    default_branch = cfg["default_branch"]
    watch_branches: list[str] = list(cfg.get("watch_branches") or [default_branch])
    branch_baselines: dict = dict(cfg.get("branch_baselines") or {})
    watch_paths: list[str] = list(cfg.get("watch_paths") or [])
    golden_exts = tuple(cfg.get("golden_extensions") or DEFAULT_GOLDEN_EXTENSIONS)
    if not watch_paths:
        return [], {"branch_deltas": {}, "changed_source_files": [], "watch_paths_hit": []}

    commits_by_key: dict[tuple[str, str], dict] = {}
    branch_deltas: dict[str, dict] = {}
    changed_source_files: set[str] = set()
    watch_paths_hit: set[str] = set()

    for branch in watch_branches:
        br_meta = branch_baselines.get(branch) or {}
        baseline_sha = br_meta.get("baseline_sha") if isinstance(br_meta, dict) else None
        baseline_date = br_meta.get("baseline_date") if isinstance(br_meta, dict) else None
        if not baseline_sha and branch == default_branch:
            baseline_sha = cfg.get("baseline_sha")
        if not baseline_date and branch == default_branch:
            baseline_date = cfg.get("baseline_date")
        baseline_dt = parse_iso_utc(baseline_date)

        touched_paths: list[str] = watch_paths
        branch_changed_files: set[str] = set()
        if baseline_sha:
            cmp_res = client.get_json(
                f"/repos/{repo}/compare/{urllib.parse.quote(baseline_sha, safe='')}...{urllib.parse.quote(branch, safe='')}",
                allow_404=True,
            )
            if isinstance(cmp_res, dict):
                ahead_by = int(cmp_res.get("ahead_by") or 0)
                status = str(cmp_res.get("status") or "")
                files = cmp_res.get("files")
                if status == "identical" or ahead_by == 0:
                    continue
                if isinstance(files, list) and ahead_by <= 250 and len(files) < 300:
                    matched_wp: set[str] = set()
                    for fobj in files:
                        fname = str(fobj.get("filename") or "")
                        hits = path_matches_watch(fname, watch_paths)
                        if hits:
                            matched_wp.update(hits)
                            watch_paths_hit.update(hits)
                            if fname.endswith(golden_exts):
                                changed_source_files.add(fname)
                                branch_changed_files.add(fname)
                    if not matched_wp:
                        continue
                    touched_paths = [wp for wp in watch_paths if wp in matched_wp]
                branch_deltas[branch] = {
                    "ahead_by": ahead_by,
                    "baseline_sha": str(baseline_sha)[:8],
                    "matched_source_files": len(branch_changed_files),
                }

        since_iso = None
        if baseline_dt is not None:
            since_iso = format_iso_utc(baseline_dt + timedelta(seconds=1))

        for wp in touched_paths:
            query = {
                "sha": branch,
                "per_page": "30",
            }
            if not is_root_watch_path(wp):
                query["path"] = wp
            if since_iso:
                query["since"] = since_iso
            qs = urllib.parse.urlencode(query)
            items = client.get_json(f"/repos/{repo}/commits?{qs}", allow_404=True)
            if not isinstance(items, list):
                continue
            display_wp = "." if is_root_watch_path(wp) else wp
            for item in items:
                sha = str(item.get("sha") or "")
                if not sha or sha == baseline_sha:
                    continue
                commit_info = item.get("commit") or {}
                msg_first = str(commit_info.get("message") or "").splitlines()[0].strip()
                author_login = (item.get("author") or {}).get("login")
                author_name = author_login or ((commit_info.get("author") or {}).get("name") or "")
                if is_noise(msg_first, author_login, noise_pats, bot_authors):
                    continue
                date_str = str(
                    (commit_info.get("committer") or commit_info.get("author") or {}).get("date") or ""
                )[:10]
                key = (branch, sha)
                if key not in commits_by_key:
                    commits_by_key[key] = {
                        "sha": sha,
                        "short_sha": sha[:8],
                        "branch": branch,
                        "title": msg_first,
                        "author": author_name,
                        "date": date_str,
                        "url": item.get("html_url") or f"https://github.com/{repo}/commit/{sha}",
                        "paths": [display_wp],
                    }
                elif display_wp not in commits_by_key[key]["paths"]:
                    commits_by_key[key]["paths"].append(display_wp)

    commits = list(commits_by_key.values())
    commits.sort(key=lambda c: (c["date"], c["sha"], c.get("branch", "")), reverse=True)
    drift = {
        "branch_deltas": branch_deltas,
        "changed_source_files": sorted(changed_source_files),
        "watch_paths_hit": sorted(watch_paths_hit),
    }
    return commits, drift


def has_bug_label(labels: list[dict]) -> list[str]:
    names = [str(lb.get("name") or "") for lb in labels]
    return [n for n in names if any(tok in n.lower() for tok in BUG_LABEL_TOKENS)]


def check_issues_and_prs(
    client: GitHubClient,
    cfg: dict,
    since_dt: datetime,
    noise_pats: list[re.Pattern[str]],
    keyword_pats: list[tuple[str, re.Pattern[str]]],
    bot_authors: set[str],
) -> tuple[list[dict], list[dict]]:
    repo = cfg["repo"]
    since_iso = format_iso_utc(since_dt)

    matched_issues: dict[int, dict] = {}
    for page in (1, 2):
        qs = urllib.parse.urlencode(
            {
                "state": "all",
                "sort": "updated",
                "direction": "desc",
                "since": since_iso,
                "per_page": "100",
                "page": str(page),
            }
        )
        items = client.get_json(f"/repos/{repo}/issues?{qs}", allow_404=True)
        if not isinstance(items, list) or not items:
            break
        for item in items:
            if "pull_request" in item:
                continue
            num = int(item["number"])
            title = str(item.get("title") or "").strip()
            author = (item.get("user") or {}).get("login")
            if is_noise(title, author, noise_pats, bot_authors):
                continue
            bug_labels = has_bug_label(item.get("labels") or [])
            kw_hits = match_keywords(title, keyword_pats)
            if not bug_labels and not kw_hits:
                continue
            matched_issues[num] = {
                "number": num,
                "title": title,
                "state": str(item.get("state") or "open"),
                "updated_at": str(item.get("updated_at") or "")[:10],
                "labels": bug_labels,
                "keywords": kw_hits,
                "url": item.get("html_url") or f"https://github.com/{repo}/issues/{num}",
            }
        if len(items) < 100:
            break

    matched_prs: dict[int, dict] = {}
    for page in (1, 2):
        qs = urllib.parse.urlencode(
            {
                "state": "all",
                "sort": "updated",
                "direction": "desc",
                "per_page": "100",
                "page": str(page),
            }
        )
        items = client.get_json(f"/repos/{repo}/pulls?{qs}", allow_404=True)
        if not isinstance(items, list) or not items:
            break
        stop_early = False
        for item in items:
            updated_dt = parse_iso_utc(item.get("updated_at"))
            if updated_dt is not None and updated_dt < since_dt:
                stop_early = True
                break
            if item.get("draft"):
                continue
            state = str(item.get("state") or "open")
            merged_dt = parse_iso_utc(item.get("merged_at"))
            is_merged = merged_dt is not None and merged_dt >= since_dt
            is_active_open = state == "open" and (updated_dt is not None and updated_dt >= since_dt)
            if not is_merged and not is_active_open:
                continue
            num = int(item["number"])
            title = str(item.get("title") or "").strip()
            author = (item.get("user") or {}).get("login")
            if is_noise(title, author, noise_pats, bot_authors):
                continue
            bug_labels = has_bug_label(item.get("labels") or [])
            kw_hits = match_keywords(title, keyword_pats)
            if not bug_labels and not kw_hits:
                continue
            matched_prs[num] = {
                "number": num,
                "title": title,
                "state": "merged" if is_merged else state,
                "merged": bool(is_merged),
                "updated_at": str(item.get("updated_at") or "")[:10],
                "labels": bug_labels,
                "keywords": kw_hits,
                "url": item.get("html_url") or f"https://github.com/{repo}/pull/{num}",
            }
        if stop_early or len(items) < 100:
            break

    issues_sorted = sorted(
        matched_issues.values(), key=lambda x: (x["updated_at"], x["number"]), reverse=True
    )
    prs_sorted = sorted(matched_prs.values(), key=lambda x: (x["updated_at"], x["number"]), reverse=True)
    return issues_sorted, prs_sorted


def inspect_repo(
    client: GitHubClient,
    cfg: dict,
    since_dt: datetime,
    default_noise: list[str],
    default_ignore_tags: list[str],
    bot_authors: set[str],
) -> dict:
    noise_pats = compile_patterns(default_noise + list(cfg.get("noise_patterns") or []))
    ignore_tag_pats = compile_patterns(default_ignore_tags + list(cfg.get("ignore_tag_patterns") or []))
    keyword_pats = compile_keyword_patterns(list(cfg.get("keywords") or []))
    source_type = str(cfg.get("source_type") or "github")

    if source_type == "html_tarball":
        releases = check_html_tarball_releases(client, cfg, ignore_tag_pats)
        commits: list[dict] = []
        issues: list[dict] = []
        prs: list[dict] = []
        drift = {"branch_deltas": {}, "changed_source_files": [], "watch_paths_hit": []}
    else:
        releases = check_releases_and_tags(client, cfg, ignore_tag_pats)
        commits, drift = check_key_path_commits(client, cfg, noise_pats, bot_authors)
        issues, prs = check_issues_and_prs(client, cfg, since_dt, noise_pats, keyword_pats, bot_authors)

    drift["tag_delta"] = [f"{s['kind']}:{s['value']}" for s in releases]
    has_updates = bool(releases or commits or issues or prs)
    return {
        "repo": cfg["repo"],
        "track": cfg.get("track", "gribx"),
        "source_type": source_type,
        "default_branch": cfg.get("default_branch", ""),
        "baseline_release": cfg.get("baseline_release"),
        "baseline_tag": cfg.get("baseline_tag"),
        "baseline_sha": cfg.get("baseline_sha"),
        "cross_track_note": cfg.get("cross_track_note"),
        "releases": releases,
        "commits": commits,
        "issues": issues,
        "prs": prs,
        "source_drift": drift,
        "has_updates": has_updates,
    }


def compute_digest(results: list[dict]) -> str:
    canonical = []
    for res in sorted(results, key=lambda r: r["repo"]):
        if not res["has_updates"]:
            continue
        drift = res.get("source_drift") or {}
        canonical.append(
            {
                "repo": res["repo"],
                "track": res["track"],
                "releases": sorted(s["id"] for s in res["releases"]),
                "commits": sorted(f"{c.get('branch', '')}:{c['sha']}" for c in res["commits"]),
                "changed_source_files": list(drift.get("changed_source_files") or []),
                "issues": sorted(i["number"] for i in res["issues"]),
                "prs": sorted(f"{p['number']}:{p['state']}" for p in res["prs"]),
            }
        )
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def render_source_drift_digest(track_active: list[dict]) -> list[str]:
    rows: list[str] = []
    for res in track_active:
        drift = res.get("source_drift") or {}
        releases = res.get("releases") or []
        changed_files: list[str] = list(drift.get("changed_source_files") or [])
        branch_deltas: dict = dict(drift.get("branch_deltas") or {})
        if not releases and not changed_files and not branch_deltas:
            continue

        ref_parts = [f"{s['kind']} `{s['value']}`" for s in releases[:3]]
        for bname, info in sorted(branch_deltas.items()):
            ahead = info.get("ahead_by", 0)
            ref_parts.append(f"`{bname}` (+{ahead} commits)")
        ref_summary = "; ".join(ref_parts) if ref_parts else "—"

        if changed_files:
            preview = ", ".join(f"`{f}`" for f in changed_files[:4])
            if len(changed_files) > 4:
                preview += f" (+{len(changed_files) - 4} more)"
        elif drift.get("watch_paths_hit"):
            preview = ", ".join(f"`{p}`" for p in drift["watch_paths_hit"][:3])
        else:
            preview = "Upstream release/tag bump"

        action = (
            "Regenerate Golden Reference fixtures if constants or formulas changed"
            if changed_files
            else "Review release notes / changelog for downstream parity"
        )
        rows.append(f"| `{res['repo']}` | {ref_summary} | {preview} | {action} |")

    if not rows:
        return []
    return [
        "#### Source-Drift Digest (Downstream Golden Fixtures)",
        "",
        "| Repository | Ref / Tag Delta | Affected Watch Paths & Source Files | Golden Action |",
        "|---|---|---|---|",
        *rows,
        "",
    ]


def render_repo_block(res: dict, track_badge: str) -> list[str]:
    lines: list[str] = [f"#### `{res['repo']}` {track_badge}"]
    if res.get("cross_track_note"):
        lines.append(f"> Note: {res['cross_track_note']}")

    if res["releases"]:
        lines.append("- **New Release / Tag / VERSION**:")
        for s in res["releases"][:MAX_DISPLAY_ITEMS]:
            base = f" (baseline: `{s['baseline']}`)" if s.get("baseline") else ""
            dt = f" — {s['date']}" if s.get("date") else ""
            lines.append(f"  - [{s['kind']}: `{s['value']}`]({s['url']}){base}{dt}")

    if res["commits"]:
        total_c = len(res["commits"])
        branches = sorted({str(c.get("branch") or res["default_branch"]) for c in res["commits"]})
        br_label = ", ".join(f"`{b}`" for b in branches)
        lines.append(f"- **Key-Path Commits ({br_label}, {total_c})**:")
        for c in res["commits"][:MAX_DISPLAY_ITEMS]:
            paths = ", ".join(f"`{p}`" for p in c["paths"][:2])
            if len(c["paths"]) > 2:
                paths += f" +{len(c['paths']) - 2}"
            br_prefix = f"[{c['branch']}] " if c.get("branch") and len(branches) > 1 else ""
            lines.append(
                f"  - [`{c['short_sha']}`]({c['url']}) {br_prefix}{c['title']} ({c['date']}, {paths})"
            )
        if total_c > MAX_DISPLAY_ITEMS:
            lines.append(f"  - *... and {total_c - MAX_DISPLAY_ITEMS} more key-path commits*")

    if res["issues"]:
        total_i = len(res["issues"])
        lines.append(f"- **Relevant Bug Issues ({total_i})**:")
        for it in res["issues"][:MAX_DISPLAY_ITEMS]:
            tags = it["labels"] or it["keywords"][:3]
            badge = f"[{', '.join(tags)}]" if tags else ""
            lines.append(
                f"  - [#{it['number']}]({it['url']}) ({it['state']}, {it['updated_at']}) {it['title']} {badge}".rstrip()
            )
        if total_i > MAX_DISPLAY_ITEMS:
            lines.append(f"  - *... and {total_i - MAX_DISPLAY_ITEMS} more issues*")

    if res["prs"]:
        total_p = len(res["prs"])
        lines.append(f"- **Relevant Fix PRs ({total_p})**:")
        for pr in res["prs"][:MAX_DISPLAY_ITEMS]:
            tags = pr["labels"] or pr["keywords"][:3]
            badge = f"[{', '.join(tags)}]" if tags else ""
            lines.append(
                f"  - [#{pr['number']}]({pr['url']}) ({pr['state']}, {pr['updated_at']}) {pr['title']} {badge}".rstrip()
            )
        if total_p > MAX_DISPLAY_ITEMS:
            lines.append(f"  - *... and {total_p - MAX_DISPLAY_ITEMS} more PRs*")

    lines.append("")
    return lines


def render_report(
    baseline: dict,
    results: list[dict],
    lookback_days: int,
    digest: str,
    assignee: str = "",
) -> str:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tracks: dict = baseline.get("tracks") or {}
    active = [r for r in results if r["has_updates"]]
    quiet = [r for r in results if not r["has_updates"]]

    lines: list[str] = [
        "## ECMWF Upstream Watch Report",
        "",
        f"- **Generated**: `{now_str}` | **Lookback window**: `{lookback_days}` days | **Checked repositories**: `{len(results)}` (`{len(active)}` with updates, `{len(quiet)}` quiet)",
        "",
        "### Overview",
        "",
        "| Track | Repository | Release / Tag | Key Commits | Bug Issues | Fix PRs |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in active:
        badge = (tracks.get(r["track"]) or {}).get("badge") or f"[{r['track']}]"
        lines.append(
            f"| `{badge}` | `{r['repo']}` | {len(r['releases'])} | {len(r['commits'])} | {len(r['issues'])} | {len(r['prs'])} |"
        )
    lines.append("")

    for track_id, track_meta in tracks.items():
        track_active = [r for r in active if r["track"] == track_id]
        if not track_active:
            continue
        lines.append(f"### {track_meta.get('title', track_id)}")
        if track_meta.get("description"):
            lines.append(f"*{track_meta['description']}*")
        lines.append("")
        for res in track_active:
            lines.extend(render_repo_block(res, track_meta.get("badge", f"[{track_id}]")))
        if track_id == "downstream-postproc":
            lines.extend(render_source_drift_digest(track_active))

    if quiet:
        quiet_str = ", ".join(
            f"`{r['repo']}` ({(tracks.get(r['track']) or {}).get('badge', r['track'])})" for r in quiet
        )
        lines.append(f"### Checked with No New Updates ({len(quiet)})")
        lines.append("")
        lines.append(quiet_str)
        lines.append("")

    repos_by_track: dict[str, list[str]] = {}
    for entry in baseline.get("repositories") or []:
        t_id = str(entry.get("track") or "gribx")
        repos_by_track.setdefault(t_id, []).append(f"`{entry['repo']}`")
    gribx_list = ", ".join(repos_by_track.get("gribx", [])) or "`ecmwf/eccodes`"
    postproc_list = ", ".join(repos_by_track.get("downstream-postproc", [])) or "`ecmwf-ifs/openifs`"

    lines.extend(
        [
            "### Manual Triage Checklist",
            "",
            f"- `[gribx]` Inspect {gribx_list} signals for GRIB1/GRIB2 template, CCSDS/J2K/NOAA, partial-jump, remote index, or definition table updates (`eccodes-sync.yml` if `definitions/grib2` changed).",
            f"- `[downstream-postproc]` Review {postproc_list} signals offline for the anonymized private downstream post-processing engine.",
            "- Refresh `.github/upstream-baseline.json` once upstream changes are evaluated or absorbed.",
            "",
        ]
    )
    clean_assignee = assignee.strip().lstrip("@")
    if clean_assignee:
        lines.extend([f"cc @{clean_assignee}", ""])
    lines.append(f"<!-- upstream-watch-digest:{digest} -->")
    return "\n".join(lines)


def ensure_label(client: GitHubClient, target_repo: str) -> None:
    encoded = urllib.parse.quote(WATCH_LABEL)
    existing = client.get_json(f"/repos/{target_repo}/labels/{encoded}", allow_404=True)
    if existing is None:
        try:
            client.post_json(
                f"/repos/{target_repo}/labels",
                {
                    "name": WATCH_LABEL,
                    "color": WATCH_LABEL_COLOR,
                    "description": WATCH_LABEL_DESC,
                },
            )
        except GitHubAPIError as exc:
            # Tolerate concurrent 422 "already_exists"
            if "422" not in str(exc):
                raise


def find_existing_watch_issue(client: GitHubClient, target_repo: str) -> dict | None:
    qs = urllib.parse.urlencode({"state": "open", "labels": WATCH_LABEL, "per_page": "20"})
    items = client.get_json(f"/repos/{target_repo}/issues?{qs}", allow_404=True)
    if not isinstance(items, list):
        return None
    for it in items:
        if "pull_request" not in it:
            return it
    return None


def issue_has_digest(client: GitHubClient, target_repo: str, issue: dict, marker: str) -> bool:
    if marker in str(issue.get("body") or ""):
        return True
    num = int(issue["number"])
    page = 1
    while True:
        qs = urllib.parse.urlencode({"per_page": "100", "page": str(page)})
        comments = client.get_json(f"/repos/{target_repo}/issues/{num}/comments?{qs}", allow_404=True)
        if not isinstance(comments, list) or not comments:
            break
        for c in comments:
            if marker in str(c.get("body") or ""):
                return True
        if len(comments) < 100:
            break
        page += 1
    return False


def write_step_summary(text: str) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    with open(summary_path, "a", encoding="utf-8") as fh:
        fh.write(text.rstrip() + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monthly ECMWF upstream watch script")
    parser.add_argument(
        "--baseline",
        default=".github/upstream-baseline.json",
        help="Path to upstream-baseline.json",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=35,
        help="Days to look back for bug issues and fix PRs (default: 35)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print Markdown report without creating or updating GitHub issues",
    )
    parser.add_argument(
        "--repo",
        action="append",
        dest="repos",
        help="Optional filter for specific upstream owner/name (repeatable)",
    )
    parser.add_argument(
        "--track",
        choices=("gribx", "downstream-postproc"),
        help="Optional filter for track id",
    )
    parser.add_argument(
        "--target-repo",
        default=os.environ.get("GITHUB_REPOSITORY", ""),
        help="Target GitHub repository owner/name for live issue creation",
    )
    parser.add_argument(
        "--assignee",
        default=os.environ.get("UPSTREAM_WATCH_ASSIGNEE", "").strip(),
        help="GitHub username to assign new watch issues and cc in notifications",
    )
    args = parser.parse_args(argv)
    if args.lookback_days < 1:
        parser.error("--lookback-days must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    baseline_path = Path(args.baseline)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    repos_cfg: list[dict] = list(baseline.get("repositories") or [])
    if args.repos:
        wanted = {r.strip().lower() for r in args.repos}
        repos_cfg = [c for c in repos_cfg if c["repo"].lower() in wanted]
    if args.track:
        repos_cfg = [c for c in repos_cfg if c.get("track") == args.track]
    if not repos_cfg:
        print("No repositories matched filter criteria.", file=sys.stderr)
        return 2

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    client = GitHubClient(token)
    since_dt = datetime.now(timezone.utc) - timedelta(days=args.lookback_days)
    default_noise = list(baseline.get("default_noise_patterns") or [])
    default_ignore_tags = list(baseline.get("default_ignore_tag_patterns") or [])
    bot_authors = {b.lower() for b in (baseline.get("default_bot_authors") or [])}

    results_by_idx: dict[int, dict] = {}
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=min(5, len(repos_cfg))) as pool:
        futs = {
            pool.submit(
                inspect_repo,
                client,
                cfg,
                since_dt,
                default_noise,
                default_ignore_tags,
                bot_authors,
            ): idx
            for idx, cfg in enumerate(repos_cfg)
        }
        for fut in as_completed(futs):
            idx = futs[fut]
            repo_name = repos_cfg[idx]["repo"]
            try:
                results_by_idx[idx] = fut.result()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{repo_name}: {exc}")

    if errors:
        for err in errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1

    results = [results_by_idx[i] for i in range(len(repos_cfg))]
    active = [r for r in results if r["has_updates"]]

    if not active:
        msg = f"No upstream updates across {len(results)} repositories (lookback={args.lookback_days}d)."
        print(msg)
        write_step_summary(f"### Upstream ECMWF Watch\n\n{msg}\n")
        return 0

    digest = compute_digest(results)
    marker = f"<!-- upstream-watch-digest:{digest} -->"
    assignee = (args.assignee or "").strip().lstrip("@")
    report = render_report(baseline, results, args.lookback_days, digest, assignee=assignee)

    if args.dry_run:
        print(report)
        write_step_summary(report)
        return 0

    target_repo = args.target_repo.strip()
    if not target_repo or "/" not in target_repo:
        print("Live mode requires --target-repo or GITHUB_REPOSITORY (owner/name).", file=sys.stderr)
        return 2
    if not client.token:
        print("Live mode requires GITHUB_TOKEN or GH_TOKEN.", file=sys.stderr)
        return 2

    ensure_label(client, target_repo)
    existing = find_existing_watch_issue(client, target_repo)
    if existing is None:
        ym = datetime.now(timezone.utc).strftime("%Y-%m")
        title = f"[Upstream Watch] ECMWF upstream updates & bug fixes ({ym})"
        issue_payload: dict[str, object] = {
            "title": title,
            "body": report,
            "labels": [WATCH_LABEL],
        }
        if assignee:
            issue_payload["assignees"] = [assignee]
        try:
            created = client.post_json(f"/repos/{target_repo}/issues", issue_payload)
        except GitHubAPIError as exc:
            if assignee and (exc.status_code == 422 or "HTTP 422" in str(exc)):
                print(
                    f"[WARN] Could not assign upstream watch issue to @{assignee} (HTTP 422); retrying without assignees.",
                    file=sys.stderr,
                )
                issue_payload.pop("assignees", None)
                created = client.post_json(f"/repos/{target_repo}/issues", issue_payload)
            else:
                raise
        issue_url = created.get("html_url") if isinstance(created, dict) else ""
        print(f"Created upstream watch issue: {issue_url} (digest={digest})")
        write_step_summary(f"Created [{title}]({issue_url}) (`digest={digest}`).\n\n{report}")
        return 0

    issue_num = int(existing["number"])
    issue_url = str(existing.get("html_url") or "")
    if issue_has_digest(client, target_repo, existing, marker):
        msg = f"Open issue #{issue_num} already contains digest {digest}; skipping duplicate comment."
        print(msg)
        write_step_summary(f"### Upstream ECMWF Watch\n\n{msg}\n")
        return 0

    comment = client.post_json(
        f"/repos/{target_repo}/issues/{issue_num}/comments",
        {"body": report},
    )
    comment_url = comment.get("html_url") if isinstance(comment, dict) else issue_url
    print(f"Appended update comment to issue #{issue_num}: {comment_url} (digest={digest})")
    write_step_summary(f"Updated [issue #{issue_num}]({comment_url}) (`digest={digest}`).\n\n{report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
