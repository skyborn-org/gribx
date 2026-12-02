#!/usr/bin/env python3
"""Fetch upstream ecmwf/eccodes definitions/ into RAM ($TMPDIR) and compile the gribx binary registry."""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

sys.dont_write_bytecode = True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="2.50.0", help="ecmwf/eccodes git tag (default: 2.50.0)")
    parser.add_argument("--out", default=None, help="Output .bin.zst path")
    parser.add_argument("--tarball", default=None, help="Optional local eccodes tarball")
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out_path = (
        pathlib.Path(args.out)
        if args.out
        else repo_root / "rust" / "gribx-registry" / "assets" / "eccodes-defs.bin.zst"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_base = pathlib.Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
    stage_dir = tmp_base / f"eccodes_fetch_{os.getpid()}"
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        if args.tarball:
            tar_path = pathlib.Path(args.tarball)
        else:
            url = f"https://github.com/ecmwf/eccodes/archive/refs/tags/{args.tag}.tar.gz"
            tar_path = stage_dir / f"eccodes-{args.tag}.tar.gz"
            print(f"[update_eccodes_defs] Downloading {url} -> {tar_path}")
            req = urllib.request.Request(url, headers={"User-Agent": "gribx-defc/0.1"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tar_path, "wb") as dst:
                shutil.copyfileobj(resp, dst)

        prefix = f"eccodes-{args.tag}/definitions/"
        defs_root = stage_dir / f"eccodes-{args.tag}" / "definitions"
        extracted = 0
        print(f"[update_eccodes_defs] Extracting definitions/ from {tar_path}")
        with tarfile.open(tar_path, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.name.startswith(prefix)]
            for m in members:
                target = (stage_dir / m.name).resolve()
                if not str(target).startswith(str(stage_dir.resolve())):
                    raise RuntimeError(f"Unsafe tar path: {m.name}")
                tf.extract(m, path=stage_dir, set_attrs=False)
                extracted += 1

        if not defs_root.is_dir():
            raise RuntimeError(f"Definitions directory not found at {defs_root} (extracted={extracted})")
        print(f"[update_eccodes_defs] Extracted {extracted} entries into {defs_root}")

        cmd = [
            "cargo",
            "run",
            "--release",
            "-p",
            "gribx-defc",
            "--bin",
            "eccodes-defc",
            "--",
            "--defs",
            str(defs_root),
            "--out",
            str(out_path),
            "--eccodes-version",
            args.tag,
            "--stats",
        ]
        print("[update_eccodes_defs] Running:", " ".join(cmd))
        subprocess.run(cmd, cwd=str(repo_root), check=True)
        return 0
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
