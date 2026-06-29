"""Capture / install warm-cache bundles.

A bundle is a tarball keyed by ``(arch, miopen_version)`` containing the MIOpen
find-db (and optionally the perf-db + comgr code-object cache). Find-dbs are
plain text and *mergeable*: each line maps a problem config to a winning solver,
so installing a bundle unions its entries into the user's find-db rather than
clobbering it. That makes the format crowd-sourcing-friendly — many users'
autotune results aggregate into one comprehensive per-arch database.
"""
from __future__ import annotations

import json
import tarfile
import time
from dataclasses import asdict
from pathlib import Path

from . import paths


def _rel_to_home(p: Path) -> str:
    home = Path(paths._home())
    try:
        return str(p.relative_to(home))
    except ValueError:
        # outside HOME (e.g. MIOPEN_USER_DB_PATH elsewhere) — store by basename
        return p.name


def capture(out_path: Path, include_comgr: bool = True, note: str = "") -> dict:
    """Snapshot the current warm caches into ``out_path`` (a .tgz) plus a
    sidecar manifest. Returns the manifest dict."""
    st = paths.scan()
    if not st.has_find_db:
        raise RuntimeError(
            "No MIOpen find-db found to capture. Run a representative workload "
            "first (see `warmcache replay`) so the autotune results exist."
        )
    members: list[Path] = list(st.find_db_files) + list(st.perf_db_files)
    if include_comgr:
        members += st.comgr_files

    manifest = {
        "schema": 1,
        "arch": st.gpu.arch,
        "gpu_name": st.gpu.name,
        "miopen_version": st.miopen_ver,
        "created_unix": int(time.time()),
        "note": note,
        "find_db_bytes": st.find_db_bytes,
        "comgr_bytes": st.comgr_bytes if include_comgr else 0,
        "includes_comgr": include_comgr,
        "files": [_rel_to_home(m) for m in members],
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tar:
        for m in members:
            tar.add(m, arcname=_rel_to_home(m))
        # embed manifest inside the tar as well
        import io

        data = json.dumps(manifest, indent=2).encode()
        info = tarfile.TarInfo("warmcache-manifest.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    out_path.with_suffix(out_path.suffix + ".json").write_text(
        json.dumps(manifest, indent=2)
    )
    return manifest


def read_manifest(bundle_path: Path) -> dict:
    with tarfile.open(bundle_path, "r:gz") as tar:
        try:
            f = tar.extractfile("warmcache-manifest.json")
        except KeyError:
            f = None
        if f is None:
            raise RuntimeError(
                f"{bundle_path} is not a warmcache bundle "
                "(no warmcache-manifest.json)"
            )
        return json.loads(f.read().decode())


def _merge_find_db(existing: Path, incoming_text: str) -> None:
    """Union find-db lines. Each non-empty line is a problem->solver record;
    later duplicates of the same problem key are kept (newer tuning wins)."""
    lines: dict[str, str] = {}

    def key(line: str) -> str:
        # MIOpen find-db lines are "problem_descriptor=solver:params;..."
        return line.split("=", 1)[0].strip()

    if existing.exists():
        for ln in existing.read_text().splitlines():
            if ln.strip():
                lines[key(ln)] = ln
    for ln in incoming_text.splitlines():
        if ln.strip():
            lines[key(ln)] = ln
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_text("\n".join(lines.values()) + "\n")


def install(bundle_path: Path, merge: bool = True, force: bool = False) -> dict:
    """Install a bundle into the current user's cache dirs.

    Safety: refuses to install a bundle whose arch/miopen_version don't match the
    running GPU unless ``force=True`` — a find-db from a different arch or MIOpen
    build is useless at best and could mask real problems."""
    manifest = read_manifest(bundle_path)
    st = paths.scan()
    if not force:
        if st.gpu.arch and manifest.get("arch") and st.gpu.arch != manifest["arch"]:
            raise RuntimeError(
                f"arch mismatch: bundle is {manifest['arch']}, GPU is "
                f"{st.gpu.arch}. Re-run with force=True to override."
            )
        if (
            st.miopen_ver
            and manifest.get("miopen_version")
            and st.miopen_ver != manifest["miopen_version"]
        ):
            raise RuntimeError(
                f"MIOpen version mismatch: bundle {manifest['miopen_version']} "
                f"vs installed {st.miopen_ver}. Find-dbs are build-specific. "
                f"Re-run with force=True to override."
            )

    home = Path(paths._home())
    installed = {"find_db": [], "other": []}
    with tarfile.open(bundle_path, "r:gz") as tar:
        for member in tar.getmembers():
            if member.name == "warmcache-manifest.json":
                continue
            target = home / member.name
            is_find_db = member.name.endswith((".fdb.txt", ".ufdb.txt", ".fdb"))
            if is_find_db and merge and target.exists():
                f = tar.extractfile(member)
                _merge_find_db(target, f.read().decode())
                installed["find_db"].append(member.name + " (merged)")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                f = tar.extractfile(member)
                if f is not None:
                    target.write_bytes(f.read())
                (installed["find_db"] if is_find_db else installed["other"]).append(
                    member.name
                )
    return {"manifest": manifest, "installed": installed}
