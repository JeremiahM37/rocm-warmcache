"""Resolve ROCm/MIOpen/comgr cache locations and identify the running GPU arch.

The expensive-to-generate, cheap-to-ship artifact is the MIOpen *find database*
(``*.ufdb.txt`` / ``*.fdb``). On a machine with no find-db for its arch, MIOpen
runs an exhaustive autotune (compile + benchmark dozens of candidate solvers per
problem) the first time it sees each problem shape. Measured on gfx1151: ~363 s
for one video-VAE decode shape set. With the find-db present that drops to ~7 s.
AMD ships find-dbs only for datacenter arches (gfx908/90a/942/950); every
consumer GPU autotunes from scratch.

Three cache tiers, in order of value-to-size:
  1. find-db    (~KB, text)   -> skips the autotune SEARCH. The big win.
  2. perf/ukdb  (~KB, sqlite) -> records winning solver configs.
  3. comgr      (~MB, binary) -> compiled code objects; skips the residual compile.
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


def _home() -> Path:
    return Path(os.environ.get("HOME", os.path.expanduser("~")))


def find_db_dir() -> Path:
    """MIOpen user find-db / perf-db directory.

    Honors MIOPEN_USER_DB_PATH; otherwise MIOpen has historically used either
    ``$HOME/.config/miopen`` or ``$HOME/.cache/miopen`` depending on build. We
    return the configured/likely write location; callers should also scan the
    fallbacks via :func:`all_miopen_dirs`.
    """
    env = os.environ.get("MIOPEN_USER_DB_PATH")
    if env:
        return Path(env)
    cfg = _home() / ".config" / "miopen"
    if cfg.exists():
        return cfg
    return _home() / ".cache" / "miopen"


def all_miopen_dirs() -> list[Path]:
    dirs = []
    env = os.environ.get("MIOPEN_USER_DB_PATH")
    if env:
        dirs.append(Path(env))
    dirs.append(_home() / ".config" / "miopen")
    dirs.append(_home() / ".cache" / "miopen")
    # de-dup, preserve order
    seen, out = set(), []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def comgr_cache_dir() -> Path:
    """comgr LLVM code-object cache (compiled kernels)."""
    return _home() / ".cache" / "comgr"


@dataclass
class GpuInfo:
    arch: str | None  # e.g. "gfx1151"
    name: str | None  # e.g. "Radeon 8060S Graphics"
    is_consumer: bool


# Datacenter (CDNA) arches AMD ships tuned find-dbs for. Everything else is
# "consumer" and is the target audience for this project.
_DATACENTER = {"gfx908", "gfx90a", "gfx942", "gfx950"}


def detect_gpu() -> GpuInfo:
    """Best-effort arch detection. Tries torch first (no extra deps), then
    rocminfo. Returns arch=None if nothing is found."""
    arch = name = None
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            raw = getattr(props, "gcnArchName", "") or ""
            m = re.match(r"(gfx[0-9a-f]+)", raw)
            if m:
                arch = m.group(1)
    except Exception:
        pass
    if arch is None:
        try:
            out = subprocess.run(
                ["rocminfo"], capture_output=True, text=True, timeout=15
            ).stdout
            m = re.search(r"Name:\s+(gfx[0-9a-f]+)", out)
            if m:
                arch = m.group(1)
        except Exception:
            pass
    is_consumer = bool(arch) and arch not in _DATACENTER
    return GpuInfo(arch=arch, name=name, is_consumer=is_consumer)


def miopen_version() -> str | None:
    """The MIOpen build hash embedded in cache subdir / find-db filenames
    (e.g. ``3.5.1.a5c657c866``). Find-dbs are only valid for a matching build."""
    for d in all_miopen_dirs():
        if d.exists():
            for child in d.iterdir():
                # cache layout: <dir>/<ver>/gfx...ukdb  OR  find-db filename
                m = re.search(r"(\d+\.\d+\.\d+\.[0-9a-f]+)", child.name)
                if m:
                    return m.group(1)
    return None


@dataclass
class CacheState:
    gpu: GpuInfo
    miopen_ver: str | None
    find_db_files: list[Path] = field(default_factory=list)
    perf_db_files: list[Path] = field(default_factory=list)
    comgr_files: list[Path] = field(default_factory=list)

    @property
    def find_db_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.find_db_files if f.exists())

    @property
    def comgr_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.comgr_files if f.exists())

    @property
    def has_find_db(self) -> bool:
        return len(self.find_db_files) > 0


def scan() -> CacheState:
    gpu = detect_gpu()
    st = CacheState(gpu=gpu, miopen_ver=miopen_version())
    for d in all_miopen_dirs():
        if not d.exists():
            continue
        for f in d.rglob("*"):
            if not f.is_file():
                continue
            n = f.name
            if n.endswith(".fdb.txt") or n.endswith(".ufdb.txt") or n.endswith(".fdb"):
                st.find_db_files.append(f)
            elif n.endswith(".ukdb") or n.endswith(".udb") or n.endswith(".kdb"):
                st.perf_db_files.append(f)
    cdir = comgr_cache_dir()
    if cdir.exists():
        st.comgr_files = [f for f in cdir.rglob("*") if f.is_file()]
    return st
