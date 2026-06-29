"""Virtual-hardware harness for testing rocm-warmcache without a real AMD GPU.

A :class:`VirtualMachine` materializes the exact on-disk MIOpen/comgr cache
layout a real ROCm box has — keyed by a fake ``arch`` and ``miopen_version`` —
inside a temp ``$HOME``. It also models MIOpen's behavior abstractly: a problem
shape is "warm" (no autotune) iff a find-db record for it exists, else "cold"
(would pay the multi-minute search). This lets us simulate many GPUs, transplant
bundles between them, and assert the tool flips cold→warm — all in CI, deterministically.
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

from rocm_warmcache import paths


def _ver_underscore(ver: str) -> str:
    # cache subdir uses dots (3.5.1.abc); find-db filename uses underscores
    return ver.replace(".", "_")


@dataclass
class VirtualMachine:
    """A fake ROCm machine: its own $HOME, arch, MIOpen build, and tuned problems."""

    root: Path
    arch: str = "gfx1151"
    name: str = "Virtual Radeon"
    miopen_version: str = "3.5.1.deadbeef"
    tuned_problems: list[str] = field(default_factory=list)
    comgr_objects: int = 0

    def __post_init__(self):
        self.home = Path(self.root)
        self.home.mkdir(parents=True, exist_ok=True)

    # ---- on-disk layout ---------------------------------------------------
    @property
    def find_db_path(self) -> Path:
        fn = f"{self.arch}_20.HIP.{_ver_underscore(self.miopen_version)}.ufdb.txt"
        return self.home / ".config" / "miopen" / fn

    @property
    def perf_db_path(self) -> Path:
        return (self.home / ".cache" / "miopen" / self.miopen_version
                / f"{self.arch}_20.ukdb")

    @property
    def comgr_dir(self) -> Path:
        return self.home / ".cache" / "comgr"

    def materialize(self) -> "VirtualMachine":
        """Write the cache files implied by the current state."""
        if self.tuned_problems:
            self.find_db_path.parent.mkdir(parents=True, exist_ok=True)
            self.find_db_path.write_text(self._find_db_text(self.tuned_problems))
            # MIOpen also drops a .time sidecar
            self.find_db_path.with_suffix(".txt.time").write_text("1700000000")
            self.perf_db_path.parent.mkdir(parents=True, exist_ok=True)
            self.perf_db_path.write_bytes(b"SQLite format 3\x00" + b"\x00" * 64)
        for i in range(self.comgr_objects):
            self.comgr_dir.mkdir(parents=True, exist_ok=True)
            (self.comgr_dir / f"llvmcache-{self.arch}{i:032x}").write_bytes(
                os.urandom(256)
            )
        if self.comgr_objects:
            (self.comgr_dir / "llvmcache.timestamp").write_text("0")
        return self

    @staticmethod
    def _find_db_text(problems: list[str]) -> str:
        # realistic-ish "problem=solver:params" lines
        lines = [f"{p}=ConvHipImplicitGemmFwd:64,128,32,solver_id;" for p in problems]
        return "\n".join(lines) + "\n"

    # ---- behavior model ---------------------------------------------------
    def warm_problems(self) -> set[str]:
        """Which problem shapes this machine can run WITHOUT an autotune."""
        if not self.find_db_path.exists():
            return set()
        warm = set()
        for ln in self.find_db_path.read_text().splitlines():
            if "=" in ln:
                warm.add(ln.split("=", 1)[0].strip())
        return warm

    def is_cold_for(self, problem: str) -> bool:
        return problem not in self.warm_problems()

    # ---- context: "boot" this machine (HOME + detected GPU) ---------------
    @contextlib.contextmanager
    def booted(self):
        """Make this VM the 'current' machine: redirect $HOME and GPU detection
        so paths/bundle operate against it, as if running on this hardware."""
        gpu = paths.GpuInfo(
            arch=self.arch,
            name=self.name,
            is_consumer=self.arch not in paths._DATACENTER,
        )
        env = {k: v for k, v in os.environ.items()
               if k not in ("MIOPEN_USER_DB_PATH", "MIOPEN_CACHE_DIR")}
        env["HOME"] = str(self.home)
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch.object(paths, "detect_gpu", return_value=gpu):
            yield self
