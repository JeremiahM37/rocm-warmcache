# Evidence

All measurements on a single Strix Halo system, captured 2026-06-29.

- **GPU:** AMD Radeon 8060S (gfx1151), unified memory (2 GB VRAM + ~61.7 GB GTT)
- **Stack:** `torch 2.11.0+rocm7.13.0a20260425`, hip `7.13.26162`, MIOpen build `3.5.1.a5c657c866`
- **Path:** native Linux ROCm (no `HSA_OVERRIDE_GFX_VERSION`, no DirectML/ZLUDA/Vulkan)
- **Workload:** [`scripts/bench_conv3d.py`](../scripts/bench_conv3d.py) — a 3D-VAE-decode-like
  Conv3d stack (high channel counts at the mid/upsample stages, which is what triggers the long
  autotune). One "cold decode" = first execution of each of 5 problem shapes.

## 1. The penalty is real and large

True cold — all MIOpen + comgr state wiped (`~/.cache/miopen`, `~/.cache/comgr`,
`~/.config/miopen`):

```
latent-in  in= 16 out=512 (1,16,21,64,64)     FIRST=  5.090s  SECOND=0.0153s
mid-512    in=512 out=512 (1,512,21,64,64)     FIRST= 99.265s  SECOND=1.0188s
up1-256    in=256 out=256 (1,256,21,128,128)   FIRST=106.648s  SECOND=0.9528s
up2-128    in=128 out=128 (1,128,21,256,256)   FIRST=117.058s  SECOND=0.9641s
rgb-out    in=128 out=  3 (1,128,21,256,256)   FIRST= 35.280s  SECOND=0.4129s
--> total cold wall time: 363.34s
```

Warm (find-db present):

```
--> total wall time: 7.0s   (FIRST calls 0.07–2.6s; SECOND calls unchanged)
```

The `SECOND` call within a process is always fast (~1 s) — so this is **not** raw compute. The
`FIRST`-call cost is one-time autotune/compile, and it recurs for every previously-unseen shape.

## 2. Isolating which cache matters (controlled elimination)

MIOpen/ROCm keep three separate on-disk artifacts:

| artifact | location | size (this workload) | role |
|---|---|---:|---|
| **find-db** | `~/.config/miopen/gfx1151_20.HIP.*.ufdb.txt` | **1.5 KB** | autotune *result*: winning solver per problem |
| perf/ukdb | `~/.cache/miopen/<ver>/gfx1151_20.ukdb` | 24 KB | sqlite perf-db |
| comgr | `~/.cache/comgr/llvmcache-*` | 6–13 MB | compiled LLVM code objects |

Elimination runs:

| caches wiped before run | result | conclusion |
|---|---:|---|
| `~/.cache/miopen` only | 7 s | perf-db not the bottleneck |
| `~/.cache/miopen` + `~/.cache/comgr` | 7 s | comgr not the bottleneck either |
| + `~/.config/miopen` (the find-db) | **363 s** | **find-db is the bottleneck** |

The decisive pair is the last two rows: removing 13 MB of compiled binaries changed nothing;
removing a 1.5 KB text file restored the full 6-minute penalty.

## 3. The artifact is transplantable (portability)

Copy the warm find-db + caches from `/root` into a **fresh, empty `$HOME`** at a different
absolute path, then run:

```
--> total wall time: 7.07s
```

A pristine environment that would otherwise autotune for 363 s skips straight to 7 s using the
copied artifacts. This establishes path-independence — the precondition for distributing bundles.

**Still open:** a true cross-*physical-machine* test (same arch + MIOpen build, different box).
The find-db is keyed by `(arch, miopen_version)` and its contents are problem→solver records with
no machine-specific paths, and the comgr cache is content-addressed — so cross-machine portability
is expected, but it is asserted, not yet measured. Tracked in CONTRIBUTING.

## 4. Corroborating upstream reports

- ComfyUI #12672 — "WAN 2.2 i2v: second run 4–5× slower on AMD (ROCm)."
- ROCm #6008 — same per-shape JIT/recompile penalty reproduced on gfx1201.
- pytorch #146998 — Conv3d VAE (Hunyuan/Mochi) slow first-run on ROCm.
- The missing `gfx1151_20.HIP.fdb.txt` (system find-db) warning is emitted by stock MIOpen on
  every gfx1151 launch — AMD ships this file only for gfx908/90a/942/950.
