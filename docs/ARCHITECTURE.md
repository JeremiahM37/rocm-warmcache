# Architecture

## The problem, precisely

MIOpen selects a kernel for each conv/GEMM problem via one of several *find modes*. When it has
no cached answer for a problem, it performs a **find**: it instantiates candidate solvers,
compiles them, runs them, and records the fastest. That search — not the final compile — is the
multi-minute cost. AMD precomputes these searches on their hardware and ships the results as
**system find-databases** (`<arch>_<n>.HIP.fdb.txt`) inside the ROCm packages… but only for the
datacenter arches they sell (gfx908/90a/942/950). Consumer arches get nothing and must find from
scratch, writing results to a **user find-database** (`<arch>_<n>.HIP.*.ufdb.txt`) under
`$HOME/.config/miopen`.

`rocm-warmcache` distributes those user find-dbs so consumer users inherit each other's searches.

## The three cache tiers

```
$HOME/.config/miopen/<arch>_<n>.HIP.<build>.ufdb.txt   find-db   ~KB   text     <- the prize
$HOME/.cache/miopen/<build>/<arch>_<n>.ukdb            perf-db   ~KB   sqlite
$HOME/.cache/comgr/llvmcache-<hash>                    code obj  ~MB   binary
```

- **find-db** decides *which* kernel+config to use. Absent ⇒ exhaustive search (the 363 s).
- **perf-db (ukdb)** stores tuning parameters; overlaps with find-db in practice.
- **comgr** caches compiled code objects; absent ⇒ a few seconds of recompile, content-addressed
  so it self-heals quickly.

`warmcache` captures all three but treats the find-db as primary: the `--no-comgr` flag produces a
KB-scale bundle that still eliminates the search (the residual ~7 s comgr recompile is cheap and
machine-local).

## Keying and compatibility

A bundle is valid only for a matching `(arch, miopen_version)`:

- **arch** (`gfx1151`, `gfx1100`, …): different ISA ⇒ different kernels.
- **miopen_version** (e.g. `3.5.1.a5c657c866`): the find-db format and solver set are tied to the
  MIOpen build; the build hash appears in both the cache subdir and the find-db filename.

`install` refuses a mismatch unless `--force`. `info` prints the running arch + build so users can
pick the right bundle.

## Merge semantics (why crowd-sourcing works)

find-db lines are `"<problem-descriptor>=<solver>:<params>;…"`. They're independent records keyed
by problem descriptor. `install --merge` (default) unions incoming lines with the existing file,
newest tuning winning on key collisions. So:

- A user installs the community `wan22-gfx1151` bundle, then runs their own slightly different
  resolution. Their new autotune results append; nothing is lost.
- `warmcache capture` on that user now yields a *superset* bundle they can contribute back.

Over time, per-arch find-dbs converge toward covering the common shape space, and cold-start
becomes rare for everyone on that arch.

## Roadmap (depth ladder)

1. **v0.x — capture/install/merge + a seed bundle registry.** (this repo)
2. **Workload presets** — one-command warm-up for the popular ComfyUI graphs (Wan, Hunyuan, LTX,
   SDXL) so contributors generate comprehensive find-dbs without hand-listing shapes.
3. **CI tuning farm** — generate find-dbs for each consumer arch × ROCm release on real hardware,
   published as release assets.
4. **Upstream** — feed merged consumer find-dbs back to ROCm/MIOpen, and (the hard frontier) train
   the per-arch TunaNet heuristic models (`<arch>.tn.model`) AMD ships only for CDNA, so even
   *un-tuned* shapes get a good kernel without a full search.
