# Contributing

The most valuable contribution is **tuning data for hardware the maintainer can't test.** If you
have a consumer AMD GPU, you can help in ten minutes.

## Contribute a find-db bundle

```bash
pip install rocm-warmcache

# Option A: snapshot what your normal ComfyUI / PyTorch session already tuned
warmcache capture -o <arch>-<workload>.tgz --note "ComfyUI Wan2.2 720p, ROCm 7.13"

# Option B: generate from a known workload
warmcache replay scripts/bench_conv3d.py --capture <arch>-bench.tgz
```

Open a PR adding the `.tgz` under `bundles/` and an entry to `bundles/manifest.json`. Include the
`warmcache info` output in the PR description so we can confirm arch + MIOpen version.

**Never include anything but cache artifacts.** Bundles are MIOpen find-db / perf-db / comgr files
only — no models, no personal data. `warmcache capture` already restricts itself to those paths.

## Open validation tasks (high value)

- **Cross-machine portability test.** Take a bundle generated on one box and install it on a
  *different physical machine* with the same arch + MIOpen build. Report whether the cold autotune
  is skipped. This is the one load-bearing claim still marked "expected, not measured" in
  [`docs/EVIDENCE.md`](docs/EVIDENCE.md).
- **Other consumer arches.** Confirm the missing-find-db penalty and the warmcache fix on
  gfx1100/1101/1102 (RDNA3 discrete) and gfx1200/1201 (RDNA4).
- **MIOpen version sensitivity.** How badly does a find-db from build X degrade (or get rejected)
  on build Y? Informs how tight the version key must be.

## Dev setup

```bash
pip install -e .                       # or run via: python3 -m rocm_warmcache.cli
warmcache info
python3 -m unittest discover -s tests  # stdlib only — no GPU, no pytest, no deps
```

The test suite runs against **virtual hardware** (`tests/virtualhw.py`): it fabricates the
on-disk MIOpen/comgr layout for arbitrary arches + MIOpen builds in a temp `$HOME` and models the
autotune behavior (a problem is "warm" iff a find-db record exists). That lets CI exercise
detection, capture, install gating, find-db merge semantics, and cross-machine/multi-arch
transplant deterministically without any AMD GPU. Keep capture/install pure-stdlib (no torch
import) so the suite — and the tool — run in minimal environments; torch/rocminfo are used only
for opportunistic arch detection.
