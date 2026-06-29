# rocm-warmcache

**Ship MIOpen autotune results so consumer AMD GPUs skip the multi-minute cold-start kernel search.**

On AMD GPUs, the first time MIOpen sees a new convolution/GEMM problem shape it runs an
*exhaustive autotune* — compiling and benchmarking dozens of candidate kernels to find the
fastest. AMD ships precomputed autotune databases (**find-dbs**) for their datacenter cards
(gfx908/90a/942/950) so those users never pay for the search. **Every consumer GPU — RDNA3/4,
Strix Halo APUs, every Radeon RX — ships with no find-db and autotunes from scratch.**

The result is the single most-felt AMD performance complaint: *"the first run takes forever,"*
*"it recompiles every time,"* *"performance is unpredictable."* It hits Stable Diffusion / ComfyUI,
video models (Wan, HunyuanVideo, LTX), training — anything with shape variety.

The fix is almost absurdly cheap to distribute, because **the expensive search produces a tiny
text file.**

## The measurement that started this

Measured on a Strix Halo **gfx1151** (Radeon 8060S), `torch 2.11.0+rocm7.13`, on a video-VAE-like
Conv3d stack (one cold decode shape set):

| state | wall time | what's present |
|---|---:|---|
| **cold** (no find-db) | **363.3 s** | MIOpen runs the full autotune search |
| **warm** (find-db present) | **7.0 s** | MIOpen compiles only the known-winning kernels |

That ~**50× difference comes from a 1.5 KB find-db** (`gfx1151_20.HIP.*.ufdb.txt`). It is plain
text, per-architecture, and — crucially — **mergeable**: each line maps a problem to its winning
solver, so many users' results aggregate into one comprehensive database.

We confirmed the find-db is the sole lever by controlled elimination:

- Wipe `~/.cache/miopen` (perf-db) **and** `~/.cache/comgr` (13 MB compiled-binary cache): still ~7 s.
  → those are **not** the bottleneck.
- Wipe the 1.5 KB find-db in `~/.config/miopen`: back to **363 s**.
  → the find-db **is** the bottleneck.
- Copy the find-db into a **fresh, different `$HOME`**: **7 s** again.
  → the artifact is **path-independent and transplantable** — i.e. shippable.

Full numbers and methodology: [`docs/EVIDENCE.md`](docs/EVIDENCE.md).

## What this gives you

```bash
pip install rocm-warmcache        # pure-stdlib; no torch dependency for capture/install

warmcache info                    # detect arch, MIOpen version, what's cached
warmcache install wan22-gfx1151.tgz   # drop in a community find-db -> cold runs skip the autotune
```

…and to contribute your own tuning back:

```bash
# run any workload to populate the autotune db, then snapshot it
warmcache replay scripts/bench_conv3d.py --capture wan22-gfx1151.tgz
# or capture whatever your normal ComfyUI/PyTorch session already tuned
warmcache capture -o my-workload-gfx1151.tgz
```

Bundles are keyed by `(arch, miopen_version)`. `install` **merges** find-db entries by default
(union, newest tuning wins) rather than clobbering, and refuses a cross-arch / cross-version
bundle unless you pass `--force`.

## Why this is the high-leverage project

- **Every consumer AMD GPU**, not one arch — the missing-find-db gap is universal across the
  non-CDNA line.
- **Framework-agnostic** — it's a ROCm-runtime artifact; ComfyUI, raw PyTorch, vLLM all benefit.
- **No kernel authoring for v1** — it's tuning *data* + a thin tool. (The ambitious follow-on —
  generating TunaNet heuristic models for consumer arches and upstreaming to MIOpen — is the
  "whatever it takes" path.)
- **Crowd-sourceable** — KB-sized, mergeable text. It's effectively `git` for ROCm kernel tuning.

## What this is *not*

It does not patch ROCm, replace MIOpen, or touch the kernel driver. It works **with** the stack
AMD ships: it captures, distributes, and installs the autotune artifacts the consumer-GPU path
otherwise forces every user to regenerate alone. It is not a translation layer and has nothing to
do with DirectML/ZLUDA/Vulkan (those are Windows concerns; this targets native Linux ROCm).

## Status

`v0.1.0` — early. Proven end-to-end on gfx1151. Seeking validation on other consumer arches
(gfx1100/1101/1102, gfx1200/1201) and a true cross-machine (second physical box, same arch +
ROCm) portability confirmation. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

MIT
