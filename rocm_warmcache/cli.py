"""warmcache — ship MIOpen autotune results so consumer AMD GPUs skip the
multi-minute cold-start kernel search.

Subcommands:
  warmcache info                 show GPU arch, MIOpen version, what's cached
  warmcache capture -o B.tgz     snapshot current warm caches into a bundle
  warmcache install B.tgz        merge a bundle into your cache dirs
  warmcache replay WORKLOAD.py   run a workload to populate the autotune db, then
                                 (with --capture) snapshot it
"""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

from . import bundle, paths


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"


def cmd_info(args) -> int:
    st = paths.scan()
    print(f"GPU arch        : {st.gpu.arch or '(unknown)'}  "
          f"({'consumer' if st.gpu.is_consumer else 'datacenter/unknown'})")
    print(f"GPU name        : {st.gpu.name or '(unknown)'}")
    print(f"MIOpen version  : {st.miopen_ver or '(unknown)'}")
    print(f"find-db files   : {len(st.find_db_files)}  ({_human(st.find_db_bytes)})")
    for f in st.find_db_files:
        print(f"    {f}")
    print(f"perf/ukdb files : {len(st.perf_db_files)}")
    print(f"comgr objects   : {len(st.comgr_files)}  ({_human(st.comgr_bytes)})")
    if st.gpu.is_consumer and not st.has_find_db:
        print("\n  ! No find-db for this consumer GPU — cold workloads will pay the "
              "full MIOpen autotune. Install a bundle or run `warmcache replay`.")
    return 0


def cmd_capture(args) -> int:
    out = Path(args.out)
    m = bundle.capture(out, include_comgr=not args.no_comgr, note=args.note or "")
    print(f"Captured bundle -> {out}")
    print(f"  arch={m['arch']} miopen={m['miopen_version']} "
          f"find-db={_human(m['find_db_bytes'])} "
          f"comgr={_human(m['comgr_bytes'])} files={len(m['files'])}")
    return 0


def cmd_install(args) -> int:
    res = bundle.install(Path(args.bundle), merge=not args.overwrite, force=args.force)
    m = res["manifest"]
    print(f"Installed bundle: arch={m['arch']} miopen={m['miopen_version']}")
    for f in res["installed"]["find_db"]:
        print(f"  find-db: {f}")
    if res["installed"]["other"]:
        print(f"  + {len(res['installed']['other'])} cache objects")
    print("Done. Next cold run of these shapes should skip the autotune.")
    return 0


def cmd_replay(args) -> int:
    workload = Path(args.workload)
    if not workload.exists():
        print(f"workload not found: {workload}", file=sys.stderr)
        return 2
    print(f"Running workload to populate autotune db: {workload}")
    sys.argv = [str(workload)] + list(args.workload_args)
    try:
        runpy.run_path(str(workload), run_name="__main__")
    except SystemExit:
        pass
    if args.capture:
        out = Path(args.capture)
        m = bundle.capture(out, include_comgr=not args.no_comgr, note=args.note or "")
        print(f"Captured -> {out}  (find-db={_human(m['find_db_bytes'])})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="warmcache", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="show GPU/cache state").set_defaults(func=cmd_info)

    c = sub.add_parser("capture", help="snapshot warm caches into a bundle")
    c.add_argument("-o", "--out", required=True)
    c.add_argument("--no-comgr", action="store_true",
                   help="find-db + perf-db only (smallest bundle)")
    c.add_argument("--note", default="")
    c.set_defaults(func=cmd_capture)

    i = sub.add_parser("install", help="merge a bundle into your cache dirs")
    i.add_argument("bundle")
    i.add_argument("--overwrite", action="store_true",
                   help="replace find-db instead of merging entries")
    i.add_argument("--force", action="store_true",
                   help="ignore arch / MIOpen-version mismatch")
    i.set_defaults(func=cmd_install)

    r = sub.add_parser("replay", help="run a workload to populate the autotune db")
    r.add_argument("workload")
    r.add_argument("workload_args", nargs="*")
    r.add_argument("--capture", metavar="OUT.tgz",
                   help="capture a bundle after the workload finishes")
    r.add_argument("--no-comgr", action="store_true")
    r.add_argument("--note", default="")
    r.set_defaults(func=cmd_replay)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
