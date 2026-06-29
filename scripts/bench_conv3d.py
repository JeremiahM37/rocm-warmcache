#!/usr/bin/env python3
"""Reproduce the MIOpen cold-autotune penalty on a video-VAE-like Conv3d stack,
and measure warm-vs-cold. This is the workload used to prove the rocm-warmcache
thesis on gfx1151 (Radeon 8060S): ~363 s cold (no find-db) vs ~7 s warm.

Usage:
    python3 bench_conv3d.py                 # bench current cache state
    warmcache replay bench_conv3d.py --capture mybundle.tgz

Set WARMCACHE_SHAPES=small for a quick (<10s even cold) smoke test.
"""
import os
import time

import torch
import torch.nn as nn

DEV = "cuda"

# (label, (N,C,T,H,W), in_ch, out_ch) — mimics a 3D-VAE decode: high channel
# counts at the mid/upsample stages are what trigger the long autotune.
FULL = [
    ("latent-in", (1, 16, 21, 64, 64), 16, 512),
    ("mid-512", (1, 512, 21, 64, 64), 512, 512),
    ("up1-256", (1, 256, 21, 128, 128), 256, 256),
    ("up2-128", (1, 128, 21, 256, 256), 128, 128),
    ("rgb-out", (1, 128, 21, 256, 256), 128, 3),
]
SMALL = [
    ("small-a", (1, 16, 9, 64, 64), 16, 64),
    ("small-b", (1, 64, 9, 64, 64), 64, 64),
]


def bench(label, shape, cin, cout, ksize=(3, 3, 3)):
    conv = nn.Conv3d(cin, cout, ksize, padding=1).to(DEV).eval()
    x = torch.randn(*shape, device=DEV)
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        conv(x)
    torch.cuda.synchronize()
    first = time.time() - t0
    t1 = time.time()
    with torch.no_grad():
        conv(x)
    torch.cuda.synchronize()
    second = time.time() - t1
    print(f"  {label:12s} in={cin:>3} out={cout:>3} shape={tuple(shape)}  "
          f"FIRST={first:8.3f}s  SECOND={second:.4f}s")
    return first


def main():
    shapes = SMALL if os.environ.get("WARMCACHE_SHAPES") == "small" else FULL
    print(f"torch {torch.__version__}  hip {getattr(torch.version, 'hip', None)}")
    print(f"device: {torch.cuda.get_device_name(0)}")
    # exclude one-time context init from the kernel-cache timing
    _ = torch.randn(256, 256, device=DEV) @ torch.randn(256, 256, device=DEV)
    torch.cuda.synchronize()
    total = 0.0
    for name, shape, cin, cout in shapes:
        total += bench(name, shape, cin, cout)
    print(f"  --> total cold-compile/autotune wall time: {total:.2f}s")


if __name__ == "__main__":
    main()
