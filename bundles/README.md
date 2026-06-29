# Bundles

Community MIOpen warm-cache bundles. Each is a `.tgz` produced by `warmcache capture`, keyed by
`(arch, miopen_version)`.

## Naming

```
<arch>-<workload>-<miopen_version>.tgz
e.g.  gfx1151-wan22-3.5.1.a5c657c866.tgz
```

## Install

```bash
warmcache install bundles/gfx1151-wan22-3.5.1.a5c657c866.tgz
```

`install` checks the bundle's arch + MIOpen version against your GPU and merges find-db entries
(pass `--force` to override the check, `--overwrite` to replace instead of merge).

## Size note

A find-db-only bundle (`warmcache capture --no-comgr`) is kilobytes and is all you need to skip the
autotune. Bundles that also embed the comgr code-object cache are megabytes and additionally skip
the residual recompile, at the cost of being more MIOpen-build-sensitive.

> Large binary bundles should be attached to GitHub Releases rather than committed to the repo;
> keep `git`-tracked bundles small (find-db-only).
