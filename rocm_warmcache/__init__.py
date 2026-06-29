"""rocm-warmcache: ship MIOpen autotune results so consumer AMD GPUs skip the
multi-minute cold-start kernel search."""

__version__ = "0.1.0"

from . import bundle, paths  # noqa: F401
