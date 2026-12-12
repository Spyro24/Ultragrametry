"""Small helpers that keep the pipeline inside the machine's memory.

SIFT on a 7 MP photo needs about 1.7 GB.  Running one pass per core is
faster but can use more memory than the machine has.  These helpers read
the free memory and lower the number of parallel workers before a stage
starts.  A single worker always runs, so a very small machine still makes
progress (slowly).
"""

from __future__ import annotations

import os


def available_bytes() -> int:
    """Free memory that new allocations can use, in bytes."""
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        size = int(os.sysconf("SC_PAGE_SIZE"))
        if pages > 0 and size > 0:
            return pages * size
    except (AttributeError, ValueError, OSError):
        pass
    # unknown platform: assume a small machine instead of risking an OOM
    return 8 * 1024**3


def limit_workers(requested: int, per_worker: int, fraction: float = 0.6,
                  reserve: int = 512 * 1024**2, fixed: int = 0) -> int:
    """How many workers of ``per_worker`` bytes fit in the free memory.

    ``fraction`` is the part of the free memory the stage may use,
    ``reserve`` is kept free for the interpreter and other stages, and
    ``fixed`` is memory the stage needs once, outside the workers.
    """
    requested = max(1, int(requested))
    if requested == 1:
        return 1
    budget = max(0, int(available_bytes() * float(fraction)) - int(reserve)
                 - max(0, int(fixed)))
    fit = max(1, budget // max(1, int(per_worker)))
    return max(1, min(requested, int(fit)))
