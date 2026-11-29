# Memory budget for the print-script scripts (2026-11-29: a run with a 9k-glyph pool exhausted RAM
# and froze the machine). memlimit.py's repo-wide guard polls RSS against 40% of TOTAL RAM; it ignores
# what else is using memory (Claude's home is a tmpfs in RAM) and cannot stop native code at once.
# Here, on top of it:
#   budget()      min(SHARE x total RAM, MemAvailable - RESERVE_GB) at start, in bytes
#   check(...)    print a stage's estimated peak and stop BEFORE allocating if it exceeds the budget
#   backstop()    RLIMIT_DATA = budget + margin: oversized numpy/Rust allocations fail at once
#                 (MemoryError) instead of swapping; opt-in for the print-script processes only
# PRINT_SCRIPT_MEM_GB overrides the budget (GB) for one run.
import os
import resource
import sys

SHARE = .4
RESERVE_GB = 3.
MARGIN_GB = 1.
GB = 1024 ** 3


def _meminfo(field):
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith(field + ":"):
                return int(line.split()[1]) * 1024
    return 0


def budget():
    env = os.environ.get("PRINT_SCRIPT_MEM_GB")
    if env:
        return int(float(env) * GB)
    return int(min(SHARE * _meminfo("MemTotal"), _meminfo("MemAvailable") - RESERVE_GB * GB))


def check(stage, nbytes):
    """Print the estimate; exit with a message before allocating when it exceeds the budget."""
    b = budget()
    print(f"memory: {stage} needs about {nbytes / GB:.1f} GB (budget {b / GB:.1f} GB)", file=sys.stderr)
    if nbytes > b:
        sys.exit(f"memory: {stage} would exceed the budget ({nbytes / GB:.1f} > {b / GB:.1f} GB): lower "
                 f"pool_max or the zone grid (PRINT_SCRIPT_MEM_GB=<GB> overrides, with care)")


def backstop():
    """Hard cap on this process's data segment (heap and private anonymous maps)."""
    limit = budget() + int(MARGIN_GB * GB)
    soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_DATA, (limit, hard))
    return limit


def table_bytes(k, dtype_bytes=4):
    """Size of one K x K table."""
    return k * k * dtype_bytes
