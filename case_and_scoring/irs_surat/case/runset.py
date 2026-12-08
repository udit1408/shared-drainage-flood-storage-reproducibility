"""Run-set selector for the IRS analysis tools (derived/warmstart_STATUS.md).

IRS_RUNSET unset (default): the published cold-start runs and output files, unchanged.
IRS_RUNSET=warm: the warm-start reruns (run_case.py --warm-start 1; folders <old name>_EXP-warm_<host>), and every
derived output (and every derived input written by an earlier step) gets the suffix _EXP-warm before its extension,
so the cold-start results are never overwritten.
"""

from __future__ import annotations

import os
from pathlib import Path

WARM = os.environ.get("IRS_RUNSET", "") == "warm"
TAG = "_EXP-warm" if WARM else ""
HOSTS = ("mac", "gpu-host-b", "gpu-host-c", "gpu-host-a")


def out(p) -> Path:
    """Derived file path for the active run set (p unchanged unless IRS_RUNSET=warm)."""
    p = Path(p)
    return p.with_name(p.stem + TAG + p.suffix) if WARM else p


def warm_folder(runs: Path, base: str, need: str = "summary.json") -> Path:
    """<runs>/<base>_EXP-warm_<host> for the first host that has <need>; the Mac name when none has it yet."""
    for h in HOSTS:
        p = runs / f"{base}_EXP-warm_{h}"
        if (p / need).exists():
            return p
    return runs / f"{base}_EXP-warm_{HOSTS[0]}"
