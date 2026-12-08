"""Pin the FloodAstra+ engine to the R1.5 release worktree (tag R1.5) before any `floodastra` import.

The shared venv (~/.venvs/floodastra-plus) has an editable install of ~/Documents/FloodAstraPlus
(the development tree). This case pins the tagged release instead (ADR-0003/0004):
FLOODASTRA_SRC overrides the path, e.g. on the DGX.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENGINE_SRC = Path(os.environ.get("FLOODASTRA_SRC", str(Path.home() / "Documents/FloodAstraPlus-R1.5/src")))
if ENGINE_SRC.is_dir() and str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))
