#!/usr/bin/env python3
"""Verify SHA-256 integrity of all tracked code files and optionally run engine CPU unit tests."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "MANIFEST_SHA256.txt"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest() -> int:
    if not MANIFEST.is_file():
        print("FAIL: MANIFEST_SHA256.txt not found", file=sys.stderr)
        return 1
    checked = 0
    errors = 0
    for line in MANIFEST.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        target = ROOT / rel
        if not target.is_file():
            print(f"MISSING: {rel}", file=sys.stderr)
            errors += 1
            continue
        actual = sha256_file(target)
        if actual != expected:
            print(f"MISMATCH: {rel} (expected {expected[:12]}, got {actual[:12]})", file=sys.stderr)
            errors += 1
        checked += 1
    if errors:
        print(f"FAIL: {errors} integrity error(s) out of {checked} files.", file=sys.stderr)
        return 1
    print(f"PASS: SHA-256 verified for {checked} files.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tests", action="store_true", help="Run engine CPU pytest suite after manifest verification.")
    args = parser.parse_args()
    rc = check_manifest()
    if rc != 0:
        return rc
    if args.run_tests:
        env_cmd = [sys.executable, "-m", "pytest", "-q", str(ROOT / "engine" / "tests")]
        print("Running:", " ".join(env_cmd))
        return subprocess.call(env_cmd, cwd=str(ROOT / "engine"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
