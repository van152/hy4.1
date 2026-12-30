#!/usr/bin/env python3
"""Offline syntax check for Python sources (no third-party imports, no pycache)."""
import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASES = ("engine", "tracks", "scripts", "control", "deploy")

def main() -> int:
    files = []
    for base in BASES:
        path = ROOT / base
        if not path.exists():
            continue
        files.extend(sorted(p for p in path.rglob("*.py") if "__pycache__" not in p.parts))
    bad = 0
    for path in files:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            print(f"SyntaxError: {path.relative_to(ROOT)}:{exc.lineno}: {exc.msg}")
            bad += 1
    if bad:
        print(f"Python syntax FAILED: {bad}/{len(files)} files")
        return 1
    print(f"Python syntax OK: {len(files)} files")
    return 0

if __name__ == "__main__":
    sys.exit(main())
