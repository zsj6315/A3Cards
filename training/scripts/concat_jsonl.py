"""Concatenate JSONL shards into a single file (data generation runs in parallel)."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("inputs", nargs="+")
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for item in args.inputs:
            with Path(item).open("r", encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    handle.write(line if line.endswith("\n") else f"{line}\n")
                    written += 1
    print(f"[concat] wrote {written} lines to {out}")


if __name__ == "__main__":
    main()
