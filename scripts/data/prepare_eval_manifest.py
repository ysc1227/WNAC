"""Resolve the fixed metadata-only AudioSet selection against local audio."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path, PurePosixPath


DEFAULT_SELECTION = Path(__file__).resolve().parents[2] / "docs/evaluation/audioset_val_527x10_seed0.csv"


def resolve_selection(selection: Path, audio_root: Path, layout: str = "class"):
    if layout not in {"class", "flat"}:
        raise ValueError(f"Unknown layout: {layout}")
    with selection.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"relative_path", "class"}.issubset(reader.fieldnames or []):
            raise ValueError("Selection requires relative_path and class columns")
        entries = list(reader)
    counts = Counter(row["class"] for row in entries)
    if len(entries) != 5270 or len(counts) != 527 or set(counts.values()) != {10}:
        raise ValueError("Expected 5,270 entries, 527 classes and ten entries per class")
    root = audio_root.expanduser().resolve()
    resolved = []
    missing = []
    for row in entries:
        relative = PurePosixPath(row["relative_path"])
        if relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 2:
            raise ValueError(f"Invalid class-relative path: {relative}")
        if relative.parts[0] != row["class"] or relative.suffix.lower() != ".wav":
            raise ValueError(f"Class/path mismatch: {relative}")
        path = root / (relative.name if layout == "flat" else Path(*relative.parts))
        if not path.is_file():
            missing.append(str(path))
        resolved.append({"src_path": str(path), "class": row["class"]})
    if missing:
        examples = "\n".join(missing[:5])
        raise FileNotFoundError(f"Missing audio for {len(missing)} selection entries; no manifest written:\n{examples}")
    return resolved


def write_manifest(selection: Path, audio_root: Path, output: Path, layout: str = "class"):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to replace existing manifest: {output}")
    rows = resolve_selection(selection, audio_root, layout)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["src_path", "class"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--layout", choices=["class", "flat"], default="class")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = write_manifest(args.selection, args.audio_root, args.output, args.layout)
    print(f"Wrote {count} entries to {args.output}; audio files were not modified")


if __name__ == "__main__":
    main()
