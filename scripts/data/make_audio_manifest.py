"""Create a simple src_path manifest for AAR generation/evaluation."""

import argparse
import csv
from pathlib import Path


def iter_audio_files(root: Path, exts: set[str]):
    if root.is_file() and root.suffix.lower() in exts:
        yield root
        return
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in exts:
            yield path


def main():
    parser = argparse.ArgumentParser(description="Write a CSV manifest with a src_path column.")
    parser.add_argument("--input", nargs="+", required=True, help="Audio files or directories.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--ext",
        nargs="*",
        default=[".wav", ".flac", ".mp3", ".ogg"],
        help="Extensions to include.",
    )
    args = parser.parse_args()

    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in args.ext}
    paths = []
    for item in args.input:
        paths.extend(iter_audio_files(Path(item), exts))

    paths = sorted(dict.fromkeys(paths), key=lambda p: str(p))
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit(f"No audio files found under: {args.input}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["src_path"])
        writer.writeheader()
        for path in paths:
            writer.writerow({"src_path": str(path)})

    print(f"[make_audio_manifest] wrote {len(paths)} rows to {output}")


if __name__ == "__main__":
    main()
