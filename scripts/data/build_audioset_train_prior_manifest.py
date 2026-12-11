"""Build an AudioSet val manifest sampled to match train label priors.

The class-balanced manifests are useful diagnostics, but they over-weight rare
AudioSet labels.  This helper instead estimates the label-occurrence prior from
AudioSet train.csv and samples validation clips in proportion to that prior.

Output format matches scripts.data.generate_aar_pairs:

    src_path,class
    /data/audioset/val/Speech/abc123.wav,Speech
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path


def read_class_map(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    mid_to_name: dict[str, str] = {}
    name_to_mid: dict[str, str] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            mid = row["mid"]
            name = row["display_name"]
            mid_to_name[mid] = name
            name_to_mid[name] = mid
    return mid_to_name, name_to_mid


def train_label_counts(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            for mid in row["positive_labels"].split(","):
                mid = mid.strip()
                if mid:
                    counts[mid] += 1
    return counts


def val_files_by_class(val_root: Path, name_to_mid: dict[str, str]) -> dict[str, list[Path]]:
    by_mid: dict[str, list[Path]] = {}
    for class_dir in sorted(p for p in val_root.iterdir() if p.is_dir()):
        mid = name_to_mid.get(class_dir.name)
        if mid is None:
            continue
        files = sorted(class_dir.glob("*.wav"))
        if files:
            by_mid[mid] = files
    return by_mid


def weighted_choice(rng: random.Random, mids: list[str], weights: list[int]) -> str:
    return rng.choices(mids, weights=weights, k=1)[0]


def sample_rows(
    *,
    rng: random.Random,
    limit: int,
    train_counts: Counter[str],
    mid_to_name: dict[str, str],
    val_by_mid: dict[str, list[Path]],
    container_val_root: str | None,
) -> list[dict[str, str]]:
    mids = [mid for mid, count in train_counts.items() if count > 0 and mid in val_by_mid]
    mids.sort(key=lambda m: (-train_counts[m], mid_to_name.get(m, m)))
    weights = [train_counts[mid] for mid in mids]

    # Per-class shuffled queues keep samples deterministic and avoid repeatedly
    # hitting the same few validation clips for frequent classes.
    queues: dict[str, list[Path]] = {}
    for mid, files in val_by_mid.items():
        shuffled = list(files)
        rng.shuffle(shuffled)
        queues[mid] = shuffled

    rows: list[dict[str, str]] = []
    used_yids: set[str] = set()
    attempts = 0
    max_attempts = max(limit * 200, 10000)

    while len(rows) < limit and attempts < max_attempts:
        attempts += 1
        mid = weighted_choice(rng, mids, weights)
        queue = queues[mid]
        if not queue:
            # Exhausted this class without finding a globally unused clip.
            continue

        path = queue.pop()
        yid = path.stem
        if yid in used_yids:
            continue
        used_yids.add(yid)

        if container_val_root:
            src_path = str(Path(container_val_root) / path.parent.name / path.name)
        else:
            src_path = str(path)
        rows.append({"src_path": src_path, "class": mid_to_name[mid]})

    if len(rows) < limit:
        raise RuntimeError(
            f"Could only sample {len(rows)} unique validation clips out of requested {limit}."
        )
    return rows


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["src_path", "class"])
        writer.writeheader()
        writer.writerows(rows)


def summarize(
    rows: list[dict[str, str]],
    train_counts: Counter[str],
    name_to_mid: dict[str, str],
    out_path: Path,
) -> None:
    class_counts = Counter(row["class"] for row in rows)
    total_train = sum(train_counts.values())
    summary = {
        "num_rows": len(rows),
        "num_classes": len(class_counts),
        "min_per_class": min(class_counts.values()) if class_counts else 0,
        "max_per_class": max(class_counts.values()) if class_counts else 0,
        "top_sampled_classes": class_counts.most_common(30),
        "top_train_prior_classes": [
            {
                "class": name,
                "count": train_counts[mid],
                "prob": train_counts[mid] / total_train,
            }
            for name, mid in sorted(
                name_to_mid.items(),
                key=lambda item: -train_counts[item[1]],
            )[:30]
            if train_counts[mid] > 0
        ],
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audioset_root", type=Path, default=Path("/data/audioset"))
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--container_val_root",
        default="/data/audioset/val",
        help="If set, rewrite host val paths to this container-visible root.",
    )
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()

    mid_to_name, name_to_mid = read_class_map(args.audioset_root / "class_labels_indices.csv")
    counts = train_label_counts(args.audioset_root / "train.csv")
    val_by_mid = val_files_by_class(args.audioset_root / "val", name_to_mid)

    rows = sample_rows(
        rng=random.Random(args.seed),
        limit=args.limit,
        train_counts=counts,
        mid_to_name=mid_to_name,
        val_by_mid=val_by_mid,
        container_val_root=args.container_val_root,
    )
    write_manifest(args.out, rows)

    summary_path = args.summary or args.out.with_suffix(".summary.json")
    summarize(rows, counts, name_to_mid, summary_path)
    print(f"[saved] {args.out} ({len(rows)} rows)")
    print(f"[summary] {summary_path}")


if __name__ == "__main__":
    main()
