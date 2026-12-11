"""Summarize per-repeat AAR metrics without pooling generated audio."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


METRIC_KEYS = {
    "ISc": "inception_score_mean",
    "KL_sm": "kullback_leibler_divergence_softmax",
    "KL_sg": "kullback_leibler_divergence_sigmoid",
}
PROTOCOL_KEYS = (
    "limit", "manifest_seed", "reference_seed", "reference_duration",
    "target_duration", "excerpt_duration", "chunk_position_weight",
    "chunk_prev_condition_weight", "fad_final_relu",
)
ADDITIONAL_PROTOCOL_KEYS = (
    "checkpoint_folder", "manifest_sha256", "cfg", "top_k", "top_p",
    "temperature", "cnn14_sample_rate", "isc_splits",
)


def summarize(paths: list[Path]):
    records = [json.loads(path.read_text()) for path in paths]
    if not records:
        raise ValueError("At least one metrics file is required")
    seeds = [r["sampling_seed"] for r in records]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Sampling seeds must be distinct; do not repeat a metrics file")
    for key in PROTOCOL_KEYS:
        if any(key not in r for r in records):
            raise ValueError(f"Missing protocol metadata: {key}")
        if any(r[key] != records[0][key] for r in records[1:]):
            raise ValueError(f"Protocol differs across repeats: {key}")
    for key in ADDITIONAL_PROTOCOL_KEYS:
        if any(key in r for r in records):
            if any(key not in r for r in records):
                raise ValueError(f"Missing protocol metadata in some repeats: {key}")
            if any(r[key] != records[0][key] for r in records[1:]):
                raise ValueError(f"Protocol differs across repeats: {key}")
    pairs = [r["isc_kl"]["num_pairs"] for r in records]
    if len(set(pairs)) != 1 or any(n != r["limit"] for n, r in zip(pairs, records)):
        raise ValueError("Every repeat must evaluate its complete, equally sized manifest")
    for record, count in zip(records, pairs):
        for key in ("N_real", "N_gen"):
            if key in record["fad"] and record["fad"][key] != count:
                raise ValueError(f"FAD skipped audio or used a different set: {key}")
    rows = []
    for metric in ("FAD", *METRIC_KEYS):
        values = [
            float(r["fad"]["FAD"] if metric == "FAD" else r["isc_kl"][METRIC_KEYS[metric]])
            for r in records
        ]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite {metric}")
        row = {"metric": metric}
        row.update({f"sampling_seed_{seed}": value for seed, value in zip(seeds, values)})
        row.update(mean=statistics.mean(values),
                   sample_sd=statistics.stdev(values) if len(values) > 1 else "",
                   sampling_repeats=len(values), pairs_per_repeat=pairs[0])
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['metric']}: mean={row['mean']:.6f}, sampling SD={row['sample_sd']}")
    print("Sampling SD does not measure variation across independently trained models.")


if __name__ == "__main__":
    main()
