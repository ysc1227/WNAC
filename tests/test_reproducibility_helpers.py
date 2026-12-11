"""CPU-only checks for the paper selection and sampling-repeat aggregation."""

from collections import Counter
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.data.prepare_eval_manifest import DEFAULT_SELECTION, resolve_selection, write_manifest
from scripts.evaluation.summarize_aar_seeds import PROTOCOL_KEYS, summarize


class EvaluationManifestTests(unittest.TestCase):
    def test_fixed_selection_shape_and_portability(self):
        with DEFAULT_SELECTION.open(newline="") as handle:
            entries = list(csv.DictReader(handle))
        self.assertEqual(len(entries), 5270)
        counts = Counter(row["class"] for row in entries)
        self.assertEqual(len(counts), 527)
        self.assertEqual(set(counts.values()), {10})
        self.assertTrue(all(not Path(row["relative_path"]).is_absolute() for row in entries))
        with patch.object(Path, "is_file", return_value=True):
            rows = resolve_selection(DEFAULT_SELECTION, Path("/tmp/audio"))
            flat = resolve_selection(DEFAULT_SELECTION, Path("/tmp/audio"), "flat")
        self.assertEqual([r["class"] for r in rows], [r["class"] for r in entries])
        self.assertEqual(Path(flat[0]["src_path"]).parent, Path("/tmp/audio"))
        self.assertEqual(Path(rows[0]["src_path"]).name, Path(entries[0]["relative_path"]).name)

    def test_missing_audio_does_not_write_partial_manifest(self):
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "manifest.csv"
            with self.assertRaises(FileNotFoundError):
                write_manifest(DEFAULT_SELECTION, Path(work) / "no_audio", output)
            self.assertFalse(output.exists())

    def test_existing_manifest_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "manifest.csv"
            output.write_text("keep this\n")
            with self.assertRaises(FileExistsError):
                write_manifest(DEFAULT_SELECTION, Path(work), output)
            self.assertEqual(output.read_text(), "keep this\n")

    def test_rejects_path_escape(self):
        with DEFAULT_SELECTION.open(newline="") as handle:
            entries = list(csv.DictReader(handle))
        entries[0]["relative_path"] = "../escape.wav"
        with tempfile.TemporaryDirectory() as work:
            selection = Path(work) / "selection.csv"
            with selection.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["relative_path", "class"])
                writer.writeheader()
                writer.writerows(entries)
            with self.assertRaises(ValueError):
                resolve_selection(selection, Path(work))


class SamplingSummaryTests(unittest.TestCase):
    def records(self, work):
        paths = []
        for seed in (0, 1, 2):
            record = dict.fromkeys(PROTOCOL_KEYS, None)
            record.update(limit=5270, sampling_seed=seed, cfg=7, checkpoint_folder="same/latest",
                          fad={"FAD": 2.0 + seed},
                          isc_kl={"num_pairs": 5270, "inception_score_mean": 4.0 + seed,
                                  "kullback_leibler_divergence_softmax": 1.0 + seed,
                                  "kullback_leibler_divergence_sigmoid": 5.0 + seed})
            path = Path(work) / f"seed{seed}.json"
            path.write_text(json.dumps(record))
            paths.append(path)
        return paths

    def test_per_seed_mean_and_sample_sd(self):
        with tempfile.TemporaryDirectory() as work:
            rows = summarize(self.records(work))
        self.assertEqual(rows[0]["metric"], "FAD")
        self.assertEqual(rows[0]["mean"], 3.0)
        self.assertEqual(rows[0]["sample_sd"], 1.0)
        self.assertEqual(rows[0]["sampling_repeats"], 3)

    def test_duplicate_seeds_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            paths = self.records(work)
            with self.assertRaises(ValueError):
                summarize([paths[0], paths[0]])

    def test_skipped_fad_audio_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            paths = self.records(work)
            changed = json.loads(paths[-1].read_text())
            changed["fad"]["N_gen"] = 5269
            paths[-1].write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                summarize(paths)

    def test_mixed_protocol_and_incomplete_metrics_rejected(self):
        for key, value in (("cfg", 14), ("checkpoint_folder", "different/latest"),
                           ("reference_seed", 99)):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as work:
                paths = self.records(work)
                changed = json.loads(paths[-1].read_text())
                changed[key] = value
                paths[-1].write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    summarize(paths)
        with tempfile.TemporaryDirectory() as work:
            paths = self.records(work)
            changed = json.loads(paths[-1].read_text())
            changed["isc_kl"]["num_pairs"] = 1000
            paths[-1].write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                summarize(paths)


if __name__ == "__main__":
    unittest.main()
