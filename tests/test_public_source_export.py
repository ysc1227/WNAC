"""Checks for the public-source selection and non-destructive exporter."""

from pathlib import Path
import tempfile
import unittest

from scripts.release.export_public_source import (
    ROOT, check_source_path, export_source, file_hashes, selected_paths,
    signature_hits,
)


class PublicSourceExportTests(unittest.TestCase):
    def test_selection_contains_runtime_and_seed_configs(self):
        selected = set(selected_paths())
        for name in (
            "wnac/model/aar.py", "scripts/training/aar.py",
            "scripts/evaluation/aar_audio.py", "scripts/metrics/fad.py",
            "conf/aar/wnac_1_blockwise_pivot005/seed0.yml",
            "conf/aar/wnac_1_blockwise_pivot005_balanced_ce_010.yml",
            "conf/8.00kbps/wavescale_21_1024_pivot005.yml",
            "conf/4.60kbps/wavescale_11_1024_sat_token_budget.yml",
            "conf/2.60kbps/wavescale_5_1024_snac_token_budget.yml",
            "LICENSE", "THIRD_PARTY_NOTICES.md",
            "constraints-eval.txt", "docs/REPRODUCIBILITY.md",
            "docs/evaluation/audioset_val_527x10_seed0.csv",
            "LICENSES/Apache-2.0.txt", "LICENSES/VAR-MIT.txt",
            "scripts/data/prepare_eval_manifest.py",
            "scripts/evaluation/summarize_aar_seeds.py",
            "assets/figures/wnac-overview.svg", "assets/badges/audio-demo.svg",
            "assets/badges/source-code.svg", "assets/badges/reproducibility.svg",
            "assets/badges/demo-source.svg", "assets/README.md",
        ):
            self.assertIn(Path(name), selected)

    def test_private_artifacts_and_machine_launchers_are_not_selected(self):
        for path in selected_paths():
            self.assertNotIn(path.parts[0], {
                ".git", ".env", ".aws", ".codex", ".agents", "paper",
                "runs", "results", "results_local", "samples", "third_party",
            })
            self.assertNotIn(path.parts[:2], {("scripts", "debug"), ("scripts", "paper")})
            self.assertNotIn("camera_ready", path.name)
            self.assertNotIn("mushra", path.as_posix().lower())
            self.assertNotEqual(path, Path("docker-compose.yml"))

    def test_export_is_byte_identical_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "WNAC"
            record = export_source(destination)
            paths = selected_paths()
            self.assertEqual(record["sha256"], file_hashes(ROOT, paths))
            self.assertEqual(record["sha256"], file_hashes(destination, paths))
            with self.assertRaises(FileExistsError):
                export_source(destination)
            self.assertEqual(record["sha256"], file_hashes(destination, paths))

    def test_symlinks_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "alias.py").symlink_to(ROOT / "wnac/model/aar.py")
            with self.assertRaises(ValueError):
                check_source_path(root, Path("alias.py"))
            with self.assertRaises(ValueError):
                check_source_path(root, Path("../outside.py"))

    def test_signature_scan_reports_no_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.txt"
            value = "ghp_" + "A" * 36
            path.write_text("normal text\n" + value + "\n")
            self.assertEqual(signature_hits(path), [2])


if __name__ == "__main__":
    unittest.main()
