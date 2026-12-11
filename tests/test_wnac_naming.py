"""WNAC naming, serialization, and archived-format compatibility checks."""

import pickle
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import yaml

import wnac
from wnac._compat import (
    LEGACY_CODEC_CLASS, LEGACY_FILE_CLASS, LEGACY_FILE_SUFFIX, LEGACY_PACKAGE,
    LEGACY_VERSION_KEY, encoded_files, normalize_config_keys,
    normalize_file_metadata, resolve_checkpoint_path,
)
from wnac.model import WNAC
from scripts.release.export_public_source import ROOT, selected_paths


class NamingTests(unittest.TestCase):
    def test_public_names_and_module(self):
        self.assertEqual(wnac.WNAC.__name__, "WNAC")
        self.assertEqual(wnac.WNACFile.__name__, "WNACFile")
        self.assertEqual(wnac.WNAC.__module__, "wnac.model.wnac")

    def test_historical_pickle_class_references(self):
        codec_ref = f"c{LEGACY_PACKAGE}.model.{LEGACY_PACKAGE}\n{LEGACY_CODEC_CLASS}\n."
        file_ref = f"c{LEGACY_PACKAGE}.model.base\n{LEGACY_FILE_CLASS}\n."
        self.assertIs(pickle.loads(codec_ref.encode()), wnac.WNAC)
        self.assertIs(pickle.loads(file_ref.encode()), wnac.WNACFile)

    def test_old_checkpoint_path_fallback_and_new_path_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / LEGACY_PACKAGE / "weights.pth"
            old.parent.mkdir(); old.touch()
            canonical = root / "wnac/weights.pth"
            self.assertEqual(resolve_checkpoint_path(canonical), old)
            canonical.parent.mkdir(); canonical.touch()
            self.assertEqual(resolve_checkpoint_path(canonical), canonical)

    def test_version_metadata_and_conflicts(self):
        self.assertEqual(normalize_file_metadata({LEGACY_VERSION_KEY: "1.0.0"}),
                         {"wnac_version": "1.0.0"})
        with self.assertRaises(ValueError):
            normalize_file_metadata({LEGACY_VERSION_KEY: "1.0.0", "wnac_version": "2.0.0"})

    def test_old_yaml_names_and_conflicts(self):
        old = LEGACY_CODEC_CLASS + ".sample_rate"
        self.assertEqual(normalize_config_keys({old: 44100}), {"WNAC.sample_rate": 44100})
        with self.assertRaises(ValueError):
            normalize_config_keys({old: 44100, "WNAC.sample_rate": 24000})

    def test_encoded_file_roundtrip_and_historical_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = wnac.WNACFile(
                codes=torch.zeros(1, 3, 6, dtype=torch.long), chunk_length=8,
                original_length=64, input_db=torch.tensor([-16.]), channels=1,
                sample_rate=44100, padding=True, wnac_version="1.0.0",
            )
            path = artifact.save(root / "audio.any")
            self.assertEqual(path.suffix, ".wnac")
            loaded = wnac.WNACFile.load(path)
            self.assertTrue(torch.equal(loaded.codes, artifact.codes))
            raw = np.load(path, allow_pickle=True)[()]
            self.assertNotIn(LEGACY_VERSION_KEY, raw["metadata"])
            raw["metadata"][LEGACY_VERSION_KEY] = raw["metadata"].pop("wnac_version")
            old_path = root / ("old_audio" + LEGACY_FILE_SUFFIX)
            with old_path.open("wb") as handle:
                np.save(handle, raw)
            old_loaded = wnac.WNACFile.load(old_path)
            self.assertTrue(torch.equal(old_loaded.codes, artifact.codes))
            self.assertEqual(set(encoded_files(root)), {path, old_path})

    def test_public_yaml_includes_are_complete(self):
        selected = set(selected_paths())
        for path in selected:
            if path.suffix != ".yml":
                continue
            config = yaml.safe_load((ROOT / path).read_text()) or {}
            for include in config.get("$include", []):
                self.assertIn(Path(include), selected, (path, include))
            self.assertFalse(any(LEGACY_CODEC_CLASS + "." in str(k) for k in config), path)

    def test_public_runtime_imports_use_only_current_name(self):
        import ast

        for path in selected_paths():
            if path.suffix != ".py":
                continue
            for node in ast.walk(ast.parse((ROOT / path).read_text())):
                if isinstance(node, ast.Import):
                    imports = [entry.name for entry in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    imports = [node.module]
                else:
                    continue
                self.assertFalse(any(name.split(".")[0] == LEGACY_PACKAGE for name in imports), path)

    def test_package_and_weights_roundtrip(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as directory:
                model = WNAC(
                    encoder_dim=4, encoder_rates=[2, 2], latent_dim=16,
                    decoder_dim=16, decoder_rates=[2, 2], codebook_size=16,
                    codebook_dim=2, scale_factor=[.5, 1.], use_wavescale=True,
                    rvq_frame_size=64,
                ).eval()
                audio = torch.randn(1, 1, 256)
                with torch.no_grad():
                    expected = model(audio, 44100)["audio"]
                model.save_to_folder(directory, extra_data={"tracker.pth": {"step": 7}}, package=True)
                self.assertTrue((Path(directory) / "wnac/package.pth").is_file())
                for package in (False, True):
                    loaded, extras = WNAC.load_from_folder(
                        directory, package=package, map_location="cpu", weights_only=False,
                    )
                    with torch.no_grad():
                        actual = loaded.eval()(audio, 44100)["audio"]
                    self.assertTrue(torch.equal(expected, actual))
                    self.assertEqual(extras["tracker.pth"]["step"], 7)
        finally:
            torch.set_num_threads(threads)


if __name__ == "__main__":
    unittest.main()
