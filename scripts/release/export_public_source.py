"""Export public runtime sources without modifying Git or the research workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile


ROOT = Path(__file__).resolve().parents[2]
ROOT_FILES = (
    "README.md", ".gitignore", ".dockerignore", "Dockerfile", "requirements.txt",
    "constraints-eval.txt",
)
OPTIONAL_FILES = ("LICENSE", "LICENCE", "NOTICE", "THIRD_PARTY_NOTICES.md")
SOURCE_TREES = {
    "LICENSES": {".txt"},
    "wnac": {".py"},
    "conf/aar": {".yml", ".md"},
    "conf/8.00kbps": {".yml"},
    "scripts/training": {".py"},
    "scripts/metrics": {".py"},
    "scripts/release": {".py"},
    "tests": {".py"},
}
EXPLICIT_FILES = (
    "assets/README.md",
    "assets/badges/audio-demo.svg",
    "assets/badges/source-code.svg",
    "assets/badges/models.svg",
    "assets/badges/paper.svg",
    "assets/badges/reproducibility.svg",
    "assets/badges/demo-source.svg",
    "assets/figures/wnac-overview.svg",
    "docs/REPRODUCIBILITY.md",
    "docs/evaluation/README.md",
    "docs/evaluation/audioset_val_527x10_seed0.csv",
    "conf/base.yml",
    "conf/4.60kbps/wavescale_11_1024_sat_token_budget.yml",
    "conf/2.60kbps/wavescale_5_1024_snac_token_budget.yml",
    "conf/2.60kbps/wavescale_5_512_snac44.yml",
    "scripts/__init__.py",
    "scripts/train.py", "scripts/train_aar.py",
    "scripts/eval.py", "scripts/eval_fad.py", "scripts/eval_visqol.py",
    "scripts/entropy.py", "scripts/fad.py", "scripts/kl.py",
    "scripts/get_eval_set.py",
    "scripts/aar_generate_evalset.py", "scripts/aar_eval_fad_isc_kl.py",
    "scripts/data/__init__.py", "scripts/data/export_eval_set.py",
    "scripts/data/generate_aar_pairs.py",
    "scripts/data/make_audio_manifest.py",
    "scripts/data/prepare_eval_manifest.py",
    "scripts/data/build_audioset_train_prior_manifest.py",
    "scripts/evaluation/__init__.py", "scripts/evaluation/codec.py",
    "scripts/evaluation/aar_audio.py", "scripts/evaluation/aar_offline_loss.py",
    "scripts/evaluation/summarize_aar_seeds.py",
    "scripts/evaluation/aar_latency.py", "scripts/evaluation/fad.py",
    "scripts/evaluation/official_aar_audio.py", "scripts/evaluation/visqol.py",
    "scripts/evaluation/codebook_entropy.py",
    "scripts/evaluation/reconstruct_external_codec.py",
    "scripts/evaluation/external_codebook_entropy.py",
    "scripts/evaluation/fad_torcheval_vggish.py",
    "scripts/analysis/__init__.py",
    "scripts/analysis/codec_stage_block_probe.py",
    "scripts/analysis/codec_stage_frequency_probe.py",
    "scripts/analysis/plot_stage0_importance.py",
    "scripts/analysis/plot_stage_block_importance.py",
    "scripts/utils/prepare_sat_reproduced.py",
    "scripts/launchers/train_aar.sh",
    "scripts/launchers/train.sh",
)
# A bounded signature check, not a guarantee that all sensitive text is detected.
SECRET_SIGNATURES = (
    re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{25,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{25,}\b"),
)


def check_source_path(root: Path, relative: Path) -> Path:
    """Reject symlinks, including directory components, rather than follow them."""
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid relative path: {relative}")
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Symlink excluded from public source: {relative}")
    if not current.is_file():
        raise FileNotFoundError(current)
    return current


def selected_paths(root: Path = ROOT) -> list[Path]:
    selected = {Path(name) for name in ROOT_FILES + EXPLICIT_FILES}
    for name in OPTIONAL_FILES:
        if (root / name).exists():
            selected.add(Path(name))
    for directory, suffixes in SOURCE_TREES.items():
        base = root / directory
        if base.is_symlink():
            raise ValueError(f"Symlink excluded from public source: {directory}")
        for path in base.rglob("*"):
            if path.suffix in suffixes and "__pycache__" not in path.parts:
                selected.add(path.relative_to(root))
    for path in selected:
        check_source_path(root, path)
    return sorted(selected)


def signature_hits(path: Path) -> list[int]:
    """Return line numbers only; never echo matched credentials."""
    return [
        number for number, line in enumerate(path.read_text().splitlines(), 1)
        if any(pattern.search(line) for pattern in SECRET_SIGNATURES)
    ]


def file_hashes(root: Path, paths: list[Path]) -> dict[str, str]:
    return {
        path.as_posix(): hashlib.sha256((root / path).read_bytes()).hexdigest()
        for path in paths
    }


def export_source(destination: Path, root: Path = ROOT) -> dict:
    destination = destination.absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Destination already exists; nothing replaced: {destination}")
    paths = selected_paths(root)
    hits = {str(path): signature_hits(root / path) for path in paths}
    hits = {path: lines for path, lines in hits.items() if lines}
    if hits:
        raise ValueError(f"Credential-like signatures detected (values redacted): {hits}")
    hashes = file_hashes(root, paths)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wnac-export-", dir=destination.parent) as work:
        stage = Path(work) / "WNAC"
        stage.mkdir()
        for path in paths:
            target = stage / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / path, target)
        if file_hashes(stage, paths) != hashes:
            raise RuntimeError("Export content differs from selected source files")
        os.rename(stage, destination)
    return {
        "destination": str(destination),
        "file_count": len(paths),
        "sha256": hashes,
        "license_file_present": (destination / "LICENSE").is_file()
            or (destination / "LICENCE").is_file(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/public_release/WNAC")
    args = parser.parse_args()
    record = export_source(args.out)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
