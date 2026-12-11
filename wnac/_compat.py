"""Read checkpoints and encoded files saved before the WNAC package rename.

New modules, configuration keys, checkpoints, and encoded files use WNAC names.
Historical names are confined here; archived model files need not be modified.
"""

from pathlib import Path
import sys
import zipfile


LEGACY_PACKAGE = "emac"
LEGACY_CODEC_CLASS = "EMAC"
LEGACY_FILE_CLASS = "EMACFile"
LEGACY_FILE_SUFFIX = ".emac"
LEGACY_VERSION_KEY = "emac_version"


def register_legacy_imports():
    """Resolve historical pickle module names to the canonical implementation."""
    if __name__ != "wnac._compat":
        return
    root = sys.modules.get("wnac")
    if root is None:
        return
    for name, module in list(sys.modules.items()):
        if name == "wnac" or name.startswith("wnac."):
            sys.modules.setdefault(LEGACY_PACKAGE + name[4:], module)
    module = sys.modules["wnac.model.wnac"]
    sys.modules.setdefault(LEGACY_PACKAGE + ".model." + LEGACY_PACKAGE, module)
    for target in (root, root.model, module):
        setattr(target, LEGACY_CODEC_CLASS, root.WNAC)
    for target in (root, root.model, sys.modules["wnac.model.base"]):
        setattr(target, LEGACY_FILE_CLASS, root.WNACFile)


def resolve_checkpoint_path(path):
    """Prefer a canonical path, falling back to an existing archived directory."""
    path = Path(path)
    if path.exists():
        return path
    parts = list(path.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "wnac":
            alternative = Path(*parts[:index], LEGACY_PACKAGE, *parts[index + 1:])
            if alternative.exists():
                return alternative
    return path


def checkpoint_package_name(path, canonical_name):
    """Select an old resource group only when the new group is absent."""
    if canonical_name != "WNAC" or not zipfile.is_zipfile(path):
        return canonical_name
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
    for name in (canonical_name, LEGACY_CODEC_CLASS):
        if any(member.endswith(f"/{name}/{name}.pth") for member in names):
            return name
    return canonical_name


def load_codec_from_folder(cls, folder, package=True, strict=False, **kwargs):
    """Match BaseModel's folder protocol while accepting the archived layout."""
    import torch

    directory = resolve_checkpoint_path(Path(folder) / cls.__name__.lower())
    path = directory / ("package.pth" if package else "weights.pth")
    model = cls.load(path, strict=strict)
    extras = {
        path.name: torch.load(path, **kwargs)
        for path in directory.glob("*")
        if path.is_file() and path.name not in {"package.pth", "weights.pth"}
    }
    return model, extras


def normalize_file_metadata(metadata):
    metadata = dict(metadata)
    old_version = metadata.pop(LEGACY_VERSION_KEY, None)
    if old_version is not None:
        if metadata.get("wnac_version", old_version) != old_version:
            raise ValueError("Conflicting encoded-file version fields")
        metadata.setdefault("wnac_version", old_version)
    return metadata


def encoded_files(path):
    path = Path(path)
    suffixes = {".wnac", LEGACY_FILE_SUFFIX}
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in suffixes)
    return [path] if path.is_file() and path.suffix in suffixes else []


def normalize_config_keys(args):
    """Accept old YAML keys without advertising a second training interface."""
    result = dict(args)
    for key in list(result):
        if not isinstance(key, str):
            continue
        canonical = key.replace(LEGACY_CODEC_CLASS + ".", "WNAC.")
        if canonical != key:
            if canonical in result and result[canonical] != result[key]:
                raise ValueError(f"Conflicting configuration keys: {key}, {canonical}")
            result[canonical] = result.pop(key)
    return result
