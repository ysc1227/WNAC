from pathlib import Path
import inspect

import argbind
import torch
from audiotools import ml

import wnac
from wnac._compat import resolve_checkpoint_path
from wnac.model.aar import AAR

from .audio_utils import _check_checksum, _linear_overlap_add, _get_checkpoint_url, seed_everything
# from .wandb import CustomWandbTracker
from .lr_control import filter_params, lr_wd_annealing
from .snac_adapter import try_load_official_snac


WNAC = wnac.model.WNAC
Accelerator = ml.Accelerator

__MODEL_LATEST_TAGS__ = {
    ("44khz", "8kbps"): "0.0.1",
    ("24khz", "8kbps"): "0.0.4",
    ("16khz", "8kbps"): "0.0.5",
    ("44khz", "16kbps"): "1.0.0",
}

__MODEL_URLS__ = {
    (
        "44khz",
        "0.0.1",
        "8kbps",
    ): "https://github.com/descriptinc/descript-audio-codec/releases/download/0.0.1/weights.pth",
    (
        "24khz",
        "0.0.4",
        "8kbps",
    ): "https://github.com/descriptinc/descript-audio-codec/releases/download/0.0.4/weights_24khz.pth",
    (
        "16khz",
        "0.0.5",
        "8kbps",
    ): "https://github.com/descriptinc/descript-audio-codec/releases/download/0.0.5/weights_16khz.pth",
    (
        "44khz",
        "1.0.0",
        "16kbps",
    ): "https://github.com/descriptinc/descript-audio-codec/releases/download/1.0.0/weights_44khz_16kbps.pth",
}


def _as_float_list(values):
    if values is None:
        return None
    if torch.is_tensor(values):
        values = values.detach().cpu().tolist()
    return [float(v) for v in values]


def _patch_sat_compat(generator, package_path: Path):
    """Patch a packaged SATCodec so the local AAR code can treat it like WNAC.

    SAT checkpoints from the AAR reference implementation are saved as
    ``torch.package`` bundles.  They intentionally carry their own model code,
    but the local AAR training/eval path expects a few WNAC/WaveScale-style
    attributes (``latent_dim``, ``quantizer.codebook_size``,
    ``quantizer.scale_factors``).  Add only these compatibility aliases; the
    codec weights and actual encode/decode methods remain the packaged SAT
    implementation.
    """
    quantizer = getattr(generator, "quantizer", None)
    if quantizer is None:
        return generator

    setattr(generator, "sat_package_path", str(package_path))

    latent_dim = (
        getattr(generator, "codebook_dim", None)
        or getattr(quantizer, "codebook_dim", None)
        or getattr(quantizer, "latent_dim", None)
        or getattr(generator, "latent_dim", None)
        or getattr(generator, "dimension", None)
        or getattr(quantizer, "dim", None)
    )
    if latent_dim is not None:
        setattr(generator, "latent_dim", int(latent_dim))

    codebook_size = (
        getattr(quantizer, "codebook_size", None)
        or getattr(quantizer, "bins", None)
        or getattr(generator, "codebook_size", None)
    )
    if codebook_size is not None:
        setattr(quantizer, "codebook_size", int(codebook_size))
        setattr(generator, "codebook_size", int(codebook_size))

    scale_factors = (
        _as_float_list(getattr(generator, "scale_factors", None))
        or _as_float_list(getattr(generator, "scale_factor", None))
    )
    if scale_factors is not None:
        setattr(generator, "scale_factors", scale_factors)
        setattr(generator, "scale_factor", scale_factors)
        setattr(quantizer, "scale_factors", scale_factors)

    frame_size = (
        getattr(generator, "rvq_frame_size", None)
        or getattr(generator, "frame_size", None)
        or getattr(quantizer, "rvq_frame_size", None)
        or getattr(quantizer, "frame_size", None)
    )
    if frame_size is not None:
        frame_size = int(frame_size)
        setattr(generator, "rvq_frame_size", frame_size)
        setattr(generator, "frame_size", frame_size)
        setattr(quantizer, "rvq_frame_size", frame_size)
        setattr(quantizer, "frame_size", frame_size)

    # SAT is already a monotonic multi-scale tokenizer.  Do not apply WNAC's
    # U-shaped WaveScale expansion unless an explicit local codec says so.
    setattr(generator, "use_wavescale", False)
    generator.to("cpu")
    return generator


def _try_load_sat_package(load_path):
    if load_path is None:
        return None

    path = Path(load_path)
    candidates = []
    if path.is_dir():
        candidates.extend([path / "satcodec" / "package.pth", path / "package.pth"])
    elif path.name == "package.pth":
        candidates.append(path)
    elif path.name == "weights.pth":
        candidates.append(path.with_name("package.pth"))
    elif path.name == "metadata.pth":
        candidates.append(path.with_name("package.pth"))

    seen = set()
    for package_path in candidates:
        package_path = package_path.resolve()
        if package_path in seen or not package_path.exists():
            continue
        seen.add(package_path)
        try:
            importer = torch.package.PackageImporter(str(package_path))
            generator = importer.load_pickle("SATCodec", "SATCodec.pth")
        except Exception:
            continue
        return _patch_sat_compat(generator, package_path)

    return None


@argbind.bind(group="download", positional=True, without_prefix=True)
def download(
    model_type: str = "44khz", model_bitrate: str = "8kbps", tag: str = "latest"
):
    """
    Function that downloads the weights file from URL if a local cache is not found.

    Parameters
    ----------
    model_type : str
        The type of model to download. Must be one of "44khz", "24khz", or "16khz". Defaults to "44khz".
    model_bitrate: str
        Bitrate of the model. Must be one of "8kbps", or "16kbps". Defaults to "8kbps".
        Only 44khz model supports 16kbps.
    tag : str
        The tag of the model to download. Defaults to "latest".

    Returns
    -------
    Path
        Directory path required to load model via audiotools.
    """
    model_type = model_type.lower()
    tag = tag.lower()

    assert model_type in [
        "44khz",
        "24khz",
        "16khz",
    ], "model_type must be one of '44khz', '24khz', or '16khz'"

    assert model_bitrate in [
        "8kbps",
        "16kbps",
    ], "model_bitrate must be one of '8kbps', or '16kbps'"

    if tag == "latest":
        tag = __MODEL_LATEST_TAGS__[(model_type, model_bitrate)]

    download_link = __MODEL_URLS__.get((model_type, tag, model_bitrate), None)

    if download_link is None:
        raise ValueError(
            f"Could not find model with tag {tag} and model type {model_type}"
        )

    local_path = (
        Path.home()
        / ".cache"
        / "descript"
        / "wnac"
        / f"weights_{model_type}_{model_bitrate}_{tag}.pth"
    )
    if not local_path.exists():
        local_path.parent.mkdir(parents=True, exist_ok=True)

        # Download the model
        import requests

        response = requests.get(download_link)

        if response.status_code != 200:
            raise ValueError(
                f"Could not download model. Received response code {response.status_code}"
            )
        local_path.write_bytes(response.content)

    return local_path


def load_model(
    model_type: str = "44khz",
    model_bitrate: str = "8kbps",
    tag: str = "latest",
    load_path: str = None,
):
    if not load_path:
        load_path = download(
            model_type=model_type, model_bitrate=model_bitrate, tag=tag
        )
    load_path = resolve_checkpoint_path(load_path)
    sat_generator = _try_load_sat_package(load_path)
    if sat_generator is not None:
        return sat_generator
    snac_generator = try_load_official_snac(load_path)
    if snac_generator is not None:
        return snac_generator

    # Some early Wavescale checkpoints were saved without `use_wavescale` in
    # metadata kwargs even though their state_dict contains the expanded
    # U-shaped quantizer stack.  WNAC.load() then reconstructs a non-wavescale
    # model with only len(scale_factor) quantizers and silently drops the extra
    # codebooks.  Detect this from the checkpoint structure and reconstruct the
    # model with use_wavescale=True before loading weights.
    try:
        ckpt = torch.load(load_path, map_location="cpu")
        if isinstance(ckpt, dict) and "state_dict" in ckpt and "metadata" in ckpt:
            kwargs = ckpt.get("metadata", {}).get("kwargs", {}) or {}
            scale_factor = kwargs.get("scale_factor", None)
            state_dict = ckpt["state_dict"]
            quantizer_ids = sorted({
                int(k.split("quantizer.quantizers.")[1].split(".")[0])
                for k in state_dict.keys()
                if "quantizer.quantizers." in k and "codebook.weight" in k
            })
            # Legacy DAC/RVQ checkpoints stored `n_codebooks` and left
            # `scale_factor=None`.  In the current WNAC constructor,
            # `scale_factor` defines the number of RVQ codebooks.  A DAC-style
            # full-rate RVQ stack is equivalent to one scale factor of 1.0 per
            # codebook, which matches the checkpoint key layout:
            #   quantizer.quantizers.{0..n_codebooks-1}.*
            if scale_factor is None:
                n_codebooks = kwargs.get("n_codebooks", None) or len(quantizer_ids)
                if n_codebooks:
                    valid_args = set(inspect.signature(WNAC.__init__).parameters.keys()) - {"self"}
                    fixed_kwargs = {k: v for k, v in kwargs.items() if k in valid_args}
                    fixed_kwargs["scale_factor"] = [1.0] * int(n_codebooks)
                    fixed_kwargs["use_wavescale"] = bool(kwargs.get("use_wavescale", kwargs.get("wavescale", False)))
                    generator = WNAC(**fixed_kwargs)
                    generator.load_state_dict(state_dict, strict=True)
                    return generator

            expected_wavescale = len(scale_factor) * 2 - 1 if scale_factor is not None else None
            metadata_wavescale = bool(kwargs.get("use_wavescale", False))
            looks_like_wavescale = expected_wavescale is not None and len(quantizer_ids) == expected_wavescale and expected_wavescale != len(scale_factor)

            # Reconstruct explicitly from metadata rather than relying on
            # BaseModel.load(). Some resumed codec runs contain a stale
            # depthwise flag even though their tensors were produced by
            # depthwise convolutions. Infer it from an unambiguous residual
            # convolution tensor before loading strictly.
            if scale_factor is not None:
                valid_args = set(inspect.signature(WNAC.__init__).parameters.keys()) - {"self"}
                fixed_kwargs = {k: v for k, v in kwargs.items() if k in valid_args}
                fixed_kwargs["use_wavescale"] = (
                    True if looks_like_wavescale else metadata_wavescale
                )

                depthwise_probe = state_dict.get(
                    "encoder.block.1.block.0.block.1.weight_v"
                )
                if (
                    torch.is_tensor(depthwise_probe)
                    and depthwise_probe.ndim == 3
                    and depthwise_probe.shape[0] > 1
                ):
                    fixed_kwargs["depthwise"] = depthwise_probe.shape[1] == 1

                generator = WNAC(**fixed_kwargs)
                generator.load_state_dict(state_dict, strict=True)
                return generator
    except Exception as exc:
        print(f"[load_model] Falling back to WNAC.load({load_path!r}) after checkpoint inspection failed: {exc}", flush=True)

    generator = WNAC.load(load_path)
    return generator
