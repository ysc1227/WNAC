"""Evaluate the official qiuk2/AAR SAT+AAR checkpoints on a local manifest.

This keeps the official model implementation as the generation backend while
reusing this repository's paired ref/gen folder layout and FAD/ISc/KL metrics.
The official AAR checkpoint is trained for the 16-scale SAT schedule
``[1, 2, 4, 6, 9, 12, 16, 20, 25, 31, 37, 43, 50, 58, 66, 75]`` at 24 kHz,
so one generation pass produces 1 second of audio.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import torch
from audiotools import AudioSignal
from transformers import ClapModel, ClapProcessor

from wnac.utils.aar_utils import salient_excerpt
from wnac.utils.clap import get_clap_audio_features
from scripts.metrics.fad import compute_fad_torchvggish
from scripts.metrics.isc_kl import infer_logits, inception_score, load_cnn14, paired_kl, wavs


DEFAULT_MULTI_SCALE = [1, 2, 4, 6, 9, 12, 16, 20, 25, 31, 37, 43, 50, 58, 66, 75]
DEFAULT_PHI_KERNEL = [9, 9, 9, 9, 9, 9]


def manifest_rows(csv_path: str | Path, limit: int, seed: int) -> list[dict]:
    with open(csv_path, newline="") as f:
        xs = list(csv.DictReader(f))
    random.Random(seed).shuffle(xs)
    return xs[:limit]


def _strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}


def load_official_models(args, device: torch.device):
    repo = Path(args.official_repo).expanduser().resolve()
    if not (repo / "model").is_dir():
        raise FileNotFoundError(f"official AAR repo not found or incomplete: {repo}")
    sys.path.insert(0, str(repo))

    import dist as official_dist
    from model import SAT, build_aar

    if device.type == "cuda":
        official_dist.set_gpu_id(device.index or 0)

    vqvae = SAT(
        args.sample_rate,
        args.channels,
        causal=False,
        model_norm=args.model_norm,
        audio_normalize=args.audio_normalize,
        ratios=args.ratios,
        multi_scale=args.multi_scale,
        phi_kernel=args.phi_kernel,
        dimension=args.dimension,
        latent_dim=args.latent_dim,
    ).to(device).eval()
    for p in vqvae.parameters():
        p.requires_grad_(False)

    sat_ckpt = torch.load(args.sat_ckpt, map_location="cpu", weights_only=False)
    vqvae.load_state_dict(_strip_module_prefix(sat_ckpt["generator_state_dict"]), strict=True)

    aar = build_aar(
        vae=vqvae,
        depth=args.depth,
        input_dim=args.input_dim,
        patch_nums=args.multi_scale,
        cos_attn=args.cos_attn,
        flash_if_available=args.flash_if_available,
        fused_if_available=args.fused_if_available,
    ).to(device).eval()
    for p in aar.parameters():
        p.requires_grad_(False)

    aar_ckpt = torch.load(args.aar_ckpt, map_location="cpu", weights_only=False)
    aar.load_state_dict(_strip_module_prefix(aar_ckpt["model_state_dict"]), strict=True)
    return aar, vqvae


@torch.no_grad()
def generate_pairs(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    if args.target_duration is not None and abs(args.target_duration - 1.0) > 1e-6:
        raise ValueError("official AAR generation is one SAT frame = 1 second; use --target_duration 1")

    out = Path(args.out)
    gen_dir, ref_dir = out / "gen", out / "ref"
    gen_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    aar, _ = load_official_models(args, device)
    proc = ClapProcessor.from_pretrained("laion/larger_clap_general")
    clap = ClapModel.from_pretrained("laion/larger_clap_general").to(device).eval()
    for p in clap.parameters():
        p.requires_grad_(False)

    for i, row in enumerate(manifest_rows(args.manifest, args.limit, args.seed)):
        src = row["src_path"]
        name = f"sample_{i:05d}.wav"
        sig = AudioSignal(src, sample_rate=args.sample_rate)
        if args.excerpt_duration is not None:
            sig = salient_excerpt(sig, duration=args.excerpt_duration, state=args.seed + i)
        ref_sig = sig
        if args.reference_duration is not None:
            ref_sig = salient_excerpt(sig, duration=args.reference_duration, state=args.seed + i)
        ref_sig.write(ref_dir / name)

        clap_audio = sig.resample(48000).audio_data.squeeze(0)
        if clap_audio.ndim == 2:
            clap_audio = clap_audio.mean(dim=0)
        cond = proc(audio=clap_audio.cpu().numpy(), return_tensors="pt", sampling_rate=48000)
        feat = get_clap_audio_features(
            clap,
            input_features=cond["input_features"].to(device),
            is_longer=cond["is_longer"].to(device),
        )
        if feat.shape[0] != 1:
            feat = feat.mean(dim=0, keepdim=True)

        wav = aar.autoregressive_infer_cfg(
            B=1,
            label_B=feat,
            g_seed=args.seed + i,
            cfg=args.cfg,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        AudioSignal(wav.detach().cpu(), args.sample_rate).write(gen_dir / name)
        print(i + 1, name, flush=True)


def compute_isc_kl(ref_dir, gen_dir, device, sr, batch_size, splits, max_samples):
    ref = wavs(ref_dir)
    gen = wavs(gen_dir)
    keys = sorted(set(ref) & set(gen))
    if max_samples is not None:
        keys = keys[:max_samples]
    if not keys:
        raise RuntimeError(f"No paired files with matching basenames: ref={ref_dir}, gen={gen_dir}")

    model = load_cnn14(device)
    gen_logits = infer_logits([gen[k] for k in keys], model, sr, device, batch_size)
    ref_logits = infer_logits([ref[k] for k in keys], model, sr, device, batch_size)
    isc_mean, isc_std = inception_score(gen_logits, splits)
    kl_softmax, kl_sigmoid = paired_kl(gen_logits, ref_logits)
    return {
        "inception_score_mean": isc_mean,
        "inception_score_std": isc_std,
        "kullback_leibler_divergence_softmax": kl_softmax,
        "kullback_leibler_divergence_sigmoid": kl_sigmoid,
        "num_pairs": len(keys),
        "protocol": "AudioLDM-style: CNN14 logits, IS=softmax logits, KL=paired target||gen",
    }


def main():
    p = argparse.ArgumentParser(description="Generate/evaluate official qiuk2/AAR checkpoint pairs.")
    p.add_argument("--official_repo", default="/tmp/qiuk2_AAR")
    p.add_argument("--sat_ckpt", default="ckpt/aar_official/SAT_d128_lat128.pth")
    p.add_argument("--aar_ckpt", default="ckpt/aar_official/AAR_d16_bs2048.pth")
    p.add_argument("--manifest", default="samples/audioset_val_manifest.csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cfg", type=float, default=14.0)
    p.add_argument("--top_k", type=int, default=200)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--excerpt_duration", type=float, default=None)
    p.add_argument("--reference_duration", type=float, default=1.0)
    p.add_argument("--target_duration", type=float, default=1.0)
    p.add_argument("--skip_generate", action="store_true")

    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--metric_device", default=None)
    p.add_argument("--sr", type=int, default=32000)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--splits", type=int, default=10)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--no_fad", action="store_true")
    p.add_argument("--no_isc_kl", action="store_true")
    p.add_argument("--json_path", default=None)

    p.add_argument("--sample_rate", type=int, default=24000)
    p.add_argument("--channels", type=int, default=1)
    p.add_argument("--model_norm", default="weight_norm")
    p.add_argument("--audio_normalize", action="store_true")
    p.add_argument("--ratios", type=int, nargs="+", default=[8, 5, 4, 2])
    p.add_argument("--multi_scale", type=int, nargs="+", default=DEFAULT_MULTI_SCALE)
    p.add_argument("--phi_kernel", type=int, nargs="+", default=DEFAULT_PHI_KERNEL)
    p.add_argument("--dimension", type=int, default=128)
    p.add_argument("--latent_dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=16)
    p.add_argument("--input_dim", type=int, default=512)
    p.add_argument("--cos_attn", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--flash_if_available", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--fused_if_available", action=argparse.BooleanOptionalAction, default=False)
    args = p.parse_args()

    if not args.skip_generate:
        generate_pairs(args)

    ref_dir = args.out / "ref"
    gen_dir = args.out / "gen"
    metric_device = args.metric_device or args.device
    result = {
        "backend": "official_qiuk2_AAR",
        "official_repo": str(Path(args.official_repo).expanduser().resolve()),
        "sat_ckpt": args.sat_ckpt,
        "aar_ckpt": args.aar_ckpt,
        "ref_dir": str(ref_dir),
        "gen_dir": str(gen_dir),
        "limit": args.limit,
        "seed": args.seed,
        "cfg": args.cfg,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "reference_duration": args.reference_duration,
        "target_duration": args.target_duration,
    }
    if not args.no_fad:
        result["fad"] = compute_fad_torchvggish(
            recon_dir=str(gen_dir),
            org_dir=str(ref_dir),
            device=metric_device,
            max_files=args.max_samples,
        )
    if not args.no_isc_kl:
        result["isc_kl"] = compute_isc_kl(
            ref_dir=ref_dir,
            gen_dir=gen_dir,
            device=metric_device,
            sr=args.sr,
            batch_size=args.batch_size,
            splits=args.splits,
            max_samples=args.max_samples,
        )

    text = json.dumps(result, indent=2)
    print(text)
    json_path = Path(args.json_path) if args.json_path else args.out / "metrics.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(text + "\n")


if __name__ == "__main__":
    main()
