import argparse, csv, random
import math
from pathlib import Path

import torch
from audiotools import AudioSignal
from transformers import ClapModel, ClapProcessor

import wnac
from wnac.utils.aar_utils import salient_excerpt
from wnac.utils.clap import get_clap_audio_features


def rows(csv_path, limit, seed):
    with open(csv_path, newline="") as f:
        xs = list(csv.DictReader(f))
    random.Random(seed).shuffle(xs)
    return xs[:limit]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_folder", required=True)
    p.add_argument(
        "--state_dict",
        default=None,
        help="Optional AAR state_dict to load after ckpt_folder, e.g. a debug overfit checkpoint.",
    )
    p.add_argument("--manifest", default="samples/audioset_val_manifest.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--manifest_seed",
        type=int,
        default=None,
        help="Manifest shuffle seed; defaults to --seed for backward compatibility.",
    )
    p.add_argument(
        "--reference_seed",
        type=int,
        default=None,
        help="Reference/excerpt crop seed; defaults to --seed for backward compatibility.",
    )
    p.add_argument(
        "--sampling_seed",
        type=int,
        default=None,
        help="Autoregressive sampling seed; defaults to --seed for backward compatibility.",
    )
    p.add_argument("--cfg", type=float, default=2.0)
    p.add_argument("--top_k", type=int, default=200)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument(
        "--excerpt_duration",
        type=float,
        default=None,
        help="If set, crop each source audio to this duration first, then use the same excerpt for ref and CLAP conditioning.",
    )
    p.add_argument(
        "--reference_duration",
        type=float,
        default=None,
        help="If set, write a separate salient reference excerpt of this duration while keeping CLAP conditioning on the source audio.",
    )
    p.add_argument(
        "--target_duration",
        type=float,
        default=None,
        help="Generated audio duration in seconds. If it exceeds the AAR RVQ frame window, chunked generation is used.",
    )
    p.add_argument(
        "--start_index",
        type=int,
        default=0,
        help="Start index into the shuffled/limited manifest. Useful for sharded generation.",
    )
    p.add_argument(
        "--end_index",
        type=int,
        default=None,
        help="Exclusive end index into the shuffled/limited manifest. Defaults to --limit.",
    )
    p.add_argument("--chunk_prev_condition_weight", type=float, default=0.5)
    p.add_argument("--chunk_position_weight", type=float, default=0.1)
    args = p.parse_args()

    device = "cuda"
    out = Path(args.out)
    gen_dir, ref_dir = out / "gen", out / "ref"
    gen_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    model, _ = wnac.model.AAR.load_from_folder(
        folder=args.ckpt_folder, map_location="cpu", package=True, weights_only=False
    )
    if args.state_dict:
        state_dict = torch.load(args.state_dict, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict, strict=True)
        print(f"[state_dict] loaded {args.state_dict}", flush=True)
    model = model.to(device).eval()
    model.vae_proxy[0].to(device).eval()
    if hasattr(model.vae_quant_proxy[0], "to"):
        model.vae_quant_proxy[0].to(device)
    sr = model.vae_proxy[0].sample_rate

    proc = ClapProcessor.from_pretrained("laion/larger_clap_general")
    clap = ClapModel.from_pretrained("laion/larger_clap_general").to(device).eval()

    manifest_seed = args.seed if args.manifest_seed is None else args.manifest_seed
    reference_seed = args.seed if args.reference_seed is None else args.reference_seed
    sampling_seed = args.seed if args.sampling_seed is None else args.sampling_seed

    all_rows = rows(args.manifest, args.limit, manifest_seed)
    start_index = max(0, int(args.start_index))
    end_index = len(all_rows) if args.end_index is None else min(len(all_rows), int(args.end_index))
    if start_index > end_index:
        raise ValueError(f"start_index must be <= end_index, got {start_index} > {end_index}")

    for i, r in enumerate(all_rows[start_index:end_index], start=start_index):
        src = r["src_path"]
        name = f"sample_{i:05d}.wav"
        sig = AudioSignal(src, sample_rate=sr)
        if args.excerpt_duration is not None:
            sig = salient_excerpt(sig, duration=args.excerpt_duration, state=reference_seed + i)
        ref_sig = sig
        if args.reference_duration is not None:
            ref_sig = salient_excerpt(sig, duration=args.reference_duration, state=reference_seed + i)
        ref_sig.write(ref_dir / name)
        clap_audio = sig.clone().resample(48000).audio_data.squeeze(0)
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
        target_samples = None if args.target_duration is None else int(round(args.target_duration * sr))
        if target_samples is not None:
            hop_length = int(getattr(model.vae_proxy[0], "hop_length", 1))
            target_frames = int(math.ceil(target_samples / max(1, hop_length)))
            if target_frames <= int(getattr(model, "frame_size")) and hasattr(model, "_compose_chunk_condition"):
                # Compose the training-time condition explicitly, including for
                # single-chunk generation. torch.package checkpoints may carry
                # their own implementation of the chunked inference method.
                chunk_feat = model._compose_chunk_condition(
                    label_B=feat,
                    prev_chunk_condition_BD=None,
                    chunk_idx=0,
                    num_chunks=1,
                    prev_condition_weight=args.chunk_prev_condition_weight,
                    position_weight=args.chunk_position_weight,
                )
                wav = model.autoregressive_infer_cfg(
                    B=1,
                    label_B=chunk_feat,
                    g_seed=sampling_seed + i,
                    cfg=args.cfg,
                    top_k=args.top_k,
                    top_p=args.top_p,
                )
                wav = wav[..., :target_samples]
            else:
                wav = model.autoregressive_infer_cfg_chunked(
                    B=1,
                    label_B=feat,
                    target_samples=target_samples,
                    g_seed=sampling_seed + i,
                    cfg=args.cfg,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    prev_condition_weight=args.chunk_prev_condition_weight,
                    position_weight=args.chunk_position_weight,
                )
        else:
            chunk_feat = model._compose_chunk_condition(
                label_B=feat,
                prev_chunk_condition_BD=None,
                chunk_idx=0,
                num_chunks=1,
                prev_condition_weight=args.chunk_prev_condition_weight,
                position_weight=args.chunk_position_weight,
            )
            wav = model.autoregressive_infer_cfg(
                B=1, label_B=chunk_feat, g_seed=sampling_seed + i,
                cfg=args.cfg, top_k=args.top_k, top_p=args.top_p,
            )
        AudioSignal(wav.cpu(), sr).write(gen_dir / name)
        print(i + 1, name, flush=True)


if __name__ == "__main__":
    main()
