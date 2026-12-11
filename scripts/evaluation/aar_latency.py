"""Measure pure AAR generation latency and autoregressive step count.

This excludes CLAP feature extraction, dataset loading, wav writing, and metric
computation.  It measures only the loaded AAR prior + codec decode path given an
already available 512-d conditioning vector.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

import wnac


def ar_step_info(model, target_duration: float | None = None) -> dict:
    if getattr(model, "prediction_mode", "stage") == "token":
        steps_per_chunk = int(model.L)
        tokens_per_step = [1] * steps_per_chunk
        blocks = [[i] for i in range(steps_per_chunk)]
    else:
        blocks = model._ar_position_blocks()
        steps_per_chunk = len(blocks)
        tokens_per_step = [
            int(sum(int(model.scale_factor[pos]) for pos in block))
            for block in blocks
        ]

    target_frames = None
    chunks = 1
    if target_duration is not None:
        vae = model.vae_proxy[0]
        hop_length = int(getattr(vae, "hop_length", 1))
        sr = int(getattr(vae, "sample_rate", 1))
        target_samples = int(round(float(target_duration) * sr))
        target_frames = int(math.ceil(target_samples / max(1, hop_length)))
        chunks = int(math.ceil(target_frames / int(model.frame_size)))

    return {
        "prediction_mode": getattr(model, "prediction_mode", None),
        "use_scale_order": bool(getattr(model, "use_scale_order", False)),
        "use_blockwise": bool(getattr(model, "use_blockwise", False)),
        "frame_size": int(model.frame_size),
        "num_stages": int(len(model.stage_scale_factor)),
        "stage_scale_factor": [int(x) for x in model.stage_scale_factor],
        "scale_factor": [int(x) for x in model.scale_factor],
        "L": int(model.L),
        "first_l": int(model.first_l),
        "blocks": [[int(x) for x in block] for block in blocks],
        "tokens_per_step": tokens_per_step,
        "steps_per_chunk": steps_per_chunk,
        "target_frames": target_frames,
        "chunks": chunks,
        "total_ar_steps": steps_per_chunk * chunks,
    }


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_folder", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cfg", type=float, default=0.0)
    p.add_argument("--top_k", type=int, default=200)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--target_duration", type=float, default=1.0)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    device = torch.device(args.device)
    model, _ = wnac.model.AAR.load_from_folder(
        folder=args.ckpt_folder,
        map_location="cpu",
        package=True,
        weights_only=False,
    )
    model = model.to(device).eval()
    model.vae_proxy[0].to(device).eval()
    if hasattr(model.vae_quant_proxy[0], "to"):
        model.vae_quant_proxy[0].to(device)

    input_dim = int(model.uncond_embedding.shape[-1])
    generator = torch.Generator(device=device).manual_seed(args.seed)
    label_B = torch.randn(1, input_dim, generator=generator, device=device)
    label_B = torch.nn.functional.normalize(label_B, dim=-1)

    sr = int(getattr(model.vae_proxy[0], "sample_rate", 1))
    target_samples = int(round(args.target_duration * sr))
    info = ar_step_info(model, target_duration=args.target_duration)

    def run_once(seed: int):
        return model.autoregressive_infer_cfg_chunked(
            B=1,
            label_B=label_B,
            target_samples=target_samples,
            g_seed=seed,
            cfg=args.cfg,
            top_k=args.top_k,
            top_p=args.top_p,
        )

    for i in range(args.warmup):
        _ = run_once(args.seed + i)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    for i in range(args.repeats):
        start = time.perf_counter()
        _ = run_once(args.seed + 1000 + i)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)

    result = {
        "ckpt_folder": args.ckpt_folder,
        "device": str(device),
        "cfg": args.cfg,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "target_duration": args.target_duration,
        "warmup": args.warmup,
        "repeats": args.repeats,
        **info,
        "latency_sec_mean": statistics.mean(times),
        "latency_sec_median": statistics.median(times),
        "latency_sec_std": statistics.stdev(times) if len(times) > 1 else 0.0,
        "latency_sec_min": min(times),
        "latency_sec_max": max(times),
        "latency_sec_all": times,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
