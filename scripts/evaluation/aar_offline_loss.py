"""Offline AAR CE re-evaluation for saved checkpoints.

This is useful when a run was trained with one CE aggregation (e.g. token mean)
but we want to inspect the same checkpoint under another aggregation
(e.g. block-balanced CE) without retraining.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argbind
import numpy as np
import torch
from audiotools import AudioSignal
from audiotools.core import util
from torch.utils.data import DataLoader
from transformers import ClapModel, ClapProcessor

import wnac
from wnac.nn.loss import CELoss
from wnac.utils.aar_utils import salient_excerpt
from wnac.utils.clap import get_clap_audio_features
from scripts.training import aar as aar_train


def clone_audio_signal(signal: AudioSignal) -> AudioSignal:
    out = AudioSignal(signal.audio_data.clone(), sample_rate=signal.sample_rate)
    out.metadata = dict(getattr(signal, "metadata", {}))
    return out


def clap_audio_list(signal: AudioSignal, sample_rate: int = 48000) -> list:
    audio = clone_audio_signal(signal).resample(sample_rate).audio_data.detach().cpu()
    out = []
    for wav in audio:
        if wav.ndim == 2:
            wav = wav.mean(dim=0) if wav.shape[0] > 1 else wav.squeeze(0)
        elif wav.ndim > 1:
            wav = wav.reshape(-1, wav.shape[-1]).mean(dim=0)
        out.append(wav.numpy())
    return out


def codec_audio_data(signal: AudioSignal, sample_rate: int, device=None) -> torch.Tensor:
    audio = clone_audio_signal(signal).resample(sample_rate).audio_data
    if audio.shape[1] != 1:
        audio = audio.mean(dim=1, keepdim=True)
    return audio if device is None else audio.to(device)


def load_argbind_config(config_path: str | Path) -> dict:
    old_argv = sys.argv[:]
    try:
        sys.argv = ["aar_offline_loss", "--args.load", str(config_path)]
        return argbind.parse_args()
    finally:
        sys.argv = old_argv


def load_tracker_step(folder: Path) -> int | None:
    tracker_path = folder / "aar" / "tracker.pth"
    if not tracker_path.exists():
        return None
    try:
        tracker = torch.load(tracker_path, map_location="cpu", weights_only=False)
    except Exception:
        return None
    if isinstance(tracker, dict):
        for key in ("step", "_step", "global_step"):
            value = tracker.get(key)
            if value is not None:
                try:
                    return int(value)
                except Exception:
                    pass
    return None


def rel_gain(loss: float, codebook_size: int) -> float:
    return 1.0 - (loss / math.log(float(codebook_size)))


def blockwise_ce_diagnostics(
    ce_per_token: torch.Tensor,
    labels: torch.Tensor,
    logits: torch.Tensor,
    codes_list: list[torch.Tensor],
    generator,
) -> tuple[list[list[int]], list[int], list[torch.Tensor], list[int], list[int], torch.Tensor]:
    """Return per-block statistics and anchor-aware pair-balanced CE.

    Pure block balancing gives the singleton pivot block the same total weight
    as every much larger symmetric pair.  The anchor-aware variant preserves
    the pivot's token-proportional total weight, then distributes all remaining
    weight equally across the symmetric pair blocks::

        L = (n_0 / N) L_0 + (1 - n_0 / N) mean(L_1, ..., L_{B-1}).

    This function is evaluation-only; it does not modify checkpoint weights.
    """
    ce_by_stage = aar_train._split_ce_by_codes(ce_per_token, codes_list)
    stage_lengths = [int(code.shape[-1]) for code in codes_list]
    labels_by_stage = list(torch.split(labels, stage_lengths, dim=1))
    preds_by_stage = list(torch.split(logits.argmax(dim=-1), stage_lengths, dim=1))

    if getattr(generator, "prediction_mode", "stage") == "token":
        blocks = [[i] for i in range(len(codes_list))]
    else:
        blocks = [[int(pos) for pos in block] for block in generator._ar_position_blocks()]

    block_losses = []
    block_lengths = []
    block_correct = []
    block_tokens = []
    for block in blocks:
        block_ce = torch.cat([ce_by_stage[pos] for pos in block], dim=1)
        block_labels = torch.cat([labels_by_stage[pos] for pos in block], dim=1)
        block_preds = torch.cat([preds_by_stage[pos] for pos in block], dim=1)
        block_losses.append(block_ce.mean())
        block_lengths.append(int(block_ce.shape[1]))
        block_correct.append(int((block_preds == block_labels).sum().item()))
        block_tokens.append(int(block_labels.numel()))

    if len(block_losses) == 1:
        anchor_pair_loss = block_losses[0]
    else:
        total_length = sum(block_lengths)
        anchor_weight = block_lengths[0] / total_length
        pair_loss = torch.stack(block_losses[1:]).mean()
        anchor_pair_loss = anchor_weight * block_losses[0] + (1.0 - anchor_weight) * pair_loss

    return (
        blocks,
        block_lengths,
        block_losses,
        block_correct,
        block_tokens,
        anchor_pair_loss,
    )


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_folder: Path,
    val_loader: DataLoader,
    cond_processor: ClapProcessor,
    cond_model: ClapModel,
    duration: float,
    device: torch.device,
    max_batches: int | None,
    protocol: str = "fixed_full_condition",
    crop_seed: int | None = None,
    debug_first_batch: bool = False,
) -> dict:
    generator, _ = wnac.model.AAR.load_from_folder(
        folder=str(ckpt_folder),
        map_location="cpu",
        package=True,
        weights_only=False,
    )
    generator = generator.to(device).eval()
    # Packaged legacy checkpoints may apply classifier-free condition dropout
    # even in eval mode.  Teacher-forced evaluation must be deterministic.
    generator.cond_drop_rate = 0.0
    vae = generator.vae_proxy[0].to(device).eval()
    if hasattr(generator.vae_quant_proxy[0], "to"):
        generator.vae_quant_proxy[0].to(device)
    ce_loss = CELoss(reduction="none")
    if crop_seed is not None:
        np.random.seed(int(crop_seed))

    sums = {
        "loss_token": 0.0,
        "loss_stage": 0.0,
        "loss_block": 0.0,
        "loss_anchor_pair": 0.0,
        "acc": 0.0,
    }
    total_weight = 0
    total_tokens = 0
    total_chunks = 0
    n_batches = 0
    debug_info = None
    block_positions = None
    block_lengths = None
    block_loss_sums = None
    block_loss_weights = None
    block_correct_sums = None
    block_token_sums = None

    for batch_idx, batch in enumerate(val_loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        batch = util.prepare_batch(batch, device)
        signal: AudioSignal = val_loader.dataset.transform(
            batch["signal"].clone(), **batch["transform_args"]
        )
        target_segment: AudioSignal = salient_excerpt(signal, duration=duration)

        if protocol == "legacy_train_crop_inplace":
            # Pre-fix training behavior:
            #   - CLAP condition was the same short target crop.
            #   - segment.resample(48000) mutated the target segment in-place.
            #   - codec encoding then consumed that mutated tensor while being
            #     told it was already at vae.sample_rate.
            clap_audio = []
            for data in target_segment.resample(48000).audio_data:
                wav = data.squeeze(0)
                if wav.ndim == 2:
                    wav = wav.mean(dim=0)
                clap_audio.append(wav.detach().cpu().numpy())
            cond_audio = clap_audio
            codec_audio = target_segment.audio_data
            if codec_audio.shape[1] != 1:
                codec_audio = codec_audio.mean(dim=1, keepdim=True)
            codec_audio = codec_audio.to(device)
        elif protocol == "fixed_full_condition":
            cond_audio = clap_audio_list(signal, sample_rate=48000)
            codec_audio = codec_audio_data(target_segment, vae.sample_rate, device)
        else:
            raise ValueError(f"unknown protocol: {protocol}")

        cond = cond_processor(
            audio=cond_audio,
            return_tensors="pt",
            sampling_rate=48000,
        )
        conditions = get_clap_audio_features(
            cond_model,
            input_features=cond["input_features"].to(device),
            is_longer=cond["is_longer"].to(device),
        )

        _, codes, *_ = vae.encode(
            vae.preprocess(codec_audio, vae.sample_rate)
        )

        batch_losses = {
            "loss_token": [],
            "loss_stage": [],
            "loss_block": [],
            "loss_anchor_pair": [],
        }
        correct = 0
        tokens = 0
        chunks = 0
        first_chunk_debug = None
        prev_cond = None
        for chunk_idx, num_chunks, code_chunk in aar_train.iter_aar_code_chunks(codes, generator):
            chunk_cond = generator._compose_chunk_condition(
                label_B=conditions,
                prev_chunk_condition_BD=prev_cond,
                chunk_idx=chunk_idx,
                num_chunks=num_chunks,
                prev_condition_weight=0.5,
                position_weight=0.1,
            )
            aar_input, labels, codes_list = aar_train.build_aar_batch_inputs(
                generator, vae, code_chunk
            )
            logits = generator(chunk_cond, aar_input)
            ce_per_token = ce_loss(logits, codes_list)

            batch_losses["loss_token"].append(
                aar_train.balanced_ce_loss(ce_per_token, codes_list, generator, "token")
            )
            batch_losses["loss_stage"].append(
                aar_train.balanced_ce_loss(ce_per_token, codes_list, generator, "stage")
            )
            batch_losses["loss_block"].append(
                aar_train.balanced_ce_loss(ce_per_token, codes_list, generator, "block")
            )

            preds = logits.argmax(dim=-1)
            labels = labels.to(preds.device)
            (
                chunk_block_positions,
                chunk_block_lengths,
                chunk_block_losses,
                chunk_block_correct,
                chunk_block_tokens,
                anchor_pair_loss,
            ) = blockwise_ce_diagnostics(
                ce_per_token=ce_per_token,
                labels=labels,
                logits=logits,
                codes_list=codes_list,
                generator=generator,
            )
            batch_losses["loss_anchor_pair"].append(anchor_pair_loss)

            if block_positions is None:
                block_positions = chunk_block_positions
                block_lengths = chunk_block_lengths
                num_blocks = len(block_positions)
                block_loss_sums = [0.0] * num_blocks
                block_loss_weights = [0] * num_blocks
                block_correct_sums = [0] * num_blocks
                block_token_sums = [0] * num_blocks
            elif block_positions != chunk_block_positions or block_lengths != chunk_block_lengths:
                raise RuntimeError(
                    "AAR block structure changed within one checkpoint: "
                    f"expected {block_positions}/{block_lengths}, "
                    f"got {chunk_block_positions}/{chunk_block_lengths}"
                )

            chunk_batch_size = int(labels.shape[0])
            for block_idx, block_loss in enumerate(chunk_block_losses):
                block_loss_sums[block_idx] += float(block_loss.item()) * chunk_batch_size
                block_loss_weights[block_idx] += chunk_batch_size
                block_correct_sums[block_idx] += chunk_block_correct[block_idx]
                block_token_sums[block_idx] += chunk_block_tokens[block_idx]

            correct += int((preds == labels).sum().item())
            tokens += int(labels.numel())
            chunks += 1
            prev_cond = chunk_cond.detach()
            if debug_first_batch and first_chunk_debug is None:
                first_chunk_debug = {
                    "aar_input_mean": float(aar_input.mean().item()),
                    "aar_input_std": float(aar_input.std().item()),
                    "aar_input_head": [float(x) for x in aar_input.reshape(-1)[:8].detach().cpu()],
                    "labels_sum": int(labels.sum().item()),
                    "labels_head": [int(x) for x in labels.reshape(-1)[:16].detach().cpu()],
                    "logits_mean": float(logits.mean().item()),
                    "logits_std": float(logits.std().item()),
                    "logits_head": [float(x) for x in logits.reshape(-1)[:8].detach().cpu()],
                }

        if chunks == 0:
            continue

        batch_size = int(target_segment.batch_size)
        if debug_first_batch and debug_info is None:
            debug_info = {
                "batch_idx": int(batch_idx),
                "paths": batch.get("path"),
                "signal_metadata": getattr(signal, "metadata", {}),
                "target_metadata": getattr(target_segment, "metadata", {}),
                "batch_loss_token": float(torch.stack(batch_losses["loss_token"]).mean().item()),
                "batch_loss_stage": float(torch.stack(batch_losses["loss_stage"]).mean().item()),
                "batch_loss_block": float(torch.stack(batch_losses["loss_block"]).mean().item()),
                "batch_loss_anchor_pair": float(
                    torch.stack(batch_losses["loss_anchor_pair"]).mean().item()
                ),
                "batch_acc": float(correct / max(1, tokens)),
                "conditions_mean": float(conditions.mean().item()),
                "conditions_std": float(conditions.std().item()),
                "conditions_head": [float(x) for x in conditions.reshape(-1)[:8].detach().cpu()],
                "first_chunk": first_chunk_debug,
            }
        for key, losses in batch_losses.items():
            sums[key] += float(torch.stack(losses).mean().item()) * batch_size
        sums["acc"] += (correct / max(1, tokens)) * batch_size
        total_weight += batch_size
        total_tokens += tokens
        total_chunks += chunks
        n_batches += 1

    if total_weight == 0:
        raise RuntimeError(f"No valid batches evaluated for {ckpt_folder}")

    codebook_size = int(getattr(vae, "codebook_size", generator.V))
    losses = {key: value / total_weight for key, value in sums.items()}
    total_block_length = sum(block_lengths or [])
    num_blocks = len(block_lengths or [])
    anchor_length = block_lengths[0] if block_lengths else 0
    pair_length = total_block_length - anchor_length
    blocks_out = []
    for block_idx, (positions, length) in enumerate(zip(block_positions or [], block_lengths or [])):
        pure_multiplier = total_block_length / (num_blocks * length)
        if num_blocks == 1 or block_idx == 0:
            anchor_pair_multiplier = 1.0
        else:
            anchor_pair_multiplier = pair_length / ((num_blocks - 1) * length)
        blocks_out.append(
            {
                "block_index": block_idx,
                "stage_positions": positions,
                "tokens_per_sample": length,
                "loss": block_loss_sums[block_idx] / block_loss_weights[block_idx],
                "acc": block_correct_sums[block_idx] / block_token_sums[block_idx],
                "pure_block_per_token_multiplier": pure_multiplier,
                "anchor_pair_per_token_multiplier": anchor_pair_multiplier,
            }
        )
    out = {
        "checkpoint": str(ckpt_folder),
        "tracker_step": load_tracker_step(ckpt_folder),
        "prediction_mode": getattr(generator, "prediction_mode", None),
        "use_scale_order": bool(getattr(generator, "use_scale_order", False)),
        "use_blockwise": bool(getattr(generator, "use_blockwise", False)),
        "frame_size": int(getattr(generator, "frame_size")),
        "L": int(getattr(generator, "L")),
        "codebook_size": codebook_size,
        "num_batches": n_batches,
        "num_weighted_examples": total_weight,
        "num_tokens": total_tokens,
        "num_chunks": total_chunks,
        "loss_token": losses["loss_token"],
        "loss_stage": losses["loss_stage"],
        "loss_block": losses["loss_block"],
        "loss_anchor_pair": losses["loss_anchor_pair"],
        "rel_gain_token": rel_gain(losses["loss_token"], codebook_size),
        "rel_gain_stage": rel_gain(losses["loss_stage"], codebook_size),
        "rel_gain_block": rel_gain(losses["loss_block"], codebook_size),
        "rel_gain_anchor_pair": rel_gain(losses["loss_anchor_pair"], codebook_size),
        "acc": losses["acc"],
        "blocks": blocks_out,
    }
    if debug_info is not None:
        out["debug_first_batch"] = debug_info
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="AAR YAML config used to build the val dataset.")
    parser.add_argument("--run", required=True, help="AAR run directory containing checkpoint tags.")
    parser.add_argument("--tags", nargs="+", default=["10k", "20k", "30k", "best", "latest"])
    parser.add_argument("--out", required=True, help="Output JSON path.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument(
        "--crop_seed",
        type=int,
        default=None,
        help="If set, reset numpy RNG before target 1-second salient_excerpt calls.",
    )
    parser.add_argument(
        "--protocol",
        default="fixed_full_condition",
        choices=["fixed_full_condition", "legacy_train_crop_inplace"],
        help=(
            "fixed_full_condition uses full-audio CLAP condition plus short target crop. "
            "legacy_train_crop_inplace reproduces the pre-fix train/val behavior."
        ),
    )
    parser.add_argument("--debug_first_batch", action="store_true")
    args = parser.parse_args()

    cfg = load_argbind_config(args.config)
    util.seed(int(cfg.get("seed", 0)))
    run_dir = Path(args.run)
    ckpt_folders = [run_dir / tag for tag in args.tags if (run_dir / tag / "aar").is_dir()]
    missing = [tag for tag in args.tags if not (run_dir / tag / "aar").is_dir()]
    if missing:
        print(f"[warn] missing checkpoint tags skipped: {missing}", flush=True)
    if not ckpt_folders:
        raise SystemExit(f"No checkpoint folders found under {run_dir}")

    device = torch.device(args.device)
    first_generator, _ = wnac.model.AAR.load_from_folder(
        folder=str(ckpt_folders[0]),
        map_location="cpu",
        package=True,
        weights_only=False,
    )
    sample_rate = int(first_generator.vae_proxy[0].sample_rate)
    del first_generator

    with argbind.scope(cfg, "val"):
        val_data = aar_train.build_dataset(sample_rate)
    batch_size = args.batch_size or int(cfg.get("val_batch_size", 16))
    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=val_data.collate,
        persistent_workers=args.num_workers > 0,
    )

    cond_processor = ClapProcessor.from_pretrained("laion/larger_clap_general")
    cond_model = ClapModel.from_pretrained("laion/larger_clap_general").to(device).eval()
    for p in cond_model.parameters():
        p.requires_grad_(False)

    results = {
        "config": str(args.config),
        "run": str(run_dir),
        "tags": args.tags,
        "device": str(device),
        "batch_size": batch_size,
        "num_workers": args.num_workers,
        "max_batches": args.max_batches,
        "protocol": args.protocol,
        "crop_seed": args.crop_seed,
        "duration": float(cfg.get("duration", 1)),
        "checkpoints": [],
    }
    for ckpt in ckpt_folders:
        print(f"[eval] {ckpt}", flush=True)
        result = evaluate_checkpoint(
            ckpt_folder=ckpt,
            val_loader=val_loader,
            cond_processor=cond_processor,
            cond_model=cond_model,
            duration=float(cfg.get("duration", 1)),
            device=device,
            max_batches=args.max_batches,
            protocol=args.protocol,
            crop_seed=args.crop_seed,
            debug_first_batch=args.debug_first_batch,
        )
        print(json.dumps(result, indent=2), flush=True)
        results["checkpoints"].append(result)
        torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[saved] {out}", flush=True)


if __name__ == "__main__":
    main()
