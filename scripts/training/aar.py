import math
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List

import argbind
import torch
from audiotools import AudioSignal
from audiotools import ml
from audiotools.core import util
from audiotools.data import transforms
from audiotools.data.datasets import AudioDataset
from audiotools.data.datasets import AudioLoader
from audiotools.data.datasets import ConcatDataset
from audiotools.ml.decorators import timer
from audiotools.ml.decorators import Tracker
from audiotools.ml.decorators import when
from torch.utils.tensorboard import SummaryWriter
from transformers import ClapModel, ClapProcessor

import wnac
from wnac.utils import load_model
from wnac.utils.aar_utils import salient_excerpt
from wnac.utils.clap import get_clap_audio_features
from wnac.nn.scheduler import WarmupLin0LrWdScheduler
from wnac.utils.ema import ModelEMA

warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Enable cudnn autotuner to speed up training
# (can be altered by the funcs.seed function)
torch.backends.cudnn.benchmark = bool(int(os.getenv("CUDNN_BENCHMARK", 1)))
# Uncomment to trade memory for speed.

# Optimizers
AdamW = argbind.bind(torch.optim.AdamW, "generator")
Accelerator = argbind.bind(ml.Accelerator, without_prefix=True)


@argbind.bind("generator")
def WarmupLin0LR(optimizer, 
    max_it, 
    peak_lr: float = 0.0001, 
    wp_ratio: float = 0.03, 
    wd: float = 0.05, 
    wd_end: float = 0, 
    wp0: float = 0.005, 
    wpe: float = 0.01, 
    last_epoch: int = -1
):
    return WarmupLin0LrWdScheduler(optimizer, max_it, peak_lr, wp_ratio, wd, wd_end, wp0, wpe, last_epoch)


# Models
AAR = argbind.bind(wnac.model.AAR)

# Data
AudioDataset = argbind.bind(AudioDataset, "train", "val")
AudioLoader = argbind.bind(AudioLoader, "train", "val")

# Transforms
filter_fn = lambda fn: hasattr(fn, "transform") and fn.__qualname__ not in [
    "BaseTransform",
    "Compose",
    "Choose",
]
tfm = argbind.bind_module(transforms, "train", "val", filter_fn=filter_fn)

# Loss
filter_fn = lambda fn: hasattr(fn, "forward") and "Loss" in fn.__name__
losses = argbind.bind_module(wnac.nn.loss, filter_fn=filter_fn)

def get_infinite_loader(dataloader):
    while True:
        for batch in dataloader:
            yield batch


def clone_audio_signal(signal: AudioSignal) -> AudioSignal:
    out = AudioSignal(signal.audio_data.clone(), sample_rate=signal.sample_rate)
    out.metadata = dict(getattr(signal, "metadata", {}))
    return out


def clap_audio_list(signal: AudioSignal, sample_rate: int = 48000) -> list:
    audio = clone_audio_signal(signal).resample(sample_rate).audio_data.detach().cpu()
    output = []
    for wav in audio:
        if wav.ndim == 2:
            wav = wav.mean(dim=0) if wav.shape[0] > 1 else wav.squeeze(0)
        elif wav.ndim > 1:
            wav = wav.reshape(-1, wav.shape[-1]).mean(dim=0)
        output.append(wav.numpy())
    return output


def codec_audio_data(signal: AudioSignal, sample_rate: int, device=None) -> torch.Tensor:
    audio = clone_audio_signal(signal).resample(sample_rate).audio_data
    if audio.shape[1] != 1:
        audio = audio.mean(dim=1, keepdim=True)
    return audio if device is None else audio.to(device)


def normalize_data_protocol(data_protocol: str | None) -> str:
    protocol = str(data_protocol or "fixed_full_condition").lower().replace("-", "_")
    aliases = {
        "legacy": "legacy_train_crop_inplace",
        "legacy_train_crop_inplace": "legacy_train_crop_inplace",
        "fixed": "fixed_full_condition",
        "fixed_full_condition": "fixed_full_condition",
    }
    if protocol not in aliases:
        raise ValueError(
            "data_protocol must be legacy_train_crop_inplace or "
            f"fixed_full_condition (got {data_protocol!r})"
        )
    return aliases[protocol]


def iter_aar_code_chunks(codes, generator):
    """Yield full-size RVQ/AAR code chunks for fixed-frame AAR training.

    AAR is parameterized for one RVQ frame window (`generator.frame_size`).  When
    the audio segment is longer, split each RVQ stage along the underlying full
    latent timeline and drop the final partial chunk for stable fixed-shape
    training.
    """
    full_len = max(c.shape[-1] for c in codes)
    frame_size = int(generator.frame_size)
    if full_len < frame_size:
        return
    for start in range(0, full_len - frame_size + 1, frame_size):
        chunk = []
        for stage_idx, c in enumerate(codes):
            stage_len = c.shape[-1]
            # Match the quantizer's code length rule: each active stage gets at
            # least one token even when int(scale_factor * frame_size) rounds to
            # zero.  This keeps AAR logits length and target label length aligned
            # for very small scales / short frame_size settings.
            expected = max(1, int(generator.vae_quant_proxy[0].scale_factors[stage_idx] * frame_size))
            s = int(generator.vae_quant_proxy[0].scale_factors[stage_idx] * start)
            e = s + expected
            if e > stage_len:
                break
            chunk.append(c[:, s:e])
        if len(chunk) != len(codes):
            continue
        yield start // frame_size, max(1, full_len // frame_size), chunk


def build_aar_batch_inputs(generator, vae, codes):
    """Return teacher-forcing input, target labels, and CE target list.

    ``prediction_mode=stage`` preserves the original AAR next-RVQ-stage /
    next-scale objective.  ``prediction_mode=token`` flattens all RVQ codes into
    a causal next-token sequence.  The token mode is intended for single-scale
    RVQ baselines such as DAC.
    """
    if getattr(generator, "prediction_mode", "stage") != "token":
        # The codec is frozen during AAR training.  Some packaged tokenizers
        # (notably SAT/AAR) build teacher-forcing inputs through an iterative
        # residual state with in-place updates.  If this graph is kept alive,
        # autograd can fail during the AAR backward pass with an inplace-version
        # mismatch from AsStridedBackward.  Build codec-derived inputs without
        # gradients; gradients are still computed for the AAR transformer from
        # these input values.
        with torch.no_grad():
            if hasattr(vae.quantizer, "get_aar_input") and hasattr(vae.quantizer, "get_aar_target_codes"):
                aar_input = torch.concat(
                    vae.quantizer.get_aar_input(
                        codes,
                        generator.use_offset,
                        generator.use_scale_order,
                        generator.use_blockwise,
                    ),
                    dim=1,
                )
                codes_list = vae.quantizer.get_aar_target_codes(
                    codes,
                    generator.use_offset,
                    generator.use_scale_order,
                )
            elif hasattr(vae, "idxBl_to_h"):
                # Official SAT/AAR path: the frozen SAT tokenizer produces a list of
                # scale-level labels, and idxBl_to_h converts those labels into the
                # teacher-forcing input for the next-scale transformer.
                aar_input = torch.concat(vae.idxBl_to_h(codes), dim=1)
                codes_list = list(codes)
            elif hasattr(vae.quantizer, "idxBl_to_var_input"):
                aar_input = torch.concat(vae.quantizer.idxBl_to_var_input(codes), dim=1)
                codes_list = list(codes)
            else:
                raise AttributeError(
                    f"{type(vae.quantizer).__name__} cannot build AAR stage inputs; "
                    "expected get_aar_input/get_aar_target_codes or SAT idxBl_to_h"
                )
            aar_input = aar_input.detach().contiguous()
            codes_list = [c.detach().contiguous() for c in codes_list]
        labels = torch.cat(codes_list, dim=1)
        return aar_input, labels, codes_list

    quant = vae.quantizer
    stage_embs = []
    stage_labels = []
    with torch.no_grad():
        for stage_idx, code in enumerate(codes):
            h = quant.quantizers[stage_idx].decode_code(code)
            h = quant.quantizers[stage_idx].out_proj(quant._apply_quant_resi(stage_idx, h))
            stage_embs.append(h.transpose(1, 2).detach().contiguous())  # B, T_i, Cvae
            stage_labels.append(code.detach().contiguous())             # B, T_i

    token_order = getattr(generator, "token_order", "time_major")
    same_len = len({x.shape[1] for x in stage_embs}) == 1
    if token_order == "time_major" and same_len:
        # B,T,N,C -> B,T*N,C and B,T,N -> B,T*N
        embs = torch.stack(stage_embs, dim=2)
        labels = torch.stack(stage_labels, dim=2)
        flat_embs = embs.flatten(1, 2)
        flat_labels = labels.flatten(1, 2)
    else:
        # Fallback also covers multi-scale uneven token lengths.
        flat_embs = torch.cat(stage_embs, dim=1)
        flat_labels = torch.cat(stage_labels, dim=1)

    # One SOS token in AAR.forward predicts flat_labels[:, 0].  The remaining
    # positions consume the previous ground-truth token embedding.
    aar_input = flat_embs[:, :-1, :].detach().contiguous()
    return aar_input, flat_labels, [flat_labels]


def _normalize_loss_balance(loss_balance: str | None) -> str:
    mode = str(loss_balance or "token").lower().replace("_", "-")
    aliases = {
        "none": "token",
        "token": "token",
        "tokens": "token",
        "token-balanced": "token",
        "stage": "stage",
        "scale": "stage",
        "scale-balanced": "stage",
        "stage-balanced": "stage",
        "block": "block",
        "blocks": "block",
        "block-balanced": "block",
        "block-scheduled": "block-scheduled",
        "scheduled-block": "block-scheduled",
        "anchor-pair": "anchor-pair",
        "anchor-aware": "anchor-pair",
        "anchor-aware-pair": "anchor-pair",
        "pair-balanced": "anchor-pair",
    }
    if mode not in aliases:
        raise ValueError(
            "loss_balance must be one of token, stage, block, block-scheduled, or anchor-pair "
            f"(got {loss_balance!r})"
        )
    return aliases[mode]


def _split_ce_by_codes(ce_per_token: torch.Tensor, codes_list: list[torch.Tensor]) -> list[torch.Tensor]:
    lengths = [int(code.shape[-1]) for code in codes_list]
    if sum(lengths) != ce_per_token.shape[1]:
        raise RuntimeError(
            f"CE/token length mismatch: ce_len={ce_per_token.shape[1]} "
            f"sum(code_lens)={sum(lengths)} code_lens={lengths}"
        )
    return list(torch.split(ce_per_token, lengths, dim=1))


def _validate_block_lambdas(generator, loss_balance_lambdas) -> list[float]:
    """Require one explicit coefficient per AR block, in prediction order."""
    if getattr(generator, "prediction_mode", "stage") == "token":
        raise ValueError("block-scheduled loss requires stage/block prediction, not next-token prediction")
    blocks = generator._ar_position_blocks()
    if not blocks:
        raise ValueError("block-scheduled loss requires at least one AR block")
    if not isinstance(loss_balance_lambdas, (list, tuple)):
        raise ValueError("block-scheduled loss requires loss_balance_lambdas as a list")
    if len(loss_balance_lambdas) != len(blocks):
        raise ValueError(
            f"loss_balance_lambdas has {len(loss_balance_lambdas)} entries but the model has "
            f"{len(blocks)} AR blocks; provide one coefficient per block in prediction order"
        )
    try:
        values = [float(value) for value in loss_balance_lambdas]
    except (TypeError, ValueError) as exc:
        raise ValueError("loss_balance_lambdas must contain finite numbers in [0, 1]") from exc
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("loss_balance_lambdas must contain finite numbers in [0, 1]")
    return values


def balanced_ce_loss(
    ce_per_token: torch.Tensor,
    codes_list: list[torch.Tensor],
    generator,
    loss_balance: str = "token",
    loss_balance_lambda: float = 1.0,
    loss_balance_lambdas: list[float] | None = None,
) -> torch.Tensor:
    """Aggregate per-token CE with token/stage/block balancing.

    ``token`` reproduces the original objective exactly.  ``stage`` gives each
    predicted RVQ/scale stage equal weight.  ``block`` gives each AAR prediction
    block equal weight; for blockwise next-scale this corresponds to
    [pivot], [same-scale pair], ... decision units.  ``anchor-pair`` keeps the
    singleton anchor at its token-proportional total weight and distributes the
    remaining weight equally over the symmetric pair blocks.  For non-token
    modes, ``loss_balance_lambda`` interpolates between token CE (0) and the
    selected balanced aggregation (1).  ``block-scheduled`` uses one additional
    coefficient per AR block::

        L = L_token + sum_b lambda * lambda_b * (1/B - n_b/N) * mean_CE_b.

    A zero coefficient preserves that block's token-CE coefficient exactly.
    The weights are intentionally NOT renormalized: otherwise even zero-weight
    tail blocks would be rescaled.  Consequently the objective need not have
    unit total weight; compare runs using the separately logged token CE.
    """
    mode = _normalize_loss_balance(loss_balance)
    if mode != "block-scheduled" and loss_balance_lambdas is not None:
        raise ValueError("loss_balance_lambdas is only supported with loss_balance=block-scheduled")
    token_loss = ce_per_token.mean()
    if mode == "token":
        return token_loss

    balance_lambda = float(loss_balance_lambda)
    if not 0.0 <= balance_lambda <= 1.0:
        raise ValueError(
            f"loss_balance_lambda must be in [0, 1], got {loss_balance_lambda}"
        )

    block_lambdas = (
        _validate_block_lambdas(generator, loss_balance_lambdas)
        if mode == "block-scheduled" else None
    )
    ce_by_stage = _split_ce_by_codes(ce_per_token, codes_list)
    if mode == "stage" or getattr(generator, "prediction_mode", "stage") == "token":
        balanced_loss = torch.stack([stage_ce.mean() for stage_ce in ce_by_stage]).mean()
        return (1.0 - balance_lambda) * token_loss + balance_lambda * balanced_loss

    if mode in {"block", "block-scheduled", "anchor-pair"}:
        blocks = generator._ar_position_blocks()
        block_losses = []
        block_lengths = []
        for block in blocks:
            block_ce = torch.cat([ce_by_stage[int(stage_pos)] for stage_pos in block], dim=1)
            block_losses.append(block_ce.mean())
            block_lengths.append(int(block_ce.shape[1]))

        if mode == "block-scheduled":
            positions = [int(pos) for block in blocks for pos in block]
            if sorted(positions) != list(range(len(ce_by_stage))):
                raise ValueError("AR blocks must partition all target stages exactly once")
            means = torch.stack(block_losses)
            token_weights = means.new_tensor(block_lengths) / sum(block_lengths)
            coefficients = means.new_tensor(block_lambdas) * balance_lambda
            correction = (coefficients * (1.0 / len(blocks) - token_weights) * means).sum()
            return token_loss + correction

        if mode == "block" or len(block_losses) == 1:
            balanced_loss = torch.stack(block_losses).mean()
            return (1.0 - balance_lambda) * token_loss + balance_lambda * balanced_loss

        total_length = sum(block_lengths)
        anchor_weight = block_lengths[0] / total_length
        pair_loss = torch.stack(block_losses[1:]).mean()
        balanced_loss = anchor_weight * block_losses[0] + (1.0 - anchor_weight) * pair_loss
        return (1.0 - balance_lambda) * token_loss + balance_lambda * balanced_loss

    raise AssertionError(f"unreachable loss balance mode: {mode}")


def forward_aar_code_chunks(
    generator,
    vae,
    conditions,
    codes,
    ce_loss,
    loss_balance: str = "token",
    loss_balance_lambda: float = 1.0,
    loss_balance_lambdas: list[float] | None = None,
):
    generator_cfg = generator.module if hasattr(generator, "module") else generator
    logits_chunks = []
    label_chunks = []
    ce_chunks = []
    balanced_loss_chunks = []
    prev_cond = None

    for chunk_idx, num_chunks, chunk_codes in iter_aar_code_chunks(codes, generator_cfg):
        chunk_cond = generator_cfg._compose_chunk_condition(
            label_B=conditions,
            prev_chunk_condition_BD=prev_cond,
            chunk_idx=chunk_idx,
            num_chunks=num_chunks,
            prev_condition_weight=0.5,
            position_weight=0.1,
        )
        aar_input, labels, codes_list = build_aar_batch_inputs(generator_cfg, vae, chunk_codes)
        logits = generator(chunk_cond, aar_input)
        assert logits.shape[:2] == labels.shape, \
            f"chunk={chunk_idx}: logits={tuple(logits.shape)} labels={tuple(labels.shape)} shape mismatch"
        logits_chunks.append(logits)
        label_chunks.append(labels)
        ce_per_token = ce_loss(logits, codes_list)
        ce_chunks.append(ce_per_token)
        balanced_loss_chunks.append(
            balanced_ce_loss(
                ce_per_token,
                codes_list,
                generator_cfg,
                loss_balance,
                loss_balance_lambda,
                loss_balance_lambdas,
            )
        )
        prev_cond = chunk_cond.detach()

    if not logits_chunks:
        raise RuntimeError(
            f"No full AAR chunks produced: max_code_len={max(c.shape[-1] for c in codes)}, "
            f"frame_size={generator_cfg.frame_size}"
        )

    return (
        torch.cat(logits_chunks, dim=1),
        torch.cat(label_chunks, dim=1),
        torch.cat(ce_chunks, dim=1),
        torch.stack(balanced_loss_chunks).mean(),
    )


def backward_aar_code_chunks_streaming(
    generator,
    vae,
    conditions,
    codes,
    ce_loss,
    accel,
    loss_balance: str = "token",
    loss_balance_lambda: float = 1.0,
    loss_balance_lambdas: list[float] | None = None,
):
    """Forward/backward AAR chunks one at a time to avoid chunk-count OOM.

    ``forward_aar_code_chunks`` is convenient for validation metrics, but it keeps
    every chunk's logits/loss graph alive until the final backward pass.  For long
    audio this scales activation/logit memory roughly with the number of chunks.

    This training helper first counts the total number of target tokens, then runs
    each chunk independently and immediately backpropagates its token-normalized CE
    contribution.  Only scalar metric accumulators survive across chunks.
    """
    generator_cfg = generator.module if hasattr(generator, "module") else generator

    total_tokens = 0
    num_chunks_seen = 0
    for _, _, chunk_codes in iter_aar_code_chunks(codes, generator_cfg):
        _, labels, _ = build_aar_batch_inputs(generator_cfg, vae, chunk_codes)
        total_tokens += labels.numel()
        num_chunks_seen += 1

    if total_tokens == 0:
        raise RuntimeError(
            f"No full AAR chunks produced: max_code_len={max(c.shape[-1] for c in codes)}, "
            f"frame_size={generator_cfg.frame_size}"
        )

    token_loss_sum_detached = conditions.new_zeros(())
    balanced_loss_sum_detached = conditions.new_zeros(())
    correct_detached = conditions.new_zeros(())
    prev_cond = None
    vocab_size = None

    for chunk_idx, num_chunks, chunk_codes in iter_aar_code_chunks(codes, generator_cfg):
        chunk_cond = generator_cfg._compose_chunk_condition(
            label_B=conditions,
            prev_chunk_condition_BD=prev_cond,
            chunk_idx=chunk_idx,
            num_chunks=num_chunks,
            prev_condition_weight=0.5,
            position_weight=0.1,
        )
        aar_input, labels, codes_list = build_aar_batch_inputs(generator_cfg, vae, chunk_codes)
        logits = generator(chunk_cond, aar_input)
        assert logits.shape[:2] == labels.shape, \
            f"chunk={chunk_idx}: logits={tuple(logits.shape)} labels={tuple(labels.shape)} shape mismatch"

        ce_per_token = ce_loss(logits, codes_list)
        if _normalize_loss_balance(loss_balance) == "token":
            chunk_loss = ce_per_token.sum() / total_tokens
        else:
            chunk_loss = balanced_ce_loss(
                ce_per_token,
                codes_list,
                generator_cfg,
                loss_balance,
                loss_balance_lambda,
                loss_balance_lambdas,
            ) / num_chunks_seen
        accel.backward(chunk_loss)

        with torch.no_grad():
            token_loss_sum_detached += ce_per_token.sum().detach()
            balanced_loss_sum_detached += balanced_ce_loss(
                ce_per_token.detach(),
                codes_list,
                generator_cfg,
                loss_balance,
                loss_balance_lambda,
                loss_balance_lambdas,
            )
            correct_detached += (logits.argmax(dim=-1) == labels.to(logits.device)).float().sum()
            vocab_size = logits.shape[-1]

        prev_cond = chunk_cond.detach()

    token_loss = token_loss_sum_detached / total_tokens
    balanced_loss = balanced_loss_sum_detached / num_chunks_seen
    loss = token_loss if _normalize_loss_balance(loss_balance) == "token" else balanced_loss
    acc = correct_detached / total_tokens
    return loss, token_loss, acc, int(total_tokens), int(vocab_size), int(num_chunks_seen)


@argbind.bind("train", "val")
def build_transform(
    augment_prob: float = 1.0,
    preprocess: list = ["Identity"],
    augment: list = ["Identity"],
    postprocess: list = ["Identity"],
):
    to_tfm = lambda l: [getattr(tfm, x)() for x in l]
    preprocess = transforms.Compose(*to_tfm(preprocess), name="preprocess")
    augment = transforms.Compose(*to_tfm(augment), name="augment", prob=augment_prob)
    postprocess = transforms.Compose(*to_tfm(postprocess), name="postprocess")
    transform = transforms.Compose(preprocess, augment, postprocess)
    return transform


@argbind.bind("train", "val", "test")
def build_dataset(
    sample_rate: int,
    folders: dict = None,
):
    # Give one loader per key/value of dictionary, where
    # value is a list of folders. Create a dataset for each one.
    # Concatenate the datasets with ConcatDataset, which
    # cycles through them.
    datasets = []
    for _, v in folders.items():
        loader = AudioLoader(sources=v)
        transform = build_transform()
        dataset = AudioDataset(loader, sample_rate, transform=transform)
        datasets.append(dataset)

    dataset = ConcatDataset(datasets)
    dataset.transform = transform
    return dataset


@dataclass
class State:
    generator: AAR # type:ignore
    vae: wnac.model.WNAC # type:ignore
    cond_processor: ClapProcessor
    cond_model: ClapModel
    
    ce_loss: losses.CELoss # type:ignore
    
    optimizer_g: AdamW # type:ignore
    scheduler_g: WarmupLin0LR # type:ignore

    train_data: AudioDataset # type:ignore
    val_data: AudioDataset # type:ignore

    tracker: Tracker
    
    ema_g: ModelEMA


@argbind.bind(without_prefix=True)
def load(
    args,
    accel: ml.Accelerator,
    tracker: Tracker,
    save_path: str,
    vae_path: str,
    resume: bool = False,
    tag: str = "latest",
    load_weights: bool = False
):
    generator, g_extra = None, {}

    if resume:
        kwargs = {
            "folder": f"{save_path}/{tag}",
            "map_location": "cpu",
            "package": not load_weights,
            "weights_only": False
        }
        tracker.print(f"Resuming from {str(Path('.').absolute())}/{kwargs['folder']}")
        if (Path(kwargs["folder"]) / "aar").exists():
            generator, g_extra = AAR.load_from_folder(**kwargs)

    if generator is None:
        vae = load_model(load_path=vae_path)
        generator = AAR(vae_local=vae)
        generator.init_weights(init_adaln=0.5, init_adaln_gamma=1e-5, init_head=0.02, init_std=-1)

    balance_mode = _normalize_loss_balance(args.get("loss_balance", "token"))
    block_lambdas = args.get("loss_balance_lambdas")
    if balance_mode == "block-scheduled":
        block_lambdas = _validate_block_lambdas(generator, block_lambdas)
        strength = float(args.get("loss_balance_lambda", 1.0))
        if not 0.0 <= strength <= 1.0:
            raise ValueError("loss_balance_lambda must be in [0, 1]")
        tracker.print(
            f"Block-scheduled CE: effective lambdas={[strength * x for x in block_lambdas]}; "
            "zero entries retain token-CE weights; no weight renormalization"
        )
    elif block_lambdas is not None:
        raise ValueError("loss_balance_lambdas is only supported with loss_balance=block-scheduled")

    cond_processor = ClapProcessor.from_pretrained("laion/larger_clap_general")
    cond_model = ClapModel.from_pretrained("laion/larger_clap_general")

    tracker.print(generator)
    tracker.print(generator.vae_proxy[0])
    tracker.print(cond_processor)
    tracker.print(cond_model)
            
    generator = accel.prepare_model(generator)
    vae = accel.prepare_model(accel.unwrap(generator).vae_proxy[0])
    cond_model = accel.prepare_model(cond_model)
    
    ema_g = None
    
    if args["use_ema"]:
        ema_g = ModelEMA(accel.unwrap(generator), decay=args["ema_decay"])

    with argbind.scope(args, "generator"):
        optimizer_g = AdamW(generator.parameters(), use_zero=accel.use_ddp)
        scheduler_g = WarmupLin0LR(optimizer_g, args["num_iters"])

    if "optimizer.pth" in g_extra:
        optimizer_g.load_state_dict(g_extra["optimizer.pth"])
    if "scheduler.pth" in g_extra:
        scheduler_g.load_state_dict(g_extra["scheduler.pth"])
    if "tracker.pth" in g_extra:
        tracker.load_state_dict(g_extra["tracker.pth"])
    if "ema_g.pth" in g_extra:
        ema_g.load_state_dict(g_extra["ema_g.pth"])

    sample_rate = accel.unwrap(vae).sample_rate
    
    with argbind.scope(args, "train"):
        train_data = build_dataset(sample_rate)
    with argbind.scope(args, "val"):
        val_data = build_dataset(sample_rate)

    ce_loss = losses.CELoss(reduction='none')

    return State(
        generator=generator,
        vae=vae,
        cond_processor=cond_processor,
        cond_model=cond_model,
        ce_loss = ce_loss,
        optimizer_g=optimizer_g,
        scheduler_g=scheduler_g,
        tracker=tracker,
        train_data=train_data,
        val_data=val_data,
        ema_g=ema_g
    )

@timer()
@torch.no_grad()
def val_loop(
    batch,
    state,
    accel,
    duration,
    tracker,
    loss_balance: str = "token",
    loss_balance_lambda: float = 1.0,
    data_protocol: str = "fixed_full_condition",
    loss_balance_lambdas: list[float] | None = None,
):
    state.generator.eval()
    state.vae.eval()
    state.cond_model.eval()

    batch = util.prepare_batch(batch, accel.device)

    signal: AudioSignal = state.val_data.transform(
        batch["signal"].clone(), **batch["transform_args"]
    )
    segment: AudioSignal = salient_excerpt(signal, duration=duration)

    vae = accel.unwrap(state.vae)
    cond_model = accel.unwrap(state.cond_model)
    generator = accel.unwrap(state.generator)
    # Some packaged checkpoints have an older forward() that applies CFG
    # condition dropout even in eval mode.  Force deterministic validation and
    # restore the training value before returning.
    train_cond_drop_rate = float(getattr(generator, "cond_drop_rate", 0.0))
    generator.cond_drop_rate = 0.0

    protocol = normalize_data_protocol(data_protocol)
    if protocol == "fixed_full_condition":
        cond_audio = clap_audio_list(signal, sample_rate=48000)
        codec_audio = codec_audio_data(segment, vae.sample_rate, accel.device)
    else:
        # Preserve the original validation path for paper-result reproducibility.
        cond_audio = [d.squeeze(0).cpu().numpy() for d in segment.resample(48000).audio_data]
        codec_audio = segment.resample(vae.sample_rate).audio_data

    # ---- cond ----
    cond = state.cond_processor(
        audio=cond_audio,
        return_tensors="pt",
        sampling_rate=48000,
    )
    conditions = get_clap_audio_features(
        cond_model,
        input_features=cond["input_features"].to(accel.device),
        is_longer=cond["is_longer"].to(accel.device),
    )

    # ---- codes ----
    _, codes, *_ = vae.encode(
        vae.preprocess(codec_audio, vae.sample_rate)
    )

    def compute_metrics(logits, labels, ce_per_token, balanced_loss, prefix: str | None):
        """
        logits: [B, L, V]
        returns dict with keys prefixed
        """
        B, L, V = logits.shape

        token_loss = ce_per_token.mean()
        loss = balanced_loss

        bpt = loss / math.log(2.0)

        K_eff = getattr(vae, "codebook_size", V)
        uniform_bpt = math.log2(float(K_eff))
        rel_gain = 1.0 - (bpt / uniform_bpt)

        logits_flat = logits.view(-1, V)
        labels_flat = labels.view(-1).to(logits_flat.device)

        assert logits_flat.size(0) == labels_flat.size(0), \
            f"{prefix}: logits_flat={logits_flat.size(0)} labels_flat={labels_flat.size(0)} mismatch"

        preds = logits_flat.argmax(dim=-1)
        acc = (preds == labels_flat).float().mean()

        if prefix is not None:
            out = {
                f"loss/{prefix}": loss.detach(),
                f"loss/{prefix}/token": token_loss.detach(),
                f"bpt/{prefix}/total": bpt.detach(),
                f"rel_gain/{prefix}": rel_gain.detach(),
                f"acc/{prefix}": acc.detach(),
            }
        else:
            out = {
                f"loss": loss.detach(),
                f"loss/token": token_loss.detach(),
                f"bpt/total": bpt.detach(),
                f"rel_gain": rel_gain.detach(),
                f"acc": acc.detach(),
            }

        if _normalize_loss_balance(loss_balance) == "block-scheduled":
            key = f"loss/{prefix}/balance_correction" if prefix is not None else "loss/balance_correction"
            out[key] = (loss - token_loss).detach()
        return out

    # ---- RAW forward ----
    logits_raw, labels_raw, ce_raw, balanced_raw = forward_aar_code_chunks(
        generator,
        vae,
        conditions,
        codes,
        state.ce_loss,
        loss_balance,
        loss_balance_lambda,
        loss_balance_lambdas,
    )
    out = compute_metrics(logits_raw, labels_raw, ce_raw, balanced_raw, prefix=("raw" if state.ema_g is not None else None))

    # ---- EMA forward (있으면) ----
    if state.ema_g is not None:
        with state.ema_g.apply_to(generator):
            logits_ema, labels_ema, ce_ema, balanced_ema = forward_aar_code_chunks(
                generator,
                vae,
                conditions,
                codes,
                state.ce_loss,
                loss_balance,
                loss_balance_lambda,
                loss_balance_lambdas,
            )
        out.update(compute_metrics(logits_ema, labels_ema, ce_ema, balanced_ema, prefix="ema"))
    else:
        # EMA 없으면 raw만
        pass

    generator.cond_drop_rate = train_cond_drop_rate
    return out


@timer()
def train_loop(
    state,
    batch,
    accel,
    duration,
    tracker,
    num_iters,
    loss_balance: str = "token",
    loss_balance_lambda: float = 1.0,
    data_protocol: str = "fixed_full_condition",
    loss_balance_lambdas: list[float] | None = None,
):
    state.generator.train()
    state.vae.eval()
    state.cond_model.eval()
    output = {}
    
    batch = util.prepare_batch(batch, accel.device)
    with torch.no_grad():
        signal: AudioSignal = state.train_data.transform(
            batch["signal"].clone(), **batch["transform_args"]
        )
        segment: AudioSignal = salient_excerpt(signal, duration=duration)

        vae = accel.unwrap(state.vae)
        cond_model = accel.unwrap(state.cond_model)
        generator = accel.unwrap(state.generator)

        protocol = normalize_data_protocol(data_protocol)
        if protocol == "fixed_full_condition":
            cond_audio = clap_audio_list(signal, sample_rate=48000)
            codec_audio = codec_audio_data(segment, vae.sample_rate, accel.device)
        else:
            # This intentionally retains the pre-fix in-place crop/resample path.
            cond_audio = [
                data.squeeze(0).cpu().numpy()
                for data in segment.resample(48000).audio_data
            ]
            codec_audio = segment.audio_data

        cond = state.cond_processor(
            audio=cond_audio,
            return_tensors="pt",
            sampling_rate=48000,
        )
        _, codes, _, _, _, _ = vae.encode(
            vae.preprocess(codec_audio, vae.sample_rate)
        )
        
        conditions = get_clap_audio_features(cond_model, input_features=cond['input_features'].to(accel.device), is_longer=cond['is_longer'].to(accel.device))

    state.optimizer_g.zero_grad()
    with accel.autocast():
        loss, token_loss, acc, total_tokens, vocab_size, num_chunks_seen = backward_aar_code_chunks_streaming(
            state.generator,
            vae,
            conditions,
            codes,
            state.ce_loss,
            accel,
            loss_balance,
            loss_balance_lambda,
            loss_balance_lambdas,
        )
        output["loss"] = loss.detach()
        output["loss/token"] = token_loss.detach()
        if _normalize_loss_balance(loss_balance) == "block-scheduled":
            output["loss/balance_correction"] = (loss - token_loss).detach()
            for block_idx, coefficient in enumerate(loss_balance_lambdas):
                output[f"other/loss_balance_lambda/block_{block_idx:02d}"] = torch.tensor(
                    float(loss_balance_lambda) * float(coefficient), device=accel.device
                )

        # 2-1. bits per token (CE 결과 재사용)
        bpt = loss / math.log(2.0)

        # 2-2. uniform 대비 relative gain
        K_eff = getattr(vae, "codebook_size", vocab_size)
        uniform_bpt = math.log2(float(K_eff))
        rel_gain = 1.0 - (bpt / uniform_bpt)

        output["bpt/total"] = bpt.detach()
        output["rel_gain"] = rel_gain.detach()
        output["acc"] = acc.detach()
        output["other/aar_tokens"] = torch.tensor(float(total_tokens), device=accel.device)
        output["other/aar_chunks"] = torch.tensor(float(num_chunks_seen), device=accel.device)
        output["other/loss_balance_lambda"] = torch.tensor(
            float(loss_balance_lambda), device=accel.device
        )

    accel.scaler.unscale_(state.optimizer_g)
    output["other/grad_norm"] = torch.nn.utils.clip_grad_norm_(
        state.generator.parameters(), 2.
    )
    accel.step(state.optimizer_g)
    state.scheduler_g.step()
    accel.update()
    
    if state.ema_g is not None:
        state.ema_g.update(accel.unwrap(state.generator))

    output["other/learning_rate"] = state.optimizer_g.param_groups[0]["lr"]
    output["other/batch_size"] = signal.batch_size * accel.world_size

    return {k: v for k, v in sorted(output.items())}


def checkpoint(state, save_iters, save_path, use_ema):
    metadata = {"logs": state.tracker.history}

    tags = ["latest"]
    state.tracker.print(f"Saving to {str(Path('.').absolute())}")
    if state.tracker.is_best("val", "loss/ema" if use_ema else "loss"):
        state.tracker.print(f"Best generator so far")
        tags.append("best")
    if state.tracker.step in save_iters:
        tags.append(f"{state.tracker.step // 1000}k")

    for tag in tags:
        generator_extra = {
            "optimizer.pth": state.optimizer_g.state_dict(),
            "scheduler.pth": state.scheduler_g.state_dict(),
            "tracker.pth": state.tracker.state_dict(),
            "metadata.pth": metadata,
        }
        if state.ema_g is not None:
            generator_extra["ema_g.pth"] = state.ema_g.state_dict()
        accel.unwrap(state.generator).metadata = metadata
        accel.unwrap(state.generator).save_to_folder(
            f"{save_path}/{tag}", generator_extra
        )

@torch.no_grad()
def save_samples(
    state,
    duration,
    val_idx,
    writer,
    tracker,
    data_protocol: str = "fixed_full_condition",
):
    state.tracker.print("Saving audio samples to TensorBoard")
    state.generator.eval()
    state.cond_model.eval()

    samples = [state.val_data[idx] for idx in val_idx]
    batch = state.val_data.collate(samples)
    batch = util.prepare_batch(batch, accel.device)
    
    signal = state.train_data.transform(
        batch["signal"].clone(), **batch["transform_args"]
    )
    
    segment: AudioSignal = salient_excerpt(signal, duration=duration)
    
    vae = accel.unwrap(state.vae)
    generator = accel.unwrap(state.generator)

    if getattr(generator, "prediction_mode", "stage") == "token":
        state.tracker.print("Skipping AAR sample generation for prediction_mode=token (training/validation metrics only).")
        return
    
    protocol = normalize_data_protocol(data_protocol)
    if protocol == "fixed_full_condition":
        cond_audio = clap_audio_list(signal, sample_rate=48000)
        codec_audio = codec_audio_data(segment, vae.sample_rate, accel.device)
    else:
        cond_audio = [
            data.squeeze(0).cpu().numpy()
            for data in segment.resample(48000).audio_data
        ]
        codec_audio = segment.audio_data

    cond = state.cond_processor(
        audio=cond_audio,
        return_tensors="pt",
        sampling_rate=48000,
    )
    conditions = get_clap_audio_features(accel.unwrap(state.cond_model), input_features=cond['input_features'].to(accel.device), is_longer=cond['is_longer'].to(accel.device))
    _, codes, _, _, _, _ = vae.encode(vae.preprocess(codec_audio, vae.sample_rate))
    first_chunk = next(iter_aar_code_chunks(codes, generator))[2]
    aar_input, _, _ = build_aar_batch_inputs(generator, vae, first_chunk)
    target_samples = int(round(duration * signal.sample_rate))

    if state.ema_g is not None:
        with state.ema_g.apply_to(generator):
            out = generator.autoregressive_infer_cfg_chunked(
                B=len(conditions), label_B=conditions.to(accel.device),
                target_samples=target_samples,
                cfg=4.0,
                top_k=max(1, int(accel.unwrap(state.vae).codebook_size * 0.06)),
                top_p=0.95, g_seed=42
            )
            out_tf = generator.autoregressive_infer_teacher_forcing(
                label_B=conditions.to(accel.device),
                x_BLCv_wo_first_l=aar_input,
            )
    else:
        out = generator.autoregressive_infer_cfg_chunked(B=len(conditions), label_B=conditions.to(accel.device), target_samples=target_samples, cfg=4.0, top_k=max(1, int(accel.unwrap(state.vae).codebook_size * 0.06)), top_p=0.95, g_seed=42)
        out_tf = generator.autoregressive_infer_teacher_forcing(
            label_B=conditions.to(accel.device),
            x_BLCv_wo_first_l=aar_input,
        )
    
    generated = AudioSignal(out, signal.sample_rate)
    generated_tf = AudioSignal(out_tf, signal.sample_rate)

    audio_dict = {"generated": generated, "generated_tf": generated_tf}
    if state.tracker.step == 0:
        audio_dict["signal"] = signal

    for k, v in audio_dict.items():
        for nb in range(v.batch_size):
            v[nb].cpu().write_audio_to_tb(
                f"{k}/sample_{nb}.wav", writer, state.tracker.step
            )

def validate(
    state,
    val_dataloader,
    accel,
    duration,
    tracker,
    loss_balance: str = "token",
    loss_balance_lambda: float = 1.0,
    data_protocol: str = "fixed_full_condition",
    loss_balance_lambdas: list[float] | None = None,
):
    # 1) 원래 CE/bpt/acc용 validation
    for batch in val_dataloader:
        output = val_loop(
            batch,
            state,
            accel,
            duration,
            tracker,
            loss_balance,
            loss_balance_lambda,
            data_protocol,
            loss_balance_lambdas,
        )

    if hasattr(state.optimizer_g, "consolidate_state_dict"):
        state.optimizer_g.consolidate_state_dict()

    return output

@argbind.bind(without_prefix=True)
def train(
    args,
    accel: ml.Accelerator,
    seed: int = 0,
    save_path: str = "ckpt",
    vae_path: str = "ckpt",
    num_iters: int = 250000,
    save_iters: list = [10000, 50000, 100000, 200000],
    sample_freq: int = 10000,
    valid_freq: int = 1000,
    batch_size: int = 12,
    val_batch_size: int = 10,
    num_workers: int = 8,
    val_idx: list = [0, 1, 2, 3, 4, 5, 6, 7],
    loss_balance: str = "token",
    loss_balance_lambda: float = 1.0,
    loss_balance_lambdas: List[float] = None,
):
    util.seed(seed)
    Path(save_path).mkdir(exist_ok=True, parents=True)
    writer = (
        SummaryWriter(log_dir=f"{save_path}/logs") if accel.local_rank == 0 else None
    )
    tracker = Tracker(
        writer=writer, log_file=f"{save_path}/log.txt", rank=accel.local_rank
    )

    state = load(args, accel, tracker, save_path, vae_path)
    
    train_dataloader = accel.prepare_dataloader(
        state.train_data,
        start_idx=state.tracker.step * batch_size,
        num_workers=num_workers,
        batch_size=batch_size,
        collate_fn=state.train_data.collate,
    )
    train_dataloader = get_infinite_loader(train_dataloader)
    val_dataloader = accel.prepare_dataloader(
        state.val_data,
        start_idx=0,
        num_workers=num_workers,
        batch_size=val_batch_size,
        collate_fn=state.val_data.collate,
        persistent_workers=True if num_workers > 0 else False,
    )

    # Wrap the functions so that they neatly track in TensorBoard + progress bars
    # and only run when specific conditions are met.
    global train_loop, val_loop, validate, save_samples, checkpoint
    train_loop = tracker.log("train", "value", history=False)(
        tracker.track("train", num_iters, completed=state.tracker.step)(train_loop)
    )
    val_loop = tracker.track("val", len(val_dataloader))(val_loop)
    validate = tracker.log("val", "mean")(validate)

    # These functions run only on the 0-rank process
    save_samples = when(lambda: accel.local_rank == 0)(save_samples)
    checkpoint = when(lambda: accel.local_rank == 0)(checkpoint)

    with tracker.live:
        for tracker.step, batch in enumerate(train_dataloader, start=tracker.step):
            train_loop(
                state,
                batch,
                accel,
                args['duration'],
                tracker,
                num_iters,
                args.get("loss_balance", "token"),
                args.get("loss_balance_lambda", 1.0),
                args.get("data_protocol", "fixed_full_condition"),
                loss_balance_lambdas=args.get("loss_balance_lambdas"),
            )

            last_iter = (
                tracker.step == num_iters - 1 if num_iters is not None else False
            )
            if tracker.step % sample_freq == 0 or last_iter:
                save_samples(
                    state,
                    args['duration'],
                    val_idx,
                    writer,
                    tracker,
                    args.get("data_protocol", "fixed_full_condition"),
                )

            if tracker.step % valid_freq == 0 or last_iter:
                validate(
                    state,
                    val_dataloader,
                    accel,
                    args['duration'],
                    tracker,
                    args.get("loss_balance", "token"),
                    args.get("loss_balance_lambda", 1.0),
                    args.get("data_protocol", "fixed_full_condition"),
                    loss_balance_lambdas=args.get("loss_balance_lambdas"),
                )
                checkpoint(state, save_iters, save_path, args["use_ema"])
                # Reset validation progress bar, print summary since last validation.
                tracker.done("val", f"Iteration {tracker.step}")

            if last_iter:
                break


if __name__ == "__main__":
    args = argbind.parse_args()
    args["args.debug"] = int(os.getenv("LOCAL_RANK", 0)) == 0
    with argbind.scope(args):
        with Accelerator() as accel:
            if accel.local_rank != 0:
                sys.tracebacklimit = 0
            train(args, accel)
