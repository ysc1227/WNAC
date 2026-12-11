"""Compatibility wrapper for the official SNAC checkpoints.

The released SNAC models expose a compact API:

    codes = model.encode(audio)
    audio = model.decode(codes)

The local AAR training code expects an WNAC-like frozen codec instead:

    z, codes, latents, commitment_loss, codebook_loss, aux_loss = codec.encode(...)
    codec.quantizer.get_aar_input(...)
    codec.quantizer.get_aar_target_codes(...)
    codec.quantizer.decode_stage_to_full(...)

This module adapts the official SNAC package without changing the released
weights.  The quantizer ordering is the native SNAC coarse-to-fine ordering:
vq_strides [8, 4, 2, 1] -> relative code rates [1/8, 1/4, 1/2, 1].
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn


class OfficialSNACQuantizerAdapter:
    """A small WNAC/AAR-facing facade around SNAC's quantizer."""

    def __init__(
        self,
        quantizer,
        *,
        latent_dim: int,
        codebook_size: int,
        codebook_dim: int,
        vq_strides: List[int],
        rvq_frame_size: int,
    ):
        self.base = quantizer
        self.quantizers = quantizer.quantizers
        self.n_codebooks = int(len(vq_strides))
        self.latent_dim = int(latent_dim)
        self.codebook_size = int(codebook_size)
        self.bins = int(codebook_size)
        self.codebook_dim = int(codebook_dim)
        self.vq_strides = [int(s) for s in vq_strides]
        self.scale_factors = [1.0 / float(s) for s in self.vq_strides]
        self.scale_factor = self.scale_factors
        self.ar_input_seq = list(range(self.n_codebooks))
        self.ar_stage_blocks = [[i] for i in self.ar_input_seq]
        self.rvq_frame_size = int(rvq_frame_size)
        self.frame_size = int(rvq_frame_size)

    def __call__(self, *args, **kwargs):
        return self.base(*args, **kwargs)

    def to(self, *args, **kwargs):
        self.base.to(*args, **kwargs)
        return self

    def eval(self):
        self.base.eval()
        return self

    def train(self, mode: bool = True):
        self.base.train(mode)
        return self

    def _stage_to_full(self, code: torch.Tensor, stage_idx: int, full_len: int) -> torch.Tensor:
        """Decode one SNAC stage contribution to the full latent timeline."""
        quantizer = self.quantizers[int(stage_idx)]
        z_p_i = quantizer.decode_code(code)
        z_q_i = quantizer.out_proj(z_p_i)

        # Official SNAC reconstructs a lower-rate stage by repeating by its VQ
        # stride.  When AAR uses an arbitrary/padded frame size, make the final
        # length explicit so all stages can be accumulated safely.
        stride = int(getattr(quantizer, "stride", self.vq_strides[int(stage_idx)]))
        if stride > 1:
            z_q_i = z_q_i.repeat_interleave(stride, dim=-1)
        if z_q_i.shape[-1] != int(full_len):
            z_q_i = F.interpolate(z_q_i, size=int(full_len), mode="nearest")
        return z_q_i

    def _stage_order(self, use_scalewise: bool) -> List[int]:
        return self.ar_input_seq if use_scalewise else list(range(self.n_codebooks))

    def get_aar_input(
        self,
        codes: List[torch.Tensor],
        use_offset: bool = False,
        use_scalewise: bool = True,
        use_blockwise: bool = True,
    ) -> List[torch.Tensor]:
        if use_offset:
            raise NotImplementedError("Official SNAC AAR adapter does not support use_offset=True")

        order = self._stage_order(bool(use_scalewise))
        full_len = max(int(c.shape[-1]) for c in codes)
        z_q = None
        out = []

        # SNAC has one stage per scale, so blockwise and sequential scale-order
        # are equivalent.  Keep the argument for API compatibility.
        del use_blockwise

        for cur_pos, stage_idx in enumerate(order[:-1]):
            stage_full = self._stage_to_full(codes[stage_idx], stage_idx, full_len)
            z_q = stage_full if z_q is None else z_q + stage_full
            next_stage_idx = order[cur_pos + 1]
            next_len = int(codes[next_stage_idx].shape[-1])
            next_map = F.interpolate(z_q, size=next_len, mode="area")
            out.append(next_map.transpose(1, 2).contiguous())
        return out

    def get_aar_target_codes(
        self,
        codes: List[torch.Tensor],
        use_offset: bool = False,
        use_scalewise: bool = True,
    ) -> List[torch.Tensor]:
        if use_offset:
            raise NotImplementedError("Official SNAC AAR adapter does not support use_offset=True")
        return [codes[i] for i in self._stage_order(bool(use_scalewise))]

    def decode_stage_to_full(
        self,
        x: torch.Tensor,
        stage_pos: int,
        H: int,
        use_offset: bool = False,
        use_scalewise: bool = True,
    ) -> torch.Tensor:
        if use_offset:
            raise NotImplementedError("Official SNAC AAR adapter does not support use_offset=True")
        stage_idx = self._stage_order(bool(use_scalewise))[int(stage_pos)]
        return self._stage_to_full(x, stage_idx, int(H))

    def _apply_quant_resi(self, stage_idx: int, h: torch.Tensor) -> torch.Tensor:
        # SNAC does not use WNAC's quant_resi modules; keep this for token-mode
        # compatibility with the shared AAR helper code.
        del stage_idx
        return h

    def from_codes(self, codes: List[torch.Tensor]) -> torch.Tensor:
        return self.base.from_codes(codes)


class OfficialSNACCodec(nn.Module):
    """WNAC-like wrapper around a released SNAC model."""

    def __init__(self, snac_model, source_path: Path):
        super().__init__()
        self.model = snac_model
        self.source_path = str(source_path)

        self.sample_rate = int(getattr(snac_model, "sampling_rate"))
        self.sampling_rate = self.sample_rate
        self.encoder_rates = [int(v) for v in getattr(snac_model, "encoder_rates")]
        self.decoder_rates = [int(v) for v in getattr(snac_model, "decoder_rates")]
        self.hop_length = int(getattr(snac_model, "hop_length"))
        self.attn_window_size = int(getattr(snac_model, "attn_window_size") or 1)
        self.latent_dim = int(getattr(snac_model, "latent_dim"))
        self.dimension = self.latent_dim
        self.codebook_size = int(getattr(snac_model, "codebook_size"))
        self.codebook_dim = int(getattr(snac_model, "codebook_dim"))
        self.vq_strides = [int(v) for v in getattr(snac_model, "vq_strides")]
        self.n_codebooks = int(getattr(snac_model, "n_codebooks"))
        self.use_wavescale = False

        # For one-second AAR, match the full-rate code length produced by
        # SNAC.preprocess(): pad to hop_length * lcm(vq_strides[0], attn_window).
        lcm = math.lcm(self.vq_strides[0], self.attn_window_size)
        self.rvq_frame_size = int(math.ceil(self.sample_rate / (self.hop_length * lcm)) * lcm)
        self.frame_size = self.rvq_frame_size

        self.quantizer = OfficialSNACQuantizerAdapter(
            snac_model.quantizer,
            latent_dim=self.latent_dim,
            codebook_size=self.codebook_size,
            codebook_dim=self.codebook_dim,
            vq_strides=self.vq_strides,
            rvq_frame_size=self.rvq_frame_size,
        )

    def preprocess(self, audio_data: torch.Tensor, sample_rate: Optional[int] = None) -> torch.Tensor:
        if sample_rate is not None and int(sample_rate) != self.sample_rate:
            raise ValueError(
                f"Official SNAC wrapper expected {self.sample_rate} Hz audio, got {sample_rate} Hz"
            )
        return self.model.preprocess(audio_data)

    def encode(self, audio_data: torch.Tensor, n_quantizers: Optional[int] = None):
        if n_quantizers is not None and int(n_quantizers) != self.n_codebooks:
            raise NotImplementedError("Official SNAC wrapper only supports all codebooks")
        audio_data = self.model.preprocess(audio_data)
        z = self.model.encoder(audio_data)
        z_q, codes = self.model.quantizer(z)
        zero = z_q.new_zeros(())
        return z_q, codes, None, zero, zero, zero

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.model.decoder(z)

    def fhat_to_audio(self, fhat: torch.Tensor) -> torch.Tensor:
        return self.decode(fhat)

    def forward(self, audio_data: torch.Tensor, sample_rate: Optional[int] = None, n_quantizers: Optional[int] = None):
        length = int(audio_data.shape[-1])
        z, codes, latents, commitment_loss, codebook_loss, aux_loss = self.encode(
            self.preprocess(audio_data, sample_rate), n_quantizers=n_quantizers
        )
        audio = self.decode(z)[..., :length]
        return {
            "audio": audio,
            "z": z,
            "codes": codes,
            "latents": latents,
            "vq/commitment_loss": commitment_loss,
            "vq/codebook_loss": codebook_loss,
            "vq/aux_loss": aux_loss,
        }


def try_load_official_snac(load_path: str | Path | None):
    """Return an OfficialSNACCodec when `load_path` points to a SNAC HF folder."""
    if load_path is None:
        return None

    path = Path(load_path)
    if not path.is_dir():
        return None
    if not (path / "config.json").exists() or not (path / "pytorch_model.bin").exists():
        return None

    try:
        from snac import SNAC
    except Exception as exc:  # pragma: no cover - depends on runtime env
        raise ImportError(
            "Official SNAC checkpoint detected, but the `snac` package is not installed. "
            "Install it with `python -m pip install snac>=1.2.1`."
        ) from exc

    model = SNAC.from_pretrained(str(path))
    return OfficialSNACCodec(model, path)
