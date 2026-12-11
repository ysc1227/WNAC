# Third-party code, models and data

The top-level [MIT license](LICENSE) covers original WNAC contributions and
identified MIT-licensed portions. It does not relicense Apache-2.0 portions,
externally supplied artifacts, or upstream code whose permission has not been
established. Source-specific notices and the terms below take precedence for
their respective portions. The upstream links were checked on 2026-12-11.

## Included or adapted source

| Source | Local components | Terms and retained notice |
| --- | --- | --- |
| [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec) | DAC-style codec/backbone, projected VQ and codec utilities in `wnac/model`, `wnac/nn/quantize.py`, `wnac/nn/layers.py`, `wnac/utils` | MIT; Copyright (c) 2023-present, Descript. [License copy](LICENSES/Descript-MIT.txt). |
| [Descript AudioTools](https://github.com/descriptinc/audiotools) | Adapted metric/loss implementations in `wnac/nn/loss.py`; upstream revision links remain in docstrings | MIT; Descript. [License copy](LICENSES/Descript-MIT.txt). |
| [EnCodec](https://github.com/facebookresearch/encodec) / [AudioCraft](https://github.com/facebookresearch/audiocraft) | Meta-derived convolution, normalization, SEANet, LSTM, transformer and audio utilities | MIT for source code; Copyright (c) Meta Platforms, Inc. and affiliates. File headers are retained. [License copy](LICENSES/Meta-MIT.txt). This does not grant rights to Meta model weights. |
| [vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch) | EMA/codebook helper lineage in the SAT-compatible quantizer | MIT; Copyright (c) 2020 Phil Wang. [License copy](LICENSES/Phil-Wang-MIT.txt). SAT-specific changes are addressed separately below. |
| [VAR](https://github.com/FoundationVision/VAR) | Adapted transformer blocks in `wnac/nn/basic_var.py`, sampling/initialization helpers in `wnac/nn/helpers.py`, and VAR-style prior structure | MIT; Copyright (c) 2024 FoundationVision. [License copy](LICENSES/VAR-MIT.txt). WNAC changes include audio/stage/block handling and conditioning. |
| [timm](https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/drop.py) | `drop_path` and `DropPath` in `wnac/nn/helpers.py` | Apache-2.0; Copyright 2020 Ross Wightman. [Full license](LICENSES/Apache-2.0.txt). These portions are not MIT-relicensed. Formatting/docstrings/representation were adapted. |

The original dependency revisions of all historical adaptations were not
recorded. These links identify upstream projects, not a claim that today's
upstream HEAD is the exact historical source. Existing file-level copyright
notices remain applicable.

### SAT/AAR-specific permission check

The [qiuk2/AAR implementation](https://github.com/qiuk2/AAR) is the reference
for SAT compatibility, including `wnac/model/sat.py`,
`wnac/nn/sat_quantize.py`, parts of the AAR prior, and the optional external
SAT/AAR evaluation/preparation helpers. We did not find an explicit project
license at the upstream repository root during this audit. Public availability
and a paper citation do not establish a redistribution license.

Inherited components with established MIT/Apache terms retain those terms.
Permission for SAT/AAR-specific upstream additions is **not established by this
notice or by WNAC's MIT license**. Before public redistribution of those copied
additions, confirm the applicable upstream license or obtain permission from
the rights holders. This source snapshot must not be represented as having all
upstream redistribution permissions cleared. No SAT/AAR weights are bundled.

## External models and evaluation assets

These artifacts are fetched or supplied separately, not redistributed as part
of this source export. Code licensing and weight licensing are distinct.

| Artifact | Source used by the implementation | Artifact terms / status |
| --- | --- | --- |
| CLAP condition encoder | [`laion/larger_clap_general`](https://huggingface.co/laion/larger_clap_general) | Model card declares Apache-2.0. Obtain from the named publisher and retain its notices if redistributing. |
| Official SNAC 44-kHz tokenizer | [`hubertsiuzdak/snac_44khz`](https://huggingface.co/hubertsiuzdak/snac_44khz) | Model card declares MIT; the external `snac` package has its own notices. |
| Official DAC codec | [Descript DAC releases](https://github.com/descriptinc/descript-audio-codec/releases) | Code is MIT. Check the exact release artifact's accompanying terms; this repository does not assign a separate license to downloaded weights or assume that another converted model card licenses the selected artifact. |
| Official SAT and AAR | [`qiuk6/AAR`](https://huggingface.co/qiuk6/AAR), linked from the [authors' repository](https://github.com/qiuk2/AAR) | Weight redistribution permission has not been verified here; obtain from the authors and resolve terms before redistribution. |
| PANNs CNN14 | [`Cnn14_mAP=0.431.pth`, Zenodo 3987831](https://zenodo.org/records/3987831) | The pretrained-model record specifies CC BY 4.0. Attribution: Qiuqiang Kong, Yin Cao, Turab Iqbal, Yuxuan Wang, Wenwu Wang and Mark D. Plumbley, *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition*. The `panns-inference` package is separate from these weight terms. |
| VGGish for AAR FAD | [`torchvggish`](https://github.com/harritaylor/torchvggish) and its separately downloaded VGGish checkpoint | Wrapper code is Apache-2.0, Copyright 2020 Harri Taylor; follow the checkpoint origin's accompanying terms rather than treating WNAC's MIT as a weight grant. |
| VGGish for codec FAD | [TorchAudio VGGish](https://docs.pytorch.org/audio/2.8.0/generated/torchaudio.prototype.pipelines.VGGISH.html), downloaded `models/vggish.pt` | TorchAudio code and downloaded assets have separate provenance; retain the publisher's asset terms. No weight license is granted by this source archive. |
| ViSQOL | [Google ViSQOL](https://github.com/google/visqol) and its model assets | Upstream source is Apache-2.0. The installed Python binding, bundled model assets and notices must be checked for the specific distribution used. |

Other installed dependencies, including PyTorch, NumPy, SciPy, Transformers,
AudioTools, librosa, FFmpeg and libsndfile, remain under their own licenses.
They are dependencies rather than a blanket MIT-licensed part of WNAC.

## Datasets and metadata

No third-party audio dataset or listening-test participant record is bundled.
Users obtain the exact dataset releases independently and comply with the
publisher's terms, including any research-only or non-commercial restrictions:

| Data | Publisher/source |
| --- | --- |
| DAPS | [DAPS record](https://zenodo.org/records/4660670) |
| DNS Challenge 4 | [Microsoft DNS Challenge](https://github.com/microsoft/DNS-Challenge) |
| Common Voice | [Common Voice datasets](https://commonvoice.mozilla.org/en/datasets) |
| VCTK | [VCTK 0.92 record](https://datashare.ed.ac.uk/handle/10283/3443) |
| MUSDB | [MUSDB18](https://sigsep.github.io/datasets/musdb.html) |
| MTG-Jamendo | [Dataset and audio licensing](https://mtg.github.io/mtg-jamendo-dataset/) |
| AudioSet | [Google AudioSet downloads](https://research.google.com/audioset/download.html) |

The metadata-only `docs/evaluation/audioset_val_527x10_seed0.csv` adapts
AudioSet dataset metadata under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Google is the source publisher; WNAC selected entries and mapped them to class
folders. Attribution, source link and adaptation details are in
[`docs/evaluation/README.md`](docs/evaluation/README.md). The separately licensed
AudioSet ontology is not redistributed. Metadata permission does not grant
rights to underlying YouTube recordings.

## WNAC checkpoints and demo audio

No trained WNAC or reproduced-baseline checkpoint is included in this source
export, and no separate checkpoint license is assigned here. Any future weight
release needs an explicit artifact license and third-party notice review,
including bundled `torch.package` source and any embedded pretrained components.
Generated/reconstructed audio is likewise not covered by the source-code MIT
license. Assess source-recording, dataset and model conditions before publishing
demo audio; never include participant contact information.
