# Reproducing WNAC experiments

Run commands from the repository root. Configuration names below identify the
reported settings; other YAMLs include development ablations and distinct data
protocols. Do not substitute a similarly named YAML without comparing it.

## Environment

The audited local evaluation environment uses Python 3.12.12, PyTorch 2.8.0,
TorchAudio/TorchVision 2.8.0/0.23.0, and Transformers 4.57.6. Core observed
versions are recorded in [constraints-eval.txt](../constraints-eval.txt):

```bash
python -m pip install -r requirements.txt -c constraints-eval.txt
python -m unittest discover -s tests -p 'test_*.py'
```

Install FFmpeg and libsndfile separately. ViSQOL needs its Python binding and
model assets; its installation is not validated by the CPU regression tests.
The Dockerfile instead starts from
`pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`. It is not a byte-identical copy
of the local Python environment, and no clean container build is claimed here.
The constraints do not freeze every transitive dependency or optional
FlashAttention/xFormers backend. Record installed versions, CUDA/cuDNN, GPU,
precision flags and selected attention backend with each run. Matching seeds
does not guarantee bitwise equivalence across environments.

## Models and checkpoints

Public downloads for the paper's trained WNAC/reproduced prior checkpoints are
not provided with this source snapshot. Either train the configurations below
or supply the corresponding saved artifacts. Upstream DAC, SAT and SNAC weights
are not substitutes for locally trained WNAC or AAR checkpoints.

### Codec configurations

| Setting | Configuration |
| --- | --- |
| WNAC 8.0 kbps, pivot 0.05 | `conf/8.00kbps/wavescale_21_1024_pivot005.yml` |
| WNAC 4.6 kbps | `conf/4.60kbps/wavescale_11_1024_sat_token_budget.yml` |
| WNAC 2.6 kbps | `conf/2.60kbps/wavescale_5_1024_snac_token_budget.yml` |
| Upscale codec control | `conf/8.00kbps/wavescale_21_1024_pivot005_order_upscale.yml` |
| WNAC pivot 0.30 | `conf/8.00kbps/wavescale_13_1024_pivot030.yml` |

### AAR configurations

| Paper configuration | Training YAML | Expected prior folder | Steps |
| --- | --- | --- | ---: |
| Sequential, token CE | `conf/aar/wnac_1_sequential_pivot005/seed0.yml` | `runs/aar/wnac_1_sequential_pivot005/seed0/latest` | 21 |
| Reordered, token CE | `conf/aar/wnac_1_reordered_pivot005/seed0.yml` | `runs/aar/wnac_1_reordered_pivot005/seed0/latest` | 21 |
| Blockwise, token CE | `conf/aar/wnac_1_blockwise_pivot005/seed0.yml` | `runs/aar/wnac_1_blockwise_pivot005/seed0/latest` | 11 |
| Blockwise + balanced CE | `conf/aar/wnac_1_blockwise_pivot005_balanced_ce_010.yml` | `runs/aar/wnac_1_blockwise_pivot005_balanced_ce_010/latest` | 11 |
| DAC next-stage | `conf/aar/dac_1_next_stage.yml` | `runs/aar/dac_1_next_stage/latest` | 9 |
| DAC next-token | `conf/aar/dac_1_next_token.yml` | `runs/aar/dac_1_next_token/latest` | 783 |
| SAT reproduced next-scale | `conf/aar/sat_reproduced_1.yml` | `runs/aar/sat_1/latest` | 16 |
| WNAC 4.6 kbps, blockwise token CE | `conf/aar/wnac_1_blockwise_4p60_sat_token_budget.yml` | `runs/aar/wnac_1_blockwise_4p60_sat_token_budget/latest` | 6 |
| Upscale, token CE | `conf/aar/wnac_1_order_upscale_pivot005.yml` | `runs/aar/wnac_1_order_upscale_pivot005/latest` | 21 |
| WNAC pivot 0.30, blockwise token CE | `conf/aar/wnac_1_blockwise.yml` | set from the selected run's `save_path` | 7 |

The paper's AAR comparisons use training seed 0, iteration 249,999, and sampling
seeds 0/1/2. Select that checkpoint explicitly rather than assuming an arbitrary
run's current `latest` has the same iteration. Historical folders can differ
from the organized paths above; the YAML identifies the training setting.
For 8.0 kbps, balanced CE uses
`0.9 * token_CE + 0.1 * block_CE`. The 4.6 kbps row uses token CE only.

Before AAR training, point `vae_path` at the actual frozen codec checkpoint.
Saved codec folders contain `wnac/weights.pth` and associated metadata; prior
folders contain `aar/package.pth` and training state. Preserve a saved folder's
contents, not only a tensor file. Prior loading uses `torch.package`/pickle:
load only checkpoints from trusted sources. Record SHA-256 checksums of supplied
artifacts and keep their configurations alongside them. The default
`python -m wnac download` retrieves upstream DAC weights, not WNAC weights.

Codec training uses 250k iterations and global batch 24 (12/GPU on two GPUs).
AAR training uses 250k iterations and global batch 16 (4/GPU on four GPUs).
Check launcher/world-size and batch-size handling before changing GPU count.
The main 8.0 kbps seed groups and balanced-0.1 YAML use
`legacy_train_crop_inplace`; the similarly named flat YAMLs can use
`fixed_full_condition`. These are different training protocols, not aliases.

## Evaluation audio and manifest

Obtain AudioSet evaluation audio independently under the source terms. Each
local WAV must be the segment identified by AudioSet, not the complete YouTube
video. The fixed selection is
[`evaluation/audioset_val_527x10_seed0.csv`](evaluation/audioset_val_527x10_seed0.csv).
It preserves the original manifest row order and contains only relative paths
and class names, with 10 entries per class across 527 classes. Do not replace
missing entries with newly sampled ones when reproducing this selection.

```bash
python -m scripts.data.prepare_eval_manifest \
  --audio-root /data/audioset/val \
  --output samples/audioset_val_manifest.csv
```

Class-organized files use `<audio-root>/<class>/<video-id>.wav`; `--layout flat`
supports `<audio-root>/<video-id>.wav`. The tool verifies all 5,270 files before
writing, preserves repeated entries and row order, and refuses to overwrite a
manifest. It does not download audio or verify waveform equivalence. Metadata
attribution and terms are in [evaluation/README.md](evaluation/README.md).

For a custom evaluation set only, a generic file-list manifest can be created
with `python -m scripts.data.make_audio_manifest --input /path/to/audio
--output samples/custom.csv`. This does not reproduce the class-balanced list.

## AAR quality evaluation

Use the three-seed loop in the [README](../README.md#aar-evaluation), replacing
only the prior checkpoint/output path for each model. The common settings are:

- The same 5,270-entry manifest, shuffled with `manifest_seed=0`.
- Reference crop seed 0, one-second salient reference, one-second generated
  audio. CLAP `laion/larger_clap_general` conditions on the source segment;
  do not pass `--excerpt_duration` for this protocol.
- Chunk-position condition weight 0.1, CFG 7, temperature 1, top-k 200,
  top-p 0.95. CFG is an additional guidance coefficient ramped over the AR
  schedule: `(1 + 7*r) * conditional_logits - 7*r * unconditional_logits`.
- Sampling offsets 0, 1 and 2. Entry `j` after the fixed shuffle uses RNG seed
  `j + sampling_seed`; changing this offset does not select different audio.
- FAD: pre-activation VGGish without PCA/quantization. ISc/KL: PANNs CNN14
  at 32 kHz, ten ISc splits, and the same paired reference files.

The public generator uses temperature 1; it has no temperature CLI option.
The metric helper writes `metrics.json` per sampling repeat. Summarize with:

```bash
python -m scripts.evaluation.summarize_aar_seeds \
  --inputs results/aar/blockwise/sampling{0,1,2}/metrics.json \
  --output results/aar/blockwise/summary.csv
```

Each repeat computes metrics on all 5,270 entries before arithmetic averaging.
Sample SD across three sampling offsets is not a training-seed confidence
interval. Do not pool audio from repeats before computing FAD/ISc, choose
different offsets per model, or silently reuse files from another checkpoint.
Use separate empty output folders per checkpoint and repeat.

## Codec reconstruction evaluation

Codec testing uses 10-second audio: 1,000 speech, 1,000 music and 1,000
environmental clips. Configure the corresponding test sources in a copy of
`conf/base.yml`. Export a fixed test set once and reuse it across codecs:

```bash
python -m scripts.data.export_eval_set --args.load conf/base.yml \
  --output samples/codec_eval --samples_per_domain 1000 --duration 10
```

The exporter also writes a separately sampled `general` diagnostic mixture;
do not count it as a fourth test domain. Its `metadata.csv` records source paths.
The original codec test waveform/crop metadata are not bundled in this source
snapshot, so a newly exported test set is not guaranteed to match historical
test clips exactly. Keep the export and metadata fixed for comparisons.

For one domain, run encoding, decoding, and paired metrics:

```bash
python -m wnac encode samples/codec_eval/speech \
  --output results/codec/wnac/speech/codes \
  --win_duration 10 \
  --weights_path runs/8.00kbps/wavescale_21_1024_pivot005/best/wnac/weights.pth
python -m wnac decode results/codec/wnac/speech/codes \
  --output results/codec/wnac/speech/recon \
  --weights_path runs/8.00kbps/wavescale_21_1024_pivot005/best/wnac/weights.pth
python -m scripts.evaluation.codec --input samples/codec_eval/speech \
  --output results/codec/wnac/speech/recon
python -m scripts.evaluation.visqol --input samples/codec_eval/speech \
  --output results/codec/wnac/speech/recon --mode audio
python -m scripts.evaluation.fad_torcheval_vggish \
  --input samples/codec_eval/speech \
  --model wnac=results/codec/wnac/speech/recon \
  --output-dir results/codec/wnac/speech/fad
```

Repeat for music/environment using the same metric conventions. The codec FAD
helper above accumulates 0.96-second VGGish patches; the short-clip AAR helper
must not be substituted for multi-second codec FAD. ViSQOL `audio` mode
internally resamples to 48 kHz. Paired metrics report both 22.05/44.1-kHz
variants; use the paper's metric/sample-rate convention consistently.
Codebook-entropy analysis is available through
`python -m scripts.evaluation.codebook_entropy --help`; Code Eff. is normalized
usage entropy, not bitrate or tokens/second.

## Latency

`scripts.evaluation.aar_latency` provides a standalone timing utility. It uses
a synthetic condition, so its output is not interchangeable with every
historical paper latency row. Record hardware, condition source, CFG, precision,
warm-ups/repeats and synchronization. Time model generation plus codec decoding
with an idle GPU; exclude CLAP extraction, model loading and disk I/O.

```bash
python -m scripts.evaluation.aar_latency \
  --ckpt_folder runs/aar/wnac_1_blockwise_pivot005/seed0/latest \
  --cfg 7 --warmup 10 --repeats 30 --target_duration 1 \
  --out results/aar/blockwise/latency.json
```

## External artifacts

Sources and separate code/weight/data terms are listed in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). No external checkpoint,
third-party audio, listening-test participant record or participant email is
distributed with these instructions.
