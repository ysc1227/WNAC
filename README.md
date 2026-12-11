<h1 align="center">WNAC · Wavescale Neural Audio Codec</h1>

<p align="center">
  <strong>Token-Efficient Multiscale Residual Quantization<br>
  via Residual-Aware Scale Ordering</strong>
</p>

<p align="center">
  Seung-Chan Yu · Chan-Yang Ju · Dong-Ho Lee<br>
  <em>Hanyang University</em>
</p>

<p align="center">
  <a href="#paper" title="Official proceedings link coming soon"><img src="assets/badges/paper.svg" alt="Paper — proceedings link coming soon" height="38"></a>
  <a href="https://ysc1227.github.io/WNAC-demo/"><img src="assets/badges/audio-demo.svg" alt="Audio demo" height="38"></a>
  <a href="https://github.com/ysc1227/WNAC"><img src="assets/badges/source-code.svg" alt="Source code" height="38"></a>
  <a href="https://huggingface.co/Ochodus/WNAC" title="Hugging Face · Public release coming soon"><img src="assets/badges/models.svg" alt="Hugging Face models — public release coming soon" height="38"></a>
</p>

<p align="center">
  <a href="docs/REPRODUCIBILITY.md"><img src="assets/badges/reproducibility.svg" alt="Reproducibility guide" height="38"></a>
  <a href="https://github.com/ysc1227/WNAC-demo"><img src="assets/badges/demo-source.svg" alt="Demo site source" height="38"></a>
</p>

<p align="center">
  <a href="assets/figures/wnac-overview.svg"><img src="assets/figures/wnac-overview.svg" width="100%" alt="WNAC architecture: a fine-to-coarse-to-fine residual code hierarchy and pivot-first blockwise autoregressive prediction conditioned on CLAP."></a>
</p>

<p align="center">
  <sub>Residual-aware scale ordering for audio tokenization, with pivot-first blockwise autoregressive generation.</sub>
</p>

WNAC studies temporal scale allocation in multiscale residual vector
quantization. Its autoregressive audio (AAR) prior supports codec-order,
coarse-to-fine reordered, and blockwise prediction, with token or block-balanced
cross entropy.

## Paper

The official proceedings link will be added here when available.

## Setup

Run commands from the repository root. The runtime dependencies are listed in
`requirements.txt` (PyTorch 2.8.0). Install FFmpeg and libsndfile for audio I/O,
then install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

For the recorded evaluation-library versions, use Python 3.12 and
`python -m pip install -r requirements.txt -c constraints-eval.txt`.
The constraints record the audited environment's core packages, not a complete
transitive lockfile. The Docker image is an alternative environment; see the
[reproduction guide](docs/REPRODUCIBILITY.md#environment).

A CUDA GPU is required by the AAR generation helper. A container environment
can be built with:

```bash
docker build -t wnac .
```

Datasets and trained checkpoints are not bundled with the source. See
[model/configuration mapping and required artifacts](docs/REPRODUCIBILITY.md#models-and-checkpoints)
before running the examples. CLAP and metric backbones may download weights on
first use. Dataset paths in YAML files use `/data`; update them for your environment.

## Pretrained models

Model repository: **[Ochodus/WNAC on Hugging Face](https://huggingface.co/Ochodus/WNAC)**.

The planned release includes WNAC codecs at 8.0, 4.6 and 2.6 kbps, the 8.0 kbps
Reordered and Blockwise + balanced CE priors, and the 4.6 kbps Blockwise prior.
The repository is **currently private**; public access will open after the
camera-ready submission and conference presentation.

Model weights use **CC BY-NC 4.0**, separately from the source-code license.
For commercial licensing inquiries, contact **mario1470@hanyang.ac.kr**.

## Source layout

- `wnac/model/`: codec, discriminator, and AAR prior.
- `wnac/nn/`: quantizers and neural-network layers.
- `wnac/utils/`: checkpoint loading, conditioning, and audio utilities.
- `conf/`: codec base settings and AAR configurations.
- `scripts/training/`: codec and AAR training.
- `scripts/data/`: evaluation-set export and paired audio generation.
- `scripts/evaluation/` and `scripts/metrics/`: objective evaluation.
- `tests/`: CPU regression tests.

## Codec training

WNAC codec configurations at 8.0, 4.6, and 2.6 kbps are under
`conf/8.00kbps/`, `conf/4.60kbps/`, and `conf/2.60kbps/`. For example:

```bash
RESUME=0 CONFIG=conf/8.00kbps/wavescale_21_1024_pivot005.yml \
SAVE_PATH=runs/8.00kbps/wavescale_21_1024_pivot005 \
CUDA_VISIBLE_DEVICES=0,1 bash scripts/launchers/train.sh
```

Use `RESUME=1` to resume codec training. The entry point is
`python -m scripts.training.wnac`.

## AAR training

Set `vae_path` to a pretrained codec checkpoint and configure the dataset paths
before starting training. The codec stays frozen while the prior is optimized.
For example:

```bash
bash scripts/launchers/train_aar.sh \
  conf/aar/wnac_1_blockwise_pivot005/seed0.yml --gpus 0,1,2,3
```

Add `--resume` to resume from that run's `latest` checkpoint. The launcher also
supports `--dry-run` to inspect the command without starting training.

Training-seed configurations are grouped by model; see
[`conf/aar/README.md`](conf/aar/README.md). Flat and grouped YAMLs can use
different data protocols, so they are not interchangeable. Balanced-CE mixture
configurations set `loss_balance_lambda`; the coefficient is not a sampling
parameter. The configuration directory also contains loss and tokenizer
ablations, not just the main reported configurations.

## AAR evaluation

The paper uses a fixed selection of 5,270 AudioSet evaluation entries (10 per
class). The [metadata-only selection](docs/evaluation/audioset_val_527x10_seed0.csv)
contains no audio. After obtaining the corresponding AudioSet segments, map
their class-organized paths to your local audio directory:

```bash
python -m scripts.data.prepare_eval_manifest \
  --audio-root /data/audioset/val \
  --output samples/audioset_val_manifest.csv
```

The command checks that every selected file exists. Use `--layout flat` if files
are stored directly under the audio root. A custom manifest with a `src_path`
column also works, but defines a different evaluation set.

The following evaluates the same training-seed-0 checkpoint with sampling seeds
0, 1 and 2. Keep manifest/reference seeds fixed. This example uses blockwise
token CE; replace the checkpoint for the other configurations listed in the
[reproduction guide](docs/REPRODUCIBILITY.md#models-and-checkpoints).

```bash
for sampling_seed in 0 1 2; do
  python -m scripts.evaluation.aar_audio \
    --ckpt_folder runs/aar/wnac_1_blockwise_pivot005/seed0/latest \
    --manifest samples/audioset_val_manifest.csv \
    --out "results/aar/blockwise/sampling${sampling_seed}" \
    --limit 5270 --seed 0 \
    --manifest_seed 0 --reference_seed 0 --sampling_seed "$sampling_seed" \
    --cfg 7 --top_k 200 --top_p 0.95 \
    --reference_duration 1 --target_duration 1 \
    --chunk_position_weight 0.1 || break
done

python -m scripts.evaluation.summarize_aar_seeds \
  --inputs results/aar/blockwise/sampling{0,1,2}/metrics.json \
  --output results/aar/blockwise/summary.csv
```

This writes paired `ref/` and `gen/` audio and computes FAD, ISc, KL-sm, and
KL-sg. Inference includes the training-time chunk-position condition. FAD uses
pre-activation VGGish embeddings by default; `--fad_final_relu` selects
post-activation embeddings. Keep the manifest, reference crops, sampling
parameters, checkpoint-selection rule, and metric settings consistent across
models. Sampling-seed repeats do not replace independent training runs.
The paper averages metrics computed separately for each sampling seed; it does
not pool generated sets before computing FAD/ISc. Temperature is 1 in this
generation path. CLAP uses the source clip, while reference and generated audio
are one second. See the guide for [codec reconstruction evaluation](docs/REPRODUCIBILITY.md#codec-reconstruction-evaluation)
and [latency measurement](docs/REPRODUCIBILITY.md#latency).

## Tests

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

Source-code license and third-party notices are in [`LICENSE`](LICENSE) and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Original WNAC code is MIT;
identified third-party portions retain their own terms, including Apache-2.0
for the timm-derived DropPath code. The notices distinguish code, pretrained
weights, datasets and evaluation metadata, and identify the unresolved upstream
permission check for SAT/AAR-specific code. A blanket MIT grant does not cover
that upstream code. Listening-test participant data are not included.

The Python package and codec class are `wnac` and `WNAC`. Newly saved codec
checkpoints use a `wnac/` subdirectory and compressed audio uses `.wnac`.
Readers also accept checkpoints and encoded audio written under the previous
package name; archived model files do not need to be renamed.
