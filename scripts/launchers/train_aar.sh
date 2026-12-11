#!/usr/bin/env bash
set -euo pipefail

# Simple AAR training launcher.
#
# Usage:
#   bash scripts/launchers/train_aar.sh conf/aar/wnac_1_blockwise_pivot005/seed0.yml
#   bash scripts/launchers/train_aar.sh conf/aar/wnac_1_blockwise_pivot005/seed0.yml --mode scale
#   bash scripts/launchers/train_aar.sh conf/aar/wnac_1_blockwise_pivot005/seed0.yml --mode reordered
#   bash scripts/launchers/train_aar.sh conf/aar/wnac_1_blockwise_pivot005/seed0.yml --mode blockwise
#   bash scripts/launchers/train_aar.sh conf/aar/wnac_1_blockwise_pivot005/seed0.yml --gpus 0,1,2,3 --iters 50000
#   bash scripts/launchers/train_aar.sh conf/aar/wnac_1_blockwise_pivot005/seed0.yml --save-path runs/aar/my_run
#   bash scripts/launchers/train_aar.sh conf/aar/wnac_1_blockwise_pivot005/seed0.yml -- --batch_size 8 --valid_freq 500
#
# Training hyperparameters such as seed/use_ema/ema_decay/vae_path live in YAML.

usage() {
  cat <<'USAGE'
Usage: bash train_aar.sh CONFIG.yml [options] [-- extra train_aar.py args]

Arguments:
  CONFIG.yml                AAR YAML config passed to --args.load

Options:
  --resume                  Resume from SAVE_PATH/TAG and pass --resume to train_aar.py
  --tag TAG                 Checkpoint tag for resume. Default: latest
  --save-path PATH          Output run directory. Default: runs/aar/<CONFIG_STEM>
  --mode MODE               AAR ordering mode: scale, reordered, or blockwise.
                            Default: config (use values from CONFIG.yml)
  --prediction-mode MODE    AAR objective: stage or token. Default: config
  --loss-balance MODE       CE aggregation: token, stage, block, block-scheduled, or anchor-pair.
                            Default: config (block schedule is specified in YAML)
  --gpus IDS                CUDA_VISIBLE_DEVICES value. Default: 0,1,2,3
  --nproc VALUE             torchrun --nproc_per_node value. Default: gpu
  --iters N                 Override --num_iters
  --python                  Run with python instead of torchrun
  --dry-run                 Print command without executing
  -h, --help                Show this help

Environment overrides are also supported:
  MODE=blockwise GPUS=0 NPROC=1 ITERS=50000 bash train_aar.sh conf/aar/wnac_1_blockwise_pivot005/seed0.yml
USAGE
}

truthy() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|y|Y|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

yaml_top_value() {
  local key="$1"
  local file="$2"
  awk -v key="${key}" '
    $0 ~ "^[[:space:]]*" key ":[[:space:]]*" {
      sub("^[[:space:]]*" key ":[[:space:]]*", "", $0)
      sub("[[:space:]]+#.*$", "", $0)
      gsub(/^["'\'']|["'\'']$/, "", $0)
      print $0
      exit
    }
  ' "${file}"
}

CONFIG="${CONFIG:-}"
RESUME="${RESUME:-0}"
TAG="${TAG:-latest}"
SAVE_PATH="${SAVE_PATH:-}"
SAVE_PATH_OVERRIDE=0
if [[ -n "${SAVE_PATH}" ]]; then
  SAVE_PATH_OVERRIDE=1
fi
MODE="${MODE:-config}"
PREDICTION_MODE="${PREDICTION_MODE:-config}"
LOSS_BALANCE="${LOSS_BALANCE:-config}"
GPUS="${GPUS:-0,1,2,3}"
NPROC="${NPROC:-gpu}"
ITERS="${ITERS:-}"
LAUNCHER="${LAUNCHER:-torchrun}"
DRY_RUN="${DRY_RUN:-0}"
EXTRA_ARGS=()

if [[ $# -gt 0 && "$1" != -* ]]; then
  CONFIG="$1"
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --tag) TAG="$2"; shift 2 ;;
    --save-path|--save_path) SAVE_PATH="$2"; SAVE_PATH_OVERRIDE=1; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --prediction-mode|--prediction_mode|--objective) PREDICTION_MODE="$2"; shift 2 ;;
    --loss-balance|--loss_balance) LOSS_BALANCE="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --nproc) NPROC="$2"; shift 2 ;;
    --iters|--num-iters|--num_iters) ITERS="$2"; shift 2 ;;
    --python) LAUNCHER=python; shift ;;
    --torchrun) LAUNCHER=torchrun; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ -z "${CONFIG}" ]]; then
  echo "Missing CONFIG.yml" >&2
  usage >&2
  exit 1
fi
if [[ ! -f "${CONFIG}" ]]; then
  echo "Missing config file: ${CONFIG}" >&2
  exit 1
fi

CONFIG_STEM="$(basename "${CONFIG}")"
CONFIG_STEM="${CONFIG_STEM%.*}"
CONFIG_SAVE_PATH="$(yaml_top_value save_path "${CONFIG}")"

MODE_ARGS=()
case "${MODE}" in
  config)
    ;;
  scale|original|sequential)
    MODE="scale"
    MODE_ARGS=(--AAR.use_scale_order False --AAR.use_blockwise False)
    ;;
  reordered|reorder)
    MODE="reordered"
    MODE_ARGS=(--AAR.use_scale_order True --AAR.use_blockwise False)
    ;;
  blockwise|block)
    MODE="blockwise"
    MODE_ARGS=(--AAR.use_scale_order True --AAR.use_blockwise True)
    ;;
  *)
    echo "Unknown mode: ${MODE}. Use scale, reordered, blockwise, or config." >&2
    exit 1
    ;;
esac

PREDICTION_ARGS=()
case "${PREDICTION_MODE}" in
  config)
    ;;
  stage|next-stage|rvq-stage)
    PREDICTION_MODE="stage"
    PREDICTION_ARGS=(--AAR.prediction_mode stage)
    ;;
  token|next-token|flat-token)
    PREDICTION_MODE="token"
    PREDICTION_ARGS=(--AAR.prediction_mode token)
    ;;
  *)
    echo "Unknown prediction mode: ${PREDICTION_MODE}. Use stage, token, or config." >&2
    exit 1
    ;;
esac

LOSS_BALANCE_ARGS=()
case "${LOSS_BALANCE}" in
  config)
    ;;
  token|tokens|none)
    LOSS_BALANCE="token"
    LOSS_BALANCE_ARGS=(--loss_balance token)
    ;;
  stage|scale|stage-balanced|scale-balanced)
    LOSS_BALANCE="stage"
    LOSS_BALANCE_ARGS=(--loss_balance stage)
    ;;
  block|blocks|block-balanced)
    LOSS_BALANCE="block"
    LOSS_BALANCE_ARGS=(--loss_balance block)
    ;;
  block-scheduled|scheduled-block)
    LOSS_BALANCE="block-scheduled"
    LOSS_BALANCE_ARGS=(--loss_balance block-scheduled)
    ;;
  anchor-pair|anchor-aware|anchor-aware-pair|pair-balanced)
    LOSS_BALANCE="anchor-pair"
    LOSS_BALANCE_ARGS=(--loss_balance anchor-pair)
    ;;
  *)
    echo "Unknown loss balance: ${LOSS_BALANCE}. Use token, stage, block, block-scheduled, anchor-pair, or config." >&2
    exit 1
    ;;
esac

if [[ -z "${SAVE_PATH}" ]]; then
  if [[ -n "${CONFIG_SAVE_PATH}" ]]; then
    SAVE_PATH="${CONFIG_SAVE_PATH}"
  elif [[ "${MODE}" == "config" && "${PREDICTION_MODE}" == "config" && "${LOSS_BALANCE}" == "config" ]]; then
    SAVE_PATH="runs/aar/${CONFIG_STEM}"
  else
    SAVE_PATH="runs/aar/${CONFIG_STEM}_${MODE}_${PREDICTION_MODE}_${LOSS_BALANCE}"
  fi
fi

if [[ "${LAUNCHER}" == "python" ]]; then
  CMD=(python -m scripts.training.aar)
else
  CMD=(torchrun --nproc_per_node "${NPROC}" -m scripts.training.aar)
fi

CMD+=(--args.load "${CONFIG}")
CMD+=("${MODE_ARGS[@]}")
CMD+=("${PREDICTION_ARGS[@]}")
CMD+=("${LOSS_BALANCE_ARGS[@]}")

if truthy "${RESUME}"; then
  if [[ ! -d "${SAVE_PATH}/${TAG}/aar" ]]; then
    echo "Missing checkpoint directory: ${SAVE_PATH}/${TAG}/aar" >&2
    echo "Use --save-path/--tag to select an existing checkpoint, or omit --resume." >&2
    exit 1
  fi
  CMD+=(--resume --tag "${TAG}")
fi

if [[ -n "${ITERS}" ]]; then
  CMD+=(--num_iters "${ITERS}")
fi

if [[ -z "${CONFIG_SAVE_PATH}" || "${SAVE_PATH_OVERRIDE}" == "1" ]]; then
  CMD+=(--save_path "${SAVE_PATH}")
fi
CMD+=("${EXTRA_ARGS[@]}")

echo "[AAR] config=${CONFIG}"
echo "[AAR] mode=${MODE}"
echo "[AAR] prediction_mode=${PREDICTION_MODE}"
echo "[AAR] loss_balance=${LOSS_BALANCE}"
echo "[AAR] save_path=${SAVE_PATH}"
echo "[AAR] tag=${TAG}"
echo "[AAR] gpus=${GPUS}, launcher=${LAUNCHER}, nproc=${NPROC}, iters=${ITERS:-config/default}"
printf '[AAR] command:'
printf ' %q' "${CMD[@]}"
printf '\n'

if truthy "${DRY_RUN}"; then
  exit 0
fi

TORCH_DISTRIBUTED_DEBUG=DETAIL CUDA_VISIBLE_DEVICES="${GPUS}" "${CMD[@]}"
