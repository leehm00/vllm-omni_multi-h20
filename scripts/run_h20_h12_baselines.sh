#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -u

# H12 (v2.9) External Multi-Ref Baselines & Native-Resolution Suite launcher.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  :
elif [[ -n "${MULTIH20_PYTHON:-}" ]]; then
  PYTHON_BIN="$MULTIH20_PYTHON"
elif [[ -n "${SPARSEEDIT_H20_PYTHON:-}" ]]; then
  PYTHON_BIN="$SPARSEEDIT_H20_PYTHON"
elif [[ -x /home/hongmin/miniconda3/envs/oracle/bin/python ]]; then
  PYTHON_BIN="/home/hongmin/miniconda3/envs/oracle/bin/python"
elif [[ -x /home/homie/miniconda3/envs/omni/bin/python ]]; then
  PYTHON_BIN="/home/homie/miniconda3/envs/omni/bin/python"
else
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi
if [[ "$PYTHON_BIN" != */* ]]; then
  PYTHON_BIN="$(command -v "$PYTHON_BIN" || true)"
fi
if [[ -z "$PYTHON_BIN" || ! -x "$PYTHON_BIN" ]]; then
  echo "No usable Python interpreter found. Set PYTHON_BIN, MULTIH20_PYTHON, or SPARSEEDIT_H20_PYTHON." >&2
  exit 127
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
if [[ -d /data7/homie/.cache/torch && -z "${TORCH_HOME:-}" ]]; then
  export TORCH_HOME=/data7/homie/.cache/torch
fi
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

MODE="all"
RUN_MODE=""
METHODS="refadapt,topi,cacheedit,qwen21"
MODELS="qwen,qwen_lightning8,flux2,qwen21"
RESOLUTION_MODE="native"
QWEN21_MODEL="${QWEN21_MODEL:-}"
QWEN21_PYTHON="${QWEN21_PYTHON:-}"
OMNICONTEXT_DIR="${OMNICONTEXT_DIR:-}"
SKIP_QWEN21=0
RESUME_DIR="${RESUME_DIR:-}"
OUT_DIR=""
GPUS="auto"
DRY_RUN=0
CHECK_INPUTS=0
EXTRA_ARGS=()

while (($#)); do
  case "$1" in
    --mode)
      [[ $# -ge 2 ]] || { echo "--mode requires smoke|cal|val|final|eval|qwen21|all" >&2; exit 2; }
      MODE="$2"
      shift 2
      ;;
    --mode=*)
      MODE="${1#*=}"
      shift
      ;;
    --run-mode)
      [[ $# -ge 2 ]] || { echo "--run-mode requires smoke|formal" >&2; exit 2; }
      RUN_MODE="$2"
      shift 2
      ;;
    --run-mode=*)
      RUN_MODE="${1#*=}"
      shift
      ;;
    --methods)
      [[ $# -ge 2 ]] || { echo "--methods requires comma-separated methods" >&2; exit 2; }
      METHODS="$2"
      shift 2
      ;;
    --methods=*)
      METHODS="${1#*=}"
      shift
      ;;
    --models)
      [[ $# -ge 2 ]] || { echo "--models requires comma-separated models" >&2; exit 2; }
      MODELS="$2"
      shift 2
      ;;
    --models=*)
      MODELS="${1#*=}"
      shift
      ;;
    --resolution-mode)
      [[ $# -ge 2 ]] || { echo "--resolution-mode requires native|512|1024" >&2; exit 2; }
      RESOLUTION_MODE="$2"
      shift 2
      ;;
    --resolution-mode=*)
      RESOLUTION_MODE="${1#*=}"
      shift
      ;;
    --qwen21-model)
      [[ $# -ge 2 ]] || { echo "--qwen21-model requires a path" >&2; exit 2; }
      QWEN21_MODEL="$2"
      shift 2
      ;;
    --qwen21-model=*)
      QWEN21_MODEL="${1#*=}"
      shift
      ;;
    --qwen21-python)
      [[ $# -ge 2 ]] || { echo "--qwen21-python requires a Python binary path" >&2; exit 2; }
      QWEN21_PYTHON="$2"
      shift 2
      ;;
    --qwen21-python=*)
      QWEN21_PYTHON="${1#*=}"
      shift
      ;;
    --omnicontext-dir)
      [[ $# -ge 2 ]] || { echo "--omnicontext-dir requires a directory" >&2; exit 2; }
      OMNICONTEXT_DIR="$2"
      shift 2
      ;;
    --omnicontext-dir=*)
      OMNICONTEXT_DIR="${1#*=}"
      shift
      ;;
    --skip-qwen21)
      SKIP_QWEN21=1
      shift
      ;;
    --resume-from|--resume)
      [[ $# -ge 2 ]] || { echo "$1 requires a directory" >&2; exit 2; }
      RESUME_DIR="$2"
      shift 2
      ;;
    --resume-from=*|--resume=*)
      RESUME_DIR="${1#*=}"
      shift
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || { echo "--out-dir requires a directory" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --out-dir=*)
      OUT_DIR="${1#*=}"
      shift
      ;;
    --gpus)
      [[ $# -ge 2 ]] || { echo "--gpus requires GPU indices/UUIDs or 'auto'" >&2; exit 2; }
      GPUS="$2"
      shift 2
      ;;
    --gpus=*)
      GPUS="${1#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      EXTRA_ARGS+=("$1")
      shift
      ;;
    --check-inputs)
      CHECK_INPUTS=1
      EXTRA_ARGS+=("$1")
      shift
      ;;
    --extra-args)
      [[ $# -ge 2 ]] || { echo "--extra-args requires a quoted argument string" >&2; exit 2; }
      read -r -a PARSED_EXTRA <<< "$2"
      EXTRA_ARGS+=("${PARSED_EXTRA[@]}")
      shift 2
      ;;
    --extra-args=*)
      read -r -a PARSED_EXTRA <<< "${1#*=}"
      EXTRA_ARGS+=("${PARSED_EXTRA[@]}")
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

SHARDS=()
case "$MODE" in
  smoke)
    SHARDS=(H12_smoke)
    RUN_MODE="${RUN_MODE:-smoke}"
    ;;
  cal)
    SHARDS=(H12Q_refadapt_cal H12QL_refadapt_cal H12F_topi_cal H12Q_topi_cal H12QL_topi_cal H12Q_cacheedit_cal)
    RUN_MODE="${RUN_MODE:-formal}"
    ;;
  val)
    SHARDS=(H12Q_refadapt_val H12QL_refadapt_eval H12F_topi_eval H12Q_topi_val H12QL_topi_eval H12Q_cacheedit_val)
    RUN_MODE="${RUN_MODE:-formal}"
    ;;
  final)
    SHARDS=(
      H12Q_refadapt_f36_a H12Q_refadapt_f36_b
      H12Q_topi_f36_a H12Q_topi_f36_b
      H12Q_cacheedit_f36_a H12Q_cacheedit_f36_b
    )
    RUN_MODE="${RUN_MODE:-formal}"
    ;;
  eval)
    SHARDS=(
      H12Q_refadapt_val H12Q_refadapt_f36_a H12Q_refadapt_f36_b H12QL_refadapt_eval
      H12F_topi_eval H12Q_topi_val H12Q_topi_f36_a H12Q_topi_f36_b H12QL_topi_eval
      H12Q_cacheedit_val H12Q_cacheedit_f36_a H12Q_cacheedit_f36_b
      H12Q21_native_kv
    )
    RUN_MODE="${RUN_MODE:-formal}"
    ;;
  qwen21)
    SHARDS=(H12Q21_native_kv)
    RUN_MODE="${RUN_MODE:-formal}"
    ;;
  all)
    SHARDS=(
      H12_smoke
      H12Q_refadapt_cal H12QL_refadapt_cal H12F_topi_cal H12Q_topi_cal H12QL_topi_cal H12Q_cacheedit_cal
      H12Q_refadapt_val H12Q_refadapt_f36_a H12Q_refadapt_f36_b H12QL_refadapt_eval
      H12F_topi_eval H12Q_topi_val H12Q_topi_f36_a H12Q_topi_f36_b H12QL_topi_eval
      H12Q_cacheedit_val H12Q_cacheedit_f36_a H12Q_cacheedit_f36_b
      H12Q21_native_kv
    )
    RUN_MODE="${RUN_MODE:-formal}"
    ;;
  *)
    echo "Invalid --mode '$MODE'. Expected: smoke|cal|val|final|eval|qwen21|all" >&2
    exit 2
    ;;
esac

cd "$REPO_ROOT"

CMD=(
  "$PYTHON_BIN" -u -m h20_suite.run_h20_v2
  --suite h12_baselines
  --mode "$RUN_MODE"
  --gpus "$GPUS"
  --resolution-mode "$RESOLUTION_MODE"
  --h12-methods "$METHODS"
  --h12-models "$MODELS"
  --shards "${SHARDS[@]}"
)
if [[ -n "$QWEN21_MODEL" ]]; then
  CMD+=(--qwen21-model "$QWEN21_MODEL")
fi
if [[ -n "$QWEN21_PYTHON" ]]; then
  CMD+=(--qwen21-python "$QWEN21_PYTHON")
fi
if [[ -n "$OMNICONTEXT_DIR" ]]; then
  CMD+=(--omnicontext-dir "$OMNICONTEXT_DIR")
fi
if [[ "$SKIP_QWEN21" -eq 1 ]]; then
  CMD+=(--skip-qwen21)
fi
if [[ -n "$RESUME_DIR" ]]; then
  CMD+=(--resume "$RESUME_DIR")
elif [[ -n "$OUT_DIR" ]]; then
  CMD+=(--out-dir "$OUT_DIR")
fi
CMD+=("${EXTRA_ARGS[@]}")

echo "=== [H12 External Multi-Ref Baselines] stage_mode=${MODE} run_mode=${RUN_MODE} res=${RESOLUTION_MODE} methods=${METHODS} models=${MODELS} ==="
set +e
"${CMD[@]}"
RUN_RC=$?
set -e

if [[ "$DRY_RUN" -eq 1 || "$CHECK_INPUTS" -eq 1 ]]; then
  exit "$RUN_RC"
fi

_resolve_search_root() {
  if [[ -n "${MULTIH20_RESULTS_ROOT:-}" ]]; then
    echo "$MULTIH20_RESULTS_ROOT"
  elif [[ -d /data7/homie/data/vllm-omni-multi-h20 && -w /data7/homie/data/vllm-omni-multi-h20 ]]; then
    echo "/data7/homie/data/vllm-omni-multi-h20"
  else
    echo "$REPO_ROOT/results"
  fi
}

SUMMARY_DIR="${RESUME_DIR:-${OUT_DIR:-}}"
if [[ -z "$SUMMARY_DIR" ]]; then
  SEARCH_ROOT="$(_resolve_search_root)"
  SUMMARY_DIR="$(find "$SEARCH_ROOT" -maxdepth 1 -mindepth 1 -type d -name 'h20-h12-*' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
fi

if [[ -n "$SUMMARY_DIR" && -d "$SUMMARY_DIR" ]]; then
  echo "H12_BASELINES_SUMMARY.md: $SUMMARY_DIR/H12_BASELINES_SUMMARY.md"
  echo "H12_BASELINES_SUMMARY.json: $SUMMARY_DIR/H12_BASELINES_SUMMARY.json"
fi
exit "$RUN_RC"
