#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -u

# H11 (v2.8) Expanded Condition & Noisy Scan Suite launcher.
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
RESUME_DIR="${RESUME_DIR:-}"
OUT_DIR=""
BLOCKS="A,B,C,D"
MODELS="qwen,omnigen2,qwen_lightning8,flux2"
DRY_RUN=0
CHECK_INPUTS=0
EXTRA_ARGS=()

while (($#)); do
  case "$1" in
    --mode)
      [[ $# -ge 2 ]] || { echo "--mode requires smoke|cal|val|final|all" >&2; exit 2; }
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
    --blocks)
      [[ $# -ge 2 ]] || { echo "--blocks requires A,B,C,D subset" >&2; exit 2; }
      BLOCKS="$2"
      shift 2
      ;;
    --blocks=*)
      BLOCKS="${1#*=}"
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
    SHARDS=(H11_smoke)
    RUN_MODE="${RUN_MODE:-smoke}"
    ;;
  cal)
    SHARDS=(H11Q_cal_scan H11O_cal_scan H11QL_cal_scan H11F_cal_scan)
    RUN_MODE="${RUN_MODE:-formal}"
    ;;
  val)
    SHARDS=(H11Q_val_gate H11O_val_gate H11QL_val_gate H11F_val_gate)
    RUN_MODE="${RUN_MODE:-formal}"
    ;;
  final)
    SHARDS=(H11Q_f36_a H11Q_f36_b H11O_f36_a H11O_f36_b H11QL_f36_a H11QL_f36_b H11F_f36)
    RUN_MODE="${RUN_MODE:-formal}"
    ;;
  all)
    SHARDS=(
      H11_smoke
      H11Q_cal_scan H11O_cal_scan H11QL_cal_scan H11F_cal_scan
      H11Q_val_gate H11O_val_gate H11QL_val_gate H11F_val_gate
      H11Q_f36_a H11Q_f36_b H11O_f36_a H11O_f36_b H11QL_f36_a H11QL_f36_b H11F_f36
    )
    RUN_MODE="${RUN_MODE:-formal}"
    ;;
  *)
    echo "Invalid --mode '$MODE'. Expected: smoke|cal|val|final|all" >&2
    exit 2
    ;;
esac

cd "$REPO_ROOT"

CMD=(
  "$PYTHON_BIN" -u -m h20_suite.run_h20_v2
  --suite expanded_scan
  --mode "$RUN_MODE"
  --h11-blocks "$BLOCKS"
  --h11-models "$MODELS"
  --shards "${SHARDS[@]}"
)
if [[ -n "$RESUME_DIR" ]]; then
  CMD+=(--resume "$RESUME_DIR")
elif [[ -n "$OUT_DIR" ]]; then
  CMD+=(--out-dir "$OUT_DIR")
fi
CMD+=("${EXTRA_ARGS[@]}")

echo "=== [H11 Expanded Condition & Noisy Scan] stage_mode=${MODE} run_mode=${RUN_MODE} blocks=${BLOCKS} models=${MODELS} ==="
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
  SUMMARY_DIR="$(find "$SEARCH_ROOT" -maxdepth 1 -mindepth 1 -type d -name 'h20-h11-*' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
fi

if [[ -n "$SUMMARY_DIR" && -d "$SUMMARY_DIR" ]]; then
  echo "H11_EXPANDED_SCAN_SUMMARY.md: $SUMMARY_DIR/H11_EXPANDED_SCAN_SUMMARY.md"
  echo "H11_EXPANDED_SCAN_SUMMARY.json: $SUMMARY_DIR/H11_EXPANDED_SCAN_SUMMARY.json"
fi
exit "$RUN_RC"
