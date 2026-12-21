#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -u

# One-command launcher for Qwen-Image-Edit-2509-Lightning-8Step full matrix shards (H9QL_*).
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

RESUME_DIR="${RESUME_DIR:-}"
OUT_DIR=""
MODE="formal"
DRY_RUN=0
CHECK_INPUTS=0
HAS_CUSTOM_SHARDS=0
EXTRA_ARGS=()

H9QL_SHARDS=(
  H9QL_cal
  H9QL_val
  H9QL_f36_a
  H9QL_f36_b
  H9QL_pub
  H9QL_scale
  H9QL_mech_oracle
)

while (($#)); do
  case "$1" in
    --resume)
      [[ $# -ge 2 ]] || { echo "--resume requires a directory" >&2; exit 2; }
      RESUME_DIR="$2"
      shift 2
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || { echo "--out-dir requires a directory" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --mode)
      [[ $# -ge 2 ]] || { echo "--mode requires smoke or formal" >&2; exit 2; }
      MODE="$2"
      shift 2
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
    --shards)
      HAS_CUSTOM_SHARDS=1
      EXTRA_ARGS+=("$1")
      shift
      while (($#)) && [[ "$1" != --* ]]; do
        EXTRA_ARGS+=("$1")
        shift
      done
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

CMD=("$PYTHON_BIN" -u -m h20_suite.run_h20_v2 --mode "$MODE")
if [[ "$HAS_CUSTOM_SHARDS" -eq 0 ]]; then
  CMD+=(--shards "${H9QL_SHARDS[@]}")
fi
if [[ -n "$RESUME_DIR" ]]; then
  CMD+=(--resume "$RESUME_DIR")
elif [[ -n "$OUT_DIR" ]]; then
  CMD+=(--out-dir "$OUT_DIR")
fi
CMD+=("${EXTRA_ARGS[@]}")

cd "$REPO_ROOT"
set +e
"${CMD[@]}"
RUN_RC=$?
set -e

if [[ "$DRY_RUN" -eq 1 || "$CHECK_INPUTS" -eq 1 ]]; then
  exit "$RUN_RC"
fi

if [[ -n "$RESUME_DIR" ]]; then
  SUMMARY_DIR="$RESUME_DIR"
elif [[ -n "$OUT_DIR" ]]; then
  SUMMARY_DIR="$OUT_DIR"
else
  if [[ -n "${MULTIH20_RESULTS_ROOT:-}" ]]; then
    SEARCH_ROOT="$MULTIH20_RESULTS_ROOT"
  elif [[ -d /data7/homie/data/vllm-omni-multi-h20 && -w /data7/homie/data/vllm-omni-multi-h20 ]]; then
    SEARCH_ROOT="/data7/homie/data/vllm-omni-multi-h20"
  else
    SEARCH_ROOT="$REPO_ROOT/results"
  fi
  SUMMARY_DIR="$(find "$SEARCH_ROOT" -maxdepth 1 -mindepth 1 -type d -name 'h20-v2-*' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
fi
if [[ -n "$SUMMARY_DIR" && -d "$SUMMARY_DIR" ]]; then
  "$PYTHON_BIN" scripts/summarize_h20_v2.py "$SUMMARY_DIR"
  if [[ -f "$SUMMARY_DIR/MAIN_TABLE_MATRIX.md" ]]; then
    echo "MAIN_TABLE_MATRIX.md: $SUMMARY_DIR/MAIN_TABLE_MATRIX.md"
  fi
  if [[ -f "$SUMMARY_DIR/P0_GATE_REPORT.md" ]]; then
    echo "P0_GATE_REPORT.md: $SUMMARY_DIR/P0_GATE_REPORT.md"
  fi
fi
exit "$RUN_RC"
