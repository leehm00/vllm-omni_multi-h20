#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -u

# Backfill Online-PerRef-Aging (and Combined-Online-Aging+CacheDiT) into Tables 1, 2, 4, S1, S2, and S10.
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

RESUME_DIR="${RESUME_DIR:-}"
OUT_DIR=""
MODE="formal"
MODELS="all"
DRY_RUN=0
CHECK_INPUTS=0
EXTRA_ARGS=()

while (($#)); do
  case "$1" in
    --resume)
      [[ $# -ge 2 ]] || { echo "--resume requires a directory" >&2; exit 2; }
      RESUME_DIR="$2"
      shift 2
      ;;
    --resume=*)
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
    --mode)
      [[ $# -ge 2 ]] || { echo "--mode requires smoke or formal" >&2; exit 2; }
      MODE="$2"
      shift 2
      ;;
    --mode=*)
      MODE="${1#*=}"
      shift
      ;;
    --models)
      [[ $# -ge 2 ]] || { echo "--models requires all or comma-separated subset of qwen,ql,omnigen2,flux2" >&2; exit 2; }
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
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

SELECTED_SHARDS=()
declare -A SEEN_SHARDS=()
_add_shard() {
  local sid="$1"
  if [[ -z "${SEEN_SHARDS[$sid]:-}" ]]; then
    SEEN_SHARDS["$sid"]=1
    SELECTED_SHARDS+=("$sid")
  fi
}

IFS=',' read -r -a MODEL_LIST <<< "$MODELS"
for m in "${MODEL_LIST[@]}"; do
  case "$m" in
    all)
      for sid in H10A_Q_a H10A_Q_b H10A_QL_a H10A_QL_b H10A_O_a H10A_O_b H10A_F; do
        _add_shard "$sid"
      done
      ;;
    qwen)
      _add_shard H10A_Q_a
      _add_shard H10A_Q_b
      ;;
    ql|qwen_lightning8|lightning8)
      _add_shard H10A_QL_a
      _add_shard H10A_QL_b
      ;;
    omnigen2)
      _add_shard H10A_O_a
      _add_shard H10A_O_b
      ;;
    flux2)
      _add_shard H10A_F
      ;;
    *)
      echo "Invalid model selector '$m'. Expected all or subset of: qwen,ql,omnigen2,flux2" >&2
      exit 2
      ;;
  esac
done

cd "$REPO_ROOT"

CMD=(
  "$PYTHON_BIN" -u -m h20_suite.run_h20_v2
  --mode "$MODE"
  --shards "${SELECTED_SHARDS[@]}"
  --force-shards "${SELECTED_SHARDS[@]}"
)
if [[ -n "$RESUME_DIR" ]]; then
  CMD+=(--resume "$RESUME_DIR")
elif [[ -n "$OUT_DIR" ]]; then
  CMD+=(--out-dir "$OUT_DIR")
fi
CMD+=("${EXTRA_ARGS[@]}")

echo "=== [H10A Aging Main-Table Backfill] mode=${MODE} shards: ${SELECTED_SHARDS[*]} ==="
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
  SUMMARY_DIR="$(find "$SEARCH_ROOT" -maxdepth 1 -mindepth 1 -type d -name 'h20-v2-*' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
fi

if [[ -n "$SUMMARY_DIR" && -d "$SUMMARY_DIR" ]]; then
  "$PYTHON_BIN" scripts/summarize_h20_v2.py "$SUMMARY_DIR"
  echo "MAIN_TABLE_MATRIX.md: $SUMMARY_DIR/MAIN_TABLE_MATRIX.md"
  echo "SUPPLEMENTARY_TABLES.md: $SUMMARY_DIR/SUPPLEMENTARY_TABLES.md"
  echo "P0_GATE_REPORT.md: $SUMMARY_DIR/P0_GATE_REPORT.md"
  echo "h20_v2_summary.md: $SUMMARY_DIR/h20_v2_summary.md"
else
  echo "Unable to locate run directory for summarization" >&2
fi
exit "$RUN_RC"
