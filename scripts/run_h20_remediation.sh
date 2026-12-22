#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -u

# Run H20 remediation shard groups (aging / omnigen2 / baselines / all) and refresh unified summaries.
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

GROUP="all"
RESUME_DIR="${RESUME_DIR:-}"
OUT_DIR=""
MODE="formal"
DRY_RUN=0
CHECK_INPUTS=0
EXTRA_ARGS=()

AGING_SHARDS=(
  H8Q_p0_mech_oracle H8O_p0_mech_oracle H9QL_mech_oracle
)

OMNIGEN2_SHARDS=(
  H6O_cal H6O_val H6O_f36_a H6O_f36_b H6O_pub H6O_scale H7O_ablation H7O_lifecycle
)

BASELINES_SHARDS=(
  H4B_cal_Q H4B_cal_F H6Q_cal_ortho H9QL_cal
  H4BQ_val H4BQ_f36_a H4BQ_f36_b H4BF H4DQ H4DF
  H6Q_f36_ortho_a H6Q_f36_ortho_b H6F_ortho H6Q_scale_all H6F_scale_all
  H9QL_val H9QL_f36_a H9QL_f36_b H9QL_pub H9QL_scale
)

ABLATIONS_SHARDS=(
  H7Q_ablation H7F_ablation
)

PHASE1A_CAL_SHARDS=(
  H4B_cal_Q H4B_cal_F H6O_cal H9QL_cal
)
PHASE1B_CAL_SHARDS=(
  H6Q_cal_ortho
)

while (($#)); do
  case "$1" in
    --group)
      [[ $# -ge 2 ]] || { echo "--group requires one of: aging, omnigen2, baselines, ablations, all" >&2; exit 2; }
      GROUP="$2"
      shift 2
      ;;
    --group=*)
      GROUP="${1#*=}"
      shift
      ;;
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

RAW_SHARDS=()
case "$GROUP" in
  aging)
    RAW_SHARDS=("${AGING_SHARDS[@]}")
    ;;
  omnigen2)
    RAW_SHARDS=("${OMNIGEN2_SHARDS[@]}")
    ;;
  baselines)
    RAW_SHARDS=("${BASELINES_SHARDS[@]}")
    ;;
  ablations)
    RAW_SHARDS=("${ABLATIONS_SHARDS[@]}")
    ;;
  all)
    RAW_SHARDS=("${PHASE1A_CAL_SHARDS[@]}" "${PHASE1B_CAL_SHARDS[@]}" "${AGING_SHARDS[@]}" "${OMNIGEN2_SHARDS[@]}" "${BASELINES_SHARDS[@]}" "${ABLATIONS_SHARDS[@]}")
    ;;
  *)
    echo "Invalid --group '$GROUP'. Expected one of: aging, omnigen2, baselines, ablations, all" >&2
    exit 2
    ;;
esac

SELECTED_SHARDS=()
declare -A SEEN_SHARDS=()
for sid in "${RAW_SHARDS[@]}"; do
  if [[ -z "${SEEN_SHARDS[$sid]:-}" ]]; then
    SEEN_SHARDS["$sid"]=1
    SELECTED_SHARDS+=("$sid")
  fi
done

PHASE1A_SEL=()
PHASE1B_SEL=()
PHASE2_SEL=()
for sid in "${SELECTED_SHARDS[@]}"; do
  is_1a=0
  for c1a in "${PHASE1A_CAL_SHARDS[@]}"; do
    [[ "$sid" == "$c1a" ]] && { is_1a=1; break; }
  done
  if ((is_1a)); then
    PHASE1A_SEL+=("$sid")
    continue
  fi
  is_1b=0
  for c1b in "${PHASE1B_CAL_SHARDS[@]}"; do
    [[ "$sid" == "$c1b" ]] && { is_1b=1; break; }
  done
  if ((is_1b)); then
    PHASE1B_SEL+=("$sid")
  else
    PHASE2_SEL+=("$sid")
  fi
done

if [[ -n "$RESUME_DIR" ]]; then
  RUN_DIR="$RESUME_DIR"
else
  RUN_DIR="${OUT_DIR:-}"
fi

cd "$REPO_ROOT"

_resolve_search_root() {
  if [[ -n "${MULTIH20_RESULTS_ROOT:-}" ]]; then
    echo "$MULTIH20_RESULTS_ROOT"
  elif [[ -d /data7/homie/data/vllm-omni-multi-h20 && -w /data7/homie/data/vllm-omni-multi-h20 ]]; then
    echo "/data7/homie/data/vllm-omni-multi-h20"
  else
    echo "$REPO_ROOT/results"
  fi
}

_run_phase() {
  local phase_label="$1"
  shift
  local p_shards=("$@")
  ((${#p_shards[@]})) || return 0
  echo "=== [${phase_label}] shards: ${p_shards[*]} ==="
  local cmd=(
    "$PYTHON_BIN" -u -m h20_suite.run_h20_v2
    --mode "$MODE"
    --shards "${p_shards[@]}"
    --force-shards "${p_shards[@]}"
  )
  if [[ -n "$RUN_DIR" ]]; then
    cmd+=(--resume "$RUN_DIR")
  elif [[ -n "$OUT_DIR" ]]; then
    cmd+=(--out-dir "$OUT_DIR")
  fi
  cmd+=("${EXTRA_ARGS[@]}")
  set +e
  "${cmd[@]}"
  local rc=$?
  set -e
  if [[ "$DRY_RUN" -eq 0 && "$CHECK_INPUTS" -eq 0 && -z "$RUN_DIR" ]]; then
    local search_root
    search_root="$(_resolve_search_root)"
    RUN_DIR="$(find "$search_root" -maxdepth 1 -mindepth 1 -type d -name 'h20-v2-*' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
  fi
  return "$rc"
}

# Avoid H4B_cal_Q vs H6Q_cal_ortho Stage 1 race by running Phase 1a -> Phase 1b -> Phase 2 sequentially.
RUN_RC=0
if ((${#PHASE1A_SEL[@]})); then
  _run_phase "Phase1a-Cal" "${PHASE1A_SEL[@]}" || RUN_RC=$?
fi
if ((RUN_RC == 0 && ${#PHASE1B_SEL[@]})); then
  _run_phase "Phase1b-OrthoCal" "${PHASE1B_SEL[@]}" || RUN_RC=$?
fi
if ((RUN_RC == 0 && ${#PHASE2_SEL[@]})); then
  _run_phase "Phase2-Eval" "${PHASE2_SEL[@]}" || RUN_RC=$?
fi

if [[ "$DRY_RUN" -eq 1 || "$CHECK_INPUTS" -eq 1 ]]; then
  exit "$RUN_RC"
fi

SUMMARY_DIR="${RUN_DIR:-}"
if [[ -z "$SUMMARY_DIR" ]]; then
  SEARCH_ROOT="$(_resolve_search_root)"
  SUMMARY_DIR="$(find "$SEARCH_ROOT" -maxdepth 1 -mindepth 1 -type d -name 'h20-v2-*' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
fi

if [[ -n "$SUMMARY_DIR" && -d "$SUMMARY_DIR" ]]; then
  "$PYTHON_BIN" scripts/summarize_h20_v2.py "$SUMMARY_DIR"
  echo "P0_GATE_REPORT.md: $SUMMARY_DIR/P0_GATE_REPORT.md"
  echo "MAIN_TABLE_MATRIX.md: $SUMMARY_DIR/MAIN_TABLE_MATRIX.md"
  echo "SUPPLEMENTARY_TABLES.md: $SUMMARY_DIR/SUPPLEMENTARY_TABLES.md"
else
  echo "Unable to locate the run directory for summarization" >&2
fi
exit "$RUN_RC"
