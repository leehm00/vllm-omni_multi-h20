#!/usr/bin/env bash
set -u

# Run the complete H20 v2/v2.1/v2.2/v2.3 matrix and always leave a summary
# behind, including when one or more shards fail.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Keep the environment selection in sync with run_h20_planA.sh. H20 uses the
# Oracle environment under /home/hongmin. Local machines can provide an
# explicit override or fall back to python3 when that H20-only path is absent.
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
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
RESUME_DIR="${RESUME_DIR:-}"
OUT_DIR=""
MODE="formal"
EXTRA_ARGS=()
FORCE_ARGS=()

ALL_SHARDS=(
  H1Q_cal H1F_cal H0 H3FQ_a H3FQ_b H2Q H1Q H3FF H3S H2F H1F
  H4B_cal_Q H4B_cal_F H4BQ_f36_a H4BQ_f36_b H4BQ_val H4BF H4DQ H4DF
  H5Q_probe H5Q_scale H5F_scale
  H6O_cal H6Q_f36_ortho_a H6Q_f36_ortho_b H6F_ortho H6Q_scale_all H6F_scale_all
  H6O_val H6O_f36_a H6O_f36_b H6O_pub H6O_scale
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
    --force-shards)
      shift
      while (($#)) && [[ "$1" != --* ]]; do
        FORCE_ARGS+=("$1")
        shift
      done
      ;;
    --shards)
      # Explicit shard lists are passed through unchanged. This is useful for
      # smoke checks while the no-argument path remains the full 33-shard run.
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

if [[ -n "$RESUME_DIR" ]]; then
  RUN_DIR="$RESUME_DIR"
  if ((${#FORCE_ARGS[@]} == 0)); then
    FORCE_ARGS=(H2Q H4DF H4DQ)
  fi
else
  RUN_DIR="${OUT_DIR:-}"
fi

CMD=("$PYTHON_BIN" -m h20_suite.run_h20_v2 --mode "$MODE" --shards "${ALL_SHARDS[@]}")
if [[ -n "$RESUME_DIR" ]]; then
  CMD+=(--resume "$RESUME_DIR")
elif [[ -n "$OUT_DIR" ]]; then
  CMD+=(--out-dir "$OUT_DIR")
fi
if ((${#FORCE_ARGS[@]})); then
  CMD+=(--force-shards "${FORCE_ARGS[@]}")
fi
CMD+=("${EXTRA_ARGS[@]}")

cd "$REPO_ROOT"
set +e
"${CMD[@]}"
RUN_RC=$?
set -e

if [[ -n "$RUN_DIR" ]]; then
  SUMMARY_DIR="$RUN_DIR"
else
  SUMMARY_DIR="$(find "${MULTIH20_RESULTS_ROOT:-$REPO_ROOT/results}" -maxdepth 1 -mindepth 1 -type d -name 'h20-v2-*' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
fi
if [[ -n "$SUMMARY_DIR" && -d "$SUMMARY_DIR" ]]; then
  "$PYTHON_BIN" scripts/summarize_h20_v2.py "$SUMMARY_DIR"
  echo "MAIN_TABLE_MATRIX.md: $SUMMARY_DIR/MAIN_TABLE_MATRIX.md"
else
  echo "Unable to locate the run directory for summarization" >&2
fi
exit "$RUN_RC"
