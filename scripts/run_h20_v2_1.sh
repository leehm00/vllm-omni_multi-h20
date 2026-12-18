#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Incremental H20 launcher for Phase-2.1 (v2.1) strictly naive external baselines (H4B) + public datasets (H4D).
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_root=$(cd -- "$script_dir/.." && pwd -P)

if [[ -n "${MULTIH20_PYTHON:-}" ]]; then
    python_bin=$MULTIH20_PYTHON
elif [[ -n "${SPARSEEDIT_H20_PYTHON:-}" ]]; then
    python_bin=$SPARSEEDIT_H20_PYTHON
elif [[ -x /home/hongmin/miniconda3/envs/oracle/bin/python ]]; then
    python_bin=/home/hongmin/miniconda3/envs/oracle/bin/python
else
    python_bin=python3
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
if [[ -d /data7/homie/.cache/torch && -z "${TORCH_HOME:-}" ]]; then
    export TORCH_HOME=/data7/homie/.cache/torch
fi
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"

has_shards=0
for arg in "$@"; do
    if [[ "$arg" == "--shards" ]]; then
        has_shards=1
        break
    fi
done

if [[ "$has_shards" -eq 0 ]]; then
    exec "$python_bin" -u -m h20_suite.run_h20_v2 \
        --shards H4B_cal_Q H4B_cal_F H4BQ_f36_a H4BQ_f36_b H4BQ_val H4BF H4DQ H4DF \
        "$@"
else
    exec "$python_bin" -u -m h20_suite.run_h20_v2 "$@"
fi
