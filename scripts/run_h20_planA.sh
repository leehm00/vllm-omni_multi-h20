#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Plan A H20 launcher: P1 core closure (H0, H1, H4DQ) + P2 probes (H5Q_probe, H5Q_scale, H5F_scale) + optional P3 (H2/H3).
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

phase="p1_p2"
forward_args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --phase)
            phase="${2:?--phase requires one of: p1, p2, p1_p2, all}"
            shift 2
            ;;
        *)
            forward_args+=("$1")
            shift
            ;;
    esac
done

case "$phase" in
    p1)
        shards=(H1Q_cal H1F_cal H0 H1Q H1F H4DQ)
        ;;
    p2)
        shards=(H5Q_probe H5Q_scale H5F_scale)
        ;;
    p1_p2)
        shards=(H1Q_cal H1F_cal H0 H1Q H1F H4DQ H5Q_probe H5Q_scale H5F_scale)
        ;;
    all)
        shards=(H1Q_cal H1F_cal H0 H1Q H1F H4DQ H5Q_probe H5Q_scale H5F_scale H2Q H2F H3S H3FF H3FQ_a H3FQ_b)
        ;;
    *)
        echo "Unsupported --phase '$phase' (choose from: p1, p2, p1_p2, all)" >&2
        exit 2
        ;;
esac

has_shards=0
for arg in "${forward_args[@]}"; do
    if [[ "$arg" == "--shards" ]]; then
        has_shards=1
        break
    fi
done

if [[ "$has_shards" -eq 0 ]]; then
    exec "$python_bin" -u -m h20_suite.run_h20_v2 --shards "${shards[@]}" "${forward_args[@]}"
else
    exec "$python_bin" -u -m h20_suite.run_h20_v2 "${forward_args[@]}"
fi
