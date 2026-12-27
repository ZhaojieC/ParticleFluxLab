#!/bin/sh
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.cache/mpl}"
python acquisition.py lock
python evaluate.py
python summarize.py
python sensitivity.py
python verify_transfer.py
