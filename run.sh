#!/bin/sh
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.cache/mpl}"
mkdir -p evidence
python lesson.py > evidence/lesson.txt
python checks.py > evidence/tests.txt
python inverse.py example/states.csv example/edges.csv --target 0 0 2 > evidence/import.txt
python study.py pilot
if [ "${1:-full}" = smoke ]; then cat evidence/tests.txt; exit; fi
python export.py > evidence/roundtrip.txt
python study.py full
python cloud.py
python dpd.py
python guard.py
python report.py
python figures.py
sh supplemental.sh
