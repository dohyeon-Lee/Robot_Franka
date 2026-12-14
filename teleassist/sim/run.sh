#!/usr/bin/env bash
# Runs inside the user's Slurm CPU allocation (job name cpu_refactor) when there is one.
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python=/data1/dohyeon/Skill_Boundary_Detector/.venv/bin/python
if [ ! -x "$python" ]; then
    source ../../activate.sh
    python="$CONDA_PREFIX/bin/python"
fi
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
job=
if [ -z "$SLURM_JOB_ID" ] && command -v squeue > /dev/null; then
    job=$(squeue -u "$USER" -n cpu_refactor -t RUNNING -h -o %i | head -1)
fi
if [ -n "$job" ]; then
    exec srun --jobid="$job" --overlap -n1 -c 30 --cpu-bind=none "$python" -B -u main.py "$@"
fi
exec "$python" -B -u main.py "$@"
