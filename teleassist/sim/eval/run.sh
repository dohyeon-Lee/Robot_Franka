#!/usr/bin/env bash
# sim 평가와 그림: ./run.sh   설정은 config.yaml
# cpu_refactor Slurm 할당이 있으면 그 안에서 돌립니다. GPU는 쓰지 않습니다.
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ../../activate.sh
python="$CONDA_PREFIX/bin/python"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
job=
if [ -z "$SLURM_JOB_ID" ] && command -v squeue > /dev/null; then
    job=$(squeue -u "$USER" -n cpu_refactor -t RUNNING -h -o %i | head -1)
fi
if [ -n "$job" ]; then
    exec srun --jobid="$job" --overlap -n1 -c 30 --cpu-bind=none "$python" -B -u src/main.py "$@"
fi
exec "$python" -B -u src/main.py "$@"
