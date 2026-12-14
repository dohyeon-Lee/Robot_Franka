#!/usr/bin/env bash
set -e
_cali_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /home/rllab2/dohyeon/Robot_Franka/activate.sh
exec "$CONDA_PREFIX/bin/python" "$_cali_root/src/main.py" --config "$_cali_root/config.yaml" "$@"
