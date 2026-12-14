#!/bin/bash
set -e
source /home/droid/anaconda3/etc/profile.d/conda.sh
conda activate polymetis-local
# Same process cleanup as DROID's original launch_robot.sh.
pkill -9 run_server || true
pkill -9 franka_panda_cl || true
exec python3 /home/droid/dohyeon/control/gain_defaults.py
