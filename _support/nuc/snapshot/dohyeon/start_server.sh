#!/bin/bash
set -e
source /home/droid/anaconda3/etc/profile.d/conda.sh
conda activate polymetis-local
cd /home/droid/droid/scripts/server
exec python3 /home/droid/dohyeon/control/run_server.py "$@"
