#!/usr/bin/env bash
set -eo pipefail
umask 077
_skill_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$_skill_root/../activate.sh"
set -u
# ROS uses Python 3.10. Keep the extra transport modules local to this launcher.
export PYTHONPATH="$_skill_root/.cache/bridge:$_skill_root/../dependencies/openpi-client/src:${PYTHONPATH:-}"
exec "$CONDA_PREFIX/bin/python" -B -u "$_skill_root/src/main.py" --config "$_skill_root/config.yaml" "$@"
