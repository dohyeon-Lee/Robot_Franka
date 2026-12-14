#!/usr/bin/env bash
set -e
_teleassist_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$_teleassist_root/../activate.sh"
exec "$CONDA_PREFIX/bin/python" -B -u "$_teleassist_root/src/launch.py" "$@"
