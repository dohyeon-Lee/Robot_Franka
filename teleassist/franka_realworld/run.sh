#!/usr/bin/env bash
set -e
_teleassist_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$_teleassist_root/../../activate.sh"
# Avoid extra agent keys exhausting GELLO's SSH authentication attempts.
export SSH_AUTH_SOCK=
exec "$CONDA_PREFIX/bin/python" -B -u "$_teleassist_root/src/launch.py" "$@"
