#!/usr/bin/env bash
set -eo pipefail
umask 077
_skill_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$_skill_root/../activate.sh"
set -u
exec "$CONDA_PREFIX/bin/python" -B -u "$_skill_root/src/main.py" --config "$_skill_root/config.yaml" "$@"
