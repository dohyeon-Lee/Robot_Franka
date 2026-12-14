#!/usr/bin/env bash
set -eo pipefail
umask 077
_policy_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$_policy_root/../activate.sh"
set -u
exec "$CONDA_PREFIX/bin/python" -B -u "$_policy_root/src/main.py" --config "$_policy_root/config.yaml" "$@"
