#!/usr/bin/env bash
set -eo pipefail
umask 077
_replay_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$_replay_root/../../activate.sh"
set -u
exec "$CONDA_PREFIX/bin/python" -B -u "$_replay_root/src/main.py" --config "$_replay_root/config.yaml" "$@"
