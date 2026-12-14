#!/usr/bin/env bash
set -eo pipefail
umask 077
_send_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$_send_root/../../activate.sh"
set -u
exec "$CONDA_PREFIX/bin/python" -B -u "$_send_root/src/main.py" --config "$_send_root/config.yaml" "$@"
