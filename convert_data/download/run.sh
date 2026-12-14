#!/usr/bin/env bash
set -eo pipefail
umask 077
_download_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$_download_root/../../activate.sh"
set -u
exec "$CONDA_PREFIX/bin/python" -B -u "$_download_root/src/main.py" --config "$_download_root/config.yaml" "$@"
