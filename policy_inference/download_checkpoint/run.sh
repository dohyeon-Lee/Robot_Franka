#!/usr/bin/env bash
set -eo pipefail
umask 077
_download_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$_download_root/../run.sh" download --download-config "$_download_root/config.yaml" "$@"
