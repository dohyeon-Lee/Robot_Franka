#!/usr/bin/env bash
set -eo pipefail
_download_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$_download_root/../run.sh" download "$@"
