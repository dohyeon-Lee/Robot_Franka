#!/usr/bin/env bash
# Compare source files only. No installation or hardware access.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
sha256sum start_server.sh control/*.py control/*.sh control/sample.cpp control/tests/*.py |
    ssh -o BatchMode=yes -o ConnectTimeout=5 nuc 'cd ~/dohyeon && sha256sum --quiet -c -'
echo "NUC source files match."
