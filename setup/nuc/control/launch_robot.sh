#!/usr/bin/env bash
set -e
source "$(dirname -- "${BASH_SOURCE[0]}")/controller_env.sh"
exec python3 "$control_dir/gain_defaults.py"
