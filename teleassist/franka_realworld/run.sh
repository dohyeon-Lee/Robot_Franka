#!/usr/bin/env bash
set -e
_teleassist_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$_teleassist_root/../../activate.sh"
# Avoid extra agent keys exhausting GELLO's SSH authentication attempts.
export SSH_AUTH_SOCK=
gpu_env="$_teleassist_root/../../envs/teleassist"
python="$CONDA_PREFIX/bin/python"
case "${1:-}" in
    setup-cuda)
        # Keep ROS Humble's Python ABI and inherit robot_ws without modifying it.
        uv venv --allow-existing --system-site-packages --python "$python" "$gpu_env"
        uv pip install --system-certs --python "$gpu_env/bin/python" \
            --index-url https://download.pytorch.org/whl/cu128 \
            torch==2.7.1+cu128 torchvision==0.22.1+cu128
        exec "$gpu_env/bin/python" -B -u "$_teleassist_root/src/check_cuda.py"
        ;;
    cuda)
        if [[ ! -x "$gpu_env/bin/python" ]]; then
            echo "먼저 ./run.sh setup-cuda를 실행하세요." >&2
            exit 1
        fi
        exec "$gpu_env/bin/python" -B -u "$_teleassist_root/src/check_cuda.py" "${@:2}"
        ;;
    test)
        if [[ -x "$gpu_env/bin/python" ]]; then python="$gpu_env/bin/python"; fi
        ;;
esac
exec "$python" -B -u "$_teleassist_root/src/launch.py" "$@"
