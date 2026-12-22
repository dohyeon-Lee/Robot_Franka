#!/usr/bin/env bash
set -e
source "$(dirname -- "${BASH_SOURCE[0]}")/controller_env.sh"
exec launch_gripper.py gripper=robotiq_2f gripper.comport=/dev/ttyUSB0
