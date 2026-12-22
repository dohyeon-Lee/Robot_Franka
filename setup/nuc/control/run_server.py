"""Dohyeon's NUC entry point. Importing this file never connects to hardware."""

from datetime import datetime
from pathlib import Path
import argparse
import signal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--interpolation', choices=['on', 'off'], default='on')
    parser.add_argument('--serialization', choices=['on', 'off'], default='on')
    parser.add_argument('--time-constant', type=float, default=0.02)
    parser.add_argument('--tracking-error-limit', type=float, default=0.0,
                        help='Maximum per-joint reference error in radians; 0 disables it')
    args = parser.parse_args()
    import torch
    import zerorpc
    from franka_adapter import FrankaRobot
    from latest_joints import serialized_robot_class
    from smoothing import smoothed_robot_class
    from collection_home import collection_home_robot_class
    from gain_defaults import default_gain_robot_class, DEFAULT_GAINS

    log_root = Path(__file__).resolve().parent / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    log_path = log_root / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_joint_commands.jsonl")
    robot_class = default_gain_robot_class(FrankaRobot)
    robot_class = serialized_robot_class(robot_class, torch, log_path, enabled=args.serialization == 'on')
    robot_class = smoothed_robot_class(robot_class, torch, args.interpolation == 'on',
                                     args.time_constant, log_path, args.tracking_error_limit)
    robot_class = collection_home_robot_class(robot_class, torch)
    robot = robot_class()
    server = zerorpc.Server(robot)
    server.bind("tcp://192.168.0.103:4242")
    print("[ARM CONTROL] serialization {}; interpolation {} (tau={}s)".format(
        args.serialization.upper(), args.interpolation.upper(), args.time_constant), flush=True)
    print("[ARM DISPATCH] log: {}".format(log_path), flush=True)
    print('[ARM CONTROL] tracking error limit: {} rad'.format(args.tracking_error_limit), flush=True)
    print('[ARM CONTROL] official Polymetis gains: {}'.format(DEFAULT_GAINS), flush=True)
    serve(server, robot)


def serve(server, robot):
    def stop(signum, frame):
        robot._owner.request_stop()
        raise SystemExit(128 + signum)

    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    previous = {sig: signal.signal(sig, stop) for sig in signals}
    try:
        server.run()
    finally:
        for sig in signals:
            signal.signal(sig, signal.SIG_IGN)
        try:
            # Shutdown must not start a new impedance policy or issue HOME.
            try:
                robot._owner.stop()
            finally:
                try:
                    server.close()
                finally:
                    dispatcher = getattr(robot, '_joint_dispatcher', None)
                    if dispatcher is not None:
                        dispatcher.close()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    main()
