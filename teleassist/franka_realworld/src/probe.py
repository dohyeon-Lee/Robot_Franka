"""Sends known residual steps while GELLO is held still, to see how far the robot really moves.

Steps are along the hand axes: x and y sideways, -z away from the fingers ("up" when the
hand points down). The gripper is left to the human.

Starts when following turns on and stops for good when it turns off.
"""
import argparse
from pathlib import Path
import time

import numpy as np

from observation import ACTION_FIELDS, ACTION_TOPIC, pack

STILL_S = 10.0                # Hand tremor is measured before the first move
STEP_SIZES_MM = (1, 3, 5)
STEP_COUNTS = (1, 5)          # A single step, then several in a row
STEP_INTERVAL_S = 2 / 15      # Every second control step, so that none is overwritten
SETTLE_S = 1.5


def schedule():
    """[(seconds after following starts, translation in metres)]: along each hand axis, and back each time."""
    steps, t = [], STILL_S
    for size in STEP_SIZES_MM:
        for count in STEP_COUNTS:
            for axis in -np.eye(3)[::-1]:
                for direction in (axis, -axis):
                    for _ in range(count):
                        steps.append((t, direction * size / 1000))
                        t += STEP_INTERVAL_S
                    t += SETTLE_S
    return steps


def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from std_msgs.msg import Bool, Float64MultiArray

    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=Path, required=True)
    notice_path = parser.parse_args().session / "notice.txt"
    steps = schedule()
    total = steps[-1][0] + SETTLE_S
    started = None
    finished = False

    rclpy.init(args=[])
    node = rclpy.create_node("teleassist_probe")
    publisher = node.create_publisher(Float64MultiArray, ACTION_TOPIC, 1)

    def show(text):
        notice_path.write_text(text)

    def on_following(msg):
        nonlocal started, finished
        if msg.data and started is None and not finished:
            started = time.monotonic()
            show(f"Hold GELLO still for {total:.0f} s. Robot motion starts after {STILL_S:.0f} s.")
        elif not msg.data and started is not None and not finished:
            finished = True
            show("Probe interrupted. Exit and restart the probe.")

    def send_due_step():
        nonlocal finished
        if started is None or finished:
            return
        elapsed = time.monotonic() - started
        if steps and elapsed >= steps[0][0]:
            translation = steps.pop(0)[1]
            publisher.publish(Float64MultiArray(data=pack(
                ACTION_FIELDS, residual=np.append(translation, np.zeros(3)), gripper=0.0, noise=np.zeros(6))))
        elif elapsed >= total:
            finished = True
            show("Probe complete. Press RECORD to stop, then exit.")

    show("Probe ready. Clear the workspace, align GELLO and press RECORD.")
    node.create_subscription(Bool, "/droid_ros/action_enabled", on_following, 10)
    node.create_timer(0.01, send_due_step)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
