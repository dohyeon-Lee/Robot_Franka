"""Display joint topics only. No publishers or robot/camera connections."""
import math
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


class JointDisplay(Node):
    def __init__(self):
        super().__init__('dohyeon_joint_display')
        self.latest = {}
        self.is_terminal = sys.stdout.isatty()
        self.create_subscription(Float64MultiArray, '/droid_ros/joint_positions',
                                 lambda msg: self.receive('Franka', msg), 10)
        self.create_subscription(Float64MultiArray, '/gello/joint_command',
                                 lambda msg: self.receive('GELLO', msg), 10)
        self.create_timer(0.2, self.display)

    def receive(self, name, msg):
        self.latest[name] = (list(msg.data), time.monotonic())

    def display(self):
        now = time.monotonic()
        lines = ['Joint angles (rad, 2 decimal places) | Ctrl+C: exit',
                 f"{'':8}" + ''.join(f'{f"J{i}":>9}' for i in range(1, 8))]
        for name in ('Franka', 'GELLO'):
            values, stamp = self.latest.get(name, ([], None))
            status = 'waiting for topic' if stamp is None else f'STALE ({now-stamp:.1f}s)' if now-stamp > 1 else ''
            fields = []
            for index in range(7):
                value = values[index] if index < len(values) else None
                # Avoid a confusing "-0.00" for small negative readings.
                fields.append(f'{(0.0 if abs(value) < 0.005 else value):9.2f}'
                              if value is not None and math.isfinite(value) else f'{"--":>9}')
            lines.append(f'{name:8}' + ''.join(fields) + '  ' + status)
        lines.append('Display only; rounding does not change commands or recorded data.')
        if self.is_terminal:
            print('\033[H\033[J' + '\n'.join(lines), end='', flush=True)
        else:
            print('\n'.join(lines), flush=True)


def main():
    rclpy.init()
    node = JointDisplay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print()


if __name__ == '__main__':
    main()
