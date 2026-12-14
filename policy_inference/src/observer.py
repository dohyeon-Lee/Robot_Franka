"""Run the existing DROID ROS observation node with motor input disabled."""
import argparse
from pathlib import Path
import sys

from common import PRIVATE_ROOT


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--params',required=True);args=parser.parse_args()
    sys.path.insert(0,str(PRIVATE_ROOT/'droid/ros2/droid_robot_env'))
    from droid_robot_env.franka_robot_env_node import FrankaRobotEnvNode
    import rclpy
    rclpy.init(args=['--ros-args','--params-file',args.params]);node=None
    try:
        node=FrankaRobotEnvNode();rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()
