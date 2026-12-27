"""record button: check alignment -> follow GELLO -> stop and return HOME.

This is the collector's own EpisodeFlow with the recording parts left empty, so the
start gate, following ON/OFF handshake and HOME behave exactly as in collect_data.
"""
import argparse
from pathlib import Path
import time

import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool, Float64MultiArray
import zerorpc

import paths  # noqa: F401
from episode_flow import EpisodeFlow
from joint_transport import joint_profile, joint_qos
from main import load_settings
from verification import TOGGLE_TOPIC, JointState

TICK_S = 0.05
STOP_TIMEOUT_S = 1.5


class TeleopFlow(Node):
    def __init__(self, settings, session):
        super().__init__("teleassist_flow")
        self.recording = False    # EpisodeFlow's name for "an episode is running"
        self.client = zerorpc.Client(timeout=3, heartbeat=10)
        self.client.connect(settings["robot_home"]["nuc_endpoint"])
        control = self.client.get_joint_smoothing_status()
        if not (control["enabled"] and control["serialization_enabled"]):
            raise RuntimeError("NUC의 직렬화·스무딩이 꺼져 있습니다. ~/dohyeon/start_server.sh로 실행하세요.")

        toggle = self.create_publisher(Bool, TOGGLE_TOPIC, 10)
        state = JointState(settings["verification"])
        self.flow = EpisodeFlow(
            self, state, self.client, settings["calibration"]["reference_joints_rad"], session,
            publish=lambda: toggle.publish(Bool(data=True)))

        self.create_subscription(Float64MultiArray, "/gello/joint_command",
                                 lambda msg: state.receive("GELLO", msg.data),
                                 joint_qos(joint_profile(settings)))
        self.create_subscription(Float64MultiArray, "/droid_ros/joint_positions",
                                 lambda msg: state.receive("Franka", msg.data), 10)
        self.create_subscription(Bool, "/droid_ros/action_enabled",
                                 lambda msg: state.receive_enabled(msg.data), 10)
        self.create_subscription(Bool, "/gello/switch/record",
                                 lambda msg: self.flow.button("record", msg.data), 10)
        self.create_timer(TICK_S, self.tick)

    # --- Called by EpisodeFlow ---

    def _start_episode(self):
        self.recording = True

    def _finish_episode(self, success):
        self.recording = False

    # --- Running and stopping ---

    def tick(self):
        self.flow.tick()
        if self.flow.error:
            raise RuntimeError(self.flow.error)

    def stop(self):
        """Cancel an active HOME, turn following off and wait for the robot node to confirm."""
        self.flow.close()
        deadline = time.monotonic() + STOP_TIMEOUT_S
        try:
            while time.monotonic() < deadline:
                self.flow._drive_following()
                if self.flow.state.enabled is False and self.flow.pending is None:
                    break
                rclpy.spin_once(self, timeout_sec=0.03)
        except RuntimeError as exc:
            self.get_logger().error(f"추종 OFF를 확인하지 못했습니다: {exc}")
        finally:
            self.client.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    args = parser.parse_args()

    # Keep ROS alive on Ctrl+C, so that following can still be turned off.
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = TeleopFlow(load_settings(args.settings), args.session)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
