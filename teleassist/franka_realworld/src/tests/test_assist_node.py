"""Real ROS messages on an isolated domain; skipped where ROS is not installed."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1]

SCENARIO = """
import io, json, sys, time
sys.path.insert(0, {src!r})
import numpy as np, rclpy
from std_msgs.msg import Bool, Float64MultiArray
from assist_node import AssistNode
from joint_transport import joint_qos

HOME = [0.0, -0.6283, 0.0, -2.5133, 0.0, 1.8850, 0.0]
config = dict(control_hz=15.0, residual=dict(max_step_mm=3.0, max_step_deg=2.0, workspace_m=dict(x=[-1, 1], y=[-1, 1], z=[-1, 1])))
log = io.StringIO()
rclpy.init()
node = AssistNode(config, 'best_effort', log)
# Same remap and QoS as the robot node started by launch.py.
robot = rclpy.create_node('fake_robot', cli_args=[
    '--ros-args', '-r', '/gello/joint_command:=/teleassist/joint_command'])
gello = rclpy.create_node('fake_gello')
received = []
robot.create_subscription(Float64MultiArray, '/gello/joint_command',
                          lambda msg: received.append(list(msg.data)), joint_qos('best_effort'))
pubs = dict(gello=gello.create_publisher(Float64MultiArray, '/gello/joint_command', joint_qos('best_effort')))
for name, kind in [('joint_positions', Float64MultiArray), ('cartesian_position', Float64MultiArray),
                   ('action_enabled', Bool)]:
    pubs[name] = gello.create_publisher(kind, '/droid_ros/' + name, 10)
pubs['residual'] = gello.create_publisher(Float64MultiArray, '/teleassist/residual', 1)

def send(seconds, following, residual=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        pubs['joint_positions'].publish(Float64MultiArray(data=HOME + [0.0]))
        pubs['cartesian_position'].publish(Float64MultiArray(data=[0.4, 0.0, 0.5, 3.1, 0.0, 0.0, 0.0]))
        pubs['action_enabled'].publish(Bool(data=following))
        if residual:
            pubs['residual'].publish(Float64MultiArray(data=residual))
        pubs['gello'].publish(Float64MultiArray(data=HOME + [0.5]))
        for item in (gello, node, robot):
            for _ in range(8):
                rclpy.spin_once(item, timeout_sec=0.002)
    return received[-1]

UP = [0.0, 0.0, -0.003, 0.0, 0.0, 0.0, 0.0] + [0.0] * 6     # Residual, gripper, noise
human = HOME + [0.0]                                   # A half-closed GELLO trigger leaves the gripper open
assert send(1.0, False, UP) == human                   # No residual while following is off
assert send(1.0, True) == human                        # Zero residual is exact pass-through
moved = send(1.0, True, UP)
assert moved != human and moved[7] == 0.0, moved
held = send(0.5, True)
assert held != human                                   # The offset is remembered
assert send(0.5, False) == human                       # Following off clears it
kinds = set(json.loads(line)['kind'] for line in log.getvalue().splitlines())
assert kinds == set(['command', 'state', 'step']), kinds
"""

POLICY_SCENARIO = """
import io, json, sys, time
sys.path.insert(0, {src!r})
import tempfile
from pathlib import Path
import cv2, numpy as np, rclpy
from experience import FILE_NAME, ExperienceWriter, read_experience
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool, Float64MultiArray
from assist_node import AssistNode
from observation import HISTORY, largest_step
from policy_node import IMAGE_TOPIC, PolicyNode
from joint_transport import joint_qos

HOME = [0.0, -0.6283, 0.0, -2.5133, 0.0, 1.8850, 0.0]
JPEG = cv2.imencode('.jpg', np.zeros((72, 128, 3), np.uint8))[1].tobytes()
config = dict(control_hz=15.0, residual=dict(max_step_mm=5.0, max_step_deg=2.0, workspace_m=dict(x=[-1, 1], y=[-1, 1], z=[-1, 1])), policy=dict(noise_mm=5.0))
assist_log, policy_log = io.StringIO(), io.StringIO()
rclpy.init()
assist = AssistNode(config, 'best_effort', assist_log)
class ZeroPolicy:
    updates = 0
    def __call__(self, rgb, state):
        assert rgb.shape == (180, 320, 3)
        assert state.shape == (145,) and state[18] == 1.0
        return np.zeros((5, 7))
    def reload(self):
        pass
    def weights_age_ms(self):
        return None

session = Path(tempfile.mkdtemp())
policy = PolicyNode(config, ZeroPolicy(), policy_log, ExperienceWriter(session))
world = rclpy.create_node('fake_world')
received = []
world.create_subscription(Float64MultiArray, '/teleassist/joint_command',
                          lambda msg: received.append(list(msg.data)), joint_qos('best_effort'))
from rclpy.qos import QoSProfile, ReliabilityPolicy
latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
gello = world.create_publisher(Float64MultiArray, '/gello/joint_command', latest)
image = world.create_publisher(CompressedImage, IMAGE_TOPIC, latest)
joints = world.create_publisher(Float64MultiArray, '/droid_ros/joint_positions', 10)
pose = world.create_publisher(Float64MultiArray, '/droid_ros/cartesian_position', 10)
following = world.create_publisher(Bool, '/droid_ros/action_enabled', 10)

def send(seconds, on, with_image):
    received.clear()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        joints.publish(Float64MultiArray(data=HOME + [0.0]))
        pose.publish(Float64MultiArray(data=[0.4, 0.0, 0.5, 3.1, 0.0, 0.0]))
        following.publish(Bool(data=on))
        if with_image:
            image.publish(CompressedImage(format='jpeg', data=JPEG))
        gello.publish(Float64MultiArray(data=HOME + [0.5]))
        for node in (world, assist, policy):
            for _ in range(8):
                rclpy.spin_once(node, timeout_sec=0.001)
    assert received, 'No commands received from /teleassist/joint_command; check discovery and QoS'
    return np.array(received)

human = np.array(HOME + [0.0])
send(0.5, False, True)
assert not policy_log.getvalue()                          # The policy only runs while following
time.sleep(0.4)
assert (send(1.0, True, False) == human).all()            # No image: the human command is unchanged
send(0.3, False, True)
commands = send(3.0, True, True)
assert np.abs(commands - human).max() > 0.002             # The noise reaches the robot
assert np.abs(commands - human).max() < 0.2
assert (send(0.5, False, True)[-1] == human).all()

steps = [record for record in map(json.loads, assist_log.getvalue().splitlines()) if record['kind'] == 'step']
answered = [step for step in steps if step['residual_received']]
outputs = [record for record in map(json.loads, policy_log.getvalue().splitlines()) if 'compute_ms' in record]
assert set(r['chunk_index'] for r in outputs) == {{0, 1, 2}}
assert len(outputs) > 10 and len(answered) >= 0.7 * len(outputs), (len(answered), len(outputs))
assert max(np.linalg.norm(step['offset']) for step in steps) < 0.03    # Noise stays near zero
# Every residual that was used is a recent answer of the policy, unchanged.
for step in answered:
    recent = [np.add(r['output'][:6], r['noise']) for r in outputs if 0 < step['t'] - r['t'] < 0.5]
    assert any(np.allclose(step['residual_requested'], residual) for residual in recent), step
# The learner sees one row per answer, with the residual applied at that same step.
rows = read_experience(session / FILE_NAME)
assert len(rows) == len(outputs) == len(list((session / 'images').iterdir()))
# The final HISTORY entries are 7-D actions, newest first.
latest = rows['state'][:, -HISTORY * 7:].reshape(len(rows), HISTORY, 7)[:, 0]
np.testing.assert_allclose(latest[:, :6], rows['total'] / largest_step(config), atol=1e-6)
np.testing.assert_array_equal(latest[:, 6], 2 * rows['closed'] - 1)
applied = dict()
for step in steps:
    applied.setdefault(step['step'], []).append(step['residual'])
for row in rows:
    if row['step'] > 0:
        assert any(np.allclose(row['residual'], value, atol=1e-7) for value in applied[int(row['step'])]), row['step']
assert np.abs(rows['residual']).max() > 0.001
"""


class AssistNodeTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("rclpy"), "ROS 2 is not installed here")
    def test_residual_does_not_carry_across_following_changes(self):
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import Mock
        from assist_node import AssistNode
        from std_msgs.msg import Bool, Float64MultiArray

        from observation import ACTION_FIELDS
        no_action = np.zeros(sum(ACTION_FIELDS.values()))
        node = SimpleNamespace(following=False, action=no_action, action_received=False,
                               offset=Mock(), gripper=Mock(), previous=None)
        request = Float64MultiArray(data=[0.003] + [0.0] * 12)
        AssistNode.on_action(node, request)
        np.testing.assert_array_equal(node.action, no_action)
        AssistNode.on_following(node, Bool(data=True))
        AssistNode.on_action(node, request)
        np.testing.assert_array_equal(node.action, request.data)
        AssistNode.on_following(node, Bool(data=False))
        np.testing.assert_array_equal(node.action, no_action)
        node.offset.reset.assert_called_once()
        node.gripper.reset.assert_called_once()
        # Clear even a queued request when a new following session begins.
        node.action = np.array(request.data)
        AssistNode.on_following(node, Bool(data=True))
        np.testing.assert_array_equal(node.action, no_action)

    @unittest.skipUnless(importlib.util.find_spec("rclpy"), "ROS 2 is not installed here")
    def test_pass_through_residual_hold_and_reset(self):
        self.run_scenario(SCENARIO)

    @unittest.skipUnless(all(map(importlib.util.find_spec, ("rclpy", "torch", "torchvision"))),
                         "ROS 2 or torch is not installed here")
    def test_policy_answers_every_step_through_ros(self):
        self.run_scenario(POLICY_SCENARIO)

    def run_scenario(self, scenario):
        env = dict(os.environ, ROS_DOMAIN_ID="188", ROS_LOCALHOST_ONLY="1")
        with tempfile.TemporaryDirectory() as folder:
            env["ROS_LOG_DIR"] = folder
            result = subprocess.run([sys.executable, "-B", "-c", scenario.format(src=str(SRC))],
                                    env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class FrameTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("rclpy"), "ROS 2 is not installed here")
    def test_a_recorded_motion_given_back_as_residual_moves_the_hand_the_same_way(self):
        """What the policy imitates (recorded motion) must mean the same as what it outputs (residual)."""
        import numpy as np
        from assist_node import motion
        from kinematics import FrankaArm
        from residual import HandOffset

        arm = FrankaArm()
        offset = HandOffset(arm, 0.005, np.radians(2), [[-1, 1]] * 3)
        home = np.array([0.0, -0.6283, 0.0, -2.5133, 0.0, 1.8850, 0.0])
        for _ in range(10):                                    # Some offset and turn already
            offset.step(np.array([0.004, -0.002, 0.001, 0.01, 0.02, -0.03]), home)
        before = offset.target(home)
        moved = home + 0.2 * np.array([0.02, -0.01, 0.015, 0.01, -0.02, 0.01, 0.03])    # The human moves GELLO
        human = motion(arm.hand(home), arm.hand(moved), before[1])
        self.assertLess(np.linalg.norm(human[:3]), 0.005)

        replay = HandOffset(arm, 0.005, np.radians(2), [[-1, 1]] * 3)
        for _ in range(10):
            replay.step(np.array([0.004, -0.002, 0.001, 0.01, 0.02, -0.03]), home)
        np.testing.assert_allclose(replay.step(human, home), human, atol=1e-9)
        after = replay.target(home)
        wanted = (arm.hand(moved)[0] - arm.hand(home)[0], arm.hand(moved)[1] @ arm.hand(home)[1].T)
        np.testing.assert_allclose(after[0] - before[0], wanted[0], atol=1e-9)
        np.testing.assert_allclose(after[1] @ before[1].T, wanted[1], atol=1e-9)


class LaunchTests(unittest.TestCase):
    def test_robot_node_is_remapped_to_the_assist_command(self):
        import launch
        import verification
        original = verification.robot_arguments
        self.addCleanup(setattr, verification, "robot_arguments", original)
        launch.route_robot_through_assist(verification)
        self.assertEqual(verification.robot_arguments(), original() + [
            "-r", "/gello/joint_command:=/teleassist/joint_command"])
        self.assertIn("--ros-args", original())

    def test_gello_workflow_is_imported_instead_of_the_collector(self):
        import launch  # noqa: F401  (sets the import path)
        import main
        self.assertIn("gello_cali", main.__file__)

    def test_config_is_valid(self):
        import launch
        config = launch.load_config(launch.ROOT / "config.yaml")
        self.assertTrue(Path(config["session_root"]).is_absolute())


if __name__ == "__main__":
    unittest.main()
