"""Offline checks of action dimensions, GELLO tracking and delayed labels."""
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experience import ExperienceWriter, filenames, read_experience, row_type
from kinematics import FrankaArm
from observation import JointHistory, motion_scale, output_size, state_size
from residual import HandOffset, JointOffset, TranslationOffset, rotation_vector

HOME = np.array([0., -0.6283, 0., -2.5133, 0., 1.885, 0.])
WORKSPACE = [[0.3, 0.75], [-0.35, 0.25], [0.05, 0.5]]
HAS_TORCH = all(importlib.util.find_spec(x) for x in ("torch", "torchvision", "cv2"))


def settings(space):
    return dict(action_space=space, mode="learn", control_hz=15, policy=dict(noise_mm=0),
                residual=dict(max_step_mm=2.5, max_step_deg=1, max_joint_step_deg=0.25,
                              workspace_m=dict(zip("xyz", WORKSPACE))),
                learning=dict(correction_steps=[9, 11], present_first=False))


class SpaceTests(unittest.TestCase):
    def test_joint_state_keeps_only_current_proprio_and_eight_commands(self):
        cfg = settings("joint")
        scale = motion_scale(cfg)
        history = JointHistory(scale)
        self.assertEqual(state_size(cfg), 72)
        self.assertEqual(output_size(cfg), 8)
        for step in range(11):
            obs = dict(step=[step], joints=np.r_[HOME + step * .01, step * .025],
                       joint_total=scale * step, closed=np.array([step % 2]))
            state = history.add(obs)
        np.testing.assert_allclose(state[:8], np.r_[HOME + .1, .75])
        actions = state[8:].reshape(8, 8)
        for index, row in enumerate(actions):
            np.testing.assert_allclose(row[:7], 10 - index)
            self.assertEqual(row[7], 2 * (index % 2) - 1)
        obs["step"] = [12]
        reset = history.add(obs)[8:].reshape(8, 8)
        np.testing.assert_array_equal(reset[:, :7], 0)
        np.testing.assert_array_equal(reset[:, 7], -1)

    def test_joint_files_do_not_reuse_old_135d_layout(self):
        cfg = settings("joint")
        self.assertEqual(row_type(cfg)["state"].shape, (72,))
        self.assertTrue(all("joint_state72" in name for name in filenames(cfg)))
        for space in ("eef", "xyz"):
            self.assertEqual(state_size(settings(space)), 145)

    def test_default_allows_both_directions_below_the_old_z_floor(self):
        import launch
        cfg = launch.load_config(launch.ROOT / "config.yaml")
        self.assertNotIn("workspace_m", cfg["residual"])
        arm = FrankaArm()
        q = HOME.copy()
        q[1] += .95
        pos, rot = arm.hand(q)
        self.assertLess(pos[2], .05)
        for sign in (-1, 1):
            move = rot.T @ np.array([0., 0., .001 * sign])
            for cls in (HandOffset, TranslationOffset):
                offset = cls(arm, .0025, np.radians(1), None)
                offset.step(np.r_[move, np.zeros(3)], q)
                self.assertAlmostEqual(offset.target(q)[0][2] - pos[2], sign * .001)
            joint = JointOffset(arm, .0025, np.radians(1), None, np.radians(.4))
            delta = joint.step(sign * arm.jacobian(q, pos)[2], q)
            after = arm.hand(joint.command(q, 1/15))[0]
            self.assertGreater(sign * (after[2] - pos[2]), 0)
            self.assertLessEqual(np.linalg.norm(after - pos), .0025)
            self.assertLessEqual(np.linalg.norm(delta), np.radians(.4) + 1e-12)

    def test_xyz_ignores_rotation_even_when_gello_turns(self):
        arm = FrankaArm()
        offset = TranslationOffset(arm, 0.0025, np.radians(1), WORKSPACE)
        for q in (HOME, HOME + np.array([0, 0, 0, 0, 0, 0, .08])):
            applied = offset.step(np.array([.001, 0, 0, .02, -.1, .02]), q)
            self.assertGreater(np.linalg.norm(applied[:3]), 0)
            np.testing.assert_array_equal(applied[3:], 0)
            np.testing.assert_allclose(offset.target(q)[1], arm.hand(q)[1])
            actual = arm.hand(offset.command(q, 1/15))[1]
            self.assertLess(np.linalg.norm(rotation_vector(actual @ arm.hand(q)[1].T)), 1e-4)

    def test_joint_limits_fk_and_reset(self):
        arm = FrankaArm()
        step = np.radians(.25)
        offset = JointOffset(arm, .0025, np.radians(1), WORKSPACE, step)
        q = HOME.copy()
        for dq in [np.eye(7)[6] * .001, *np.random.default_rng(0).normal(size=(50, 7))]:
            applied = offset.step(dq, HOME)
            new = offset.command(HOME, 1/15)
            np.testing.assert_allclose(new - q, applied, atol=1e-12)
            self.assertLessEqual(np.linalg.norm(applied), step + 1e-12)
            self.assertTrue(offset.feasible(q, new))
            self.assertTrue(np.all((new >= arm.lower) & (new <= arm.upper)))
            q = new
        self.assertGreater(np.linalg.norm(q - HOME), 0)
        offset.reset()
        np.testing.assert_array_equal(offset.command(HOME, .01), HOME)
        offset.low = offset.high = arm.hand(HOME)[0]
        np.testing.assert_array_equal(offset.step(np.eye(7)[0], HOME), 0)

    @unittest.skipUnless(HAS_TORCH, "torch unavailable")
    def test_replay_targets_and_files_are_separate(self):
        from replay import ReplayBuffer
        from policy import check_settings, fixed_settings
        self.assertEqual(len({filenames(settings(s)) for s in ("joint", "xyz", "eef")}), 3)
        with self.assertRaises(ValueError):
            check_settings({"settings": fixed_settings(settings("eef"))}, settings("xyz"))
        for space in ("joint", "xyz"):
            cfg = settings(space)
            scale = motion_scale(cfg)
            rows = np.zeros(17, row_type(cfg))
            rows["step"] = np.arange(17)
            rows["human"][10:] = .2 * scale
            rows["residual"][1:] = .3 * scale
            rows["closed"][3:] = 1
            buf = ReplayBuffer("cpu", scale, [9, 11], capacity=20, motion_dim=output_size(cfg)-1,
                               read=lambda path: np.zeros(1))
            buf.add(rows, Path("."))
            import torch
            expected = [.5] * (output_size(cfg)-1) + [1.]
            np.testing.assert_allclose(buf.targets(torch.tensor([0]))[0], [expected] * 5, atol=1e-6)

    @unittest.skipUnless(HAS_TORCH and importlib.util.find_spec("rclpy"), "ROS or torch unavailable")
    def test_policy_assist_experience_round_trip_without_ros_transport(self):
        import cv2
        from rclpy.node import Node
        from std_msgs.msg import Float64MultiArray
        from assist_node import AssistNode
        from policy_node import PolicyNode
        jpeg = cv2.imencode(".jpg", np.zeros((180, 320, 3), np.uint8))[1].tobytes()
        for space in ("joint", "xyz"):
            cfg = settings(space)
            with tempfile.TemporaryDirectory() as tmp, patch.object(Node, "__init__", return_value=None), \
                    patch.object(Node, "create_publisher", side_effect=lambda *args: Mock()), \
                    patch.object(Node, "create_subscription"), patch.object(Node, "create_timer"):
                session = Path(tmp)
                writer = ExperienceWriter(session, cfg)
                self.addCleanup(writer.file.close)
                actor = Mock(updates=1)
                actor.weights_age_ms.return_value = 1.
                actor.return_value = np.tile(np.r_[.001, np.zeros(output_size(cfg)-1)], (4, 1))
                assist = AssistNode(cfg, "best_effort", io.StringIO())
                policy = PolicyNode(cfg, actor, io.StringIO(), writer)
                assist.following = True
                for step in range(3):
                    q = HOME.copy()
                    q[-1] += step * .002
                    msg = Float64MultiArray(data=[*q, 0.])
                    assist.on_gello(msg)
                    assist.on_joints(msg)
                    assist.on_ee_pose(Float64MultiArray(data=[0.] * 6))
                    assist.control_step()
                    policy.on_image(Mock(data=jpeg))
                    policy.on_observation(assist.observation_pub.publish.call_args.args[0])
                    assist.on_action(policy.action_pub.publish.call_args.args[0])
                rows = read_experience(session / filenames(cfg)[0], config=cfg)
                self.assertEqual(rows["state"].shape, (3, state_size(cfg)))
                self.assertAlmostEqual(rows["residual"][1, 0], .001, places=6)
                dim = 8 if space == "joint" else 7
                self.assertGreater(abs(rows["total"][1, -1]), .001)
                np.testing.assert_allclose(rows["state"][1, -8*dim:-7*dim-1],
                                           rows["total"][1] / motion_scale(cfg), atol=1e-6)
                if space == "xyz":
                    np.testing.assert_array_equal(rows["residual"][:, 3:], 0)
                else:
                    np.testing.assert_allclose(rows["human"][1], [0]*6 + [.002], atol=1e-7)
                    np.testing.assert_allclose(rows["total"][1], rows["human"][1]+rows["residual"][1])

    @unittest.skipUnless(HAS_TORCH, "torch unavailable")
    def test_joint_exploration_tracks_bounded_feedback_and_returns_to_zero(self):
        from policy import JointExplorationNoise
        limit = np.radians(.4)
        generator = JointExplorationNoise(.2, limit, (3, 3), seed=123)
        offset = np.zeros(7)
        first = generator.step(offset)
        np.testing.assert_allclose(first * 3, generator.target)
        # Simulate the first command being dropped. Use the actual offset, not the request.
        for _ in range(2):
            offset += generator.step(offset)
        np.testing.assert_allclose(offset, generator.target)
        for _ in range(3):
            offset += generator.step(offset, returning=True)
        np.testing.assert_allclose(offset, 0, atol=1e-12)
        generator = JointExplorationNoise(10, limit, (3, 8), seed=7)
        for _ in range(300):
            change = generator.step(offset)
            self.assertLessEqual(np.linalg.norm(change), limit + 1e-12)
            offset += change

    @unittest.skipUnless(HAS_TORCH and importlib.util.find_spec("rclpy"), "ROS or torch unavailable")
    def test_joint_noise_warmup_feedback_replay_and_handover(self):
        import cv2
        import torch
        from rclpy.node import Node
        from std_msgs.msg import Float64MultiArray
        from assist_node import AssistNode
        from policy_node import PolicyNode
        from policy import JointExplorationNoise, MIN_UPDATES
        from replay import ReplayBuffer
        from observation import JOINT_ACTION, unpack
        jpeg = cv2.imencode(".jpg", np.zeros((180, 320, 3), np.uint8))[1].tobytes()
        cfg = settings("joint")
        cfg["policy"].update(joint_noise_deg=.2, noise_hold_steps=[3, 8])
        with tempfile.TemporaryDirectory() as tmp, patch.object(Node, "__init__", return_value=None), \
                patch.object(Node, "create_publisher", side_effect=lambda *args: Mock()), \
                patch.object(Node, "create_subscription"), patch.object(Node, "create_timer"):
            session = Path(tmp)
            writer = ExperienceWriter(session, cfg)
            self.addCleanup(writer.file.close)
            actor = Mock(updates=MIN_UPDATES-1)
            actor.weights_age_ms.return_value = 1.
            actor.return_value = np.tile(np.r_[.001, np.zeros(6), 1.], (4, 1))
            assist = AssistNode(cfg, "best_effort", io.StringIO())
            policy = PolicyNode(cfg, actor, io.StringIO(), writer, session)
            self.assertIsNotNone(policy.joint_noise)
            policy.joint_noise = JointExplorationNoise(.2, motion_scale(cfg)[0], seed=7)
            assist.following = True

            def tick():
                msg = Float64MultiArray(data=[*HOME, 0.])
                assist.on_gello(msg)
                assist.on_joints(msg)
                assist.on_ee_pose(Float64MultiArray(data=[0.] * 6))
                assist.control_step()
                policy.on_image(Mock(data=jpeg))
                policy.on_observation(assist.observation_pub.publish.call_args.args[0])
                answer = policy.action_pub.publish.call_args.args[0]
                assist.on_action(answer)
                return unpack(answer.data, JOINT_ACTION)

            for _ in range(25):
                answer = tick()
                self.assertFalse(answer["residual"].any() or answer["gripper"].any())
            self.assertTrue(np.any(assist.sent[:7] != HOME))
            rows = read_experience(session / filenames(cfg)[0], config=cfg)
            self.assertTrue(rows["noise"].any())
            np.testing.assert_array_equal(rows["residual"], rows["noise"])
            np.testing.assert_allclose(rows["total"], rows["noise"], atol=1e-8)
            np.testing.assert_allclose(rows["state"][:, 8:15], rows["total"]/motion_scale(cfg), atol=1e-6)
            buffer = ReplayBuffer("cpu", motion_scale(cfg), [5, 7], capacity=40, read=lambda _: np.zeros(1))
            buffer.add(rows, session)
            np.testing.assert_allclose(buffer.targets(torch.tensor([0]))[..., :7], 0)
            pause = session / "pause_learning.request"
            pause.touch()
            for _ in range(10):
                tick()
            np.testing.assert_allclose(assist.sent[:7], HOME, atol=1e-9)
            pause.unlink()
            for _ in range(5):
                tick()
            actor.updates = MIN_UPDATES
            for _ in range(15):
                answer = tick()
                if answer["residual"].any():
                    break
                self.assertFalse(answer["gripper"].any())
            self.assertTrue(answer["residual"].any())
            self.assertFalse(answer["noise"].any())
            np.testing.assert_allclose(assist.sent[:7], HOME, atol=1e-9)
            self.assertIsNone(policy.joint_noise)
            self.assertIsNone(PolicyNode(cfg, actor, io.StringIO()).joint_noise)
            actor.updates = 0
            self.assertIsNone(PolicyNode(dict(cfg, mode="policy"), actor, io.StringIO()).joint_noise)
            cfg["policy"]["joint_noise_deg"] = 0
            self.assertIsNone(PolicyNode(cfg, actor, io.StringIO()).joint_noise)
