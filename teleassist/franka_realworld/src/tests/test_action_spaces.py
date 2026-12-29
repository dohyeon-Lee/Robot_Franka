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
from observation import joint_state, motion_scale, output_size, state_size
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
    def test_joint_state_uses_only_current_measurements(self):
        cfg = settings("joint")
        self.assertEqual(state_size(cfg), 8)
        self.assertEqual(output_size(cfg), 8)
        obs = dict(joints=np.r_[HOME, .25])
        expected = np.r_[HOME, .75]
        np.testing.assert_allclose(joint_state(obs), expected)
        obs.update(step=[12], joint_total=np.ones(7), closed=[1])
        np.testing.assert_allclose(joint_state(obs), expected)
        np.testing.assert_array_equal(obs["joints"], np.r_[HOME, .25])

    def test_joint_files_do_not_reuse_history_layouts(self):
        cfg = settings("joint")
        self.assertEqual(row_type(cfg)["state"].shape, (8,))
        self.assertTrue(all("joint_state8_axis" in name for name in filenames(cfg)))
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
            joint = JointOffset(arm, np.radians(.4))
            delta = joint.step(sign * arm.jacobian(q, pos)[2], q)
            after = arm.hand(joint.command(q, 1/15))[0]
            self.assertGreater(sign * (after[2] - pos[2]), 0)
            self.assertLessEqual(np.max(abs(delta)), np.radians(.4) + 1e-12)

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

    def test_joint_integrates_beyond_one_rad_and_stops_at_joint_bound(self):
        arm = FrankaArm()
        step = np.radians(.4)
        offset = JointOffset(arm, step)
        request = np.eye(7)[6] * step
        for _ in range(500):
            offset.step(request, HOME)
            sent = offset.command(HOME, 1/20)
        self.assertGreater(offset.delta[6], 1.)
        self.assertAlmostEqual(sent[6], arm.upper[6])
        np.testing.assert_allclose(offset.step(request, HOME), 0, atol=1e-12)
        self.assertAlmostEqual(offset.step(-request, HOME)[6], -step)
        offset.reset()
        np.testing.assert_array_equal(offset.command(HOME, .05), HOME)

    def test_joint_axes_reversal_drop_and_send_rate(self):
        arm = FrankaArm()
        step = np.radians(.4)
        offset = JointOffset(arm, step)
        request = np.array([0, 0, 0, 0, .8, 0, -2.]) * step
        applied = offset.step(request, HOME)
        np.testing.assert_allclose(applied, np.clip(request, -step, step), atol=1e-12)
        self.assertGreater(np.linalg.norm(applied), step)
        sent = offset.command(HOME, .001)
        self.assertLessEqual(abs(sent - HOME).max(), .0015 + 1e-12)
        offset.command(HOME, .05)
        reverse = offset.step(-request, HOME)
        self.assertLessEqual(abs(reverse - applied).max(), step + 1e-12)
        np.testing.assert_allclose(offset.step(np.zeros(7), HOME), 0, atol=1e-12)

    def test_joint_steps_are_not_halved_by_cartesian_limits(self):
        import launch
        cfg = launch.load_config(launch.ROOT / "config.yaml", "joint")
        for key in ("max_step_mm", "max_step_deg"):
            self.assertNotIn(key, cfg["residual"])
            self.assertIn(key, launch.load_config(launch.ROOT / "config.yaml", "eef")["residual"])
        arm = FrankaArm()
        offset = JointOffset(arm, np.radians(1))
        request = np.radians([0, 1, 0, -1, 0, -1, 0])
        start, rot = arm.hand(HOME)
        end, turned = arm.hand(HOME + request)
        self.assertGreater(np.linalg.norm(end - start), .005)
        self.assertGreater(np.linalg.norm(rotation_vector(turned @ rot.T)), np.radians(1))
        np.testing.assert_allclose(offset.step(request, HOME), request, atol=1e-12)
        np.testing.assert_allclose(offset.command(HOME, .05), HOME + request, atol=1e-12)

    def test_joint_limits_fk_and_reset(self):
        arm = FrankaArm()
        step = np.radians(.25)
        offset = JointOffset(arm, step, WORKSPACE)
        q = HOME.copy()
        for dq in [np.eye(7)[6] * .001, *np.random.default_rng(0).normal(size=(50, 7))]:
            applied = offset.step(dq, HOME)
            new = offset.command(HOME, 1/15)
            np.testing.assert_allclose(new - q, applied, atol=1e-12)
            self.assertLessEqual(np.max(abs(applied)), step + 1e-12)
            self.assertTrue(offset.within_workspace(q, new))
            self.assertTrue(np.all((new >= arm.lower) & (new <= arm.upper)))
            q = new
        self.assertGreater(np.linalg.norm(q - HOME), 0)
        offset.reset()
        np.testing.assert_array_equal(offset.command(HOME, .01), HOME)
        offset.low = offset.high = arm.hand(HOME)[0]
        np.testing.assert_array_equal(offset.step(np.eye(7)[0], HOME), 0)

    @unittest.skipUnless(HAS_TORCH, "torch unavailable")
    def test_joint_training_keeps_z_scores_outside_unit_range(self):
        import torch
        from training import limit_training_targets
        from policy import fixed_settings, check_settings
        for degrees in (0.25, 0.4):
            cfg = settings("joint")
            cfg["residual"]["max_joint_step_deg"] = degrees
            scale = motion_scale(cfg)
            raw = np.random.default_rng(42).normal(size=(3, 5, 7)) * scale
            raw[0] = np.array([[0]*7, [.2, -.1]+[0]*5, [1]+[0]*6, [2, -1]+[0]*5, [.7]*7]) * scale
            grip = np.ones((3, 5, 1))
            grip[:, 1::2] = -1
            wanted = torch.tensor(np.concatenate([raw / scale, grip], axis=-1))
            result = limit_training_targets(wanted, "joint").numpy()
            expected = raw
            np.testing.assert_allclose(result[..., :7] * scale, expected, atol=1e-12)
            np.testing.assert_array_equal(result[..., 7:], grip)
            self.assertTrue(all("_axis_same_step_zscore" in f for f in filenames(cfg)))
            legacy = fixed_settings(cfg)
            del legacy["joint_target_limit"]
            with self.assertRaises(ValueError):
                check_settings({"settings": legacy}, cfg)
        for space, size in (("eef", 7), ("xyz", 4)):
            x = torch.linspace(-2, 2, 5 * size).reshape(1, 5, size)
            torch.testing.assert_close(limit_training_targets(x, space), x.clamp(-1, 1))

    @unittest.skipUnless(HAS_TORCH, "torch unavailable")
    def test_joint_statistics_ignore_gaps_and_freeze_across_batches(self):
        import torch
        from joint_norm import JointNorm, CALIBRATION_STEPS, validate_stats
        norm = JointNorm("cpu", (.0015, .01))
        n = CALIBRATION_STEPS
        rows = np.zeros(n+4, row_type(settings("joint")))
        rows["step"] = np.arange(n+4)
        rows["step"][2:] += 1
        rows["state"][:, 0] = np.arange(n+4) * .001
        rows["eef_human"][:, 0] = .003
        rows["eef_human"][3] = 0
        rows["human"][:4] = 10
        rows["human"][1] = .01
        rows["human"][4:] = .01
        rows["residual"] = .008
        rows["noise"] = .003
        norm.observe(rows[:1], "one")
        norm.observe(rows[1:3], "one")
        self.assertEqual(norm.count, 1)
        norm.observe(rows[3:4], "one")
        self.assertEqual(norm.count, 1)
        norm.observe(rows[4:-1], "one")
        self.assertEqual(norm.count, n)
        self.assertAlmostEqual(norm.stats[0][0], np.mean(rows["state"][np.r_[0, 3:n+2], 0]), places=5)
        np.testing.assert_allclose(norm.stats[2][:7], .015, atol=1e-7)
        clone = JointNorm("cpu", norm.limits)
        clone.load(norm.stats)
        clone.observe(rows, "two")
        self.assertEqual(norm.stats, clone.stats)
        batch = {"state": torch.zeros(2, 8), "wanted": torch.ones(2, 5, 8)}
        clone.normalize(batch)
        torch.testing.assert_close(batch["wanted"] * clone.a_std + clone.a_mean, torch.ones(2, 5, 8))
        self.assertEqual(batch["wanted"][0, 0, 7], 1)
        with self.assertRaises(ValueError):
            validate_stats(np.zeros((4, 8)))

    @unittest.skipUnless(HAS_TORCH, "torch unavailable")
    def test_joint_policy_inverts_normalization_before_clipping(self):
        import torch
        from policy import Policy
        policy = Policy.__new__(Policy)
        policy.device, policy.updates = "cpu", 299
        policy.scale = np.r_[np.full(7, .01), 1.]
        policy.norm = np.array([[1.]*7+[0.], [.5]*7+[1.], [.002]*7+[0.], [.003]*7+[1.]], np.float32)
        policy.encoder = Mock(return_value=torch.zeros(1, 512))
        policy.actor = Mock()
        policy.actor.sample.return_value = torch.tensor([[[2., 8., -8., 0., 0., 0., 0., -1.]]*5])
        rgb, state = np.zeros((128, 128, 3), np.uint8), np.ones(8, np.float32)
        np.testing.assert_array_equal(policy(rgb, state), np.zeros((4, 8)))
        policy.updates = 300
        out = policy(rgb, state)
        np.testing.assert_allclose(policy.actor.sample.call_args.args[0][0, -8:], [0.]*7+[1.])
        np.testing.assert_allclose(out, np.tile([.008, .01, -.01, .002, .002, .002, .002, -1.], (4, 1)), atol=1e-8)

    @unittest.skipUnless(HAS_TORCH, "torch unavailable")
    def test_joint_same_step_labels_mask_and_no_future_relabelling(self):
        import torch
        from launch import ROOT, load_config
        from observation import POLICY, HUMAN
        from replay import ReplayBuffer
        from steering import steering_limits
        cfg = load_config(ROOT / "config.yaml", "joint")
        self.assertEqual(cfg["learning"]["correction_steps"], [0, 0])
        scale = motion_scale(cfg)
        rows = np.zeros(13, row_type(cfg))
        rows["step"] = np.arange(13)
        rows["human"][:, 0] = np.arange(13) * .1 * scale[0]
        rows["residual"][:, 1] = .2 * scale[1]
        rows["noise"][1, 1] = rows["residual"][1, 1]
        rows["eef_human"][1, 0] = .003
        rows["pull"][3] = 1
        rows["closed"][2:6] = 1
        rows["changed_by"][[2, 6]] = [POLICY, HUMAN]
        buf = ReplayBuffer("cpu", scale, [5, 7], same_step=True, capacity=20,
                           intervention_limits=steering_limits(cfg), read=lambda _: np.zeros(1))
        buf.add(rows[:6], Path("."))
        self.assertEqual(len(buf), 1)
        np.testing.assert_array_equal(buf.masks[0], [True, False, True, False, False])
        target = buf.targets(torch.tensor([0]))[0]
        np.testing.assert_allclose(target[:, 0], [.1, .2, .3, .4, .5], atol=1e-6)
        np.testing.assert_allclose(target[:, 1], [0, .2, .2, .2, .2], atol=1e-6)
        np.testing.assert_array_equal(target[:, -1], [-1, 1, 1, 1, 1])
        buf.add(rows[6:], Path("."), 6)
        torch.testing.assert_close(buf.targets(torch.tensor([0]))[0], target)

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
                self.assertGreater(abs(rows["total"][1, -1]), .001)
                if space == "xyz":
                    np.testing.assert_allclose(rows["state"][1, -56:-50],
                                               rows["total"][1] / motion_scale(cfg), atol=1e-6)
                    np.testing.assert_array_equal(rows["residual"][:, 3:], 0)
                else:
                    np.testing.assert_allclose(rows["state"][1], np.r_[HOME[:6], .002, 1.])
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
            np.testing.assert_allclose(rows["state"], np.tile(np.r_[HOME, 1.], (len(rows), 1)), atol=1e-6)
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
