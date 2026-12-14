"""Hardware-free adapter checks. Existing policy/control internals are reused."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock,patch
import time
import unittest

import numpy as np

from bridge import node_class


class ExistingNode:
    def __init__(self):
        self._stop_event=SimpleNamespace(is_set=lambda:False)
    def _observation_ready(self):return True
    def _load_remote_policy(self):pass


class BridgeTests(unittest.TestCase):
    def fixture(self,filtered=False,gripper_max_closure=1.,space='joint_velocity',startup=None):
        cfg={'policy':{'observation_max_age_s':1.,'gripper_max_closure':gripper_max_closure},
             'robot':{'max_original_target_error_rad':.2},
             '_action_contract':{'action_space':space,'backend_mode':'original' if space=='joint_position' else 'droid'}}
        if startup is not None:cfg['policy']['startup_filter']=startup
        backend=SimpleNamespace(state=Mock(return_value={'joint_positions':[.1]*7,'gripper_position':.5}),send=Mock())
        node=node_class(SimpleNamespace(OpenPIInferenceNode=ExistingNode),cfg,backend,filtered)()
        for key in ['joint_positions','gripper_position','camera/side_view_1_left/image_raw/compressed',
                    'camera/wrist_left/image_raw/compressed']:node.receipts['/droid_ros/'+key]=time.monotonic()
        return node,backend

    def test_droid_action_and_continuous_gripper_are_preserved(self):
        node,backend=self.fixture();action=np.array([.4]*7+[.5]);node._publish_action(action)
        args=backend.send.call_args.args;np.testing.assert_array_equal(args[0],action)
        self.assertEqual(args[1],'droid')

    def test_gripper_cap_preserves_arm_and_input(self):
        node,backend=self.fixture(gripper_max_closure=.5)
        for command,expected in [(1.,.5),(.5,.5),(.3,.3),(0.,0.),(-.1,0.)]:
            action=np.array([.4]*7+[command]);original=action.copy()
            node._publish_action(action);sent=backend.send.call_args.args[0]
            np.testing.assert_array_equal(sent[:7],original[:7])
            self.assertEqual(sent[7],expected)
            np.testing.assert_array_equal(action,original)

    def test_full_gripper_range_can_be_restored(self):
        node,backend=self.fixture(gripper_max_closure=1.)
        node._publish_action(np.ones(8))
        self.assertEqual(backend.send.call_args.args[0][7],1.)

    def test_absolute_targets_are_sent_without_delta_conversion(self):
        node,backend=self.fixture(space='joint_position',gripper_max_closure=.5)
        action=np.r_[[.15]*7,1.]
        node._publish_action(action)
        sent,mode=backend.send.call_args.args
        np.testing.assert_array_equal(sent[:7],action[:7])
        self.assertEqual(mode,'original');self.assertEqual(sent[7],.5)

    def test_absolute_filter_starts_at_measured_pose_and_keeps_its_origin(self):
        node,backend=self.fixture(True,space='joint_position');action=np.r_[[.3]*7,.5]
        node.filter_started=100.
        with patch('bridge.time.monotonic',return_value=100.):
            node.receipts={key:100. for key in node.receipts};node._publish_action(action)
        np.testing.assert_allclose(backend.send.call_args.args[0][:7],[.1]*7)
        backend.state.return_value={'joint_positions':[.15]*7,'gripper_position':.5}
        with patch('bridge.time.monotonic',return_value=101.):
            node.receipts={key:101. for key in node.receipts};node._publish_action(action)
        np.testing.assert_allclose(backend.send.call_args.args[0][:7],[.2]*7)
        np.testing.assert_array_equal(action,np.r_[[.3]*7,.5])

    def test_absolute_target_error_uses_existing_limit(self):
        node,backend=self.fixture(space='joint_position')
        with self.assertRaisesRegex(RuntimeError,'절대 목표각 오차 초과'):
            node._publish_action(np.ones(8))
        backend.send.assert_not_called()

    def test_remote_action_space_mismatch_is_rejected(self):
        node,backend=self.fixture(space='joint_position')
        node._policy=SimpleNamespace(get_server_metadata=lambda:{'action_space':'joint_velocity'})
        with self.assertRaisesRegex(RuntimeError,'action 형식이 다릅니다'):node._load_remote_policy()
        self.assertIsNone(node._policy);backend.send.assert_not_called()

    def test_stale_camera_prevents_motor_command(self):
        node,backend=self.fixture();node.receipts['/droid_ros/camera/wrist_left/image_raw/compressed']-=2
        with self.assertRaisesRegex(RuntimeError,'관측 수신 중단'):node._publish_action(np.zeros(8))
        backend.send.assert_not_called()

    def test_stop_event_blocks_late_inference_response(self):
        node,backend=self.fixture();node._stop_event.is_set=lambda:True
        node._publish_action(np.zeros(8));backend.send.assert_not_called()

    def test_stop_during_state_rpc_blocks_the_pending_command(self):
        node,backend=self.fixture()
        def state_after_stop():
            node._stop_event.is_set=lambda:True
            return {'joint_positions':[.1]*7,'gripper_position':.5}
        backend.state.side_effect=state_after_stop
        node._publish_action(np.zeros(8));backend.send.assert_not_called()

    def test_filter_leaves_gripper_and_input_array_unchanged(self):
        node,backend=self.fixture(True);action=np.ones(8);node.filter_started=100.
        with patch('bridge.time.monotonic',return_value=100.):
            node.receipts={key:100. for key in node.receipts};node._publish_action(action)
        sent=backend.send.call_args.args[0];np.testing.assert_array_equal(sent[:7],np.zeros(7))
        self.assertEqual(sent[7],1.);np.testing.assert_array_equal(action,np.ones(8))

    def test_gentle_start_begins_at_first_command_after_slow_inference(self):
        node,backend=self.fixture(True,startup={'hold_s':2.,'ramp_s':3.})
        node.filter_started=1.
        action=np.r_[np.ones(7),.5]
        for now,expected in [(100.,0.),(101.9,0.),(102.,0.),(103.5,.5),(105.,1.)]:
            with patch('bridge.time.monotonic',return_value=now):
                node.receipts={key:now for key in node.receipts};node._publish_action(action)
            sent=backend.send.call_args.args[0]
            np.testing.assert_allclose(sent[:7],expected)
            self.assertEqual(sent[7],.5)

    def test_gentle_start_is_only_enabled_by_filter_flag(self):
        node,backend=self.fixture(False,startup={'hold_s':2.,'ramp_s':3.})
        action=np.r_[np.ones(7),.5];node._publish_action(action)
        np.testing.assert_array_equal(backend.send.call_args.args[0],action)


if __name__=='__main__':unittest.main()
