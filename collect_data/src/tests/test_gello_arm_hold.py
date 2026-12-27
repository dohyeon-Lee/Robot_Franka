"""No serial access. Exercise the same callback the installed GELLO node uses."""
import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gello_arm_hold as hold


class HomeHoldTests(unittest.TestCase):
    def start(self, raw, offset=351.86, sign=-1, error=0):
        class Node:
            def _init_active_joints(self):
                assert not self._joint_ids

        modules = {
            'gello_driver.gello_node': SimpleNamespace(GelloNode=Node),
            'gello_driver.dynamixel_driver': SimpleNamespace(CURRENT_BASED_POSITION_CTRL_MODE=5),
        }
        self.node = node = Node()
        node._publish_cb = self.publish = Mock()
        node._joint_offsets = [0, math.radians(offset)]
        node._joint_signs = [1, sign]
        node._joint_ids = [0, 1]
        node.get_logger = Mock()
        driver = node._driver = Mock()
        driver._dxl = {'COMM_SUCCESS': 0}
        from threading import Lock
        driver._lock = Lock()
        self.driver = driver
        self.angle = raw
        def position(*args):
            return round(self.angle*4096/360) & 0xffffffff, 0, error
        driver._packet_handler.read4ByteTxRx.side_effect = position
        config = dict(j1_enabled=False, j2_enabled=True, j2_goal_current_raw=50,
                      home_rad=math.radians(-36), tolerance_rad=0.2)
        with patch.dict(sys.modules, modules), patch.object(hold, 'set_goal_current') as current:
            hold.install(config)
            node._init_active_joints()
            current.assert_called_once_with(driver, 1, 50)
        return driver

    def sample(self, t):
        with patch.object(hold.time, 'monotonic', return_value=t):
            self.node._publish_cb()

    def test_calibrated_home_and_encoder_turns(self):
        for shift in (0, -360, -720):
            driver = self.start(387.86+shift, 351.86+shift)
            self.sample(0)
            self.sample(0.5)
            goal = driver.set_goal_position_single.call_args.args[1]
            self.assertAlmostEqual(math.degrees(goal), 387.86+shift)
            driver.set_torque_mode_ids.assert_called_with([1], True)

    def test_passive_until_aligned_then_engage_once(self):
        for raw in (354.375, 302.26, 415.0):
            driver = self.start(raw)
            for n in range(200):
                self.sample(n/20)
            self.assertEqual(self.publish.call_count, 200)
            driver.set_goal_position_single.assert_not_called()
            driver.set_torque_mode_ids.assert_called_once_with([0,1], False)
            self.angle = 387.9
            self.sample(10)
            self.angle = raw
            self.sample(10.4)
            self.angle = 387.9
            self.sample(11)
            self.sample(11.4)
            driver.set_goal_position_single.assert_not_called()
            self.sample(11.55)
            self.angle = raw
            self.sample(12)
            driver.set_goal_position_single.assert_called_once()
            driver.set_torque_mode_ids.assert_called_with([1], True)

    def test_wrong_turn_never_enables_torque(self):
        driver = self.start(27.86)
        with self.assertRaisesRegex(RuntimeError, 'ambiguous'):
            self.sample(0)
        driver.set_goal_position_single.assert_not_called()
        driver.set_torque_mode_ids.assert_called_once_with([0, 1], False)

    def test_position_read_fault(self):
        self.start(387.86, error=1)
        with self.assertRaisesRegex(RuntimeError, 'read failed'):
            self.sample(0)
