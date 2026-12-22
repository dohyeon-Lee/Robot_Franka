from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collection_home import collection_home_robot_class


class Interface:
    def __init__(self):
        self.q=[0.0]*7;self.qd=[0.0]*7;self.running=True;self.moves=[];self.stamp=0
    def is_running_policy(self):return self.running
    def get_robot_state(self):
        self.stamp+=1
        return SimpleNamespace(joint_positions=self.q,joint_velocities=self.qd,error_code=0,
            timestamp=SimpleNamespace(seconds=1,nanos=self.stamp))
    def update_desired_joint_positions(self,q):self.hold=q.tolist()
    def terminate_current_policy(self,return_log):self.running=False
    def move_to_joint_positions(self,q,**kwargs):
        self.moves.append((q.tolist(),kwargs));self.running=True;self.q=q.tolist()


class Base:
    def __init__(self):self._robot=Interface();self.holds=0;self.updates=0
    def _start_impedance(self):self.holds+=1;self._robot.running=True
    def adaptive_time_to_go(self,q):return 2.0
    def update_joints(self,*a,**kw):self.updates+=1
    def update_teleop_pose(self,*a,**kw):self.updates+=1


class HomeTests(unittest.TestCase):
    def setUp(self):
        self.clock=[0.0]
        self.patcher=patch('collection_home.time.monotonic',side_effect=lambda:self.clock[0])
        self.patcher.start();self.addCleanup(self.patcher.stop)
        self.robot=collection_home_robot_class(Base,torch)()

    def move(self):
        task=self.robot.begin_collection_home([0.1]*7)
        self.robot.advance_collection_home(task['id'])
        self.clock[0]=0.31
        self.robot.advance_collection_home(task['id'])
        return task['id']

    def test_hold_then_nonblocking_existing_trajectory_then_settle(self):
        task=self.move()
        self.assertEqual(self.robot._robot.moves,[([float(torch.tensor(0.1))]*7,dict(time_to_go=2.0,blocking=False))])
        self.assertEqual(self.robot.get_collection_home_status()['phase'],'moving')
        self.robot._robot.running=False
        self.clock[0]=0.4;self.robot.advance_collection_home(task)
        self.clock[0]=0.5;self.robot.advance_collection_home(task)
        self.clock[0]=0.81;result=self.robot.advance_collection_home(task)
        self.assertEqual(result['phase'],'complete')
        self.assertFalse(self.robot._collection_home_active)
        self.assertEqual(self.robot.holds,1)

    def test_read_only_status_and_teleop_exclusion(self):
        task=self.robot.begin_collection_home([0.1]*7)
        for _ in range(10):self.robot.get_collection_home_status()
        self.assertEqual(self.robot._robot.moves,[])
        with self.assertRaises(RuntimeError):self.robot.update_joints([0.2]*7)
        with self.assertRaises(RuntimeError):self.robot.update_teleop_pose([0.2]*7)
        self.assertEqual(self.robot.updates,0)

    def test_cancel_stops_trajectory_without_restarting_a_home(self):
        task=self.move();result=self.robot.cancel_collection_home(task)
        self.assertEqual(result['phase'],'cancelled')
        self.robot.advance_collection_home(task)
        self.assertEqual(len(self.robot._robot.moves),1)
        self.assertFalse(self.robot._collection_home_active)

    def test_failed_motion_never_recovers_or_retries(self):
        task=self.move();self.robot._robot.running=False;self.robot._robot.q=[1.0]*7
        result=self.robot.advance_collection_home(task)
        self.assertEqual(result['phase'],'error')
        self.assertEqual(self.robot.holds,0)
        self.assertEqual(len(self.robot._robot.moves),1)

    def test_soft_gain_static_offset_is_accepted_but_larger_offset_is_rejected(self):
        task=self.move();self.robot._robot.running=False
        self.robot._robot.q=[0.14054]*7
        self.clock[0]=0.4;self.robot.advance_collection_home(task)
        self.clock[0]=0.5;self.robot.advance_collection_home(task)
        self.clock[0]=0.81;result=self.robot.advance_collection_home(task)
        self.assertEqual(result['phase'],'complete')
        self.assertAlmostEqual(result['joint_error_rad'],0.04054)
        self.robot=collection_home_robot_class(Base,torch)()
        self.clock[0]=0.;task=self.move();self.robot._robot.running=False
        self.robot._robot.q=[0.17]*7
        self.clock[0]=0.4;result=self.robot.advance_collection_home(task)
        self.assertEqual(result['phase'],'error')
        self.assertEqual(self.robot.holds,0)

    def test_no_home_until_stopped_and_no_start_if_controller_missing(self):
        self.robot._robot.qd=[0.1]*7
        task=self.robot.begin_collection_home([0.1]*7)
        for value in [0,0.31,0.6]:
            self.clock[0]=value;self.robot.advance_collection_home(task['id'])
        self.assertEqual(self.robot._robot.moves,[])
        self.robot.cancel_collection_home(task['id'])
        self.robot._robot.running=False
        with self.assertRaisesRegex(RuntimeError,'not running'):self.robot.begin_collection_home([0.1]*7)


if __name__=='__main__':unittest.main()
