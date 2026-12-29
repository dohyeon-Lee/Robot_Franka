"""Offline checks against installed DROID source; no robot imports/connection."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from data import droid_delta,load_episode
from main import playback,startup_transition,recorded_path_deviation,settings,ROOT


class ReplayTests(unittest.TestCase):
    def test_initial_filter_requires_cli_flag_for_every_mode(self):
        for mode in ['original','droid','droid_reconstruct']:
            for enabled in [False,True]:
                cfg=settings(SimpleNamespace(config=ROOT/'config.yaml',mode=mode,episode=0,initial_filter=enabled))
                self.assertEqual(cfg['replay']['startup_transition']['enabled'],enabled)
                self.assertEqual(cfg['replay']['startup_transition']['duration_s'],2.)

    def test_normalization_matches_installed_official_droid_methods(self):
        path=ROOT.parents[1]/'droid/droid/robot_ik/robot_ik_solver.py'
        cls=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef))
        methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in
                 ('joint_velocity_to_delta','joint_delta_to_velocity')]
        scope={'np':np};exec(compile(ast.Module(body=methods,type_ignores=[]),str(path),'exec'),scope)
        solver=SimpleNamespace(relative_max_joint_delta=np.full(7,.2),max_joint_delta=.2)
        solver.joint_delta_to_velocity=lambda a:scope['joint_delta_to_velocity'](solver,a)
        for command in ([0.]*7,[.5,-.3,0,1,0,0,0],[2,-1,.5,0,0,0,0]):
            np.testing.assert_allclose(droid_delta(command),scope['joint_velocity_to_delta'](solver,command))
        self.assertAlmostEqual(droid_delta([2,-1,0,0,0,0,0])[1],-.1)

    def fixture(self,mode='original'):
        cfg={'replay':{'mode':mode,'speed':1.,'allow_open_loop_droid':True},'robot':{'max_lateness_s':.5,'max_original_target_error_rad':.2}}
        episode={'original':np.array([[.1]*7+[.5],[.12]*7+[1.]]),
                 'action':np.array([[.5]*7+[.5],[.6]*7+[1.]]),
                 'measured':np.zeros((2,8)),
                 'times':np.array([0.,1/15]),'fps':15.,'length':2,'duration_s':2/15}
        now=[0.];sent=[]
        backend=SimpleNamespace(state=lambda:{'joint_positions':[0.]*7},
            send=lambda command,mode:sent.append((command.copy(),mode,now[0])))
        return cfg,episode,now,sent,backend

    def test_each_mode_sends_its_exact_field_at_fifteen_hz(self):
        for mode,key in [('original','original'),('droid','action')]:
            cfg,episode,now,sent,backend=self.fixture(mode)
            playback(episode,cfg,backend,clock=lambda:now[0],
                     sleep=lambda t:now.__setitem__(0,now[0]+t),report=lambda _:None)
            np.testing.assert_array_equal(np.array([x[0] for x in sent]),episode[key])
            self.assertEqual([x[1] for x in sent],[mode,mode])
            self.assertAlmostEqual(sent[1][2]-sent[0][2],1/15)

    def test_original_pose_error_stops_before_command(self):
        cfg,episode,now,sent,backend=self.fixture();episode['original'][0,0]=.3
        with self.assertRaisesRegex(RuntimeError,'목표오차 제한'):
            playback(episode,cfg,backend,clock=lambda:now[0],sleep=lambda _:None)
        self.assertEqual(sent,[])

    def test_reconstruction_anchors_target_when_live_pose_differs(self):
        cfg,episode,now,sent,backend=self.fixture('droid_reconstruct')
        live=[np.zeros(7)]
        backend.state=lambda:{'joint_positions':live[0]}
        reached=[]
        def send(command,mode):
            # Emulate official DROID's current-position-relative interpretation.
            target=live[0]+droid_delta(command[:7]);reached.append(target.copy())
            live[0]=target.copy();sent.append(command.copy())
        backend.send=send
        playback(episode,cfg,backend,clock=lambda:now[0],sleep=lambda t:now.__setitem__(0,now[0]+t),report=lambda _:None)
        np.testing.assert_allclose(reached,episode['original'][:,:7])
        np.testing.assert_allclose(sent[1][:7],.1)

    def test_unclipped_stored_action_restores_target_before_live_normalization(self):
        cfg,episode,now,sent,backend=self.fixture('droid_reconstruct')
        episode['measured'][0,:7]=-.3;episode['action'][0,:7]=2.
        playback(episode,cfg,backend,clock=lambda:now[0],sleep=lambda t:now.__setitem__(0,now[0]+t),report=lambda _:None)
        np.testing.assert_allclose(sent[0][0][:7],.5)

    def test_open_loop_default_rejects_before_sending(self):
        cfg,episode,now,sent,backend=self.fixture('droid');cfg['replay']['allow_open_loop_droid']=False
        with self.assertRaisesRegex(RuntimeError,'기본 비활성화'):
            playback(episode,cfg,backend)
        self.assertEqual(sent,[])

    def test_droid_ramp_scales_only_arm_then_restores_exact_stored_command(self):
        cfg,episode,now,sent,backend=self.fixture('droid')
        cfg['replay']['startup_transition']=dict(enabled=True,duration_s=1/15,max_joint_speed_rad_s=.15)
        original=episode['action'].copy()
        playback(episode,cfg,backend,clock=lambda:now[0],
                 sleep=lambda t:now.__setitem__(0,now[0]+t),report=lambda _:None)
        np.testing.assert_allclose(sent[0][0][:7],0.)
        self.assertEqual(sent[0][0][7],original[0,7])
        np.testing.assert_array_equal(sent[1][0],original[1])
        np.testing.assert_array_equal(episode['action'],original)

    def test_droid_trajectory_departure_stops_before_new_command(self):
        cfg,episode,now,sent,backend=self.fixture('droid')
        backend.state=lambda:{'joint_positions':[.3]+[0.]*6}
        with self.assertRaisesRegex(RuntimeError,'DROID 재생 경로 이탈'):
            playback(episode,cfg,backend,clock=lambda:now[0],sleep=lambda _:None)
        self.assertEqual(sent,[])

    def test_droid_ramp_lag_does_not_require_same_timestamp_pose(self):
        cfg,episode,now,sent,backend=self.fixture('droid')
        cfg['replay']['startup_transition']=dict(enabled=True,duration_s=2.)
        episode['measured'][1,5]=.3
        playback(episode,cfg,backend,clock=lambda:now[0],
                 sleep=lambda t:now.__setitem__(0,now[0]+t),report=lambda _:None)
        self.assertEqual(len(sent),2)

    def test_reference_window_never_accepts_future_pose_or_unbounded_lag(self):
        times=np.array([0.,1.,3.]);poses=np.zeros((3,8));poses[1:,0]=[.3,.6]
        deviation,index=recorded_path_deviation(poses,times,0,[.3]+[0.]*6,2.)
        self.assertEqual(index,0);self.assertAlmostEqual(deviation[0],.3)
        deviation,index=recorded_path_deviation(poses,times,1,[0.]*7,2.)
        self.assertEqual(index,0);self.assertAlmostEqual(deviation[0],0.)
        deviation,index=recorded_path_deviation(poses,times,2,[0.]*7,2.)
        self.assertEqual(index,1);self.assertAlmostEqual(deviation[0],-.3)

    def test_ramp_still_rejects_spatial_departure_from_all_recent_poses(self):
        cfg,episode,now,sent,backend=self.fixture('droid')
        cfg['replay']['startup_transition']=dict(enabled=True,duration_s=2.)
        backend.state=lambda:{'joint_positions':[0.,0.,.3,0.,0.,0.,0.]}
        with self.assertRaisesRegex(RuntimeError,'DROID 재생 경로 이탈'):
            playback(episode,cfg,backend,clock=lambda:now[0],sleep=lambda _:None)
        self.assertEqual(sent,[])

    def test_startup_transition_has_no_initial_step_and_settles_before_replay(self):
        for mode in ['original','droid_reconstruct']:
            cfg,episode,now,sent,backend=self.fixture(mode)
            cfg['replay']['startup_transition']=dict(enabled=True,duration_s=2.,max_joint_speed_rad_s=.15)
            current=[np.zeros(7)];waypoints=[];settled=[]
            backend.state=lambda:{'joint_positions':current[0]}
            def send(command,selected):
                target=command[:7] if selected=='original' else current[0]+droid_delta(command[:7])
                current[0]=target.copy();waypoints.append(target.copy())
            backend.send=send;backend.wait_settled=lambda target:settled.append(target.copy())
            startup_transition(episode,cfg,backend,clock=lambda:now[0],
                               sleep=lambda t:now.__setitem__(0,now[0]+t),report=lambda _:None)
            np.testing.assert_allclose(waypoints[0],np.zeros(7))
            np.testing.assert_allclose(waypoints[-1],episode['original'][0,:7])
            np.testing.assert_allclose(settled[0],episode['original'][0,:7])
            self.assertGreaterEqual(now[0],2.)
            self.assertLessEqual(np.abs(np.diff(waypoints,axis=0)).max()*15,.15+1e-6)

    def test_slow_rpc_aborts_instead_of_bursting_later_commands(self):
        cfg,episode,now,sent,backend=self.fixture('droid')
        def slow(command,mode):sent.append(command);now[0]+=1
        backend.send=slow
        with self.assertRaisesRegex(RuntimeError,'명령 처리'):
            playback(episode,cfg,backend,clock=lambda:now[0],sleep=lambda _:None,report=lambda _:None)
        self.assertEqual(len(sent),1)

    def test_actual_dataset_preserves_two_fields_and_source_gaps(self):
        root=ROOT.parent/'data/coffee_making_v2_noops'
        if not root.is_dir():
            self.skipTest('Legacy coffee_making_v2_noops fixture unavailable')
        output=load_episode(root,0,'output');source=load_episode(root,0,'source')
        self.assertEqual(output['length'],918)
        self.assertGreater(output['rescaled_frames'],0)
        self.assertGreater(source['duration_s'],output['duration_s'])
        np.testing.assert_array_equal(output['original'],source['original'])


if __name__=='__main__':unittest.main()
