"""No hardware, ROS, network or model process is used in these tests."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import bridge
import main


class ReconnectTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.log = Path(temp.name) / 'errors.log'
        self.server = Mock()
        self.server.poll.return_value = None

    def retry(self, attempt, answers):
        with patch('main.sys.stdin.isatty', return_value=True), \
                patch('builtins.input', side_effect=answers), \
                patch('main.urllib.request.urlopen') as probe:
            probe.return_value.__enter__.return_value.status = 200
            main.retry_sessions(attempt, self.server, 'http://localhost/healthz', self.log, True)
            return probe.call_count

    def test_only_explicit_home_retries(self):
        attempt = Mock(side_effect=[RuntimeError('StatusCode.UNAVAILABLE'), RuntimeError('reflex')])
        self.assertEqual(self.retry(attempt, ['', 'r', 'HOME', '', 'q']), 1)
        self.assertEqual(attempt.call_count, 2)
        self.assertIn('reflex', self.log.read_text())
        self.server.terminate.assert_not_called()

    def test_recovery_is_explicit_and_one_shot(self):
        blocked = main.subprocess.CalledProcessError(
            3, [str(main.PRIVATE_ROOT / 'check_posture.sh'), '--home'])
        attempt = Mock(side_effect=[blocked, RuntimeError('Unavailable'), None])
        self.retry(attempt, ['RECOVER', 'RECOVER', 'HOME'])
        self.assertEqual([call.kwargs for call in attempt.call_args_list],
                         [{}, {'recover_j4': True}, {}])

    def test_no_recovery_for_other_errors(self):
        attempt = Mock(side_effect=RuntimeError('other error'))
        self.retry(attempt, ['RECOVER', 'q'])
        attempt.assert_called_once_with()

    def test_eof_does_not_retry(self):
        attempt = Mock(side_effect=RuntimeError('Disconnected'))
        self.assertEqual(self.retry(attempt, [EOFError]), 0)
        attempt.assert_called_once()

    def test_interrupted_or_incomplete_cleanup_never_retries(self):
        for error in (KeyboardInterrupt, main.SessionCleanupError):
            attempt = Mock(side_effect=error)
            with self.assertRaises(error):
                self.retry(attempt, ['HOME'])
            attempt.assert_called_once()

    def test_failed_model_no_home(self):
        self.server.poll.return_value = 1
        attempt = Mock(side_effect=RuntimeError('Unavailable'))
        with self.assertRaises(RuntimeError):
            self.retry(attempt, ['HOME'])
        attempt.assert_called_once()

    def test_failed_home_recreates_backend_and_validates_before_motion(self):
        cfg = {'robot':{'home_on_start':True, 'home_joints_rad':[0]*7}}
        old, new = Mock(), Mock()
        old.move_home.side_effect = RuntimeError('StatusCode.UNAVAILABLE')
        old.hold.side_effect = RuntimeError('unconfirmed')
        new.validate_contract.side_effect = RuntimeError('preflight failed')
        runner = Mock()
        with patch('backend.OwnedBackend',side_effect=[old,new]), patch('main.subprocess.Popen') as spawn:
            self.retry(lambda: main.robot_attempt(Mock(),cfg,True,runner,None), ['HOME','q'])
            spawn.assert_not_called()
        old.close.assert_called_once()
        new.close.assert_called_once()
        new.move_home.assert_not_called()
        runner.assert_not_called()

    def test_late_failure_restarts_observer_only(self):
        cfg = {'robot':{'home_on_start':True, 'home_joints_rad':[0]*7}}
        old, new = Mock(), Mock()
        observers = [Mock(),Mock()]
        runner = Mock(side_effect=[RuntimeError('controller stopped'),None])
        with patch('backend.OwnedBackend', side_effect=[old,new]), \
                patch('main.subprocess.Popen',side_effect=observers), \
                patch('main.stop') as stop, patch('main.write_parameters',return_value=('a','b')):
            self.retry(lambda: main.robot_attempt(Mock(),cfg,True,runner,None), ['HOME'])
            self.assertEqual([c.args[0] for c in stop.call_args_list],observers)
        for backend in (old,new):
            backend.validate_contract.assert_called_once()
            backend.close.assert_called_once()
            backend.send.assert_not_called()

    def test_interaction_error_survives_ros_cleanup(self):
        ros = MagicMock()
        node = Mock()
        node._inference_thread = None
        with patch.dict(sys.modules, {'rclpy':ros}), patch('bridge.existing_module'), \
                patch('bridge.repeat_eval',side_effect=RuntimeError('controller lost')):
            with self.assertRaisesRegex(RuntimeError,'controller lost'):
                bridge.run({},None,'params',True,factory=lambda *args:lambda:node)
        node.destroy_node.assert_called_once()
        ros.shutdown.assert_called_once()

    def test_launcher_keeps_one_model_across_two_sessions(self):
        root = self.log.parent
        (root/'.cache').mkdir()
        cfg = {'_project_root':str(root), 'policy':{'server_port':8016},
               'robot':{'home_on_start':True}}
        with patch('main.PRIVATE_ROOT',root), patch('main.replay_backend') as module, \
                patch('main.ensure_port_available'), patch('main.model_args',return_value=['fake']), \
                patch('main.subprocess.Popen',return_value=self.server) as launch, \
                patch('main.stop') as stop, patch('main.sys.stdin.isatty',return_value=True), \
                patch('builtins.input',side_effect=['HOME']), patch('main.urllib.request.urlopen') as url, \
                patch('main.robot_attempt',side_effect=[RuntimeError('StatusCode.UNAVAILABLE'),None]) as run:
            url.return_value.__enter__.return_value.status = 200
            main.rollout(cfg,root/'config.yaml',True,checker=Mock(),bridge_runner=Mock(),allow_retry=True)
        launch.assert_called_once()
        stop.assert_called_once_with(self.server)
        self.assertEqual(module.return_value.ensure_no_ros_controller.call_count,2)
        self.assertEqual(run.call_count,2)
