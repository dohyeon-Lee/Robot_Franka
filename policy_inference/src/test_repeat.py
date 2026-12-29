"""Exercise repeated evaluation prompts without cameras or a robot."""
from types import SimpleNamespace
from unittest.mock import Mock,patch,call
import threading
import unittest

from bridge import repeat_eval


class RepeatTests(unittest.TestCase):
    def fixture(self):
        node=SimpleNamespace(_policy=object(),_instruction='coffee',_inference_thread=None,
            _load_policy=Mock(),_start_inference=Mock(),_stop_inference=Mock(),
            save_last_episode_video=Mock(return_value=None),request_home=Mock(),
            backend=SimpleNamespace(state=Mock()))
        return node,SimpleNamespace(_monitor_rollout=Mock()),threading.Event()

    def test_enter_failure_and_yes_success_prepare_next_without_extra_questions(self):
        node,module,finished=self.fixture()
        # Initial language, start, failure, next start, success, then exit at start.
        with patch('bridge.prompt_line',side_effect=['','','','','yes',EOFError]) as prompt:
            with self.assertRaises(EOFError):repeat_eval(module,node,finished)
        self.assertEqual(node._load_policy.call_count,1)
        self.assertEqual(node._start_inference.call_count,2)
        self.assertEqual(node.request_home.call_count,2)
        self.assertEqual(node.save_last_episode_video.call_args_list,
                         [call(False,'coffee'),call(True,'coffee')])
        prompts=[c.args[0] for c in prompt.call_args_list]
        self.assertEqual(sum('Language' in p for p in prompts),1)
        self.assertEqual(sum('start evaluation' in p for p in prompts),3)
        self.assertEqual(len(prompts),6)

    def test_failed_rollout_blocks_auto_home(self):
        node,module,finished=self.fixture()
        node._last_episode_error='Camera stopped'
        with patch('bridge.prompt_line',side_effect=['','']):
            with self.assertRaisesRegex(RuntimeError,'Automatic HOME blocked'):
                repeat_eval(module,node,finished)
        node.request_home.assert_not_called()

    def test_stopped_controller_prevents_automatic_home(self):
        node,module,finished=self.fixture()
        node.backend.state.side_effect=RuntimeError('controller stopped')
        with patch('bridge.prompt_line',side_effect=['','','']):
            with self.assertRaisesRegex(RuntimeError,'controller stopped'):repeat_eval(module,node,finished)
        node.request_home.assert_not_called()


if __name__=='__main__':unittest.main()
