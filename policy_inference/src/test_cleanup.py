"""An RPC cleanup failure must not leave model/camera processes running."""
from types import SimpleNamespace
from unittest.mock import Mock,patch,call
import signal
import unittest

from main import cleanup_runtime


class CleanupTests(unittest.TestCase):
    def test_children_still_stop_after_rpc_failures(self):
        backend=SimpleNamespace(hold=Mock(side_effect=RuntimeError),close=Mock(side_effect=RuntimeError))
        previous=signal.getsignal(signal.SIGINT)
        with patch('main.stop') as stop:
            cleanup_runtime(backend,['server','observer'])
        self.assertEqual(stop.call_args_list,[call('observer'),call('server')])
        self.assertEqual(signal.getsignal(signal.SIGINT),previous)


if __name__=='__main__':unittest.main()
