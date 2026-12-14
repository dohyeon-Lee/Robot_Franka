"""Check RPC ownership across the launch, interactive and inference threads."""
from concurrent.futures import ThreadPoolExecutor
import threading
import unittest

from backend import OwnedBackend


class ThreadBoundBackend:
    def __init__(self,cfg):self.owner=threading.get_ident()
    def state(self):
        if threading.get_ident()!=self.owner:raise RuntimeError('RPC thread changed')
        return self.owner
    def close(self):self.state()


class BackendTests(unittest.TestCase):
    def test_one_rpc_owner_for_multiple_callers(self):
        backend=OwnedBackend(ThreadBoundBackend,{})
        try:
            owner=backend.state()
            self.assertNotEqual(owner,threading.get_ident())
            with ThreadPoolExecutor(max_workers=2) as callers:
                results=list(callers.map(lambda _:backend.state(),range(4)))
            self.assertEqual(results,[owner]*4)
        finally:backend.close()


if __name__=='__main__':unittest.main()
