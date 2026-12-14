"""Keep the reused ZeroRPC backend on one owning thread."""
from concurrent.futures import ThreadPoolExecutor


class OwnedBackend:
    def __init__(self,factory,cfg):
        self._worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='droid_rpc')
        try:self._backend=self._worker.submit(factory,cfg).result()
        except BaseException:
            self._worker.shutdown(wait=True,cancel_futures=True)
            raise

    def _call(self,name,*args):
        return self._worker.submit(getattr(self._backend,name),*args).result()

    def validate_contract(self):return self._call('validate_contract')
    def state(self):return self._call('state')
    def move_to(self,target):return self._call('move_to',target)
    def move_home(self,target):
        def home():
            self._backend.move_to(target)
            self._backend.state()
            print('HOME 도착. 그리퍼를 완전히 엽니다.',flush=True)
            return self._backend.client.update_gripper(0.,False,True,timeout=15)
        return self._worker.submit(home).result()
    def send(self,action,mode):return self._call('send',action,mode)
    def hold(self):return self._call('hold')

    def close(self):
        try:return self._call('close')
        finally:self._worker.shutdown(wait=True,cancel_futures=True)
