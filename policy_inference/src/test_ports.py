"""Check immediate restart and real port conflicts without any robot access."""
import socket
import unittest

from main import ensure_port_available


class PortTests(unittest.TestCase):
    def listener(self):
        server=socket.socket()
        server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        server.bind(('127.0.0.1',0));server.listen(1)
        self.addCleanup(server.close)
        return server,server.getsockname()[1]

    def test_active_listener_is_rejected(self):
        server,port=self.listener()
        with self.assertRaisesRegex(RuntimeError,'포트가 이미 사용 중'):ensure_port_available(port)

    def test_restart_during_time_wait(self):
        server,port=self.listener()
        with socket.create_connection(('127.0.0.1',port)) as client:
            accepted,_=server.accept()
            with accepted:
                accepted.shutdown(socket.SHUT_WR)
                self.assertEqual(client.recv(1),b'')
        server.close()
        # The old probe rejects this valid restart on Linux.
        with socket.socket() as old_probe:
            with self.assertRaises(OSError):old_probe.bind(('127.0.0.1',port))
        ensure_port_available(port)


if __name__=='__main__':unittest.main()
