"""Single-use owner of this NUC server's controller session."""
import os
from pathlib import Path
import subprocess
import time


class ControllerOwner:
    def __init__(self):
        self.process = None
        self.closed = False
        self.started = False
        self.log = None
        self._stop_fd = None

    def start(self):
        if self.closed or self.started:
            raise RuntimeError('Session already used. No automatic restart.')
        self.started = True
        root = Path(__file__).resolve().parent
        logs = root / 'logs'
        logs.mkdir(mode=0o700, exist_ok=True)
        self.log = logs / f'controllers-{time.time_ns()}.log'
        owner_start = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]
        # Retain the terminal session for sudo's tty-scoped credential cache.
        # A separate foreground-independent process group lets the owner
        # close the pipe on Ctrl+C and wait for the service to drain.
        cmd = [
            '/usr/bin/python3', '-I', '-c',
            'import os,sys; os.setpgrp(); os.execv(sys.argv[1], sys.argv[1:])',
            '/usr/bin/sudo', '-n', '/usr/bin/systemd-run',
            '--unit=dohyeon-controllers.service', '--wait', '--pipe', '--collect',
            '--service-type=exec', '--property=KillMode=control-group',
            '--property=Restart=no', '--property=TimeoutStopSec=4s',
            '--property=LimitRTPRIO=99', '--property=LimitMEMLOCK=infinity',
            '--working-directory=' + str(Path.cwd()),
            '/usr/bin/python3', '-I', str(root / 'controller_session.py'),
            str(os.getpid()), owner_start,
        ]
        print(f'[NUC] Controller log: {self.log}', flush=True)
        with self.log.open('xb') as stream:
            os.fchmod(stream.fileno(), 0o600)
            read_fd, self._stop_fd = os.pipe()
            try:
                self.process = subprocess.Popen(cmd, stdin=read_fd, stdout=stream,
                                                stderr=subprocess.STDOUT)
            finally:
                os.close(read_fd)
        for _ in range(50):
            self.require_running()
            time.sleep(.1)
        self.require_running()

    def failure_detail(self):
        if not self.log:
            return ''
        try:
            with self.log.open('rb') as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 32768))
                lines = stream.read().decode('utf8', errors='replace').splitlines()
        except OSError:
            return ''
        # Forward only controller diagnostics, never the complete log.
        details = []
        for line in lines:
            if 'Franka control stopped.' in line:
                details = [line[line.index('Franka control stopped.'):][:350]]
            elif line.startswith('control_command_success_rate:'):
                details.append(line[:65])
        return ' '.join(details[:2])

    def require_running(self):
        if self.closed or self.process is None or self.process.poll() is not None:
            reason = self.failure_detail() or 'Controller session unavailable.'
            raise RuntimeError(f'{reason} Check {self.log}')

    def request_stop(self):
        # Close the lifetime pipe before ZeroRPC waits for pending tasks.
        self.closed = True
        fd, self._stop_fd = self._stop_fd, None
        if fd is not None:
            os.close(fd)

    def stop(self):
        self.request_stop()
        if self.process is None:
            return
        try:
            code = self.process.wait(timeout=9)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError('Stop unconfirmed. Check dohyeon-controllers.service and ports.') from exc
        print(f'[NUC] Controller launcher exited ({code}). Log: {self.log}', flush=True)
        self.process = None
