"""Own both launchers in one transient service. No retries or recovery."""
import os
from pathlib import Path
import select
import subprocess
import sys
import time


def supervise(commands, owner_fd, stop_fd):
    poller = select.poll()
    for fd in (owner_fd, stop_fd):
        poller.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
    children = []
    try:
        for name, command in commands:
            if poller.poll(0):
                return 0
            children.append((name, subprocess.Popen(command, stdin=subprocess.DEVNULL)))
        while not poller.poll(50):
            for name, child in children:
                if child.poll() is not None:
                    print(f'{name} exited ({child.returncode}). Stopping both launchers.', flush=True)
                    return 1
        print('Owner stopped. Closing controller session.', flush=True)
        return 0
    finally:
        # systemd also reaps remaining descendants, including new sessions.
        for _, child in children:
            if child.poll() is None:
                child.terminate()
        deadline = time.monotonic() + 2
        for _, child in children:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def main():
    root = Path(__file__).resolve().parent
    owner = int(sys.argv[1])
    fd = os.pidfd_open(owner)
    try:
        if Path(f'/proc/{owner}/stat').read_text().rsplit(')', 1)[1].split()[19] != sys.argv[2]:
            raise RuntimeError('Server process changed during startup')
        commands = [(name, ['/bin/bash', str(root / (name + '.sh'))])
                    for name in ('launch_robot', 'launch_gripper')]
        return supervise(commands, fd, sys.stdin.fileno())
    finally:
        os.close(fd)


if __name__ == '__main__':
    sys.exit(main())
