"""Robotiq 2F readiness check. Only an interactive server start can activate."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import termios
import time
from typing import NamedTuple

DEVICE = Path('/dev/serial/by-id/usb-FTDI_USB_TO_RS-485_DA1ZD4BO-if00-port0')
UNIT = 9


class Status(NamedTuple):
    active: int
    state: int
    fault: int
    goto: int
    position: int
    gobj: int
    requested: int

    def ready(self):
        return self.active == 1 and self.state == 3 and self.fault == 0


def read(bus):
    reply = bus.read_holding_registers(0x07D0, 3, unit=UNIT)
    if reply.isError():
        raise RuntimeError(f'Modbus read failed: {reply}')
    flags, fault, position = reply.registers
    return Status((flags >> 8) & 1, (flags >> 12) & 3, (fault >> 8) & 15,
                  (flags >> 11) & 1, position >> 8, (flags >> 14) & 3, fault & 255)


def inspect(bus):
    status = read(bus)
    # The first reply after a communication gap can report a watchdog timeout.
    if status.fault == 9:
        time.sleep(0.1)
        status = read(bus)
    # gGTO can stay set after completion. Only gOBJ=3 means target reached.
    # Never reset or reactivate a gripper with a pending position command.
    if status.goto:
        if not status.ready() or status.gobj != 3:
            raise RuntimeError(f'Go-to not confirmed complete (0=moving, 1/2=contact, 3=target): {status}')
        for _ in range(2):
            time.sleep(0.1)
            current = read(bus)
            if current != status:
                raise RuntimeError(f'Gripper status changed: {status} -> {current}')
        return status
    if status.fault or status.state not in (0, 3):
        raise RuntimeError(f'Not safe to initialize: {status}')
    if status.state == 3 and not status.ready():
        raise RuntimeError(f'Inconsistent activation flags: {status}')
    return status


def set_activation(bus, active):
    # Robotiq 2F action register. Only rACT changes; rGTO and rATR stay zero.
    reply = bus.write_registers(0x03E8, [0x0100 if active else 0, 0, 0], unit=UNIT)
    if reply.isError() or reply.address != 0x03E8 or reply.count != 3:
        raise RuntimeError('Activation write unconfirmed. Inspect hardware before retrying.')


def wait_for(bus, active):
    deadline = time.monotonic() + (10 if active else 2)
    while time.monotonic() < deadline:
        time.sleep(0.1)
        status = read(bus)
        if status.fault or status.goto:
            raise RuntimeError(f'Unexpected status: {status}')
        if active and status.ready():
            return status
        if not active and status.active == 0 and status.state == 0:
            return status
    raise RuntimeError(f'Gripper timeout: {status}')


def ensure_ready(bus, confirm=None):
    status = inspect(bus)
    print(status)
    if status.ready():
        return
    if confirm is None or not confirm():
        raise RuntimeError('Gripper not ready. No activation requested.')
    current = inspect(bus)
    if current != status:
        raise RuntimeError('Gripper state changed during confirmation. Check again.')
    set_activation(bus, False)
    wait_for(bus, False)
    set_activation(bus, True)
    print(wait_for(bus, True))


def check_ports(ports):
    rows = subprocess.check_output(['ss', '-H', '-lnt'], text=True)
    for row in rows.splitlines():
        if row.split()[3].rsplit(':', 1)[-1] in ports:
            raise RuntimeError('Server already running. Do not start a second instance.')


def confirm_activation():
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return False
    print('초기화 시 그리퍼가 닫히고 열립니다. 물체와 손을 치우고 전체 이동 경로와 전원 차단 수단을 확인하세요.')
    answer = input('현장에서 1회 초기화를 승인하려면 ACTIVATE 입력 (Enter 취소): ')
    check_ports({'4242', '50051', '50052'})
    return answer == 'ACTIVATE'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--before-server', action='store_true')
    args = parser.parse_args()
    check_ports({'4242', '50051', '50052'} if args.before_server else {'50052'})
    from pymodbus.client.sync import ModbusSerialClient
    port = DEVICE.resolve(strict=True)
    if port != Path('/dev/ttyUSB0') or subprocess.run(['fuser', str(port)]).returncode != 1:
        raise RuntimeError('Check Robotiq USB mapping and port ownership.')
    bus = ModbusSerialClient(method='rtu', port=str(port), baudrate=115200,
                             timeout=0.5, retries=0)
    try:
        if not bus.connect():
            raise RuntimeError('Cannot open Robotiq serial adapter.')
        fcntl.ioctl(bus.socket.fileno(), termios.TIOCEXCL)
        ensure_ready(bus, confirm_activation if args.before_server else None)
        print('Robotiq ready.')
    finally:
        bus.close()


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, EOFError) as exc:
        sys.exit(f'Robotiq: {exc}')
