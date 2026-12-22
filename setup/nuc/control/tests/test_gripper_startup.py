import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import gripper_startup as g

def reply(flags, fault=0):
    return SimpleNamespace(registers=[flags << 8, fault << 8, 768], isError=lambda: False)

class Startup(unittest.TestCase):
    def setUp(self):
        self.bus = Mock()
        self.bus.write_registers.return_value = SimpleNamespace(
            address=1000, count=3, isError=lambda: False)

    def test_already_ready(self):
        self.bus.read_holding_registers.side_effect = [reply(49, 9), reply(49)]
        g.ensure_ready(self.bus, lambda: self.fail('unexpected prompt'))
        self.bus.write_registers.assert_not_called()

    def test_no_motion(self):
        for states, confirm in [([reply(1)],None), ([reply(1)],lambda: False),
                                ([reply(1,9),reply(1,9)],lambda: True),
                                ([reply(1,11)],lambda: True), ([reply(17)],lambda: True),
                                ([reply(1),reply(49)],lambda: True)]:
            self.bus.read_holding_registers.side_effect = states
            with self.assertRaises(RuntimeError):
                g.ensure_ready(self.bus, confirm)
            self.bus.write_registers.assert_not_called()

    def test_once(self):
        self.bus.read_holding_registers.side_effect = [reply(x) for x in (1,1,0,17,49)]
        g.ensure_ready(self.bus, lambda: True)
        self.assertEqual([c.args[1] for c in self.bus.write_registers.call_args_list],
                         [[0,0,0],[256,0,0]])

    def test_reset_fault(self):
        self.bus.read_holding_registers.side_effect = [reply(1),reply(1),reply(0,11)]
        with self.assertRaises(RuntimeError):
            g.ensure_ready(self.bus, lambda: True)
        self.bus.write_registers.assert_called_once()

    def test_completed_goto(self):
        self.bus.read_holding_registers.side_effect = [reply(0xf9) for _ in range(3)]
        g.ensure_ready(self.bus, lambda: self.fail('unexpected activation'))
        self.bus.write_registers.assert_not_called()

    def test_block_unsettled_goto(self):
        changed = reply(0xf9)
        changed.registers[2] = 16 << 8
        for seq in [[reply(x)] for x in (0x39, 0x79, 0xb9, 0xc8)] + [
                [reply(0xf9, 11)], [reply(0xf9), changed],
                [reply(0xf9), reply(0xf9), reply(0x39)]]:
            self.bus.read_holding_registers.side_effect = seq
            with self.assertRaises(RuntimeError):
                g.ensure_ready(self.bus, lambda: self.fail('unexpected activation'))
            self.bus.write_registers.assert_not_called()

    def test_no_tty(self):
        with patch.object(g.sys.stdin, 'isatty', return_value=False):
            self.assertFalse(g.confirm_activation())

if __name__ == '__main__':
    unittest.main()
