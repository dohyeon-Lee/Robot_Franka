"""Official Polymetis Franka defaults, isolated to Dohyeon's NUC server.

Source: facebookresearch/fairo, polymetis/polymetis/conf/robot_client/franka_hardware.yaml.
Importing this module starts no processes and sends no robot commands.
"""
import json
import os

from controller_owner import ControllerOwner


DEFAULT_GAINS = {
    'default_Kq': [40, 30, 50, 25, 35, 25, 10],
    'default_Kqd': [4, 6, 5, 5, 3, 2, 1],
    'default_Kx': [750, 750, 750, 15, 15, 15],
    'default_Kxd': [37, 37, 37, 2, 2, 2],
}


def launch_arguments():
    return ['launch_robot.py', 'robot_client=franka_hardware'] + [
        'robot_client.metadata_cfg.'+name+'='+json.dumps(values,separators=(',', ':'))
        for name,values in DEFAULT_GAINS.items()]


def default_gain_robot_class(base_class):
    class DefaultGainRobot(base_class):
        def __init__(self, *args, **kwargs):
            self._owner = ControllerOwner()
            super().__init__(*args, **kwargs)

        def launch_controller(self):
            if self._owner.started:
                raise RuntimeError('Controller launch already requested. No restart.')
            try:
                self._owner.start()
                self._server_launched = True
            except BaseException:
                self.kill_controller()
                raise

        def kill_controller(self):
            self._server_launched = False
            self._owner.stop()

        def launch_robot(self):
            try:
                self._owner.require_running()
                return self._attach()
            except BaseException:
                self.kill_controller()
                raise

        def _attach(self):
            result=super().launch_robot()
            for name,expected in DEFAULT_GAINS.items():
                actual=list(getattr(self._robot.metadata,name))
                if actual != expected:
                    raise RuntimeError('Robot backend still has old gains: '+name+
                        '. Restart the private NUC server and initialize through the Dohyeon collection workflow.')
            return result

    return DefaultGainRobot


if __name__ == '__main__':
    arguments=launch_arguments()
    os.execvp(arguments[0],arguments)
