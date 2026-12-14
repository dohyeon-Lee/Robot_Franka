"""Official Polymetis Franka defaults, isolated to Dohyeon's NUC server.

Source: facebookresearch/fairo, polymetis/polymetis/conf/robot_client/franka_hardware.yaml.
Importing this module starts no processes and sends no robot commands.
"""
import inspect
import json
import os
from pathlib import Path
import shlex
import subprocess
import time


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
        def launch_controller(self):
            # Preserve the existing DROID launch sequence, using a private arm
            # script so metadata AND the fallback hold controller get the gains.
            from droid.misc.parameters import sudo_password
            try:
                self.kill_controller()
            except Exception:
                pass
            def start(script):
                # Never leave a controller's stdout in an unread PIPE. A
                # full pipe blocks logging and therefore the hardware loop.
                process=subprocess.Popen('sudo -S -p '+shlex.quote('')+' bash '+shlex.quote(str(script)),
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    stdin=subprocess.PIPE, shell=True, executable='/bin/bash', encoding='utf8')
                process.stdin.write(str(sudo_password)+'\n')
                process.stdin.flush()
                return process
            self._robot_process=start(Path(__file__).with_name('launch_robot.sh'))
            self._gripper_process=start(Path(inspect.getfile(base_class)).with_name('launch_gripper.sh'))
            self._server_launched=True
            time.sleep(5)

        def launch_robot(self):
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
