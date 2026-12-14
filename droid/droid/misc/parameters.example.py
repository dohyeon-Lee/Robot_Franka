# Copy to parameters.py and fill local robot settings/password. This example contains no password.
import os
from cv2 import aruco
nuc_ip = '192.168.0.127'
robot_ip = '192.168.0.113'
laptop_ip = '192.168.0.101'
sudo_password = ''
robot_type = 'fr3'
robot_serial_number = '309969-2538505'
varied_camera_2_id = '99999999'
hand_camera_id = '11049903'
varied_camera_1_id = '36776608'
CHARUCOBOARD_ROWCOUNT = 9
CHARUCOBOARD_COLCOUNT = 14
CHARUCOBOARD_CHECKER_SIZE = 0.02
CHARUCOBOARD_MARKER_SIZE = 0.016
if hasattr(aruco, 'Dictionary_get'):
    ARUCO_DICT = aruco.Dictionary_get(aruco.DICT_5X5_100)
else:
    ARUCO_DICT = aruco.getPredefinedDictionary(aruco.DICT_5X5_100)
ubuntu_pro_token = 'C12VSd4V67upAVz3i3UExatd2GgtXN'
droid_version = '1.3'
