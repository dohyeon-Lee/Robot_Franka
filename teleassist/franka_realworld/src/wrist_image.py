"""Shared wrist camera preprocessing for the policy and the operator display."""
import cv2
import numpy as np

IMAGE_TOPIC = "/droid_ros/camera/wrist_left/image_raw/compressed"
WIDTH, HEIGHT = 128, 128    # As in Live Imitation. The full frame, so 16:9 is squeezed into a square


def decode_wrist(jpeg):
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The wrist image is not a readable JPEG")
    return image


def rgb_image(jpeg):
    return policy_pixels(decode_wrist(jpeg))


def policy_pixels(image):
    """The full wrist frame in the size of the policy input, OpenCV BGR to RGB."""
    resized = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
