"""Shared wrist camera preprocessing for the policy and the operator display."""
import cv2
import numpy as np

IMAGE_TOPIC = "/droid_ros/camera/wrist_left/image_raw/compressed"
WIDTH, HEIGHT = 128, 128


def decode_wrist(jpeg):
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The wrist image is not a readable JPEG")
    return image


def rgb_image(jpeg):
    return policy_pixels(decode_wrist(jpeg))


def policy_pixels(image):
    """Center-crop the largest square, then downsample and convert BGR to RGB."""
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    square = image[top:top + side, left:left + side]
    resized = cv2.resize(square, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
