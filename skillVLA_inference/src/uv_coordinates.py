"""Convert saved Predictor UV conventions for display on the native camera view."""
import numpy as np


def apply_predictor_uv_override(config, override='auto'):
    """Override only runtime inverse geometry; never rewrite saved checkpoints."""
    if override not in ('auto', 'native_corner', 'letterbox_edge'):
        raise ValueError('Predictor UV override must be auto, native_corner or letterbox_edge.')
    if override != 'auto':
        config.skill_predictor_uv_coordinate_frame = override
    return config.skill_predictor_uv_coordinate_frame


def native_display_uv(uv, image_size, *, coordinate_frame='native_corner', model_size=224):
    if uv is None:
        return None
    point = np.asarray(uv, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError('Predictor UV must contain two finite coordinates.')
    if coordinate_frame == 'native_corner':
        return point.tolist()
    if coordinate_frame != 'letterbox_edge':
        raise ValueError('Unknown Predictor UV coordinate frame: ' + coordinate_frame)
    width, height = image_size
    if min(width, height, model_size) < 2:
        raise ValueError('Predictor image dimensions must be at least 2.')
    # Match resize_with_pad_torch integer dimensions and half-pixel geometry.
    ratio = max(width / model_size, height / model_size)
    resized = np.array([int(width / ratio), int(height / ratio)])
    padding = (model_size - resized) // 2
    pixels = ((point + 1) * model_size / 2 - padding) / (resized / [width, height]) - .5
    return (2 * pixels / np.array([width - 1, height - 1]) - 1).tolist()
