"""Binary input handling for the M1 geometry and target convention."""

import cv2
import numpy as np

from geometry import augment_image_and_boxes


NATIVE_WIDTH, NATIVE_HEIGHT = 1280, 720
SIZE = 640


def read_binary(path):
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.dtype != np.uint8 or mask.shape != (NATIVE_HEIGHT, NATIVE_WIDTH):
        raise ValueError(f"Expected a native-resolution 8-bit grayscale PNG: {path}")
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)


def letterbox(image):
    """Follow M1's square, no-upscale letterbox geometry at 640 pixels."""
    height, width = image.shape[:2]
    ratio = min(SIZE / height, SIZE / width, 1.0)
    new_width, new_height = round(width * ratio), round(height * ratio)
    if (width, height) != (new_width, new_height):
        image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_NEAREST)
    dw, dh = (SIZE - new_width) / 2, (SIZE - new_height) / 2
    left, right = round(dw - 0.1), round(dw + 0.1)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    padded = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return padded, (new_width / width, new_height / height), (left, top)


def load_sample(path, label, expected_box, *, augment):
    image = read_binary(path)
    _, x, y, w, h = label.astype(np.float64)
    boxes = np.array([[(x - w / 2) * NATIVE_WIDTH, (y - h / 2) * NATIVE_HEIGHT,
                       (x + w / 2) * NATIVE_WIDTH, (y + h / 2) * NATIVE_HEIGHT]])
    assert np.allclose(boxes[0], expected_box, rtol=0, atol=1e-4), path
    if augment:
        image, boxes, _ = augment_image_and_boxes(image, boxes)
    padded, (sx, sy), (left, top) = letterbox(image)
    assert padded.shape == (SIZE, SIZE, 3)
    x1, y1, x2, y2 = np.asarray(boxes[0]) * [sx, sy, sx, sy] + [left, top, left, top]
    assert -1e-5 <= x1 < x2 <= SIZE + 1e-5 and -1e-5 <= y1 < y2 <= SIZE + 1e-5
    target = np.array([[0., 0., (x1 + x2) / (2 * SIZE), (y1 + y2) / (2 * SIZE),
                        (x2 - x1) / SIZE, (y2 - y1) / SIZE]], dtype=np.float32)
    return np.ascontiguousarray(padded.transpose(2, 0, 1)), target, (
        (NATIVE_HEIGHT, NATIVE_WIDTH), ((sy, sx), (left, top)))


def resize_batch(images, size):
    from torch.nn.functional import interpolate

    return interpolate(images, size=size, mode="nearest")
