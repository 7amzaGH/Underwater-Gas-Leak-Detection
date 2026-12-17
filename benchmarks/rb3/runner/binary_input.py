import cv2

SIZE = 640

def letterbox(image):
    """Follow the detector's square, no-upscale letterbox geometry at 640 pixels."""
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


