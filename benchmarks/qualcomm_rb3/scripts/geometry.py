import cv2
import numpy as np
import random
CFG = {'representation': 'binary', 'augmentation': {'enabled': True, 'rotation_angles': [0, 45, 90, 135, 180, 225, 270, 315], 'scale_range': [1.0, 1.0], 'horizontal_flip_probability': 0.5, 'rgb_interpolation': 'bilinear', 'binary_interpolation': 'nearest', 'padding_value_rgb': 114, 'padding_value_binary': 0, 'canvas_policy': 'expand_to_fit', 'training_only': True}}

def augment_image_and_boxes(image, boxes):

    aug = CFG["augmentation"]

    h, w = image.shape[:2]

    angle = random.choice(aug["rotation_angles"])

    scale = random.uniform(*aug["scale_range"])

    flip = (
        random.random()
        < aug["horizontal_flip_probability"]
    )

    # --------------------------------------------------------
    # 1. Construct rotation and scaling transformation
    # --------------------------------------------------------

    matrix = cv2.getRotationMatrix2D(
        (w / 2, h / 2),
        angle,
        scale
    )

    # Original image boundaries
    image_corners = np.array([
        [0, 0],
        [w, 0],
        [w, h],
        [0, h]
    ], dtype=np.float64)

    transformed_corners = cv2.transform(
        image_corners[None, :, :],
        matrix
    )[0]

    min_xy = np.floor(
        transformed_corners.min(axis=0) + 1e-8
    )

    max_xy = np.ceil(
        transformed_corners.max(axis=0) - 1e-8
    )

    new_w = int(max_xy[0] - min_xy[0])
    new_h = int(max_xy[1] - min_xy[1])

    # Adjust translation to preserve the full image
    matrix[:, 2] -= min_xy

    # --------------------------------------------------------
    # 2. Horizontal flip
    # --------------------------------------------------------

    if flip:

        flip_matrix = np.array([
            [-1, 0, new_w],
            [0, 1, 0],
            [0, 0, 1]
        ], dtype=np.float64)

        affine_matrix = np.vstack([
            matrix,
            [0, 0, 1]
        ])

        matrix = (
            flip_matrix @ affine_matrix
        )[:2]

    # Convert box-edge coordinates to pixel-center coordinates
    # for OpenCV image warping.
    pixel_matrix = matrix.copy()

    pixel_matrix[:, 2] += (
        matrix[:, :2] @ np.array([0.5, 0.5])
        - 0.5
    )

    # --------------------------------------------------------
    # 3. Transform image
    # --------------------------------------------------------

    is_binary = (
        CFG["representation"].lower() == "binary"
    )

    interpolation = (
        cv2.INTER_NEAREST
        if is_binary
        else cv2.INTER_LINEAR
    )

    pad_value = (
        aug["padding_value_binary"]
        if is_binary
        else aug["padding_value_rgb"]
    )

    transformed_image = cv2.warpAffine(
        image,
        pixel_matrix,
        (new_w, new_h),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(pad_value,) * 3
    )

    # --------------------------------------------------------
    # 4. Transform bounding boxes
    # --------------------------------------------------------

    transformed_boxes = []

    for xmin, ymin, xmax, ymax in boxes:

        corners = np.array([
            [xmin, ymin],
            [xmax, ymin],
            [xmax, ymax],
            [xmin, ymax]
        ], dtype=np.float64)

        corners = cv2.transform(
            corners[None, :, :],
            matrix
        )[0]

        x1 = corners[:, 0].min()
        y1 = corners[:, 1].min()
        x2 = corners[:, 0].max()
        y2 = corners[:, 1].max()

        eps = 1e-4

        assert -eps <= x1 < x2 <= new_w + eps
        assert -eps <= y1 < y2 <= new_h + eps

        transformed_boxes.append([
            np.clip(x1, 0, new_w),
            np.clip(y1, 0, new_h),
            np.clip(x2, 0, new_w),
            np.clip(y2, 0, new_h)
        ])

    transformed_boxes = np.asarray(
        transformed_boxes,
        dtype=np.float32
    ).reshape(-1, 4)

    metadata = {
        "angle": angle,
        "scale": scale,
        "horizontal_flip": flip
    }

    return (
        transformed_image,
        transformed_boxes,
        metadata
    )
