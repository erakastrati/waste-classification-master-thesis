"""Pre-specified five-view geometry.

Cropping uses the historical integer formula and happens before bilinear
resizing. These functions do not load a checkpoint or read a dataset path.
"""

from src.exp009_proposed_2026_11_27.protocol import CROP_RATIOS, IMAGE_SIZE, VIEW_NAMES


def center_crop_box(height, width, ratio):
    height = int(height)
    width = int(width)
    if ratio not in (0.85, 0.70):
        raise ValueError(f"Crop ratio {ratio} is not part of the pre-specified protocol")
    crop_height = int(height * ratio)
    crop_width = int(width * ratio)
    if crop_height < 1 or crop_width < 1:
        raise ValueError(f"Crop of {height}x{width} at {ratio} is empty")
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2
    return top, left, crop_height, crop_width


def _center_crop(image, ratio):
    height, width = int(image.shape[0]), int(image.shape[1])
    top, left, crop_height, crop_width = center_crop_box(height, width, ratio)
    return image[top:top + crop_height, left:left + crop_width]


def geometric_view(image, name):
    """Return one unresized view. The original view is the decoded image."""
    if name not in VIEW_NAMES:
        raise ValueError(f"Unknown TTA view {name}")
    import tensorflow as tf

    tensor = tf.convert_to_tensor(image)
    if name == "original":
        return tensor
    if name == "horizontal_flip":
        return tf.image.flip_left_right(tensor)
    if name in CROP_RATIOS and not name.startswith("horizontal_flip"):
        return _center_crop(tensor, CROP_RATIOS[name])
    if name == "horizontal_flip_of_center_crop_0.85":
        return tf.image.flip_left_right(_center_crop(tensor, 0.85))
    raise ValueError(f"View {name} is not implemented")


def resize_bilinear(image):
    import tensorflow as tf

    return tf.image.resize(image, IMAGE_SIZE, method="bilinear")


def prepared_views(image):
    """Five resized views, in protocol order, cropped before resizing."""
    return [resize_bilinear(geometric_view(image, name)) for name in VIEW_NAMES]
