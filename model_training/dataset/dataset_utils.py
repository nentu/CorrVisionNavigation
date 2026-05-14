import numpy as np
import cv2


def get_mask(img):
    return (
        cv2.morphologyEx(
            np.uint8((img == 0).all(axis=2)), cv2.MORPH_DILATE, np.ones((3, 3))
        )
        != 0
    )


def soft_mask(mask, k):
    kernel = np.ones((k, k))
    kernel /= kernel.sum() / 2

    return np.clip(cv2.filter2D(mask, -1, kernel), 0, mask.max())


def color_holes(img, k=30):
    mask = get_mask(img)
    # img_mask = np.concatenate([mask[:, :, None]] * 3, 2)
    # img_mask = np.uint8(img_mask) * 255

    # new_mask = soft_mask(img_mask, k)[:, :, 0] / 255
    # full_mask = 1 - new_mask
    img_copy = img.copy()
    img_copy[mask] = img_copy.mean()
    # for c in range(3):
    #     img_copy[:, :, c] = np.uint8(
    #         img_copy[:, :, c] * (full_mask)
    #         + np.ones(full_mask.shape) * 128 * (1 - full_mask)
    #     )
    return img_copy
