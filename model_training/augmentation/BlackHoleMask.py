from typing import Union, Tuple
import os
from albumentations.core.transforms_interface import ImageOnlyTransform
import albumentations as A
import cv2
import numpy as np


def gen_mask(size, blur_pow=1):
    _range = np.arange(-size / 2, size / 2)
    x, y = np.meshgrid(_range, _range)
    xy = np.concatenate([x[:, :, None], y[:, :, None]], 2)

    mask = np.linalg.norm(xy, axis=2)
    mask /= mask.max()

    mask = mask**blur_pow

    mask = np.clip(mask, 0, 1)
    return mask


def apply_corner_blur(img, blur_pow):
    blur_img = cv2.blur(img, (5, 5))

    mask = gen_mask(img.shape[0], blur_pow)
    if len(img.shape) == 3:
        mask = mask[:, :, None]
    return np.uint8(np.clip(mask * blur_img + (1 - mask) * img, 0, 255))


class BlackHoleMask(ImageOnlyTransform):
    def __init__(
        self,
        p: float = 0.5,
    ):
        super().__init__(p)
        mask_dir = "/home/artem/Documents/relocation/source/augmentation/masks"
        self.mask_list = list()
        self.mask_weights = list()
        for mask_name in sorted(
            os.listdir(mask_dir), key=lambda x: int(x.split("_")[0])
        ):
            mask = cv2.imread(os.path.join(mask_dir, mask_name))
            self.mask_list.append(mask)
            self.mask_weights.append(int(mask_name.split("_")[0]) ** 2)
        self.mask_scale_list = np.linspace(0.3, 2.5, len(self.mask_list))

    def get_params_dependent_on_data(self, params, data):
        # Weighted random choice of mask_id
        mask_id = self.py_random.choices(
            range(len(self.mask_list)), weights=self.mask_weights, k=1
        )[0]
        return {"mask_id": mask_id}

    def apply(self, img: np.ndarray, mask_id: int, **params):
        return self.apply_black_holes(
            apply_corner_blur(img, self.mask_scale_list[mask_id]), mask_id=mask_id
        )

    def apply_black_holes(self, img, mask_id):
        mask = self.mask_list[mask_id]
        new_mask = (
            255
            - A.Affine(rotate=(-180, 180), border_mode=cv2.BORDER_REFLECT)(image=mask)[
                "image"
            ]
        )

        return cv2.bitwise_and(img, new_mask)
