import sys
import os
import shutil
import cv2
import numpy as np
import itertools

sys.path.append("./mapmerger/")


from pyproj import Transformer
from pyproj import CRS
from mapmerger.mapmerger_utils import shift_point


def clear_dir(dir):
    os.makedirs(dir, exist_ok=True)
    shutil.rmtree(dir)
    os.makedirs(dir)


def copy_crop(src_dir, name, dst_dir):
    path_src = os.path.join(src_dir, name)
    path_dst = os.path.join(dst_dir, name)
    for i in ["jpg", "json"]:
        os.symlink(path_src + "." + i, path_dst + "." + i)


def check_res_dir(res_path):
    dir_path = os.path.dirname(res_path)
    assert os.path.isdir(dir_path), f"Res dir does not exists: {dir_path}"


class BBoxCreator:
    def __init__(self, transformer):
        self.transformer = transformer
        self.color = 0

    def xy2ll(self, x, y):
        return list(self.transformer.transform(x, y))

    def img2bbox(self, img, color=0):
        return [
            self.xy2ll(*img.left_top) + [color],
            self.xy2ll(*img.right_top) + [color],
            self.xy2ll(*img.right_bottom) + [color],
            self.xy2ll(*img.left_bottom) + [color],
            self.xy2ll(*img.left_top) + [color],
        ]

    def center_size2bbox(
        self,
        center,
        size,
    ):
        self.color += 1
        left, top = center - size / 2
        right, bottom = center + size / 2
        return [
            self.xy2ll(left, top) + [self.color],
            self.xy2ll(right, top) + [self.color],
            self.xy2ll(right, bottom) + [self.color],
            self.xy2ll(left, bottom) + [self.color],
            self.xy2ll(left, top) + [self.color],
        ]


def get_crop_cnt(img, crop_size, crop_step):
    cnt_x, cnt_y = (
        np.int32((np.abs(img.left_top - img.right_bottom)) / crop_step / 2) + 1
    )
    return (cnt_x, cnt_y)


def get_crop_grid(img, crop_step, crop_size):
    transformer = Transformer.from_crs(img.crs, CRS.from_epsg(4326))

    left, top = transformer.transform(*img.left_top)

    def get_crop_center(x, y):
        return np.array(
            shift_point(
                (left, top),
                (crop_size / 2 + crop_step * x, -crop_size / 2 - crop_step * y),
            )
        )[:, 0].tolist()

    cnt_x, cnt_y = get_crop_cnt(img, crop_size, crop_step)

    center_list = list()
    for y, x in itertools.product(range(cnt_y), range(cnt_x)):
        center_list.append(get_crop_center(x, y))

    return center_list


def create_circular_kernel(size=30):
    center = (size // 2, size // 2)
    radius = size // 2
    Y, X = np.ogrid[:size, :size]
    dist_from_center = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2)
    mask = dist_from_center <= radius
    kernel = mask.astype(np.uint8)  # convert boolean mask to uint8 (0/1)
    return kernel


class Int8Normalize:
    def __init__(self):
        self.max_val = 255
        self.mask_value = 0
        self.mask_kernel = create_circular_kernel(31)

    def create_mask(self, img):
        mask = np.uint8((np.max(img, 2) - np.min(img, 2)) < 10)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.mask_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.mask_kernel)
        return mask == 1

    def apply(self, img, val_mask=None, **params):
        if val_mask is None:
            val_mask = self.create_mask(img)
        std = img[val_mask].std()
        mean = img[val_mask].mean()
        std = max(std, 1e-10)
        img = (img - mean) / (std * 3)

        img = img * self.max_val / 2 + self.max_val / 2

        img = np.clip(img, 1, self.max_val)
        img = np.uint8(img)
        return img
