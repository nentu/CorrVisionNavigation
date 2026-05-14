import os
import sys
import math

# Using os module
script_directory_os = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_directory_os)

import numpy as np
import cv2
from pyproj import CRS, Proj
import json
from tqdm import tqdm
from mapmerger_utils import (
    get_perspective_matrix,
    get_aoi_matrix,
    thread_safe_read_image,
    get_crs_transformer,
    save_img_json,
    shift_point,
    get_dist,
)
from photo import Photo

FILL_MIN_INTERSEPTION = 0.01


class Map:
    default_crs: None
    img_list: list

    def __init__(self, map_root, default_crs, norm_img=False):
        """
        ## Params
        - map_root: path to dir with jpg and json files
        """
        self.default_crs = default_crs
        self.img_list = self.read_images(map_root)
        self.norm_img = norm_img
        self.utm_zone_number = None
        self.utm_zone_letter = None
        self.used_img_list = list()

    def read_images(self, map_root) -> list:
        raise NotImplementedError()

    def _need_img_list(self, aoi_matrix, w, h):

        img_list = list()
        for i, img in enumerate(self.img_list):
            new_0_0 = aoi_matrix.dot([*img.left_top, 1]).astype(np.int32)
            new_w_h = aoi_matrix.dot([*img.right_bottom, 1]).astype(np.int32)
            if not (
                (new_0_0[0] < w * (1 - FILL_MIN_INTERSEPTION))
                and (new_0_0[1] < h * (1 - FILL_MIN_INTERSEPTION))
                and (w * FILL_MIN_INTERSEPTION < new_w_h[0])
                and (h * FILL_MIN_INTERSEPTION < new_w_h[1])
            ):
                continue
            # print(img.data_path)
            img_list.append(img)
        return img_list

    def _merge_photos(
        self, left_top, right_top, right_bottom, left_bottom, w, h, progress_bar=True
    ):
        """
        ## Params
        - left_top, right_top, right_bottom, left_bottom: coordinates of AoI in default crs
        - w, h: size of respond image

        ## Return:
        - result_image: np.array
        - matrix: np.array. This matrix converts coordinates from default crs to image pixel coordinates
        """
        aoi_matrix = get_aoi_matrix(
            left_top, right_top, right_bottom, left_bottom, w, h
        ).astype(np.float64)

        res_size = (w, h)
        res = None

        self.used_img_list = self._need_img_list(aoi_matrix, w, h)
        for i, img in enumerate(
            tqdm(self.used_img_list, desc="Merging", disable=not progress_bar)
        ):
            img_data = thread_safe_read_image(img.data_path)
            img.height, img.width, _ = img_data.shape

            mtx = aoi_matrix.dot(get_perspective_matrix(img))

            if res is None:
                borderMode = cv2.BORDER_CONSTANT
            else:
                borderMode = cv2.BORDER_TRANSPARENT

            res = cv2.warpPerspective(
                img_data,
                mtx.astype(np.float32),
                dst=res,
                dsize=res_size,
                flags=cv2.INTER_AREA,
                borderMode=borderMode,
                borderValue=(0, 255, 0),
            )

            new_0_0 = aoi_matrix.dot([*img.left_top, 1]).astype(np.int32)
            new_w_h = aoi_matrix.dot([*img.right_bottom, 1]).astype(np.int32)
            if (
                (new_0_0[0] <= w * FILL_MIN_INTERSEPTION)
                and (new_0_0[1] <= h * FILL_MIN_INTERSEPTION)
                and (w * (1 - FILL_MIN_INTERSEPTION) <= new_w_h[0])
                and (h * (1 - FILL_MIN_INTERSEPTION) <= new_w_h[1])
            ) or i == len(self.used_img_list) - 1:
                return res, aoi_matrix

        if res is None:
            res = np.full((h, w, 3), [0, 255, 0], dtype=np.uint8)  # green background

        return res, aoi_matrix

    def get_crop_by_bbox(self, left_top, right_bottom, mpp, progress_bar=True):
        """
        ## Params
        - img_path_list: list of path to photos or urls
        - center: n.array of WGS coordinates of center
        - size: n.array of sizes in meter
        - mpp: meter per pixel

        ## Return:
        - result_image: np.array
        - matrix: np.array. This matrix converts coordinates from default crs to image pixel coordinates
        """

        transformer = get_crs_transformer(CRS.from_epsg(4326), self.default_crs)
        left_wm, top_wm = np.array(transformer.transform(*left_top))
        right_wm, bottom_wm = np.array(transformer.transform(*right_bottom))

        size = np.abs(get_dist(left_top, right_bottom))
        return self._merge_photos(
            np.array([left_wm, top_wm]),
            np.array([right_wm, top_wm]),
            np.array([right_wm, bottom_wm]),
            np.array([left_wm, bottom_wm]),
            *(size / mpp).astype(np.int32),
            progress_bar,
        )

    def get_crop_by_center(self, center, size, mpp, progress_bar=False):
        """
        ## Params
        - img_path_list: list of path to photos or urls
        - center: n.array of WGS coordinates of center
        - size: n.array of area sizes in meter
        - mpp: meter per pixel

        ## Return:
        - result_image: np.array
        - matrix: np.array. This matrix converts coordinates from default crs to image pixel coordinates
        """
        if not isinstance(size, np.ndarray):
            size = np.array([size, size])
        left_top, right_bottom = self.get_left_top_right_bottom(center, size)

        return self.get_crop_by_bbox(left_top, right_bottom, mpp, progress_bar)

    def get_crop_by_center_h_tan(
        self,
        center: np.array,
        height: float,
        tan: float,
        image_size: int,
        progress_bar=False,
    ):
        """
        ## Params
        - img_path_list: list of path to photos or urls
        - center: n.array of WGS coordinates of center
        - h: height in meter
        - tan: float or np.array tangent of half angle
        - image_size: result image size

        ## Return:
        - result_image: np.array
        - matrix: np.array. This matrix converts coordinates from default crs to image pixel coordinates
        """
        if isinstance(tan, float):
            tan = np.array([tan, tan])
        size = 2 * height * tan
        meters_per_pixel = size / image_size
        return self.get_crop_by_center(
            center, size, meters_per_pixel, progress_bar=progress_bar
        )

    def lat_lon_to_w_h(self, lat, lon, matrix):
        """
        Converts latitude and longitude coordinates to image pixel coordinates (w, h) using a transformation matrix.

        ## Params
        - lat: float, latitude in WGS84.
        - lon: float, longitude in WGS84.
        - matrix: np.array, transformation matrix from default CRS to image pixel coordinates.

        ## Returns:
        - np.array with two elements: pixel coordinates (w, h) corresponding to the input lat/lon.
        """
        transformer = get_crs_transformer(CRS.from_epsg(4326), self.default_crs)
        mercator_x, mercator_y = transformer.transform(lat, lon)
        return np.int32(matrix.dot(np.array([mercator_x, mercator_y, 1]))[:2])

    def w_h_to_lat_lon(self, w, h, matrix):
        """
        Converts image pixel coordinates (w, h) back to latitude and longitude using the inverse transformation matrix.

        ## Params
        - w: float, pixel coordinate along width (x-axis).
        - h: float, pixel coordinate along height (y-axis).
        - matrix: np.array, transformation matrix from default CRS to image pixel coordinates.

        ## Returns:
        - tuple (lat, lon), latitude and longitude in WGS84 coordinates. of pixel's left top corner
        """
        mercator_x, mercator_y, z = np.linalg.inv(matrix).dot(np.array([w, h, 1]))
        transformer = get_crs_transformer(self.default_crs, CRS.from_epsg(4326))
        return transformer.transform(mercator_x / z, mercator_y / z)

    def save_single_image(self, item: Photo, path, name, save_matrix=False):
        transfromer = get_crs_transformer(self.default_crs, CRS.from_epsg(4326))

        left_top = transfromer.transform(*item.left_top)
        right_top = transfromer.transform(*item.right_top)
        right_bottom = transfromer.transform(*item.right_bottom)
        left_bottom = transfromer.transform(*item.left_bottom)

        left = max(left_top[0], left_bottom[0])
        right = min(right_top[0], right_bottom[0])
        top = max(left_top[1], right_top[1])
        bottom = min(left_bottom[1], right_bottom[1])
        mpp = item.get_mpp()[0]
        img, matrix = self.get_crop_by_bbox((left, bottom), (right, top), mpp)

        save_img_json(img, left, top, right, bottom, path, name)
        if save_matrix:
            with open(os.path.join(path, name + "_coords.json"), "w") as f:
                json.dump(
                    {"matrix": matrix.tolist(), "crs": self.default_crs.to_epsg()}, f
                )
        return img, matrix

    def save_dataset_jpg_json(self, path, save_matrix=False):
        def get_name(path):
            return path.split("/")[-1].split(".")[0]

        for item in self.img_list:
            self.save_single_image(
                item, path, get_name(item.data_path), save_matrix=save_matrix
            )

    def get_left_top_right_bottom(self, center, size):
        res = [
            shift_point(center, size * [-1, 1] / 2),
            shift_point(center, size * [1, -1] / 2),
        ]
        return res
