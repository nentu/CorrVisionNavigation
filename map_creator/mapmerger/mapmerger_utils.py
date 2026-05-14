import threading

import numpy as np
import cv2
from pyproj import Transformer
from photo import Photo
import os
import json

from pyproj import CRS, Proj
from pyproj.aoi import AreaOfInterest
from pyproj.database import query_utm_crs_info
from functools import lru_cache
import rasterio


def get_perspective_matrix(img: Photo):
    """
    matrix: image coordinates -> default_crs coordinates
    """

    return np.linalg.inv(
        get_aoi_matrix(
            img.left_top,
            img.right_top,
            img.right_bottom,
            img.left_bottom,
            img.width,
            img.height,
        )
    ).astype(np.float64)


def get_aoi_matrix(left_top, right_top, right_bottom, left_bottom, w, h):
    """
    matrix: default_crs coordinates -> image coordinates
    """
    return cv2.getPerspectiveTransform(
        np.array([left_top, right_top, right_bottom, left_bottom]).astype(np.float32),
        np.array([(0, 0), (w, 0), (w, h), (0, h)]).astype(np.float32),
    )


def get_crs(lat, lon):
    utm_crs_list = query_utm_crs_info(
        datum_name="WGS 84",
        area_of_interest=AreaOfInterest(
            west_lon_degree=lon,
            south_lat_degree=lat,
            east_lon_degree=lon,
            north_lat_degree=lat,
        ),
    )
    return CRS.from_epsg(utm_crs_list[0].code)


crs_transformers = dict()


def get_crs_transformer(crs_from, crs_to):
    key = (crs_from, crs_to)

    if key not in crs_transformers.keys():
        crs_transformers[key] = Transformer.from_crs(crs_from, crs_to)

    return crs_transformers[key]


@lru_cache(4)
def read_image(path):
    # print("Read", path)
    return cv2.imread(path)
    _img = rasterio.open(path)
    _img = _img.read(out_dtype=np.uint16)[0]
    _img = _img * (2**8 / _img.max())
    _img = np.uint8(_img)
    return np.concatenate([_img[:, :, None]] * 3, 2)


class ThreadDict:
    def __init__(self):
        self.read_mutex_dict = threading.Lock()
        self.dict = dict()

    def update(self, key, value):
        with self.read_mutex_dict:
            self.dict[key] = value

    def get(self, key):
        with self.read_mutex_dict:
            return self.dict.get(key)

    def is_in(self, key):
        with self.read_mutex_dict:
            return key in self.dict


read_mutex_dict = ThreadDict()


def thread_safe_read_image(path):
    if not read_mutex_dict.is_in(path):
        read_mutex_dict.update(path, threading.Lock())
    lock = read_mutex_dict.get(path)
    with lock:
        return read_image(path)


def normalize_image(img, mask, max_val=255):
    # org_img = img.copy()
    if (~mask).all():
        return img
    std = img[mask].std()
    mean = img[mask].mean()
    img = (img - mean) / (std * 3)

    img = img * max_val / 2 + max_val / 2

    img = np.clip(img, 0, max_val)
    img = np.uint8(img)
    # img[~mask] = org_img[~mask]
    return img


def save_img_json(img, left, upper, right, lower, path, name, crs=None):
    res = {
        "srcImage": name + ".jpg",
    }

    coords = np.array([[left, upper], [right, lower]])
    if crs is not None:
        transformer = Transformer.from_crs(crs, CRS.from_epsg(4326))
        ll_coords = np.array([transformer.transform(*i) for i in coords])
    else:
        ll_coords = coords

    left, upper = ll_coords.min(axis=0)
    right, lower = ll_coords.max(axis=0)
    res["lower"] = [left, lower]
    res["upper"] = [right, upper]
    with open(os.path.join(path, name + ".json"), "w") as f:
        json.dump(res, f)

    cv2.imwrite(os.path.join(path, name + ".jpg"), img)


def shift_point(point, shift=(0, 0)):
    lat, lon = point
    proj_string = f"+proj=aeqd +lat_0={lat} +lon_0={lon} +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    proj = Proj(proj_string)

    # Transform the point to projected coordinates (should be exactly 0, 0)
    x0, y0 = proj(lon, lat)  # Note: proj expects (lon, lat)

    # Add the offsets
    x1 = x0 + shift[0]
    y1 = y0 + shift[1]

    # Transform back to geographic coordinates
    lon1, lat1 = proj(x1, y1, inverse=True)
    return (lat1, lon1)


def get_dist(point1, point2):
    lat1, lon1 = point1
    lat2, lon2 = point2
    proj_string = f"+proj=aeqd +lat_0={lat1} +lon_0={lon1} +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    proj = Proj(proj_string)

    # Project both points
    x1, y1 = proj(lon1, lat1)  # This should be (0, 0) by construction
    x2, y2 = proj(lon2, lat2)

    # Offsets in meters
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    return dx, dy
