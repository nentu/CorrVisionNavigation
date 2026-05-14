import os
import sys

sys.path.append(os.path.dirname(__file__))
from Map import Map
import os
import numpy as np
from pyproj import CRS
import os
from photo import Photo
from mapmerger_utils import get_crs_transformer
import json


class MapJpgJson(Map):
    default_crs: None
    img_list: list

    def __init__(self, map_root, norm_img=False):
        """
        ## Params
        - map_root: path to dir with jpg and json files
        """
        super().__init__(map_root, CRS.from_epsg(3857), norm_img)

    def read_images(self, map_root) -> list:
        img_list = list()
        for path in os.listdir(map_root):
            if not path.endswith("json"):
                continue

            img_path = os.path.join(map_root, path[:-5] + ".jpg")
            geo_json_path = map_root + path

            img = self._read_jpg_json(img_path, geo_json_path)
            img_list.append(img)
        return img_list

    def _read_jpg_json(self, image_path: str, json_geo_path: str) -> Photo:
        with open(json_geo_path) as f:
            geo_data = json.load(f)
        right, bottom = geo_data["upper"]
        left, top = geo_data["lower"]

        if CRS.from_epsg(4326) != self.default_crs:
            transformer = get_crs_transformer(CRS.from_epsg(4326), self.default_crs)
            left, bottom = np.array(transformer.transform(left, bottom))
        if CRS.from_epsg(4326) != self.default_crs:
            transformer = get_crs_transformer(CRS.from_epsg(4326), self.default_crs)
            right, top = np.array(transformer.transform(right, top))

        photo = Photo(
            data_path=image_path,
            crs=self.default_crs,
            left_top=np.array([left, top]),
            right_top=np.array([right, top]),
            right_bottom=np.array([right, bottom]),
            left_bottom=np.array([left, bottom]),
            width=-1,
            height=-1,
        )
        return photo
