from Map import Map
import os
import numpy as np
from pyproj import CRS
import os
from photo import Photo
from mapmerger_utils import get_crs_transformer
import json
import rasterio


class MapTiff(Map):
    default_crs: None
    img_list: list

    def __init__(self, map_root, norm_img=False):
        """
        ## Params
        - map_root: path to dir with jpg and json files
        """
        super().__init__(map_root, None, norm_img)

    def read_images(self, map_root) -> list:
        img_list = list()
        for path in os.listdir(map_root):
            if not path.endswith("tiff") and not path.endswith("tif"):
                continue
            img_path = os.path.join(map_root, path)
            img = self._read_tiff(img_path)
            img_list.append(img)
        return img_list

    def _read_tiff(self, image_path):
        img = rasterio.open(image_path)
        left, bottom, right, top = img.bounds

        if self.default_crs is None:
            self.default_crs = img.crs

        if img.crs != self.default_crs:
            transformer = get_crs_transformer(img.crs, self.default_crs)
            left, bottom = np.array(transformer.transform(left, bottom))
        if img.crs != self.default_crs:
            transformer = get_crs_transformer(img.crs, self.default_crs)
            right, top = np.array(transformer.transform(right, top))

        return Photo(
            data_path=image_path,
            crs=self.default_crs,
            left_top=np.array([left, top]),
            right_top=np.array([right, top]),
            right_bottom=np.array([right, bottom]),
            left_bottom=np.array([left, bottom]),
            width=img.width,
            height=img.height,
        )
