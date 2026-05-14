from dataclasses import dataclass
import numpy as np
from pyproj import CRS


@dataclass
class Photo:
    data_path: str
    crs: CRS
    left_top: np.array
    right_top: np.array
    right_bottom: np.array
    left_bottom: np.array
    width: int
    height: int
    mpp_w = None
    mpp_h = None

    def __str__(self):
        return f"""
    Crs: {self.crs.name},
    left_top: {self.left_top}
    right_top: {self.right_top}
    right_bottom: {self.right_bottom}
    left_bottom: {self.left_bottom}
"""

    def get_mpp(self):
        return np.abs((self.left_top - self.right_bottom) / (self.width, self.height))
