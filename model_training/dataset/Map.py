import re
import os
import numpy as np

file_template = r"(\d+)_(\d+).jpg"


def name_to_coord(name):
    return list(map(int, name[:-4].split("_")[:2]))


def dump_image_filter(path, coord_x, coord_y):
    return True


class Map:
    def __init__(
        self,
        root,
        radius=None,
        step=1,
        round_to_step=False,
        image_filter=dump_image_filter,
    ):
        """
        root - is a dir if images of the area. File names should be in the formade \d+_\d+.jpg. from 0_0.jpg to w_h.jpg without skipes
        radius - filter from [0, 0]
        image_filter: function(image_path: std, coord_x: int, coord_y: int) -> bool
        """
        self.map_paths = dict()
        self.width = 0
        self.height = 0
        self.root = root
        self.step = step
        for img in sorted(os.listdir(root)):
            if ".jpg" not in img:
                continue
            path = os.path.join(root, img)
            x, y = name_to_coord(img)
            if round_to_step:
                x = (np.round(x / self.step) * self.step).astype(np.int32)
                y = (np.round(y / self.step) * self.step).astype(np.int32)
            if radius is not None and (abs(x) >= radius or abs(y) >= radius):
                continue

            if not image_filter(path, x, y):
                continue
            self.width = max(self.width, x + 1)
            self.height = max(self.height, y + 1)
            if x not in self.map_paths.keys():
                self.map_paths[x] = dict()
            self.map_paths[x][y] = path
        self.area = self.width * self.height

    def validate(self):
        assert self.map_paths.keys() == set(range(self.width)), (
            f"X dim shape is invalid: missed {set(range(self.width)) - self.map_paths.keys()}"
        )

        for i in range(self.width):
            assert self.map_paths[i].keys() == set(range(self.height)), (
                f"Y dim shape is invalid in {i} row: missed {set(range(self.height)) - self.map_paths[i].keys()}"
            )

    def get_path(self, x, y):
        return self.map_paths[x][y]

    def __str__(self):
        return f"root: {self.root}/, width: {int(np.ceil(self.width / self.step))}, height: {int(np.ceil(self.height / self.step))}"
