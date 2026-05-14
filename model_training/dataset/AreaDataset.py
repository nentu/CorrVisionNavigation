import os
import re
from dataset.Map import Map
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.v2 as v2
import numpy as np
import cv2
import torch
from dataset.dataset_utils import color_holes
from dataset.AbstractDataset import AbstractDataset

labels_list = list()
coord_labels_map = dict()

BORDER_LIST = [1000, 1000]


def get_mask(img):
    return (
        cv2.morphologyEx(
            np.uint8((img == 0).all(axis=2)), cv2.MORPH_DILATE, np.ones((3, 3))
        )
        != 0
    )


def coord_to_label(area_id, x, y):
    assert x < BORDER_LIST[0] and y < BORDER_LIST[1]
    return x + BORDER_LIST[0] * y + BORDER_LIST[0] * BORDER_LIST[1] * area_id
    global labels_list, coord_labels_map
    str_label = f"{area_id}_{x}_{y}"
    if str_label in labels_list:
        return labels_list.index(str_label)

    label = len(labels_list)
    labels_list.append(str_label)
    coord_labels_map[label] = str_label
    return label


def label_to_coord(label):
    # if abs(label) > BORDER_LIST[1] * BORDER_LIST[0] * 10:
    #     return [label, 0, 0]
    b0 = BORDER_LIST[0]
    b1 = BORDER_LIST[1]

    area_id = label // (b0 * b1)
    remainder = label - area_id * b0 * b1
    y = remainder // b0
    x = remainder - y * b0

    return [area_id, x, y]


class AreaDataset(AbstractDataset):
    def __init__(
        self,
        transform=None,
        step=1,
        round_to_step=False,
        regex_valid=r"^(?!_)",
        color_black=False,
        img_min_value=1,
        need_shuffle=1,
        green_mask=True,
        **kargs,
    ):
        """
        area_list: list of lists. Outter list is list of areas. Inner list - list of maps of the area.
        """
        super().__init__(transform, need_shuffle, green_mask)

        self.area_map_list = list()
        self.id_list = list()
        self.label_list = list()
        self.lenn = 0
        self.step = step
        self.round_to_step = round_to_step
        self.transform = transform
        self.count_dict = dict()
        self.regex_valid = regex_valid
        self.kargs = kargs
        self.name_list = list()
        self.color_black = color_black
        self.img_min_value = img_min_value

    def idx2img_path(self, index):
        area_id, map_id, x, y = self.id_list[index]
        img_path = self.area_map_list[area_id][map_id].map_paths[x][y]
        return img_path

    def add_area_path(
        self,
        area_path,
        radius=None,
        need_validation=True,
        filter_function=None,
    ):
        area_list = list()
        for map_path in sorted(os.listdir(area_path)):
            if not os.path.isdir(os.path.join(area_path, map_path)):
                continue
            if (
                self.regex_valid is not None
                and len(re.findall(self.regex_valid, map_path)) == 0
            ):
                continue
            if filter_function:
                new_map = Map(
                    area_path + map_path,
                    radius,
                    self.step,
                    self.round_to_step,
                    filter_function,
                )
            else:
                new_map = Map(
                    area_path + map_path, radius, self.step, self.round_to_step
                )

            area_list.append(new_map)
            if need_validation:
                new_map.validate()
                assert area_list[0].width == area_list[-1].width
                assert area_list[0].height == area_list[-1].height
            self.lenn += np.ceil(area_list[-1].width / self.step) * np.ceil(
                area_list[-1].height / self.step
            )
        self.area_map_list.append(area_list)

    def set_id_list(self, need_validation):
        self.id_list = list()
        self.label_list = list()
        for area_id, area in enumerate(self.area_map_list):
            for map_id, map in enumerate(area):
                for x, column in map.map_paths.items():
                    for y, row in column.items():
                        if x % self.step != 0 or y % self.step != 0:
                            continue
                        self.id_list.append([area_id, map_id, x, y])
                        self.label_list.append(coord_to_label(area_id, x, y))
                        self.count_dict[coord_to_label(area_id, x, y)] = 0
                        self.name_list.append(row)

        if need_validation:
            assert self.lenn == len(self.id_list), f"{self.lenn} != {len(self.id_list)}"
        self.lbl_idx = self.get_lbl_idx_dict()
        return self.id_list

    def print_info(self):
        print(f"Len: {len(self)}")
        for area_id, area in enumerate(self.area_map_list):
            print(f"Area id: {area_id}")
            for map_id, map in enumerate(area):
                print(f"\tMap id: {map_id}")
                print(f"\tMap: {map}")

    def clear_count_dict(self):
        for i in self.count_dict.keys():
            self.count_dict[i] = 0


if __name__ == "__main__":
    for i in range(1, 30, 2):
        for j in range(1, 30, 2):
            for k in range(1, 30, 2):
                label = coord_to_label(i, j, k)
                assert label_to_coord(label) == [i, j, k], (
                    f"{label_to_coord(label)} != {[i, j, k]}"
                )
