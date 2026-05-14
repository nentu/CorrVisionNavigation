from torch.utils.data import Dataset
import os
import cv2
import numpy as np
import torchvision.transforms.v2 as v2
import torch
import re
from dataset.dataset_utils import color_holes
from dataset.AbstractDataset import AbstractDataset


def get_mask(img):
    return (
        cv2.morphologyEx(
            np.uint8((img == 0).all(axis=2)), cv2.MORPH_DILATE, np.ones((3, 3))
        )
        != 0
    )


hash_dict = dict()


def _make_label_from_name(name):
    group_name = "_".join(name.split("_")[:-2])  # t_airport_0_0_rgb.jpg
    if group_name not in hash_dict.keys():
        hash_dict[group_name] = hash(group_name)
    return hash_dict[group_name]


def name2category(name):
    return name.split("_")[1]


class FMoWDataset(AbstractDataset):
    def __init__(
        self,
        froot="/home/artem/Documents/relocation/dataset/fmow/",
        category_set_name="category_list.txt",
        transform=None,
        color_black=False,
        regex_valid=r"jpg",
        img_min_value=1,
        need_shuffle=0.8,
        **kargs,
    ):
        super().__init__(transform, need_shuffle, green_mask=False)
        self.froot = froot
        self.category_set_name = category_set_name

        self.img_min_value = img_min_value
        self.transform = transform
        self.kargs = kargs
        self.file_list = list()
        category_set = self.get_category_set()
        self.regex_skipped = 0
        self.cat_skipped = 0
        for file_name in sorted(os.listdir(self.froot)):
            if regex_valid is not None and len(re.findall(regex_valid, file_name)) == 0:
                self.regex_skipped += 1
                continue
            # if name2category(file_name) not in category_set:
            #     self.cat_skipped += 1
            #     print(file_name)
            #     continue
            self.file_list.append(file_name)
        self.label_list = [_make_label_from_name(name) for name in self.file_list]
        self.color_black = color_black
        self.lbl_idx = self.get_lbl_idx_dict()

    def get_category_set(self):
        with open(os.path.join(self.froot, self.category_set_name), "r") as f:
            return f.read().split("\n")

    def idx2img_path(self, index):
        return os.path.join(self.froot, self.file_list[index])

    def print_info(self):
        print(f"{self.__len__()=}")


if __name__ == "__main__":
    w_name = "Display"
    cv2.namedWindow(w_name, cv2.WINDOW_AUTOSIZE)
    ds = FMoWDataset()
    print(len(ds))
    # print(hash_dict.keys())
    for i in range(len(ds)):
        img, lbl = ds[i]
        cv2.imshow(w_name, cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA))
        if cv2.waitKey(100) == ord("q"):
            break

    cv2.destroyAllWindows()
