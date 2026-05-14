from torch.utils.data import Dataset
import torchvision.transforms.v2 as v2
import numpy as np
import cv2
import torch
from dataset.dataset_utils import color_holes
import albumentations as A


def print_replay(replay, prefix=""):
    if not replay["applied"]:
        return
    if any(
        i in replay["__class_fullname__"]
        for i in [
            "ToFloat",
            "Normalize",
            "ToGray",
            "EllipseAugmentation",
            "TvLikeAlbWrapper",
        ]
    ):
        return
    if "transforms" in replay.keys():
        print(prefix + replay["__class_fullname__"])

        for trans in replay["transforms"]:
            print_replay(trans, prefix=prefix + "\t")
        return
    print(prefix + "{")
    for k, v in replay.items():
        if k == "applied":
            continue
        print(prefix + "\t" + k + ": " + str(v))
    print(prefix + "}")


def gen_rot_rect_mask(img):
    x = np.random.randint(0, img.shape[1])
    y = np.random.randint(0, img.shape[0])
    w = np.random.randint(img.shape[1] // 3, img.shape[1])
    h = np.random.randint(img.shape[0] // 3, img.shape[0])

    angle = np.random.randint(0, 180)

    mask = np.zeros((img.shape[0], img.shape[1]), np.uint8)
    rect = cv2.RotatedRect((x, y), (w, h), angle)  # center, size, angle
    box = cv2.boxPoints(rect)
    box = np.intp(box)
    cv2.drawContours(mask, [box], 0, (255,), -1)
    return np.uint8(mask == 0)


def random_shuffle(img1, img2):
    mask = gen_rot_rect_mask(img1)[:, :, None]
    return img1 * mask + img2 * (1 - mask)


class AbstractDataset(Dataset):
    label_list = list()
    lbl_idx = dict()

    def __init__(
        self, transform=None, shuffle_p=False, green_mask=True, return_mask=True
    ):
        self.transform = transform
        self.shuffle_p = shuffle_p

        norm_transform = next(
            i for i in transform.transforms if isinstance(i, A.Normalize)
        )

        self.mask_value = (
            -np.array(norm_transform.mean) / np.array(norm_transform.std)
        ).mean()
        self.green_mask = green_mask
        self.return_mask = return_mask

    def __len__(self):
        return len(self.label_list)

    def __getitem__(self, index):
        label = self.idx2lbl(index)
        img = cv2.imread(self.idx2img_path(index))
        if np.random.random() < self.shuffle_p:
            twin_img = cv2.imread(self.idx2img_path(self.get_twin_idx(index)))
            img = random_shuffle(img, twin_img)
        mask = None
        if self.green_mask:
            mask = np.uint8(np.linalg.norm(img - (0, 255, 0), axis=2) > 50)
            mask = cv2.morphologyEx(mask, cv2.MORPH_ERODE, np.ones((5, 5)))
            img = img * mask[:, :, None]
            mask = mask[None, :, :]
        img = np.clip(img, self.img_min_value, 255, dtype=img.dtype)

        if self.color_black:
            img = color_holes(img)
        if self.transform is not None:
            # h, w = img.shape[:2]
            h, w = 224, 224
            ellipse_mask = np.ones((h, w), dtype=np.uint8)

            transformed = self.transform(
                image=img, ellipse_mask=ellipse_mask, **self.kargs
            )
            # print_replay(transformed["replay"])
            img = transformed["image"]
            if mask is not None:
                mask = mask * transformed["ellipse_mask"]
            else:
                mask = transformed["ellipse_mask"][None, :, :]

            # img = self.transform(image=img, **self.kargs)["image"]
        img = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=False)])(img)
        mask = torch.tensor(mask)
        if self.return_mask:
            img_mask = torch.cat([img, mask], 0)
        else:
            img_mask = img
        return img_mask, label

    def get_lbl_idx_dict(self):
        lbl_idx = dict()
        for idx, lbl in enumerate(self.label_list):
            if lbl not in lbl_idx.keys():
                lbl_idx[lbl] = set()
            lbl_idx[lbl].add(idx)
        return lbl_idx

    def get_twin_idx(self, idx):
        label = self.label_list[idx]
        other_lbl = self.lbl_idx[label]
        if len(other_lbl) == 1:
            return idx
        return np.random.choice(list(other_lbl - {idx}), 1)[0]

    def idx2img_path(self, index):
        pass

    def idx2lbl(self, index):
        return self.label_list[index]
