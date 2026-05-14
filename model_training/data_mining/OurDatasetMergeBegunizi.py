import os
import cv2
import numpy as np
import sys
from pyproj import CRS
from plotly import express as px
from tqdm import tqdm
from matplotlib import pyplot as plt
import pickle

sys.path.append("/home/artem/Documents/relocation/source/")


from utils.water_coverage import WaterRatioCounter
from utils.mininig_utils import CropParams

sys.path.append("/home/artem/Documents/mapmerger/")

from MapImgJson import MapJpgJson
from MapTiff import MapTiff
from mapmerger_utils import get_crs_transformer

wrc = WaterRatioCounter()

map_path = "/home/artem/data/SatData/geotif/kapyar_roskosmos/"
dataset_path = "../../dataset/kapyer_ros_dataset/1/"

os.makedirs(dataset_path, exist_ok=True)

img_map = MapTiff(map_path, True)
len(img_map.img_list)

tranformer = get_crs_transformer(img_map.img_list[0].crs, CRS.from_epsg(4326))
intranformer = get_crs_transformer(CRS.from_epsg(4326), img_map.img_list[0].crs)
default_crs = img_map.img_list[0].crs
default_crs.to_epsg()

with open(os.path.join(dataset_path, "crs.pickle"), "wb") as f:
    pickle.dump(default_crs, f)


big_bottom = 100
big_up = -100
big_left = 100
big_right = -100
for i, item in enumerate(img_map.img_list):
    bottom, left, up, right = (
        *tranformer.transform(*item.left_bottom),
        *tranformer.transform(*item.right_top),
    )
    big_bottom = min(big_bottom, bottom)
    big_left = min(big_left, left)

    big_right = max(big_right, right)
    big_up = max(big_up, up)

center = [(big_bottom + big_up) / 2, (big_left + big_right) / 2]

mpp = CropParams(
    crop_size=np.array([3_000, 3_000]),
    crop_shift=np.array([500, 500]),
    crop_n=np.array([67, 85]),
    meters_per_pixel=2,
)
crop_size_k = 1


def get_batch_seq(xn, yn, batch_x, batch_y):
    list_x = []
    list_y = []
    xn, yn, batch_x, batch_y = map(int, [xn, yn, batch_x, batch_y])
    for bx in range(0, xn + 1, batch_x):
        for by in range(0, yn + 1, batch_y):
            for x in range(bx, min(bx + batch_x, xn)):
                for y in range(by, min(by + batch_y, yn)):
                    list_x.append(x)
                    list_y.append(y)
    return list_x, list_y


m_big_bottom, m_big_left, m_big_up, m_big_right = (
    *intranformer.transform(big_bottom, big_left),
    *intranformer.transform(big_up, big_right),
)

crop_size_k = 1

crop_shift = mpp.crop_shift * crop_size_k

item = img_map.img_list[0]

batch_x = int(((item.right_top - item.left_top - mpp.crop_size[0]) / crop_shift[0])[0])
batch_y = int(
    ((item.right_top - item.right_bottom - mpp.crop_size[1]) / crop_shift[1])[1]
)

assert mpp.crop_n[0] * mpp.crop_n[1] == len(
    list(zip(*get_batch_seq(*mpp.crop_n, batch_x, batch_y)))
)

batch_x /= 2
batch_y /= 2

batch_x, batch_y

base_center = intranformer.transform(*center)

dist_list = list()

min_dist = None
min_i = 0
for i, img in enumerate(img_map.img_list):
    cur_coord = (img.left_top + img.right_bottom) / 2
    cur_dist = np.linalg.norm(cur_coord - base_center)

    print(cur_coord - base_center)
    # if ((cur_dist < 0) == [True, False]).all():
    #     continue
    dist_list.append([*tranformer.transform(*cur_coord), cur_dist])
    if min_dist is None or min_dist > cur_dist:
        min_dist = cur_dist
        min_i = i
min_i = 1
# dist_list[min_i][0] = 8e5
base_center = img_map.img_list[min_i].left_top + mpp.crop_size * [0.5, -0.5]

tranformer.transform(*base_center)
# px.scatter_map(dist_list, lat=0, lon=1, color=2)


def get_crop_center(x, y, crop_shift):
    return base_center + (x, -y) * crop_shift * crop_size_k


def get_xy_image(map, mpp, x, y, progress_bar=False):
    crop_center = get_crop_center(x, y, mpp.crop_shift)
    img, matrix = map.get_crop_by_center(
        tranformer.transform(*crop_center),
        mpp.crop_size * crop_size_k,
        mpp.meters_per_pixel,
        progress_bar,
    )
    return img, matrix, crop_center


# plt.imshow(get_xy_image(img_map, mpp, 0.5, 0.5)[0])

need_list = list()

for x, y in tqdm(
    list(
        zip(
            *get_batch_seq(
                xn=mpp.crop_n[0], yn=mpp.crop_n[1], batch_x=batch_x, batch_y=batch_y
            )
        )
    )
):
    name = f"{int(x)}_{int(y)}"

    # if os.path.isfile(os.path.join(dataset_path, name + ".jpg")):
    #     continue
    center = get_crop_center(x, y, mpp.crop_shift)
    # w = wrc.get_water_ratio_wm(*center, mpp.crop_size[0] * crop_size_k)
    # if w > 0.5:
    #     continue
    need_list.append([x, y])

len(need_list)


i = 0
for x, y in tqdm(need_list):
    name = f"{int(x)}_{int(y)}"
    # if not os.path.isfile(os.path.join(dataset_path, name + ".jpg")):
    #     continue
    i += 1

    img, matrix, center = get_xy_image(img_map, mpp, x, y)
    black_ratio = (img == [0, 255, 0]).all(2).sum() / (img.size / 3)
    if cv2.waitKey(1) == ord("q"):
        break
    if black_ratio > 0.3:
        # print(f"{name} is {black_ratio=}")
        continue

    resized_img = cv2.resize(
        img,
        (int(224 * crop_size_k), int(224 * crop_size_k)),
        interpolation=cv2.INTER_AREA,
    )
    center = center.astype(np.int32)
    cv2.imshow("a", resized_img)
    # if cv2.waitKey(1) == ord('q'):
    #     break
    cv2.imwrite(os.path.join(dataset_path, name + ".jpg"), resized_img)

    with open(os.path.join(dataset_path, name + ".txt"), "w") as f:
        f.write(f"""center: {list(center)}\nsize: {list(mpp.crop_size)}""")
cv2.destroyAllWindows()
