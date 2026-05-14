from dataclasses import dataclass
import numpy as np
import rasterio
from pyproj.aoi import AreaOfInterest
from pyproj.database import query_utm_crs_info
from pyproj import Transformer
from plotly import express as px
import os
import pickle
import logging
import sys

script_dir = os.path.dirname(__file__)
sys.path.append(script_dir)

mymodule_dir = os.path.join(script_dir, "..", "..", "utils")
sys.path.append(mymodule_dir)
from visual_utils import smallest_polygon_set, get_polygon

logger = logging.getLogger("Loader")

logging.basicConfig(filename="loader.log", level=logging.INFO)


@dataclass
class CropParams:
    crop_size: np.array
    crop_shift: np.array
    crop_n: np.array
    meters_per_pixel: int

    def get_size(self):
        return self.crop_size + self.crop_shift * (self.crop_n - 1)


def get_lb_ru(center, size):
    """
    Get left_botom, right_up from center, size
    """
    lat_lon_crs = rasterio.CRS.from_epsg(4326)
    web_mercator_crs_info = query_utm_crs_info(
        datum_name="WGS 84",
        area_of_interest=AreaOfInterest(
            west_lon_degree=center[1],
            south_lat_degree=center[0],
            east_lon_degree=center[1],
            north_lat_degree=center[0],
        ),
    )[0]

    web_mercator_crs = rasterio.CRS.from_epsg(web_mercator_crs_info.code)

    ll_wm_transform = Transformer.from_crs(lat_lon_crs, web_mercator_crs)
    wm_ll_transform = Transformer.from_crs(web_mercator_crs, lat_lon_crs)

    wm_center = ll_wm_transform.transform(*center)
    left_botom = wm_ll_transform.transform(
        wm_center[0] - size[0] / 2,
        wm_center[1] - size[1] / 2,
    )
    right_up = wm_ll_transform.transform(
        wm_center[0] + size[0] / 2,
        wm_center[1] + size[1] / 2,
    )

    return left_botom, right_up


def visual_areas(center_list, size, include_list=None, exclude_list=None):
    bbox_list = list()
    for i, center in enumerate(center_list):
        if (include_list is not None) and (i not in include_list):
            continue
        if (exclude_list is not None) and (i in exclude_list):
            continue
        (left, bottom), (right, up) = get_lb_ru(center, size)
        bbox = [bottom, left, up, right, center[-1]]
        bbox_list.append(bbox)

    display_list = list()
    for box in bbox_list:
        bottom, left, up, right, i = box
        display_list.append([up, left, i])
        display_list.append([up, right, i])
        display_list.append([bottom, right, i])
        display_list.append([bottom, left, i])
        display_list.append([up, left, i])

        fig = px.line_map(display_list, lat=1, lon=0, color=2)

    fig.show()


def get_x_y_grid(x_min, x_max, x_cnt, y_min, y_max, y_cnt):
    return list(
        zip(
            *[
                i.flatten()
                for i in np.meshgrid(
                    np.linspace(x_min, x_max, x_cnt), np.linspace(y_min, y_max, y_cnt)
                )
            ]
        )
    )


# -----------------------------------
def get_i_last(i, r, n):
    return r - i * (2 * r / n)


def generate_area_grid(center, r, xn, yn, except_list=list()):
    center_list = list()
    for i, (x, y) in enumerate(get_x_y_grid(-r, r, xn, -r, r, yn)):
        if i in except_list:
            continue
        center_list.append((center[0] + x, center[1] + y, i))
    return center_list


def get_all_items(catalog, center, size, **kargs):
    (left, bottom), (right, up) = get_lb_ru(center, size)
    bbox = [bottom, left, up, right]

    logger.info(f"Request catalog search for {center=}, {size=}")
    search = catalog.search(
        # collections=["sentinel-2-l2a"],
        collections=["naip"],
        bbox=bbox,
        query={"eo:cloud_cover": {"lt": 1}},
        **kargs,
    )
    full_items = search.item_collection()
    logger.info(f"Got catalog response: len={len(full_items)}")

    return full_items


def filter_by_month(full_items, month_list):
    selected_items = list()

    for item in full_items:
        year, month, day = list(
            map(int, item.properties["datetime"][: len("YYYY-MM-DD")].split("-"))
        )
        if month in month_list:
            selected_items.append(item)
    logger.info(f"Filter by month: len={len(full_items)}")

    return selected_items


def filter_by_cloud(full_items, cloud_value):
    selected_items = list()

    for item in full_items:
        if item.properties["eo:cloud_cover"] < cloud_value:
            selected_items.append(item)
    logger.info(f"Filter by cloud: len={len(full_items)}")

    return selected_items


def get_coverage_list(center, size, selected_items, max_count):
    (left, bottom), (right, up) = get_lb_ru(center, size)

    bbox = [bottom, left, up, right]
    polygone_list = {i: get_polygon(value) for i, value in enumerate(selected_items)}
    coverage_id_list = list()
    while max_count > 0:
        max_count -= 1
        poly_set = smallest_polygon_set(bbox, polygone_list)
        if poly_set is None:
            break
        id_list = sorted([i[0] for i in poly_set], reverse=True)
        coverage_id_list.append(id_list)

        # print(
        #     len(id_list)
        # )  # , [all_geopandas.iloc[i].datetime.split('-')[1] for i in id_list])
        for id in id_list:
            del polygone_list[id]
    logger.info(
        f"Found coverage set: len = {len(coverage_id_list)}, len list ={[len(i) for i in coverage_id_list]}"
    )

    return coverage_id_list


def get_href_list(full_image_func, selected_items, poly_set):
    covered_selected_items = [selected_items[i] for i in poly_set]
    href_list = [
        full_image_func[item.collection_id](item) for item in covered_selected_items
    ]
    return href_list


def create_folders(area_name, map_name, dataset_root="../dataset/"):
    area_root = dataset_root + area_name
    map_root = area_root + "_map/" + map_name + "/"
    dataset_root = area_root + "_dataset/" + map_name + "/"

    os.makedirs(map_root, exist_ok=True)
    logger.info(f"Create {map_root=}")

    os.makedirs(dataset_root, exist_ok=True)
    logger.info(f"Create {dataset_root=}")
    return map_root, dataset_root


def create_download_file(map_root, href_list):
    save_list = list()

    for href in href_list:
        save_list.append((href, href.split("/")[-1]))
    with open(os.path.join(map_root, "savelist"), "wb") as fp:  # Pickling
        pickle.dump(save_list, fp)

    with open(os.path.join(map_root, "savelist.txt"), "w") as fp:  # Pickling
        for href, _ in save_list:
            fp.write(href + "\n")
