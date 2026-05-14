import geopandas as gpd
import osmnx as ox
from pyproj import Transformer
import rasterio
import numpy as np
from plotly import express as px
from shapely.geometry import box
from shapely.ops import transform

lat_lon_crs = rasterio.CRS.from_epsg(4326)
web_mercator_crs = rasterio.CRS.from_epsg(3857)


ll_wm_transform = Transformer.from_crs(lat_lon_crs, web_mercator_crs)
wm_ll_transform = Transformer.from_crs(web_mercator_crs, lat_lon_crs)

sea_polygons = gpd.read_file(
    "/home/artem/Documents/relocation/data/water_polygon/simplified-water-polygons-split-3857",
)

lakes_polygons_level1 = gpd.read_file(
    "/home/artem/Documents/relocation/data/water_polygon/GLWD_level1/",
)

lakes_polygons_level2 = gpd.read_file(
    "/home/artem/Documents/relocation/data/water_polygon/GLWD_level2/",
)


def get_bbox(lat, lon, r):
    center = np.array(ll_wm_transform.transform(lat, lon))

    minx = center[0] - r
    maxx = center[0] + r
    miny = center[1] - r
    maxy = center[1] + r

    lminx, lminy = wm_ll_transform.transform(minx, miny)
    lmaxx, lmaxy = wm_ll_transform.transform(maxx, maxy)

    wm_bbox = box(minx, miny, maxx, maxy)
    ll_bbox = box(lminy, lminx, lmaxy, lmaxx)

    return wm_bbox, ll_bbox


def get_dataset_intersection(dataset, bbox):
    return dataset.geometry.intersection(bbox).union_all()

def _get_water_ratio_ll(lat, lon, size, need_polygon=False):
    wm_bbox, ll_bbox = get_bbox(lat, lon, size)

    sea_intersection = get_dataset_intersection(sea_polygons, wm_bbox)
    lake_lvl1_intersec = get_dataset_intersection(lakes_polygons_level1, ll_bbox)
    lake_lvl2_intersec = get_dataset_intersection(lakes_polygons_level2, ll_bbox)

    lake_intersec = lake_lvl1_intersec.union(lake_lvl2_intersec)
    lake_intersec = transform(
        lambda x, y: ll_wm_transform.transform(y, x), lake_intersec
    )

    water_polygon = sea_intersection.union(lake_intersec)

    if need_polygon:
        return water_polygon.area / wm_bbox.area, water_polygon
    return water_polygon.area / wm_bbox.area


class WaterRatioCounter:
    def __init__(self, reserved_k=100):
        self.big_bbox = None
        self.big_polygon = None
        self.reserved_k = reserved_k

    def get_water_ratio_ll(self, lat, lon, size, need_polygon=False):
        if self.big_bbox is None:
            self.big_bbox = get_bbox(lat, lon, size * self.reserved_k)[0]
            self.big_polygon = _get_water_ratio_ll(
                lat, lon, size * self.reserved_k, need_polygon=True
            )[1]

        cur_bbox = get_bbox(lat, lon, size)[0]

        if not (cur_bbox - self.big_bbox).is_empty:
            self.big_bbox = get_bbox(lat, lon, size * self.reserved_k)[0]
            self.big_polygon = _get_water_ratio_ll(
                lat, lon, size * self.reserved_k, need_polygon=True
            )[1]

        water_polygon = self.big_polygon.intersection(cur_bbox)

        if need_polygon:
            return water_polygon.area / cur_bbox.area, water_polygon
        return water_polygon.area / cur_bbox.area

    def get_water_ratio_wm(self, x, y, size, need_polygon=False):
        lat, lon = wm_ll_transform.transform(x, y)
        return self.get_water_ratio_ll(lat, lon, size, need_polygon)
