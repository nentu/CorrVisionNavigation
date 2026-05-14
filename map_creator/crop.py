from dataclasses import dataclass
import numpy as np
import struct
from enum import Enum
from typing import List
from copy import deepcopy

QUANT_SCALE = 1.0 / 510.0  # 0.001997262006625533
QUANT_ZERO_POINT = 127.5  # 0.0061187744140625
QUANT_MIN = 0
QUANT_MAX = 255


class PointDescriptorType(Enum):
    e_ptdsc_type_none = 0
    e_ptdsc_type_sp0float = 10
    e_ptdsc_type_sp1uchar = 11


@dataclass
class Crop:
    lat: float
    lon: float
    alt: float
    meter_per_pix: float
    emb: np.ndarray


def quant_crop(crop: Crop, data_type: PointDescriptorType):
    if data_type == PointDescriptorType.e_ptdsc_type_none:
        return crop

    if data_type == PointDescriptorType.e_ptdsc_type_sp0float:
        if ((-1 <= crop.emb) & (crop.emb <= 1)).all():
            return crop
        result = deepcopy(crop)
        res_vec = QUANT_SCALE * (result.emb - QUANT_ZERO_POINT)
        # res_vec /= np.linalg.norm(res_vec)
        result.emb = res_vec.astype(np.float32)

    if data_type == PointDescriptorType.e_ptdsc_type_sp1uchar:
        if np.max(np.abs(crop.emb)) >= 1 or np.max(np.abs(crop.emb)) == 0:
            return crop
        # float -> uint8
        result = deepcopy(crop)

        Q = np.round(result.emb / QUANT_SCALE + QUANT_ZERO_POINT).astype(np.int32)
        result.emb = np.clip(Q, QUANT_MIN, QUANT_MAX).astype(np.uint8)
    return result


def dump_crops(
    minLat: float,
    minLon: float,
    maxLat: float,
    maxLon: float,
    crops: List[Crop],
    path: str,
    ptdsc_type: PointDescriptorType,
):
    """
    Dumps a list of Crop objects into a binary file similar to the C++ dump.

    Args:
        crops (List[Crop]): List of Crop objects.
        path (str): Output file path.
        ptdsc_type (int): Descriptor type (4 bytes).
    """
    if not crops:
        raise ValueError("Crop list is empty")

    lats = [c.lat for c in crops]
    lons = [c.lon for c in crops]
    emb_dim = crops[0].emb.size
    count_pts = len(crops)

    # Compute bounding box
    minLat, maxLat = min(lats), max(lats)
    minLon, maxLon = min(lons), max(lons)

    with open(path, "wb") as f:
        # Write bounding box: 4 doubles
        f.write(struct.pack("4d", minLat, minLon, maxLat, maxLon))

        # Write point descriptor type: 4 bytes integer
        f.write(struct.pack("I", ptdsc_type.value))

        # Write descriptor size (embedding vector size): size_t (8 bytes)
        f.write(struct.pack("Q", emb_dim))

        # Write count of points: size_t (8 bytes)
        f.write(struct.pack("Q", count_pts))

        # Write lat/lon/alt triples as doubles: 3 doubles per point
        for crop in crops:
            f.write(struct.pack("3d", crop.lat, crop.lon, crop.alt))

        # Write meterPerPix values as floats: 1 float per point
        for crop in crops:
            f.write(struct.pack("f", crop.meter_per_pix))

        # Write embeddings as floats per point (emb_dim floats each)
        for crop in crops:
            f.write(quant_crop(crop, ptdsc_type).emb.tobytes())


def load_crops(
    path: str, point_type: PointDescriptorType = None
) -> (List[Crop], PointDescriptorType, float, float, float, float):
    """
    Loads crops from a binary file, returning a list of Crop objects,
    the point descriptor type, and bounding box (minLat, minLon, maxLat, maxLon).

    Args:
        path (str): Path to the binary file.

    Returns:
        crops (List[Crop]): List of loaded Crop objects.
        ptdsc_type (PointDescriptorType): Descriptor type.
        minLat (float), minLon (float), maxLat (float), maxLon (float): Bounding box.
    """
    with open(path, "rb") as f:
        # Read bounding box: 4 doubles
        minLat, minLon, maxLat, maxLon = struct.unpack("4d", f.read(8 * 4))

        # Read point descriptor type: 4 bytes unsigned int
        (ptdsc_value,) = struct.unpack("I", f.read(4))
        ptdsc_type = PointDescriptorType(ptdsc_value)

        # Read embedding dimension: size_t (8 bytes)
        (emb_dim,) = struct.unpack("Q", f.read(8))
        # Read count of points: size_t (8 bytes)
        (count_pts,) = struct.unpack("Q", f.read(8))

        crops = [Crop(0, 0, 0, 0.0, None) for i in range(count_pts)]

        # Read lat/lon/alt triples: 3 doubles per point
        for i in range(count_pts):
            lat, lon, alt = struct.unpack("3d", f.read(3 * 8))
            crops[i].lat = lat
            crops[i].lon = lon
            crops[i].alt = alt

        for i in range(count_pts):
            # Read meterPerPix: 1 float per point
            meter_per_pix = struct.unpack("f", f.read(4))[0]
            crops[i].meter_per_pix = meter_per_pix

        # Read embeddings
        for i in range(count_pts):
            size = 0
            dtype = None
            if ptdsc_type == PointDescriptorType.e_ptdsc_type_sp1uchar:
                size = emb_dim
                dtype = np.uint8
            else:
                size = 4 * emb_dim
                dtype = np.float32
            crops[i].emb = np.frombuffer(f.read(size), dtype=dtype)
            if point_type:
                crops[i] = quant_crop(crops[i], point_type)
    return crops, ptdsc_type, minLat, minLon, maxLat, maxLon


if __name__ == "__main__":
    name = "lenobl_3-9.calm"
    crops, ptdsc_type, minLat, minLon, maxLat, maxLon = load_crops("./res_fast/" + name)
    assert ptdsc_type == PointDescriptorType.e_ptdsc_type_sp0float
    dump_crops(
        minLat,
        minLon,
        maxLat,
        maxLon,
        crops,
        "./tmp/" + name,
        PointDescriptorType.e_ptdsc_type_sp1uchar,
    )

    q_crops, q_ptdsc_type, q_minLat, q_minLon, q_maxLat, q_maxLon = load_crops(
        "./tmp/" + name, PointDescriptorType.e_ptdsc_type_sp0float
    )
    assert q_ptdsc_type == PointDescriptorType.e_ptdsc_type_sp1uchar
    assert q_minLat == minLat
    assert q_minLon == minLon
    assert q_maxLat == maxLat
    assert q_maxLon == maxLon

    assert len(crops) == len(q_crops)

    for i in range(len(crops)):
        assert crops[i].lat == q_crops[i].lat
        assert crops[i].lon == q_crops[i].lon

    corr_list = list()
    for i in range(len(crops)):
        # print(np.linalg.norm(q_crops[i].emb))
        q_crop = q_crops[i]
        q_crop = quant_crop(q_crop, q_ptdsc_type)
        assert abs(np.linalg.norm(q_crops[i].emb) - 1) < 1e-2
        corr_list.append(crops[i].emb.dot(q_crops[i].emb))
    corr_list = np.array(corr_list)
    assert abs(np.min(corr_list) - 1) < 1e-2, np.min(corr_list)
    print("Test passed!", np.min(corr_list))
