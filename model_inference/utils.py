import os
import numpy as np
import faiss
from crop import load_crops, PointDescriptorType
from scipy.spatial import cKDTree
from tqdm import tqdm

def build_index_from_files(root, step=1):
    """
    Reads files, extracts (lat, lon, emb) triplets, normalizes the embeddings,
    and builds a FAISS index using inner product (cosine similarity).

    Args:
        root (str): Directory containing the files.
        step (int): Sampling step to reduce data.

    Returns:
        index (faiss.Index): Trained FAISS index (IndexFlatIP).
        lats (list of float): Latitudes aligned with index entries.
        lons (list of float): Longitudes aligned with index entries.
    """
    res = []
    for fname in tqdm(os.listdir(root), desc="Reading map"):
        crop = load_crops(os.path.join(root, fname), PointDescriptorType.e_ptdsc_type_sp0float)[0]
        coords = [[item.lat, item.lon, item.emb] for item in crop[::step]]
        res += coords

    # Separate embeddings and coordinates
    embeddings = []
    lats = []
    lons = []
    for lat, lon, emb in res:
        lats.append(lat)
        lons.append(lon)
        embeddings.append(emb)

    # Convert to numpy array (FAISS requires float32)
    embeddings = np.array(embeddings, dtype=np.float32)
    lats_lons = np.array(list(zip(lats, lons)))
    x_y = geographic_to_web_mercator(lats_lons)


    # --- Normalize embeddings to unit length for cosine similarity ---
    faiss.normalize_L2(embeddings)  # in-place L2 normalization

    # Build index using inner product (cosine similarity on normalized vectors)
    dimension = embeddings.shape[1]  # should be 256
    index_emb = faiss.IndexFlatIP(dimension)
    index_emb.add(embeddings)

    # Coordinate index (2‑dim L2) – order must match embeddings!
    index_coords = faiss.IndexFlatL2(2)
    index_coords.add(x_y)

    return index_emb, index_coords, lats_lons


def center_crop(img, k):
    assert 0 <= k < 1
    k /= 2
    h, w = img.shape[:2]
    x_shift = int(w * k)
    y_shift = int(h * k)
    return img[y_shift : h - y_shift, x_shift : w - x_shift]


def geographic_to_web_mercator(lat_lon):
    """
    Converts geographic coordinates (longitude, latitude in degrees)
    to Web Mercator coordinates (x, y in meters).
    """

    # Earth radius in meters for the Web Mercator projection
    R = 6378137.0
    lat = lat_lon[:, 0]
    lon = lat_lon[:, 1]
    # Convert degrees to radians
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)

    # Mercator projection formulas
    x = R * lon_rad
    y = R * np.log(np.tan(np.pi / 4 + lat_rad / 2))

    return np.concatenate([x[..., np.newaxis], y[..., np.newaxis]], 1)


def nms_idx_2d(points, radius, max_cnt):
    """
    Perform non‑maximum suppression on a list of 2D points.

    Parameters
    ----------
    points : array-like of shape (N, 2)
        List or numpy array of (x, y) coordinates.
    radius : float
        Suppression radius. Points closer than this distance are considered
        duplicates and are removed.
    max_cnt:
        res max size

    Returns
    -------
    list of [x, y]
        Filtered points with the property that the distance between any two
        kept points is greater than `radius`.

    Notes
    -----
    The algorithm is greedy and order‑dependent. Points are processed in the
    order they appear. For best results with scores, sort the input by score
    descending before calling this function.
    """
    points = np.asarray(points)
    points = geographic_to_web_mercator(points)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must be an array of shape (N, 2)")
    if len(points) == 0:
        return []

    n = len(points)
    keep = np.ones(n, dtype=bool)

    # Build a KD‑tree for fast radius queries
    tree = cKDTree(points)
    id_list = list()
    for i in range(n):
        if keep[i]:
            # Find all points within radius of point i
            neighbors = tree.query_ball_point(points[i], radius)
            # Suppress all neighbors (including i itself)
            keep[neighbors] = False
            # Re‑enable the current point
            keep[i] = True
            id_list.append(i)

            if len(id_list) >= max_cnt:
                break

    return id_list
