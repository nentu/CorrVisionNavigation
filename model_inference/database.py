import os
import numpy as np
import faiss
from crop import load_crops
from infer.Model import Model
from scipy.spatial import cKDTree

# Assume load_crops is defined elsewhere, e.g.:
# from your_module import load_crops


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
    for fname in os.listdir(root):
        crop = load_crops(os.path.join(root, fname))[0]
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

    # --- Normalize embeddings to unit length for cosine similarity ---
    faiss.normalize_L2(embeddings)  # in-place L2 normalization

    # Build index using inner product (cosine similarity on normalized vectors)
    dimension = embeddings.shape[1]  # should be 256
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)  # add vectors to the index

    return index, lats, lons


class AlmanacCNN:
    def __init__(self, root):
        self.index, self.lats, self.lons = build_index_from_files(root)
        print(f"loaded: {len(self.lats)}: square: {(len(self.lats) / 4) ** 0.5}")

    def search(self, query_emb, k=10):
        """
        Searches the index for the k nearest neighbors using cosine similarity.

        Args:
            index (faiss.Index): The FAISS index (should be IndexFlatIP with normalized vectors).
            lats (list): Latitudes corresponding to index entries.
            lons (list): Longitudes corresponding to index entries.
            query_emb (np.ndarray): Query embedding, shape (256,).
            k (int): Number of nearest neighbors to return.

        Returns:
            list of dict: Each dict contains 'lat', 'lon', and 'similarity' (cosine similarity).
        """
        # Ensure query is float32 and has correct shape
        if isinstance(query_emb, list):
            query_emb = np.array(query_emb, dtype=np.float32)
        query_emb = np.expand_dims(query_emb, axis=0)  # shape (1, 256)

        # Normalize the query vector as well
        faiss.normalize_L2(query_emb)

        # Search: returns distances (inner products) and indices, sorted by decreasing inner product
        similarities, indices = self.index.search(query_emb, k)

        # Prepare results
        results = []
        for sim, idx in zip(similarities[0], indices[0]):
            if idx == -1:  # FAISS may return -1 if fewer than k vectors exist
                continue
            results.append(
                {
                    "lat": self.lats[idx],
                    "lon": self.lons[idx],
                    "similarity": float(
                        sim
                    ),  # cosine similarity (range [-1, 1], higher = more similar)
                }
            )
        return results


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
    print(points.shape)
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


# Example usage
if __name__ == "__main__":
    import cv2
    from plotly import express as px
    import sys
    from tqdm import tqdm


    # Build index from data in folder "data/" with step 1
    alm = AlmanacCNN("./res/")
    res = list()

    model = Model("/home/artem/data/workdir-2.0/sim_model_raw_mask_2_inputs.onnx")

    root = "/mnt/sd/0/"
    # img = cv2.imread(
    #     "/home/artem/Documents/relocation/data/begunizi/summer_14_2_view/tv/334.jpg"
    # )
    img = cv2.imread(root + "img.png")
    mask = cv2.imread(root + "msk.png", cv2.IMREAD_GRAYSCALE)
    img[mask < 100] = (0, 255, 0)
    cv2.imwrite("masked_img.jpg", img)
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC)

    query = model.apply([img])[0]

    # Search for the 10 most similar items by cosine similarity
    neighbors = alm.search(query, k=1000)

    # Print results
    for i, n in enumerate(neighbors):
        res.append([n["lat"], n["lon"], n["similarity"]])
    res = sorted(res, key=lambda x: x[2], reverse=True)
    res = np.array(res)
    print("Start nms: ", res.shape)
    nms_idx = nms_idx_2d(res[:, :2], 2000)
    res = res[nms_idx].tolist()
    res = [[lat, lon, i, f"{sim=}, {i=}"] for i, (lat, lon, sim) in enumerate(res)]
    px.scatter_map(res, 0, 1, 2, hover_name=3, map_style="satellite").show(
        rendered="browser"
    )
