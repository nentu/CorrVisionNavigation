import os
import numpy as np
import faiss
from scipy.spatial import cKDTree
from search_utils import (
    geographic_to_web_mercator,
    nms_idx_2d,
    build_index_from_files,
    Model,
)


# ----------------------------------------------------------------------
# CropSearch class
# ----------------------------------------------------------------------
class CropSearch:
    """
    Fast geographic + embedding similarity search for crop images.
    """

    def __init__(self, root, search_radius, nms_radius, step=1):
        """
        Build the search index from crop files in `root`.

        Parameters
        ----------
        root : str
            Directory containing crop files.
        search_radius : float
            Default geographic radius (in meters) to use in searches.
        nms_radius : float
            Non‑maximum suppression radius (in meters) to enforce spatial diversity.
        step : int, optional
            Sampling step for points within each file.
        """
        self.search_radius = search_radius
        self.nms_radius = nms_radius

        # Load all points
        data = build_index_from_files(root)
        if not data:
            raise ValueError(f"No data found in {root}")

        lats, lons, embs = zip(*data)
        self.lats = np.array(lats, dtype=np.float32)
        self.lons = np.array(lons, dtype=np.float32)
        self.embs = np.array(embs, dtype=np.float32)

        # Normalize embeddings for cosine similarity (dot product = cosine)
        faiss.normalize_L2(self.embs)

        # Build spatial index (Web Mercator coordinates)
        coords = np.column_stack([self.lats, self.lons])
        self.web_mercator = geographic_to_web_mercator(coords)
        self.tree = cKDTree(self.web_mercator)

        # Build FAISS index for embeddings (used only for pre‑normalization, but kept for potential future use)
        D = self.embs.shape[1]
        self.faiss_index = faiss.IndexFlatIP(D)
        self.faiss_index.add(self.embs)

    def search(self, lat, lon, query_emb, n=20, radius=None):
        """
        Find the `n` crops closest to `query_emb` that lie within `radius` meters
        of the point (`lat`, `lon`). Applies NMS to ensure spatial diversity.

        Parameters
        ----------
        lat : float
            Latitude of the center point.
        lon : float
            Longitude of the center point.
        query_emb : np.ndarray
            Query embedding vector (1D, shape D). It will be normalized automatically.
        n : int, optional
            Maximum number of results to return (default 20).
        radius : float, optional
            Search radius in meters. If None, uses the radius set at construction.

        Returns
        -------
        list of dict
            Each dict contains: 'idx' (global index), 'lat', 'lon', 'score' (cosine similarity).
            Returned in descending order of similarity after NMS.
        """
        # Normalize query embedding
        query_emb = np.asarray(query_emb, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(query_emb)

        # Use provided radius or fall back to default
        effective_radius = radius if radius is not None else self.search_radius

        # Convert center to Web Mercator
        center_merc = geographic_to_web_mercator(np.array([[lat, lon]]))

        # Get indices of points within radius
        indices = self.tree.query_ball_point(center_merc[0], effective_radius)
        if not indices:
            return []

        # Filter embeddings and compute cosine similarities
        emb_subset = self.embs[indices]  # shape (k, D)
        scores = emb_subset @ query_emb.T  # shape (k, 1)
        scores = scores.flatten()

        # Sort indices by score descending
        sorted_local_indices = np.argsort(scores)[::-1]
        sorted_global_indices = np.array(indices)[sorted_local_indices]

        # Extract lat/lon for the sorted candidates
        candidate_lats = self.lats[sorted_global_indices]
        candidate_lons = self.lons[sorted_global_indices]
        points = np.column_stack([candidate_lats, candidate_lons])

        # Apply NMS to get up to n points with spatial diversity
        kept_local_indices = nms_idx_2d(points, self.nms_radius, n)

        # Build results
        results = []
        for local_idx in kept_local_indices:
            global_idx = sorted_global_indices[local_idx]
            results.append(
                {
                    "idx": int(global_idx),
                    "lat": float(self.lats[global_idx]),
                    "lon": float(self.lons[global_idx]),
                    "score": float(scores[sorted_local_indices[local_idx]]),
                }
            )
        return results


if __name__ == "0__main__":
    from crop import QUANT_SCALE, QUANT_ZERO_POINT, QUANT_MIN, QUANT_MAX
    import sys
    from tqdm import tqdm
    import cv2
    from pprint import pprint
    from plotly import express as px

    sys.path.append("../mapmerger/")
    from MapImgJson import MapJpgJson
    from mapmerger_utils import shift_point

    def quan_dequant(vec):
        Q = np.round(vec / QUANT_SCALE + QUANT_ZERO_POINT).astype(np.int32)
        vec = np.clip(Q, QUANT_MIN, QUANT_MAX).astype(np.uint8)
        res_vec = QUANT_SCALE * (vec - QUANT_ZERO_POINT)
        return res_vec.astype(np.float32)

    root = "/home/artem/Documents/relocation/data/begunizi/summer_mfk_view_2/tv/"
    # root = "/home/artem/Documents/relocation/data/begunizi/summer_14_2_view/tv/"
    print("Reading model")
    model = Model("/home/artem/data/workdir-2.0/sim_model_raw_mask_2_inputs.onnx")
    print("Reading map")
    mm = MapJpgJson("/home/artem/data/SatData/LenObl..GrayScale/")
    print("Finish loading")
    id = 1775
    img = cv2.imread(
        "/home/artem/Documents/relocation_modules/CNNAlmanac_send/tmp/img_00011.png"
    )
    lat, lon = map(
        float,
        open(root + f"{id}.txt", "r").readlines()[0][len("center: [") : -2].split(", "),
    )
    emb_cam = model.preprocess_apply(img)

    res = list()
    r = 0
    n = 1
    for x in tqdm(np.linspace(-r, r, n)):
        for y in np.linspace(-r, r, n):
            map_img, _ = mm.get_crop_by_center(
                shift_point([lat, lon], (x, y)), 3_000, 5
            )
            emb_map = quan_dequant(model.preprocess_apply(map_img))
            dist = np.dot(emb_map, emb_cam)
            res.append([x, y, dist])
    cv2.imshow("res", map_img)
    cv2.waitKey(0)
    px.scatter(res, 0, 1, 2).show(rendered="browser")


if __name__ == "__main__":
    import cv2
    from pprint import pprint
    from plotly import express as px

    root = "/home/artem/Documents/relocation/data/begunizi/summer_mfk_view_2/tv/"
    # root = "/home/artem/Documents/relocation/data/begunizi/summer_14_2_view/tv/"

    cs = CropSearch(
        "/home/artem/data/workdir-2.0/AlmanacGlob/res_len_obl/", 30_000, 1_000
    )
    model = Model("/home/artem/data/workdir-2.0/sim_model_raw_mask_2_inputs.onnx")

    print("Finish loading")
    id = 1775
    id = 5007
    img = cv2.imread(root + f"{id}.jpg")
    img = cv2.imread("/home/artem/Documents/rk.1_odometry/out/frame.jpg")
    lat, lon = map(
        float,
        open(root + f"{id}.txt", "r").readlines()[0][len("center: [") : -2].split(", "),
    )
    emb = model.preprocess_apply(img)

    import json

    with open(
        "/home/artem/Documents/relocation_modules/CNNAlmanac_send/tmp/corr_00011.json",
        "r",
    ) as f:
        emb_rk = json.load(f)["corr"]

    print(emb.dot(emb_rk))

    res = cs.search(lat, lon, emb_rk, 10)
    print(lat, lon)
    pprint(res)
    # cv2.imshow("res", img)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    res.append(
        {
            "idx": int(0),
            "lat": float(lat),
            "lon": float(lon),
            "score": float(1),
        }
    )
    px.scatter_map(res, "lat", "lon", "score", map_style="satellite").show(
        rendered="browser"
    )
