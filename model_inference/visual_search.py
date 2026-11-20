import numpy as np
import cv2
from onnx_inference import Model, create_mask
import faiss

from utils import build_index_from_files, nms_idx_2d, geographic_to_web_mercator


class VisualSearch:
    def __init__(self, model_path, dataset_root):
        self.model = Model(model_path)
        self.index_emb, self.index_coord, self.lats_lons = build_index_from_files(
            dataset_root
        )
        print(
            f"loaded: {len(self.lats_lons)}: square: {(len(self.lats_lons) / 4) ** 0.5}"
        )

    def search(self, img, mask=None, lat=None, lon=None, R=30_000, k=10):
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
        x_y = geographic_to_web_mercator(np.array([[lat, lon]]))
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        if mask is None:
            mask = create_mask(img)
        self.prev_mask = mask

        img = self.model.transform(img)
        self.prev_tv = self.model.int8Normalize.apply(img, mask)
        # query_emb = self.model.preprocess_apply(img)
        query_emb = self.model.apply(img, mask)
        # Ensure query is float32 and has correct shape
        query_emb = np.expand_dims(query_emb, axis=0)  # shape (1, 256)

        # Normalize the query vector as well
        faiss.normalize_L2(query_emb)

        query_2d = np.array(x_y, dtype="float32")
        # FAISS range_search needs squared radius
        lims, D, I = self.index_coord.range_search(query_2d, (R * 2) ** 2)

        # Extract IDs of points inside the radius
        ids_in_radius = I[lims[0] : lims[1]]

        if len(ids_in_radius) == 0:
            print("No points within the given radius.")
            return []

        # ========================================
        # 4. KNN on embeddings, only among those IDs
        # ========================================
        sel = faiss.IDSelectorArray(ids_in_radius)
        params = faiss.SearchParameters()
        params.sel = sel

        similarities, indices = self.index_emb.search(query_emb, k * 9, params=params)

        # Prepare results
        results = []
        for sim, idx in zip(similarities[0], indices[0]):
            if idx == -1:  # FAISS may return -1 if fewer than k vectors exist
                continue
            results.append(
                {
                    "lat": self.lats_lons[idx][0],
                    "lon": self.lats_lons[idx][1],
                    "similarity": float(
                        sim
                    ),  # cosine similarity (range [-1, 1], higher = more similar)
                }
            )
        res = list()
        for i, n in enumerate(results):
            res.append([n["lat"], n["lon"], n["similarity"]])
        res = sorted(res, key=lambda x: x[2], reverse=True)
        res = np.array(res)
        nms_idx = nms_idx_2d(res[:, :2], 2000, k)
        res = res[nms_idx].tolist()
        return res
