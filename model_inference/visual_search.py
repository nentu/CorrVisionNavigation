import cv2
import faiss
import numpy as np
from onnx_inference import EvaluationModel, Model, create_mask
from utils import build_index_from_files, geographic_to_local_meters, nms_idx_2d


class VisualSearch:
    """Visual search over a .calm almanac.

    Uses ``EvaluationModel`` (the new masked/CLAHE model) by default.  Pass
    ``legacy_model=True`` to keep the old ``Model`` pipeline.
    """

    def __init__(
        self,
        model_path,
        dataset_root,
        legacy_model=True,
        mask_color="black",
    ):
        self.legacy_model = legacy_model
        if legacy_model:
            self.model = Model(model_path)
        else:
            self.model = EvaluationModel(model_path, mask_color=mask_color)
        self.index_emb, self.index_coord, self.lats_lons = build_index_from_files(
            dataset_root
        )
        self.origin = np.asarray(self.lats_lons, dtype=np.float64).mean(axis=0)
        print(
            f"loaded: {len(self.lats_lons)}: square: {(len(self.lats_lons) / 4) ** 0.5}"
        )

    def search(
        self,
        img,
        mask=None,
        lat=None,
        lon=None,
        R=30_000,
        k=10,
        mask_color=None,
    ):
        """Search the index for the k nearest neighbors using cosine similarity.

        Args:
            img: Query BGR image.
            mask: Optional validity mask.  If omitted, the model derives it.
            lat: Query latitude.
            lon: Query longitude.
            R: Ground search radius in meters.
            k: Number of results to return.
            mask_color: Optional per-query mask override for EvaluationModel.

        Returns:
            List of [lat, lon, similarity] entries.
        """
        x_y = geographic_to_local_meters(
            np.array([[lat, lon]], dtype=np.float64),
            self.origin,
        )
        if self.legacy_model:
            img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
            if mask is None:
                mask = create_mask(img)
            self.prev_mask = mask
            img = self.model.transform(img)
            self.prev_tv = self.model.int8Normalize.apply(img, mask)
            query_emb = self.model.apply(img, mask)
        else:
            img, mask = self.model.preprocess(img, mask_color=mask_color, mask=mask)
            self.prev_mask = mask
            self.prev_tv = img
            query_emb = self.model.apply(img, mask)
        # Ensure query is float32 and has correct shape
        query_emb = np.expand_dims(query_emb, axis=0)  # shape (1, 256)

        # Normalize the query vector as well
        faiss.normalize_L2(query_emb)

        query_2d = np.array(x_y, dtype="float32")
        # FAISS range_search needs squared radius; R is ground meters.
        lims, _D, I = self.index_coord.range_search(query_2d, R**2)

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
        res = []
        for i, n in enumerate(results):
            res.append([n["lat"], n["lon"], n["similarity"]])
        res = sorted(res, key=lambda x: x[2], reverse=True)
        res = np.array(res)
        nms_idx = nms_idx_2d(res[:, :2], 2000, k)
        res = res[nms_idx].tolist()
        return res
