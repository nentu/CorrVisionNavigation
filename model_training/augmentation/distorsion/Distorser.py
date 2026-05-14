import cv2
import numpy as np
from scipy.spatial import KDTree
from tqdm import tqdm

@DeprecationWarning
def get_map_inverse(mapx, mapy, h, w, need_tqdm):
    # Flatten X and Y into a list of 2D points
    points = np.column_stack((mapx.ravel(), mapy.ravel()))
    tree = KDTree(points)

    mapx_inv = np.zeros((h, w), dtype=np.float32)
    mapy_inv = np.zeros((h, w), dtype=np.float32)

    for y in tqdm(range(h), disable=not need_tqdm):
        for x in range(w):
            # Query KDTree for nearest neighbors (adjust k as needed)
            distances, indices = tree.query([x, y], k=3)

            idx = indices[np.argmin(distances)]
            mapx_inv[y, x] = idx % mapx.shape[1]  # Original column index
            mapy_inv[y, x] = idx // mapy.shape[1]  # Original row index

    return mapx_inv, mapy_inv

@DeprecationWarning
class Distorser:
    camera_matrix: np.array
    dist_coefs: np.array
    mapx_dist: np.array
    mapy_dist: np.array
    mapx_undist: np.array
    mapy_undist: np.array

    def __init__(self, camera_matrix, dist_coefs, w, h, need_tqdm=False):
        self.camera_matrix = camera_matrix
        self.dist_coefs = dist_coefs
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(
            camera_matrix, dist_coefs, (w, h), 1, (w, h)
        )
        self.mapx_undist, self.mapt_undist = cv2.initUndistortRectifyMap(
            camera_matrix, dist_coefs, None, newcameramtx, (w, h), 5
        )
        self.mapx_dist, self.mapy_dist = get_map_inverse(
            self.mapx_undist, self.mapy_undist, h, w, need_tqdm
        )

    def distort(self, img):
        return cv2.remap(img, self.mapx_dist, self.mapy_dist, cv2.INTER_LINEAR)

    def undistort(self, img):
        return cv2.remap(img, self.mapx_undist, self.mapy_undist, cv2.INTER_LINEAR)

