# test_calc.py
import unittest
import os

import cv2
import numpy as np
from parameterized import parameterized

import mapmerger_utils
from MapImgJson import MapJpgJson

np.set_printoptions(formatter={"float": "{:.5f}".format})

sift = cv2.SIFT_create()
bf = cv2.BFMatcher()


def find_img2img_homography(img1, img2):
    # Detect keypoints and compute descriptors for both images
    kp1, des1 = sift.detectAndCompute(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = sift.detectAndCompute(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY), None)
    matches = bf.knnMatch(des1, des2, k=2)

    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:  # Lowe's ratio test
            good_matches.append(m)

    # Extract matching points for homography
    MIN_MATCH_COUNT = 10
    H = None
    if len(good_matches) > MIN_MATCH_COUNT:
        # Source points (img1) and destination points (img2)
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(
            -1, 1, 2
        )
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(
            -1, 1, 2
        )

        # Calculate homography matrix H (maps img1 -> img2)
        H, mask = cv2.findHomography(
            src_pts, dst_pts, cv2.RANSAC, ransacReprojThreshold=5.0
        )
    return H, len(good_matches)


class TestCalc(unittest.TestCase):
    def setUp(self):
        self.mm_jpg = MapJpgJson("./test_data/test_map/")
        return super().setUp()

    def compare_mtx(self, mtx_true, mtx_pred, msg=None, delta=0.01):
        zero_mask = np.abs(mtx_true - 0) > 1e-8
        diff_mtx = mtx_pred.copy()
        diff_mtx[zero_mask] = np.abs(
            mtx_true[zero_mask] - mtx_pred[zero_mask]
        ) / np.abs(mtx_true[zero_mask])
        if msg is None:
            msg = f"\n{mtx_true=}\n{mtx_pred=}\n{diff_mtx=}"
        self.assertLess(diff_mtx.max(), delta, msg)

    @parameterized.expand(
        [
            (59.945345, 30.304346, 59.835553, 30.094743, 16_900),
            (59.742675, 29.290197, 59.743035, 29.236928, 3_000),
            (59.749602, 29.321118, 59.783626, 29.238465, 6_000),
            (53.218669, 50.072442, 53.198123, 50.101481, 3_000),
            (63.968070, 95.565122, 64.014064, 95.443809, 7_840),
            (45.104464, 33.558651, 45.074348, 33.578232, 3_680),
        ]
    )
    def test_point_dist(self, lat1, lon1, lat2, lon2, dist):
        x_dist, y_dist = mapmerger_utils.get_dist((lat1, lon1), (lat2, lon2))
        self.assertAlmostEqual(
            np.linalg.norm([x_dist, y_dist]), dist, delta=dist * 0.005
        )

    def test_shift_point(self):
        for _ in range(100):
            lat = np.random.uniform(-180, 180)  # (-180, 180) (-30, 70)
            lon = np.random.uniform(-30, 70)  # (-180, 180) (-30, 70)
            x_shift = np.random.randint(-10_000, 10_000)
            y_shift = np.random.randint(-10_000, 10_000)
            try:
                sh_lat, sh_lon = mapmerger_utils.shift_point(
                    (lat, lon), (x_shift, y_shift)
                )
            except Exception:
                continue
            x_dist, y_dist = mapmerger_utils.get_dist((lat, lon), (sh_lat, sh_lon))
            self.assertAlmostEqual(abs(x_shift), x_dist, delta=abs(x_shift) * 0.005)
            self.assertAlmostEqual(abs(y_shift), y_dist, delta=abs(y_shift) * 0.005)

    @parameterized.expand(
        [
            (0, 0, 1, 1, "Ident"),
            (10, 0, 1, 1, "Shift_x"),
            (-10, 0, 1, 1, "-Shift_x"),
            (0, 10, 1, 1, "Shift_y"),
            (0, -10, 1, 1, "-Shift_y"),
            (0, 0, 10, 1, "Scale_x"),
            (0, 0, 1 / 10, 1, "1/Scale_x"),
            (0, 0, 1, 10, "Scale_y"),
            (0, 0, 1, 1 / 10, "1/Scale_y"),
            (20, 0, 5, 1, "Scale_shift_x"),
            (-20, 0, 1 / 5, 1, "Scale_shift_x"),
            (1, 20, 1, 5, "Scale_shift_y"),
            (1, -20, 1, 1 / 5, "Scale_shift_y"),
            (1, 2, 3, 4, "Full"),
            (234, -4320, 542, 1 / 4534, "Full"),
        ]
    )
    def test_aoi_matrix_scale_shift(self, shift_x, shift_y, scale_x, scale_y, name):
        w, h = np.random.randint(10, 10_000, 2)
        true_mtx = np.array(
            [
                [scale_x, 0, scale_x * shift_x],
                [0, scale_y, scale_y * shift_y],
                [0, 0, 1],
            ]
        )
        shift_y = -shift_y
        shift_x = -shift_x
        scale_x = 1 / scale_x
        scale_y = 1 / scale_y

        pred_mtx = mapmerger_utils.get_aoi_matrix(
            (shift_x, shift_y),
            (shift_x + w * scale_x, shift_y),
            (shift_x + w * scale_x, shift_y + h * scale_y),
            (shift_x, shift_y + h * scale_y),
            w,
            h,
        )
        self.compare_mtx(
            true_mtx, pred_mtx, name + f": {w=}, {h=}, {true_mtx=}, {pred_mtx=}"
        )

    @parameterized.expand(
        [
            # Rotation cases
            (0, 0, 1, 1, 30, "Rot30"),
            (0, 0, 1, 1, -30, "Rot-30"),
            (10, 0, 1, 1, 45, "ShiftRot45"),
            (0, 10, 2, 3, 60, "ScaleShiftRot60"),
            (5, -5, 0.5, 2, 120, "FullRot120"),
        ]
    )
    def test_aoi_matrix_scale_shift_rot(
        self, shift_x, shift_y, scale_x, scale_y, angle_deg, name
    ):
        w, h = np.random.randint(10, 10_000, 2)
        theta = np.radians(angle_deg)

        F = np.array(
            [
                [scale_x * np.cos(theta), -scale_y * np.sin(theta), scale_x * shift_x],
                [scale_x * np.sin(theta), scale_y * np.cos(theta), scale_y * shift_y],
                [0, 0, 1],
            ]
        )

        # Inverse of F – used to generate the quadrilateral from the rectangle.
        F_inv = np.linalg.inv(F)

        # Four corners of the rectangle in order:
        # top‑left, top‑right, bottom‑right, bottom‑left.
        rect_corners = [(0, 0), (w, 0), (w, h), (0, h)]

        # Transform them by F_inv to obtain the quadrilateral.
        quad = []
        for x, y in rect_corners:
            p = F_inv @ [x, y, 1]
            quad.append((p[0], p[1]))

        pred_mtx = mapmerger_utils.get_aoi_matrix(
            quad[0], quad[1], quad[2], quad[3], w, h
        )

        self.compare_mtx(F, pred_mtx, name + f": {w=}, {h=}, {F=}, {pred_mtx=}")

    @parameterized.expand(
        [
            ((61.1628019049211, 27.6690030097961), 3000, 10),
            ((61.1628019049211, 28.0721926689148), 3000, 2),
            ((61.3526282208038, 27.6690030097961), 6000, 10),
            ((60.9718264451047, 28.0721926689148), 1000, 10),
        ]
    )
    def test_result_size(self, center, size, mpp):
        img, mtx = self.mm_jpg.get_crop_by_center(center, size, mpp)

        h, w = img.shape[:2]
        self.assertAlmostEqual(h, size / mpp, delta=size / mpp * 0.01)
        self.assertAlmostEqual(w, size / mpp, delta=size / mpp * 0.01)

    @parameterized.expand(
        [
            ((61.1628019049211, 27.6690030097961), 0, 1, 0, 1, "2 images (1-2 upper)"),
            ((61.1628019049211, 28.0721926689148), 1, 0, 1, 0, "2 images (1-1 lower)"),
            ((61.3526282208038, 27.6690030097961), 0, 0, 0, 1, "corner (1-1 upper)"),
            ((60.9718264451047, 28.0721926689148), 1, 0, 0, 0, "corner (1-2 lower)"),
        ]
    )
    def test_mm_merge2imgs_corners(
        self, center, left_up, right_up, right_bottom, left_bottom, name
    ):

        size = 3_000
        mpp = 10
        img, mtx = self.mm_jpg.get_crop_by_center(center, size, mpp)
        pred_mask = (img.max(2) - img.min(2)) < 10

        h, w = img.shape[:2]

        area = w * h
        true_mask = np.zeros((h, w))

        true_mask[: h // 2, : w // 2] = left_up
        true_mask[h // 2 :, : w // 2] = right_bottom
        true_mask[h // 2 :, w // 2 :] = left_bottom
        true_mask[: h // 2, w // 2 :] = right_up

        self.assertLess(
            (true_mask != pred_mask).sum() / area,
            0.01,
            f"\n{name=}\n{pred_mask=}\n{true_mask=}",
        )

    @parameterized.expand(
        [
            (61.209781, 27.956258, 3_000, 10, "img1.jpg"),
            (61.021534, 27.707431, 3_000, 10, "img2.jpg"),
            (61.128785, 27.744296, 3_000, 10, "img3.jpg"),
            (61.194191, 27.698770, 3_000, 10, "img4.jpg"),
        ]
    )
    def test_img(self, lat, lon, size, mpp, img_name):
        pred_img, mtx = self.mm_jpg.get_crop_by_center((lat, lon), size, mpp)

        true_img = cv2.imread(os.path.join(".", "test_data", img_name))
        true_img = cv2.resize(
            true_img, pred_img.shape[:2][::-1], interpolation=cv2.INTER_AREA
        )
        homo, point_cnt = find_img2img_homography(pred_img, true_img)
        self.assertIsNotNone(homo, f"{point_cnt=}")
        true_mtx = np.eye(3, 3)

        msg = f"\n{true_mtx=}\n{homo=}\n"
        true_mtx[0, 2] += true_img.shape[0] * 10
        true_mtx[1, 2] += true_img.shape[1] * 10

        pred_mtx = homo
        pred_mtx[0, 2] += pred_img.shape[0] * 10
        pred_mtx[1, 2] += pred_img.shape[1] * 10

        self.compare_mtx(true_mtx, pred_mtx, delta=0.05, msg=msg)
        self.assertGreater(point_cnt, 50)


if __name__ == "__main__":
    # unittest.main()
    import cv2

    mm = MapJpgJson("./test_data/test_map/")

    size = 50_000
    mpp = 100
    img, mtx = mm.get_crop_by_center((61.1628019049211, 28.0721926689148), size, mpp)
    cv2.imwrite("tnp.jpg", img)
    exit(0)

    # true_img = cv2.imread("./test_data/img1.jpg")
    # true_img = cv2.resize(true_img, img.shape[:2][::-1], interpolation=cv2.INTER_AREA)

    # # ... (load and convert images to grayscale as above for two images, img1 and img2) ...

    # sift = cv2.SIFT_create()

    # # Detect keypoints and compute descriptors for both images
    # kp1, des1 = sift.detectAndCompute(cv2.cvtColor(true_img, cv2.COLOR_BGR2GRAY), None)
    # kp2, des2 = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)

    # # Create a Brute-Force Matcher object
    # bf = cv2.BFMatcher()

    # # Match descriptors (use knnMatch for better filtering)
    # matches = bf.knnMatch(des1, des2, k=2)

    # good_matches = []
    # for m, n in matches:
    #     if m.distance < 0.75 * n.distance:  # Lowe's ratio test
    #         good_matches.append(m)

    # # Extract matching points for homography
    # MIN_MATCH_COUNT = 10
    # if len(good_matches) > MIN_MATCH_COUNT:
    #     # Source points (img1) and destination points (img2)
    #     src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(
    #         -1, 1, 2
    #     )
    #     dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(
    #         -1, 1, 2
    #     )

    #     # Calculate homography matrix H (maps img1 -> img2)
    #     H, mask = cv2.findHomography(
    #         src_pts, dst_pts, cv2.RANSAC, ransacReprojThreshold=5.0
    #     )

    # print(H)

    # # Draw the first 50 best matches
    # img_matches = cv2.drawMatches(
    #     img,
    #     kp1,
    #     true_img,
    #     kp2,
    #     [m for m, keep in zip(good_matches, mask.ravel()) if keep],
    #     None,
    #     matchColor=(0, 255, 0),  # Green for inliers
    #     singlePointColor=None,
    #     # flags=cv2.DrawMatchesFlags.NOT_DRAW_SINGLE_POINTS,
    # )
    img = cv2.imread(
        "/home/artem/Documents/relocation_modules/CNNAlmanac_send/mapmerger/test_data/test_map/lenobl_1-1.jpg"
    )
    cv2.imwrite("./test_data/img4.jpg", img[782:923, 5:149])
    cv2.namedWindow("res", cv2.WINDOW_NORMAL)
    # cv2.imshow("res", np.uint8((pred_mask) * 255))
    while True:
        cv2.imshow("res", img)
        if cv2.waitKey(0) == ord("q"):
            break
    cv2.destroyWindow("res")
