import cv2
import numpy as np
from albumentations.core.transforms_interface import ImageOnlyTransform


# size - array size, returnes
# random array (-1, 1)
def randS(size):
    return 2 * np.random.random(size) - 1
    # return 2 * np.random.choice([0, 1], size=size) - 1


class TvLikeAug:
    # heightRange ->(minH(m), maxH(m));
    # size -> image size in metrers
    # incAngle -> pitch/roll noise(deg)
    # yawAngle -> yaw noise (deg)
    # maxShift -> maximum shift in meters
    # sizeIn  -> one int  input image size
    # sizeOut -> one int output image size
    def __init__(self, size, height, sizeIn, sizeOut):
        self.height = height
        self.size = size
        self.sizeIn = sizeIn
        self.sizeOut = sizeOut

    def yawPitchRollToRotation(self, yaw, pitch, roll):
        K = (yaw / 180.0) * np.pi
        psi = (pitch / 180.0) * np.pi
        teta = (roll / 180.0) * np.pi
        r = np.zeros([3, 3])
        r[0, 0] = np.cos(K) * np.cos(teta) + np.sin(K) * np.sin(psi) * np.sin(teta)
        r[0, 1] = np.sin(K) * np.cos(psi)
        r[0, 2] = np.cos(K) * np.sin(teta) - np.sin(K) * np.sin(psi) * np.cos(teta)
        r[1, 0] = -np.sin(K) * np.cos(teta) + np.cos(K) * np.sin(psi) * np.sin(teta)
        r[1, 1] = np.cos(K) * np.cos(psi)
        r[1, 2] = -np.sin(K) * np.sin(teta) - np.cos(K) * np.sin(psi) * np.cos(teta)
        r[2, 0] = -np.cos(psi) * np.sin(teta)
        r[2, 1] = np.sin(psi)
        r[2, 2] = np.cos(psi) * np.cos(teta)
        return r

    def sample(
        self,
        img,
        shift_scale_x,
        shift_scale_y,
        yaw_diff,
        roll_diff,
        pitch_diff,
        scaleRat,
    ):
        maxShift = self.size * np.array([shift_scale_x, shift_scale_y]) / 2 / 2

        scaleRat = 1 / 2 + scaleRat
        incr = np.array([roll_diff, pitch_diff])
        yawAngle = yaw_diff
        deltaShiftIn = (maxShift / self.size) * self.sizeOut

        scale = self.size / (2 * self.height)
        Fk = scale * self.sizeOut / 2
        FkOut = Fk
        ShitInx = self.sizeIn / 2

        ShitOutB = self.sizeOut / 2
        kIn = np.array(
            [
                Fk * scaleRat,
                0,
                ShitInx + deltaShiftIn[0],
                0,
                Fk * scaleRat,
                ShitInx + deltaShiftIn[1],
                0,
                0,
                1,
            ]
        ).reshape(3, 3)
        kOut = np.array([FkOut, 0, ShitOutB, 0, FkOut, ShitOutB, 0, 0, 1]).reshape(3, 3)
        toTv = np.array([1.0, 0.0, 0, 0.0, -1, 0, 0, 0, -1]).reshape(3, 3)
        rot = self.yawPitchRollToRotation(yawAngle, incr[0], incr[1])
        homo = kOut @ toTv @ rot @ np.transpose(toTv) @ np.linalg.inv(kIn)

        res = cv2.warpPerspective(
            img,
            homo,
            [self.sizeOut, self.sizeOut],
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        return res, (scaleRat, incr, yawAngle, deltaShiftIn / self.sizeOut * self.size)


class TvLikeAlbWrapper(ImageOnlyTransform):
    def __init__(
        self,
        shift_scale_range=(-1 / 2, 1 / 2),
        yaw_diff_range=(-20.0, 20.0),
        roll_pitch_diff_range=(-2, 2),
        scaleRat_range=(0, 1e-2),
        p=1.0,
    ):
        super().__init__(p=p)
        size = 6000.0
        self.aug = TvLikeAug(
            size=size,
            height=size / 2,
            sizeIn=224 * 2,
            sizeOut=224 * 2,
        )
        self.shift_scale_range = shift_scale_range
        self.yaw_diff_range = yaw_diff_range
        self.roll_pitch_diff_range = roll_pitch_diff_range
        self.scaleRat_range = scaleRat_range

    def apply(
        self,
        image,
        shift_scale_x,
        shift_scale_y,
        yaw_diff,
        roll_diff,
        pitch_diff,
        scaleRat,
        **params,
    ):
        out, _ = self.aug.sample(
            image,
            shift_scale_x=shift_scale_x,
            shift_scale_y=shift_scale_y,
            yaw_diff=yaw_diff,
            roll_diff=roll_diff,
            pitch_diff=pitch_diff,
            scaleRat=scaleRat,
        )
        out = cv2.resize(out, (224, 224), interpolation=cv2.INTER_AREA)
        return out  # [::2, ::2, :]

    def get_params(self):
        shift_scale_x = self.py_random.uniform(*self.shift_scale_range)
        shift_scale_y = self.py_random.uniform(*self.shift_scale_range)
        yaw_diff = self.py_random.uniform(*self.yaw_diff_range)
        roll_diff = self.py_random.uniform(*self.roll_pitch_diff_range)
        pitch_diff = self.py_random.uniform(*self.roll_pitch_diff_range)
        scaleRat = self.py_random.uniform(*self.scaleRat_range)
        return {
            "shift_scale_x": shift_scale_x,
            "shift_scale_y": shift_scale_y,
            "yaw_diff": yaw_diff,
            "roll_diff": roll_diff,
            "pitch_diff": pitch_diff,
            "scaleRat": scaleRat,
        }


# Usage example:
if __name__ == "__main__":
    alb_wrapper = TvLikeAlbWrapper()

    img = cv2.imread(
        "/home/artem/Documents/relocation/dataset/Michigan_dataset/area_18/coverage_2_2/1_1.jpg"
    )
    res = cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA)
    cv2.imshow("org", res)
    prev = res
    while True:
        out = alb_wrapper(image=img)["image"]
        res = cv2.resize(out, (640, 640), interpolation=cv2.INTER_AREA)
        cv2.imshow("tvvv", np.concatenate([res, prev], axis=1))
        prev = res.copy()
        if (res == (255, 0, 0)).sum() / (res == (255, 0, 0)).size > 1e-3:
            # print(f" {scaleRat_out=}, {incr=}, {yawAngle=}, {deltaShiftIn=}")
            k = cv2.waitKey(0)
        else:
            k = cv2.waitKey(0)
        if k == ord("q"):
            break


# Check shift zone:
if __name__ == "__main__2":
    alb_wrapper = TvLikeAlbWrapper()

    img = cv2.imread(
        "/home/artem/Documents/relocation/dataset/Michigan_dataset/area_18/coverage_2_2/1_1.jpg"
    )
    img = img * 0 + 255
    cv2.circle(img, (224, 224), 2, (0, 255, 0), -1)
    res = cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA)
    cv2.imshow("org", res)
    all_out = np.zeros(res.shape)
    prev = res
    while True:
        out, (scaleRat_out, incr, yawAngle, deltaShiftIn) = alb_wrapper(image=img)
        res = cv2.resize(out, (640, 640), interpolation=cv2.INTER_AREA)
        all_out = np.clip(0, 255, all_out + (255 - res))
        cv2.imshow("tvvv", np.concatenate([res, prev, all_out], axis=1))
        prev = res.copy()
        if False(res == (255, 0, 0)).sum() / (res == (255, 0, 0)).size > 1e-3:
            print(f" {scaleRat_out=}, {incr=}, {yawAngle=}, {deltaShiftIn=}")
            k = cv2.waitKey(0)
        else:
            k = cv2.waitKey(1)
        if k == ord("q"):
            break
