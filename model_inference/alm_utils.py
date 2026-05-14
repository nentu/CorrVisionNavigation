import cv2
import numpy as np



def create_circular_kernel(size=30):
    center = (size // 2, size // 2)
    radius = size // 2
    Y, X = np.ogrid[:size, :size]
    dist_from_center = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2)
    mask = dist_from_center <= radius
    kernel = mask.astype(np.uint8)  # convert boolean mask to uint8 (0/1)
    return kernel


class Int8Normalize:
    def __init__(self):
        self.max_val = 255
        self.mask_value = 0
        self.mask_kernel = create_circular_kernel(31)

    def create_mask(self, img):
        mask = np.uint8((np.max(img, 2) - np.min(img, 2)) < 10)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.mask_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.mask_kernel)
        return mask == 1

    def apply(self, img, val_mask=None, **params):
        if val_mask is None:
            val_mask = self.create_mask(img)
        std = img[val_mask].std()
        mean = img[val_mask].mean()
        std = max(std, 1e-10)
        img = (img - mean) / (std * 3)

        img = img * self.max_val / 2 + self.max_val / 2

        img = np.clip(img, 1, self.max_val)
        img = np.uint8(img)
        return img
