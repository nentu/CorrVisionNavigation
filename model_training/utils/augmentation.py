import numpy as np
import albumentations as A
import cv2


def get_value_ranges(start, stop, count, dtype=np.float32, r=None):
    if r is None:
        r = (abs(start - stop) / (count + 1)) * 0.1
    value_list = np.linspace(start, stop, count, dtype=dtype)
    return [(max(start, v - r), min(v + r, stop)) for v in value_list]


def oneof_aug(AugmentationClass, params_dict, p=0.5):
    # Extract parameter names and their value lists
    param_names = list(params_dict.keys())
    param_values = list(params_dict.values())

    # Generate all index combinations for given parameters
    index_grid = np.meshgrid(*[range(len(v)) for v in param_values])
    index_list = list(zip(*[i.flatten() for i in index_grid]))

    # Build all possible augmentations by mapping indices to values
    augmentations = []
    for indices in index_list:
        kwargs = {param_names[i]: param_values[i][idx] for i, idx in enumerate(indices)}
        augmentations.append(AugmentationClass(**kwargs))

    # Create OneOf with all augmentations
    return A.OneOf(augmentations, p=p)


def create_circular_kernel(size=30):
    center = (size // 2, size // 2)
    radius = size // 2
    Y, X = np.ogrid[:size, :size]
    dist_from_center = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2)
    mask = dist_from_center <= radius
    kernel = mask.astype(np.uint8)  # convert boolean mask to uint8 (0/1)
    return kernel


class Int8Normalize(A.ImageOnlyTransform):
    def __init__(self, p=1.0):
        self.max_val = 255
        self.mask_value = 0
        self.mask_kernel = create_circular_kernel(31)
        super().__init__(p)

    def create_mask(self, img):
        mask = np.uint8(img == self.mask_value)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.mask_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.mask_kernel)
        return mask == 1

    def apply(self, img, **params):
        mask = self.create_mask(img)
        std = img[~mask].std()
        mean = img[~mask].mean()
        img = (img - mean) / (std * 3)

        img = img * self.max_val / 2 + self.max_val / 2

        img = np.clip(img, 0, self.max_val)
        img[(~mask) & (img == self.mask_value)] = self.mask_value + 1
        img[mask] = self.mask_value
        img = np.uint8(img)
        return img
