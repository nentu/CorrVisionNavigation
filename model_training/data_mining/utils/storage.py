from utils.mininig_utils import *


full_image_func = {
    "sentinel-2-l2a": lambda item: item.assets["visual"].href,
    "naip": lambda item: item.assets["image"].href.split('?')[0],
}

preview_image_func = {
    "sentinel-2-l2a": lambda item: item.assets["rendered_preview"].href,
    "naip": lambda item: item.assets["rendered_preview"].href,
}

mpp2 = CropParams(
    crop_size = np.array([3_000, 3_000]),
    crop_shift = np.array([3_000, 3_000]),
    crop_n = np.array([10, 10]),
    meters_per_pixel = 2,
)

mpp10 = CropParams(
    crop_size = np.array([3_000, 3_000]),
    crop_shift = np.array([1_000, 1_000]),
    crop_n = np.array([100, 100]),
    meters_per_pixel = 10,
)