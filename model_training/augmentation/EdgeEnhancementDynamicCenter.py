from typing import Union, Tuple

from albumentations.core.transforms_interface import ImageOnlyTransform
import cv2
import numpy as np


class EdgeEnhancementDynamicCenter(ImageOnlyTransform):
    def __init__(
        self,
        center_val: Union[float, Tuple[float, float]] = 9.0,
        alpha: Union[float, Tuple[float, float]] = (0.3, 0.7),
        p: float = 1.0,
    ):
        """
        Args:
            center_val (float or tuple of float): Fixed center kernel value or range (min, max) for random sampling.
            alpha (float or tuple of float): Fixed alpha or range (min, max) for random blending coefficient.
            p (float): Probability of applying the transform.
        """
        super().__init__(p)

        # Kernel template with center placeholder
        self.base_kernel = np.array(
            [[-1, -1, -1], [-1, 0, -1], [-1, -1, -1]], dtype=np.float32
        )

        # Store center_val range or fixed value
        if isinstance(center_val, (float, int)):
            self.center_val_range = (float(center_val), float(center_val))
        else:
            self.center_val_range = center_val

        # Store alpha range or fixed value
        if isinstance(alpha, (float, int)):
            self.alpha_range = (float(alpha), float(alpha))
        else:
            self.alpha_range = alpha

    def get_params(self):
        # Randomly sample center_val and alpha from their ranges
        center_val = np.random.uniform(*self.center_val_range)
        alpha = np.random.uniform(*self.alpha_range)
        return {"center_val": center_val, "alpha": alpha}

    def apply(
        self, img: np.ndarray, center_val: float = 10.0, alpha: float = 0.5, **params
    ):
        # Construct kernel with dynamic center value
        kernel = self.base_kernel.copy()
        kernel[1, 1] = center_val

        # Apply convolution to get enhanced image
        enhanced_img = cv2.filter2D(img, ddepth=-1, kernel=kernel)
        enhanced_img = np.clip(enhanced_img, 0, 255).astype(img.dtype)

        # Blend original and enhanced images using alpha
        blended = ((1 - alpha) * img + alpha * enhanced_img).astype(np.float32)
        blended = np.clip(blended, 0, 255).astype(img.dtype)

        return blended
