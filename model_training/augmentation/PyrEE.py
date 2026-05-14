from typing import Union, Tuple

from albumentations.core.transforms_interface import ImageOnlyTransform
import cv2
import numpy as np


class EdgeEnhancementPyramid(ImageOnlyTransform):
    def __init__(
        self,
        scale_factor: Union[float, Tuple[float, float]] = 1,
        gamma: Union[float, Tuple[float, float]] = (0.3, 0.7),
        p: float = 1.0,
    ):
        """
        Args:
            center_val (float or tuple of float): Fixed center kernel value or range (min, max) for random sampling.
            alpha (float or tuple of float): Fixed alpha or range (min, max) for random blending coefficient.
            p (float): Probability of applying the transform.
        """
        super().__init__(p)

        # Store center_val range or fixed value
        if isinstance(scale_factor, (float, int)):
            self.scale_factor_range = (float(scale_factor), float(scale_factor))
        else:
            self.scale_factor_range = scale_factor

        # Store alpha range or fixed value
        if isinstance(gamma, (float, int)):
            self.gamma_range = (float(gamma), float(gamma))
        else:
            self.gamma_range = gamma

    def get_params(self):
        scale_factor = np.random.uniform(*self.scale_factor_range)
        gamma = np.random.uniform(*self.gamma_range)
        return {"scale_factor": scale_factor, "gamma": gamma}

    def apply(
        self, img: np.ndarray, scale_factor: float = 1.0, gamma: float = 0.5, **params
    ):
        return self.ee(
            img,
            [1.6 * scale_factor, 1.3 * scale_factor, 1.1 * scale_factor],
            gamma,
        )

    def ee(self, input, scales=[1, 1, 1], gamma=1.0):
        cnt = len(scales)
        pyr = []
        pyr.append(input.astype(np.float32))
        for i in range(cnt):
            l = cv2.pyrDown(pyr[-1])
            pyr.append(l)
        lp = []
        for i in range(cnt):
            up = cv2.pyrUp(pyr[i + 1])
            lpi = up - pyr[i]
            lp.append(lpi)
        lp.append(pyr[-1])

        up = ((lp[-1] / 256) ** (1 / gamma)) * 256
        for i in [2, 1, 0]:
            n = cv2.pyrUp(up)
            up = n - lp[i] * scales[i]
        return np.uint8(np.clip(up, 0, 255))


class EdgeEnhancementPyramidLvl(ImageOnlyTransform):
    def __init__(
        self,
        scale_factor_lvl_1: Union[float, Tuple[float, float]] = 1,
        scale_factor_lvl_2: Union[float, Tuple[float, float]] = 1,
        scale_factor_lvl_3: Union[float, Tuple[float, float]] = 1,
        gamma: Union[float, Tuple[float, float]] = (0.3, 0.7),
        p: float = 1.0,
    ):
        """
        Args:
            scale_factor_lvl_: 1 - l, 2 - m , 3 - s
            alpha (float or tuple of float): Fixed alpha or range (min, max) for random blending coefficient.
            p (float): Probability of applying the transform.
        """
        super().__init__(p)

        # Store center_val range or fixed value
        if isinstance(scale_factor_lvl_1, (float, int)):
            self.scale_factor_range1 = (
                float(scale_factor_lvl_1),
                float(scale_factor_lvl_1),
            )
        else:
            self.scale_factor_range1 = scale_factor_lvl_1

        # Store center_val range or fixed value
        if isinstance(scale_factor_lvl_2, (float, int)):
            self.scale_factor_range2 = (
                float(scale_factor_lvl_2),
                float(scale_factor_lvl_2),
            )
        else:
            self.scale_factor_range2 = scale_factor_lvl_2
        # Store center_val range or fixed value
        if isinstance(scale_factor_lvl_3, (float, int)):
            self.scale_factor_range3 = (
                float(scale_factor_lvl_3),
                float(scale_factor_lvl_3),
            )
        else:
            self.scale_factor_range3 = scale_factor_lvl_3

        # Store alpha range or fixed value
        if isinstance(gamma, (float, int)):
            self.gamma_range = (float(gamma), float(gamma))
        else:
            self.gamma_range = gamma

    def get_params(self):
        scale_factor1 = np.random.uniform(*self.scale_factor_range1)
        scale_factor2 = np.random.uniform(*self.scale_factor_range2)
        scale_factor3 = np.random.uniform(*self.scale_factor_range3)
        gamma = np.random.uniform(*self.gamma_range)
        return {
            "scale_factor1": scale_factor1,
            "scale_factor2": scale_factor2,
            "scale_factor3": scale_factor3,
            "gamma": gamma,
        }

    def apply(
        self,
        img: np.ndarray,
        scale_factor1: float = 1.0,
        scale_factor2: float = 1.0,
        scale_factor3: float = 1.0,
        gamma: float = 0.5,
        **params,
    ):
        return self.ee(
            img,
            [scale_factor3, scale_factor2, scale_factor1],
            gamma,
        )

    def ee(self, input, scales=[1, 1, 1], gamma=1.0):
        cnt = len(scales)
        pyr = []
        pyr.append(input.astype(np.float32))
        for i in range(cnt):
            l = cv2.pyrDown(pyr[-1])
            pyr.append(l)
        lp = []
        for i in range(cnt):
            up = cv2.pyrUp(pyr[i + 1])
            lpi = up - pyr[i]
            lp.append(lpi)
        lp.append(pyr[-1])

        up = ((lp[-1] / 256) ** (1 / gamma)) * 256
        for i in [2, 1, 0]:
            n = cv2.pyrUp(up)
            up = n - lp[i] * scales[i]
        return np.uint8(np.clip(up, 0, 255))
