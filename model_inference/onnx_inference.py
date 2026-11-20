import time

import cv2
import numpy as np
import onnxruntime as ort
from alm_utils import Int8Normalize
from model_inference import create_model

input_resolution = 224
transform_shift = np.array([0.485, 0.456, 0.406])
transform_scale = np.array([0.229, 0.224, 0.225])


def normalize_and_to_gray(
    image, mean=transform_shift, std=transform_scale, max_pixel_value=255.0
):
    """
    Normalize image and convert to grayscale using NumPy.

    Args:
        image: Input image (H, W, C) or (H, W)
        mean: Mean for normalization
        std: Standard deviation for normalization
        max_pixel_value: Max pixel value for normalization

    Returns:
        Grayscale normalized image (H, W)
    """
    # Convert to float and normalize to [0,1]
    image = image.astype(np.float32) / max_pixel_value

    # Normalize: (image - mean) / std
    image = (image - mean) / std

    # Convert to grayscale (average channels)
    if len(image.shape) == 3:
        gray = np.mean(image, axis=-1)
    else:
        gray = image

    return gray


def create_mask(img):
    mask = np.uint8(np.min(img, 2) > 5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_ERODE, np.ones((5, 5)))
    return mask == 1


class ONNXRTInfer:
    def __init__(self, model_path):
        super().__init__(model_path)
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        )
        self.sess = ort.InferenceSession(model_path, sess_options)

    def run(self, input_names, input_data, ret_perf_time=False):

        super().run(input_names, input_data)
        # inputs = {k: np.float16(v) for (k, v) in zip(input_names, input_data)}
        inputs = {k: v for (k, v) in zip(input_names, input_data)}
        start = time.perf_counter()
        res = self.sess.run(None, inputs)
        end = time.perf_counter()
        # print(f"Execution time (onnx): {end - start:.6f} seconds")

        if len(res) == 1:
            res = res[0]
        if ret_perf_time:
            return res, end - start
        else:
            return res


class Model:
    def __init__(self, model_path):
        # session_options.log_severity_level = 1  # Set to Info
        self.model = create_model(model_path, onnx=True)

        self.int8Normalize = Int8Normalize()

    def transform(self, img, val_mask=None):
        img = self.int8Normalize.apply(img=img, val_mask=val_mask)
        img = normalize_and_to_gray(img)
        return img

    def preprocess(self, img):
        if img.shape[:2] != (input_resolution, input_resolution):
            img = cv2.resize(
                img,
                (input_resolution, input_resolution),
                interpolation=cv2.INTER_AREA,
            )
        mask = create_mask(img)
        return self.transform(img, val_mask=mask), mask

    def apply(self, img, mask):
        outputs = self.model.run(
            ["img", "mask"],
            [
                np.float32(img)[np.newaxis, np.newaxis, ...],
                np.float32(mask)[np.newaxis, np.newaxis, ...],
            ],
        )
        onnx_res = outputs[0]
        onnx_res /= np.linalg.norm(onnx_res)
        return np.array(onnx_res)

    def preprocess_apply(self, img):
        img, mask = self.preprocess(img)
        return self.apply(img, mask)
