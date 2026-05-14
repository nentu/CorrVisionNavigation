import sys
import cv2
import numpy as np
from alm_utils import Int8Normalize
import onnxruntime as ort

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
    mask = np.uint8((np.max(img, 2) - np.min(img, 2)) < 15)
    mask = cv2.morphologyEx(mask, cv2.MORPH_ERODE, np.ones((5, 5)))
    return mask == 1


class Model:
    def __init__(self, model_path):
        session_options = ort.SessionOptions()
        # session_options.log_severity_level = 1  # Set to Info
        self.session = ort.InferenceSession(
            model_path,
            providers=["CUDAExecutionProvider"],
            sess_options=session_options,
        )
        input_info = self.session.get_inputs()[0]
        self.input_name = input_info.name
        self.input_shape = input_info.shape  # e.g., (1, 3, H, W)
        self.input_dtype = input_info.type
        self.output_name = self.session.get_outputs()[0].name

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
        outputs = self.session.run(
            [self.output_name],
            {
                "img": np.float32(img)[np.newaxis, np.newaxis, ...],
                "mask": np.float32(mask)[np.newaxis, np.newaxis, ...],
            },
        )
        output = outputs[0]
        onnx_res = output[0]
        onnx_res /= np.linalg.norm(onnx_res)
        return np.array(onnx_res)

    def preprocess_apply(self, img):
        img, mask = self.preprocess(img)
        return self.apply(img, mask)
