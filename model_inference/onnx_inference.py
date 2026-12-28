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


MASK_COLORS = frozenset({"black", "green", "gray", "none"})


def _resize_bgr(image, size):
    if image.shape[:2] == (size, size):
        return image
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def _create_eval_mask(image, kernel_size, mask_color):
    if image.ndim != 3:
        raise ValueError(f"Expected a BGR image, got shape {image.shape}")
    if mask_color not in MASK_COLORS:
        raise ValueError(
            f"mask_color must be one of {sorted(MASK_COLORS)}, got {mask_color!r}"
        )
    if mask_color == "none":
        return np.ones(image.shape[:2], dtype=np.float32)

    if mask_color == "black":
        valid = np.max(image, axis=2) > 5
    elif mask_color == "green":
        blue, green, red = cv2.split(image)
        valid = ~((green > 180) & (red < 80) & (blue < 80))
    else:
        blue, green, red = cv2.split(image.astype(np.int16))
        valid = ~(
            (np.abs(blue - 127) <= 5)
            & (np.abs(green - 127) <= 5)
            & (np.abs(red - 127) <= 5)
        )

    mask = np.uint8(valid)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_ERODE, kernel)
    if not mask.any():
        mask.fill(1)
    return mask.astype(np.float32)


def _prepare_eval_mask(mask, size):
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2-D mask, got shape {mask.shape}")
    if mask.shape[:2] != (size, size):
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    mask = mask.astype(np.float32)
    if mask.max() > 1.0:
        mask /= 255.0
    mask = (mask > 0.5).astype(np.float32)
    if not mask.any():
        mask.fill(1.0)
    return mask


def _apply_clahe(image, clip_limit, tile_grid_size):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(tile_grid_size, tile_grid_size),
    )
    enhanced = clahe.apply(lightness)
    return cv2.cvtColor(cv2.merge((enhanced, a, b)), cv2.COLOR_LAB2BGR)


def _normalize_to_gray(image, shift, scale):
    image = image.astype(np.float32) / 255.0
    image = (image - shift) / scale
    return np.mean(image, axis=-1, dtype=np.float64).astype(np.float32)


class EvaluationModel:
    """Inference adapter for the new masked-BatchNorm + CLAHE ONNX model.

    The legacy ``Model`` uses a 224-image pipeline with Int8Normalize.  This
    class follows the new training/evaluation contract: a 448x448 CLAHE
    working image is downsampled to 224, converted to normalized grayscale,
    and passed with its validity mask to the ONNX model.  The raw model output
    is L2-normalized.

    ``mask_color`` defaults to ``"black"`` for video/query frames.  Use
    ``mask_color="none"`` for map crops, or ``"green"``/``"gray"`` for the
    corresponding masked inputs.  An optional 2-D mask can be supplied to
    ``preprocess``; if omitted, the mask is derived from ``mask_color``.
    """

    def __init__(
        self,
        model_path,
        mask_color="black",
        providers=None,
        work_size=448,
        model_size=224,
        clahe_clip_limit=2.0,
        clahe_tile_grid_size=8,
        mask_kernel_size=5,
    ):
        if work_size <= 0 or model_size <= 0:
            raise ValueError("work_size and model_size must be positive")
        if model_size > work_size:
            raise ValueError("model_size cannot exceed work_size")
        if mask_color not in MASK_COLORS:
            raise ValueError(f"Unknown mask_color {mask_color!r}")
        if mask_kernel_size <= 0 or mask_kernel_size % 2 == 0:
            raise ValueError("mask_kernel_size must be a positive odd number")

        self.model_path = self._resolve_model_path(model_path)
        self.mask_color = mask_color
        self.work_size = work_size
        self.model_size = model_size
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.mask_kernel_size = mask_kernel_size
        self.shift = np.asarray(transform_shift, dtype=np.float32)
        self.scale = np.asarray(transform_scale, dtype=np.float32)

        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif isinstance(providers, str):
            providers = [providers]
        available = set(ort.get_available_providers())
        providers = [provider for provider in providers if provider in available]
        if not providers:
            raise RuntimeError("No ONNX Runtime execution providers available")
        self.session = ort.InferenceSession(self.model_path, providers=providers)

        input_names = {item.name for item in self.session.get_inputs()}
        if not {"img", "mask"} <= input_names:
            raise ValueError(f"Expected img/mask inputs, got {sorted(input_names)}")
        self.output_name = self.session.get_outputs()[0].name

    @staticmethod
    def _resolve_model_path(model_path):
        path = str(model_path)
        if path.endswith(".onnx"):
            return path
        if path.endswith("."):
            return path + "onnx"
        return path + ".onnx"

    def preprocess(self, img, mask_color=None, mask=None):
        image = np.asarray(img)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected a BGR image, got shape {image.shape}")
        if image.dtype != np.uint8:
            raise TypeError(f"Expected a uint8 BGR image, got {image.dtype}")

        color = self.mask_color if mask_color is None else mask_color
        image = _resize_bgr(image, self.work_size)
        if mask is None:
            mask = _create_eval_mask(image, self.mask_kernel_size, color)
        else:
            mask = _prepare_eval_mask(mask, self.work_size)
        image = _apply_clahe(
            image,
            self.clahe_clip_limit,
            self.clahe_tile_grid_size,
        )
        image = _resize_bgr(image, self.model_size)
        if mask.shape[:2] != (self.model_size, self.model_size):
            mask = cv2.resize(
                mask,
                (self.model_size, self.model_size),
                interpolation=cv2.INTER_NEAREST,
            )
        gray = _normalize_to_gray(image, self.shift, self.scale) * mask
        return gray.astype(np.float32, copy=False), mask.astype(np.float32, copy=False)

    def apply(self, img, mask):
        image = np.asarray(img, dtype=np.float32)
        valid = np.asarray(mask, dtype=np.float32)
        if image.ndim != 2 or valid.ndim != 2:
            raise ValueError("img and mask must be 2-D arrays")
        if image.shape != valid.shape:
            raise ValueError(
                f"Image/mask shapes differ: {image.shape} vs {valid.shape}"
            )

        outputs = self.session.run(
            [self.output_name],
            {
                "img": image[np.newaxis, np.newaxis, ...],
                "mask": valid[np.newaxis, np.newaxis, ...],
            },
        )
        embedding = np.asarray(outputs[0], dtype=np.float32)[0]
        norm = np.linalg.norm(embedding)
        if norm == 0:
            raise RuntimeError("ONNX model returned a zero embedding")
        return embedding / norm

    def preprocess_apply(self, img, mask_color=None, mask=None):
        img, mask = self.preprocess(img, mask_color=mask_color, mask=mask)
        return self.apply(img, mask)

    def embed_image(self, img, mask_color=None, mask=None):
        return self.preprocess_apply(img, mask_color=mask_color, mask=mask)


NewModel = EvaluationModel
