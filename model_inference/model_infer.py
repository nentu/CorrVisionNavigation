import time
import onnxruntime as ort
import numpy as np


class ModelInfer:
    def __init__(self, model_path):
        self.model_path = model_path
        # print(f"Loading {model_path}...")

    def run(self, input_names, input_data, ret_perf_time=False):
        NotImplementedError()

    def destroy(self):
        pass


class ONNXRTInfer(ModelInfer):
    def __init__(self, model_path):
        super().__init__(model_path)
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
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


class RKNNLiteInfer(ModelInfer):
    def __init__(self, model_path, rknn_lite):
        super().__init__(model_path)
        self.rknn_lite = rknn_lite
        self.rknn_lite.load_rknn(model_path)
        self.rknn_lite.init_runtime()

    def run(self, input_names, input_data, ret_perf_time=False):

        super().run(input_names, input_data)
        start = time.perf_counter()
        res = self.rknn_lite.inference(inputs=input_data, data_format=["nchw"] * len(input_data))
        end = time.perf_counter()
        # print(f"Execution time (rknn): {end - start:.6f} seconds")
        if len(res) == 1:
            res = res[0]
        if ret_perf_time:
            return res, end - start
        else:
            return res

    def destroy(self):
        self.rknn_lite.release()


def create_model(model_path: str, onnx=True) -> ModelInfer:

    if onnx:
        return ONNXRTInfer(model_path + "onnx")
    else:
        from rknnlite.api import RKNNLite

        rknn_lite = RKNNLite()
        return RKNNLiteInfer(model_path + "rknn", rknn_lite)
