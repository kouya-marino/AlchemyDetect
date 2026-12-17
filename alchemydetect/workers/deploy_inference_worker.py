"""Background thread for running inference with exported ONNX / TensorRT models."""

from PyQt6.QtCore import pyqtSignal

from alchemydetect.core.device import AUTO, CPU
from alchemydetect.workers.inference_base import ImageInferenceWorker


class DeployInferenceWorker(ImageInferenceWorker):
    """Runs inference on images using an exported ONNX (.onnx) or TensorRT (.engine) model."""

    provider_ready = pyqtSignal(str)  # active runtime provider (e.g. CPUExecutionProvider)
    INIT_ERROR_LABEL = "ONNX inference initialization error"

    def __init__(
        self, model_path, metadata, image_paths, threshold=0.5, class_names=None, device=AUTO, remove_inner=False
    ):
        """
        Args:
            model_path: Path to the exported model (.onnx or .engine).
            metadata: Parsed export_metadata.json dict.
            image_paths: List of image file paths.
            threshold: Confidence threshold.
            class_names: Optional list of class name strings for the overlay.
            device: "auto", "cuda" or "cpu".
            remove_inner: Remove boxes that lie inside a stronger box of the same class.
        """
        super().__init__(image_paths, threshold, class_names, remove_inner)
        self._model_path = model_path
        self._export_metadata = metadata
        self._device = device

    def _setup(self):
        from alchemydetect.core.app_logging import get_logger

        if str(self._model_path).lower().endswith(".engine"):
            if self._device == CPU:
                raise RuntimeError("TensorRT engines only run on a GPU. Use the ONNX model on the CPU.")
            from alchemydetect.core.runtime_inferencer import TensorRTInferencer

            inferencer = TensorRTInferencer(self._model_path, self._export_metadata)
        else:
            from alchemydetect.core.runtime_inferencer import OnnxRuntimeInferencer

            inferencer = OnnxRuntimeInferencer(self._model_path, self._export_metadata, self._device)
        get_logger().info("Deploy: runtime provider = %s", inferencer.active_provider)
        self.provider_ready.emit(inferencer.active_provider)

        viz_metadata = self._make_metadata("__alchemy_deploy")
        threshold = self._threshold

        def detect(image_bgr):
            return inferencer.infer(image_bgr, threshold)

        return self._with_tiles(detect, self._model_path), viz_metadata
