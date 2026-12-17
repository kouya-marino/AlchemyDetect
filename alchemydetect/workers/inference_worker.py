"""Background thread for running inference with a trained (.pth) model."""

from pathlib import Path

from alchemydetect.core.device import AUTO, resolve_device
from alchemydetect.workers.inference_base import ImageInferenceWorker


class InferenceWorker(ImageInferenceWorker):
    """Runs inference on images using a model trained in the Train tab."""

    INIT_ERROR_LABEL = "Inference initialization error"

    def __init__(
        self,
        config_yaml_path,
        weights_path,
        image_paths,
        threshold=0.5,
        class_names=None,
        device=AUTO,
        remove_inner=False,
    ):
        """
        Args:
            config_yaml_path: Config of a Detectron2 model, or None for other models.
            weights_path: Path to .pth weights file, with the files saved next to it in training.
            image_paths: List of image file paths.
            threshold: Confidence threshold.
            class_names: Optional list of class name strings.
            device: "auto", "cuda" or "cpu". The device the model was trained on doesn't matter.
            remove_inner: Remove boxes that lie inside a stronger box of the same class.
        """
        super().__init__(image_paths, threshold, class_names, remove_inner)
        self._config_yaml_path = config_yaml_path
        self._weights_path = str(weights_path)
        self._device = device

    def _setup(self):
        from alchemydetect.core.backends import get_backend
        from alchemydetect.core.model_info import read_backend

        backend = get_backend(read_backend(Path(self._weights_path).parent))
        detect = backend.load_detector(
            self._weights_path, self._threshold, resolve_device(self._device), self._config_yaml_path
        )
        return self._with_tiles(detect, self._weights_path), self._make_metadata("__alchemy_inference")
