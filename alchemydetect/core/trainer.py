"""Custom Detectron2 trainer with metric emission for the GUI."""

import json
import logging
import sys

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.detection_utils import read_image
from detectron2.engine import DefaultTrainer, HookBase
from detectron2.evaluation import DatasetEvaluator

from .inferencer import make_detector
from .model_info import read_model_info, read_tiling, update_model_info
from .tiling import detect_on_tiles
from .validation_scores import format_scores, save_validation, score_predictions


class MetricEmitterHook(HookBase):
    """Hook that pushes training metrics to a multiprocessing.Queue."""

    def __init__(self, queue, stop_event, period=20):
        """
        Args:
            queue: multiprocessing.Queue to push metric dicts into.
            stop_event: multiprocessing.Event; when set, training stops.
            period: Emit metrics every N iterations.
        """
        self._queue = queue
        self._stop_event = stop_event
        self._period = period

    def after_step(self):
        # Check for stop request
        if self._stop_event.is_set():
            self._queue.put({"type": "log", "msg": "Training stopped by user."})
            sys.exit(0)

        iter_num = self.trainer.iter
        if (iter_num + 1) % self._period == 0:
            storage = self.trainer.storage
            metrics = {}
            for k, v in storage.latest().items():
                if isinstance(v, tuple):
                    metrics[k] = v[0]
            metrics["iter"] = iter_num + 1
            metrics["type"] = "metrics"
            self._queue.put(metrics)


class QueueLogHandler(logging.Handler):
    """Logging handler that sends log records to a multiprocessing.Queue."""

    def __init__(self, queue):
        super().__init__()
        self._queue = queue

    def emit(self, record):
        try:
            msg = self.format(record)
            self._queue.put({"type": "log", "msg": msg})
        except Exception:
            pass


class ValidationEvaluator(DatasetEvaluator):
    """Scores the validation set, logs the result and saves it to the output directory."""

    def __init__(self, dataset_name, output_dir):
        self._output_dir = output_dir
        with open(MetadataCatalog.get(dataset_name).json_file, "r", encoding="utf-8") as f:
            self._ground_truth = json.load(f)
        # Detectron2 numbers the classes by ascending category id.
        self._category_ids = sorted(cat["id"] for cat in self._ground_truth["categories"])
        self.reset()

    def reset(self):
        self._predictions = []

    def process(self, inputs, outputs):
        for image, output in zip(inputs, outputs):
            instances = output["instances"].to("cpu")
            boxes = instances.pred_boxes.tensor.tolist()
            for (x1, y1, x2, y2), score, cls in zip(boxes, instances.scores.tolist(), instances.pred_classes.tolist()):
                self._predictions.append(
                    {
                        "image_id": image["image_id"],
                        "category_id": self._category_ids[cls],
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": score,
                    }
                )

    def evaluate(self):
        ng_classes = read_model_info(self._output_dir).get("ng_classes")
        report = score_predictions(self._ground_truth, self._predictions, ng_classes=ng_classes)
        if report["verdict"]:
            update_model_info(self._output_dir, suggested_threshold=report["verdict"]["suggested_threshold"])
        save_validation(self._output_dir, self._ground_truth, self._predictions, report)
        logger = logging.getLogger("alchemydetect.validation")
        for line in format_scores(report):
            logger.info(line)
        total = report["total"]
        return {"bbox": {"AP": _score(total["ap"]), "AP50": _score(total["ap50"])}}


def _score(value):
    return float("nan") if value is None else value * 100


class AlchemyTrainer(DefaultTrainer):
    """Detectron2 trainer that emits metrics to a queue for GUI consumption."""

    def __init__(self, cfg, metric_queue, stop_event):
        self._metric_queue = metric_queue
        self._stop_event = stop_event
        super().__init__(cfg)

    @classmethod
    def build_evaluator(cls, cfg, dataset_name):
        return ValidationEvaluator(dataset_name, cfg.OUTPUT_DIR)

    @classmethod
    def test(cls, cfg, model, evaluators=None):
        """Score the validation set. With tiles, detect on tiles and score the merged results."""
        tiling = read_tiling(cfg.OUTPUT_DIR)
        if tiling is None:
            return super().test(cfg, model, evaluators)

        logger = logging.getLogger("alchemydetect.validation")
        detect = make_detector(model, cfg)
        results = {}
        was_training = model.training
        model.eval()
        try:
            for name in cfg.DATASETS.TEST:
                evaluator = cls.build_evaluator(cfg, name)
                images = DatasetCatalog.get(name)
                logger.info("Detecting on tiles of %d validation images...", len(images))
                for image in images:
                    instances = detect_on_tiles(detect, read_image(image["file_name"], format="BGR"), tiling)
                    evaluator.process([image], [{"instances": instances}])
                results[name] = evaluator.evaluate()
        finally:
            model.train(was_training)
        return next(iter(results.values())) if len(results) == 1 else results

    def build_hooks(self):
        hooks = super().build_hooks()
        hooks.append(MetricEmitterHook(self._metric_queue, self._stop_event))
        return hooks
