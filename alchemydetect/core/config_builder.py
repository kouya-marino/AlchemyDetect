"""Build Detectron2 config from user-specified parameters."""

import os
import sys

from detectron2 import model_zoo
from detectron2.config import get_cfg

from .dataset_utils import get_num_classes
from .model_catalog import get_config_path, get_task

# Detectron2's defaults for 800 pixels: a random short side of 640 to 800, and a long side up to 1333.
_TRAIN_SCALES = (0.8, 0.84, 0.88, 0.92, 0.96, 1.0)
_MAX_LONG_SIDE = 1333 / 800


def set_image_size(cfg, image_size):
    """Set the short side that images are resized to; the other sizes keep their usual proportion."""
    cfg.INPUT.MIN_SIZE_TRAIN = tuple(round(image_size * scale) for scale in _TRAIN_SCALES)
    cfg.INPUT.MIN_SIZE_TEST = image_size
    cfg.INPUT.MAX_SIZE_TRAIN = cfg.INPUT.MAX_SIZE_TEST = round(image_size * _MAX_LONG_SIDE)


def build_cfg(job, train_dataset):
    """Build a Detectron2 CfgNode for a TrainJob.

    Args:
        job: TrainJob with a Detectron2 model and a resolved device.
        train_dataset: Name of the registered training dataset.
    """
    config_path = get_config_path(job.model_name)
    num_classes = get_num_classes(job.train_json)

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(config_path))

    # Datasets
    cfg.DATASETS.TRAIN = (train_dataset,)
    cfg.DATASETS.TEST = ()  # validation is the same for all backends, see validation.py

    # Train on clean images too. Detectron2 would drop every image without annotations; images
    # that should not be used are already left out of the JSON (see dataset_filter).
    cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False

    # Dataloader — worker processes keep the GPU busy with large photos. Only on Linux: use 0
    # workers elsewhere to avoid nested multiprocessing issues.
    cfg.DATALOADER.NUM_WORKERS = min(4, os.cpu_count() or 1) if sys.platform == "linux" else 0

    set_image_size(cfg, job.image_size)

    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(config_path)

    # Solver
    cfg.SOLVER.IMS_PER_BATCH = job.batch_size
    cfg.SOLVER.BASE_LR = job.lr
    cfg.SOLVER.MAX_ITER = job.max_iter
    cfg.SOLVER.STEPS = []  # No LR decay for simplicity
    cfg.SOLVER.CHECKPOINT_PERIOD = job.max_iter + 1  # only the final model; see model_checks for the best one

    cfg.MODEL.MASK_ON = get_task(job.model_name) == "instance_segmentation"

    # Number of classes
    if hasattr(cfg.MODEL, "ROI_HEADS"):
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    if hasattr(cfg.MODEL, "RETINANET"):
        cfg.MODEL.RETINANET.NUM_CLASSES = num_classes

    cfg.MODEL.DEVICE = job.device
    cfg.OUTPUT_DIR = job.output_dir

    cfg.freeze()
    return cfg
