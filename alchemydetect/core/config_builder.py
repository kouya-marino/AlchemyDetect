"""Build Detectron2 config from user-specified parameters."""

import os
import sys

from detectron2 import model_zoo
from detectron2.config import get_cfg

from .dataset_utils import get_num_classes
from .model_catalog import get_config_path, get_task

DEFAULT_IMAGE_SIZE = 800
# Detectron2's defaults for 800 pixels: a random short side of 640 to 800, and a long side up to 1333.
_TRAIN_SCALES = (0.8, 0.84, 0.88, 0.92, 0.96, 1.0)
_MAX_LONG_SIDE = 1333 / 800


def set_image_size(cfg, image_size):
    """Set the short side that images are resized to; the other sizes keep their usual proportion."""
    cfg.INPUT.MIN_SIZE_TRAIN = tuple(round(image_size * scale) for scale in _TRAIN_SCALES)
    cfg.INPUT.MIN_SIZE_TEST = image_size
    cfg.INPUT.MAX_SIZE_TRAIN = cfg.INPUT.MAX_SIZE_TEST = round(image_size * _MAX_LONG_SIDE)


def build_cfg(
    model_name,
    train_images_dir,
    train_json,
    output_dir,
    lr=0.0025,
    max_iter=1000,
    batch_size=2,
    val_images_dir=None,
    val_json=None,
    resume=False,
    weights_path=None,
    image_size=DEFAULT_IMAGE_SIZE,
):
    """Build a Detectron2 CfgNode from user selections.

    Args:
        model_name: Key from MODEL_ZOO (e.g. "Faster R-CNN (R50-FPN)")
        train_images_dir: Path to training images directory
        train_json: Path to COCO JSON annotations for training
        output_dir: Directory to save checkpoints and logs
        lr: Base learning rate
        max_iter: Maximum training iterations
        batch_size: Images per batch
        val_images_dir: Optional path to validation images directory
        val_json: Optional path to validation COCO JSON
        resume: Whether to resume from last checkpoint in output_dir
        weights_path: Optional path to custom weights (.pth). If None, uses model zoo pretrained.
        image_size: Short side in pixels that images are resized to for training and inference.

    Returns:
        CfgNode ready for training.
    """
    config_path = get_config_path(model_name)
    num_classes = get_num_classes(train_json)

    # Only name the datasets here — the actual registration happens in the training
    # child process (see train_worker), so the GUI process never registers datasets
    # or touches the DatasetCatalog.
    train_dataset_name = "alchemy_train"
    val_dataset_name = "alchemy_val" if (val_json and val_images_dir) else None

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(config_path))

    # Datasets
    cfg.DATASETS.TRAIN = (train_dataset_name,)
    cfg.DATASETS.TEST = (val_dataset_name,) if val_dataset_name else ()

    # Train on clean images too. Detectron2 would drop every image without annotations; images
    # that should not be used are already left out of the JSON (see dataset_filter).
    cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False

    # Dataloader — worker processes keep the GPU busy with large photos. Only on Linux: use 0
    # workers elsewhere to avoid nested multiprocessing issues.
    cfg.DATALOADER.NUM_WORKERS = min(4, os.cpu_count() or 1) if sys.platform == "linux" else 0

    set_image_size(cfg, image_size)

    # Model weights
    if weights_path:
        cfg.MODEL.WEIGHTS = weights_path
    else:
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(config_path)

    # Solver
    cfg.SOLVER.IMS_PER_BATCH = batch_size
    cfg.SOLVER.BASE_LR = lr
    cfg.SOLVER.MAX_ITER = max_iter
    cfg.SOLVER.STEPS = []  # No LR decay for simplicity
    cfg.SOLVER.CHECKPOINT_PERIOD = max(max_iter // 5, 100)

    cfg.MODEL.MASK_ON = get_task(model_name) == "instance_segmentation"

    # Number of classes
    if hasattr(cfg.MODEL, "ROI_HEADS"):
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    if hasattr(cfg.MODEL, "RETINANET"):
        cfg.MODEL.RETINANET.NUM_CLASSES = num_classes

    # Device is intentionally NOT decided here: build_cfg runs in the GUI
    # process, and calling torch.cuda.is_available() would initialize a CUDA
    # context in that process and conflict with the training child. The child
    # process sets cfg.MODEL.DEVICE based on its own GPU availability.

    # Output
    cfg.OUTPUT_DIR = output_dir

    cfg.freeze()
    return cfg
