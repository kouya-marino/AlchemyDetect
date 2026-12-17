"""Tests for building the training config."""

import pytest

from alchemydetect.core.config_builder import build_cfg
from alchemydetect.core.model_catalog import MODEL_ZOO, get_task
from alchemydetect.core.train_job import TrainJob

DETECTRON2_MODELS = [name for name, entry in MODEL_ZOO.items() if entry["backend"] == "detectron2"]


def _build(coco_dataset, temp_dir, model_name="Faster R-CNN (R50-FPN)", **options):
    images_dir, json_path = coco_dataset
    return build_cfg(TrainJob(model_name, temp_dir, json_path, images_dir, device="cpu", **options), "train_set")


def test_default_image_size_is_the_detectron2_default(coco_dataset, temp_dir):
    cfg = _build(coco_dataset, temp_dir)
    assert cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS is False  # clean images are trained on
    assert cfg.INPUT.MIN_SIZE_TRAIN == (640, 672, 704, 736, 768, 800)
    assert (cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TRAIN, cfg.INPUT.MAX_SIZE_TEST) == (800, 1333, 1333)


def test_image_size_scales_training_and_inference(coco_dataset, temp_dir):
    cfg = _build(coco_dataset, temp_dir, image_size=1600)
    assert cfg.INPUT.MIN_SIZE_TRAIN[0] == 1280 and cfg.INPUT.MIN_SIZE_TRAIN[-1] == 1600
    assert (cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TRAIN, cfg.INPUT.MAX_SIZE_TEST) == (1600, 2666, 2666)


@pytest.mark.parametrize("platform, uses_workers", [("linux", True), ("win32", False), ("darwin", False)])
def test_loader_workers_only_on_linux(coco_dataset, temp_dir, monkeypatch, platform, uses_workers):
    monkeypatch.setattr("alchemydetect.core.config_builder.sys.platform", platform)
    assert bool(_build(coco_dataset, temp_dir).DATALOADER.NUM_WORKERS) == uses_workers


@pytest.mark.parametrize("model_name", DETECTRON2_MODELS)
def test_every_model_has_a_config(coco_dataset, temp_dir, model_name):
    cfg = _build(coco_dataset, temp_dir, model_name)
    assert cfg.DATASETS.TRAIN == ("train_set",) and cfg.MODEL.DEVICE == "cpu"
    assert cfg.MODEL.MASK_ON == (get_task(model_name) == "instance_segmentation")
    assert cfg.MODEL.ROI_HEADS.NUM_CLASSES == cfg.MODEL.RETINANET.NUM_CLASSES == 1
    assert cfg.MODEL.WEIGHTS.startswith("https://")
