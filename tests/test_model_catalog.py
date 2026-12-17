"""Tests for model catalog module."""

from alchemydetect.core.model_catalog import (
    get_config_path,
    get_detection_models,
    get_entry,
    get_model_names,
    get_segmentation_models,
    get_task,
)


def test_get_model_names():
    names = get_model_names()
    assert len(names) == len(set(names)) == 30
    assert "Faster R-CNN (R50-FPN)" in names
    assert "Mask R-CNN (R50-FPN)" in names


def test_get_detection_models():
    models = get_detection_models()
    assert len(models) == 15
    for name in models:
        assert get_task(name) == "detection"


def test_get_segmentation_models():
    models = get_segmentation_models()
    assert len(models) == 15
    for name in models:
        assert get_task(name) == "instance_segmentation"


def test_get_config_path():
    path = get_config_path("Faster R-CNN (R50-FPN)")
    assert "faster_rcnn" in path
    assert path.endswith(".yaml")


def test_get_task():
    assert get_task("Faster R-CNN (R50-FPN)") == "detection"
    assert get_task("Mask R-CNN (R50-FPN)") == "instance_segmentation"
    assert get_task("RetinaNet (R50-FPN)") == "detection"


def test_default_image_size_fits_the_model():
    for name in get_model_names():
        entry = get_entry(name)
        assert entry["image_size"] % entry["image_size_step"] == 0
        assert entry["lr"] > 0 and entry["batch_size"] > 0
        assert ("license" in entry) == name.startswith("YOLO26")
