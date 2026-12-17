"""Tests for the settings saved next to a model."""

import json
import os

from alchemydetect.core.model_info import (
    read_backend,
    read_model_info,
    read_tiling,
    update_model_info,
    write_model_info,
)
from alchemydetect.core.tiling import TileSettings


def test_round_trip(temp_dir):
    assert read_tiling(temp_dir) is None and read_model_info(temp_dir) == {}  # older models
    assert read_backend(temp_dir) == "detectron2"
    settings = TileSettings(size=1024, overlap=0.1, whole_image=False)
    write_model_info(temp_dir, "rfdetr", "RF-DETR (Nano)", settings, ["hole"])
    assert read_backend(temp_dir) == "rfdetr"
    assert read_tiling(temp_dir) == settings
    update_model_info(temp_dir, suggested_threshold=0.4)
    assert read_tiling(temp_dir) == settings
    info = read_model_info(temp_dir)
    assert info["ng_classes"] == ["hole"] and info["suggested_threshold"] == 0.4
    write_model_info(temp_dir)  # a new model starts without the old settings
    info = read_model_info(temp_dir)
    assert read_tiling(temp_dir) is None and info["ng_classes"] is None and info["suggested_threshold"] is None


def test_file_without_verdict_settings(temp_dir):
    with open(os.path.join(temp_dir, "model_info.json"), "w") as f:
        json.dump({"backend": "detectron2", "tiling": None}, f)
    assert read_model_info(temp_dir).get("ng_classes") is None
