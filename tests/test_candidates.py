"""Tests for running exported RF-DETR, YOLO and NanoDet models."""

import json

import cv2
import numpy as np
import pytest

from alchemydetect.core.candidates import CandidateSpec, decode, output_names, prepare

WAYS = ["stretch", "warp", "pad_corner", "pad_corner_smooth", "pad_center"]


def _image():
    """A 200 x 100 image with a white area from (120, 20) to (160, 60)."""
    image = np.zeros((100, 200, 3), np.uint8)
    image[20:60, 120:160] = 255
    return image


def _spec(**options):
    return CandidateSpec(**{"image_size": 64, "resize": "stretch", "color": "BGR", **options})


def _white_box(values):
    ys, xs = np.nonzero(values > 200)
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]


@pytest.mark.parametrize("resize", WAYS)
def test_boxes_come_back_to_the_image(resize):
    spec = _spec(resize=resize, image_size=128)
    values, place = prepare(_image(), spec)
    assert values.shape == (1, 3, 128, 128) and values.dtype == np.float32
    outputs = {"boxes": np.float32([[_white_box(values[0, 0])]]), "scores": np.float32([[[0.9]]])}
    (box,) = decode(outputs, spec, place, (100, 200), 0.5).pred_boxes.tensor.tolist()
    assert np.abs(np.array(box) - [120, 20, 160, 60]).max() <= 3


@pytest.mark.parametrize("resize", WAYS)
def test_masks_come_back_to_the_image(resize):
    spec = _spec(resize=resize, image_size=128)
    values, place = prepare(_image(), spec)
    small = cv2.resize(np.where(values[0, 0] > 200, 5, -5).astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
    box = np.float32([[_white_box(values[0, 0])]])
    whole = {"boxes": box, "scores": np.float32([[[0.9]]]), "masks": small[None, None]}
    parts = {
        "boxes": box,
        "scores": np.float32([[[0.9]]]),
        "mask_weights": np.float32([[[1, 2]]]),
        "mask_parts": np.stack([small / 2, small / 4])[None],
    }
    truth = _image()[:, :, 0] > 0
    for outputs in (whole, parts):
        mask = decode(outputs, spec, place, (100, 200), 0.5).pred_masks[0].numpy()
        assert (mask & truth).sum() / (mask | truth).sum() > 0.75


def test_color_and_normalization():
    image = np.zeros((10, 10, 3), np.uint8)
    image[:, :, 2] = 255  # red
    values, _ = prepare(image, _spec(image_size=10, color="RGB", mean=(55, 0, 0), std=(100, 1, 1)))
    assert values[0, :, 0, 0].tolist() == [2, 0, 0]
    values, _ = prepare(image, _spec(image_size=10, color="BGR"))
    assert values[0, :, 0, 0].tolist() == [0, 0, 255]


def _decode(boxes, scores, threshold=0.5, **options):
    outputs = {"boxes": np.float32([boxes]), "scores": np.float32([scores])}
    found = decode(outputs, _spec(**options), (1, 1, 0, 0), (64, 64), threshold)
    return list(zip(found.pred_classes.tolist(), [round(s, 2) for s in found.scores.tolist()]))


def test_duplicates_classes_and_limits():
    boxes = [[0, 0, 10, 10], [1, 0, 11, 10], [30, 30, 40, 40]]
    scores = [[0.7, 0.6], [0.9, 0.1], [0.2, 0.8]]
    assert _decode(boxes, scores) == [(0, 0.9), (1, 0.8), (0, 0.7), (1, 0.6)]
    assert _decode(boxes, scores, nms_iou=0.5) == [(0, 0.9), (1, 0.8), (1, 0.6)]  # classes are kept apart
    assert _decode(boxes, scores, nms_iou=0.5, several_classes=False) == [(0, 0.9), (1, 0.8)]
    assert _decode(boxes, scores, max_detections=1) == [(0, 0.9)]
    assert _decode(boxes, scores, threshold=0.95, nms_iou=0.5) == []
    assert _decode([[70, 0, 90, 10]], [[0.9, 0]]) == []  # completely outside of the image
    assert _decode([[5, -9, 60, 0.4]], [[0.9, 0]]) == []  # in the padding, only a sliver is left
    assert _decode([[5, 0, 6, 1]], [[0.9, 0]]) == [(0, 0.9)]  # one pixel


def test_spec_survives_json():
    spec = _spec(mean=(1, 2, 3), nms_iou=0.6)
    assert CandidateSpec.from_dict(json.loads(json.dumps(spec.as_dict()))) == spec
    assert output_names(False) == ["boxes", "scores"]
    assert output_names("parts")[2:] == ["mask_weights", "mask_parts"]


def test_exported_nanodet_gives_the_same_detections(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import torch

    from alchemydetect.core.backends import nanodet_backend
    from alchemydetect.core.exporter import resolve_model_dir, run_onnx_export
    from alchemydetect.core.model_info import write_model_info
    from alchemydetect.third_party.nanodet import NanoDetPlus
    from alchemydetect.workers.deploy_inference_worker import DeployInferenceWorker

    torch.manual_seed(0)
    model = NanoDetPlus("1.0x", 2)
    torch.nn.init.constant_(model.head.gfl_cls[0].bias, 0)  # an untrained model that detects something
    settings = {"width": "1.0x", "num_classes": 2, "image_size": 64}
    torch.save({"state_dict": model.state_dict(), **settings}, tmp_path / "model_final.pth")
    (tmp_path / "class_names.json").write_text('["a", "b"]')
    write_model_info(tmp_path, "nanodet", "NanoDet-Plus (m, 320)")
    options = {"opset": 17, "input_size": (1, 1), "fp16": False, "dynamic_axes": False, "validate": True}
    files = run_onnx_export(resolve_model_dir(tmp_path / "model_final.pth"), tmp_path / "out", options, lambda m: None)
    assert all((tmp_path / "out" / name).exists() for name in ("model.onnx", "model_info.json", "class_names.json"))
    metadata = json.loads(open(files[-1]).read())
    assert metadata["class_names"] == ["a", "b"] and "license" not in metadata

    image = np.random.default_rng(0).integers(0, 255, (50, 80, 3), dtype=np.uint8)
    original = nanodet_backend.load_detector(str(tmp_path / "model_final.pth"), 0.3, "cpu")(image)
    worker = DeployInferenceWorker(str(tmp_path / "out" / "model.onnx"), metadata, [], threshold=0.3, device="cpu")
    exported = worker._setup()[0](image)
    assert len(original) == len(exported) > 0
    assert torch.allclose(original.pred_boxes.tensor, exported.pred_boxes.tensor, atol=0.05)
    assert torch.allclose(original.scores, exported.scores, atol=1e-4)


@pytest.mark.parametrize("name", ["OnnxRuntimeInferencer", "TensorRTInferencer"])
def test_both_runtimes_use_the_candidates(name, monkeypatch):
    from alchemydetect.core import runtime_inferencer

    kind = getattr(runtime_inferencer, name)
    inferencer = kind.__new__(kind)  # without a real model
    metadata = {"candidates": _spec().as_dict(), "score_thresh": None, "preprocessing": {}}
    runtime_inferencer._RuntimeInferencer.__init__(inferencer, metadata)
    outputs = [("scores", np.float32([[[0.9]]])), ("boxes", np.float32([[[0, 0, 32, 32]]]))]
    monkeypatch.setattr(inferencer, "_run", lambda values: outputs if values.shape == (1, 3, 64, 64) else None)
    found = inferencer.infer(_image(), 0.5)
    assert found.pred_boxes.tensor.tolist() == [[0, 0, 100, 50]]
