"""Tests for the device choice."""

import pytest
import torch

from alchemydetect.core.device import AUTO, CPU, GPU, describe_device, resolve_device


@pytest.mark.parametrize(
    "choice, available, expected", [(AUTO, True, GPU), (AUTO, False, CPU), (GPU, True, GPU), (CPU, True, CPU)]
)
def test_resolve_device(monkeypatch, choice, available, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    assert resolve_device(choice) == expected


def test_gpu_without_a_gpu_is_an_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Choose Auto or CPU"):
        resolve_device(GPU)


def test_describe_cpu():
    assert describe_device(CPU) == "CPU"


def test_tensorrt_engine_is_refused_on_the_cpu():
    from alchemydetect.workers.deploy_inference_worker import DeployInferenceWorker

    with pytest.raises(RuntimeError, match="only run on a GPU"):
        DeployInferenceWorker("model.engine", {}, [], device=CPU)._setup()


def _fake_onnxruntime(monkeypatch, active):
    """Replace onnxruntime; ``active`` is the provider that works. Returns the requested providers."""
    import sys
    import types

    requested = []

    class Session:
        def __init__(self, path, providers):
            requested.append(providers)

        def get_providers(self):
            return [active]

        def get_inputs(self):
            return [types.SimpleNamespace(name="image")]

    module = types.SimpleNamespace(
        InferenceSession=Session,
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        set_default_logger_severity=lambda level: None,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    return requested


def test_onnx_runs_on_the_chosen_device(monkeypatch):
    from alchemydetect.core.runtime_inferencer import OnnxRuntimeInferencer

    requested = _fake_onnxruntime(monkeypatch, "CUDAExecutionProvider")
    assert OnnxRuntimeInferencer("m.onnx", {}, CPU).active_provider == "CPUExecutionProvider"
    assert requested == [["CPUExecutionProvider"]]
    assert OnnxRuntimeInferencer("m.onnx", {}, GPU).active_provider == "CUDAExecutionProvider"


def test_onnx_reports_a_gpu_that_does_not_work(monkeypatch):
    from alchemydetect.core.runtime_inferencer import OnnxRuntimeInferencer

    _fake_onnxruntime(monkeypatch, "CPUExecutionProvider")
    assert OnnxRuntimeInferencer("m.onnx", {}, AUTO).active_provider == "CPUExecutionProvider"
    with pytest.raises(RuntimeError, match="onnxruntime-gpu"):
        OnnxRuntimeInferencer("m.onnx", {}, GPU)
