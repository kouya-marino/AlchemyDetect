"""Export trained models to deployment formats (ONNX and TensorRT).

The heavy work (torch / detectron2 / onnx imports) is done lazily inside the
functions that need it, so the pure helpers — availability checks, path
resolution, sidecar copying and metadata building — stay importable (and
testable) on machines without torch or detectron2 installed.
"""

import importlib.util
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .backends import DETECTRON2
from .device import AUTO, resolve_device
from .model_info import MODEL_INFO_FILENAME, read_backend, read_model_info

# Bake a low score threshold into the exported model so the deployment runtime
# can apply the user's threshold freely; a high baked threshold would otherwise
# be a floor the runtime could never drop below.
EXPORT_SCORE_THRESH = 0.05

WEIGHTS_FILENAME = "model_final.pth"
CONFIG_FILENAME = "config.yaml"
CLASS_NAMES_FILENAME = "class_names.json"
METADATA_FILENAME = "export_metadata.json"
ONNX_FILENAME = "model.onnx"
ENGINE_FILENAME = "model.engine"


# --------------------------------------------------------------------------- #
# Availability checks (no imports of the heavy/optional packages themselves)
# --------------------------------------------------------------------------- #
def is_onnx_available():
    """Return True if the `onnx` package is importable."""
    return importlib.util.find_spec("onnx") is not None


def is_onnxruntime_available():
    """Return True if the `onnxruntime` package is importable."""
    return importlib.util.find_spec("onnxruntime") is not None


def is_tensorrt_available():
    """Return True if the `tensorrt` package is importable."""
    return importlib.util.find_spec("tensorrt") is not None


# --------------------------------------------------------------------------- #
# Path resolution and sidecar handling (pure filesystem, no torch)
# --------------------------------------------------------------------------- #
def resolve_model_dir(weights_path):
    """Resolve a model directory from a chosen weights file.

    Args:
        weights_path: Path to a ``.pth`` weights file (typically model_final.pth).

    Returns:
        Dict with keys ``model_dir``, ``weights_path``, ``config_path`` (None for other models than
        Detectron2's), ``backend`` and ``class_names_path`` (None if no class_names.json sits next
        to the weights).

    Raises:
        FileNotFoundError: If the weights file or its sibling config.yaml is missing.
    """
    weights = Path(weights_path)
    if not weights.is_file():
        raise FileNotFoundError(f"Weights file not found: {weights}")

    model_dir = weights.parent
    backend = read_backend(model_dir)
    config_path = model_dir / CONFIG_FILENAME
    if backend == DETECTRON2 and not config_path.is_file():
        raise FileNotFoundError(
            f"No {CONFIG_FILENAME} found next to the weights in {model_dir}. "
            "Export needs the Detectron2 config that was saved during training."
        )

    class_names_path = model_dir / CLASS_NAMES_FILENAME
    return {
        "model_dir": str(model_dir),
        "weights_path": str(weights),
        "config_path": str(config_path) if backend == DETECTRON2 else None,
        "backend": backend,
        "class_names_path": str(class_names_path) if class_names_path.is_file() else None,
    }


def read_class_names(model_dir):
    """Read class_names.json from a model directory, or [] if absent/invalid."""
    path = Path(model_dir) / CLASS_NAMES_FILENAME
    if not path.is_file():
        return []
    try:
        with open(path, "r") as f:
            names = json.load(f)
        return names if isinstance(names, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def detect_task_from_config(config_path):
    """Cheaply detect the task from a saved config.yaml without importing torch.

    Returns "instance_segmentation", "detection", or "unknown" (if PyYAML is
    unavailable or the file can't be parsed). The authoritative task is recorded
    in export metadata at export time; this is only a GUI heads-up.
    """
    try:
        import yaml
    except ImportError:
        return "unknown"
    try:
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        return "instance_segmentation" if cfg.get("MODEL", {}).get("MASK_ON") else "detection"
    except (OSError, yaml.YAMLError, AttributeError):
        return "unknown"


def copy_sidecar_files(model_dir, output_dir):
    """Copy config.yaml, class_names.json and model_info.json from model_dir into output_dir.

    Returns:
        List of destination paths that were actually copied.
    """
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    copied = []
    for filename in (CONFIG_FILENAME, CLASS_NAMES_FILENAME, MODEL_INFO_FILENAME):
        src = model_dir / filename
        if src.is_file():
            dest = output_dir / filename
            shutil.copy2(src, dest)
            copied.append(str(dest))
    return copied


def _alchemydetect_version():
    """Return the installed alchemydetect version, or 'unknown'."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("alchemydetect")
        except PackageNotFoundError:
            return "unknown"
    except ImportError:
        return "unknown"


def build_export_metadata(
    *,
    model_format,
    opset,
    input_size,
    fp16,
    dynamic_axes,
    task,
    class_names,
    output_names,
    output_roles,
    preprocessing,
    score_thresh=None,
    timestamp=None,
):
    """Build a serializable metadata dict describing an exported model.

    This is pure (no torch / detectron2) so it can be unit tested. It records
    everything the deployment runtime needs to reproduce preprocessing and to
    map the model's output tensors back to boxes / scores / classes / masks.

    Args:
        model_format: "onnx" or "tensorrt".
        opset: ONNX opset version used.
        input_size: (height, width) the model was traced with.
        fp16: Whether fp16 conversion was applied.
        dynamic_axes: Whether dynamic height/width/detection axes were enabled.
        task: "detection" or "instance_segmentation".
        class_names: List of class name strings (ordered by contiguous class id).
        output_names: Ordered ONNX output tensor names.
        output_roles: Semantic role per output ("boxes"/"scores"/"classes"/"masks"/"unknown").
        preprocessing: Dict with pixel_mean, pixel_std, input_format, min_size, max_size.
        timestamp: Optional ISO timestamp; defaults to now (UTC).
    """
    height, width = input_size
    return {
        "format": model_format,
        "opset": opset,
        "input_size": [int(height), int(width)],
        "fp16": bool(fp16),
        "dynamic_axes": bool(dynamic_axes),
        "score_thresh": score_thresh,
        "task": task,
        "class_names": list(class_names),
        "input_name": "image",
        "output_names": list(output_names),
        "output_roles": list(output_roles),
        "preprocessing": preprocessing,
        "alchemydetect_version": _alchemydetect_version(),
        "created": timestamp or datetime.now(timezone.utc).isoformat(),
    }


# --------------------------------------------------------------------------- #
# Heavy export path (torch / detectron2 / onnx imported lazily inside)
# --------------------------------------------------------------------------- #
def _classify_outputs(specs):
    """Assign roles/names to traced outputs from their (shape, is_floating) specs.

    Detectron2 flattens an Instances into per-detection tensors (boxes (N,4),
    scores (N,), classes (N,), optional masks (N,...,H,W)) plus an auxiliary
    image-size tensor of shape (2,). We key off the box count N to identify the
    per-detection tensors, assign exactly one of each role, and treat everything
    else (e.g. the image size) as 'ignore'. Names are made unique so duplicate
    roles can never collide when looked up by name at runtime.

    Args:
        specs: list of (shape_tuple, is_floating_bool), one per output tensor.

    Returns:
        (names, roles) parallel lists.
    """
    box_count = None
    for shape, _ in specs:
        if len(shape) == 2 and shape[-1] == 4:
            box_count = shape[0]
            break

    used = set()

    def unique(base):
        name = base
        i = 1
        while name in used:
            name = f"{base}_{i}"
            i += 1
        used.add(name)
        return name

    have = {"boxes": False, "scores": False, "classes": False, "masks": False}
    names, roles = [], []
    for i, (shape, is_floating) in enumerate(specs):
        ndim = len(shape)
        per_detection = box_count is not None and ndim >= 1 and shape[0] == box_count
        role, base = "ignore", f"output_{i}"
        if ndim == 2 and shape[-1] == 4 and not have["boxes"]:
            role, base, have["boxes"] = "boxes", "pred_boxes", True
        elif ndim == 1 and per_detection and is_floating and not have["scores"]:
            role, base, have["scores"] = "scores", "scores", True
        elif ndim == 1 and per_detection and not is_floating and not have["classes"]:
            role, base, have["classes"] = "classes", "pred_classes", True
        elif ndim >= 3 and per_detection and not have["masks"]:
            role, base, have["masks"] = "masks", "pred_masks", True
        names.append(unique(base))
        roles.append(role)
    return names, roles


def _infer_output_roles(outputs):
    """Map traced output tensors to semantic roles (see _classify_outputs)."""
    import torch

    specs = []
    for t in outputs:
        if hasattr(t, "dim"):
            specs.append((tuple(int(s) for s in t.shape), bool(torch.is_floating_point(t))))
        else:
            specs.append(((), False))
    return _classify_outputs(specs)


def _build_preprocessing(cfg):
    """Extract the preprocessing parameters the runtime needs from a cfg."""
    return {
        "pixel_mean": [float(x) for x in cfg.MODEL.PIXEL_MEAN],
        "pixel_std": [float(x) for x in cfg.MODEL.PIXEL_STD],
        "input_format": cfg.INPUT.FORMAT,
        "min_size": int(cfg.INPUT.MIN_SIZE_TEST),
        "max_size": int(cfg.INPUT.MAX_SIZE_TEST),
    }


def export_onnx(
    config_path,
    weights_path,
    output_path,
    opset,
    input_size,
    fp16,
    dynamic_axes,
    log_fn,
    score_thresh=EXPORT_SCORE_THRESH,
    device=AUTO,
):
    """Trace a Detectron2 model and export it to ONNX.

    Mirrors detectron2's official tools/deploy/export_model.py tracing route:
    GeneralizedRCNN models are wrapped so inference runs without postprocessing,
    other meta-architectures (e.g. RetinaNet) are traced directly.

    Args:
        config_path: Saved config.yaml path.
        weights_path: .pth weights path.
        output_path: Where to write model.onnx.
        opset: ONNX opset version.
        input_size: (height, width) to trace with.
        fp16: If True, convert the ONNX graph to fp16 (requires onnx package).
        dynamic_axes: If True, mark height/width and detection count as dynamic.
        log_fn: Callable(str) for progress messages.
        score_thresh: Confidence threshold baked into the exported model. Detections
            below it are dropped by the model, so the deployment runtime can only
            filter above it. Lower = more flexible at deploy time.
        device: Device to trace the model on: "auto", "cuda" or "cpu".

    Returns:
        Dict with output_path, output_names, output_roles, task, preprocessing.

    Raises:
        RuntimeError: If the `onnx` package is not installed (torch.onnx.export
            requires it to serialize the graph).
    """
    if not is_onnx_available():
        raise RuntimeError(
            "ONNX export requires the 'onnx' package, which is not installed.\n"
            "Install the export extras with:  pip install alchemydetect[export]"
        )

    import torch
    from detectron2.export import TracingAdapter
    from detectron2.modeling import GeneralizedRCNN

    from alchemydetect.core.inferencer import load_predictor

    # Resolved here, in the child process, never in the GUI process.
    device = resolve_device(device)
    log_fn(f"Loading model and config (device: {device}, score threshold: {score_thresh})...")
    predictor, cfg = load_predictor(config_path, weights_path, threshold=score_thresh, device=device)
    model = predictor.model
    model.eval()

    task = "instance_segmentation" if cfg.MODEL.MASK_ON else "detection"
    preprocessing = _build_preprocessing(cfg)

    height, width = input_size
    # A representative raw image in the model's expected (C, H, W) 0-255 range;
    # the model applies normalization/padding internally during tracing.
    sample = torch.rand(3, height, width, device=device) * 255.0
    sample_inputs = [{"image": sample}]

    if isinstance(model, GeneralizedRCNN):
        log_fn("Wrapping GeneralizedRCNN for tracing (do_postprocess=False)...")

        def inference(model, inputs):
            instances = model.inference(inputs, do_postprocess=False)[0]
            return [{"instances": instances}]

        adapter = TracingAdapter(model, sample_inputs, inference)
    else:
        log_fn(f"Tracing meta-arch '{cfg.MODEL.META_ARCHITECTURE}' directly...")
        adapter = TracingAdapter(model, sample_inputs)

    adapter.eval()

    log_fn("Running a trace pass to determine output layout...")
    with torch.no_grad():
        eager_outputs = adapter(*adapter.flattened_inputs)
    if not isinstance(eager_outputs, (tuple, list)):
        eager_outputs = (eager_outputs,)
    output_names, output_roles = _infer_output_roles(eager_outputs)
    log_fn(f"Outputs: {list(zip(output_names, output_roles))}")

    axes = None
    if dynamic_axes:
        axes = {"image": {1: "height", 2: "width"}}
        for name in output_names:
            axes[name] = {0: "num_detections"}

    log_fn(f"Exporting ONNX (opset {opset})...")
    with torch.no_grad():
        torch.onnx.export(
            adapter,
            adapter.flattened_inputs,
            output_path,
            opset_version=opset,
            input_names=["image"],
            output_names=output_names,
            dynamic_axes=axes,
        )
    log_fn(f"Wrote {output_path}")

    fp16 = fp16 and _convert_fp16(output_path, log_fn)

    return {
        "output_path": output_path,
        "output_names": output_names,
        "output_roles": output_roles,
        "task": task,
        "preprocessing": preprocessing,
        "fp16": fp16,
    }


def _convert_fp16(onnx_path, log_fn):
    """Convert an ONNX model to fp16, keeping the fp32 model if the result is invalid.

    onnxconverter-common's float16 pass does not reliably handle complex graphs
    (e.g. Detectron2 detectors): it can emit type-mismatched Cast nodes that fail
    to load. To never ship a broken model, we convert to a temp file, verify it
    actually loads, and only then replace the original — otherwise we keep fp32.

    Returns:
        Whether the model is fp16 now.
    """
    if not is_onnx_available():
        log_fn("onnx package not installed; skipping fp16 conversion.")
        return False
    try:
        import onnx
        from onnxconverter_common import float16
    except ImportError:
        log_fn("onnxconverter-common not installed; skipping fp16 conversion.")
        return False

    log_fn("Converting ONNX graph to fp16...")
    tmp_path = onnx_path + ".fp16.tmp"
    try:
        model = onnx.load(onnx_path)
        # keep_io_types=True leaves the input/output tensors as float32 so the
        # deployment runtime's float32 preprocessing still feeds the model correctly.
        fp16_model = float16.convert_float_to_float16(model, keep_io_types=True)
        onnx.save(fp16_model, tmp_path)
        # Verify the fp16 graph actually loads before replacing the fp32 model.
        if is_onnxruntime_available():
            import onnxruntime as ort

            ort.InferenceSession(tmp_path, providers=["CPUExecutionProvider"])
        else:
            onnx.checker.check_model(tmp_path)
        os.replace(tmp_path, onnx_path)
        log_fn("fp16 conversion complete.")
        return True
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        log_fn(
            "fp16 conversion produced an invalid graph for this model; keeping fp32. "
            f"({type(e).__name__}: {str(e)[:150]})"
        )
        return False


def validate_onnx(onnx_path, input_size, log_fn, batched=False):
    """Optionally run one random input through onnxruntime to sanity-check the graph.

    Returns:
        Dict of {output_name: shape} on success, or None if onnxruntime is absent.
    """
    if not is_onnxruntime_available():
        log_fn("onnxruntime not installed; skipping validation.")
        return None

    import numpy as np
    import onnxruntime as ort

    log_fn("Validating with onnxruntime...")
    try:
        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        height, width = input_size
        shape = (1, 3, height, width) if batched else (3, height, width)
        dummy = (np.random.rand(*shape) * 255.0).astype(np.float32)
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: dummy})
    except Exception as e:
        # Validation is a best-effort sanity check run after the artifacts are
        # already written; never fail the whole export because of it.
        log_fn(f"Validation could not run (model still written): {type(e).__name__}: {str(e)[:150]}")
        return None

    shapes = {}
    for meta, arr in zip(session.get_outputs(), outputs):
        shapes[meta.name] = list(arr.shape)
        log_fn(f"  {meta.name}: {list(arr.shape)}")
    return shapes


def run_onnx_export(resolved, output_dir, options, log_fn):
    """Orchestrate a full ONNX export: trace, write metadata, copy sidecars, validate.

    Args:
        resolved: Dict from resolve_model_dir (model_dir, weights_path, config_path, ...).
        output_dir: Destination directory for export artifacts.
        options: Dict with opset, input_size (h, w), fp16, dynamic_axes, validate.
        log_fn: Callable(str) for progress messages.

    Returns:
        List of artifact file paths written.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = str(output_dir / ONNX_FILENAME)
    if resolved["backend"] != DETECTRON2:
        return _export_candidates(resolved, output_dir, onnx_path, options, log_fn)
    result = export_onnx(
        config_path=resolved["config_path"],
        weights_path=resolved["weights_path"],
        output_path=onnx_path,
        opset=options["opset"],
        input_size=options["input_size"],
        fp16=options["fp16"],
        dynamic_axes=options["dynamic_axes"],
        log_fn=log_fn,
        score_thresh=options.get("score_thresh", EXPORT_SCORE_THRESH),
        device=options.get("device", AUTO),
    )

    artifacts = [onnx_path]
    artifacts.extend(copy_sidecar_files(resolved["model_dir"], output_dir))

    metadata = build_export_metadata(
        model_format="onnx",
        opset=options["opset"],
        input_size=options["input_size"],
        fp16=result["fp16"],
        dynamic_axes=options["dynamic_axes"],
        task=result["task"],
        class_names=read_class_names(resolved["model_dir"]),
        output_names=result["output_names"],
        output_roles=result["output_roles"],
        preprocessing=result["preprocessing"],
        score_thresh=options.get("score_thresh", EXPORT_SCORE_THRESH),
    )
    metadata_path = str(output_dir / METADATA_FILENAME)
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    log_fn(f"Wrote {metadata_path}")
    artifacts.append(metadata_path)

    if options.get("validate"):
        validate_onnx(onnx_path, options["input_size"], log_fn)

    return artifacts


def _export_candidates(resolved, output_dir, onnx_path, options, log_fn):
    """Export a model of another backend than Detectron2. See ``candidates`` for the outputs."""
    if not is_onnx_available():
        raise RuntimeError(
            "ONNX export requires the 'onnx' package, which is not installed.\n"
            "Install the export extras with:  pip install alchemydetect[export]"
        )
    import torch

    from .backends import get_backend
    from .candidates import output_names

    backend = get_backend(resolved["backend"])
    missing = backend.missing_packages()
    if missing:
        raise RuntimeError(missing)
    log_fn("Loading model...")
    graph, spec, masks = backend.export_graph(resolved["weights_path"])
    names, size = output_names(masks), spec.image_size
    log_fn(f"Exporting ONNX (opset {options['opset']}, input {size} x {size})...")
    with torch.no_grad():
        torch.onnx.export(
            graph.eval(),
            torch.zeros(1, 3, size, size),
            onnx_path,
            opset_version=options["opset"],
            input_names=["image"],
            output_names=names,
        )
    log_fn(f"Wrote {onnx_path}")
    fp16 = options["fp16"] and _convert_fp16(onnx_path, log_fn)

    artifacts = [onnx_path, *copy_sidecar_files(resolved["model_dir"], output_dir)]
    metadata = build_export_metadata(
        model_format="onnx",
        opset=options["opset"],
        input_size=(size, size),
        fp16=fp16,
        dynamic_axes=False,
        task="instance_segmentation" if masks else "detection",
        class_names=read_class_names(resolved["model_dir"]),
        output_names=names,
        output_roles=names,
        preprocessing={},
    )
    metadata["candidates"] = spec.as_dict()
    model_license = read_model_license(resolved["model_dir"])
    if model_license:
        metadata["license"] = model_license
        log_fn(f"Note: this model type is under {model_license}. Check if it covers your use of the exported model.")
    metadata_path = output_dir / METADATA_FILENAME
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log_fn(f"Wrote {metadata_path}")
    if options.get("validate"):
        validate_onnx(onnx_path, (size, size), log_fn, batched=True)
    return [*artifacts, str(metadata_path)]


def read_model_license(model_dir):
    """Return the license of a model type if it is not a permissive one, otherwise None."""
    from .model_catalog import MODEL_ZOO

    return MODEL_ZOO.get(read_model_info(model_dir).get("model_name"), {}).get("license")


# --------------------------------------------------------------------------- #
# TensorRT export (ONNX -> engine), gated behind a local TensorRT install
# --------------------------------------------------------------------------- #
def export_tensorrt(onnx_path, engine_path, fp16, workspace_gb, input_size, log_fn):
    """Build a serialized TensorRT engine from an ONNX model.

    Args:
        onnx_path: Path to an existing model.onnx.
        engine_path: Where to write the serialized engine.
        fp16: Build with FP16 if the platform supports it.
        workspace_gb: Builder workspace memory pool limit, in GB.
        input_size: (height, width) used as the optimization profile's opt shape
            when the ONNX input has dynamic spatial dimensions.
        log_fn: Callable(str) for progress messages.

    Raises:
        RuntimeError: If TensorRT is unavailable, ONNX parsing fails, or the
            engine build returns nothing.
    """
    if not is_tensorrt_available():
        raise RuntimeError(
            "TensorRT export requires the 'tensorrt' package, which is not installed.\n"
            "TensorRT is not pip-installable from this project — install it manually to "
            "match your CUDA/cuDNN versions (see INSTALL.md)."
        )

    import tensorrt as trt

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, trt_logger)

    log_fn("Parsing ONNX into a TensorRT network...")
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TensorRT failed to parse ONNX: {errors}")

    config = builder.create_builder_config()
    workspace_bytes = int(workspace_gb * (1 << 30))
    try:
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    except AttributeError:  # older TensorRT
        config.max_workspace_size = workspace_bytes

    if fp16:
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            log_fn("FP16 enabled.")
        else:
            log_fn("Platform has no fast FP16 support; building in FP32.")

    # Dynamic input dims need an optimization profile (min/opt/max shapes).
    inp = network.get_input(0)
    dims = list(inp.shape)
    if any(d == -1 for d in dims):
        channels = dims[0] if dims[0] != -1 else 3
        height, width = input_size
        profile = builder.create_optimization_profile()
        profile.set_shape(
            inp.name,
            (channels, 256, 256),
            (channels, height, width),
            (channels, max(height, 1344), max(width, 1344)),
        )
        config.add_optimization_profile(profile)
        log_fn(f"Added optimization profile for dynamic input '{inp.name}'.")

    log_fn("Building TensorRT engine (this can take several minutes)...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed (build_serialized_network returned None).")
    with open(engine_path, "wb") as f:
        f.write(serialized)
    log_fn(f"Wrote {engine_path}")
    return engine_path


def run_tensorrt_export(resolved, output_dir, options, log_fn):
    """Orchestrate a TensorRT export: build the ONNX first, then the engine.

    The intermediate model.onnx and the shared export_metadata.json are kept so
    the Deploy tab can run either artifact.

    Returns:
        List of artifact file paths written (onnx, sidecars, metadata, engine).
    """
    if not is_tensorrt_available():
        raise RuntimeError(
            "TensorRT export requires the 'tensorrt' package, which is not installed.\n"
            "Install it manually to match your CUDA/cuDNN versions (see INSTALL.md)."
        )

    output_dir = Path(output_dir)
    log_fn("Step 1/2 — exporting ONNX...")
    # The intermediate ONNX stays fp32; FP16 is applied only at the engine build,
    # where it actually belongs (fp16-converting the ONNX is fragile and redundant).
    onnx_options = dict(options)
    onnx_options["fp16"] = False
    artifacts = run_onnx_export(resolved, output_dir, onnx_options, log_fn)

    log_fn("Step 2/2 — building TensorRT engine...")
    engine_path = export_tensorrt(
        onnx_path=str(output_dir / ONNX_FILENAME),
        engine_path=str(output_dir / ENGINE_FILENAME),
        fp16=options["fp16"],
        workspace_gb=options.get("workspace_gb", 4.0),
        input_size=options["input_size"],
        log_fn=log_fn,
    )

    # Record the engine build settings in the shared metadata (the top-level
    # `fp16` describes the ONNX, which is always fp32 for the TensorRT path).
    metadata_path = output_dir / METADATA_FILENAME
    try:
        meta = json.loads(metadata_path.read_text())
        meta["engine"] = {"fp16": bool(options["fp16"]), "workspace_gb": options.get("workspace_gb", 4.0)}
        metadata_path.write_text(json.dumps(meta, indent=2))
    except (OSError, json.JSONDecodeError):
        pass

    artifacts.append(engine_path)
    return artifacts
