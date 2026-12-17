"""Choice of the compute device: GPU, CPU, or the GPU if there is one.

PyTorch is only imported when a device is resolved. Do that in a worker, not in the GUI
process: a CUDA context there would conflict with training.
"""

AUTO, GPU, CPU = "auto", "cuda", "cpu"
NO_GPU_MESSAGE = "No usable NVIDIA GPU was found. Choose Auto or CPU as the device."


def resolve_device(choice):
    """Return "cuda" or "cpu" for a choice.

    Raises:
        RuntimeError: If the GPU was chosen but can't be used.
    """
    import torch

    available = torch.cuda.is_available()
    if choice == GPU and not available:
        raise RuntimeError(NO_GPU_MESSAGE)
    return CPU if choice == CPU or not available else GPU


def describe_device(device):
    """Text for the log and the device label."""
    if device != GPU:
        return "CPU"
    import torch

    memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    return f"GPU: {torch.cuda.get_device_name(0)} ({memory:.1f} GB)"
