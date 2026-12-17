"""Drop-down to choose the compute device."""

from PyQt6.QtWidgets import QComboBox

from alchemydetect.core.device import AUTO, CPU, GPU


class DeviceCombo(QComboBox):
    """Auto, GPU or CPU. ``currentData()`` is the choice for ``resolve_device``."""

    def __init__(self, parent=None):
        super().__init__(parent)
        for label, choice in (("Auto", AUTO), ("GPU", GPU), ("CPU", CPU)):
            self.addItem(label, choice)
        self.setToolTip("Auto uses the GPU if there is one, otherwise the CPU")
