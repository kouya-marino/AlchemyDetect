"""Dialogs to choose which classes are trained, and which of them make an image NG."""

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from alchemydetect.core.class_rules import ClassRule, check_rules

NAME, COUNT, TRAIN_AS, NG = range(4)


class ClassDialog(QDialog):
    """One row per labelled class. ``rules()`` returns {class name: ClassRule}."""

    def __init__(self, rules, groups, counts, parent=None):
        """
        Args:
            rules: Current {class name: ClassRule}.
            groups: {class name: group name} from the annotation file.
            counts: {class name: number of labelled objects}.
        """
        super().__init__(parent)
        self.setWindowTitle("Classes")
        self.resize(560, 420)
        self._groups = groups
        layout = QVBoxLayout(self)
        text = QLabel(
            'Classes with the same name under "Train as" become one class. Leave it empty to skip a class.\n'
            "Tick NG for classes that make an image NG. Without any, images get no NG / OK verdict.\n"
            "Your annotation files are not changed."
        )
        text.setWordWrap(True)
        layout.addWidget(text)

        self._table = QTableWidget(len(rules), 4)
        self._table.setHorizontalHeaderLabels(["Class", "Objects", "Train as", "NG"])
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setStretchLastSection(True)
        for row, name in enumerate(rules):
            for column, value in ((NAME, name), (COUNT, str(counts.get(name, 0)))):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._table.setItem(row, column, item)
        self._set_rules(rules)
        self._table.setColumnWidth(NAME, 160)
        self._table.setColumnWidth(TRAIN_AS, 160)
        layout.addWidget(self._table)

        buttons = QHBoxLayout()
        self._groups_btn = QPushButton("Use Class Groups")
        self._groups_btn.setToolTip("Train the groups saved in the annotation file (COCO supercategory)")
        self._groups_btn.setEnabled(any(group != name for name, group in groups.items()))
        self._groups_btn.clicked.connect(lambda: self._set_names(self._groups))
        buttons.addWidget(self._groups_btn)
        reset_btn = QPushButton("Train as Labelled")
        reset_btn.clicked.connect(lambda: self._set_names({name: name for name in self._groups}))
        buttons.addWidget(reset_btn)
        buttons.addStretch(1)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        buttons.addWidget(box)
        layout.addLayout(buttons)

    def rules(self):
        return {
            self._table.item(row, NAME).text(): ClassRule(
                self._table.item(row, TRAIN_AS).text().strip(),
                self._table.item(row, NG).checkState() == Qt.CheckState.Checked,
            )
            for row in range(self._table.rowCount())
        }

    def accept(self):
        try:
            check_rules(self.rules())
        except ValueError as e:
            QMessageBox.warning(self, "Classes", str(e))
            return
        super().accept()

    def _set_rules(self, rules):
        for row, rule in enumerate(rules.values()):
            self._table.setItem(row, TRAIN_AS, QTableWidgetItem(rule.train_as))
            item = QTableWidgetItem()
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if rule.is_ng else Qt.CheckState.Unchecked)
            self._table.setItem(row, NG, item)

    def _set_names(self, names):
        for row in range(self._table.rowCount()):
            self._table.item(row, TRAIN_AS).setText(names[self._table.item(row, NAME).text()])


class NgClassDialog(QDialog):
    """Checklist of the classes that make an image NG."""

    def __init__(self, class_names, ng_classes, parent=None):
        super().__init__(parent)
        self.setWindowTitle("NG Classes")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("An image is NG if one of the ticked classes is detected."))
        self._list = QListWidget()
        for name in class_names:
            item = QListWidgetItem(name)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if name in ng_classes else Qt.CheckState.Unchecked)
            self._list.addItem(item)
        layout.addWidget(self._list)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)

    def ng_classes(self):
        items = (self._list.item(i) for i in range(self._list.count()))
        return [item.text() for item in items if item.checkState() == Qt.CheckState.Checked]
