"""Shared results panel + navigation for inference-style tabs.

Mixed into tabs that display per-image detection results (Inference, Deploy). The
host QWidget calls ``_build_results_panel()`` while building its UI and maintains
``self._results`` (list of ``(path, instances, annotated_rgb, detection_ms)``),
``self._current_idx`` and ``self._class_names``. It calls ``_start_run()`` when a run starts
and ``_finish_run()`` when it ends, so the results can be saved with the settings of that run.
"""

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from alchemydetect.core.model_info import read_model_info
from alchemydetect.core.verdict import ng_detections

from .class_dialog import NgClassDialog
from .image_viewer import ImageViewer


class ResultsViewerMixin:
    """Image viewer + detections table + prev/next navigation, shared across tabs."""

    def _build_results_panel(self, extra_widgets=()):
        """Build and return the results splitter (image viewer | table + nav).

        Args:
            extra_widgets: optional widgets to insert between the info label and the
                timing label (e.g. the Deploy tab's runtime-provider label).
        """
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self._image_viewer = ImageViewer()
        splitter.addWidget(self._image_viewer)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        self._ng_classes = []  # of the loaded model; empty: no verdict
        self._results_are_current = False  # whether the results come from the loaded model
        self._suggested_threshold = None
        self._failed_images = 0

        verdict_row = QHBoxLayout()
        self._verdict_label = QLabel("")
        verdict_row.addWidget(self._verdict_label)
        self._reason_label = QLabel("")
        self._reason_label.setWordWrap(True)
        verdict_row.addWidget(self._reason_label, stretch=1)
        self._ng_btn = QPushButton("NG Classes...")
        self._ng_btn.setToolTip("Choose which classes make an image NG")
        self._ng_btn.setEnabled(False)
        self._ng_btn.clicked.connect(self._on_choose_ng_classes)
        verdict_row.addWidget(self._ng_btn)
        right_layout.addLayout(verdict_row)

        self._summary_label = QLabel("")
        self._summary_label.setWordWrap(True)
        right_layout.addWidget(self._summary_label)

        self._info_label = QLabel("")
        right_layout.addWidget(self._info_label)

        for widget in extra_widgets:
            right_layout.addWidget(widget)

        self._timing_label = QLabel("")
        self._timing_label.setStyleSheet("color: #1565c0; font-weight: bold;")
        right_layout.addWidget(self._timing_label)

        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Class", "Score", "BBox"])
        self._table.horizontalHeader().setStretchLastSection(True)
        right_layout.addWidget(self._table)

        nav_row = QHBoxLayout()
        self._prev_btn = QPushButton("< Prev")
        self._prev_btn.setEnabled(False)
        self._prev_btn.clicked.connect(self._on_prev)
        nav_row.addWidget(self._prev_btn)

        self._nav_label = QLabel("")
        self._nav_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        nav_row.addWidget(self._nav_label)

        self._next_btn = QPushButton("Next >")
        self._next_btn.setEnabled(False)
        self._next_btn.clicked.connect(self._on_next)
        nav_row.addWidget(self._next_btn)

        right_layout.addLayout(nav_row)

        self._run_info = {}
        self._save_btn = QPushButton("Save Predictions...")
        self._save_btn.setToolTip(
            "Save all results as COCO JSON or CSV.\n"
            "To review them as draft annotations, run with a low threshold (about 0.1) first,\n"
            "so that doubtful detections are included."
        )
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(self._on_save_predictions)
        right_layout.addWidget(self._save_btn)

        splitter.addWidget(right_panel)
        splitter.setSizes([700, 300])
        return splitter

    def _build_suggested_button(self):
        """Button next to the threshold, shown if validation suggested a value for the model."""
        self._suggested_btn = QPushButton("")
        self._suggested_btn.setToolTip("The threshold that gave the best NG / OK verdict on the validation images")
        self._suggested_btn.setVisible(False)
        self._suggested_btn.clicked.connect(lambda: self._threshold_spin.setValue(self._suggested_threshold))
        return self._suggested_btn

    def _build_inner_boxes_check(self):
        """Checkbox next to the threshold. It applies from the next run on, like the threshold."""
        self._inner_boxes_check = QCheckBox("Remove inner boxes")
        self._inner_boxes_check.setToolTip(
            "Removes a box if at least half of it lies inside a box of the same class with a higher score.\n"
            "Useful if a large object gets several boxes, for example on tiles. It doesn't change the\n"
            "NG / OK verdict. Leave it off if small objects can lie inside large ones of the same class."
        )
        return self._inner_boxes_check

    def _load_verdict_settings(self, model_path):
        """Read the NG classes and suggested threshold saved with a model. Call after loading its classes."""
        self._results_are_current = False
        info = read_model_info(Path(model_path).parent)
        self._ng_classes = [name for name in info.get("ng_classes") or [] if name in self._class_names]
        self._suggested_threshold = info.get("suggested_threshold")
        self._suggested_btn.setVisible(self._suggested_threshold is not None)
        if self._suggested_threshold is not None:
            self._suggested_btn.setText(f"Use suggested {self._suggested_threshold:.2f}")
        self._ng_btn.setEnabled(bool(self._class_names))

    def _on_choose_ng_classes(self):
        dialog = NgClassDialog(self._class_names, self._ng_classes, self)
        if dialog.exec():
            self._ng_classes = dialog.ng_classes()
            if self._results_are_current:
                self._run_info["ng_classes"] = list(self._ng_classes)
                if self._results:
                    self._show_result(self._current_idx)
                self._update_summary()

    def _ng_detections(self, instances):
        """Indices of the detections that make an image NG, with the settings of the run."""
        names = [self._class_name(cls) for cls in instances.pred_classes.tolist()]
        return ng_detections(
            names, instances.scores.tolist(), self._run_info["ng_classes"], self._run_info["threshold"]
        )

    def _class_name(self, class_index):
        names = self._run_info["class_names"]
        if 0 <= class_index < len(names):
            return names[class_index]
        return str(class_index) if class_index >= 0 else "?"

    def _show_verdict(self, instances):
        """Show the verdict of one image. Returns the detections that caused it."""
        if not self._run_info["ng_classes"]:
            self._verdict_label.setText("")
            self._verdict_label.setStyleSheet("")
            self._reason_label.setText("")
            return []
        hits = self._ng_detections(instances)
        color, text = ("#c62828", "NG") if hits else ("#2e7d32", "OK")
        self._verdict_label.setText(text)
        self._verdict_label.setStyleSheet(
            f"background: {color}; color: white; font-size: 20px; font-weight: bold; padding: 4px 14px;"
        )
        reasons = [f"{self._class_name(int(instances.pred_classes[i]))} {float(instances.scores[i]):.2f}" for i in hits]
        self._reason_label.setText(", ".join(reasons[:5]) + (f" and {len(hits) - 5} more" if len(hits) > 5 else ""))
        return hits

    def _update_summary(self):
        """Show the totals of the run. Failed images are listed, so that they can't be taken for OK."""
        parts = []
        if self._run_info["ng_classes"] and self._results:
            ng = sum(bool(self._ng_detections(instances)) for _, instances, *_ in self._results)
            parts.append(f"{ng} NG, {len(self._results) - ng} OK")
        if self._failed_images:
            parts.append(f"{self._failed_images} failed without a verdict, see the log")
        self._summary_label.setText(" | ".join(parts))
        self._summary_label.setStyleSheet("color: #c62828; font-weight: bold;" if self._failed_images else "")

    def _start_run(self, model_path, threshold):
        """Remember the settings of this run; the tab may load another model before saving."""
        self._run_info = {
            "model": Path(model_path).name,
            "threshold": round(threshold, 4),
            "class_names": list(self._class_names),
            "ng_classes": list(self._ng_classes),
            "inner_boxes_removed": self._inner_boxes_check.isChecked(),
        }
        self._results_are_current = True
        self._save_btn.setEnabled(False)
        self._failed_images = 0
        self._verdict_label.setText("")
        self._verdict_label.setStyleSheet("")
        self._reason_label.setText("")
        self._summary_label.setText("")

    def _finish_run(self):
        self._update_summary()
        self._save_btn.setEnabled(bool(self._results))

    def _on_save_predictions(self):
        path, selected_filter = QFileDialog.getSaveFileName(
            self, "Save Predictions", "predictions.json", "COCO JSON (*.json);;CSV (*.csv)"
        )
        if not path:
            return
        if not Path(path).suffix:
            path += ".csv" if "csv" in selected_filter else ".json"

        from alchemydetect.core.prediction_writer import PredictionSaveError, build_predictions, write_predictions

        try:
            predictions = build_predictions(self._results, **self._run_info)
            write_predictions(predictions, path)
        except (PredictionSaveError, OSError) as e:
            QMessageBox.critical(self, "Save Predictions", str(e))
            return

        num_detections, num_images = len(predictions["annotations"]), len(predictions["images"])
        message = f"Saved {num_detections} detections in {num_images} images to:\n{path}"
        if self._run_info["class_names"]:
            QMessageBox.information(self, "Save Predictions", message)
        else:
            QMessageBox.warning(
                self,
                "Save Predictions",
                f"{message}\n\nThis model has no class_names.json, so the classes are named "
                "class_0, class_1 and so on. Rename them before using the file with other labels.",
            )

    def _on_result(self, image_path, instances, annotated_rgb, detection_ms):
        self._results.append((image_path, instances, annotated_rgb, detection_ms))
        # Show the first result immediately, then update nav as more arrive.
        if len(self._results) == 1:
            self._show_result(0)

    def _show_result(self, idx):
        if idx < 0 or idx >= len(self._results):
            return
        self._current_idx = idx
        path, instances, annotated_rgb, detection_ms = self._results[idx]

        self._image_viewer.set_image_rgb(annotated_rgb)
        self._info_label.setText(f"{Path(path).name} — {len(instances)} detections")
        timing = f"Detection time: {detection_ms:.1f} ms"
        if detection_ms > 0:
            timing += f" ({1000.0 / detection_ms:.1f} FPS)"
        self._timing_label.setText(timing)

        self._table.setRowCount(len(instances))
        boxes = instances.pred_boxes.tensor.numpy() if instances.has("pred_boxes") else []
        scores = instances.scores.numpy() if instances.has("scores") else []
        classes = instances.pred_classes.numpy() if instances.has("pred_classes") else []
        hits = set(self._show_verdict(instances))

        for i in range(len(instances)):
            cls_id = int(classes[i]) if i < len(classes) else -1
            cls_text = self._class_name(cls_id)
            score_text = f"{scores[i]:.3f}" if i < len(scores) else "?"
            bbox_text = ""
            if i < len(boxes):
                b = boxes[i]
                bbox_text = f"[{b[0]:.0f}, {b[1]:.0f}, {b[2]:.0f}, {b[3]:.0f}]"

            self._table.setItem(i, 0, QTableWidgetItem(cls_text))
            self._table.setItem(i, 1, QTableWidgetItem(score_text))
            self._table.setItem(i, 2, QTableWidgetItem(bbox_text))
            if i in hits:
                for column in range(3):
                    self._table.item(i, column).setForeground(QColor("#c62828"))

        self._update_nav()

    def _update_nav(self):
        total = len(self._results)
        self._prev_btn.setEnabled(self._current_idx > 0)
        self._next_btn.setEnabled(self._current_idx < total - 1)
        self._nav_label.setText(f"{self._current_idx + 1} / {total}" if total > 0 else "")

    def _on_prev(self):
        self._show_result(self._current_idx - 1)

    def _on_next(self):
        self._show_result(self._current_idx + 1)
