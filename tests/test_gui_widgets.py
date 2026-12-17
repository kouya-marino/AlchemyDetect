"""Tests for GUI widget modules (non-interactive)."""

import json
import os

import cv2
import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

# Ensure QApplication exists for widget tests
app = QApplication.instance() or QApplication([])


def test_log_viewer():
    from alchemydetect.gui.log_viewer import LogViewer

    viewer = LogViewer()
    viewer.append_log("Test message 1")
    viewer.append_log("Test message 2")
    text = viewer.toPlainText()
    assert "Test message 1" in text
    assert "Test message 2" in text

    viewer.clear_logs()
    assert viewer.toPlainText() == ""


def test_loss_plot():
    from alchemydetect.gui.loss_plot import LossPlot

    plot = LossPlot()
    plot.add_point(1, 2.5)
    plot.add_point(2, 1.8)
    assert plot._iterations == [1, 2]
    assert plot._losses == [2.5, 1.8]

    plot.clear_plot()
    assert plot._iterations == []
    assert plot._losses == []


def test_image_viewer():
    from alchemydetect.gui.image_viewer import ImageViewer

    viewer = ImageViewer()
    img = np.random.randint(0, 256, (50, 50, 3), dtype=np.uint8)
    viewer.set_image_rgb(img)
    assert viewer._current_pixmap is not None

    viewer.clear_image()
    assert viewer._current_pixmap is None


def test_image_viewer_none_image():
    from alchemydetect.gui.image_viewer import ImageViewer

    viewer = ImageViewer()
    viewer.set_image_rgb(None)
    assert viewer._current_pixmap is None


def test_train_tab_progress_bar():
    from alchemydetect.gui.train_tab import TrainTab

    tab = TrainTab()
    # Progress bar exists and is hidden until training starts
    assert tab._progress is not None
    assert not tab._progress.isVisible()


def test_train_tab_keeps_dataset_summary_on_start(coco_dataset, temp_dir, monkeypatch):
    # The summary used to be logged and then wiped before training started.
    from alchemydetect.gui.train_tab import TrainTab

    images_dir, json_path = coco_dataset
    tab = TrainTab()
    monkeypatch.setattr(tab._train_process, "start", lambda *args: None)
    tab._log_viewer.append_log("line from the previous run")
    tab._train_images_edit.setText(images_dir)
    tab._train_json_edit.setText(json_path)
    tab._output_dir_edit.setText(temp_dir)

    tab._on_start()
    tab._poll_timer.stop()

    text = tab._log_viewer.toPlainText()
    assert "--- Dataset Summary ---" in text
    assert "line from the previous run" not in text


def _split_dataset(temp_dir, count=10):
    images = [{"id": i, "file_name": f"{i}.jpg", "width": 50, "height": 50} for i in range(1, count + 1)]
    for img in images:
        cv2.imwrite(os.path.join(temp_dir, img["file_name"]), np.zeros((50, 50, 3), np.uint8))
    annotations = [
        {"id": i, "image_id": i, "category_id": 1, "bbox": [5, 5, 20, 20], "area": 400, "iscrowd": 0}
        for i in range(1, count + 1)
    ]
    json_path = os.path.join(temp_dir, "all.json")
    with open(json_path, "w") as f:
        json.dump({"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "cat"}]}, f)
    return json_path


def test_train_tab_split_and_exclude(temp_dir, monkeypatch):
    from alchemydetect.gui.train_tab import TrainTab

    tab = TrainTab()
    started = []
    monkeypatch.setattr(tab._train_process, "start", lambda *args: started.append(args))
    exclude_path = os.path.join(temp_dir, "exclude.txt")
    with open(exclude_path, "w", encoding="utf-8-sig") as f:  # as saved by Windows Notepad
        f.write("3.jpg\n4.jpg\n")
    tab._train_images_edit.setText(temp_dir)
    tab._train_json_edit.setText(_split_dataset(temp_dir))
    tab._val_json_edit.setText("ignored_when_splitting.json")
    tab._output_dir_edit.setText(os.path.join(temp_dir, "out"))
    tab._exclude_edit.setText(exclude_path)
    tab._folds_spin.setValue(4)
    tab._fold_spin.setValue(4)
    tab._split_check.setChecked(True)
    assert not tab._val_json_edit.isEnabled()

    tab._on_start()
    tab._poll_timer.stop()

    job = started[0][0]
    assert job.ng_classes is None and job.tiling is None and job.device == "auto"
    assert job.train_images == job.val_images == temp_dir
    names = []
    for path in (job.train_json, job.val_json):
        with open(path) as f:
            names.append({i["file_name"] for i in json.load(f)["images"]})
    assert len(names[0]) == 6 and len(names[1]) == 2
    assert not names[0] & names[1]
    assert not {"3.jpg", "4.jpg"} & (names[0] | names[1])
    assert "2 images, fold 4 of 4" in tab._log_viewer.toPlainText()


def test_train_tab_reports_bad_exclude_list(temp_dir, monkeypatch):
    from alchemydetect.gui import train_tab

    tab = train_tab.TrainTab()
    errors = []
    monkeypatch.setattr(train_tab.QMessageBox, "critical", lambda parent, title, text: errors.append(text))
    monkeypatch.setattr(tab._train_process, "start", lambda *args: errors.append("started"))
    exclude_path = os.path.join(temp_dir, "exclude.txt")
    with open(exclude_path, "w") as f:
        f.write("typo.jpg\n")
    tab._train_images_edit.setText(temp_dir)
    tab._train_json_edit.setText(_split_dataset(temp_dir))
    tab._output_dir_edit.setText(os.path.join(temp_dir, "out"))
    tab._exclude_edit.setText(exclude_path)
    tab._on_start()
    assert len(errors) == 1 and "typo.jpg" in errors[0]


def test_train_tab_fold_follows_number_of_folds():
    from alchemydetect.gui.train_tab import TrainTab

    tab = TrainTab()
    tab._fold_spin.setValue(5)
    tab._folds_spin.setValue(3)
    assert tab._fold_spin.value() == 3


def test_train_tab_refuses_mask_model_without_masks(temp_dir, monkeypatch):
    from alchemydetect.gui import train_tab

    tab = train_tab.TrainTab()
    errors, started = [], []
    monkeypatch.setattr(train_tab.QMessageBox, "critical", lambda parent, title, text: errors.append(text))
    monkeypatch.setattr(tab._train_process, "start", lambda *args: started.append(args))
    tab._train_images_edit.setText(temp_dir)
    tab._train_json_edit.setText(_split_dataset(temp_dir))
    tab._output_dir_edit.setText(os.path.join(temp_dir, "out"))

    tab._model_combo.setCurrentText("Mask R-CNN (R50-FPN)")
    tab._on_start()
    assert not started and "10 training annotations have none" in errors[0]

    tab._model_combo.setCurrentText("Faster R-CNN (R50-FPN)")
    tab._on_start()
    tab._poll_timer.stop()
    assert len(started) == 1 and len(errors) == 1
    assert started[0][0].model_name == "Faster R-CNN (R50-FPN)"


def test_train_tab_needs_complete_validation_input(temp_dir, monkeypatch):
    from alchemydetect.gui import train_tab

    tab = train_tab.TrainTab()
    warnings = []
    monkeypatch.setattr(train_tab.QMessageBox, "warning", lambda parent, title, text: warnings.append(text))
    monkeypatch.setattr(tab._train_process, "start", lambda *args: warnings.append("started"))
    json_path = _split_dataset(temp_dir)
    tab._train_images_edit.setText(temp_dir)
    tab._train_json_edit.setText(json_path)
    tab._output_dir_edit.setText(os.path.join(temp_dir, "out"))
    tab._val_json_edit.setText(json_path)
    tab._on_start()
    assert warnings == ["Validation needs both Val Images and Val JSON."]


def test_train_tab_passes_tile_settings(temp_dir, monkeypatch):
    from alchemydetect.core.tiling import TileSettings
    from alchemydetect.gui.train_tab import TrainTab

    tab = TrainTab()
    started = []
    monkeypatch.setattr(tab._train_process, "start", lambda *args: started.append(args))
    tab._train_images_edit.setText(temp_dir)
    tab._train_json_edit.setText(_split_dataset(temp_dir))
    tab._output_dir_edit.setText(os.path.join(temp_dir, "out"))
    assert not tab._tile_size_spin.isEnabled()
    tab._tiles_check.setChecked(True)
    tab._tile_size_spin.setValue(1536)
    tab._tile_overlap_spin.setValue(25)
    tab._whole_image_check.setChecked(False)
    tab._on_start()
    tab._poll_timer.stop()
    assert started[0][0].tiling == TileSettings(size=1536, overlap=0.25, whole_image=False)


def test_save_model_keeps_tile_settings(temp_dir, monkeypatch):
    from alchemydetect.core.model_info import read_tiling, write_model_info
    from alchemydetect.core.tiling import TileSettings
    from alchemydetect.gui import dialogs

    source, target = os.path.join(temp_dir, "run"), os.path.join(temp_dir, "saved")
    os.makedirs(source)
    os.makedirs(target)
    open(os.path.join(source, "model_final.pth"), "w").close()
    write_model_info(source, tiling=TileSettings(size=640))
    monkeypatch.setattr(dialogs.QFileDialog, "getExistingDirectory", lambda *args: target)
    monkeypatch.setattr(dialogs.QMessageBox, "information", lambda *args: None)
    dialogs.save_model_dialog(None, source)
    assert read_tiling(target) == TileSettings(size=640)
    assert "640" in dialogs.describe_tiling(os.path.join(target, "model_final.pth"))


def test_class_dialog():
    from PyQt6.QtCore import Qt

    from alchemydetect.core.class_rules import ClassRule
    from alchemydetect.gui.class_dialog import NG, TRAIN_AS, ClassDialog

    rules = {"cat": ClassRule("cat"), "dog": ClassRule("dog", True), "bird": ClassRule("bird")}
    dialog = ClassDialog(rules, {"cat": "pet", "dog": "pet", "bird": "bird"}, {"cat": 3})
    assert dialog.rules() == rules
    dialog._groups_btn.click()
    dialog._table.item(0, NG).setCheckState(Qt.CheckState.Checked)
    dialog._table.item(2, TRAIN_AS).setText("  ")
    assert dialog.rules() == {"cat": ClassRule("pet", True), "dog": ClassRule("pet", True), "bird": ClassRule("")}
    dialog.accept()
    assert dialog.result() == 1


def test_train_tab_class_rules(temp_dir, monkeypatch):
    from alchemydetect.core.class_rules import ClassRule
    from alchemydetect.gui import train_tab

    tab = train_tab.TrainTab()
    started = []
    monkeypatch.setattr(tab._train_process, "start", lambda *args: started.append(args))
    tab._train_images_edit.setText(temp_dir)
    tab._train_json_edit.setText(_split_dataset(temp_dir))
    tab._output_dir_edit.setText(os.path.join(temp_dir, "out"))

    class Dialog:
        def __init__(self, rules, groups, counts, parent):
            assert rules == {"cat": ClassRule("cat")} and counts == {"cat": 10}

        def exec(self):
            return True

        def rules(self):
            return {"cat": ClassRule("animal", True)}

    monkeypatch.setattr(train_tab, "ClassDialog", Dialog)
    tab._on_classes()
    assert "NG: animal" in tab._classes_label.text()
    tab._on_start()
    tab._poll_timer.stop()
    job = started[0][0]
    assert job.ng_classes == ["animal"]
    with open(job.train_json) as f:
        assert json.load(f)["categories"] == [{"id": 1, "name": "animal"}]

    tab._train_json_edit.setText("other.json")  # rules belong to one annotation file
    assert tab._class_rules is None


def _instances(classes, scores):
    import torch
    from detectron2.structures import Boxes, Instances

    instances = Instances((50, 50))
    instances.pred_boxes = Boxes(torch.tensor([[1.0, 1.0, 9.0, 9.0]] * len(classes)).reshape(-1, 4))
    instances.scores = torch.tensor(scores)
    instances.pred_classes = torch.tensor(classes, dtype=torch.int64)
    return instances


def test_verdict_in_the_inference_tab(temp_dir, monkeypatch):
    from alchemydetect.core.model_info import update_model_info, write_model_info
    from alchemydetect.gui import inference_tab, results_viewer

    weights, config = os.path.join(temp_dir, "model_final.pth"), os.path.join(temp_dir, "config.yaml")
    with open(os.path.join(temp_dir, "class_names.json"), "w") as f:
        json.dump(["hole", "knot"], f)
    write_model_info(temp_dir, ng_classes=["hole"])
    update_model_info(temp_dir, suggested_threshold=0.35)
    monkeypatch.setattr(inference_tab, "load_model_dialog", lambda parent: (config, weights))
    tab = inference_tab.InferenceTab()
    tab._on_load_model()
    assert not tab._suggested_btn.isHidden()
    tab._suggested_btn.click()
    assert tab._threshold_spin.value() == 0.35

    image = np.zeros((50, 50, 3), np.uint8)
    tab._start_run(weights, 0.35)
    tab._on_result("a.jpg", _instances([1, 0, 0], [0.9, 0.5, 0.8]), image, 1.0)
    tab._on_result("b.jpg", _instances([1], [0.9]), image, 1.0)
    tab._on_error("Error on c.jpg")
    tab._finish_run()
    assert tab._verdict_label.text() == "NG" and tab._reason_label.text() == "hole 0.80, hole 0.50"
    assert "1 NG, 1 OK" in tab._summary_label.text() and "1 failed without a verdict" in tab._summary_label.text()
    tab._show_result(1)
    assert tab._verdict_label.text() == "OK" and tab._reason_label.text() == ""

    class Dialog:
        def __init__(self, *args):
            pass

        def exec(self):
            return True

        def ng_classes(self):
            return ["knot"]

    monkeypatch.setattr(results_viewer, "NgClassDialog", Dialog)
    tab._on_choose_ng_classes()
    assert tab._verdict_label.text() == "NG" and "2 NG, 0 OK" in tab._summary_label.text()

    # Results on screen keep the settings of their run when another model is loaded.
    other = os.path.join(temp_dir, "other")
    os.makedirs(other)
    with open(os.path.join(other, "class_names.json"), "w") as f:
        json.dump(["cat", "dog"], f)
    monkeypatch.setattr(inference_tab, "load_model_dialog", lambda parent: (config, os.path.join(other, "m.pth")))
    tab._on_load_model()
    tab._show_result(0)
    assert tab._verdict_label.text() == "NG" and tab._reason_label.text() == "knot 0.90"
    tab._on_choose_ng_classes()
    assert tab._reason_label.text() == "knot 0.90"


def test_no_verdict_without_ng_classes(temp_dir, monkeypatch):
    from alchemydetect.gui import inference_tab

    weights = os.path.join(temp_dir, "model_final.pth")
    monkeypatch.setattr(inference_tab, "load_model_dialog", lambda parent: ("config.yaml", weights))
    tab = inference_tab.InferenceTab()
    tab._on_load_model()
    tab._start_run(weights, 0.5)
    tab._on_result("a.jpg", _instances([0], [0.9]), np.zeros((50, 50, 3), np.uint8), 1.0)
    tab._finish_run()
    assert tab._verdict_label.text() == tab._summary_label.text() == ""
    assert tab._suggested_btn.isHidden() and not tab._ng_btn.isEnabled()


def test_ng_class_dialog():
    from PyQt6.QtCore import Qt

    from alchemydetect.gui.class_dialog import NgClassDialog

    dialog = NgClassDialog(["hole", "knot"], ["hole"])
    assert dialog.ng_classes() == ["hole"]
    dialog._list.item(1).setCheckState(Qt.CheckState.Checked)
    assert dialog.ng_classes() == ["hole", "knot"]


def test_train_tab_asks_about_photos_with_a_rotation_tag(temp_dir, monkeypatch):
    from PIL import Image

    from alchemydetect.gui import train_tab

    tab = train_tab.TrainTab()
    started, asked, answer = [], [], []
    buttons = train_tab.QMessageBox.StandardButton
    monkeypatch.setattr(train_tab.QMessageBox, "question", lambda p, title, text: asked.append(text) or answer[0])
    monkeypatch.setattr(train_tab.QMessageBox, "critical", lambda p, title, text: asked.append(text))
    monkeypatch.setattr(tab._train_process, "start", lambda *args: started.append(args))
    tab._train_images_edit.setText(temp_dir)
    tab._train_json_edit.setText(_split_dataset(temp_dir))
    tab._output_dir_edit.setText(os.path.join(temp_dir, "out"))
    exif = Image.Exif()
    exif[274] = 3
    Image.new("RGB", (50, 50)).save(os.path.join(temp_dir, "4.jpg"), exif=exif)

    answer[:] = [buttons.No]
    tab._on_start()
    assert "4.jpg" in asked.pop() and not started
    answer[:] = [buttons.Yes]
    tab._on_start()
    tab._poll_timer.stop()
    assert len(started) == 1 and asked.pop()

    os.remove(os.path.join(temp_dir, "7.jpg"))
    tab._on_start()
    assert "not found: 7.jpg" in asked.pop() and len(started) == 1


def test_train_tab_best_model_and_early_stop(temp_dir, monkeypatch):
    from alchemydetect.gui import train_tab

    tab = train_tab.TrainTab()
    started, warnings = [], []
    monkeypatch.setattr(train_tab.QMessageBox, "warning", lambda parent, title, text: warnings.append(text))
    monkeypatch.setattr(tab._train_process, "start", lambda *args: started.append(args[0]))
    tab._train_images_edit.setText(temp_dir)
    tab._train_json_edit.setText(_split_dataset(temp_dir))
    tab._output_dir_edit.setText(os.path.join(temp_dir, "out"))
    assert not tab._check_period_spin.isEnabled() and not tab._patience_spin.isEnabled()
    tab._early_stop_check.setChecked(True)
    tab._keep_best_check.setChecked(True)
    tab._patience_spin.setValue(3)
    tab._check_period_spin.setValue(50)
    tab._on_start()
    assert "need validation images" in warnings[0] and not started
    tab._split_check.setChecked(True)
    tab._on_start()
    tab._poll_timer.stop()
    assert (started[0].check_period, started[0].patience, started[0].keep_best) == (50, 3, True)

    tab._keep_best_check.setChecked(False)
    tab._early_stop_check.setChecked(False)
    tab._on_start()
    tab._poll_timer.stop()
    assert (started[1].check_period, started[1].patience, started[1].keep_best) == (0, 0, False)


def test_train_tab_changed_copies(temp_dir, monkeypatch):
    from alchemydetect.core.augmentation import AugmentSettings
    from alchemydetect.gui import train_tab

    tab = train_tab.TrainTab()
    started, warnings = [], []
    monkeypatch.setattr(train_tab.QMessageBox, "warning", lambda parent, title, text: warnings.append(text))
    monkeypatch.setattr(tab._train_process, "start", lambda *args: started.append(args[0]))
    tab._train_images_edit.setText(temp_dir)
    tab._train_json_edit.setText(_split_dataset(temp_dir))
    tab._output_dir_edit.setText(os.path.join(temp_dir, "out"))
    tab._on_start()
    tab._poll_timer.stop()
    assert started.pop().augment is None and not tab._turns_check.isEnabled()

    tab._copies_spin.setValue(3)
    tab._on_start()
    assert "Choose what to change" in warnings[0] and not started
    tab._turns_check.setChecked(True)
    tab._light_spin.setValue(20)
    tab._on_start()
    tab._poll_timer.stop()
    assert started[0].augment == AugmentSettings(copies=3, quarter_turns=True, light=0.2)


def test_train_tab_model_defaults_and_checks(temp_dir, monkeypatch):
    from alchemydetect.core.backends import rfdetr_backend
    from alchemydetect.gui import train_tab

    tab = train_tab.TrainTab()
    shown, started = [], []
    monkeypatch.setattr(train_tab.QMessageBox, "critical", lambda parent, title, text: shown.append(text))
    monkeypatch.setattr(train_tab.QMessageBox, "warning", lambda parent, title, text: shown.append(text))
    monkeypatch.setattr(tab._train_process, "start", lambda *args: started.append(args))
    tab._train_images_edit.setText(temp_dir)
    tab._train_json_edit.setText(_split_dataset(temp_dir))
    tab._output_dir_edit.setText(os.path.join(temp_dir, "out"))
    assert (tab._lr_spin.value(), tab._image_size_spin.value()) == (0.0025, 800)

    tab._model_combo.setCurrentText("RF-DETR (Small)")
    assert (tab._lr_spin.value(), tab._image_size_spin.value()) == (0.0001, 512)
    assert tab._license_label.isHidden()
    tab._model_combo.setCurrentText("YOLO26 (Small)")
    assert "AGPL-3.0" in tab._license_label.text() and not tab._license_label.isHidden()
    tab._model_combo.setCurrentText("RF-DETR (Small)")

    monkeypatch.setattr(rfdetr_backend, "find_spec", lambda name: None)
    tab._on_start()
    assert "alchemydetect[rfdetr]" in shown.pop() and not started

    monkeypatch.setattr(rfdetr_backend, "find_spec", lambda name: True)
    tab._image_size_spin.setValue(800)
    tab._on_start()
    tab._poll_timer.stop()
    assert started.pop()[0].image_size == 800  # 25 x 32
    tab._image_size_spin.setValue(810)
    tab._on_start()
    assert "800 or 832" in shown.pop() and not started


def test_export_tab():
    from alchemydetect.core.exporter import is_onnxruntime_available
    from alchemydetect.gui.export_tab import ExportTab

    tab = ExportTab()
    # Format combo populated with ONNX
    assert tab._format_combo.count() >= 1
    assert tab._format_combo.itemText(0) == "ONNX"
    # Sensible option defaults
    assert tab._opset_spin.value() == 17
    assert tab._height_spin.value() == 800
    assert tab._width_spin.value() == 800
    # No model loaded initially; export guarded
    assert tab._resolved is None
    # Validate checkbox reflects onnxruntime availability
    assert tab._validate_check.isEnabled() == is_onnxruntime_available()


def test_export_tab_with_other_models(temp_dir, monkeypatch):
    from alchemydetect.core.model_info import write_model_info
    from alchemydetect.gui import export_tab

    weights = os.path.join(temp_dir, "model_final.pth")
    open(weights, "w").close()
    monkeypatch.setattr(export_tab, "load_model_dialog", lambda parent: (None, weights))
    write_model_info(temp_dir, "ultralytics", "YOLO26 (Nano)")
    tab = export_tab.ExportTab()
    tab._on_load_model()
    assert tab._resolved is not None and "AGPL-3.0" in tab._info_label.text()
    assert not tab._height_spin.isEnabled() and not tab._dynamic_check.isEnabled() and tab._fp16_check.isEnabled()


def test_export_tab_with_damaged_model_info(temp_dir, monkeypatch):
    from alchemydetect.gui import export_tab

    weights = os.path.join(temp_dir, "model_final.pth")
    open(weights, "w").close()
    with open(os.path.join(temp_dir, "model_info.json"), "w") as f:
        f.write("{")
    messages = []
    monkeypatch.setattr(export_tab, "load_model_dialog", lambda parent: (None, weights))
    monkeypatch.setattr(export_tab.QMessageBox, "critical", lambda *args: messages.append(args[2]))
    tab = export_tab.ExportTab()
    tab._on_load_model()
    assert messages and tab._resolved is None


@pytest.mark.parametrize("name", ["inference", "deploy"])
def test_remove_inner_boxes_option(name, monkeypatch):
    import importlib

    module = importlib.import_module(f"alchemydetect.gui.{name}_tab")
    started = []

    class Started(Exception):
        pass

    def worker(*args, **options):
        started.append(options["remove_inner"])
        raise Started

    monkeypatch.setattr(module, "InferenceWorker" if name == "inference" else "DeployInferenceWorker", worker)
    if name == "deploy":
        monkeypatch.setattr(module, "is_onnxruntime_available", lambda: True)
    tab = module.InferenceTab() if name == "inference" else module.DeployTab()
    tab._weights_path, tab._model_path, tab._metadata = "model_final.pth", "model.onnx", {"task": "detection"}
    for checked in (False, True):
        assert tab._inner_boxes_check.isChecked() is False  # off by default
        tab._inner_boxes_check.setChecked(checked)
        with pytest.raises(Started):
            tab._start_inference(["a.jpg"])
        assert tab._run_info["inner_boxes_removed"] is checked
    assert started == [False, True]


def test_inference_tab():
    from alchemydetect.gui.inference_tab import InferenceTab

    tab = InferenceTab()
    # Shared results panel built; no model loaded; run buttons disabled
    assert tab._info_label is not None
    assert tab._table.columnCount() == 3
    assert not tab._single_btn.isEnabled()
    assert tab._threshold_spin.value() == 0.5


def test_deploy_tab():
    from alchemydetect.gui.deploy_tab import DeployTab

    tab = DeployTab()
    # Provider label is Deploy-specific; shared panel still present
    assert tab._provider_label is not None
    assert tab._table.columnCount() == 3
    # No model loaded initially; run buttons disabled; defaults
    assert tab._model_path is None
    assert not tab._single_btn.isEnabled()
    assert not tab._folder_btn.isEnabled()
    assert tab._threshold_spin.value() == 0.5
    assert tab._timing_label.text() == ""


def test_results_viewer_update_nav():
    # Shared ResultsViewerMixin navigation logic (prev/next enabled + label).
    from alchemydetect.gui.inference_tab import InferenceTab

    tab = InferenceTab()
    tab._results = [object(), object(), object()]  # _update_nav only uses the count

    tab._current_idx = 1
    tab._update_nav()
    assert tab._prev_btn.isEnabled() and tab._next_btn.isEnabled()
    assert tab._nav_label.text() == "2 / 3"

    tab._current_idx = 0
    tab._update_nav()
    assert not tab._prev_btn.isEnabled() and tab._next_btn.isEnabled()

    tab._current_idx = 2
    tab._update_nav()
    assert tab._prev_btn.isEnabled() and not tab._next_btn.isEnabled()

    tab._results = []
    tab._update_nav()
    assert tab._nav_label.text() == ""
