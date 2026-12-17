"""Training tab: dataset selection, model config, training controls, live metrics."""

import json

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from alchemydetect.core.augmentation import AugmentSettings
from alchemydetect.core.backends import get_backend
from alchemydetect.core.class_rules import class_groups, count_labels, default_rules, ng_class_names
from alchemydetect.core.dataset_filter import count_objects_without_mask
from alchemydetect.core.dataset_split import parse_exclude_list, prepare_training_data
from alchemydetect.core.image_check import check_images
from alchemydetect.core.model_catalog import get_entry, get_model_names
from alchemydetect.core.tiling import TileSettings
from alchemydetect.core.train_job import TrainJob
from alchemydetect.workers.train_worker import TrainProcess

from .class_dialog import ClassDialog
from .device_combo import DeviceCombo
from .dialogs import browse_directory, browse_file, save_model_dialog
from .log_viewer import LogViewer
from .loss_plot import LossPlot


class TrainTab(QWidget):
    """Tab for configuring and running Detectron2 training."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._train_process = TrainProcess()
        self._last_output_dir = ""
        self._max_iter = 0
        self._setup_ui()
        self._setup_timer()

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)

        # --- Dataset group ---
        dataset_group = QGroupBox("Dataset (COCO Format)")
        dg_layout = QVBoxLayout(dataset_group)

        # Train images
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Train Images:"))
        self._train_images_edit = QLineEdit()
        self._train_images_edit.setPlaceholderText("Path to training images directory")
        row1.addWidget(self._train_images_edit)
        btn_train_img = QPushButton("Browse...")
        btn_train_img.clicked.connect(lambda: self._browse_to(self._train_images_edit, directory=True))
        row1.addWidget(btn_train_img)
        dg_layout.addLayout(row1)

        # Train annotations
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Train JSON:"))
        self._train_json_edit = QLineEdit()
        self._train_json_edit.setPlaceholderText("Path to COCO annotations JSON")
        row2.addWidget(self._train_json_edit)
        btn_train_json = QPushButton("Browse...")
        btn_train_json.clicked.connect(lambda: self._browse_to(self._train_json_edit, directory=False))
        row2.addWidget(btn_train_json)
        dg_layout.addLayout(row2)

        # Validation (optional)
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Val Images:"))
        self._val_images_edit = QLineEdit()
        self._val_images_edit.setPlaceholderText("(Optional) Validation images directory")
        row3.addWidget(self._val_images_edit)
        btn_val_img = QPushButton("Browse...")
        btn_val_img.clicked.connect(lambda: self._browse_to(self._val_images_edit, directory=True))
        row3.addWidget(btn_val_img)
        dg_layout.addLayout(row3)

        row4 = QHBoxLayout()
        row4.addWidget(QLabel("Val JSON:"))
        self._val_json_edit = QLineEdit()
        self._val_json_edit.setPlaceholderText("(Optional) Validation annotations JSON")
        row4.addWidget(self._val_json_edit)
        btn_val_json = QPushButton("Browse...")
        btn_val_json.clicked.connect(lambda: self._browse_to(self._val_json_edit, directory=False))
        row4.addWidget(btn_val_json)
        dg_layout.addLayout(row4)

        # Classes to train, and which of them are NG (optional)
        class_row = QHBoxLayout()
        self._classes_btn = QPushButton("Classes...")
        self._classes_btn.setToolTip("Join or skip classes, and choose which ones make an image NG")
        self._classes_btn.clicked.connect(self._on_classes)
        class_row.addWidget(self._classes_btn)
        self._classes_label = QLabel("")
        class_row.addWidget(self._classes_label, stretch=1)
        dg_layout.addLayout(class_row)
        self._class_rules = None  # None: train as labelled, no verdict
        self._train_json_edit.textChanged.connect(lambda: self._set_class_rules(None))
        self._set_class_rules(None)

        # Split and exclude list (optional)
        row5 = QHBoxLayout()
        self._split_check = QCheckBox("Split validation images from the training images")
        self._split_check.setToolTip(
            "Whole images are held out for validation, and classes are spread evenly.\n"
            "To use every image for validation once, train each fold with the same seed."
        )
        self._split_check.toggled.connect(self._update_split_controls)
        row5.addWidget(self._split_check)
        row5.addWidget(QLabel("Folds:"))
        self._folds_spin = QSpinBox()
        self._folds_spin.setRange(2, 20)
        self._folds_spin.setValue(5)
        self._folds_spin.setToolTip("5 folds hold out one fifth of the images")
        self._folds_spin.valueChanged.connect(lambda folds: self._fold_spin.setMaximum(folds))
        row5.addWidget(self._folds_spin)
        row5.addWidget(QLabel("Validate on fold:"))
        self._fold_spin = QSpinBox()
        self._fold_spin.setRange(1, self._folds_spin.value())
        row5.addWidget(self._fold_spin)
        row5.addWidget(QLabel("Seed:"))
        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(0, 999999)
        row5.addWidget(self._seed_spin)
        row5.addStretch(1)
        dg_layout.addLayout(row5)

        row6 = QHBoxLayout()
        row6.addWidget(QLabel("Exclude List:"))
        self._exclude_edit = QLineEdit()
        self._exclude_edit.setPlaceholderText("(Optional) Text file with one image file name per line to leave out")
        row6.addWidget(self._exclude_edit)
        btn_exclude = QPushButton("Browse...")
        btn_exclude.clicked.connect(
            lambda: self._browse_to(self._exclude_edit, directory=False, filter_str="Text Files (*.txt);;All Files (*)")
        )
        row6.addWidget(btn_exclude)
        dg_layout.addLayout(row6)

        self._unannotated_check = QCheckBox("Images without annotations are clean: use them too")
        self._unannotated_check.setToolTip(
            "Teaches the model what an image without objects looks like.\n"
            "Only switch this on if every image without annotations was checked.\n"
            "Images marked as clean in AlchemyAnnotate are always used, and unfinished ones never."
        )
        dg_layout.addWidget(self._unannotated_check)

        row7 = QHBoxLayout()
        self._tiles_check = QCheckBox("Cut large images into tiles")
        self._tiles_check.setToolTip(
            "Keeps small objects in large photos big enough to detect.\n"
            "Validation and inference then also use tiles, and results are merged for the whole image."
        )
        row7.addWidget(self._tiles_check)
        row7.addWidget(QLabel("Tile size:"))
        self._tile_size_spin = QSpinBox()
        self._tile_size_spin.setRange(256, 8000)
        self._tile_size_spin.setValue(1024)
        self._tile_size_spin.setSingleStep(128)
        self._tile_size_spin.setToolTip("In pixels of the original image. Objects should fit well inside a tile.")
        row7.addWidget(self._tile_size_spin)
        row7.addWidget(QLabel("Overlap:"))
        self._tile_overlap_spin = QSpinBox()
        self._tile_overlap_spin.setRange(0, 75)
        self._tile_overlap_spin.setValue(20)
        self._tile_overlap_spin.setSuffix(" %")
        row7.addWidget(self._tile_overlap_spin)
        self._whole_image_check = QCheckBox("Also use the whole image")
        self._whole_image_check.setChecked(True)
        self._whole_image_check.setToolTip("Needed to find objects that are larger than a tile")
        row7.addWidget(self._whole_image_check)
        row7.addStretch(1)
        dg_layout.addLayout(row7)
        copies_row = QHBoxLayout()
        copies_row.addWidget(QLabel("Changed copies per image:"))
        self._copies_spin = QSpinBox()
        self._copies_spin.setRange(0, 20)
        self._copies_spin.setSpecialValueText("None")
        self._copies_spin.setToolTip(
            "Adds changed copies of the training images, which helps with few images.\n"
            "Validation images are never changed. More images need more iterations."
        )
        copies_row.addWidget(self._copies_spin)
        self._turns_check = QCheckBox("Quarter turns")
        self._turns_check.setToolTip("Only if objects can appear in any direction")
        copies_row.addWidget(self._turns_check)
        self._upside_down_check = QCheckBox("Upside down")
        copies_row.addWidget(self._upside_down_check)
        copies_row.addWidget(QLabel("Brightness and contrast:"))
        self._light_spin = QSpinBox()
        self._light_spin.setRange(0, 60)
        self._light_spin.setPrefix("± ")
        self._light_spin.setSuffix(" %")
        self._light_spin.setToolTip("Keep it small if colors tell the classes apart")
        copies_row.addWidget(self._light_spin)
        copies_row.addStretch(1)
        dg_layout.addLayout(copies_row)
        for widget in (self._turns_check, self._upside_down_check, self._light_spin):
            widget.setEnabled(False)
            self._copies_spin.valueChanged.connect(lambda copies, widget=widget: widget.setEnabled(copies > 0))

        tile_widgets = [self._tile_size_spin, self._tile_overlap_spin, self._whole_image_check]
        for widget in tile_widgets:
            widget.setEnabled(False)
            self._tiles_check.toggled.connect(widget.setEnabled)

        self._val_widgets = [self._val_images_edit, btn_val_img, self._val_json_edit, btn_val_json]
        self._split_widgets = [self._folds_spin, self._fold_spin, self._seed_spin]
        self._update_split_controls(False)

        # Dataset info label
        self._dataset_info_label = QLabel("")
        self._dataset_info_label.setStyleSheet("color: #2e7d32; font-weight: bold; padding: 4px;")
        dg_layout.addWidget(self._dataset_info_label)

        # Update info when JSON path changes
        self._train_json_edit.textChanged.connect(self._update_dataset_info)

        main_layout.addWidget(dataset_group)

        # --- Model + Hyperparameters row ---
        config_row = QHBoxLayout()

        # Model group
        model_group = QGroupBox("Model")
        mg_layout = QVBoxLayout(model_group)
        self._model_combo = QComboBox()
        self._model_combo.addItems(get_model_names())
        self._model_combo.setToolTip("Choosing a model sets the learning rate, image size and batch size that suit it")
        mg_layout.addWidget(self._model_combo)
        self._license_label = QLabel("")
        self._license_label.setStyleSheet("color: #d84315;")
        self._license_label.setToolTip(
            "If you give others software that includes this model type, or offer it as a service,\n"
            "you may have to publish your source code or buy a license."
        )
        self._license_label.setVisible(False)
        mg_layout.addWidget(self._license_label)
        config_row.addWidget(model_group)

        # Hyperparameters group
        hp_group = QGroupBox("Hyperparameters")
        hp_layout = QHBoxLayout(hp_group)

        hp_layout.addWidget(QLabel("LR:"))
        self._lr_spin = QDoubleSpinBox()
        self._lr_spin.setDecimals(6)
        self._lr_spin.setRange(0.000001, 1.0)
        self._lr_spin.setValue(0.0025)
        self._lr_spin.setSingleStep(0.0005)
        hp_layout.addWidget(self._lr_spin)

        hp_layout.addWidget(QLabel("Iterations:"))
        self._iter_spin = QSpinBox()
        self._iter_spin.setRange(10, 1000000)
        self._iter_spin.setValue(1000)
        self._iter_spin.setSingleStep(100)
        hp_layout.addWidget(self._iter_spin)

        hp_layout.addWidget(QLabel("Batch Size:"))
        self._batch_spin = QSpinBox()
        self._batch_spin.setRange(1, 64)
        self._batch_spin.setValue(2)
        hp_layout.addWidget(self._batch_spin)

        hp_layout.addWidget(QLabel("Image Size:"))
        self._image_size_spin = QSpinBox()
        self._image_size_spin.setRange(192, 4000)
        self._image_size_spin.setValue(800)
        self._image_size_spin.setSingleStep(100)
        self._image_size_spin.setToolTip(
            "Short side in pixels that images are resized to, for training and inference.\n"
            "Larger sizes help with small objects in large photos, but need more GPU memory and time.\n"
            "If the GPU runs out of memory, use a smaller batch size."
        )
        hp_layout.addWidget(self._image_size_spin)
        self._model_combo.currentTextChanged.connect(self._set_model_defaults)
        self._set_model_defaults(self._model_combo.currentText())

        config_row.addWidget(hp_group)
        main_layout.addLayout(config_row)

        # --- Checks during training ---
        checks_row = QHBoxLayout()
        self._keep_best_check = QCheckBox("Keep the best model")
        self._keep_best_check.setToolTip(
            "Scores the model on the validation images during training, and keeps the best one instead of the last.\n"
            "Its validation scores then look a little better than on new images, because it was chosen by them."
        )
        checks_row.addWidget(self._keep_best_check)
        self._early_stop_check = QCheckBox("Stop early after")
        self._early_stop_check.setToolTip("Ends the training when the validation scores stop improving")
        checks_row.addWidget(self._early_stop_check)
        self._patience_spin = QSpinBox()
        self._patience_spin.setRange(1, 100)
        self._patience_spin.setValue(5)
        self._patience_spin.setSuffix(" checks without improvement")
        checks_row.addWidget(self._patience_spin)
        checks_row.addWidget(QLabel("Check every:"))
        self._check_period_spin = QSpinBox()
        self._check_period_spin.setRange(10, 100000)
        self._check_period_spin.setValue(200)
        self._check_period_spin.setSingleStep(50)
        self._check_period_spin.setSuffix(" iterations")
        self._check_period_spin.setToolTip("Each check takes as long as detecting on all validation images")
        checks_row.addWidget(self._check_period_spin)
        checks_row.addStretch(1)
        main_layout.addLayout(checks_row)
        for box in (self._keep_best_check, self._early_stop_check):
            box.toggled.connect(self._update_check_controls)
        self._update_check_controls()

        # --- Output directory ---
        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("Output Dir:"))
        self._output_dir_edit = QLineEdit()
        self._output_dir_edit.setPlaceholderText("Directory to save training outputs")
        out_row.addWidget(self._output_dir_edit)
        btn_output = QPushButton("Browse...")
        btn_output.clicked.connect(lambda: self._browse_to(self._output_dir_edit, directory=True))
        out_row.addWidget(btn_output)
        main_layout.addLayout(out_row)

        # --- Control buttons ---
        btn_row = QHBoxLayout()
        self._start_btn = QPushButton("Start Training")
        self._start_btn.clicked.connect(self._on_start)
        btn_row.addWidget(self._start_btn)

        self._stop_btn = QPushButton("Stop Training")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_stop)
        btn_row.addWidget(self._stop_btn)

        self._save_btn = QPushButton("Save Model")
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(self._save_btn)

        btn_row.addWidget(QLabel("Device:"))
        self._device_combo = DeviceCombo()
        btn_row.addWidget(self._device_combo)

        # Device label
        self._device_label = QLabel("")
        self._device_label.setStyleSheet("font-weight: bold; padding: 2px 6px;")
        btn_row.addWidget(self._device_label)

        main_layout.addLayout(btn_row)

        # --- Training progress bar ---
        self._progress = QProgressBar()
        self._progress.setFormat("%v / %m iters (%p%)")
        self._progress.setVisible(False)
        main_layout.addWidget(self._progress)

        # --- Log viewer + Loss plot (split view) ---
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self._log_viewer = LogViewer()
        self._loss_plot = LossPlot()
        splitter.addWidget(self._log_viewer)
        splitter.addWidget(self._loss_plot)
        splitter.setSizes([500, 500])
        main_layout.addWidget(splitter, stretch=1)

    def _setup_timer(self):
        """Timer to poll training process for metrics/logs."""
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(150)
        self._poll_timer.timeout.connect(self._poll_training)

    def _set_class_rules(self, rules):
        self._class_rules = rules
        if rules is None:
            self._classes_label.setText("All classes as labelled, no NG / OK verdict")
            return
        trained = list(dict.fromkeys(rule.train_as for rule in rules.values() if rule.train_as))
        ng_classes = ng_class_names(rules)
        verdict = f"NG: {', '.join(ng_classes)}" if ng_classes else "no NG / OK verdict"
        self._classes_label.setText(f"Training {len(trained)} classes: {', '.join(trained)} | {verdict}")

    def _on_classes(self):
        path = self._train_json_edit.text().strip()
        try:
            with open(path, "r", encoding="utf-8") as f:
                coco = json.load(f)
            dialog = ClassDialog(self._class_rules or default_rules(coco), class_groups(coco), count_labels(coco), self)
        except (OSError, ValueError, KeyError, TypeError):
            QMessageBox.warning(self, "Classes", "Choose a valid COCO file under Train JSON first.")
            return
        if dialog.exec():
            self._set_class_rules(dialog.rules())

    def _set_model_defaults(self, model_name):
        """Each model type needs its own learning rate, image size and batch size, and may have a license to show."""
        model = get_entry(model_name)
        self._lr_spin.setValue(model["lr"])
        self._image_size_spin.setSingleStep(100 if model["image_size_step"] == 1 else model["image_size_step"])
        self._image_size_spin.setValue(model["image_size"])
        self._batch_spin.setValue(model["batch_size"])
        self._license_label.setText(f"License: {model.get('license')}, different from AlchemyDetect's")
        self._license_label.setVisible("license" in model)

    def _update_check_controls(self):
        self._patience_spin.setEnabled(self._early_stop_check.isChecked())
        self._check_period_spin.setEnabled(self._checks_wanted())

    def _checks_wanted(self):
        return self._keep_best_check.isChecked() or self._early_stop_check.isChecked()

    def _update_split_controls(self, split):
        """Use either the split settings or the separate validation files."""
        for widget in self._split_widgets:
            widget.setEnabled(split)
        for widget in self._val_widgets:
            widget.setEnabled(not split)

    def _browse_to(self, line_edit, directory=True, filter_str="JSON Files (*.json);;All Files (*)"):
        if directory:
            path = browse_directory(self, start_dir=line_edit.text())
        else:
            path = browse_file(self, start_dir=line_edit.text(), filter_str=filter_str)
        if path:
            line_edit.setText(path)

    def _update_dataset_info(self):
        """Update the dataset info label when the JSON path changes."""
        json_path = self._train_json_edit.text().strip()
        if not json_path:
            self._dataset_info_label.setText("")
            return
        try:
            from alchemydetect.core.dataset_utils import get_dataset_summary

            summary = get_dataset_summary(json_path)
            classes_str = ", ".join(summary["class_names"])
            self._dataset_info_label.setText(
                f"{summary['num_images']} images | {summary['num_annotations']} annotations | "
                f"{summary['num_classes']} classes: {classes_str}"
            )
        except Exception:
            self._dataset_info_label.setText("")

    def _on_start(self):
        """Validate inputs and start training."""
        train_images = self._train_images_edit.text().strip()
        train_json = self._train_json_edit.text().strip()
        output_dir = self._output_dir_edit.text().strip()

        if not train_images or not train_json or not output_dir:
            QMessageBox.warning(self, "Missing Fields", "Please fill in Train Images, Train JSON, and Output Dir.")
            return

        model_name = self._model_combo.currentText()
        model = get_entry(model_name)
        missing_packages = get_backend(model["backend"]).missing_packages()
        if missing_packages:
            QMessageBox.critical(self, "Missing Package", missing_packages)
            return
        image_size, step = self._image_size_spin.value(), model["image_size_step"]
        if image_size % step:
            lower = image_size // step * step
            QMessageBox.warning(
                self,
                "Image Size",
                f"{model_name} needs an image size that is a multiple of {step}, such as {lower} or {lower + step}.",
            )
            return

        # Validate dataset
        from alchemydetect.core.dataset_utils import get_dataset_summary, validate_coco_json

        is_valid, msg = validate_coco_json(train_json, train_images)
        if not is_valid:
            QMessageBox.critical(self, "Dataset Error", msg)
            return

        val_images = self._val_images_edit.text().strip() or None
        val_json = self._val_json_edit.text().strip() or None
        split = self._split_check.isChecked()
        augment = AugmentSettings(
            copies=self._copies_spin.value(),
            quarter_turns=self._turns_check.isChecked(),
            upside_down=self._upside_down_check.isChecked(),
            light=self._light_spin.value() / 100,
        )
        if augment.copies and not augment.changes_something():
            QMessageBox.warning(
                self, "Changed Copies", "Choose what to change: quarter turns, upside down, or brightness and contrast."
            )
            return
        if self._checks_wanted() and not (split or val_json):
            QMessageBox.warning(
                self,
                "Missing Fields",
                "Keeping the best model and stopping early need validation images. Choose validation files, or "
                "split validation images from the training images.",
            )
            return
        if not split and (val_images or val_json):
            if not (val_images and val_json):
                QMessageBox.warning(self, "Missing Fields", "Validation needs both Val Images and Val JSON.")
                return
            is_valid, msg = validate_coco_json(val_json, val_images)
            if not is_valid:
                QMessageBox.critical(self, "Validation Dataset Error", msg)
                return
        try:
            exclude = self._read_exclude_list()
            train_json, val_json, notes = prepare_training_data(
                train_json,
                output_dir,
                val_json=val_json,
                num_folds=self._folds_spin.value() if split else 0,
                fold=self._fold_spin.value() - 1,
                seed=self._seed_spin.value(),
                exclude=exclude,
                use_unannotated=self._unannotated_check.isChecked(),
                class_rules=self._class_rules,
            )
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Dataset Error", str(e))
            return
        if split:
            val_images = train_images

        if not self._images_fit(train_json, train_images, val_json, val_images):
            return

        if model["task"] == "instance_segmentation":
            with open(train_json, "r", encoding="utf-8") as f:
                missing = count_objects_without_mask(json.load(f))
            if missing:
                QMessageBox.critical(
                    self,
                    "Dataset Error",
                    f"{model_name} learns from masks, but {missing} training annotations have none.\n"
                    "Add masks, or choose a model that only needs boxes, such as Faster R-CNN or RetinaNet.",
                )
                return

        # Clear the previous run first, so this run's summary stays in the log.
        self._log_viewer.clear_logs()
        self._loss_plot.clear_plot()

        # Show dataset summary in log
        summary = get_dataset_summary(train_json)
        classes_str = ", ".join(summary["class_names"])
        self._log_viewer.append_log("--- Dataset Summary ---")
        self._log_viewer.append_log(f"  Images: {summary['num_images']}")
        self._log_viewer.append_log(f"  Annotations: {summary['num_annotations']}")
        self._log_viewer.append_log(f"  Classes ({summary['num_classes']}): {classes_str}")
        ng_classes = ng_class_names(self._class_rules) if self._class_rules else None
        if ng_classes:
            self._log_viewer.append_log(f"  NG classes: {', '.join(ng_classes)}")
        if exclude:
            self._log_viewer.append_log(f"  Excluded by list: {len(exclude)}")
        for note in notes:
            self._log_viewer.append_log(f"  {note}")
        if split:
            self._log_viewer.append_log(
                f"  Validation: {get_dataset_summary(val_json)['num_images']} images, fold {self._fold_spin.value()} "
                f"of {self._folds_spin.value()}, seed {self._seed_spin.value()}"
            )
        self._log_viewer.append_log(f"  Model: {model_name}")
        lr = self._lr_spin.value()
        iters = self._iter_spin.value()
        batch = self._batch_spin.value()
        self._log_viewer.append_log(f"  LR: {lr} | Iterations: {iters} | Batch: {batch} | Image size: {image_size}")
        if self._checks_wanted():
            goals = ["keep the best model"] * self._keep_best_check.isChecked()
            goals += [
                f"stop after {self._patience_spin.value()} without improvement"
            ] * self._early_stop_check.isChecked()
            self._log_viewer.append_log(
                f"  Check every {self._check_period_spin.value()} iterations: {', '.join(goals)}"
            )
        if augment.copies:
            changes = ["quarter turns"] * augment.quarter_turns + ["upside down"] * augment.upside_down
            changes += [f"brightness and contrast up to {augment.light:.0%}"] * (augment.light > 0)
            self._log_viewer.append_log(f"  Changed copies per image: {augment.copies} ({', '.join(changes)})")
        tiling = None
        if self._tiles_check.isChecked():
            tiling = TileSettings(
                size=self._tile_size_spin.value(),
                overlap=self._tile_overlap_spin.value() / 100,
                whole_image=self._whole_image_check.isChecked(),
            )
            self._log_viewer.append_log(
                f"  Tiles: {tiling.size} px, {tiling.overlap:.0%} overlap"
                f"{', and the whole image' if tiling.whole_image else ''}"
            )
        self._log_viewer.append_log("")

        self._last_output_dir = output_dir
        job = TrainJob(
            model_name=model_name,
            output_dir=output_dir,
            train_json=train_json,
            train_images=train_images,
            val_json=val_json,
            val_images=val_images,
            lr=lr,
            max_iter=iters,
            batch_size=batch,
            image_size=image_size,
            tiling=tiling,
            augment=augment if augment.copies else None,
            device=self._device_combo.currentData(),
            ng_classes=ng_classes,
            check_period=self._check_period_spin.value() if self._checks_wanted() else 0,
            keep_best=self._keep_best_check.isChecked(),
            patience=self._patience_spin.value() if self._early_stop_check.isChecked() else 0,
        )
        try:
            self._train_process.start(job)
        except Exception as e:
            QMessageBox.critical(self, "Training Error", str(e))
            return

        self._max_iter = self._iter_spin.value()
        self._progress.setRange(0, self._max_iter)
        self._progress.setValue(0)
        self._progress.setVisible(True)

        self._start_btn.setEnabled(False)
        self._start_btn.setText("Preparing...")
        self._stop_btn.setEnabled(True)
        self._save_btn.setEnabled(False)
        self._poll_timer.start()

    def _images_fit(self, train_json, train_images, val_json, val_images):
        """Check the image files before training. Returns False if training should not start."""
        problems = None
        for json_path, image_root in ((train_json, train_images), (val_json, val_images)):
            if json_path:
                with open(json_path, "r", encoding="utf-8") as f:
                    problems = check_images(json.load(f), image_root, problems)
        error = problems.error_message()
        if error:
            QMessageBox.critical(self, "Dataset Error", error)
            return False
        question = problems.question()
        return not question or (
            QMessageBox.question(self, "Rotated Photos", question) == QMessageBox.StandardButton.Yes
        )

    def _read_exclude_list(self):
        path = self._exclude_edit.text().strip()
        if not path:
            return set()
        with open(path, "r", encoding="utf-8-sig") as f:
            return parse_exclude_list(f.read())

    def _on_stop(self):
        """Request training to stop."""
        self._train_process.request_stop()
        self._stop_btn.setEnabled(False)
        self._log_viewer.append_log("Stop requested... waiting for training to finish current iteration.")

    def _on_save(self):
        """Save the trained model."""
        if self._last_output_dir:
            save_model_dialog(self, self._last_output_dir)

    def _poll_training(self):
        """Poll the training process for new metrics and logs."""
        messages = self._train_process.poll_metrics()
        if self._handle_messages(messages):
            return

        # Process died: terminal status may still be in flight on the queue's
        # feeder thread. Join + drain before concluding, and only treat a dead
        # process as an error if no terminal status arrives.
        if not self._train_process.is_alive() and self._poll_timer.isActive():
            remaining = self._train_process.drain_remaining()
            if self._handle_messages(remaining):
                return
            self._on_training_finished("error")

    def _handle_messages(self, messages):
        """Process a batch of messages from the training process.

        Returns:
            True if a terminal status ("completed"/"stopped"/"error") was
            handled, meaning training has finished and polling should stop.
        """
        for msg in messages:
            msg_type = msg.get("type", "")
            if msg_type == "log":
                self._log_viewer.append_log(msg.get("msg", ""))
            elif msg_type == "device":
                device_str = msg.get("device", "")
                if "GPU" in device_str:
                    self._device_label.setStyleSheet("color: #2e7d32; font-weight: bold; padding: 2px 6px;")
                else:
                    self._device_label.setStyleSheet("color: #d84315; font-weight: bold; padding: 2px 6px;")
                self._device_label.setText(device_str)
            elif msg_type == "metrics":
                total_loss = msg.get("total_loss")
                iteration = msg.get("iter")
                if iteration is not None:
                    self._progress.setValue(iteration)
                if total_loss is not None and iteration is not None:
                    self._loss_plot.add_point(iteration, total_loss)
                    self._log_viewer.append_log(f"[Iter {iteration}] total_loss={total_loss:.4f}")
            elif msg_type == "status":
                status = msg.get("status", "")
                if status == "downloading":
                    self._start_btn.setText("Downloading weights...")
                    self._progress.setRange(0, 0)  # indeterminate during download
                elif status == "running":
                    self._start_btn.setText("Training...")
                    self._progress.setRange(0, self._max_iter)  # back to determinate
                elif status in ("completed", "stopped", "error"):
                    self._on_training_finished(status)
                    return True
        return False

    def _on_training_finished(self, status):
        """Handle training completion."""
        self._poll_timer.stop()
        self._start_btn.setText("Start Training")
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._save_btn.setEnabled(status == "completed")
        # Metrics arrive every N iters, so the last tick may stop short of max_iter;
        # pin to 100% on success, then hide the bar.
        if status == "completed":
            self._progress.setRange(0, self._max_iter or 1)
            self._progress.setValue(self._max_iter)
        self._progress.setVisible(False)
        self._train_process.cleanup()

        if status == "completed":
            self._log_viewer.append_log("--- Training completed! ---")
        elif status == "stopped":
            self._log_viewer.append_log("--- Training stopped by user ---")
        else:
            self._log_viewer.append_log("--- Training ended with errors ---")

    def shutdown(self):
        """Stop training and reap the child process (called on app close)."""
        self._poll_timer.stop()
        self._train_process.request_stop()
        self._train_process.terminate()
