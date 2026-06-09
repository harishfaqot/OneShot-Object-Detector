# final_fixed_app.py
import sys
import cv2
import numpy as np
import torch
import json
import os
import random
import shutil
from ultralytics import YOLO
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QTabWidget, 
                             QFileDialog, QMessageBox, QSpinBox, QTextEdit,
                             QListWidget, QListWidgetItem, QInputDialog, QLineEdit,
                             QGroupBox, QProgressBar, QFormLayout, QDialog,
                             QDialogButtonBox, QComboBox, QCheckBox)
from PyQt5.QtCore import Qt, pyqtSignal, QThread
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor
import albumentations as A
import warnings
warnings.filterwarnings('ignore')

os.makedirs("training_data", exist_ok=True)
os.makedirs("dataset", exist_ok=True)

class ClassNameDialog(QDialog):
    def __init__(self, parent=None, existing_classes=None):
        super().__init__(parent)
        self.setWindowTitle("Select or Create Class")
        self.setModal(True)
        layout = QVBoxLayout()
        
        layout.addWidget(QLabel("Class name:"))
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("e.g., bottle, phone, person, car")
        layout.addWidget(self.name_input)
        
        if existing_classes:
            layout.addWidget(QLabel("Or select existing class:"))
            self.class_combo = QComboBox()
            self.class_combo.addItems(existing_classes)
            layout.addWidget(self.class_combo)
        
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
        self.setLayout(layout)
        
    def get_name(self):
        if hasattr(self, 'class_combo') and self.class_combo.currentText():
            return self.class_combo.currentText().strip().lower()
        return self.name_input.text().strip().lower()

class SimpleBBoxDrawer(QLabel):
    bbox_drawn = pyqtSignal(dict)
    
    def __init__(self):
        super().__init__()
        self.image = None
        self.start_point = None
        self.end_point = None
        self.drawing = False
        self.bbox = None
        self.setMinimumSize(640, 480)
        self.setStyleSheet("border: 2px solid #4CAF50; background-color: #f0f0f0;")
        self.setText("Captured image will appear here")
        self.setAlignment(Qt.AlignCenter)
        
    def set_image(self, image):
        if image is not None:
            self.image = image.copy()
        else:
            self.image = None
        self.bbox = None
        self.start_point = None
        self.end_point = None
        self.display_image()
        
    def display_image(self):
        if self.image is not None:
            rgb_image = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)
            scaled_pixmap = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.setPixmap(scaled_pixmap)
        else:
            self.clear()
            self.setText("Captured image will appear here")
            self.setAlignment(Qt.AlignCenter)
            
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.image is not None:
            self.start_point = event.pos()
            self.drawing = True
            
    def mouseMoveEvent(self, event):
        if self.drawing:
            self.end_point = event.pos()
            self.update()
            
    def mouseReleaseEvent(self, event):
        if self.drawing and self.image is not None:
            self.end_point = event.pos()
            self.drawing = False
            
            scale_x = self.image.shape[1] / self.width()
            scale_y = self.image.shape[0] / self.height()
            
            x1 = int(min(self.start_point.x(), self.end_point.x()) * scale_x)
            y1 = int(min(self.start_point.y(), self.end_point.y()) * scale_y)
            x2 = int(max(self.start_point.x(), self.end_point.x()) * scale_x)
            y2 = int(max(self.start_point.y(), self.end_point.y()) * scale_y)
            
            x1 = max(0, min(x1, self.image.shape[1]))
            y1 = max(0, min(y1, self.image.shape[0]))
            x2 = max(0, min(x2, self.image.shape[1]))
            y2 = max(0, min(y2, self.image.shape[0]))
            
            if x2 > x1 and y2 > y1:
                self.bbox = (x1, y1, x2, y2)
                self.draw_bbox_on_image()
                h, w = self.image.shape[:2]
                x_center = (x1 + x2) / (2 * w)
                y_center = (y1 + y2) / (2 * h)
                width = (x2 - x1) / w
                height = (y2 - y1) / h
                self.bbox_drawn.emit({
                    'x_center': x_center,
                    'y_center': y_center,
                    'width': width,
                    'height': height,
                    'pixel_bbox': self.bbox
                })
                
    def draw_bbox_on_image(self):
        if self.image is not None and self.bbox:
            img_copy = self.image.copy()
            x1, y1, x2, y2 = self.bbox
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 3)
            
            rgb_image = cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)
            scaled_pixmap = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.setPixmap(scaled_pixmap)
            
    def paintEvent(self, event):
        super().paintEvent(event)
        if self.drawing and self.start_point and self.end_point:
            painter = QPainter(self)
            painter.setPen(QPen(QColor(255, 0, 0), 2, Qt.DashLine))
            x1 = min(self.start_point.x(), self.end_point.x())
            y1 = min(self.start_point.y(), self.end_point.y())
            x2 = max(self.start_point.x(), self.end_point.x())
            y2 = max(self.start_point.y(), self.end_point.y())
            painter.drawRect(x1, y1, x2 - x1, y2 - y1)
            painter.end()

class CameraWidget(QLabel):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(640, 480)
        self.setStyleSheet("border: 2px solid #ccc; background-color: #f5f5f5;")
        self.setAlignment(Qt.AlignCenter)
        self.setText("Camera preview")
        
    def update_frame(self, frame):
        if frame is not None:
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.setPixmap(QPixmap.fromImage(qt_image).scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

class CameraThread(QThread):
    frame_signal = pyqtSignal(object)
    
    def __init__(self):
        super().__init__()
        self.running = True
        self.cap = None
        
    def run(self):
        for camera_idx in range(3):
            self.cap = cv2.VideoCapture(camera_idx, cv2.CAP_DSHOW)
            if self.cap.isOpened():
                print(f"Camera opened at index {camera_idx}")
                break
                
        if not self.cap or not self.cap.isOpened():
            self.frame_signal.emit(None)
            return
            
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.frame_signal.emit(frame)
            self.msleep(30)
            
    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()

class AspectPreservingAugmenter:
    @staticmethod
    def augment_image_with_bbox(image, bbox, num_augmentations=20):
        """Generate augmented versions preserving aspect ratio"""
        augmented = [(image.copy(), bbox.copy())]
        h, w = image.shape[:2]
        
        # Define augmentations that preserve aspect ratio
        transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.5),
            A.GaussNoise(var_limit=(10.0, 30.0), p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.3),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
        
        # Convert bbox to YOLO format
        yolo_bbox = [bbox['x_center'], bbox['y_center'], bbox['width'], bbox['height']]
        
        for i in range(num_augmentations):
            try:
                transformed = transform(image=image, bboxes=[yolo_bbox], class_labels=[0])
                aug_img = transformed['image']
                aug_bbox_yolo = transformed['bboxes'][0]
                
                # Ensure aspect ratio is preserved (image size same as original)
                if aug_img.shape[0] != h or aug_img.shape[1] != w:
                    aug_img = cv2.resize(aug_img, (w, h))
                
                aug_bbox = {
                    'x_center': max(0.01, min(0.99, aug_bbox_yolo[0])),
                    'y_center': max(0.01, min(0.99, aug_bbox_yolo[1])),
                    'width': max(0.05, min(0.95, aug_bbox_yolo[2])),
                    'height': max(0.05, min(0.95, aug_bbox_yolo[3]))
                }
                
                augmented.append((aug_img, aug_bbox))
            except Exception as e:
                print(f"Augmentation error: {e}")
                continue
        
        return augmented

class TrainingThread(QThread):
    update_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(bool)
    
    def __init__(self, dataset_path, class_names, epochs=100, use_gpu=True, batch_size=16):
        super().__init__()
        self.dataset_path = dataset_path
        self.class_names = class_names
        self.epochs = epochs
        self.use_gpu = use_gpu
        self.batch_size = batch_size
        
    def run(self):
        try:
            if self.use_gpu and torch.cuda.is_available():
                device = 0
                self.update_signal.emit(f"✅ GPU: {torch.cuda.get_device_name(0)}")
            else:
                device = 'cpu'
                self.update_signal.emit("📝 Using CPU")
            
            self.update_signal.emit("Loading YOLO model...")
            model = YOLO('yolov8n.pt')
            
            # Create data.yaml
            with open(os.path.join(self.dataset_path, 'data.yaml'), 'w') as f:
                f.write(f"path: {os.path.abspath(self.dataset_path)}\n")
                f.write(f"train: images/train\n")
                f.write(f"val: images/val\n")
                f.write(f"nc: {len(self.class_names)}\n")
                f.write(f"names: {self.class_names}\n")
            
            self.update_signal.emit(f"🚀 Training {len(self.class_names)} classes for {self.epochs} epochs...")
            
            results = model.train(
                data=os.path.join(self.dataset_path, 'data.yaml'),
                epochs=self.epochs,
                imgsz=640,
                batch=self.batch_size,
                device=device,
                verbose=True
            )
            
            model.save('custom_model.pt')
            self.update_signal.emit(f"✅ Model saved as 'custom_model.pt'")
            self.finished_signal.emit(True)
            
        except Exception as e:
            self.update_signal.emit(f"❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()
            self.finished_signal.emit(False)

class DetectionThread(QThread):
    change_pixmap_signal = pyqtSignal(object)
    count_signal = pyqtSignal(dict)
    
    def __init__(self, model_path, line_position, line_direction):
        super().__init__()
        self.model_path = model_path
        self.model = None
        self.running = True
        self.line_position = line_position
        self.line_direction = line_direction
        self.crossed_objects = set()
        self.object_counts = {}
        
    def run(self):
        try:
            self.model = YOLO(self.model_path)
        except Exception as e:
            print(f"Error loading model: {e}")
            return
            
        cap = None
        for camera_idx in range(3):
            cap = cv2.VideoCapture(camera_idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                break
                
        if not cap or not cap.isOpened():
            return
            
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        while self.running:
            ret, frame = cap.read()
            if ret:
                results = self.model(frame, verbose=False, conf=0.25)
                
                for result in results:
                    if result.boxes is not None and len(result.boxes) > 0:
                        plotted = result.plot()
                        
                        for box in result.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            conf = float(box.conf[0])
                            cls = int(box.cls[0])
                            class_name = self.model.names[cls]
                            center_y = (y1 + y2) // 2
                            
                            # Only count if confidence is high enough
                            if conf > 0.3:
                                obj_id = f"{class_name}_{center_y}"
                                if self.check_line_crossing(center_y):
                                    if obj_id not in self.crossed_objects:
                                        self.crossed_objects.add(obj_id)
                                        self.object_counts[class_name] = self.object_counts.get(class_name, 0) + 1
                                        self.count_signal.emit(self.object_counts.copy())
                        
                        h, w = plotted.shape[:2]
                        if self.line_direction == 'horizontal':
                            cv2.line(plotted, (0, self.line_position), (w, self.line_position), (0, 0, 255), 3)
                            cv2.putText(plotted, "COUNTING LINE", (10, self.line_position-5), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        else:
                            cv2.line(plotted, (self.line_position, 0), (self.line_position, h), (0, 0, 255), 3)
                            cv2.putText(plotted, "COUNTING LINE", (self.line_position+5, 30), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        
                        y_offset = 30
                        for obj, count in self.object_counts.items():
                            cv2.putText(plotted, f"{obj}: {count}", (10, y_offset), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                            y_offset += 25
                        
                        self.change_pixmap_signal.emit(plotted)
                    else:
                        h, w = frame.shape[:2]
                        if self.line_direction == 'horizontal':
                            cv2.line(frame, (0, self.line_position), (w, self.line_position), (0, 0, 255), 3)
                            cv2.putText(frame, "COUNTING LINE", (10, self.line_position-5), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        else:
                            cv2.line(frame, (self.line_position, 0), (self.line_position, h), (0, 0, 255), 3)
                            cv2.putText(frame, "COUNTING LINE", (self.line_position+5, 30), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        self.change_pixmap_signal.emit(frame)
            
            self.msleep(10)
        
        cap.release()
    
    def check_line_crossing(self, y_position):
        if self.line_direction == 'horizontal':
            return abs(y_position - self.line_position) < 10
        return False
    
    def stop(self):
        self.running = False

class OneShotTab(QWidget):
    def __init__(self):
        super().__init__()
        self.camera_thread = None
        self.current_frame = None
        self.captured_image = None
        self.current_bbox = None
        self.objects_data = {}
        self.data_file = "training_data/objects_data.json"
        self.dataset_path = "dataset"
        self.init_ui()
        self.start_camera()
        self.load_objects()
        
    def init_ui(self):
        layout = QHBoxLayout()
        
        # Left panel - Camera
        left_panel = QVBoxLayout()
        cam_group = QGroupBox("1. Capture Object")
        cam_layout = QVBoxLayout()
        self.camera_view = CameraWidget()
        cam_layout.addWidget(self.camera_view)
        
        self.capture_btn = QPushButton("📸 Capture & Freeze")
        self.capture_btn.clicked.connect(self.capture_frame)
        self.capture_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                padding: 10px;
                font-size: 14px;
                font-weight: bold;
            }
        """)
        cam_layout.addWidget(self.capture_btn)
        cam_group.setLayout(cam_layout)
        left_panel.addWidget(cam_group)
        
        # Middle panel - Bounding Box
        middle_panel = QVBoxLayout()
        bbox_group = QGroupBox("2. Draw Bounding Box")
        bbox_layout = QVBoxLayout()
        self.bbox_drawer = SimpleBBoxDrawer()
        bbox_layout.addWidget(self.bbox_drawer)
        
        bbox_controls = QHBoxLayout()
        self.clear_btn = QPushButton("Clear Box")
        self.clear_btn.clicked.connect(self.clear_bbox)
        self.clear_btn.setEnabled(False)
        bbox_controls.addWidget(self.clear_btn)
        bbox_layout.addLayout(bbox_controls)
        
        bbox_group.setLayout(bbox_layout)
        middle_panel.addWidget(bbox_group)
        bbox_group.setMaximumHeight(550)
        
        # Right panel - Controls
        right_panel = QVBoxLayout()
        
        # Preview
        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout()
        self.preview_label = QLabel()
        self.preview_label.setMinimumSize(200, 200)
        self.preview_label.setStyleSheet("border: 1px solid #4CAF50; background-color: #f9f9f9;")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setText("Draw box to see preview")
        preview_layout.addWidget(self.preview_label)
        preview_group.setLayout(preview_layout)
        right_panel.addWidget(preview_group)
        
        # Class selection
        class_group = QGroupBox("3. Select Class")
        class_layout = QVBoxLayout()
        self.class_combo = QComboBox()
        self.class_combo.setEditable(True)
        self.class_combo.setPlaceholderText("Type new class or select existing")
        class_layout.addWidget(self.class_combo)
        
        self.save_btn = QPushButton("💾 Save (Auto 20 variations)")
        self.save_btn.clicked.connect(self.save_object)
        self.save_btn.setEnabled(False)
        self.save_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                padding: 10px;
                font-weight: bold;
            }
        """)
        class_layout.addWidget(self.save_btn)
        class_group.setLayout(class_layout)
        right_panel.addWidget(class_group)
        
        # Stats
        stats_group = QGroupBox("Training Data")
        stats_layout = QVBoxLayout()
        self.stats_label = QLabel()
        self.stats_label.setWordWrap(True)
        self.update_stats()
        stats_layout.addWidget(self.stats_label)
        stats_group.setLayout(stats_layout)
        right_panel.addWidget(stats_group)
        
        # Classes list
        list_group = QGroupBox("Classes")
        list_layout = QVBoxLayout()
        self.class_list = QListWidget()
        list_layout.addWidget(self.class_list)
        
        list_buttons = QHBoxLayout()
        self.remove_btn = QPushButton("Remove Class")
        self.remove_btn.clicked.connect(self.remove_class)
        list_buttons.addWidget(self.remove_btn)
        
        self.clear_btn_all = QPushButton("Clear All")
        self.clear_btn_all.clicked.connect(self.clear_all)
        list_buttons.addWidget(self.clear_btn_all)
        
        list_layout.addLayout(list_buttons)
        list_group.setLayout(list_layout)
        right_panel.addWidget(list_group)
        
        # Training
        train_group = QGroupBox("4. Train Model")
        train_layout = QVBoxLayout()
        
        info_label = QLabel("⚡ One capture = 21 images (1 original + 20 variations)")
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: green; padding: 5px; background-color: #e8f5e9; border-radius: 3px;")
        train_layout.addWidget(info_label)
        
        self.train_btn = QPushButton("🚀 Start Training")
        self.train_btn.clicked.connect(self.start_training)
        self.train_btn.setEnabled(False)
        self.train_btn.setStyleSheet("""
            QPushButton {
                background-color: #9C27B0;
                color: white;
                padding: 10px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:disabled {
                background-color: #ccc;
            }
        """)
        train_layout.addWidget(self.train_btn)
        
        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)
        self.status_text.setMaximumHeight(100)
        train_layout.addWidget(self.status_text)
        
        train_group.setLayout(train_layout)
        right_panel.addWidget(train_group)
        
        # Layout proportions
        left_panel.setStretch(0, 1)
        middle_panel.setStretch(0, 1)
        right_panel.setStretch(0, 0)
        right_panel.setStretch(1, 0)
        right_panel.setStretch(2, 0)
        right_panel.setStretch(3, 1)
        right_panel.setStretch(4, 0)
        
        layout.addLayout(left_panel, 1)
        layout.addLayout(middle_panel, 1)
        layout.addLayout(right_panel, 1)
        self.setLayout(layout)
        
        self.bbox_drawer.bbox_drawn.connect(self.on_bbox_drawn)
        self.refresh_class_combo()
        
    def start_camera(self):
        self.camera_thread = CameraThread()
        self.camera_thread.frame_signal.connect(self.update_camera)
        self.camera_thread.start()
        
    def update_camera(self, frame):
        if frame is not None:
            self.current_frame = frame
            self.camera_view.update_frame(frame)
        else:
            self.camera_view.setText("Camera not available")
        
    def capture_frame(self):
        if self.current_frame is not None:
            self.captured_image = self.current_frame.copy()
            self.bbox_drawer.set_image(self.captured_image)
            self.current_bbox = None
            self.status_text.append("✅ Image captured! Draw bounding box around object")
            self.clear_btn.setEnabled(True)
            self.save_btn.setEnabled(False)
            self.preview_label.clear()
            self.preview_label.setText("Draw box to see preview")
        else:
            QMessageBox.warning(self, "Warning", "No camera feed!")
        
    def on_bbox_drawn(self, bbox):
        self.current_bbox = bbox
        self.save_btn.setEnabled(True)
        self.status_text.append("✓ Bounding box drawn!")
        
        # Auto preview
        if self.captured_image is not None:
            x1, y1, x2, y2 = bbox['pixel_bbox']
            cropped = self.captured_image[y1:y2, x1:x2]
            if cropped.size > 0:
                cropped_display = cv2.resize(cropped, (200, 200))
                rgb_image = cv2.cvtColor(cropped_display, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(qt_image)
                self.preview_label.setPixmap(pixmap)
        
    def clear_bbox(self):
        self.bbox_drawer.bbox = None
        self.current_bbox = None
        self.bbox_drawer.display_image()
        self.save_btn.setEnabled(False)
        self.preview_label.clear()
        self.preview_label.setText("Draw box to see preview")
        
    def save_object(self):
        if self.current_bbox is None:
            QMessageBox.warning(self, "Warning", "Draw bounding box first!")
            return
            
        class_name = self.class_combo.currentText().strip().lower()
        if not class_name:
            QMessageBox.warning(self, "Warning", "Enter or select a class name!")
            return
        
        self.status_text.append(f"🔄 Generating 20 variations for {class_name}...")
        
        # Generate augmented versions
        augmenter = AspectPreservingAugmenter()
        augmented_data = augmenter.augment_image_with_bbox(
            self.captured_image, self.current_bbox, num_augmentations=20
        )
        
        # Save all images
        if class_name not in self.objects_data:
            self.objects_data[class_name] = []
        
        img_count = len(self.objects_data[class_name])
        saved_count = 0
        
        for idx, (img, bbox) in enumerate(augmented_data):
            img_path = f"training_data/{class_name}_{img_count}_{idx}.jpg"
            info_path = f"training_data/{class_name}_{img_count}_{idx}.json"
            
            success = cv2.imwrite(img_path, img)
            if success:
                with open(info_path, 'w') as f:
                    json.dump(bbox, f)
                self.objects_data[class_name].append({
                    'img_path': img_path,
                    'bbox': bbox
                })
                saved_count += 1
        
        self.status_text.append(f"✅ Saved {saved_count} images for class: {class_name}")
        
        # Update UI
        self.refresh_class_list()
        self.refresh_class_combo()
        self.update_stats()
        self.train_btn.setEnabled(len(self.objects_data) > 0)
        self.save_objects()
        
        # Reset
        self.captured_image = None
        self.current_bbox = None
        self.bbox_drawer.set_image(None)
        self.save_btn.setEnabled(False)
        self.preview_label.clear()
        self.preview_label.setText("Draw box to see preview")
        
    def refresh_class_combo(self):
        current_text = self.class_combo.currentText()
        self.class_combo.clear()
        for class_name in sorted(self.objects_data.keys()):
            self.class_combo.addItem(class_name)
        if current_text:
            self.class_combo.setCurrentText(current_text)
            
    def refresh_class_list(self):
        self.class_list.clear()
        for class_name in sorted(self.objects_data.keys()):
            count = len(self.objects_data[class_name])
            self.class_list.addItem(f"{class_name} ({count} images)")
            
    def update_stats(self):
        total_classes = len(self.objects_data)
        total_images = sum(len(imgs) for imgs in self.objects_data.values())
        self.stats_label.setText(f"📊 {total_classes} classes\n📸 {total_images} total images")
        
    def remove_class(self):
        current = self.class_list.currentRow()
        if current >= 0:
            class_name = self.class_list.currentItem().text().split(" (")[0]
            reply = QMessageBox.question(self, 'Remove Class', 
                                        f"Remove class '{class_name}'?",
                                        QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.Yes:
                # Delete files
                for img_data in self.objects_data[class_name]:
                    if os.path.exists(img_data['img_path']):
                        os.remove(img_data['img_path'])
                del self.objects_data[class_name]
                self.refresh_class_list()
                self.refresh_class_combo()
                self.update_stats()
                self.save_objects()
                self.status_text.append(f"🗑 Removed class: {class_name}")
                self.train_btn.setEnabled(len(self.objects_data) > 0)
                
    def clear_all(self):
        if len(self.objects_data) > 0:
            reply = QMessageBox.question(self, 'Clear All', 
                                        "Delete all training data?",
                                        QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.Yes:
                for class_name, images in self.objects_data.items():
                    for img_data in images:
                        if os.path.exists(img_data['img_path']):
                            os.remove(img_data['img_path'])
                self.objects_data.clear()
                self.refresh_class_list()
                self.refresh_class_combo()
                self.update_stats()
                self.save_objects()
                self.status_text.append("🗑 Cleared all data")
                self.train_btn.setEnabled(False)
                
    def save_objects(self):
        try:
            with open(self.data_file, 'w') as f:
                json.dump(self.objects_data, f, indent=2)
        except Exception as e:
            print(f"Error saving: {e}")
            
    def load_objects(self):
        if os.path.exists(self.data_file):
            try:
                with open(self.data_file, 'r') as f:
                    self.objects_data = json.load(f)
                self.refresh_class_list()
                self.refresh_class_combo()
                self.update_stats()
                total = sum(len(imgs) for imgs in self.objects_data.values())
                self.status_text.append(f"📂 Loaded {len(self.objects_data)} classes with {total} images")
                self.train_btn.setEnabled(len(self.objects_data) > 0)
            except Exception as e:
                print(f"Error loading: {e}")
                
    def prepare_dataset(self):
        """Prepare YOLO dataset"""
        if os.path.exists(self.dataset_path):
            shutil.rmtree(self.dataset_path)
        
        train_img_dir = os.path.join(self.dataset_path, 'images', 'train')
        val_img_dir = os.path.join(self.dataset_path, 'images', 'val')
        train_label_dir = os.path.join(self.dataset_path, 'labels', 'train')
        val_label_dir = os.path.join(self.dataset_path, 'labels', 'val')
        
        for dir_path in [train_img_dir, val_img_dir, train_label_dir, val_label_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        class_names = sorted(self.objects_data.keys())
        class_to_id = {name: idx for idx, name in enumerate(class_names)}
        
        train_count = 0
        val_count = 0
        
        for class_name, images in self.objects_data.items():
            class_id = class_to_id[class_name]
            num_images = len(images)
            split_idx = int(num_images * 0.8)
            
            for idx, img_data in enumerate(images):
                img = cv2.imread(img_data['img_path'])
                if img is None:
                    continue
                
                bbox = img_data['bbox']
                img_name = f"{class_name}_{idx}.jpg"
                
                if idx < split_idx:
                    img_path = os.path.join(train_img_dir, img_name)
                    label_path = os.path.join(train_label_dir, img_name.replace('.jpg', '.txt'))
                    train_count += 1
                else:
                    img_path = os.path.join(val_img_dir, img_name)
                    label_path = os.path.join(val_label_dir, img_name.replace('.jpg', '.txt'))
                    val_count += 1
                
                cv2.imwrite(img_path, img)
                with open(label_path, 'w') as f:
                    f.write(f"{class_id} {bbox['x_center']:.6f} {bbox['y_center']:.6f} {bbox['width']:.6f} {bbox['height']:.6f}\n")
        
        self.status_text.append(f"✅ Dataset: {train_count} train, {val_count} val images")
        return class_names
        
    def start_training(self):
        if len(self.objects_data) == 0:
            QMessageBox.warning(self, "Warning", "No classes to train!")
            return
            
        self.status_text.append("📁 Preparing dataset...")
        class_names = self.prepare_dataset()
        
        # Training dialog
        dialog = QDialog(self)
        dialog.setWindowTitle("Training Settings")
        layout = QVBoxLayout()
        
        form_layout = QFormLayout()
        epochs_spin = QSpinBox()
        epochs_spin.setRange(20, 300)
        epochs_spin.setValue(100)
        form_layout.addRow("Epochs (100 recommended):", epochs_spin)
        
        batch_spin = QSpinBox()
        batch_spin.setRange(2, 32)
        batch_spin.setValue(16)
        form_layout.addRow("Batch Size:", batch_spin)
        
        gpu_check = QCheckBox("Use GPU")
        gpu_check.setChecked(torch.cuda.is_available())
        
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        
        layout.addLayout(form_layout)
        layout.addWidget(gpu_check)
        layout.addWidget(buttons)
        dialog.setLayout(layout)
        
        if dialog.exec_() != QDialog.Accepted:
            return
            
        epochs = epochs_spin.value()
        batch_size = batch_spin.value()
        use_gpu = gpu_check.isChecked() and torch.cuda.is_available()
        
        total_images = sum(len(imgs) for imgs in self.objects_data.values())
        self.status_text.append(f"🎯 Training {len(class_names)} classes with {total_images} images")
        
        self.train_btn.setEnabled(False)
        self.capture_btn.setEnabled(False)
        
        self.training_thread = TrainingThread(self.dataset_path, class_names, epochs, use_gpu, batch_size)
        self.training_thread.update_signal.connect(self.status_text.append)
        self.training_thread.finished_signal.connect(self.training_finished)
        self.training_thread.start()
        
    def training_finished(self, success):
        self.train_btn.setEnabled(True)
        self.capture_btn.setEnabled(True)
        if success:
            QMessageBox.information(self, "Success", 
                "🎉 Training Complete!\n\n"
                "Model saved as 'custom_model.pt'\n\n"
                "Go to Detection tab and load this model!")
        else:
            QMessageBox.critical(self, "Error", "Training failed!")
            
    def closeEvent(self, event):
        if self.camera_thread:
            self.camera_thread.stop()
            self.camera_thread.wait()
        self.save_objects()
        event.accept()

class DetectionTab(QWidget):
    def __init__(self):
        super().__init__()
        self.detection_thread = None
        self.model_path = 'yolov8n.pt'
        self.line_position = 240
        self.line_direction = 'horizontal'
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout()
        
        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel("Model:"))
        self.model_label = QLabel("yolov8n.pt (Default)")
        self.model_label.setStyleSheet("padding: 5px; background-color: #e3f2fd; border-radius: 3px;")
        model_layout.addWidget(self.model_label)
        model_layout.addStretch()
        
        self.load_btn = QPushButton("📂 Load Custom Model")
        self.load_btn.clicked.connect(self.load_model)
        self.load_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                padding: 5px 10px;
                border-radius: 3px;
            }
        """)
        model_layout.addWidget(self.load_btn)
        layout.addLayout(model_layout)
        
        self.video_label = QLabel()
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("border: 2px solid #ccc; background-color: #f5f5f5;")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setText("Click 'Start Detection'")
        layout.addWidget(self.video_label)
        
        controls = QHBoxLayout()
        self.start_btn = QPushButton("▶ Start Detection")
        self.start_btn.clicked.connect(self.start_detection)
        self.start_btn.setStyleSheet("background-color: #4CAF50; color: white; padding: 8px 16px; border-radius: 4px;")
        
        self.stop_btn = QPushButton("⏹ Stop Detection")
        self.stop_btn.clicked.connect(self.stop_detection)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("background-color: #f44336; color: white; padding: 8px 16px; border-radius: 4px;")
        
        self.line_btn = QPushButton("📏 Set Counting Line")
        self.line_btn.clicked.connect(self.set_line)
        self.line_btn.setStyleSheet("background-color: #FF9800; color: white; padding: 8px 16px; border-radius: 4px;")
        
        controls.addWidget(self.start_btn)
        controls.addWidget(self.stop_btn)
        controls.addWidget(self.line_btn)
        controls.addStretch()
        layout.addLayout(controls)
        
        count_group = QGroupBox("📊 Object Counts")
        count_layout = QVBoxLayout()
        self.count_text = QTextEdit()
        self.count_text.setReadOnly(True)
        self.count_text.setMaximumHeight(150)
        count_layout.addWidget(self.count_text)
        count_group.setLayout(count_layout)
        layout.addWidget(count_group)
        
        self.setLayout(layout)
        
    def load_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Model", "", "PyTorch Models (*.pt)")
        if path:
            self.model_path = path
            self.model_label.setText(os.path.basename(path))
            QMessageBox.information(self, "Success", f"Loaded: {os.path.basename(path)}")
            
    def start_detection(self):
        if self.detection_thread is None:
            self.detection_thread = DetectionThread(self.model_path, self.line_position, self.line_direction)
            self.detection_thread.change_pixmap_signal.connect(self.update_frame)
            self.detection_thread.count_signal.connect(self.update_counts)
            self.detection_thread.start()
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            
    def stop_detection(self):
        if self.detection_thread:
            self.detection_thread.stop()
            self.detection_thread.wait()
            self.detection_thread = None
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            
    def update_frame(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_image).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            
    def update_counts(self, counts):
        text = "<b>Objects crossing the line:</b><br><br>"
        if counts:
            for name, count in counts.items():
                text += f"• {name}: {count}<br>"
        else:
            text += "None yet<br>"
        self.count_text.setHtml(text)
        
    def set_line(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Set Counting Line")
        layout = QFormLayout()
        
        pos_spin = QSpinBox()
        pos_spin.setRange(0, 480)
        pos_spin.setValue(self.line_position)
        
        dir_combo = QComboBox()
        dir_combo.addItems(['horizontal', 'vertical'])
        dir_combo.setCurrentText(self.line_direction)
        
        layout.addRow("Position:", pos_spin)
        layout.addRow("Direction:", dir_combo)
        
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        dialog.setLayout(layout)
        
        if dialog.exec_():
            self.line_position = pos_spin.value()
            self.line_direction = dir_combo.currentText()
            if self.detection_thread:
                self.detection_thread.line_position = self.line_position
                self.detection_thread.line_direction = self.line_direction

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("One-Shot Object Detection System")
        self.setGeometry(100, 100, 1400, 800)
        
        self.setStyleSheet("""
            QMainWindow { background-color: #f5f5f5; }
            QGroupBox { font-weight: bold; border: 2px solid #ddd; border-radius: 5px; margin-top: 10px; padding-top: 10px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QTabWidget::pane { border: 1px solid #ccc; background-color: white; }
            QTabBar::tab { background-color: #e9ecef; padding: 8px 20px; margin-right: 2px; }
            QTabBar::tab:selected { background-color: white; border-bottom: 2px solid #2196F3; }
        """)
        
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        
        self.tabs.addTab(OneShotTab(), "🎯 One-Shot Training")
        self.tabs.addTab(DetectionTab(), "🔴 Real-time Detection")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())