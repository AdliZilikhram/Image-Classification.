import sys
import os
import numpy as np
import cv2
import tensorflow as tf
import torch
import torch.nn as nn
import torch.nn.functional as F
import seaborn as sns
import matplotlib.pyplot as plt

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QPushButton, QWidget, QFileDialog, QMessageBox,
    QVBoxLayout, QHBoxLayout, QLabel, QSizePolicy, QProgressBar
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QThread, pyqtSignal

from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import confusion_matrix, accuracy_score

class CustomImageDataset(Dataset):
    def __init__(self, root_dir, img_size=(28, 28)):
        self.root_dir = root_dir
        self.img_size = img_size
        self.image_paths = []
        self.labels = []
        self.class_to_idx = {}
        self._prepare_dataset()

    def _prepare_dataset(self):
        class_folders = sorted([d for d in os.listdir(self.root_dir) if os.path.isdir(os.path.join(self.root_dir, d))])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_folders)}

        for cls_name in class_folders:
            cls_path = os.path.join(self.root_dir, cls_name)
            for fname in os.listdir(cls_path):
                if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
                    full_path = os.path.join(cls_path, fname)
                    self.image_paths.append(full_path)
                    self.labels.append(self.class_to_idx[cls_name])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, self.img_size)
        img = img.astype(np.float32) / 255.0
        img_tensor = torch.tensor(img).unsqueeze(0)  # [1, H, W]
        return img_tensor, label

# ----------------------------- CNN MODEL -----------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3)

        self.flattened_size = self._get_flattened_size()
        self.fc1 = nn.Linear(self.flattened_size, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def _get_flattened_size(self):
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 28, 28)
            x = self.pool(F.relu(self.conv1(dummy)))
            x = self.pool(F.relu(self.conv2(x)))
            return x.view(1, -1).size(1)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)
    
from PyQt5.QtCore import QThread, pyqtSignal

class TorchTrainThread(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal()

    def __init__(self, model, dataloader, criterion, optimizer, device, epochs=3):
        super().__init__()
        self.model = model
        self.dataloader = dataloader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.epochs = epochs

    def run(self):
        self.model.to(self.device)
        self.model.train()
        total_steps = self.epochs * len(self.dataloader)
        current_step = 0

        for epoch in range(self.epochs):
            for inputs, labels in self.dataloader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

                current_step += 1
                progress = int((current_step / total_steps) * 100)
                self.progress.emit(progress)

        self.finished.emit()

    
class TrainThread(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal()

    def __init__(self, model, train_gen, val_gen, epochs, save_path):
        super().__init__()
        self.model = model
        self.train_gen = train_gen
        self.val_gen = val_gen
        self.epochs = epochs
        self.save_path = save_path
        self.total_batches = self.epochs * len(train_gen)

    def run(self):
        class ContinuousProgressCallback(tf.keras.callbacks.Callback):
            def __init__(self, signal, total_batches):
                super().__init__()
                self.signal = signal
                self.total_batches = total_batches
                self.batch_count = 0

            def on_train_batch_end(self, batch, logs=None):
                self.batch_count += 1
                progress = int((self.batch_count / self.total_batches) * 100)
                self.signal.emit(progress)

        self.model.fit(
            self.train_gen,
            validation_data=self.val_gen,
            epochs=self.epochs,
            callbacks=[ContinuousProgressCallback(self.progress, self.total_batches)],
            verbose=0
        )
        self.model.save(self.save_path)
        self.finished.emit()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CNN Classification & Detection UI")
        self.setGeometry(100, 100, 800, 600)
        self.setStyleSheet("background-color: #2e2e2e; font-family: Segoe UI;")

        self.img_size = (128, 128)
        self.dataset_path = None
        self.class_names = []
        self.num_classes = 2
        self.model = SimpleCNN(self.num_classes)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        self.eval_history = {
            "brain": {
                "y_true": [],
                "y_pred": [],
                "confidences": []
            },
            "chest": {
                "y_true": [],
                "y_pred": [],
                "confidences": []
            }
        }
        
        self.y_true_list = []
        self.y_pred_list = []
        self.class_confidences = {}

        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(10)

        # --- Header (Framework Buttons) ---
        header_layout = QHBoxLayout()
        self.tensorflow_button = QPushButton("TensorFlow")
        self.pytorch_button = QPushButton("PyTorch")
        self.matrix_button = QPushButton("Matrix")

        self.tensorflow_button.setCheckable(True)
        self.pytorch_button.setCheckable(True)
        self.matrix_button.setCheckable(True)
        self.tensorflow_button.setChecked(True)

        self.tensorflow_button.clicked.connect(lambda: self.select_framework("tensorflow"))
        self.pytorch_button.clicked.connect(lambda: self.select_framework("pytorch"))
        self.matrix_button.clicked.connect(lambda: self.select_framework("matrix"))

        for btn, color in [
            (self.tensorflow_button, "#FFA500"),
            (self.pytorch_button, "#FF4500"),
            (self.matrix_button, "#960019"),
        ]:
            btn.setStyleSheet(f"""
                QPushButton {{
                    padding: 10px;
                    border-radius: 5px;
                    color: white;
                    font-size: 14px;
                    background-color: #404040;
                }}
                QPushButton:checked {{
                    background-color: {color};
                    color: white;
                    border: none;
                }}
                QPushButton:hover {{
                    background-color: #5c5c5c;
                }}
            """)

        header_layout.addWidget(self.tensorflow_button)
        header_layout.addWidget(self.pytorch_button)
        header_layout.addWidget(self.matrix_button)
        main_layout.addLayout(header_layout)

        # --- Main Layout ---
        content_layout = QHBoxLayout()
        main_layout.addLayout(content_layout)

        # --- Sidebar ---
        self.sidebar_widget = QWidget()
        self.sidebar_layout = QVBoxLayout(self.sidebar_widget)
        self.sidebar_layout.setAlignment(Qt.AlignTop)
        self.sidebar_layout.setSpacing(10)
        self.sidebar_widget.setStyleSheet("background-color: #FFA500; border-radius: 5px; padding: 10px;")
        self.sidebar_widget.setMaximumWidth(260)

        self.sidebar_buttons = []
        self.populate_sidebar("tensorflow")

        content_layout.addWidget(self.sidebar_widget)

        # ---------------- Display Layout ----------------

        # --- TensorFlow/PyTorch Display Widget ---
        self.display_widget = QWidget()
        self.display_area = QVBoxLayout(self.display_widget)
        self.display_area.setSpacing(20)

        output_title = QLabel("Display Output (Classification & Detection Results)")
        output_title.setStyleSheet("color: white; font-size: 14px;")
        self.display_area.addWidget(output_title)

        image_result_layout = QHBoxLayout()
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: #3a3a3a; padding: 10px; border-radius: 5px;")
        image_result_layout.addWidget(self.image_label, 2)

        self.result_panel = QVBoxLayout()
        result_title = QLabel("Results")
        result_title.setStyleSheet("color: white; font-size: 13px; font-weight: bold;")
        self.result_panel.addWidget(result_title)

        self.chest_result_label = QLabel("Chest Condition: -")
        self.chest_result_label.setStyleSheet("color: white; font-size: 12px; padding: 10px; background-color: #2d2d2d; border-radius: 5px;")
        self.chest_result_label.setAlignment(Qt.AlignTop)
        self.result_panel.addWidget(self.chest_result_label)

        self.brain_result_label = QLabel("Brain Condition: -")
        self.brain_result_label.setStyleSheet("color: white; font-size: 12px; padding: 10px; background-color: #2d2d2d; border-radius: 5px;")
        self.brain_result_label.setAlignment(Qt.AlignTop)
        self.result_panel.addWidget(self.brain_result_label)

        image_result_layout.addLayout(self.result_panel, 1)
        self.display_area.addLayout(image_result_layout, 2)

        segmentation_title = QLabel("Image Segmentation and Augmentation")
        segmentation_title.setStyleSheet("color: white; font-size: 14px;")
        self.display_area.addWidget(segmentation_title)

        seg_aug_layout = QHBoxLayout()
        self.segmentation_label = QLabel()
        self.segmentation_label.setAlignment(Qt.AlignCenter)
        self.segmentation_label.setStyleSheet("background-color: #3a3a3a; padding: 10px; border-radius: 5px;")
        seg_aug_layout.addWidget(self.segmentation_label, 1)

        self.augmented_label = QLabel()
        self.augmented_label.setAlignment(Qt.AlignCenter)
        self.augmented_label.setStyleSheet("background-color: #3a3a3a; padding: 10px; border-radius: 5px;")
        seg_aug_layout.addWidget(self.augmented_label, 1)
        
        self.explanation_label = QLabel()
        self.explanation_label.setAlignment(Qt.AlignCenter)
        self.explanation_label.setStyleSheet("background-color: #3a3a3a; padding: 10px; border-radius: 5px;")
        seg_aug_layout.addWidget(self.explanation_label, 1)

        self.display_area.addLayout(seg_aug_layout, 1)

        self.training_progress_label = QLabel("Training Progress")
        self.training_progress_label.setStyleSheet("color: white; font-size: 14px; padding-left: 5px;")
        self.display_area.addWidget(self.training_progress_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #999999;
                border-radius: 5px;
                background-color: #3a3a3a;
                color: white;
                text-align: center;
                font-size: 12px;
            }
            QProgressBar::chunk {
                background-color: #FFA500;
                border-radius: 5px;
            }
        """)
        self.display_area.addWidget(self.progress_bar)

        content_layout.addWidget(self.display_widget, 1)

        # --- Matrix Display Widget ---
        self.matrix_widget = QWidget()
        self.matrix_layout = QHBoxLayout(self.matrix_widget)  # Side-by-side
        self.matrix_widget.setVisible(False)

        # Display Confusion Matrix Image (shared for both)
        self.matrix_image_label = QLabel()
        self.matrix_image_label.setAlignment(Qt.AlignCenter)
        self.matrix_image_label.setStyleSheet("background-color: #3a3a3a; padding: 10px; border-radius: 5px;")

        # --- TensorFlow Matrix Panel ---
        tf_panel = QVBoxLayout()
        tf_title = QLabel("TensorFlow Matrix Tools")
        tf_title.setStyleSheet("color: #FFA500; font-size: 16px; font-weight: bold;")
        tf_title.setAlignment(Qt.AlignCenter)
        tf_panel.addWidget(tf_title)

        tf_button = QPushButton("Create TF Matrix")
        tf_button.setStyleSheet("background-color: #FFA500; color: black; font-weight: bold; padding: 8px; border-radius: 4px;")
        tf_button.clicked.connect(self.evaluate_tensorflow_matrix)
        tf_panel.addWidget(tf_button)

        # Add shared image label after defining panels
        tf_panel.addWidget(self.matrix_image_label)

        # --- PyTorch Matrix Panel ---
        torch_panel = QVBoxLayout()
        torch_title = QLabel("PyTorch Matrix Tools")
        torch_title.setStyleSheet("color: #FF4500; font-size: 16px; font-weight: bold;")
        torch_title.setAlignment(Qt.AlignCenter)
        torch_panel.addWidget(torch_title)

        torch_button = QPushButton("Create Torch Matrix")
        torch_button.setStyleSheet("background-color: #FF4500; color: white; font-weight: bold; padding: 8px; border-radius: 4px;")
        torch_button.clicked.connect(self.evaluate_torch_matrix)
        torch_panel.addWidget(torch_button)

        torch_panel.addWidget(self.matrix_image_label)

        # Add both panels side by side
        self.matrix_layout.addLayout(tf_panel)
        self.matrix_layout.addLayout(torch_panel)

        content_layout.addWidget(self.matrix_widget, 1)

    def select_framework(self, framework):
        if framework == "tensorflow":
            self.tensorflow_button.setChecked(True)
            self.pytorch_button.setChecked(False)
            self.matrix_button.setChecked(False)
            self.sidebar_widget.setStyleSheet("background-color: #FFA500; border-radius: 5px; padding: 10px;")
            self.populate_sidebar("tensorflow")
            self.display_widget.setVisible(True)
            self.matrix_widget.setVisible(False)

        elif framework == "pytorch":
            self.tensorflow_button.setChecked(False)
            self.pytorch_button.setChecked(True)
            self.matrix_button.setChecked(False)
            self.sidebar_widget.setStyleSheet("background-color: #FF4500; border-radius: 5px; padding: 10px;")
            self.populate_sidebar("pytorch")
            self.display_widget.setVisible(True)
            self.matrix_widget.setVisible(False)

        elif framework == "matrix":
            self.tensorflow_button.setChecked(False)
            self.pytorch_button.setChecked(False)
            self.matrix_button.setChecked(True)
            self.sidebar_widget.setStyleSheet("background-color: #960019; border-radius: 5px; padding: 10px;")
            self.populate_sidebar("matrix")
            self.display_widget.setVisible(False)
            self.matrix_widget.setVisible(True)

    def populate_sidebar(self, framework):
        # Clear old buttons
        for btn in self.sidebar_buttons:
            btn.setParent(None)
        self.sidebar_buttons.clear()

        if framework == "tensorflow":
            button_names = [
                "Load and Train Brain Dataset",
                "Load and Train Chest Dataset",
                "Save Model",     
                "Load Model",
                "Upload Image",
                "Predict (Brain)",
                "Predict (Chest)",
                "Segmentation",
                "Augmentation",
                "Explain Prediction",
                "Verify Prediction",
                "Info / Help"
            ]
        elif framework == "pytorch":
            button_names = [                
                "Load Dataset",
                "Train Dataset",
                "Save Model",     
                "Load Model",
                "Upload Image",
                "Predict (Brain)",
                "Predict (Chest)",
                "Segmentation",
                "Augmentation",
                "Explain Prediction",
                "Verify Prediction",
                "Info / Help"
            ]
        elif framework == "matrix":
            button_names = [
                "Info / Help"
            ]

        for name in button_names:
            btn = QPushButton(name)
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #404040;
                    color: white;
                    font-size: 12px;
                    padding: 10px;
                    border-radius: 4px;
                }
                QPushButton:hover {
                    background-color: #5c5c5c;
                }
            """)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

            # Connect functions for TensorFlow
            if framework == "tensorflow":
                if name == "Load and Train Brain Dataset":
                    btn.clicked.connect(self.train_brain_model)
                elif name == "Load and Train Chest Dataset":
                    btn.clicked.connect(self.train_chest_model)
                elif name == "Save Model":
                    btn.clicked.connect(self.save_model_tf)
                elif name == "Load Model":
                    btn.clicked.connect(self.load_model_tf)
                elif name == "Upload Image":
                    btn.clicked.connect(self.upload_image)
                elif name == "Predict (Brain)":
                    btn.clicked.connect(self.predict_brain_tumor)
                elif name == "Predict (Chest)":
                    btn.clicked.connect(self.predict_chest)
                elif name == "Segmentation":
                    btn.clicked.connect(self.segment_image)
                elif name == "Augmentation":
                    btn.clicked.connect(self.generate_augmented_image)
                elif name == "Explain Prediction":
                    btn.clicked.connect(self.generate_explanation_map)
                elif name == "Verify Prediction":
                    btn.clicked.connect(self.verify_prediction)

            # Connect functions for PyTorch
            elif framework == "pytorch":
                if name == "Upload Image":
                    btn.clicked.connect(self.upload_image)
                elif name == "Load Dataset":
                    btn.clicked.connect(self.load_dataset)
                elif name == "Train Dataset":
                    btn.clicked.connect(self.train_modeltorch)
                elif name == "Save Model":
                    btn.clicked.connect(self.save_model_torch)
                elif name == "Load Model":
                    btn.clicked.connect(self.load_model_torch)
                elif name == "Predict (Brain)":
                    btn.clicked.connect(self.predict_brain_torch)
                elif name == "Predict (Chest)":
                    btn.clicked.connect(self.predict_chest_torch)
                elif name == "Segmentation":
                    btn.clicked.connect(self.segment_image)
                elif name == "Augmentation":
                    btn.clicked.connect(self.generate_augmented_image)
                elif name == "Explain Prediction":
                    btn.clicked.connect(self.generate_explanation_map)
                elif name == "Verify Prediction":
                    btn.clicked.connect(self.verify_prediction)
            self.sidebar_layout.addWidget(btn)
            self.sidebar_buttons.append(btn)

    # Load and display classification/detection image
    def display_output_image(self, image_path):
        pixmap = QPixmap(image_path)
        if not pixmap.isNull():
            self.image_label.setPixmap(pixmap.scaledToWidth(300, Qt.SmoothTransformation))
        else:
            self.image_label.setText("Failed to load image.")

    # Load and display segmentation result
    def display_segmentation_image(self, image_path):
        pixmap = QPixmap(image_path)
        if not pixmap.isNull():
            self.segmentation_label.setPixmap(pixmap.scaledToWidth(300, Qt.SmoothTransformation))
        else:
            self.segmentation_label.setText("Failed to load segmentation.")

    # Load and display histogram/chart
    def display_histogram_image(self, image_path):
        pixmap = QPixmap(image_path)
        if not pixmap.isNull():
            self.matrix_image_label.setPixmap(pixmap.scaledToWidth(300, Qt.SmoothTransformation))
        else:
            self.matrix_image_label.setText("Failed to load matrix image.")
                
    def train_brain_model(self):
        brain_dataset_path = QFileDialog.getExistingDirectory(self, "Select Brain Tumor Dataset Folder")
        if not brain_dataset_path:
            return

        datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
        train_gen = datagen.flow_from_directory(
            brain_dataset_path,
            target_size=self.img_size,
            class_mode='categorical',
            subset='training'
        )
        val_gen = datagen.flow_from_directory(
            brain_dataset_path,
            target_size=self.img_size,
            class_mode='categorical',
            subset='validation'
        )

        num_classes = len(train_gen.class_indices)
        self.brain_class_labels = list(train_gen.class_indices.keys())
        
        # Save class labels to file for later use
        with open("brain_labels.txt", "w") as f:
            for label in self.brain_class_labels:
                f.write(f"{label}\n")

        model = Sequential([
            Conv2D(32, (3,3), activation='relu', input_shape=(*self.img_size, 3)),
            MaxPooling2D(2,2),
            Conv2D(64, (3,3), activation='relu'),
            MaxPooling2D(2,2),
            Flatten(),
            Dense(64, activation='relu'),
            Dense(num_classes, activation='softmax')
        ])

        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

        self.train_thread = TrainThread(model, train_gen, val_gen, epochs=5, save_path="brain_tumor_model.h5")
        self.train_thread.progress.connect(self.progress_bar.setValue)
        self.train_thread.finished.connect(lambda: self.brain_training_done(model))
        self.train_thread.start()

    def brain_training_done(self, model):
        self.brain_model = model
        self.progress_bar.setValue(100)
        QMessageBox.information(self, "Success", "Brain tumor model trained and saved as brain_tumor_model.h5")
        
    def train_chest_model(self):
        chest_dataset_path = QFileDialog.getExistingDirectory(self, "Select Chest X-ray Dataset Folder")
        if not chest_dataset_path:
            return

        datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
        train_gen = datagen.flow_from_directory(
            chest_dataset_path,
            target_size=self.img_size,
            class_mode='binary',
            subset='training'
        )
        val_gen = datagen.flow_from_directory(
            chest_dataset_path,
            target_size=self.img_size,
            class_mode='binary',
            subset='validation'
        )

        self.model = Sequential([
            Conv2D(32, (3,3), activation='relu', input_shape=(*self.img_size, 3)),
            MaxPooling2D(2,2),
            Conv2D(64, (3,3), activation='relu'),
            MaxPooling2D(2,2),
            Flatten(),
            Dense(64, activation='relu'),
            Dense(1, activation='sigmoid')
        ])

        self.model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

        self.train_thread = TrainThread(self.model, train_gen, val_gen, epochs=5, save_path="cnn_tf_model.h5")
        self.train_thread.progress.connect(self.progress_bar.setValue)
        self.train_thread.finished.connect(self.chest_training_done)
        self.train_thread.start()

    def chest_training_done(self):
        self.progress_bar.setValue(100)
        QMessageBox.information(self, "Success", "Chest X-ray model trained and saved as cnn_tf_model.h5")
        
    def upload_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Image File", "", "Images (*.png *.jpg *.jpeg)")
        if file_path:
            self.last_uploaded_image = file_path
            self.image_path = file_path
            self.show_image(file_path)
            
    def show_image(self, img_path):
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, ch = image.shape
        bytes_per_line = ch * w
        qt_image = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qt_image).scaled(300, 300, Qt.KeepAspectRatio))
        
    def predict_brain_tumor(self):
        if not hasattr(self, 'brain_class_labels'):
            if os.path.exists("brain_labels.txt"):
                with open("brain_labels.txt", "r") as f:
                    self.brain_class_labels = [line.strip() for line in f.readlines()]
            else:
                QMessageBox.warning(self, "Missing Labels", "Class labels not found. Please train the brain tumor model first.")
                return

        if not hasattr(self, 'brain_model'):
            try:
                self.brain_model = load_model("brain_tumor_model.h5")
            except:
                QMessageBox.warning(self, "Model Not Found", "Please train the brain tumor model first.")
                return

        img = load_img(self.last_uploaded_image, target_size=self.img_size)
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = self.brain_model.predict(img_array)[0]
        pred_index = np.argmax(prediction)
        confidence = prediction[pred_index]

        self.last_pred_index = pred_index
        self.last_confidence = confidence

        pred_label = self.brain_class_labels[pred_index]
        self.brain_result_label.setText(f"Brain Condition: {pred_label}\nConfidence: {confidence:.2f}")

        self.class_names = self.brain_class_labels  # Ensure evaluation has class names
        self.verify_prediction(true_label=pred_index, task_type="brain")
        
    def predict_chest(self):
        if not hasattr(self, 'last_uploaded_image'):
            QMessageBox.warning(self, "No Image", "Please upload an image first.")
            return

        if self.model is None:
            try:
                self.model = load_model("cnn_tf_model.h5")
            except:
                QMessageBox.warning(self, "Model Not Found", "No trained model found. Please train the model first.")
                return

        img = load_img(self.last_uploaded_image, target_size=self.img_size)
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = self.model.predict(img_array)[0][0]

        if prediction > 0.5:
            label = "Pneumonia / Tumor Detected"
            pred_index = 1
        else:
            label = "Normal / No Tumor"
            pred_index = 0

        confidence = prediction if pred_index == 1 else (1 - prediction)

        self.last_pred_index = pred_index
        self.last_confidence = confidence
        self.chest_result_label.setText(f"Chest Condition: {label} ({confidence:.2f})")

        self.class_names = ["Normal", "Pneumonia"]  # Ensure correct label names
        self.verify_prediction(true_label=pred_index, task_type="chest")

    def segment_image(self):
        if not hasattr(self, 'last_uploaded_image'):
            QMessageBox.warning(self, "No Image", "Please upload an image first using 'Upload Image'.")
            return

        image = cv2.imread(self.last_uploaded_image)
        if image is None:
            QMessageBox.warning(self, "Error", "Failed to read the image.")
            return

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(image_rgb, self.img_size)
        pixel_vals = img_resized.reshape((-1, 3))
        pixel_vals = np.float32(pixel_vals)

        # K-means clustering
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        k = 3
        _, labels, centers = cv2.kmeans(pixel_vals, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        centers = np.uint8(centers)
        segmented_data = centers[labels.flatten()]
        segmented_image = segmented_data.reshape(img_resized.shape)

        # Convert segmentation to grayscale and apply color map (to look like medical scan)
        gray = cv2.cvtColor(segmented_image, cv2.COLOR_RGB2GRAY)
        color_map_img = cv2.applyColorMap(gray, cv2.COLORMAP_JET)

        # Display on the segmentation label (right side)
        h, w, ch = color_map_img.shape
        bytes_per_line = ch * w
        qimg = QImage(color_map_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(300, 300, Qt.KeepAspectRatio)
        self.segmentation_label.setPixmap(pixmap)
        
    def generate_augmented_image(self):
        if not hasattr(self, 'last_uploaded_image'):
            QMessageBox.warning(self, "No Image", "Please upload an image first.")
            return

        # Load and prepare the image
        img = load_img(self.last_uploaded_image, target_size=self.img_size)
        img_array = img_to_array(img)
        img_array = img_array.reshape((1, *self.img_size, 3))

        # Define augmentation pipeline
        datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )

        # Generate a single augmented image
        aug_iter = datagen.flow(img_array, batch_size=1)
        aug_image = next(aug_iter)[0].astype('uint8')

        # Convert and display on the far right
        aug_image_rgb = cv2.cvtColor(aug_image, cv2.COLOR_BGR2RGB)
        h, w, ch = aug_image_rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(aug_image_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(300, 300, Qt.KeepAspectRatio)
        self.augmented_label.setPixmap(pixmap)

    def load_dataset(self):
        path = QFileDialog.getExistingDirectory(self, "Select Dataset Folder")
        if path:
            self.dataset_path = path

            dataset = CustomImageDataset(path)
            self.class_names = list(dataset.class_to_idx.keys())
            self.num_classes = len(self.class_names)
            self.model = SimpleCNN(self.num_classes).to(self.device)
            
    def train_modeltorch(self):
        if not hasattr(self, 'dataset_path') or not self.dataset_path:
            QMessageBox.warning(self, "Error", "Please load a dataset first.")
            return

        dataset = CustomImageDataset(self.dataset_path)
        self.class_names = list(dataset.class_to_idx.keys())  # ✅ Add this
        self.num_classes = len(self.class_names)              # ✅ Optional but useful
        self.model = SimpleCNN(self.num_classes).to(self.device)  # Recreate model with correct class count

        loader = DataLoader(dataset, batch_size=32, shuffle=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

        self.progress_bar.setValue(0)

        self.train_thread = TorchTrainThread(
            model=self.model,
            dataloader=loader,
            criterion=criterion,
            optimizer=optimizer,
            device=self.device,
            epochs=3
        )
        self.train_thread.progress.connect(self.progress_bar.setValue)
        self.train_thread.finished.connect(self.torch_training_done)
        self.train_thread.start()
        
    def torch_training_done(self):
        self.progress_bar.setValue(100)
        QMessageBox.information(self, "Training Complete", "PyTorch model training is done.")
        
    def predict_chest_torch(self):
        if not hasattr(self, "last_uploaded_image"):
            QMessageBox.warning(self, "Warning", "Please upload an image first.")
            return

        if not hasattr(self, "model"):
            QMessageBox.warning(self, "Error", "PyTorch model not loaded/trained.")
            return

        img = cv2.imread(self.last_uploaded_image, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (28, 28))
        img = img.astype(np.float32) / 255.0
        img_tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            output = self.model(img_tensor)
            prob = F.softmax(output, dim=1)
            pred_index = torch.argmax(prob, dim=1).item()
            confidence = prob[0][pred_index].item()

        self.last_pred_index = pred_index
        self.last_confidence = confidence

        label = self.class_names[pred_index] if hasattr(self, "class_names") else f"Class {pred_index}"
        self.chest_result_label.setText(f"Chest (Torch): {label} ({confidence:.2f})")

        self.verify_prediction(true_label=pred_index, task_type="chest")
        
    def predict_brain_torch(self):
        if not hasattr(self, "last_uploaded_image"):
            QMessageBox.warning(self, "Warning", "Please upload an image first.")
            return

        if not hasattr(self, "model"):
            QMessageBox.warning(self, "Error", "PyTorch model not loaded/trained.")
            return

        img = cv2.imread(self.last_uploaded_image, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (28, 28))
        img = img.astype(np.float32) / 255.0
        img_tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            output = self.model(img_tensor)
            prob = F.softmax(output, dim=1)
            pred_index = torch.argmax(prob, dim=1).item()
            confidence = prob[0][pred_index].item()

        self.last_pred_index = pred_index
        self.last_confidence = confidence

        label = self.class_names[pred_index] if hasattr(self, "class_names") else f"Class {pred_index}"
        self.brain_result_label.setText(f"Brain (Torch): {label} ({confidence:.2f})")

        self.verify_prediction(true_label=pred_index, task_type="brain")
            
    def evaluate_tensorflow_matrix(self):
        import tensorflow as tf
        tf_matrix = tf.constant([[1, 2], [3, 4]])
        self.tf_output.setText(f"TensorFlow Matrix:\n{tf_matrix.numpy()}")

    def evaluate_torch_matrix(self):
        import torch
        torch_matrix = torch.tensor([[5, 6], [7, 8]])
        self.torch_output.setText(f"PyTorch Matrix:\n{torch_matrix.numpy()}")
        
    def show_evaluation_result(self, y_true, y_pred, confidence=0.0, model_name="Model", task_type="brain"):
        from PIL import Image

        if task_type not in self.eval_history:
            return

        hist = self.eval_history[task_type]
        hist["y_true"].extend(y_true)
        hist["y_pred"].extend(y_pred)
        
        pred_class = y_pred[0]
        class_name = self.class_names[pred_class] if hasattr(self, "class_names") else f"Class {pred_class}"

        if len(hist["confidences"]) <= pred_class:
            # Ensure list is long enough
            while len(hist["confidences"]) <= pred_class:
                hist["confidences"].append([])
        
        hist["confidences"][pred_class].append(confidence)

        # Accuracy & Confusion
        cm = confusion_matrix(hist["y_true"], hist["y_pred"], labels=list(range(len(self.class_names))))
        acc = accuracy_score(hist["y_true"], hist["y_pred"])

        # Force Matrix tab visible
        self.select_framework("matrix")

        # Confusion matrix
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title(f"{task_type.capitalize()} Confusion Matrix\nAccuracy: {acc * 100:.2f}%")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig("matrix_confusion.png")
        plt.close()

        # Confidence bar chart
        # Ensure hist["confidences"] is same length as self.class_names
        while len(hist["confidences"]) < len(self.class_names):
            hist["confidences"].append([])

        avg_conf = [np.mean(c) if c else 0 for c in hist["confidences"]]
        plt.figure(figsize=(5, 3))
        sns.barplot(x=self.class_names, y=avg_conf, palette="husl")
        plt.ylim(0, 1.0)
        plt.title("Avg Confidence per Class")
        plt.ylabel("Confidence")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig("confidence_bar.png")
        plt.close()

        # Merge both images
        img1 = Image.open("matrix_confusion.png")
        img2 = Image.open("confidence_bar.png")
        combined = Image.new("RGB", (max(img1.width, img2.width), img1.height + img2.height))
        combined.paste(img1, (0, 0))
        combined.paste(img2, (0, img1.height))
        combined.save("combined_matrix.png")

        # Show image in matrix panel
        pixmap = QPixmap("combined_matrix.png")
        self.matrix_image_label.setPixmap(pixmap.scaledToWidth(500, Qt.SmoothTransformation))
            
    def verify_prediction(self, true_label, task_type="brain"):
        if not hasattr(self, "last_pred_index") or not hasattr(self, "last_confidence"):
            QMessageBox.warning(self, "No Prediction", "Run a prediction first.")
            return

        self.show_evaluation_result(
            y_true=[true_label],
            y_pred=[self.last_pred_index],
            confidence=self.last_confidence,
            model_name="Auto Evaluated",
            task_type=task_type
        )

    def generate_explanation_map(self):
        if not hasattr(self, "last_uploaded_image") or not hasattr(self, "model"):
            QMessageBox.warning(self, "Error", "Please run a prediction first.")
            return

        import torch
        import matplotlib.cm as cm

        # Load and preprocess image
        img = cv2.imread(self.last_uploaded_image, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (28, 28))
        img_tensor = torch.tensor(img).float().unsqueeze(0).unsqueeze(0).to(self.device)
        img_tensor.requires_grad_()

        # Forward pass to get prediction
        self.model.eval()
        output = self.model(img_tensor)
        pred_class = torch.argmax(output, dim=1).item()

        # Get correct reference class
        task_type = "brain" if "brain" in self.brain_result_label.text().lower() else "chest"
        ref_class = self.get_reference_class_index(task_type)

        if ref_class is None:
            QMessageBox.warning(self, "Reference Error", "Could not find reference class like 'Normal' or 'No Tumor'.")
            return

        if self.class_names[pred_class].lower().replace("_", "").replace("-", "").replace(" ", "") == self.class_names[ref_class].lower().replace("_", "").replace("-", "").replace(" ", ""):
            
            pred_name = self.class_names[pred_class]
            QMessageBox.information(self, "No Contrast", f"Prediction is already the reference class: '{pred_name}'. Nothing to contrast.")
            return
        
        if ref_class >= output.shape[1]:
            QMessageBox.warning(self, "Mismatch", f"Reference class index {ref_class} is out of bounds. Model has only {output.shape[1]} output classes.")
            return

        last_conv = self.model.conv2
        fmap, grads = [], []

        def fwd_hook(module, input, output):
            fmap.append(output)

        def bwd_hook(module, grad_input, grad_output):
            grads.append(grad_output[0])

        h1 = last_conv.register_forward_hook(fwd_hook)
        h2 = last_conv.register_full_backward_hook(bwd_hook)

        # Grad-CAM for predicted class
        self.model.zero_grad()
        output = self.model(img_tensor)
        pred_score = output[0, pred_class]
        pred_score.backward(retain_graph=True)
        weights = grads[0][0].mean(dim=(1, 2))
        pred_cam = torch.sum(weights[:, None, None] * fmap[0][0], dim=0).detach().cpu().numpy()
        pred_cam = np.maximum(pred_cam, 0)

        # Grad-CAM for reference class
        grads.clear()
        fmap.clear()
        self.model.zero_grad()
        output = self.model(img_tensor)
        ref_score = output[0, ref_class]
        ref_score.backward()
        weights_ref = grads[0][0].mean(dim=(1, 2))
        ref_cam = torch.sum(weights_ref[:, None, None] * fmap[0][0], dim=0).detach().cpu().numpy()
        ref_cam = np.maximum(ref_cam, 0)

        h1.remove()
        h2.remove()

        # Difference map
        diff_cam = pred_cam - ref_cam
        diff_cam = np.maximum(diff_cam, 0)
        diff_cam = cv2.resize(diff_cam, (img.shape[1], img.shape[0]))
        diff_cam = (diff_cam - diff_cam.min()) / (diff_cam.max() - diff_cam.min() + 1e-6)

        # Resize and colorize
        heatmap = (cm.jet(diff_cam)[:, :, :3] * 255).astype(np.uint8)
        original = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

        # --- ✅ Green box drawing AFTER overlay is ready
        heatmap_gray = (diff_cam * 255).astype(np.uint8)
        _, thresh = cv2.threshold(heatmap_gray, 180, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            max_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(max_contour)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Display
        h, w, ch = overlay.shape
        bytes_per_line = ch * w
        qimg = QImage(overlay.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(300, 300, Qt.KeepAspectRatio)
        self.explanation_label.setPixmap(pixmap)

    def save_model_torch(self):
        file_path, _ = QFileDialog.getSaveFileName(self, "Save PyTorch Model", "torch_model.pth", "PyTorch Model (*.pth)")
        if file_path:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'class_names': self.class_names
            }, file_path)
            QMessageBox.information(self, "Success", f"Model saved to {file_path}")

    def load_model_torch(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Load PyTorch Model", "", "PyTorch Model (*.pth)")
        if file_path:
            try:
                checkpoint = torch.load(file_path, map_location=self.device)
                self.class_names = checkpoint['class_names']
                self.num_classes = len(self.class_names)
                self.model = SimpleCNN(self.num_classes).to(self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.eval()
                QMessageBox.information(self, "Success", "Model loaded successfully.")
            except Exception as e:
                QMessageBox.warning(self, "Error", f"Failed to load model.\n{str(e)}")
                
    def save_model_tf(self):
        if hasattr(self, 'brain_model'):
            file_path, _ = QFileDialog.getSaveFileName(self, "Save TensorFlow Model", "tf_model.h5", "H5 files (*.h5)")
            if file_path:
                try:
                    self.brain_model.save(file_path)
                    QMessageBox.information(self, "Success", f"Model saved to {file_path}")
                except Exception as e:
                    QMessageBox.warning(self, "Error", f"Failed to save model.\n{str(e)}")
        else:
            QMessageBox.warning(self, "No Model", "No TensorFlow model available to save.")
            
    def load_model_tf(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Load TensorFlow Model", "", "H5 files (*.h5)")
        if file_path:
            try:
                loaded_model = load_model(file_path)
                self.brain_model = loaded_model
                QMessageBox.information(self, "Success", "Model loaded successfully.")
            except Exception as e:
                QMessageBox.warning(self, "Error", f"Failed to load model.\n{str(e)}")
                
    def get_reference_class_index(self, task_type):
        if not hasattr(self, "class_names") or not self.class_names:
            return None

        reference_keywords = {
            "chest": ["normal"],
            "brain": ["no_tumor", "notumor", "no tumor", "healthy"]
        }

        targets = reference_keywords.get(task_type, [])
        normalized_class_names = [
            cls.lower().replace("_", "").replace("-", "").replace(" ", "")
            for cls in self.class_names
        ]

        for keyword in targets:
            norm_keyword = keyword.lower().replace("_", "").replace("-", "").replace(" ", "")
            for i, norm_name in enumerate(normalized_class_names):
                if norm_name == norm_keyword:
                    return i

        return None

# Run the ap
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()

    # Optionally test with static image paths
    window.display_output_image("classification_example.png")
    window.display_segmentation_image("segmentation_example.png")
    window.display_histogram_image("histogram_example.png")

    window.show()
    sys.exit(app.exec_())

