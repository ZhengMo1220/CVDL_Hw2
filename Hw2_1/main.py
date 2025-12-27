"""
PyQt5 GUI for Faster R-CNN Object Detection
University Homework Assignment - Task 1
"""

import sys
import os
import torch
import torchvision.transforms as transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, QDialog)
from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen, QFont
from PyQt5.QtCore import Qt
import cv2
import numpy as np
from PIL import Image

from dataset import VOC_CLASSES


class ImageDisplayDialog(QDialog):
    """Dialog to display images (like loss plot)"""
    def __init__(self, image_path, title="Image Viewer", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setGeometry(100, 100, 800, 600)
        
        layout = QVBoxLayout()
        
        # Image label
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        
        # Load and display image
        pixmap = QPixmap(image_path)
        # Scale to fit window while maintaining aspect ratio
        scaled_pixmap = pixmap.scaled(800, 600, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled_pixmap)
        
        layout.addWidget(self.image_label)
        self.setLayout(layout)


class FasterRCNNGUI(QMainWindow):
    """Main GUI for Faster R-CNN Object Detection"""
    
    def __init__(self):
        super().__init__()
        self.image_path = None
        self.original_image = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.confidence_threshold = 0.5
        
        # Get script directory for relative paths
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        
        self.initUI()
        
    def initUI(self):
        """Initialize the user interface"""
        self.setWindowTitle('Faster R-CNN Object Detection')
        self.setGeometry(100, 100, 1200, 800)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout()
        
        # Image display area
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("QLabel { background-color: #f0f0f0; border: 2px solid #cccccc; }")
        self.image_label.setMinimumSize(800, 600)
        self.image_label.setText("No image loaded")
        
        main_layout.addWidget(self.image_label)
        
        # Button layout
        button_layout = QHBoxLayout()
        
        # Load Image Button
        self.btn_load = QPushButton('Load Image')
        self.btn_load.setMinimumHeight(50)
        self.btn_load.clicked.connect(self.load_image)
        button_layout.addWidget(self.btn_load)
        
        # Show Architecture Button
        self.btn_architecture = QPushButton('1.1 Show Architecture')
        self.btn_architecture.setMinimumHeight(50)
        self.btn_architecture.clicked.connect(self.show_architecture)
        button_layout.addWidget(self.btn_architecture)
        
        # Show Training Loss Button
        self.btn_loss = QPushButton('1.2 Show Training Loss')
        self.btn_loss.setMinimumHeight(50)
        self.btn_loss.clicked.connect(self.show_training_loss)
        button_layout.addWidget(self.btn_loss)
        
        # Inference Button
        self.btn_inference = QPushButton('1.3 Inference')
        self.btn_inference.setMinimumHeight(50)
        self.btn_inference.clicked.connect(self.run_inference)
        button_layout.addWidget(self.btn_inference)
        
        main_layout.addLayout(button_layout)
        
        # Status label
        self.status_label = QLabel('Ready')
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("QLabel { padding: 10px; background-color: #e0e0e0; }")
        main_layout.addWidget(self.status_label)
        
        central_widget.setLayout(main_layout)
        
    def load_image(self):
        """Load an image from file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp);;All Files (*)"
        )
        
        if file_path:
            self.image_path = file_path
            self.original_image = cv2.imread(file_path)
            self.original_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
            
            # Display image
            self.display_image(self.original_image)
            self.status_label.setText(f'Loaded: {os.path.basename(file_path)}')
            
    def display_image(self, image_array):
        """Display numpy array as image in QLabel"""
        height, width, channel = image_array.shape
        bytes_per_line = 3 * width
        q_image = QImage(image_array.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        
        # Scale to fit label while maintaining aspect ratio
        scaled_pixmap = pixmap.scaled(
            self.image_label.width(),
            self.image_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.image_label.setPixmap(scaled_pixmap)
        
    def get_model(self, num_classes=21):
        """
        Load Faster R-CNN model with modified classifier
        
        Args:
            num_classes: Number of classes (21 for VOC)
            
        Returns:
            model: Faster R-CNN model
        """
        model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        return model
        
    def show_architecture(self):
        """Print model architecture to console"""
        self.status_label.setText('Loading model architecture...')
        
        try:
            # Load model
            model = self.get_model(num_classes=21)
            
            print("\n" + "="*80)
            print("FASTER R-CNN MODEL ARCHITECTURE")
            print("="*80)
            print(model)
            print("="*80 + "\n")
            
            self.status_label.setText('Model architecture printed to console')
            
        except Exception as e:
            self.status_label.setText(f'Error: {str(e)}')
            print(f"Error loading model: {e}")
            
    def show_training_loss(self):
        """Display training loss plot"""
        loss_plot_path = os.path.join(self.script_dir, 'loss.jpg')
        
        if not os.path.exists(loss_plot_path):
            self.status_label.setText('Error: loss.jpg not found. Train the model first.')
            return
            
        try:
            # Open dialog to show loss plot
            dialog = ImageDisplayDialog(loss_plot_path, "Training Loss", self)
            dialog.exec_()
            self.status_label.setText('Displayed training loss plot')
            
        except Exception as e:
            self.status_label.setText(f'Error: {str(e)}')
            print(f"Error displaying loss plot: {e}")
            
    def run_inference(self):
        """Run object detection inference on loaded image"""
        if self.image_path is None:
            self.status_label.setText('Error: Please load an image first')
            return
            
        model_path = os.path.join(self.script_dir, 'model', 'fasterrcnn_voc.pth')
        
        if not os.path.exists(model_path):
            self.status_label.setText('Error: Model not found. Train the model first.')
            return
            
        try:
            self.status_label.setText('Running inference...')
            QApplication.processEvents()  # Update UI
            
            # Load model
            if self.model is None:
                self.model = self.get_model(num_classes=21)
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                self.model.to(self.device)
                self.model.eval()
            
            # Prepare image
            image = Image.open(self.image_path).convert('RGB')
            transform = transforms.Compose([transforms.ToTensor()])
            image_tensor = transform(image).to(self.device)
            
            # Inference
            with torch.no_grad():
                predictions = self.model([image_tensor])[0]
            
            # Draw detections
            result_image = self.draw_detections(
                self.original_image.copy(),
                predictions,
                self.confidence_threshold
            )
            
            # Display result
            self.display_image(result_image)
            
            # Count detections
            num_detections = (predictions['scores'] > self.confidence_threshold).sum().item()
            self.status_label.setText(f'Inference complete. Detected {num_detections} objects.')
            
        except Exception as e:
            self.status_label.setText(f'Error during inference: {str(e)}')
            print(f"Error during inference: {e}")
            import traceback
            traceback.print_exc()
            
    def draw_detections(self, image, predictions, threshold=0.5):
        """
        Draw bounding boxes and labels on image
        
        Args:
            image: numpy array (RGB)
            predictions: model predictions dict
            threshold: confidence threshold
            
        Returns:
            image with drawn boxes
        """
        boxes = predictions['boxes'].cpu().numpy()
        labels = predictions['labels'].cpu().numpy()
        scores = predictions['scores'].cpu().numpy()
        
        # Filter by confidence threshold
        keep = scores > threshold
        boxes = boxes[keep]
        labels = labels[keep]
        scores = scores[keep]
        
        # Define colors for different classes (BGR format for OpenCV)
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
            (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0),
            (128, 0, 128), (0, 128, 128), (255, 128, 0), (255, 0, 128), (128, 255, 0),
            (0, 255, 128), (128, 0, 255), (0, 128, 255), (192, 192, 192), (128, 128, 128)
        ]
        
        # Draw each detection
        for box, label, score in zip(boxes, labels, scores):
            x1, y1, x2, y2 = box.astype(int)
            
            # Get class name and color
            class_name = VOC_CLASSES[label] if label < len(VOC_CLASSES) else f"Class {label}"
            color = colors[label % len(colors)]
            
            # Draw bounding box
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label text
            label_text = f"{class_name}: {score:.2f}"
            
            # Get text size for background rectangle
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            (text_width, text_height), baseline = cv2.getTextSize(
                label_text, font, font_scale, thickness
            )
            
            # Draw background rectangle for text
            cv2.rectangle(
                image,
                (x1, y1 - text_height - 10),
                (x1 + text_width, y1),
                color,
                -1
            )
            
            # Draw text
            cv2.putText(
                image,
                label_text,
                (x1, y1 - 5),
                font,
                font_scale,
                (255, 255, 255),
                thickness
            )
        
        return image


def main():
    """Main entry point"""
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    
    # Create and show GUI
    gui = FasterRCNNGUI()
    gui.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
