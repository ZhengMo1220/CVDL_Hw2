"""
PyQt5 GUI for ResNet18 CIFAR-10 Classifier
University Homework Assignment - Task 2
"""

import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.models import resnet18
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, QDialog)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas


# CIFAR-10 class names
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


class ImageDisplayDialog(QDialog):
    """Dialog to display images (like loss/accuracy plot)"""
    def __init__(self, image_path, title="Image Viewer", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setGeometry(100, 100, 1000, 600)
        
        layout = QVBoxLayout()
        
        # Image label
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        
        # Load and display image
        pixmap = QPixmap(image_path)
        # Scale to fit window while maintaining aspect ratio
        scaled_pixmap = pixmap.scaled(1000, 600, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled_pixmap)
        
        layout.addWidget(self.image_label)
        self.setLayout(layout)


class HistogramDialog(QDialog):
    """Dialog to display probability histogram"""
    def __init__(self, probabilities, class_names, predicted_class, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Class Probability Distribution")
        self.setGeometry(100, 100, 800, 600)
        
        layout = QVBoxLayout()
        
        # Create matplotlib figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create bar chart
        x_pos = np.arange(len(class_names))
        colors = ['green' if i == predicted_class else 'steelblue' for i in range(len(class_names))]
        
        bars = ax.bar(x_pos, probabilities, color=colors, alpha=0.7, edgecolor='black')
        
        # Customize plot
        ax.set_xlabel('Class', fontsize=12, fontweight='bold')
        ax.set_ylabel('Probability', fontsize=12, fontweight='bold')
        ax.set_title('CIFAR-10 Classification Probabilities', fontsize=14, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, (bar, prob) in enumerate(zip(bars, probabilities)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{prob:.2%}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        
        # Embed in Qt
        canvas = FigureCanvas(fig)
        layout.addWidget(canvas)
        
        self.setLayout(layout)


class ResNet18CIFAR10GUI(QMainWindow):
    """Main GUI for ResNet18 CIFAR-10 Classification"""
    
    def __init__(self):
        super().__init__()
        self.image_path = None
        self.display_image_array = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.confidence_threshold = 0.7  # Threshold for "Others" classification
        
        # CIFAR-10 normalization parameters
        self.mean = [0.4914, 0.4822, 0.4465]
        self.std = [0.2023, 0.1994, 0.2010]
        
        # Get script directory for relative paths
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        
        self.initUI()
        
    def initUI(self):
        """Initialize the user interface"""
        self.setWindowTitle('ResNet18 CIFAR-10')
        self.setGeometry(100, 100, 1000, 800)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout()
        
        # Image display area
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("QLabel { background-color: #f0f0f0; border: 2px solid #cccccc; }")
        self.image_label.setMinimumSize(600, 400)
        self.image_label.setText("No image loaded")
        
        main_layout.addWidget(self.image_label)
        
        # Prediction label
        self.prediction_label = QLabel()
        self.prediction_label.setAlignment(Qt.AlignCenter)
        self.prediction_label.setStyleSheet(
            "QLabel { font-size: 18pt; font-weight: bold; padding: 15px; "
            "background-color: #e8f4f8; border: 2px solid #4a90e2; border-radius: 5px; }"
        )
        self.prediction_label.setText("Prediction will appear here")
        main_layout.addWidget(self.prediction_label)
        
        # Button layout (2x2 grid)
        button_widget = QWidget()
        button_grid = QVBoxLayout()
        
        # First row of buttons
        row1 = QHBoxLayout()
        self.btn_load = QPushButton('2.1 Load and Show Image')
        self.btn_load.setMinimumHeight(50)
        self.btn_load.clicked.connect(self.load_and_show_image)
        row1.addWidget(self.btn_load)
        
        self.btn_architecture = QPushButton('2.2 Show Model Structure')
        self.btn_architecture.setMinimumHeight(50)
        self.btn_architecture.clicked.connect(self.show_model_structure)
        row1.addWidget(self.btn_architecture)
        
        # Second row of buttons
        row2 = QHBoxLayout()
        self.btn_metrics = QPushButton('2.3 Show Acc and Loss')
        self.btn_metrics.setMinimumHeight(50)
        self.btn_metrics.clicked.connect(self.show_acc_and_loss)
        row2.addWidget(self.btn_metrics)
        
        self.btn_inference = QPushButton('2.4 Inference')
        self.btn_inference.setMinimumHeight(50)
        self.btn_inference.clicked.connect(self.run_inference)
        row2.addWidget(self.btn_inference)
        
        button_grid.addLayout(row1)
        button_grid.addLayout(row2)
        button_widget.setLayout(button_grid)
        main_layout.addWidget(button_widget)
        
        # Status label
        self.status_label = QLabel('Ready')
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("QLabel { padding: 10px; background-color: #e0e0e0; }")
        main_layout.addWidget(self.status_label)
        
        central_widget.setLayout(main_layout)
        
    def get_modified_resnet18(self, num_classes=10):
        """
        Get modified ResNet18 for CIFAR-10
        
        Args:
            num_classes: Number of classes
            
        Returns:
            Modified ResNet18 model
        """
        model = resnet18(weights=None)
        
        # Modifications for 32x32 input
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(512, num_classes)
        
        return model
        
    def load_and_show_image(self):
        """Load an image and resize to 32x32"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp);;All Files (*)"
        )
        
        if file_path:
            self.image_path = file_path
            
            # Read and resize to 32x32
            image = cv2.imread(file_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_32x32 = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
            
            # Store for inference
            self.display_image_array = image_32x32
            
            # Display upscaled version for better visibility
            display_size = 320  # 10x upscale for display
            image_display = cv2.resize(image_32x32, (display_size, display_size), 
                                      interpolation=cv2.INTER_NEAREST)
            
            self.display_image_on_label(image_display)
            self.status_label.setText(f'Loaded and resized: {os.path.basename(file_path)} (32x32)')
            self.prediction_label.setText("Image loaded. Click 2.4 Inference to classify.")
            
    def display_image_on_label(self, image_array):
        """Display numpy array as image in QLabel"""
        height, width, channel = image_array.shape
        bytes_per_line = 3 * width
        q_image = QImage(image_array.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        
        # Scale to fit label
        scaled_pixmap = pixmap.scaled(
            self.image_label.width(),
            self.image_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.image_label.setPixmap(scaled_pixmap)
        
    def show_model_structure(self):
        """Print modified ResNet18 structure to console"""
        self.status_label.setText('Loading model structure...')
        
        try:
            model = self.get_modified_resnet18(num_classes=10)
            
            print("\n" + "="*80)
            print("MODIFIED RESNET18 MODEL ARCHITECTURE (for CIFAR-10)")
            print("="*80)
            print(model)
            print("="*80 + "\n")
            
            self.status_label.setText('Model structure printed to console')
            
        except Exception as e:
            self.status_label.setText(f'Error: {str(e)}')
            print(f"Error loading model: {e}")
            
    def show_acc_and_loss(self):
        """Display loss and accuracy plot"""
        plot_path = os.path.join(self.script_dir, 'Loss&Acc.jpg')
        
        if not os.path.exists(plot_path):
            self.status_label.setText('Error: Loss&Acc.jpg not found. Train the model first.')
            return
            
        try:
            dialog = ImageDisplayDialog(plot_path, "Training Loss and Accuracy", self)
            dialog.exec_()
            self.status_label.setText('Displayed training metrics')
            
        except Exception as e:
            self.status_label.setText(f'Error: {str(e)}')
            print(f"Error displaying metrics: {e}")
            
    def run_inference(self):
        """Run classification inference on loaded image"""
        if self.image_path is None or self.display_image_array is None:
            self.status_label.setText('Error: Please load an image first (2.1)')
            return
            
        model_path = os.path.join(self.script_dir, 'model', 'weight.pth')
        
        if not os.path.exists(model_path):
            self.status_label.setText('Error: Model not found. Train the model first.')
            return
            
        try:
            self.status_label.setText('Running inference...')
            QApplication.processEvents()
            
            # Load model
            if self.model is None:
                self.model = self.get_modified_resnet18(num_classes=10)
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                self.model.to(self.device)
                self.model.eval()
            
            # Prepare image tensor
            image_pil = Image.fromarray(self.display_image_array)
            
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(self.mean, self.std)
            ])
            
            image_tensor = transform(image_pil).unsqueeze(0).to(self.device)
            
            # Inference
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()
            
            # Get prediction
            predicted_idx = np.argmax(probabilities)
            max_probability = probabilities[predicted_idx]
            
            # Check if confidence is above threshold
            if max_probability < self.confidence_threshold:
                prediction_text = f"Others (Max confidence: {max_probability*100:.2f}%)"
                self.prediction_label.setStyleSheet(
                    "QLabel { font-size: 18pt; font-weight: bold; padding: 15px; "
                    "background-color: #fff4e6; border: 2px solid #ff9800; border-radius: 5px; }"
                )
            else:
                class_name = CIFAR10_CLASSES[predicted_idx]
                prediction_text = f"{class_name.capitalize()} ({max_probability*100:.1f}%)"
                self.prediction_label.setStyleSheet(
                    "QLabel { font-size: 18pt; font-weight: bold; padding: 15px; "
                    "background-color: #e8f5e9; border: 2px solid #4caf50; border-radius: 5px; }"
                )
            
            self.prediction_label.setText(prediction_text)
            self.status_label.setText('Inference complete. Showing probability histogram...')
            
            # Show histogram
            self.show_probability_histogram(probabilities, predicted_idx)
            
        except Exception as e:
            self.status_label.setText(f'Error during inference: {str(e)}')
            print(f"Error during inference: {e}")
            import traceback
            traceback.print_exc()
            
    def show_probability_histogram(self, probabilities, predicted_class):
        """
        Show probability histogram in a popup window
        
        Args:
            probabilities: numpy array of class probabilities
            predicted_class: index of predicted class
        """
        try:
            dialog = HistogramDialog(probabilities, CIFAR10_CLASSES, predicted_class, self)
            dialog.exec_()
            self.status_label.setText('Inference complete.')
            
        except Exception as e:
            print(f"Error showing histogram: {e}")
            import traceback
            traceback.print_exc()


def main():
    """Main entry point"""
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    
    # Create and show GUI
    gui = ResNet18CIFAR10GUI()
    gui.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
