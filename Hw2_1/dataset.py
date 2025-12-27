"""
VOC Dataset Wrapper for Faster R-CNN
Converts VOC XML annotations to the format required by torchvision Faster R-CNN
"""

import os
import torch
from torch.utils.data import Dataset
from torchvision.datasets import VOCDetection
import xml.etree.ElementTree as ET
from PIL import Image


# VOC Class names (20 classes + background)
VOC_CLASSES = [
    '__background__',  # always index 0
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]


class VOCDatasetWrapper(Dataset):
    """
    Wrapper for VOCDetection that converts annotations to Faster R-CNN format
    """
    def __init__(self, root, year='2007', image_set='train', download=True, transforms=None):
        """
        Args:
            root: Root directory where dataset exists or will be downloaded
            year: Dataset year (e.g., '2007', '2012')
            image_set: 'train', 'val', 'trainval', or 'test'
            download: Whether to download if not found
            transforms: Optional transforms to be applied (should be from torchvision.transforms)
        """
        self.voc_dataset = VOCDetection(
            root=root,
            year=year,
            image_set=image_set,
            download=download
        )
        self.transforms = transforms
        self.class_to_idx = {cls: idx for idx, cls in enumerate(VOC_CLASSES)}
        
    def __len__(self):
        return len(self.voc_dataset)
    
    def __getitem__(self, idx):
        """
        Returns:
            image: PIL Image or Tensor (depending on transforms)
            target: dict containing:
                - boxes: FloatTensor[N, 4] in (xmin, ymin, xmax, ymax) format
                - labels: IntTensor[N] with class indices
                - image_id: Tensor with image ID
                - area: FloatTensor[N] with bounding box areas
                - iscrowd: UInt8Tensor[N] (0 for all VOC objects)
        """
        img, annotation = self.voc_dataset[idx]
        
        # Parse XML annotation
        boxes, labels = self._parse_annotation(annotation)
        
        # Convert to tensors
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        
        # Calculate area
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        
        # Create target dictionary
        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([idx]),
            'area': area,
            'iscrowd': torch.zeros((len(labels),), dtype=torch.uint8)
        }
        
        # Apply transforms if any
        if self.transforms is not None:
            img = self.transforms(img)
        
        return img, target
    
    def _parse_annotation(self, annotation):
        """
        Parse VOC XML annotation to extract bounding boxes and labels
        
        Args:
            annotation: Dictionary containing annotation data from VOCDetection
            
        Returns:
            boxes: List of [xmin, ymin, xmax, ymax]
            labels: List of class indices
        """
        boxes = []
        labels = []
        
        # Get all objects in the annotation
        objects = annotation['annotation']['object']
        
        # Handle case where there's only one object (not a list)
        if not isinstance(objects, list):
            objects = [objects]
        
        for obj in objects:
            # Get class name and convert to index
            class_name = obj['name']
            if class_name not in self.class_to_idx:
                continue  # Skip unknown classes
            
            label = self.class_to_idx[class_name]
            
            # Get bounding box
            bbox = obj['bndbox']
            xmin = float(bbox['xmin'])
            ymin = float(bbox['ymin'])
            xmax = float(bbox['xmax'])
            ymax = float(bbox['ymax'])
            
            # VOC bounding boxes are 1-indexed, convert to 0-indexed
            boxes.append([xmin - 1, ymin - 1, xmax - 1, ymax - 1])
            labels.append(label)
        
        return boxes, labels


def collate_fn(batch):
    """
    Custom collate function for DataLoader to handle varying number of objects
    
    Args:
        batch: List of (image, target) tuples
        
    Returns:
        images: List of images
        targets: List of target dictionaries
    """
    images = []
    targets = []
    
    for img, target in batch:
        images.append(img)
        targets.append(target)
    
    return images, targets


def get_voc_class_name(class_idx):
    """
    Get VOC class name from class index
    
    Args:
        class_idx: Class index (0-20)
        
    Returns:
        Class name string
    """
    if 0 <= class_idx < len(VOC_CLASSES):
        return VOC_CLASSES[class_idx]
    return 'unknown'
