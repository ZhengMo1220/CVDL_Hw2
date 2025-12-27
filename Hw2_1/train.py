"""
Training script for Faster R-CNN on Pascal VOC 2007
Optimized for NVIDIA RTX 5080 with CUDA acceleration
"""

import os
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
import time

from torch.cuda.amp import autocast, GradScaler
from dataset import VOCDatasetWrapper, collate_fn


def get_model(num_classes):
    """
    Load Faster R-CNN model with ResNet50-FPN backbone
    Modify the box predictor to handle num_classes
    
    Args:
        num_classes: Number of classes (21 for VOC: 20 classes + background)
    
    Returns:
        model: Modified Faster R-CNN model
    """
    # Load pre-trained model
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    
    # Get the number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    
    # Replace the box predictor with a new one for our number of classes
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    return model


def train_one_epoch(model, optimizer, data_loader, device, epoch, scaler=None):
    """
    Train for one epoch
    
    Args:
        model: Faster R-CNN model
        optimizer: Optimizer
        data_loader: Training data loader
        device: CUDA device
        epoch: Current epoch number
        scaler: Mixed precision GradScaler (optional)
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    epoch_loss = 0.0
    batch_times = []
    
    # Progress bar
    pbar = tqdm(data_loader, desc=f'Epoch {epoch}')
    
    for batch_idx, (images, targets) in enumerate(pbar):
        t_batch_start = time.time()
        
        # Move to device
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Forward pass with optional mixed precision
        if scaler is not None:
            with torch.amp.autocast('cuda'):
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
        
        # Update statistics
        epoch_loss += losses.item()
        batch_time = time.time() - t_batch_start
        batch_times.append(batch_time)
        
        # Update progress bar with timing info
        avg_batch_time = np.mean(batch_times[-10:]) if len(batch_times) > 0 else 0
        pbar.set_postfix({
            'loss': f'{losses.item():.4f}',
            'batch_s': f'{batch_time:.3f}s',
            'avg10_s': f'{avg_batch_time:.3f}s'
        })
    
    if batch_times:
        print(f"  Epoch {epoch} - Avg batch time: {np.mean(batch_times):.3f}s")
    
    return epoch_loss / len(data_loader)


@torch.no_grad()
def evaluate(model, data_loader, device):
    """
    Evaluate model on validation set
    
    Args:
        model: Faster R-CNN model
        data_loader: Validation data loader
        device: CUDA device
        
    Returns:
        Average loss for validation set
    """
    model.train()  # Keep in train mode to get loss
    val_loss = 0.0
    
    for images, targets in tqdm(data_loader, desc='Validation'):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Forward pass with mixed precision
        with torch.amp.autocast('cuda'):
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
        
        val_loss += losses.item()
    
    return val_loss / len(data_loader)


def plot_losses(train_losses, val_losses, save_path):
    """
    Plot training and validation losses
    
    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        save_path: Path to save the plot
    """
    plt.figure(figsize=(10, 6))
    
    # If we have validation losses, compute the epochs when validation occurred
    if len(val_losses) > 0:
        # Validation occurred approximately every N epochs (where N = 3 by default)
        # The last epoch is always validated
        epochs_train = range(1, len(train_losses) + 1)
        
        # Create epochs for validation: assume every val_every_n_epochs EXCEPT last one always validates
        val_epochs = []
        for i in range(len(val_losses) - 1):
            val_epochs.append((i + 1) * 3)  # 3, 6, 9, ...
        val_epochs.append(len(train_losses))  # Last epoch
        
        plt.plot(epochs_train, train_losses, 'b-', label='Training Loss', linewidth=2)
        plt.plot(val_epochs, val_losses, 'r-', label='Validation Loss', linewidth=2, marker='o')
    else:
        # Only plot training losses if no validation
        epochs_train = range(1, len(train_losses) + 1)
        plt.plot(epochs_train, train_losses, 'b-', label='Training Loss', linewidth=2)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Faster R-CNN Training and Validation Loss', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Loss plot saved to {save_path}")
    plt.close()


def main():
    """
    Main training function
    """
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Device configuration - Use CUDA on RTX 5080
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # Hyperparameters - MAXIMUM SPEED OPTIMIZATION FOR RTX 5080 16GB
    num_classes = 21  # 20 VOC classes + background
    batch_size = 8  # Tested to be stable on RTX 5080
    num_epochs = 20  # Full training for better accuracy
    learning_rate = 0.005
    momentum = 0.9
    weight_decay = 0.0005
    num_workers = 2  # Windows optimal: 2-4 workers (8 causes deadlock)
    val_every_n_epochs = 3  # Validate every 3 epochs to save time
    
    print(f"\n=== Training Configuration (SPEED OPTIMIZED) ===")
    print(f"Batch Size: {batch_size}")
    print(f"Num Workers: {num_workers} (Windows optimized)")
    print(f"Epochs: {num_epochs}")
    print(f"Validation Frequency: Every {val_every_n_epochs} epochs")
    
    # === PERFORMANCE OPTIMIZATIONS ===
    # Enable cuDNN auto-tuner for speed
    torch.backends.cudnn.benchmark = True
    
    # Mixed precision training
    scaler = GradScaler(enabled=True)
    print("\n✓ Mixed precision (AMP) enabled for faster training")
    print("✓ cuDNN benchmark enabled")
    print(f"✓ Estimated time: ~2-3 hours for {num_epochs} epochs (batch_size={batch_size})")
    
    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # VOC dataset is in project root data directory
    data_dir = os.path.join(os.path.dirname(script_dir), 'data', 'VOCtrainval_06-Nov-2007')
    model_dir = os.path.join(script_dir, 'model')
    model_path = os.path.join(model_dir, 'fasterrcnn_voc.pth')
    loss_plot_path = os.path.join(script_dir, 'loss.jpg')
    
    # Create directories
    os.makedirs(model_dir, exist_ok=True)
    
    # Data transforms
    data_transforms = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    # Load datasets
    print("\n=== Loading VOC 2007 Dataset ===")
    print(f"Dataset path: {data_dir}")
    
    # Dataset already exists, set download=False
    train_dataset = VOCDatasetWrapper(
        root=data_dir,
        year='2007',
        image_set='train',
        download=False,
        transforms=data_transforms
    )
    
    val_dataset = VOCDatasetWrapper(
        root=data_dir,
        year='2007',
        image_set='val',
        download=False,
        transforms=data_transforms
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Data loaders - Windows optimized (no persistent_workers)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True  # Faster data transfer to GPU
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # Load model
    print("\n=== Initializing Faster R-CNN Model ===")
    model = get_model(num_classes)
    model.to(device)
    
    print(f"Model moved to {device}")
    
    # Optimizer and scheduler
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(
        params,
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay
    )
    
    lr_scheduler = StepLR(optimizer, step_size=8, gamma=0.1)
    
    # Training loop
    print("\n=== Starting Training ===")
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(1, num_epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{num_epochs}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"{'='*60}")
        
        # Train
        train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch, scaler=scaler)
        train_losses.append(train_loss)
        
        # Validate only every N epochs (or last epoch)
        if epoch % val_every_n_epochs == 0 or epoch == num_epochs:
            print("\n--- Running Validation ---")
            val_loss = evaluate(model, val_loader, device)
            val_losses.append(val_loss)
            
            print(f"\n📊 Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), model_path)
                print(f"✓ Best model saved with Val Loss: {val_loss:.4f}")
        else:
            print(f"\n📊 Train Loss: {train_loss:.4f}")
            print("(Skipping validation this epoch)")
        
        # Step scheduler
        lr_scheduler.step()
    
    print("\n" + "="*60)
    print("=== Training Complete ===")
    print("="*60)
    print(f"✓ Best Validation Loss: {best_val_loss:.4f}")
    print(f"✓ Model saved to: {model_path}")
    
    # Plot and save losses
    plot_losses(train_losses, val_losses, loss_plot_path)
    
    print("\nTraining finished successfully!")


if __name__ == '__main__':
    main()
