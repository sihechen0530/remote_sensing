"""
Training script for DINOv3 linear classification on BigEarthNet v2.0.

Uses metadata split column for train/validation separation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import argparse
import os

from dataloader import create_dataloaders
from model import load_dinov3_model, create_classifier
from utils import evaluate_classifier, compute_multilabel_metrics, print_metrics
from PIL import Image
import numpy as np


def train_classifier(classifier, train_loader, val_loader, num_epochs=10, 
                     device='cuda', lr=0.001, save_dir='./checkpoints', 
                     resume_from=None, feature_extractor=None, processor=None):
    """
    Train the linear classifier on DINOv3 features.
    
    Args:
        classifier: Linear classifier model
        train_loader: Training dataloader
        val_loader: Validation dataloader
        num_epochs: Number of training epochs
        device: Device to train on
        lr: Learning rate
        save_dir: Directory to save checkpoints
        resume_from: Path to checkpoint to resume from (None to start fresh)
    
    Returns:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        best_val_loss: Best validation loss achieved
    """
    classifier = classifier.to(device)
    criterion = nn.BCEWithLogitsLoss()  # Multi-label classification
    optimizer = optim.Adam(classifier.parameters(), lr=lr)
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Initialize training state
    start_epoch = 0
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    # Resume from checkpoint if provided
    if resume_from is not None and os.path.exists(resume_from):
        print(f"\n{'='*60}")
        print(f"Resuming training from checkpoint: {resume_from}")
        print(f"{'='*60}")
        checkpoint = torch.load(resume_from, map_location=device)
        
        # Load model state
        classifier.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model state from epoch {checkpoint['epoch']}")
        
        # Load optimizer state
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Loaded optimizer state")
        
        # Restore training state
        # Checkpoint epoch is the last completed epoch, so resume from next epoch
        checkpoint_epoch = checkpoint['epoch']
        start_epoch = checkpoint_epoch  # Will continue from this epoch (next iteration)
        train_losses = checkpoint.get('train_losses', [])
        val_losses = checkpoint.get('val_losses', [])
        best_val_loss = checkpoint.get('best_val_loss', checkpoint.get('val_loss', float('inf')))
        
        print(f"Checkpoint from epoch {checkpoint_epoch}")
        print(f"Resuming training from epoch {start_epoch + 1}/{num_epochs}")
        print(f"Previous best validation loss: {best_val_loss:.4f}")
        print(f"Training history: {len(train_losses)} epochs completed")
        
        # Verify we're not already past num_epochs
        if start_epoch >= num_epochs:
            print(f"Warning: Checkpoint epoch ({checkpoint_epoch}) >= num_epochs ({num_epochs})")
            print("Training is already complete. Exiting.")
            return train_losses, val_losses, best_val_loss
    else:
        if resume_from is not None:
            print(f"Warning: Checkpoint not found at {resume_from}. Starting from scratch.")
    
    # Check if we need to extract features (raw images vs pre-extracted features)
    # Sample a batch to detect format
    sample_batch = next(iter(train_loader))
    batch_data = sample_batch[0]
    
    # Detect format:
    # - If batch_data is a list, it contains raw images (DataLoader collates numpy arrays into lists)
    # - If batch_data is a tensor with shape (B, feature_dim), it's pre-extracted features
    # - If batch_data is a tensor with shape (B, C, H, W), it's raw images
    if isinstance(batch_data, list):
        extract_features = True  # Raw images (list of numpy arrays)
        # Debug: check first image shape
        if len(batch_data) > 0:
            first_img = batch_data[0]
            print(f"Detected raw images. First image shape: {first_img.shape if hasattr(first_img, 'shape') else 'no shape'}, type: {type(first_img)}")
    elif isinstance(batch_data, torch.Tensor):
        if len(batch_data.shape) == 2:
            extract_features = False  # Pre-extracted features (B, feature_dim)
        else:
            extract_features = True  # Raw images (B, C, H, W) or similar
            print(f"Detected raw images (tensor). Batch shape: {batch_data.shape}")
    else:
        extract_features = False  # Assume pre-extracted features
    
    if extract_features and (feature_extractor is None or processor is None):
        raise ValueError("Raw images detected but feature_extractor and processor not provided")
    
    for epoch in range(start_epoch, num_epochs):
        # Training
        classifier.train()
        train_loss = 0.0
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]', unit='batch')
        
        if extract_features:
            feature_extractor.eval()  # Set to eval mode for feature extraction
        
        for batch_data, labels in train_pbar:
            labels = labels.to(device)
            
            # Extract features in batches on GPU if needed
            if extract_features:
                # batch_data is raw images: list of numpy arrays (H, W, 3)
                # Convert to PIL images for DINOv3 processor
                pil_images = []
                for idx, img in enumerate(batch_data):
                    try:
                        # Handle numpy array format (H, W, 3)
                        if isinstance(img, np.ndarray):
                            # Ensure it's in the right format: (H, W, 3) with values in [0, 1]
                            if len(img.shape) == 3 and img.shape[2] == 3:
                                # Already (H, W, 3) format
                                img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                            elif len(img.shape) == 2:
                                # Single channel, convert to RGB
                                img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                                img_uint8 = np.stack([img_uint8, img_uint8, img_uint8], axis=-1)
                            else:
                                raise ValueError(f"Unexpected numpy image shape: {img.shape}, expected (H, W, 3) or (H, W)")
                        elif isinstance(img, torch.Tensor):
                            # Handle tensor format
                            img_np = img.cpu().numpy()
                            if len(img_np.shape) == 3:
                                if img_np.shape[0] == 3:  # (C, H, W)
                                    img_np = img_np.transpose(1, 2, 0)  # (H, W, C)
                                elif img_np.shape[2] == 3:  # (H, W, C)
                                    pass  # Already correct
                                else:
                                    raise ValueError(f"Unexpected tensor image shape: {img_np.shape}, expected (C, H, W) or (H, W, C)")
                            elif len(img_np.shape) == 2:
                                # Single channel, convert to RGB
                                img_uint8 = (np.clip(img_np, 0, 1) * 255).astype(np.uint8)
                                img_uint8 = np.stack([img_uint8, img_uint8, img_uint8], axis=-1)
                            else:
                                raise ValueError(f"Unexpected tensor image shape: {img_np.shape}, expected 2D or 3D")
                            
                            img_uint8 = (np.clip(img_np, 0, 1) * 255).astype(np.uint8)
                        else:
                            raise ValueError(f"Unexpected image type: {type(img)}, shape: {getattr(img, 'shape', 'no shape')}")
                        
                        # Ensure final shape is (H, W, 3)
                        if len(img_uint8.shape) != 3 or img_uint8.shape[2] != 3:
                            raise ValueError(f"Final image shape is invalid: {img_uint8.shape}, expected (H, W, 3)")
                        
                        pil_images.append(Image.fromarray(img_uint8))
                    except Exception as e:
                        raise RuntimeError(f"Error processing image {idx} in batch: {e}, image shape: {getattr(img, 'shape', 'unknown')}, type: {type(img)}") from e
                
                # Process images with DINOv3 processor and extract features
                with torch.no_grad():
                    inputs = processor(images=pil_images, return_tensors="pt")
                    # Move pixel_values to device
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    outputs = feature_extractor(**inputs)
                    features = outputs.last_hidden_state[:, 0, :]  # CLS token
            else:
                # batch_data is pre-extracted features
                features = batch_data.to(device)
            
            optimizer.zero_grad()
            outputs = classifier(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Validation
        classifier.eval()
        val_loss = 0.0
        val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]', unit='batch')
        with torch.no_grad():
            for batch_data, labels in val_pbar:
                labels = labels.to(device)
                
                # Extract features in batches on GPU if needed
                if extract_features:
                    # Convert to PIL images for DINOv3 processor
                    pil_images = []
                    for idx, img in enumerate(batch_data):
                        try:
                            if isinstance(img, np.ndarray):
                                if len(img.shape) == 3 and img.shape[2] == 3:
                                    img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                                elif len(img.shape) == 2:
                                    img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                                    img_uint8 = np.stack([img_uint8, img_uint8, img_uint8], axis=-1)
                                else:
                                    raise ValueError(f"Unexpected numpy image shape: {img.shape}")
                            elif isinstance(img, torch.Tensor):
                                img_np = img.cpu().numpy()
                                if len(img_np.shape) == 3:
                                    if img_np.shape[0] == 3:  # (C, H, W)
                                        img_np = img_np.transpose(1, 2, 0)  # (H, W, C)
                                    elif img_np.shape[2] == 3:  # (H, W, C)
                                        pass
                                    else:
                                        raise ValueError(f"Unexpected tensor image shape: {img_np.shape}")
                                elif len(img_np.shape) == 2:
                                    img_uint8 = (np.clip(img_np, 0, 1) * 255).astype(np.uint8)
                                    img_uint8 = np.stack([img_uint8, img_uint8, img_uint8], axis=-1)
                                else:
                                    raise ValueError(f"Unexpected tensor image shape: {img_np.shape}")
                                
                                if len(img_np.shape) == 3:
                                    img_uint8 = (np.clip(img_np, 0, 1) * 255).astype(np.uint8)
                            else:
                                raise ValueError(f"Unexpected image type: {type(img)}")
                            
                            if len(img_uint8.shape) != 3 or img_uint8.shape[2] != 3:
                                raise ValueError(f"Final image shape invalid: {img_uint8.shape}")
                            
                            pil_images.append(Image.fromarray(img_uint8))
                        except Exception as e:
                            raise RuntimeError(f"Error processing image {idx} in validation batch: {e}, image shape: {getattr(img, 'shape', 'unknown')}") from e
                    
                    inputs = processor(images=pil_images, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    outputs = feature_extractor(**inputs)
                    features = outputs.last_hidden_state[:, 0, :]
                else:
                    features = batch_data.to(device)
                
                outputs = classifier(features)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                val_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        # Update best validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
        
        # Save checkpoint after each epoch (for resumability)
        checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pt')
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': classifier.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'train_loss': train_loss,
            'best_val_loss': best_val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'learning_rate': lr,
        }, checkpoint_path)
        
        # Also save as best model if this is the best so far
        if val_loss == best_val_loss:
            best_checkpoint_path = os.path.join(save_dir, f'best_model_epoch_{epoch+1}.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': classifier.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'train_loss': train_loss,
                'best_val_loss': best_val_loss,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'learning_rate': lr,
            }, best_checkpoint_path)
            print(f"  Saved best model (val_loss={val_loss:.4f}) to {best_checkpoint_path}")
    
    return train_losses, val_losses, best_val_loss


def main():
    parser = argparse.ArgumentParser(description='Train DINOv3 linear classifier on BigEarthNet v2.0')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Base directory containing BigEarthNet metadata and images')
    parser.add_argument('--model_name', type=str, default='facebook/dinov3-vits16-pretrain-lvd1689m',
                        help='DINOv3 model name from Hugging Face')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume training from')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--lmdb_path', type=str, default=None,
                        help='Path to LMDB database with pre-extracted features (if provided, uses LMDB mode)')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load DINOv3 model (needed for standard mode and raw image LMDB mode)
    processor = None
    model = None
    if args.lmdb_path is None:
        print("\n" + "="*60)
        print("Loading DINOv3 Model")
        print("="*60)
        processor, model = load_dinov3_model(args.model_name, device)
    else:
        print("\n" + "="*60)
        print("Loading DINOv3 Model (for raw image LMDB or feature verification)")
        print("="*60)
        # Still load model - it will be used if LMDB contains raw images
        # If LMDB contains pre-extracted features, model won't be used
        processor, model = load_dinov3_model(args.model_name, device)
    
    # Create dataloaders
    print("\n" + "="*60)
    print("Creating DataLoaders")
    print("="*60)
    train_loader, val_loader, test_loader = create_dataloaders(
        args.data_dir, processor, model,
        train_subset_size=None,  # Use all training samples
        val_subset_size=None,  # Use all validation samples
        test_subset_size=None,  # Don't use test set during training
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        random_seed=args.random_seed,
        lmdb_path=args.lmdb_path
    )
    
    # Create classifier
    print("\n" + "="*60)
    print("Creating Classifier")
    print("="*60)
    feature_dim = 384  # DINOv3-S feature dimension
    classifier = create_classifier(feature_dim=feature_dim, device=device)
    
    # Train classifier
    print("\n" + "="*60)
    print("Training Classifier")
    print("="*60)
    train_losses, val_losses, best_val_loss = train_classifier(
        classifier, train_loader, val_loader,
        num_epochs=args.num_epochs,
        device=device,
        lr=args.lr,
        save_dir=args.save_dir,
        resume_from=args.resume,
        feature_extractor=model,  # DINOv3 model for feature extraction
        processor=processor  # DINOv3 processor
    )
    
    print("\n" + "="*60)
    print("Training Complete")
    print("="*60)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {args.save_dir}")
    
    # Evaluate on validation set with default threshold
    print("\n" + "="*60)
    print("Evaluating on Validation Set")
    print("="*60)
    predictions, probabilities, labels = evaluate_classifier(
        classifier, val_loader, device, threshold=0.5, feature_extractor=model, processor=processor
    )
    metrics = compute_multilabel_metrics(labels, predictions, probabilities)
    print_metrics(metrics, prefix="Validation ")


if __name__ == "__main__":
    main()

