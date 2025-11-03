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


def train_classifier(classifier, train_loader, val_loader, num_epochs=10, 
                     device='cuda', lr=0.001, save_dir='./checkpoints', 
                     resume_from=None):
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
    
    for epoch in range(start_epoch, num_epochs):
        # Training
        classifier.train()
        train_loss = 0.0
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]', unit='batch')
        for features, labels in train_pbar:
            # Features are extracted on CPU in DataLoader, move to device here
            features, labels = features.to(device), labels.to(device)
            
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
            for features, labels in val_pbar:
                # Features are extracted on CPU in DataLoader, move to device here
                features, labels = features.to(device), labels.to(device)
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
    parser.add_argument('--train_subset_size', type=int, default=6000,
                        help='Number of training samples (None for all)')
    parser.add_argument('--val_subset_size', type=int, default=1000,
                        help='Number of validation samples (None for all)')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume training from')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load DINOv3 model
    print("\n" + "="*60)
    print("Loading DINOv3 Model")
    print("="*60)
    processor, model = load_dinov3_model(args.model_name, device)
    
    # Create dataloaders using metadata split column
    print("\n" + "="*60)
    print("Creating DataLoaders")
    print("="*60)
    train_loader, val_loader, test_loader = create_dataloaders(
        args.data_dir, processor, model,
        train_subset_size=args.train_subset_size,
        val_subset_size=args.val_subset_size,
        test_subset_size=None,  # Don't use test set during training
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        random_seed=args.random_seed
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
        resume_from=args.resume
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
        classifier, val_loader, device, threshold=0.5
    )
    metrics = compute_multilabel_metrics(labels, predictions, probabilities)
    print_metrics(metrics, prefix="Validation ")


if __name__ == "__main__":
    main()

