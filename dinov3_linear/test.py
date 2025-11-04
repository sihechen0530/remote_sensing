"""
Testing/evaluation script for DINOv3 linear classification on BigEarthNet v2.0.

Uses metadata split column for test set separation.
"""

import torch
import argparse
import os

from dataloader import create_dataloaders, BigEarthNetDataset
from model import load_dinov3_model, create_classifier, DINOv3LinearClassifier
from utils import (evaluate_classifier, evaluate_classifier_with_images, 
                  compute_multilabel_metrics, print_metrics, find_best_threshold,
                  save_predictions_to_csv, visualize_samples)


def load_trained_classifier(checkpoint_path, feature_dim=384, device='cuda'):
    """
    Load trained classifier from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        feature_dim: Feature dimension
        device: Device to load on
    
    Returns:
        classifier: Loaded classifier
        epoch: Epoch number from checkpoint
    """
    num_classes = 19  # BigEarthNet v2.0 has 19 classes
    classifier = create_classifier(feature_dim=feature_dim, num_classes=num_classes, device=device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    classifier.load_state_dict(checkpoint['model_state_dict'])
    epoch = checkpoint.get('epoch', 'unknown')
    
    print(f"Loaded checkpoint from epoch {epoch}")
    print(f"Validation loss: {checkpoint.get('val_loss', 'N/A'):.4f}")
    
    return classifier, epoch


def main():
    parser = argparse.ArgumentParser(description='Test DINOv3 linear classifier on BigEarthNet v2.0')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Base directory containing BigEarthNet metadata and images')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--model_name', type=str, default='facebook/dinov3-vits16-pretrain-lvd1689m',
                        help='DINOv3 model name from Hugging Face')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--tune_threshold', action='store_true',
                        help='Tune threshold on validation set before testing')
    parser.add_argument('--output_dir', type=str, default='./test_results',
                        help='Directory to save CSV and visualizations')
    parser.add_argument('--save_csv', action='store_true',
                        help='Save predictions to CSV file')
    parser.add_argument('--save_viz', action='store_true',
                        help='Save sample visualizations')
    parser.add_argument('--num_viz_samples', type=int, default=20,
                        help='Number of samples to visualize')
    parser.add_argument('--lmdb_path', type=str, default=None,
                        help='Path to LMDB database with pre-extracted features (if provided, uses LMDB mode)')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load DINOv3 model (only needed for standard mode or visualization)
    processor = None
    model = None
    # Load DINOv3 model if LMDB raw images are used or visualization is requested
    if args.lmdb_path is not None or args.save_viz:
        print("\n" + "="*60)
        print("Loading DINOv3 Model")
        print("="*60)
        processor, model = load_dinov3_model(args.model_name, device)
    else:
        print("\n" + "="*60)
        print("Using standard mode without LMDB")
        print("="*60)
    
    # Create dataloaders (only need test, but create all for threshold tuning)
    print("\n" + "="*60)
    print("Creating DataLoaders")
    print("="*60)
    train_loader, val_loader, test_loader = create_dataloaders(
        args.data_dir, processor, model,
        train_subset_size=None,  # Not needed for testing
        val_subset_size=None,  # May be needed for threshold tuning
        test_subset_size=None,  # Use all test samples
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        random_seed=args.random_seed,
        lmdb_path=args.lmdb_path,
        splits=("validation", "test") if args.tune_threshold else ("test",)
    )
    
    # Load trained classifier
    print("\n" + "="*60)
    print("Loading Trained Classifier")
    print("="*60)
    classifier, epoch = load_trained_classifier(args.checkpoint, device=device)
    
    # Optionally tune threshold on validation set
    threshold = 0.5  # Default threshold
    if args.tune_threshold:
        print("\n" + "="*60)
        print("Tuning Threshold on Validation Set")
        print("="*60)
        val_predictions, val_probabilities, val_labels = evaluate_classifier(
            classifier, val_loader, device, threshold=0.5, feature_extractor=model, processor=processor
        )
        
        best_threshold, best_score, threshold_results = find_best_threshold(
            val_labels, val_probabilities, metric='f1_micro'
        )
        threshold = best_threshold
        print(f"\nBest threshold: {threshold:.3f} (F1 Micro: {best_score:.4f})")
    
    # Evaluate on test set
    print("\n" + "="*60)
    print(f"Evaluating on Test Set (threshold={threshold:.3f})")
    print("="*60)
    
    # Create test dataset for image access if needed for visualization/CSV
    # Note: Visualization requires standard dataset (not LMDB), so we need to load images
    if args.save_csv or args.save_viz:
        if args.lmdb_path is not None and args.save_viz:
            print("Warning: Visualization requires images. Switching to standard mode for image access...")
            # Need to load model for visualization
            if processor is None or model is None:
                processor, model = load_dinov3_model(args.model_name, device)
        
        print("Creating test dataset for detailed evaluation...")
        test_dataset = BigEarthNetDataset(
            args.data_dir, processor, model,
            split='test',
            subset_size=args.test_subset_size,
            random_seed=args.random_seed
        )
        
        # Evaluate with images and patch IDs
        test_predictions, test_probabilities, test_labels, test_images, test_patch_ids = \
            evaluate_classifier_with_images(classifier, test_dataset, device, threshold=threshold)
    else:
        # Regular evaluation (faster, no images)
        test_predictions, test_probabilities, test_labels = evaluate_classifier(
            classifier, test_loader, device, threshold=threshold, feature_extractor=model, processor=processor
        )
        test_images = None
        test_patch_ids = None
    
    # Calculate metrics
    test_metrics = compute_multilabel_metrics(test_labels, test_predictions, test_probabilities)
    print_metrics(test_metrics, prefix="Test ")
    
    # Save CSV if requested
    if args.save_csv:
        os.makedirs(args.output_dir, exist_ok=True)
        csv_path = os.path.join(args.output_dir, 'predictions.csv')
        save_predictions_to_csv(
            test_labels, test_predictions, test_probabilities, test_patch_ids, csv_path
        )
    
    # Save visualizations if requested
    if args.save_viz:
        viz_dir = os.path.join(args.output_dir, 'visualizations')
        visualize_samples(
            test_images, test_labels, test_predictions, test_probabilities,
            test_patch_ids, viz_dir, num_samples=args.num_viz_samples, threshold=threshold
        )
    
    # Save results summary
    print("\n" + "="*60)
    print("Evaluation Complete")
    print("="*60)
    if args.save_csv or args.save_viz:
        print(f"Results saved to: {args.output_dir}")
        if args.save_csv:
            print(f"  CSV: {os.path.join(args.output_dir, 'predictions.csv')}")
        if args.save_viz:
            print(f"  Visualizations: {os.path.join(args.output_dir, 'visualizations')}")
    
    return test_metrics


if __name__ == "__main__":
    main()

