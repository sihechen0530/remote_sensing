"""
Utility functions for metrics, evaluation, and other helpers.
"""

import numpy as np
import torch
from sklearn.metrics import hamming_loss, f1_score, jaccard_score, precision_score, recall_score
from tqdm import tqdm

from dataloader import LABEL_TO_NAME, BIGEARTHNET_LABELS
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import os


def compute_multilabel_metrics(y_true, y_pred, y_prob=None):
    """
    Compute comprehensive metrics for multi-label classification.
    
    Args:
        y_true: True binary labels (n_samples, n_classes)
        y_pred: Predicted binary labels (n_samples, n_classes)
        y_prob: Predicted probabilities (optional, for threshold tuning)
    
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Hamming loss (fraction of labels that are incorrectly predicted)
    metrics['hamming_loss'] = hamming_loss(y_true, y_pred)
    
    # Exact match ratio (subset accuracy) - all labels must match exactly
    metrics['exact_match_ratio'] = (y_true == y_pred).all(axis=1).mean()
    
    # F1 scores
    metrics['f1_micro'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['f1_samples'] = f1_score(y_true, y_pred, average='samples', zero_division=0)
    
    # Jaccard scores
    metrics['jaccard_micro'] = jaccard_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['jaccard_macro'] = jaccard_score(y_true, y_pred, average='macro', zero_division=0)
    
    # Precision scores
    metrics['precision_micro'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['precision_samples'] = precision_score(y_true, y_pred, average='samples', zero_division=0)
    
    # Recall scores
    metrics['recall_micro'] = recall_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['recall_samples'] = recall_score(y_true, y_pred, average='samples', zero_division=0)
    
    # Average number of labels per sample
    metrics['avg_labels_per_sample_true'] = y_true.sum(axis=1).mean()
    metrics['avg_labels_per_sample_pred'] = y_pred.sum(axis=1).mean()
    
    return metrics


def find_best_threshold(y_true, y_prob, metric='f1_micro', thresholds=None):
    """
    Find the best threshold for multi-label classification based on a metric.
    
    Args:
        y_true: True binary labels
        y_prob: Predicted probabilities
        metric: Metric to optimize ('f1_micro', 'f1_macro', 'jaccard_micro', 'hamming_loss')
        thresholds: List of thresholds to try (default: [0.1, 0.2, ..., 0.9])
    
    Returns:
        best_threshold: Threshold with best metric value
        best_score: Best metric score
        all_results: Dictionary of threshold -> metrics
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 1.0, 0.05)
    
    all_results = {}
    best_threshold = 0.5
    best_score = -np.inf if metric != 'hamming_loss' else np.inf
    
    print(f"Tuning threshold for metric: {metric}")
    threshold_pbar = tqdm(thresholds, desc="Threshold tuning")
    for threshold in threshold_pbar:
        y_pred = (y_prob > threshold).astype(int)
        metrics = compute_multilabel_metrics(y_true, y_pred)
        all_results[threshold] = metrics
        
        score = metrics[metric]
        if metric == 'hamming_loss':
            if score < best_score:
                best_score = score
                best_threshold = threshold
        else:
            if score > best_score:
                best_score = score
                best_threshold = threshold
        
        threshold_pbar.set_postfix({'best': f'{best_threshold:.2f}', metric: f'{score:.4f}'})
    
    return best_threshold, best_score, all_results


def print_metrics(metrics, prefix=""):
    """
    Print metrics in a formatted way.
    
    Args:
        metrics: Dictionary of metrics
        prefix: Prefix to add to each metric name
    """
    print(f"\n{prefix}Multi-label Classification Metrics:")
    print(f"  Hamming Loss: {metrics['hamming_loss']:.4f} (lower is better)")
    print(f"  Exact Match Ratio: {metrics['exact_match_ratio']:.4f} (higher is better)")
    print(f"  F1 Micro: {metrics['f1_micro']:.4f}")
    print(f"  F1 Macro: {metrics['f1_macro']:.4f}")
    print(f"  F1 Samples: {metrics['f1_samples']:.4f}")
    print(f"  Precision Micro: {metrics['precision_micro']:.4f}")
    print(f"  Precision Macro: {metrics['precision_macro']:.4f}")
    print(f"  Precision Samples: {metrics['precision_samples']:.4f}")
    print(f"  Recall Micro: {metrics['recall_micro']:.4f}")
    print(f"  Recall Macro: {metrics['recall_macro']:.4f}")
    print(f"  Recall Samples: {metrics['recall_samples']:.4f}")
    print(f"  Jaccard Micro: {metrics['jaccard_micro']:.4f}")
    print(f"  Jaccard Macro: {metrics['jaccard_macro']:.4f}")
    print(f"  Avg labels per sample (true): {metrics['avg_labels_per_sample_true']:.2f}")
    print(f"  Avg labels per sample (pred): {metrics['avg_labels_per_sample_pred']:.2f}")


def evaluate_classifier(classifier, test_loader, device='cuda', threshold=0.5, feature_extractor=None, processor=None):
    """
    Evaluate the classifier and return predictions, probabilities, and labels.
    
    Args:
        classifier: The trained classifier
        test_loader: DataLoader for test set
        device: Device to run on
        threshold: Probability threshold for multi-label classification
    
    Returns:
        predictions: Binary predictions (numpy array)
        probabilities: Raw probabilities (numpy array)
        labels: True labels (numpy array)
    """
    classifier.eval()
    all_predictions = []
    all_probabilities = []
    all_labels = []
    
    with torch.no_grad():
        eval_pbar = tqdm(test_loader, desc='Evaluating', unit='batch')
        for batch_data, labels in eval_pbar:
            labels = labels.to(device)

            # Handle raw images vs pre-extracted features
            if isinstance(batch_data, list):
                # Raw images as list of numpy arrays
                if feature_extractor is None or processor is None:
                    raise ValueError("evaluate_classifier: feature_extractor and processor are required for raw images")

                # Convert to PIL images
                pil_images = []
                for img in batch_data:
                    if isinstance(img, np.ndarray):
                        if len(img.shape) == 3 and img.shape[2] == 3:
                            img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                        elif len(img.shape) == 2:
                            img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                            img_uint8 = np.stack([img_uint8, img_uint8, img_uint8], axis=-1)
                        else:
                            raise ValueError(f"Unexpected image shape in eval: {img.shape}")
                    else:
                        # Tensor case
                        img_np = img.cpu().numpy()
                        if len(img_np.shape) == 3:
                            if img_np.shape[0] == 3:
                                img_np = img_np.transpose(1, 2, 0)
                            elif img_np.shape[2] == 3:
                                pass
                            else:
                                raise ValueError(f"Unexpected tensor image shape in eval: {img_np.shape}")
                        elif len(img_np.shape) == 2:
                            img_uint8 = (np.clip(img_np, 0, 1) * 255).astype(np.uint8)
                            img_uint8 = np.stack([img_uint8, img_uint8, img_uint8], axis=-1)
                        else:
                            raise ValueError(f"Unexpected tensor image shape in eval: {img_np.shape}")

                        img_uint8 = (np.clip(img_np, 0, 1) * 255).astype(np.uint8)

                    pil_images.append(Image.fromarray(img_uint8))

                inputs = processor(images=pil_images, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                outputs_feat = feature_extractor(**inputs)
                features = outputs_feat.last_hidden_state[:, 0, :]
            else:
                # Pre-extracted features tensor
                features = batch_data.to(device)

            outputs = classifier(features)
            probabilities = torch.sigmoid(outputs)
            predictions = probabilities > threshold

            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            eval_pbar.set_postfix({'batches': len(all_predictions)})
    
    return np.array(all_predictions), np.array(all_probabilities), np.array(all_labels)


def evaluate_classifier_with_images(classifier, test_dataset, device='cuda', threshold=0.5):
    """
    Evaluate the classifier and return predictions, probabilities, labels, images, and patch IDs.
    
    Args:
        classifier: The trained classifier
        test_dataset: Dataset for test set (not DataLoader - we iterate directly)
        device: Device to run on
        threshold: Probability threshold for multi-label classification
    
    Returns:
        predictions: Binary predictions (numpy array)
        probabilities: Raw probabilities (numpy array)
        labels: True labels (numpy array)
        images: List of RGB images
        patch_ids: List of patch IDs
    """
    from dataloader import load_bigearthnet_rgb
    
    classifier.eval()
    all_predictions = []
    all_probabilities = []
    all_labels = []
    all_images = []
    all_patch_ids = []
    
    with torch.no_grad():
        for idx in tqdm(range(len(test_dataset)), desc='Evaluating with images', unit='sample'):
            # Get patch info
            patch_id = test_dataset.patch_ids[idx]
            patch_dir = test_dataset.patch_dirs[idx]
            
            # Load image
            img = load_bigearthnet_rgb(patch_dir)
            all_images.append(img)
            all_patch_ids.append(patch_id)
            
            # Get features and labels
            features, labels = test_dataset[idx]
            features = features.unsqueeze(0).to(device)
            
            # Predict
            outputs = classifier(features)
            probabilities = torch.sigmoid(outputs)
            predictions = probabilities > threshold
            
            all_predictions.append(predictions.cpu().numpy()[0])
            all_probabilities.append(probabilities.cpu().numpy()[0])
            all_labels.append(labels.numpy())
    
    return (np.array(all_predictions), np.array(all_probabilities), np.array(all_labels),
            all_images, all_patch_ids)


def save_predictions_to_csv(y_true, y_pred, y_prob, patch_ids, output_path):
    """
    Save ground truth and predicted labels to CSV file.
    
    Args:
        y_true: True binary labels (n_samples, n_classes)
        y_pred: Predicted binary labels (n_samples, n_classes)
        y_prob: Predicted probabilities (n_samples, n_classes)
        patch_ids: List of patch IDs (n_samples,)
        output_path: Path to save CSV file
    """
    label_names = [LABEL_TO_NAME[i] for i in range(len(LABEL_TO_NAME))]
    
    # Create DataFrame with patch IDs
    df = pd.DataFrame({'patch_id': patch_ids})
    
    # Add ground truth columns
    for idx, label_name in enumerate(label_names):
        df[f'gt_{label_name}'] = y_true[:, idx].astype(int)
    
    # Add predicted columns
    for idx, label_name in enumerate(label_names):
        df[f'pred_{label_name}'] = y_pred[:, idx].astype(int)
    
    # Add probability columns
    for idx, label_name in enumerate(label_names):
        df[f'prob_{label_name}'] = y_prob[:, idx]
    
    # Add summary columns
    df['gt_num_labels'] = y_true.sum(axis=1).astype(int)
    df['pred_num_labels'] = y_pred.sum(axis=1).astype(int)
    df['gt_labels'] = df.apply(
        lambda row: ', '.join([label_names[i] for i in range(len(label_names)) if row[f'gt_{label_names[i]}'] == 1]),
        axis=1
    )
    df['pred_labels'] = df.apply(
        lambda row: ', '.join([label_names[i] for i in range(len(label_names)) if row[f'pred_{label_names[i]}'] == 1]),
        axis=1
    )
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")
    print(f"  Total samples: {len(df)}")
    print(f"  Columns: {len(df.columns)}")


def visualize_samples(images, y_true, y_pred, y_prob, patch_ids, output_dir, num_samples=20, threshold=0.5):
    """
    Create visualizations of sample predictions.
    
    Args:
        images: List of RGB images (numpy arrays, shape: H, W, 3)
        y_true: True binary labels (n_samples, n_classes)
        y_pred: Predicted binary labels (n_samples, n_classes)
        y_prob: Predicted probabilities (n_samples, n_classes)
        patch_ids: List of patch IDs
        output_dir: Directory to save visualizations
        num_samples: Number of samples to visualize
        threshold: Threshold used for predictions
    """
    os.makedirs(output_dir, exist_ok=True)
    label_names = [LABEL_TO_NAME[i] for i in range(len(LABEL_TO_NAME))]
    
    # Select diverse samples: mix of correct and incorrect predictions
    num_samples = min(num_samples, len(images))
    
    # Calculate match score for each sample
    matches = (y_true == y_pred).all(axis=1)
    correct_indices = np.where(matches)[0]
    incorrect_indices = np.where(~matches)[0]
    
    # Sample indices: mix of correct and incorrect
    if len(correct_indices) > 0 and len(incorrect_indices) > 0:
        n_correct = min(num_samples // 2, len(correct_indices))
        n_incorrect = min(num_samples - n_correct, len(incorrect_indices))
        selected_indices = list(correct_indices[:n_correct]) + list(incorrect_indices[:n_incorrect])
    elif len(correct_indices) > 0:
        selected_indices = correct_indices[:num_samples]
    else:
        selected_indices = incorrect_indices[:num_samples]
    
    print(f"\nCreating visualizations for {len(selected_indices)} samples...")
    
    for idx in selected_indices:
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        
        # Display image
        img = images[idx]
        img_normalized = np.clip(img, 0, 1)  # Ensure [0, 1] range
        ax.imshow(img_normalized)
        ax.axis('off')
        
        # Prepare label information
        true_labels = [label_names[i] for i in range(len(label_names)) if y_true[idx, i] == 1]
        pred_labels = [label_names[i] for i in range(len(label_names)) if y_pred[idx, i] == 1]
        pred_probs = [y_prob[idx, i] for i in range(len(label_names)) if y_pred[idx, i] == 1]
        
        # Create text annotation
        text_lines = [
            f"Patch ID: {patch_ids[idx]}",
            "",
            "Ground Truth:",
            ", ".join(true_labels) if true_labels else "None",
            "",
            f"Predicted (threshold={threshold:.2f}):",
            ", ".join([f"{l} ({p:.2f})" for l, p in zip(pred_labels, pred_probs)]) if pred_labels else "None",
            "",
            f"Match: {'✓' if matches[idx] else '✗'}"
        ]
        
        # Add text box
        textstr = "\n".join(text_lines)
        props = dict(boxstyle='round', facecolor='white', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props, family='monospace')
        
        # Save figure
        output_path = os.path.join(output_dir, f"sample_{idx:04d}_{patch_ids[idx]}.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"Saved {len(selected_indices)} visualizations to {output_dir}")

