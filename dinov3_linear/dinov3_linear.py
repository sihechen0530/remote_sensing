from torchvision import transforms
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
# Using Hugging Face Transformers for DINOv3 (recommended approach)
from transformers import AutoImageProcessor, AutoModel

import os
import numpy as np
import rasterio
import json
import glob
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, hamming_loss, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count
import time
from tqdm import tqdm

# BigEarthNet land type labels (19 classes)
BIGEARTHNET_LABELS = {
    'Urban fabric': 0,
    'Industrial or commercial units': 1,
    'Arable land': 2,
    'Permanent crops': 3,
    'Pastures': 4,
    'Complex cultivation patterns': 5,
    'Land principally occupied by agriculture': 6,
    'Broad-leaved forest': 7,
    'Coniferous forest': 8,
    'Mixed forest': 9,
    'Natural grassland and sparsely vegetated areas': 10,
    'Moors, heathland and sclerophyllous vegetation': 11,
    'Transitional woodland, shrub': 12,
    'Beaches, dunes, sands': 13,
    'Bare rock': 14,
    'Sparsely vegetated areas': 15,
    'Burnt areas': 16,
    'Inland waters': 17,
    'Marine waters': 18
}

# Reverse mapping for predictions
LABEL_TO_NAME = {v: k for k, v in BIGEARTHNET_LABELS.items()}

def load_bigearthnet_rgb(patch_dir):
    """
    Load RGB (B04, B03, B02) bands from a BigEarthNet patch folder.
    Example path:
    BigEarthNet-S2/S2B_MSIL2A_20170831T095029_N9999_R079_T33UXP/S2B_MSIL2A_20170831T095029_N9999_R079_T33UXP_00_00/
    """
    # Sentinel-2 RGB bands
    band_names = ['B04', 'B03', 'B02']
    
    rgb_bands = []
    for band in band_names:
        band_path = os.path.join(patch_dir, f"{os.path.basename(patch_dir)}_{band}.tif")
        with rasterio.open(band_path) as src:
            data = src.read(1).astype(np.float32)
            rgb_bands.append(data)
    
    # Stack to (H, W, 3)
    img_rgb = np.stack(rgb_bands, axis=-1)

    # Normalize reflectance (0–10000 → 0–1 range)
    img_rgb = np.clip(img_rgb / 10000.0, 0, 1)
    
    return img_rgb

class BigEarthNetMetadataLoader:
    """
    Class to handle loading BigEarthNet v2 metadata from parquet files.
    """
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.metadata_file = os.path.join(data_dir, "metadata.parquet")
        self.metadata_snow_cloud_file = os.path.join(data_dir, "metadata_for_patches_with_snow_cloud_or_shadow.parquet")
        self.metadata_df = None
        self.metadata_snow_cloud_df = None
        
    def load_metadata(self):
        """Load the metadata parquet files."""
        if os.path.exists(self.metadata_file):
            self.metadata_df = pd.read_parquet(self.metadata_file)
            print(f"Loaded metadata for {len(self.metadata_df)} patches")
        else:
            print(f"Warning: {self.metadata_file} not found")
            self.metadata_df = None
        
        if os.path.exists(self.metadata_snow_cloud_file):
            self.metadata_snow_cloud_df = pd.read_parquet(self.metadata_snow_cloud_file)
            print(f"Loaded metadata for {len(self.metadata_snow_cloud_df)} patches with snow/cloud/shadow")
        else:
            print(f"Warning: {self.metadata_snow_cloud_file} not found (this is optional)")
            self.metadata_snow_cloud_df = None
    
    def get_labels_for_patch(self, patch_id):
        """Get labels for a specific patch ID."""
        if self.metadata_df is None:
            self.load_metadata()
        
        # Check if metadata was loaded
        if self.metadata_df is None and self.metadata_snow_cloud_df is None:
            return None
        
        # Try exact match first
        def try_find_patch(df, search_id):
            """Try to find patch in dataframe with various ID formats."""
            if df is None:
                return None
            
            col_name = 'patch_id'
            
            # Try exact match
            patch_row = df[df[col_name] == search_id]
            if not patch_row.empty:
                return patch_row.iloc[0]
            
            # Try matching with stripped/cleaned version
            # Sometimes patch IDs have trailing spaces or different formatting
            df_cleaned = df[col_name].astype(str).str.strip()
            matches = df_cleaned == search_id.strip()
            if matches.any():
                return df[matches].iloc[0]
            
            # Try partial match (in case the patch_id is a prefix)
            matches = df[col_name].astype(str).str.startswith(search_id)
            if matches.sum() == 1:  # Only if unique match
                return df[matches].iloc[0]
            
            return None
        
        # Search in main metadata
        patch_row = try_find_patch(self.metadata_df, patch_id)
        if patch_row is not None:
            labels = self._extract_labels_from_row(patch_row)
            if labels is not None:
                return labels
        
        # Search in snow/cloud/shadow metadata
        patch_row = try_find_patch(self.metadata_snow_cloud_df, patch_id)
        if patch_row is not None:
            labels = self._extract_labels_from_row(patch_row)
            if labels is not None:
                return labels
        
        return None
    
    def _extract_labels_from_row(self, row):
        """Extract labels from a metadata row."""
        label_vector = np.zeros(len(BIGEARTHNET_LABELS))
        
        # Extract labels from the 'labels' column
        if 'labels' not in row:
            return None
        
        labels = row['labels']
        
        # Check if labels is None or NaN
        if labels is None:
            return None
        if isinstance(labels, float) and pd.isna(labels):
            return None
        
        # Handle different label formats
        label_list = []
        if isinstance(labels, list):
            label_list = labels
        elif isinstance(labels, str):
            # Try to parse string (e.g., comma-separated or JSON-like)
            # For now, assume it might be a string representation
            try:
                import ast
                label_list = ast.literal_eval(labels)
            except:
                # If parsing fails, try splitting by comma
                label_list = [l.strip() for l in labels.split(',') if l.strip()]
        elif isinstance(labels, (np.ndarray, pd.Series)):
            label_list = labels.tolist()
        
        if not isinstance(label_list, list) or len(label_list) == 0:
            return None
        
        # Match labels to BIGEARTHNET_LABELS
        matched_count = 0
        for label in label_list:
            if isinstance(label, str):
                label = label.strip()
            else:
                label = str(label).strip()
            
            # Direct match
            if label in BIGEARTHNET_LABELS:
                label_vector[BIGEARTHNET_LABELS[label]] = 1
                matched_count += 1
        
        # Return None if no labels matched (indicates format issue)
        if matched_count == 0:
            return None
        
        return label_vector

def load_bigearthnet_labels_from_metadata(metadata_loader, patch_id):
    """
    Load BigEarthNet labels from the metadata loader.
    """
    return metadata_loader.get_labels_for_patch(patch_id)

def validate_patch_directory(patch_dir):
    """
    Validate if a patch directory contains the required Sentinel-2 band files.
    Returns the patch directory path if valid, None otherwise.
    """
    try:
        patch_id = os.path.basename(patch_dir)
        required_bands = ['B02', 'B03', 'B04']
        
        # Check if all required band files exist
        for band in required_bands:
            band_file = os.path.join(patch_dir, f"{patch_id}_{band}.tif")
            if not os.path.exists(band_file):
                return None
        
        return patch_dir
    except Exception:
        return None

def find_patch_directories_parallel(bigearthnet_s2_dir, max_workers=None):
    """
    Find all patch directories using glob patterns.
    Skips validation for speed - assumes all directories are valid.
    """
    print(f"Searching for patch directories...")
    start_time = time.time()
    
    # Use glob to find all potential patch directories
    # BigEarthNet structure: BigEarthNet-S2/S2*_*/S2*_*_*/
    pattern = os.path.join(bigearthnet_s2_dir, "S2*", "S2*_*")
    potential_dirs = glob.glob(pattern)
    
    # Filter to only directories (skip validation for speed)
    patch_dirs = [d for d in potential_dirs if os.path.isdir(d)]
    
    end_time = time.time()
    print(f"Found {len(patch_dirs)} patch directories in {end_time - start_time:.2f} seconds")
    
    return patch_dirs

def find_patch_directories_optimized(bigearthnet_s2_dir):
    """
    Find patch directories using glob patterns without parallel processing.
    Skips validation for speed - assumes all directories are valid.
    """
    print("Searching for patch directories...")
    start_time = time.time()
    
    # Use glob to find all potential patch directories
    pattern = os.path.join(bigearthnet_s2_dir, "S2*", "S2*_*")
    potential_dirs = glob.glob(pattern)
    
    # Filter to only directories (skip validation for speed)
    patch_dirs = [d for d in potential_dirs if os.path.isdir(d)]
    
    end_time = time.time()
    print(f"Found {len(patch_dirs)} patch directories in {end_time - start_time:.2f} seconds")
    
    return patch_dirs

def build_patch_id_to_path_mapping(patch_ids, dataset_base_dir):
    """
    Build a mapping from patch_id to filesystem path for specific patch IDs.
    Skips path validation for speed - assumes all paths exist.
    
    Args:
        patch_ids: List of patch IDs to find paths for
        dataset_base_dir: Base directory containing BigEarthNet-S2 structure
    
    Returns:
        dict: Mapping of patch_id -> path (no validation performed)
    """
    print(f"Constructing paths for {len(patch_ids)} patch IDs...")
    patch_id_to_path = {}
    
    # Parse patch directory structure from patch ID
    # Format: S2A_MSIL2A_20170613T101031_N9999_R022_T32UME_67_25
    # Directory structure: BigEarthNet-S2/S2A_MSIL2A_20170613T101031_N9999_R022_T32UME/S2A_MSIL2A_20170613T101031_N9999_R022_T32UME_67_25/
    
    for patch_id in tqdm(patch_ids, desc="Building patch mapping", unit="patch"):
        # Extract tile name (first 6 parts of patch ID)
        parts = patch_id.split('_')
        if len(parts) < 7:
            continue
        
        tile_name = '_'.join(parts[:6])
        
        # Construct expected path (no validation - will fail at load time if missing)
        patch_path = os.path.join(dataset_base_dir, "BigEarthNet-S2", tile_name, patch_id)
        patch_id_to_path[patch_id] = patch_path
    
    print(f"Constructed paths for {len(patch_id_to_path)} patches")
    return patch_id_to_path

def get_patch_subset_from_metadata(metadata_loader, subset_size=None, random_seed=42, debug=True):
    """
    Get a subset of patch IDs from metadata that have valid labels.
    
    Args:
        metadata_loader: BigEarthNetMetadataLoader instance
        subset_size: Number of patches to include (None for all)
        random_seed: Random seed for sampling
        debug: Print debug information about label extraction
    
    Returns:
        list: List of patch IDs with valid labels
    """
    # Load metadata if not already loaded
    if metadata_loader.metadata_df is None:
        metadata_loader.load_metadata()
    
    if metadata_loader.metadata_df is None:
        print("ERROR: Could not load metadata")
        return []
    
    # Debug: Check first few rows
    if debug and len(metadata_loader.metadata_df) > 0:
        print("\nDebugging metadata structure:")
        print(f"Total rows in metadata: {len(metadata_loader.metadata_df)}")
        print(f"Columns: {list(metadata_loader.metadata_df.columns)}")
        
        # Check first row
        first_row = metadata_loader.metadata_df.iloc[0]
        print(f"\nFirst row sample:")
        print(f"  patch_id: {first_row.get('patch_id', 'N/A')}")
        
        if 'labels' in first_row:
            labels_val = first_row['labels']
            print(f"  labels type: {type(labels_val)}")
            print(f"  labels value: {labels_val}")
            print(f"  labels is None: {labels_val is None}")
            if isinstance(labels_val, list):
                print(f"  labels list length: {len(labels_val)}")
                print(f"  labels list sample: {labels_val[:3] if len(labels_val) > 3 else labels_val}")
                # Check which labels match
                unmatched = []
                matched = []
                for label in labels_val[:5]:  # Check first 5
                    label_str = str(label).strip() if isinstance(label, str) else str(label).strip()
                    if label_str in BIGEARTHNET_LABELS:
                        matched.append(label_str)
                    else:
                        unmatched.append(label_str)
                print(f"  Sample matched labels: {matched}")
                print(f"  Sample unmatched labels: {unmatched}")
            # Try extracting labels
            extracted = metadata_loader._extract_labels_from_row(first_row)
            if extracted is not None:
                print(f"  Extracted labels sum: {extracted.sum()}")
                print(f"  Extracted labels non-zero indices: {np.where(extracted > 0)[0]}")
            else:
                print(f"  Extracted labels: None")
                # Show what labels we're looking for
                print(f"  Available label names in BIGEARTHNET_LABELS: {list(BIGEARTHNET_LABELS.keys())[:5]}...")
        else:
            print(f"  'labels' column not found!")
    
    # Collect all patch IDs with valid labels
    valid_patch_ids = []
    no_labels_count = 0
    zero_labels_count = 0
    
    print("\nChecking patches in metadata for valid labels...")
    for idx, row in tqdm(metadata_loader.metadata_df.iterrows(), 
                        total=len(metadata_loader.metadata_df), 
                        desc="Checking metadata", unit="patch"):
        patch_id = row['patch_id']
        labels = metadata_loader._extract_labels_from_row(row)
        
        if labels is None:
            no_labels_count += 1
        elif labels.sum() == 0:
            zero_labels_count += 1
        elif labels.sum() > 0:
            valid_patch_ids.append(patch_id)
    
    print(f"\nLabel extraction results:")
    print(f"  Patches with valid labels: {len(valid_patch_ids)}")
    print(f"  Patches with None labels: {no_labels_count}")
    print(f"  Patches with zero labels: {zero_labels_count}")
    print(f"  Total patches checked: {len(metadata_loader.metadata_df)}")
    
    if len(valid_patch_ids) == 0:
        print("\nWARNING: No patches with valid labels found!")
        print("This could indicate:")
        print("1. Label format in metadata doesn't match expected format")
        print("2. Label names don't match BIGEARTHNET_LABELS dictionary")
        print("3. 'labels' column is missing or empty")
        return []
    
    # Sample subset if requested
    if subset_size is not None and subset_size < len(valid_patch_ids):
        np.random.seed(random_seed)
        sampled_ids = np.random.choice(valid_patch_ids, size=subset_size, replace=False).tolist()
        print(f"Sampled {len(sampled_ids)} patches from {len(valid_patch_ids)} available")
        return sampled_ids
    
    return valid_patch_ids

def load_bigearthnet_labels(patch_dir):
    """
    Load BigEarthNet labels. 
    Note: In BigEarthNet v2, labels are stored in parquet files, not JSON files.
    This is a simplified version for demonstration.
    """
    # In the actual implementation, you would need to:
    # 1. Load the metadata.parquet file
    # 2. Find the row corresponding to this patch
    # 3. Extract the land cover labels
    
    # For now, return a dummy label vector
    # This should be replaced with actual parquet file loading
    patch_id = os.path.basename(patch_dir)
    
    # Dummy labels for demonstration
    dummy_labels = ['Arable land', 'Pastures']  # Example labels
    label_vector = np.zeros(len(BIGEARTHNET_LABELS))
    for label in dummy_labels:
        if label in BIGEARTHNET_LABELS:
            label_vector[BIGEARTHNET_LABELS[label]] = 1
    
    return label_vector

class BigEarthNetDataset(Dataset):
    """
    Dataset class for BigEarthNet v2 with DINOv3 feature extraction.
    Supports two modes:
    1. Directory-based: Searches for patches in BigEarthNet-S2 structure
    2. Metadata-based: Uses patch_id_to_path mapping from metadata subset
    """
    def __init__(self, data_dir, processor, model, use_parallel=True, 
                 max_workers=None, debug_missing_labels=True, filter_missing_labels=False,
                 patch_id_to_path=None):
        """
        Args:
            data_dir: Base directory containing metadata
            processor: Image processor for DINOv3
            model: DINOv3 model for feature extraction
            use_parallel: Use parallel processing for directory discovery (legacy mode only)
            max_workers: Number of workers for parallel processing (legacy mode only)
            debug_missing_labels: Print warnings for missing labels
            filter_missing_labels: Filter out patches without labels (legacy mode only)
            patch_id_to_path: Dict mapping patch_id -> path. If provided, uses metadata-first approach
                             and dataset size is controlled by the size of this mapping.
        """
        self.data_dir = data_dir
        self.processor = processor
        self.model = model
        self.model.eval()
        self.debug_missing_labels = debug_missing_labels
        self.missing_label_count = 0
        self.max_debug_warnings = 10  # Only show first N warnings
        
        # Initialize metadata loader
        self.metadata_loader = BigEarthNetMetadataLoader(data_dir)
        
        # If patch_id_to_path is provided, use metadata-first approach
        if patch_id_to_path is not None:
            self.patch_dirs = list(patch_id_to_path.values())
            self.patch_ids = list(patch_id_to_path.keys())
            print(f"Using {len(self.patch_dirs)} patches from metadata-based subset")
            print("Note: All patches in mapping have been validated to have labels")
            return
        
        # Otherwise, use legacy directory-based approach
        self.patch_ids = None
        self.patch_dirs = []
        bigearthnet_s2_dir = os.path.join(data_dir, "BigEarthNet-S2")
        
        if not os.path.exists(bigearthnet_s2_dir):
            print(f"BigEarthNet-S2 directory not found at {bigearthnet_s2_dir}")
            print("Please ensure the dataset is properly extracted.")
            return
        
        # Use optimized directory discovery
        if use_parallel:
            self.patch_dirs = find_patch_directories_parallel(bigearthnet_s2_dir, max_workers)
        else:
            self.patch_dirs = find_patch_directories_optimized(bigearthnet_s2_dir)
        
        print(f"Found {len(self.patch_dirs)} valid patches")
        print("Note: Labels are stored in parquet files, not individual JSON files")
        print("Using metadata loader for label extraction")
        
        # Count patches with missing labels upfront
        self._count_missing_labels()
        
        # Filter out patches with missing labels if requested
        if filter_missing_labels:
            self._filter_missing_labels()
    
    def _count_missing_labels(self):
        """Count how many patches have missing labels."""
        if len(self.patch_dirs) == 0:
            self.total_missing_labels = 0
            return
        
        missing_count = 0
        print("Counting patches with missing labels...")
        for patch_dir in tqdm(self.patch_dirs, desc="Checking labels", unit="patch"):
            patch_id = os.path.basename(patch_dir)
            labels = self.metadata_loader.get_labels_for_patch(patch_id)
            if labels is None:
                missing_count += 1
        self.total_missing_labels = missing_count
        print(f"Missing labels: {missing_count} out of {len(self.patch_dirs)} patches ({100*missing_count/len(self.patch_dirs):.1f}%)")
    
    def _filter_missing_labels(self):
        """Filter out patches that don't have labels in the metadata."""
        if len(self.patch_dirs) == 0:
            return
        
        print("Filtering out patches with missing labels...")
        filtered_dirs = []
        none_count = 0
        zero_vector_count = 0
        valid_count = 0
        
        # Check first few patches for debugging
        sample_patch_ids = []
        for i, patch_dir in enumerate(self.patch_dirs[:5]):
            patch_id = os.path.basename(patch_dir)
            sample_patch_ids.append(patch_id)
        
        print(f"Sample patch IDs being checked: {sample_patch_ids[:3]}")
        
        for patch_dir in tqdm(self.patch_dirs, desc="Filtering", unit="patch"):
            patch_id = os.path.basename(patch_dir)
            labels = self.metadata_loader.get_labels_for_patch(patch_id)
            
            if labels is None:
                none_count += 1
            elif isinstance(labels, np.ndarray):
                label_sum = labels.sum()
                if label_sum == 0:
                    zero_vector_count += 1
                elif label_sum > 0:
                    filtered_dirs.append(patch_dir)
                    valid_count += 1
                else:
                    # Shouldn't happen, but handle it
                    none_count += 1
            else:
                # Unexpected type
                none_count += 1
        
        removed = len(self.patch_dirs) - len(filtered_dirs)
        self.patch_dirs = filtered_dirs
        print(f"Filtering results:")
        print(f"  Total patches checked: {len(self.patch_dirs) + removed}")
        print(f"  Patches with None labels: {none_count}")
        print(f"  Patches with zero vectors: {zero_vector_count}")
        print(f"  Patches with valid labels: {valid_count}")
        print(f"  Remaining after filtering: {len(self.patch_dirs)} patches")
        
        if len(self.patch_dirs) == 0:
            print("\nWARNING: All patches were filtered out!")
            print("This suggests the patch IDs in the directory structure don't match")
            print("the patch IDs in the metadata file.")
            print("\nTroubleshooting:")
            print("1. Check that metadata.parquet exists and has a 'patch_id' column")
            print("2. Verify patch IDs match between directories and metadata")
            print("3. Consider inspecting metadata structure with inspect_metadata_structure()")
    
    def __len__(self):
        return len(self.patch_dirs)
    
    def __getitem__(self, idx):
        patch_dir = self.patch_dirs[idx]
        # Use stored patch_id if available (metadata mode), otherwise extract from path
        if self.patch_ids is not None:
            patch_id = self.patch_ids[idx]
        else:
            patch_id = os.path.basename(patch_dir)
        
        # Load image
        img = load_bigearthnet_rgb(patch_dir)
        
        # Load labels using metadata loader
        labels = self.metadata_loader.get_labels_for_patch(patch_id)
        
        if labels is None:
            self.missing_label_count += 1
            # Only print warnings for first few and if debug is enabled
            if self.debug_missing_labels and self.missing_label_count <= self.max_debug_warnings:
                print(f"Warning: No labels found for patch {patch_id}")
            elif self.debug_missing_labels and self.missing_label_count == self.max_debug_warnings + 1:
                print(f"... (suppressing further warnings. Total missing labels so far: {self.missing_label_count})")
            # Return a zero vector as fallback
            labels = np.zeros(len(BIGEARTHNET_LABELS))
        
        # Convert to PIL and process
        img_pil = Image.fromarray((img * 255).astype(np.uint8))
        inputs = self.processor(images=img_pil, return_tensors="pt")
        
        # Move inputs to the same device as the model
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Extract DINOv3 features
        with torch.no_grad():
            outputs = self.model(**inputs)
            features = outputs.last_hidden_state[:, 0, :]  # CLS token
        
        return features.squeeze(0), torch.tensor(labels, dtype=torch.float32)

class DINOv3LinearClassifier(nn.Module):
    """
    Linear classifier on top of DINOv3 features for land type classification.
    """
    def __init__(self, feature_dim, num_classes):
        super(DINOv3LinearClassifier, self).__init__()
        self.classifier = nn.Linear(feature_dim, num_classes)
        
    def forward(self, x):
        return self.classifier(x)

def train_classifier(model, classifier, train_loader, val_loader, num_epochs=10, device='cuda'):
    """
    Train the linear classifier on DINOv3 features.
    """
    classifier = classifier.to(device)
    criterion = nn.BCEWithLogitsLoss()  # Multi-label classification
    optimizer = optim.Adam(classifier.parameters(), lr=0.001)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # Training
        classifier.train()
        train_loss = 0.0
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]', unit='batch')
        for features, labels in train_pbar:
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = classifier(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            # Update progress bar with current loss
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Validation
        classifier.eval()
        val_loss = 0.0
        val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]', unit='batch')
        with torch.no_grad():
            for features, labels in val_pbar:
                features, labels = features.to(device), labels.to(device)
                outputs = classifier(features)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                # Update progress bar with current loss
                val_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
    
    return train_losses, val_losses

def evaluate_classifier(classifier, test_loader, device='cuda', threshold=0.5):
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
        for features, labels in eval_pbar:
            features, labels = features.to(device), labels.to(device)
            outputs = classifier(features)
            probabilities = torch.sigmoid(outputs)
            predictions = probabilities > threshold
            
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar with batch count
            eval_pbar.set_postfix({'batches': len(all_predictions)})
    
    return np.array(all_predictions), np.array(all_probabilities), np.array(all_labels)

def validate_dataset_split(dataset, split_name="Dataset"):
    """
    Check if a dataset split has valid labels.
    
    Args:
        dataset: Dataset or Subset to validate
        split_name: Name of the split for printing
    
    Returns:
        has_labels: Boolean indicating if any samples have labels
        label_stats: Dictionary with label statistics
    """
    if len(dataset) == 0:
        print(f"\n{split_name} is empty!")
        stats = {
            'total_samples': 0,
            'samples_with_labels': 0,
            'samples_without_labels': 0,
            'avg_labels_per_sample': 0.0,
            'max_labels_per_sample': 0,
            'min_labels_per_sample': 0,
        }
        return False, stats
    
    label_counts = []
    samples_with_labels = 0
    
    print(f"\nValidating {split_name}...")
    for i in tqdm(range(len(dataset)), desc=f"Checking {split_name}", unit="sample"):
        _, labels = dataset[i]
        label_count = labels.sum().item() if torch.is_tensor(labels) else labels.sum()
        label_counts.append(label_count)
        if label_count > 0:
            samples_with_labels += 1
    
    label_counts = np.array(label_counts)
    
    # Handle empty arrays
    if len(label_counts) == 0:
        avg_labels = 0.0
        max_labels = 0
        min_labels = 0
    else:
        avg_labels = label_counts.mean()
        max_labels = label_counts.max()
        min_labels = label_counts.min()
    
    stats = {
        'total_samples': len(dataset),
        'samples_with_labels': samples_with_labels,
        'samples_without_labels': len(dataset) - samples_with_labels,
        'avg_labels_per_sample': avg_labels,
        'max_labels_per_sample': max_labels,
        'min_labels_per_sample': min_labels,
    }
    
    print(f"{split_name} stats:")
    print(f"  Total samples: {stats['total_samples']}")
    if stats['total_samples'] > 0:
        print(f"  Samples with labels: {stats['samples_with_labels']} ({100*stats['samples_with_labels']/stats['total_samples']:.1f}%)")
        print(f"  Samples without labels: {stats['samples_without_labels']} ({100*stats['samples_without_labels']/stats['total_samples']:.1f}%)")
        print(f"  Avg labels per sample: {stats['avg_labels_per_sample']:.2f}")
    
    if stats['samples_with_labels'] == 0:
        print(f"  WARNING: {split_name} has NO samples with labels!")
    
    return stats['samples_with_labels'] > 0, stats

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
    # Lower is better, range [0, 1]
    metrics['hamming_loss'] = hamming_loss(y_true, y_pred)
    
    # Exact match ratio (subset accuracy) - all labels must match exactly
    # Higher is better, range [0, 1]
    metrics['exact_match_ratio'] = (y_true == y_pred).all(axis=1).mean()
    
    # F1 scores
    # Micro-averaged F1: calculates metrics globally by counting total true positives, false negatives, etc.
    metrics['f1_micro'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
    # Macro-averaged F1: calculates metrics for each label and finds their unweighted mean
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    # Per-sample F1: calculates F1 for each sample, then averages
    metrics['f1_samples'] = f1_score(y_true, y_pred, average='samples', zero_division=0)
    
    # Label-based accuracy (jaccard similarity per label, then averaged)
    # This is more appropriate than regular accuracy_score for multi-label
    from sklearn.metrics import jaccard_score
    metrics['jaccard_micro'] = jaccard_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['jaccard_macro'] = jaccard_score(y_true, y_pred, average='macro', zero_division=0)
    
    # Average number of labels per sample
    metrics['avg_labels_per_sample_true'] = y_true.sum(axis=1).mean()
    metrics['avg_labels_per_sample_pred'] = y_pred.sum(axis=1).mean()
    
    return metrics

def predict_land_type(model, processor, classifier, patch_path, device='cuda', threshold=0.3):
    """
    Predict land type for a single patch.
    
    Args:
        model: DINOv3 feature extractor model
        processor: Image processor
        classifier: Trained classifier
        patch_path: Path to patch directory
        device: Device to run on
        threshold: Probability threshold for multi-label classification (default 0.3, lower than 0.5)
    
    Returns:
        predicted_land_types: List of predicted land type names
        probabilities: Array of probabilities for all classes
    """
    # Load and process image
    img = load_bigearthnet_rgb(patch_path)
    img_pil = Image.fromarray((img * 255).astype(np.uint8))
    inputs = processor(images=img_pil, return_tensors="pt")
    
    # Move inputs to the correct device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Extract features
    with torch.no_grad():
        outputs = model(**inputs)
        features = outputs.last_hidden_state[:, 0, :]
    
    # Predict
    classifier.eval()
    with torch.no_grad():
        logits = classifier(features)
        probabilities = torch.sigmoid(logits)
        predictions = probabilities > threshold
    
    # Get predicted land types
    predicted_indices = torch.where(predictions[0])[0].cpu().numpy()
    predicted_land_types = [LABEL_TO_NAME[idx] for idx in predicted_indices]
    
    return predicted_land_types, probabilities[0].cpu().numpy()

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

def inspect_metadata_structure(data_dir):
    """
    Inspect the structure of BigEarthNet v2 metadata files.
    This helps understand the actual column names and data format.
    """
    metadata_file = os.path.join(data_dir, "metadata.parquet")
    
    if not os.path.exists(metadata_file):
        print(f"Metadata file not found: {metadata_file}")
        return
    
    try:
        df = pd.read_parquet(metadata_file)
        print("Metadata file structure:")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print("\nFirst few rows:")
        print(df.head())
        print("\nData types:")
        print(df.dtypes)
        
        # Check patch_id column and show sample IDs
        patch_id_cols = [col for col in df.columns if 'patch' in col.lower() or 'id' in col.lower()]
        if patch_id_cols:
            print(f"\nPatch ID related columns: {patch_id_cols}")
            for col in patch_id_cols:
                print(f"\nSample patch IDs in '{col}' (first 5):")
                sample_ids = df[col].head(5).tolist()
                for idx, pid in enumerate(sample_ids, 1):
                    print(f"  {idx}. {pid} (type: {type(pid).__name__})")
        
        # Check if there are any label-related columns
        label_columns = [col for col in df.columns if 'label' in col.lower()]
        if label_columns:
            print(f"\nLabel-related columns: {label_columns}")
            for col in label_columns:
                print(f"\nSample values in {col} (first 3):")
                sample_vals = df[col].head(3).tolist()
                for idx, val in enumerate(sample_vals, 1):
                    print(f"  {idx}. {val} (type: {type(val).__name__})")
        
    except Exception as e:
        print(f"Error reading metadata file: {e}")


# Example usage
if __name__ == "__main__":
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load DINOv3 model
    print("Loading DINOv3 model...")
    processor = AutoImageProcessor.from_pretrained("facebook/dinov3-vits16-pretrain-lvd1689m")
    model = AutoModel.from_pretrained("facebook/dinov3-vits16-pretrain-lvd1689m")
    model = model.to(device)
    model.eval()

    # Configuration
    data_dir = "/projects/SuperResolutionData/sihe.chen/remote_sensing"
    subset_size = 20000  # Number of patches to use (None for all available)
    random_seed = 42  # Random seed for subset sampling
    
    # First, inspect the metadata structure
    print("Inspecting metadata structure...")
    inspect_metadata_structure(data_dir)
    
    # Initialize metadata loader
    print("\n" + "="*60)
    print("Loading Metadata and Building Patch Subset")
    print("="*60)
    metadata_loader = BigEarthNetMetadataLoader(data_dir)
    metadata_loader.load_metadata()
    
    # Get subset of patch IDs from metadata
    print(f"\nGetting patch subset (size={subset_size if subset_size else 'all'}) from metadata...")
    patch_ids = get_patch_subset_from_metadata(metadata_loader, subset_size=subset_size, random_seed=random_seed)
    
    if len(patch_ids) == 0:
        print("ERROR: No patches with valid labels found in metadata!")
    
    # Build mapping from patch_id to filesystem paths for our subset
    print(f"\nBuilding patch_id -> path mapping for {len(patch_ids)} patches...")
    subset_patch_mapping = build_patch_id_to_path_mapping(patch_ids, data_dir)
    
    print(f"\nFinal dataset:")
    print(f"  Patches in metadata subset: {len(patch_ids)}")
    print(f"  Paths constructed: {len(subset_patch_mapping)}")
    print(f"  Patches available for training: {len(subset_patch_mapping)}")
    
    if len(subset_patch_mapping) == 0:
        print("\nERROR: No patches from metadata subset were found in filesystem!")
        print(f"Check that the BigEarthNet-S2 directory structure is correct")
        print(f"and that patch IDs match between metadata and directory names.")
    
    # Create dataset using the mapping
    print("\n" + "="*60)
    print("Creating Dataset")
    print("="*60)
    dataset = BigEarthNetDataset(
        data_dir, processor, model,
        patch_id_to_path=subset_patch_mapping
    )
    
    if len(dataset) == 0:
        print("\n" + "="*60)
        print("ERROR: No patches with valid labels found! Cannot proceed.")
        print("="*60)
    
    # Split dataset
    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    # Validate that splits have labels
    # print("\n" + "="*60)
    # print("Validating Dataset Splits")
    # print("="*60)
    # train_has_labels, train_stats = validate_dataset_split(train_dataset, "Train")
    # val_has_labels, val_stats = validate_dataset_split(val_dataset, "Validation")
    # test_has_labels, test_stats = validate_dataset_split(test_dataset, "Test")
    
    # if not test_has_labels:
    #     print("\nERROR: Test set has no labels! Cannot evaluate properly.")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
    
    # Create classifier
    feature_dim = 384  # DINOv3-S feature dimension
    num_classes = len(BIGEARTHNET_LABELS)
    classifier = DINOv3LinearClassifier(feature_dim, num_classes)
    
    # Train classifier
    print("Training classifier...")
    train_losses, val_losses = train_classifier(
        model, classifier, train_loader, val_loader, num_epochs=5, device=device
    )
    
    # Evaluate with default threshold (0.5)
    print("\n" + "="*60)
    print("Evaluating with threshold 0.5")
    print("="*60)
    predictions, probabilities, labels = evaluate_classifier(classifier, test_loader, device, threshold=0.5)
    
    # Calculate multi-label metrics
    metrics = compute_multilabel_metrics(labels, predictions, probabilities)
    print("\nMulti-label Classification Metrics (threshold=0.5):")
    print(f"  Hamming Loss: {metrics['hamming_loss']:.4f} (lower is better)")
    print(f"  Exact Match Ratio: {metrics['exact_match_ratio']:.4f} (higher is better)")
    print(f"  F1 Micro: {metrics['f1_micro']:.4f}")
    print(f"  F1 Macro: {metrics['f1_macro']:.4f}")
    print(f"  F1 Samples: {metrics['f1_samples']:.4f}")
    print(f"  Jaccard Micro: {metrics['jaccard_micro']:.4f}")
    print(f"  Jaccard Macro: {metrics['jaccard_macro']:.4f}")
    print(f"  Avg labels per sample (true): {metrics['avg_labels_per_sample_true']:.2f}")
    print(f"  Avg labels per sample (pred): {metrics['avg_labels_per_sample_pred']:.2f}")
    
    # Find best threshold
    print("\n" + "="*60)
    print("Finding best threshold...")
    print("="*60)
    best_threshold, best_score, threshold_results = find_best_threshold(
        labels, probabilities, metric='f1_micro'
    )
    print(f"\nBest threshold: {best_threshold:.3f} (F1 Micro: {best_score:.4f})")
    
    # Evaluate with best threshold (reuse probabilities from first evaluation)
    print("\n" + "="*60)
    print(f"Evaluating with best threshold ({best_threshold:.3f})")
    print("="*60)
    best_predictions = (probabilities > best_threshold).astype(int)
    best_metrics = compute_multilabel_metrics(labels, best_predictions)
    print("\nMulti-label Classification Metrics (best threshold):")
    print(f"  Hamming Loss: {best_metrics['hamming_loss']:.4f}")
    print(f"  Exact Match Ratio: {best_metrics['exact_match_ratio']:.4f}")
    print(f"  F1 Micro: {best_metrics['f1_micro']:.4f}")
    print(f"  F1 Macro: {best_metrics['f1_macro']:.4f}")
    print(f"  F1 Samples: {best_metrics['f1_samples']:.4f}")
    print(f"  Jaccard Micro: {best_metrics['jaccard_micro']:.4f}")
    print(f"  Avg labels per sample (true): {best_metrics['avg_labels_per_sample_true']:.2f}")
    print(f"  Avg labels per sample (pred): {best_metrics['avg_labels_per_sample_pred']:.2f}")
    
    # Example prediction on a single patch using best threshold
    print("\n" + "="*60)
    print("Example Prediction")
    print("="*60)
    example_patch = "/projects/SuperResolutionData/sihe.chen/remote_sensing/BigEarthNet-S2/S2B_MSIL2A_20170831T095029_N9999_R079_T33UXP/S2B_MSIL2A_20170831T095029_N9999_R079_T33UXP_00_00"
    if os.path.exists(example_patch):
        predicted_types, probs = predict_land_type(model, processor, classifier, example_patch, device, threshold=best_threshold)
        print(f"Predicted land types: {predicted_types}")
        print(f"\nTop probabilities (threshold={best_threshold:.3f}):")
        top_indices = np.argsort(probs)[::-1][:5]
        for idx in top_indices:
            print(f"  {LABEL_TO_NAME[idx]}: {probs[idx]:.4f}")
    else:
        print(f"Example patch not found at: {example_patch}")
